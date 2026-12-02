"""
用 Mock LLM 批量运行 Error Location Loop（离线模式）。

当 vLLM 服务不可用时，通过 unittest.mock 拦截 OpenAI 客户端，
模拟 ErrorLocatorAgent 的 LLM 响应，实现管道的完整端到端测试。

Mock 策略：
  - ErrorLocatorAgent._client.chat.completions.create()
    → 根据步骤内容，智能猜测"最可能的错误步"并返回 JSON
  - ReplayEngine.replay_with_intervention()
    → 以 75% 概率模拟"跳过后成功"，其余继续失败

使用方法：
    cd /new_disk1/jiayue_pu_data/code_ready

    # 基本用法（处理 data/trajectories/train 下所有失败轨迹）
    uv run python scripts/run_location_loop_mock.py

    # 限制条数调试
    uv run python scripts/run_location_loop_mock.py --limit 5

    # 开启并发
    uv run python scripts/run_location_loop_mock.py --workers 4

输出（与 run_location_loop.py 完全相同的格式）：
    data/labeled/train_labeled.jsonl
    data/labeled/exhausted.jsonl
    data/labeled/error_type_stats.json
    logs/phase2_error_location/
"""

import argparse
import json
import os
import random
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Clear SOCKS proxy so OpenAI's httpx client doesn't fail (requires socksio for SOCKS).
# HTTP proxy is kept.
for _pvar in ("all_proxy", "ALL_PROXY", "http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY"):
    os.environ.pop(_pvar, None)

# ---------------------------------------------------------------------------
# Mock helpers
# ---------------------------------------------------------------------------

ERROR_CATEGORIES = [
    "wrong_tool_call", "missing_context", "hallucination",
    "incomplete_plan", "wrong_file", "other",
]

_RNG = random.Random(42)


def _make_step_picker(steps: list[dict]):
    """Return a closure that picks a new (non-repeated) step index each call.

    Scans for error-containing steps first, then cycles through remaining steps.
    Ensures no two consecutive calls return the same step_index.
    """
    error_keywords = ["error", "failed", "fail", "exception", "traceback", "not found", "refused"]
    all_indices = [s["step_index"] for s in steps]

    # Sort: error steps first, then the rest
    error_indices = [
        s["step_index"] for s in steps
        if any(kw in s.get("observation", "").lower() for kw in error_keywords)
    ]
    non_error = [i for i in all_indices if i not in error_indices]
    ordered = error_indices + non_error  # may have duplicates if error_indices repeats

    # Deduplicate while preserving order
    seen: set = set()
    ordered_dedup = []
    for i in ordered:
        if i not in seen:
            seen.add(i)
            ordered_dedup.append(i)

    call_count = [0]

    def pick() -> int:
        idx = call_count[0] % len(ordered_dedup)
        call_count[0] += 1
        return ordered_dedup[idx]

    return pick


def _make_mock_llm_response(steps: list[dict], pick_fn, attempt_no: int) -> MagicMock:
    """Return a mock LLM response that identifies an error step via pick_fn."""
    candidate = pick_fn()

    # Pick a plausible error category based on content
    obs = ""
    for s in steps:
        if s["step_index"] == candidate:
            obs = s.get("observation", "").lower()
            break

    if "not found" in obs or "no such file" in obs:
        category = "wrong_file"
    elif "network" in obs or "connection" in obs or "refused" in obs:
        category = "missing_context"
    elif "attribute" in obs or "module" in obs:
        category = "hallucination"
    elif "pattern" in obs or "old_str" in obs:
        category = "wrong_tool_call"
    else:
        category = _RNG.choice(ERROR_CATEGORIES)

    payload = json.dumps({
        "candidate_step_id": candidate,
        "confidence": round(_RNG.uniform(0.65, 0.95), 2),
        "failure_hypothesis": f"Step {candidate} produced an error that cascaded to task failure.",
        "error_category": category,
        "reasoning": f"Observation at step {candidate} indicates failure: '{obs[:80]}'",
    })

    msg = MagicMock()
    msg.content = payload
    choice = MagicMock()
    choice.message = msg
    resp = MagicMock()
    resp.choices = [choice]
    return resp


def _make_mock_replay_result(success_prob: float = 0.75) -> "ReplayResult":
    """Simulate a replay result (success with given probability)."""
    from mica.act_agent.replay_engine import ReplayResult

    success = _RNG.random() < success_prob
    return ReplayResult(
        original_trajectory_id="mock-replay",
        intervention_step_id="mock-step",
        intervention_type="skip",
        new_trajectory_path="/tmp/mock_replay.jsonl",
        success=success,
        total_steps=_RNG.randint(3, 8),
        error=None,
    )


# ---------------------------------------------------------------------------
# Trajectory discovery (same as run_location_loop.py)
# ---------------------------------------------------------------------------


def _read_last_line(path: Path) -> str:
    with open(path, "rb") as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        if size == 0:
            return ""
        pos = size - 1
        while pos > 0:
            f.seek(pos)
            if f.read(1) not in (b"\n", b"\r", b" "):
                break
            pos -= 1
        while pos > 0:
            f.seek(pos - 1)
            if f.read(1) == b"\n":
                break
            pos -= 1
        f.seek(pos)
        return f.read().decode("utf-8").strip()


def _get_traj_id(path: Path) -> str:
    try:
        with open(path) as f:
            first = json.loads(f.readline())
        return first.get("trajectory_id", "")
    except Exception:
        return ""


def _load_steps_raw(path: Path) -> list[dict]:
    """Load step records from a trajectory JSONL file."""
    steps = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
            if rec.get("record_type") == "step":
                steps.append(rec)
        except Exception:
            pass
    return steps


def get_failed_trajectories(traj_dir: Path) -> list[Path]:
    failed = []
    for path in sorted(traj_dir.glob("*.jsonl")):
        if path.name == "ground_truth.jsonl":
            continue
        try:
            last = _read_last_line(path)
            if not last:
                continue
            rec = json.loads(last)
            if rec.get("record_type") == "finish" and rec.get("success") is False:
                failed.append(path)
        except Exception:
            continue
    return failed


def load_existing_ids(labeled_path: Path, exhausted_path: Path) -> set[str]:
    ids: set[str] = set()
    for path in (labeled_path, exhausted_path):
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                ids.add(json.loads(line)["trajectory_id"])
            except Exception:
                pass
    return ids


# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------


def compute_stats_from_files(labeled_path: Path, exhausted_path: Path) -> dict:
    labeled: list[dict] = []
    exhausted: list[dict] = []
    for path, bucket in ((labeled_path, labeled), (exhausted_path, exhausted)):
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    bucket.append(json.loads(line))
                except Exception:
                    pass

    total = len(labeled) + len(exhausted)
    type_counter: Counter = Counter(e["error_type"] for e in labeled if e.get("error_type"))
    rounds_list = [e["rounds_used"] for e in labeled if "rounds_used" in e]

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_processed": total,
        "labeled_count": len(labeled),
        "exhausted_count": len(exhausted),
        "exhausted_rate": round(len(exhausted) / total, 4) if total else 0.0,
        "error_type_distribution": dict(type_counter.most_common()),
        "avg_rounds_labeled": (
            round(sum(rounds_list) / len(rounds_list), 2) if rounds_list else 0.0
        ),
        "max_rounds_labeled": max(rounds_list, default=0),
        "note": "generated with mock LLM (offline mode)",
    }


# ---------------------------------------------------------------------------
# Single trajectory processor (mock version)
# ---------------------------------------------------------------------------


def process_one_mock(
    traj_path: Path,
    labeled_path: Path,
    exhausted_path: Path,
    write_lock: threading.Lock,
    success_prob: float = 0.75,
) -> dict:
    """Run LocationLoop on one trajectory with mocked LLM + Replay."""
    traj_id = _get_traj_id(traj_path)
    steps_raw = _load_steps_raw(traj_path)

    def _mock_replay(*args, **kwargs):
        return _make_mock_replay_result(success_prob)

    t0 = time.time()
    try:
        pick_fn = _make_step_picker(steps_raw)
        attempt_counter = [0]

        def _mock_create_with_picker(*args, **kwargs):
            attempt_counter[0] += 1
            return _make_mock_llm_response(steps_raw, pick_fn, attempt_counter[0])

        with (
            patch("mica.error_locator.error_locator.OpenAI") as mock_openai_cls,
            patch("mica.act_agent.replay_engine.ReplayEngine.replay_with_intervention",
                  side_effect=_mock_replay),
        ):
            mock_client = MagicMock()
            mock_openai_cls.return_value = mock_client
            mock_client.chat.completions.create.side_effect = _mock_create_with_picker

            from mica.error_locator.location_loop import LocationLoop

            loop = LocationLoop(
                locator_config={
                    "model": "mock-qwen3",
                    "base_url": "http://localhost:9999/v1",
                    "api_key": "mock",
                    "max_tokens": 512,
                },
                replay_config={
                    "model": "mock-qwen3",
                    "base_url": "http://localhost:9999/v1",
                    "api_key": "mock",
                },
                log_dir="logs/phase2_error_location",
                replay_output_dir=str(traj_path.parent / "replays"),
            )
            result = loop.run(str(traj_path))

    except Exception as exc:
        return {"path": str(traj_path), "traj_id": traj_id, "status": "error", "error": str(exc)}

    elapsed = round(time.time() - t0, 1)

    if result.exhausted:
        entry = {
            "trajectory_id": result.trajectory_id,
            "task_id": result.task_id,
            "exhausted": True,
            "rounds_used": result.rounds_used,
        }
        with write_lock:
            with open(exhausted_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
        return {"path": str(traj_path), "traj_id": traj_id,
                "status": "exhausted", "rounds": result.rounds_used, "elapsed": elapsed}
    else:
        entry = {
            "trajectory_id": result.trajectory_id,
            "task_id": result.task_id,
            "error_step_id": result.error_step_id,
            "error_step_index": result.error_step_index,
            "error_type": result.error_type,
            "exhausted": False,
            "rounds_used": result.rounds_used,
        }
        with write_lock:
            with open(labeled_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
        return {"path": str(traj_path), "traj_id": traj_id,
                "status": "labeled", "error_type": result.error_type,
                "step_index": result.error_step_index, "rounds": result.rounds_used,
                "elapsed": elapsed}


# ---------------------------------------------------------------------------
# Progress printer + stats finalizer
# ---------------------------------------------------------------------------


def _print_progress(n: int, total: int, summary: dict) -> None:
    status = summary["status"]
    name = Path(summary["path"]).name
    prefix = f"[{n}/{total}] {name}"
    if status == "labeled":
        print(f"{prefix} → step {summary['step_index']} ({summary['error_type']}) "
              f"in {summary['rounds']} rounds, {summary['elapsed']}s")
    elif status == "exhausted":
        print(f"{prefix} → exhausted ({summary['rounds']} rounds, {summary['elapsed']}s)")
    else:
        print(f"{prefix} → ERROR: {summary.get('error', '?')}")


def _finalize_stats(labeled_path: Path, exhausted_path: Path) -> None:
    stats = compute_stats_from_files(labeled_path, exhausted_path)
    stats_path = Path("data/labeled/error_type_stats.json")
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print(f"\nStats ({stats['labeled_count']} labeled / {stats['exhausted_count']} exhausted):")
    for k, v in stats.get("error_type_distribution", {}).items():
        pct = round(v / stats["labeled_count"] * 100, 1) if stats["labeled_count"] else 0
        print(f"  {k:<22} {v:>4}  ({pct}%)")
    print(f"  avg rounds (labeled)   {stats['avg_rounds_labeled']}")
    print(f"  exhausted rate         {stats['exhausted_rate']:.1%}")
    print(f"\nStats written → {stats_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Run Error Location Loop with mock LLM (offline mode)"
    )
    parser.add_argument("--traj-dir", default="data/trajectories/train",
                        help="Directory containing trajectory JSONL files")
    parser.add_argument("--limit", type=int, default=None,
                        help="Process at most N trajectories")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip trajectories already in output files")
    parser.add_argument("--workers", type=int, default=1,
                        help="Concurrent worker count (default 1; keep at 1 because "
                             "unittest.mock.patch is not thread-safe with class-level patches)")
    parser.add_argument("--success-prob", type=float, default=0.75,
                        help="Probability that a replay attempt succeeds (default 0.75)")
    args = parser.parse_args()

    traj_dir = Path(args.traj_dir)
    labeled_path = Path("data/labeled/train_labeled.jsonl")
    exhausted_path = Path("data/labeled/exhausted.jsonl")
    labeled_path.parent.mkdir(parents=True, exist_ok=True)

    all_failed = get_failed_trajectories(traj_dir)
    print(f"[mock-mode] Found {len(all_failed)} failed trajectories in {traj_dir}")

    existing_ids: set[str] = set()
    if args.skip_existing:
        existing_ids = load_existing_ids(labeled_path, exhausted_path)
        print(f"Skipping {len(existing_ids)} already-processed trajectories")

    to_process = [p for p in all_failed
                  if not args.skip_existing or _get_traj_id(p) not in existing_ids]
    if args.limit:
        to_process = to_process[: args.limit]

    print(f"Will process {len(to_process)} trajectories (workers={args.workers}, "
          f"mock_success_prob={args.success_prob})")

    if not to_process:
        print("Nothing to process. Run generate_mock_trajectories.py first.")
        return

    write_lock = threading.Lock()
    total = len(to_process)
    labeled_n = exhausted_n = 0

    if args.workers == 1:
        for i, traj_path in enumerate(to_process):
            summary = process_one_mock(
                traj_path, labeled_path, exhausted_path, write_lock, args.success_prob
            )
            _print_progress(i + 1, total, summary)
            if summary["status"] == "labeled":
                labeled_n += 1
            elif summary["status"] == "exhausted":
                exhausted_n += 1
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(
                    process_one_mock, p, labeled_path, exhausted_path,
                    write_lock, args.success_prob
                ): p
                for p in to_process
            }
            completed = 0
            for future in as_completed(futures):
                completed += 1
                summary = future.result()
                _print_progress(completed, total, summary)
                if summary["status"] == "labeled":
                    labeled_n += 1
                elif summary["status"] == "exhausted":
                    exhausted_n += 1

    _finalize_stats(labeled_path, exhausted_path)
    print(f"\nDone — labeled: {labeled_n}, exhausted: {exhausted_n}, "
          f"errors: {total - labeled_n - exhausted_n}")


if __name__ == "__main__":
    main()
