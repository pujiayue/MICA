"""collect_simple_trajectories.py — 轻量级多轮轨迹收集器

针对 τ-bench (airline) 和 InterCode-Bash 的专用收集器。
不使用 OpenHands SDK（系统提示 ~28K tokens 会超出 32K 上限），
而是直接调用 vLLM API + 工具调用，系统提示仅约 500 tokens。

轨迹格式与 TrajectoryRecorder 兼容（JSONL，含 meta + step 行），
可直接喂给 ErrorLocator 和 SkillEvolutionPipeline。

用法：
  # 收集全部训练任务
  uv run python scripts/collect_simple_trajectories.py \\
      --benchmarks tau_bench_airline intercode_bash \\
      --split train --max-tasks 0

  # 调试：只跑 5 个
  uv run python scripts/collect_simple_trajectories.py \\
      --benchmarks tau_bench_airline --max-tasks 5
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))
os.chdir(_PROJECT_ROOT)

for _v in ("all_proxy", "ALL_PROXY", "http_proxy", "https_proxy",
           "HTTP_PROXY", "HTTPS_PROXY"):
    os.environ.pop(_v, None)
os.environ["no_proxy"] = "localhost,127.0.0.1"
os.environ["NO_PROXY"] = "localhost,127.0.0.1"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import yaml
from openai import OpenAI

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("collect_simple")

# ── τ-bench 工具定义 ────────────────────────────────────────────────────────

TAU_AIRLINE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_flights",
            "description": "Search available flights between two airports on a given date.",
            "parameters": {
                "type": "object",
                "properties": {
                    "origin": {"type": "string", "description": "Departure airport code (e.g. JFK)"},
                    "destination": {"type": "string", "description": "Arrival airport code"},
                    "date": {"type": "string", "description": "Travel date (YYYY-MM-DD)"},
                },
                "required": ["origin", "destination", "date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "book_reservation",
            "description": "Book a flight reservation for a user.",
            "parameters": {
                "type": "object",
                "properties": {
                    "user_id": {"type": "string"},
                    "flight_id": {"type": "string"},
                    "origin": {"type": "string"},
                    "destination": {"type": "string"},
                    "date": {"type": "string"},
                    "cabin": {"type": "string", "enum": ["economy", "business", "first"]},
                    "passengers": {"type": "integer"},
                },
                "required": ["user_id", "flight_id", "origin", "destination", "date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "cancel_reservation",
            "description": "Cancel an existing reservation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "reservation_id": {"type": "string"},
                    "user_id": {"type": "string"},
                },
                "required": ["reservation_id", "user_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_reservation",
            "description": "Get details of an existing reservation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "reservation_id": {"type": "string"},
                    "user_id": {"type": "string"},
                },
                "required": ["reservation_id", "user_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_reservation",
            "description": "Modify an existing reservation (change date, cabin, etc.).",
            "parameters": {
                "type": "object",
                "properties": {
                    "reservation_id": {"type": "string"},
                    "user_id": {"type": "string"},
                    "new_date": {"type": "string"},
                    "new_cabin": {"type": "string"},
                    "new_flight_id": {"type": "string"},
                },
                "required": ["reservation_id", "user_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_reservations",
            "description": "List all reservations for a user.",
            "parameters": {
                "type": "object",
                "properties": {"user_id": {"type": "string"}},
                "required": ["user_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "Indicate task is complete.",
            "parameters": {
                "type": "object",
                "properties": {"summary": {"type": "string"}},
                "required": ["summary"],
            },
        },
    },
]

TAU_SYSTEM_PROMPT = (
    "You are a helpful airline agent. Complete the user's request by calling "
    "the appropriate tools. Call finish() when the task is done."
)

INTERCODE_SYSTEM_PROMPT = (
    "You are a bash expert. The user will describe a task. "
    "You MUST respond with ONLY a single bash command — no explanation, no steps, no prose. "
    "Format:\n```bash\n<your command here>\n```\n"
    "Example:\n"
    "User: List all files in /tmp sorted by size\n"
    "Assistant:\n```bash\nls -lS /tmp\n```"
)

# ── 工具调用模拟响应 ──────────────────────────────────────────────────────────

def _fake_tool_response(tool_name: str, args: dict) -> str:
    """Return a plausible mock tool response so the conversation can continue."""
    if tool_name == "search_flights":
        return json.dumps({
            "flights": [
                {"flight_id": "AA123", "origin": args.get("origin", "JFK"),
                 "destination": args.get("destination", "SEA"),
                 "date": args.get("date", "2026-05-20"),
                 "cabin": "economy", "price": 299},
            ]
        })
    if tool_name == "book_reservation":
        return json.dumps({"reservation_id": "RES-" + uuid.uuid4().hex[:8].upper(),
                           "status": "confirmed"})
    if tool_name == "cancel_reservation":
        return json.dumps({"status": "cancelled"})
    if tool_name in ("get_reservation", "update_reservation"):
        return json.dumps({"reservation_id": args.get("reservation_id", "RES-XXXX"),
                           "status": "ok"})
    if tool_name == "list_reservations":
        return json.dumps({"reservations": []})
    if tool_name == "finish":
        return json.dumps({"done": True})
    return json.dumps({"result": "ok"})


# ── 轨迹写入（兼容 TrajectoryRecorder 格式）────────────────────────────────────

def _write_jsonl(path: Path, obj: dict) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def _write_meta(path: Path, trajectory_id: str, task_id: str,
                task_description: str, benchmark: str, model: str,
                success: bool, final_patch: str = "") -> None:
    _write_jsonl(path, {
        "type": "meta",
        "trajectory_id": trajectory_id,
        "task_id": task_id,
        "task_description": task_description,
        "benchmark": benchmark,
        "model": model,
        "success": success,
        "final_patch": final_patch,
        "timestamp": time.time(),
    })


def _write_step(path: Path, step_id: str, step_index: int,
                action_type: str, action_content: str,
                observation: str, raw_llm_output: str) -> None:
    _write_jsonl(path, {
        "type": "step",
        "step_id": step_id,
        "step_index": step_index,
        "action_type": action_type,
        "action_content": action_content,
        "observation": observation,
        "raw_llm_output": raw_llm_output,
    })


# ── τ-bench 收集器 ────────────────────────────────────────────────────────────

def collect_tau_bench(
    client: OpenAI,
    model: str,
    task: Any,
    traj_path: Path,
    max_turns: int = 8,
    temperature: float = 0.0,
    trajectory_uid: str = "",
) -> bool:
    # Use the same uid as the filename so traj_map can find this file later
    trajectory_id = f"{trajectory_uid or uuid.uuid4().hex[:8]}-0000-0000-0000-000000000000"
    messages = [
        {"role": "system", "content": TAU_SYSTEM_PROMPT},
        {"role": "user", "content": task.description},
    ]
    steps: list[dict] = []

    for turn in range(max_turns):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                tools=TAU_AIRLINE_TOOLS,
                tool_choice="auto",
                max_tokens=1024,
                temperature=temperature,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
        except Exception as exc:
            log.warning("  turn %d API error: %s", turn + 1, exc)
            break

        msg = resp.choices[0].message
        raw = msg.content or ""

        if msg.tool_calls:
            finished = False
            # Build one assistant message with all tool calls in this turn
            tool_call_dicts = []
            for tc in msg.tool_calls:
                try:
                    fn_args = json.loads(tc.function.arguments)
                except (json.JSONDecodeError, Exception):
                    fn_args = {}
                tool_call_dicts.append({
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": json.dumps(fn_args, ensure_ascii=False),
                    },
                })

            messages.append({
                "role": "assistant",
                "content": raw or None,
                "tool_calls": tool_call_dicts,
            })

            for tc, tc_dict in zip(msg.tool_calls, tool_call_dicts):
                step_id = str(uuid.uuid4())
                fn_name = tc_dict["function"]["name"]
                try:
                    fn_args = json.loads(tc_dict["function"]["arguments"])
                except Exception:
                    fn_args = {}

                action_content = f"{fn_name}({json.dumps(fn_args, ensure_ascii=False)})"
                obs = _fake_tool_response(fn_name, fn_args)

                steps.append({
                    "step_id": step_id,
                    "step_index": len(steps) + 1,
                    "action_type": fn_name,
                    "action_content": action_content,
                    "observation": obs,
                    "raw_llm_output": raw,
                })

                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": obs,
                })

                if fn_name == "finish":
                    finished = True
                    break

            if finished:
                break
            continue
        else:
            # Text-only response: model finished without tool call
            step_id = str(uuid.uuid4())
            steps.append({
                "step_id": step_id,
                "step_index": len(steps) + 1,
                "action_type": "text",
                "action_content": raw[:300],
                "observation": "",
                "raw_llm_output": raw,
            })
            break

    # Evaluate success: did agent call all expected tools?
    expected = [a["name"] for a in task.metadata.get("actions", [])]
    called = [s["action_type"] for s in steps]
    success = all(any(exp in c for c in called) for exp in expected) if expected else bool(steps)

    # Write trajectory
    _write_meta(traj_path, trajectory_id, task.task_id, task.description,
                "tau_bench_airline", model, success)
    for s in steps:
        _write_step(traj_path, s["step_id"], s["step_index"],
                    s["action_type"], s["action_content"],
                    s["observation"], s["raw_llm_output"])

    return success


# ── InterCode-Bash 收集器 ─────────────────────────────────────────────────────

def _extract_bash_cmd(text: str) -> str:
    """Extract command from ```bash ... ``` or first non-empty line."""
    import re
    m = re.search(r"```(?:bash|sh)?\n(.+?)```", text, re.DOTALL)
    if m:
        return m.group(1).strip()
    # fallback: first non-empty, non-markdown line
    for line in text.splitlines():
        line = line.strip()
        if line and not line.startswith("#") and not line.startswith("`"):
            return line
    return text.strip()


def collect_intercode(
    client: OpenAI,
    model: str,
    task: Any,
    traj_path: Path,
    temperature: float = 0.0,
    trajectory_uid: str = "",
) -> bool:
    trajectory_id = f"{trajectory_uid or uuid.uuid4().hex[:8]}-0000-0000-0000-000000000000"

    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": INTERCODE_SYSTEM_PROMPT},
                {"role": "user", "content": task.metadata["query"]},
            ],
            max_tokens=256,
            temperature=temperature,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        raw = resp.choices[0].message.content or ""
        cmd = _extract_bash_cmd(raw)
    except Exception as exc:
        log.warning("  API error: %s", exc)
        raw, cmd = "", ""

    gold = task.metadata.get("gold", "")
    # Simple success check: token-level F1 ≥ 0.7
    pred_toks = set(cmd.split())
    gold_toks = set(gold.split())
    if gold_toks and pred_toks:
        tp = len(pred_toks & gold_toks)
        f1 = 2 * tp / (len(pred_toks) + len(gold_toks))
    else:
        f1 = 1.0 if (not gold_toks and not pred_toks) else 0.0
    success = f1 >= 0.7

    step_id = str(uuid.uuid4())
    _write_meta(traj_path, trajectory_id, task.task_id, task.description,
                "intercode_bash", model, success)
    _write_step(traj_path, step_id, 1, "bash", cmd, gold, raw)

    return success


# ── main ──────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Collect trajectories on new benchmarks (lightweight)")
    p.add_argument("--config", default="config.yaml")
    p.add_argument(
        "--benchmarks", nargs="+",
        default=["tau_bench_airline", "intercode_bash"],
        choices=["tau_bench_airline", "intercode_bash"],
    )
    p.add_argument("--split", default="train", choices=["train", "test"])
    p.add_argument("--max-tasks", type=int, default=0,
                   help="Max tasks per benchmark (0 = all)")
    p.add_argument("--out-dir", default="data/trajectories")
    p.add_argument("--skip-existing", action="store_true", default=True)
    p.add_argument("--no-skip-existing", dest="skip_existing", action="store_false")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    act_cfg = cfg["llm"]["act_agent"]
    client = OpenAI(
        base_url=act_cfg["base_url"],
        api_key=act_cfg["api_key"],
    )
    model = act_cfg["model"].removeprefix("openai/")  # strip LiteLLM prefix

    from mica.benchmark import InterCodeBash, TauBenchAirline

    out_dir = Path(args.out_dir) / args.split
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_all: list[dict] = []

    for bench_name in args.benchmarks:
        if bench_name == "tau_bench_airline":
            bench = TauBenchAirline("data/tau_bench", "data/multi_splits.json")
        else:
            bench = InterCodeBash("data/intercode", "data/multi_splits.json")

        tasks = bench.get_train_tasks() if args.split == "train" else bench.get_test_tasks()
        if args.max_tasks > 0:
            tasks = tasks[: args.max_tasks]

        log.info("[%s] %d tasks", bench_name, len(tasks))
        bench_results = []

        for i, task in enumerate(tasks, 1):
            traj_uid = uuid.uuid4().hex[:8]
            traj_path = out_dir / f"{task.task_id}_{traj_uid}.jsonl"

            # Skip if trajectory already exists
            if args.skip_existing and list(out_dir.glob(f"{task.task_id}_*.jsonl")):
                log.info("  [%d/%d] %s — skipped (existing)", i, len(tasks), task.task_id)
                bench_results.append({"task_id": task.task_id, "skipped": True})
                continue

            log.info("  [%d/%d] %s", i, len(tasks), task.task_id)
            t0 = time.time()

            try:
                if bench_name == "tau_bench_airline":
                    success = collect_tau_bench(client, model, task, traj_path,
                                                trajectory_uid=traj_uid)
                else:
                    success = collect_intercode(client, model, task, traj_path,
                                                trajectory_uid=traj_uid)
                elapsed = time.time() - t0
                log.info("    %s  success=%-5s  %.1fs  → %s",
                         "✓" if success else "✗", success, elapsed, traj_path.name)
                bench_results.append({
                    "task_id": task.task_id, "success": success,
                    "trajectory_path": str(traj_path), "elapsed_s": round(elapsed, 1),
                })
            except Exception as exc:
                log.warning("    FAILED: %s", exc)
                bench_results.append({"task_id": task.task_id, "success": False, "error": str(exc)})

        total = len(bench_results)
        successes = sum(1 for r in bench_results if r.get("success"))
        skipped = sum(1 for r in bench_results if r.get("skipped"))
        log.info("[%s] Done: %d total, %d success (%.0f%%), %d skipped",
                 bench_name, total, successes,
                 successes / max(total - skipped, 1) * 100, skipped)

        summary_path = Path(args.out_dir) / f"{bench_name}_{args.split}_simple_summary.json"
        summary_path.write_text(json.dumps(bench_results, indent=2))
        log.info("Summary → %s", summary_path)
        summary_all.extend(bench_results)

    total_all = len(summary_all)
    succ_all = sum(1 for r in summary_all if r.get("success"))
    print(f"\n{'='*55}")
    print(f"Collection done: {total_all} tasks, {succ_all}/{total_all} success "
          f"({succ_all/max(total_all,1):.0%})")
    print(f"Trajectories → {out_dir}")
    print(f"{'='*55}")
    print("\nNext: label failures + rebuild Skills library:")
    print("  uv run python scripts/run_diverse_pipeline.py --skip-collect")


if __name__ == "__main__":
    main()
