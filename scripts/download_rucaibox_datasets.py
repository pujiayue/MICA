"""
Download RUC AI Box datasets (SWE-Master sources + SimpleDeepSearcher + ICPC-Eval).
Usage: uv run python scripts/download_rucaibox_datasets.py [--datasets all|swemaster|sds|icpc]
"""
import argparse
import os
import time

# Clear proxies; hf-mirror.com is directly reachable
for v in ("all_proxy", "ALL_PROXY", "http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY"):
    os.environ.pop(v, None)
os.environ["HF_HUB_OFFLINE"] = "0"
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from huggingface_hub import snapshot_download

CACHE = "/new_disk4/jiayue_pu/.cache/huggingface/hub"


def dl(name: str, repo_id: str):
    print(f"\n{'='*60}\n[{name}] downloading {repo_id} ...")
    t0 = time.time()
    try:
        path = snapshot_download(repo_id=repo_id, repo_type="dataset", cache_dir=CACHE)
        print(f"[{name}] OK in {time.time()-t0:.0f}s → {path}")
    except Exception as e:
        print(f"[{name}] FAILED: {e}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--datasets", default="all",
        help="Comma-separated list: all | swemaster | sds | icpc | swe_gym | swe_rebench | r2e_gym | swe_smith",
    )
    args = parser.parse_args()
    targets = {s.strip() for s in args.datasets.split(",")}

    do_all = "all" in targets

    # ── SWE-Master source datasets ──────────────────────────────────────
    if do_all or "swemaster" in targets or "swe_gym" in targets:
        dl("SWE-Gym", "SWE-Gym/SWE-Gym")

    if do_all or "swemaster" in targets or "r2e_gym" in targets:
        dl("R2E-Gym", "R2E-Gym/R2E-Gym-V1")

    if do_all or "swemaster" in targets or "swe_rebench" in targets:
        dl("SWE-rebench", "nebius/SWE-rebench")

    if do_all or "swemaster" in targets or "swe_smith" in targets:
        dl("SWE-smith", "SWE-bench/SWE-smith")

    # ── SimpleDeepSearcher ──────────────────────────────────────────────
    if do_all or "sds" in targets:
        dl("SimpleDeepSearcher", "RUC-AIBOX/0.8k-data-SimpleDeepSearcher")

    # ── ICPC-Eval ────────────────────────────────────────────────────────
    if do_all or "icpc" in targets:
        dl("ICPC-Eval", "RUC-AIBOX/ICPC-Eval")

    print(f"\nAll done. Cache: {CACHE}")


if __name__ == "__main__":
    main()
