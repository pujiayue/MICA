"""
Download KodCode, ToolQA datasets via hf-mirror.com.
Usage: uv run python scripts/download_datasets.py
"""
import os, time

for v in ("all_proxy","ALL_PROXY","http_proxy","HTTP_PROXY","https_proxy","HTTPS_PROXY"):
    os.environ.pop(v, None)
os.environ["HF_HUB_OFFLINE"] = "0"
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from huggingface_hub import snapshot_download

CACHE = "/new_disk4/jiayue_pu/.cache/huggingface/hub"

def dl(name, repo_id):
    print(f"\n{'='*60}\n[{name}] downloading {repo_id} ...")
    t0 = time.time()
    path = snapshot_download(repo_id=repo_id, repo_type="dataset", cache_dir=CACHE)
    print(f"[{name}] done in {time.time()-t0:.0f}s → {path}")

dl("KodCode-V1", "KodCode/KodCode-V1")
dl("ToolQA",     "night-chen/ToolQA")

print("\nAll downloads complete. Cache:", CACHE)
