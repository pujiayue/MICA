#!/usr/bin/env python3
"""
sanitize_skills_library.py — 使用 GPT-5.5 将 moto/AWS 专有词汇泛化

用法:
    uv run python scripts/sanitize_skills_library.py \
        --input  experiments/final_3layer/data/skills/library_swegym.json \
        --output experiments/final_3layer/data/skills/library_swegym_sanitized.json
"""

import argparse
import json
import os
import sys
import copy

# ── 清除代理，避免 aigcbest 请求被拦截 ──────────────────────────────────────
for _var in ("all_proxy", "http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY"):
    os.environ.pop(_var, None)
os.environ["no_proxy"] = "localhost,127.0.0.1"

# 离线模式（不触发 HF 下载）
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from openai import OpenAI

# ── API 配置（从 config.yaml 读取 locator_strong 字段） ─────────────────────
import pathlib, yaml  # noqa: E402

_CONFIG_PATH = pathlib.Path(__file__).parent.parent / "experiments" / "final_3layer" / "config.yaml"

def load_api_config() -> dict:
    with open(_CONFIG_PATH) as f:
        cfg = yaml.safe_load(f)
    return cfg["llm"]["locator_strong"]

# ── System prompt ────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are rewriting a software engineering skill to be domain-agnostic.

RULES:
1. Replace ALL domain-specific terms with generic equivalents:
   - "responses.py", "moto", "getmoto" → "the mock/service layer module"
   - "DynamoDB", "S3", "IAM", any AWS service name → "the data store" / "the external service"
   - "boto", "boto3" → "the SDK client"
   - "AWS", "Amazon" → "the external service provider"
   - Any specific library/repo name (e.g. moto, boto) → generic description of its role
2. Keep the REASONING PATTERN intact (the WHY and HOW), only change domain-specific nouns.
3. The rewritten skill should make sense to a Django or Sphinx developer who has never used AWS.
4. Keep the structure: same fields, same length approximately.
5. Do NOT change the skill name (the "name" field).

Return ONLY the rewritten JSON object with the same top-level keys as input (name, document, content, actions, metadata, gotchas).
Do not wrap it in markdown code fences. Output raw JSON only."""

# ── 泛化单条 skill ────────────────────────────────────────────────────────────
def sanitize_skill(client: OpenAI, model: str, skill: dict, max_tokens: int = 4096) -> dict:
    """调用 LLM 对 skill 做泛化，失败时返回原始内容。最多重试2次（每次增加 max_tokens）。"""
    # 只传 document + content + gotchas，避免 tokens 浪费在 metadata 上
    payload = {
        "name": skill["name"],
        "document": skill.get("document", ""),
        "content": skill.get("content", ""),
        "actions": skill.get("actions", []),
        "gotchas": skill.get("gotchas", []),
    }
    user_msg = json.dumps(payload, ensure_ascii=False)

    for attempt, mt in enumerate([max_tokens, max_tokens * 2], start=1):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.0,
                max_tokens=mt,
            )
            raw = resp.choices[0].message.content
            if not raw or not raw.strip():
                raise ValueError(f"Empty response (attempt {attempt}, max_tokens={mt})")
            raw = raw.strip()

            # 去掉可能存在的 markdown 围栏
            if raw.startswith("```"):
                lines = raw.splitlines()
                # 找到结束围栏
                end = len(lines) - 1
                while end > 0 and lines[end].strip() in ("```", ""):
                    end -= 1
                raw = "\n".join(lines[1:end+1])

            rewritten = json.loads(raw)

            # 合并回原始 skill（保留 metadata 不变）
            result = copy.deepcopy(skill)
            for key in ("document", "content", "actions", "gotchas"):
                if key in rewritten:
                    result[key] = rewritten[key]
            return result

        except Exception as exc:
            print(f"  [WARNING] Attempt {attempt} failed for '{skill['name']}': {exc}", file=sys.stderr)
            if attempt == 2:
                print(f"  [ERROR] Giving up on '{skill['name']}', keeping original.", file=sys.stderr)
                return skill  # 保留原始内容


# ── 打印 before/after 对比 ────────────────────────────────────────────────────
def print_diff(skill_name: str, before: dict, after: dict) -> None:
    print(f"\n{'='*70}")
    print(f"  Skill: {skill_name}")
    print(f"{'='*70}")
    print("  [BEFORE] document (前60字符):")
    print(f"    {before.get('document','')[:200]}")
    print("  [AFTER]  document (前60字符):")
    print(f"    {after.get('document','')[:200]}")
    print("  --- content 前200字符 ---")
    print(f"  BEFORE: {before.get('content','')[:200]}")
    print(f"  AFTER : {after.get('content','')[:200]}")


# ── 主流程 ────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Sanitize skills library using LLM")
    parser.add_argument(
        "--input",
        default="experiments/final_3layer/data/skills/library_swegym.json",
        help="输入 JSON 文件路径",
    )
    parser.add_argument(
        "--output",
        default="experiments/final_3layer/data/skills/library_swegym_sanitized.json",
        help="输出 JSON 文件路径",
    )
    args = parser.parse_args()

    # 读取 API 配置
    api_cfg = load_api_config()
    model = api_cfg["model"]
    base_url = api_cfg["base_url"]
    api_key = api_cfg["api_key"]

    print(f"[INFO] 使用模型: {model}  base_url: {base_url}")

    client = OpenAI(api_key=api_key, base_url=base_url)

    # 读取 skill library
    with open(args.input, encoding="utf-8") as f:
        library = json.load(f)

    skills = library["skills"]
    print(f"[INFO] 共 {len(skills)} 条 skill，开始泛化...")

    sanitized_skills = []
    for i, skill in enumerate(skills, 1):
        name = skill["name"]
        print(f"\n[{i}/{len(skills)}] 处理: {name}")
        sanitized = sanitize_skill(client, model, skill)
        print_diff(name, skill, sanitized)
        sanitized_skills.append(sanitized)

    # 组装输出
    output_library = copy.deepcopy(library)
    output_library["skills"] = sanitized_skills

    # 写入输出文件
    out_path = pathlib.Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output_library, f, ensure_ascii=False, indent=2)

    print(f"\n[DONE] 清洗完成，输出写入: {out_path}")


if __name__ == "__main__":
    main()
