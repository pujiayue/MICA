"""Loads system prompts from docs/sys_prompts.md by section ID."""

import re
from functools import lru_cache
from pathlib import Path

_PROMPTS_FILE = Path(__file__).parent.parent.parent / "docs" / "sys_prompts.md"


@lru_cache(maxsize=None)
def _load_all_prompts() -> dict[str, str]:
    """Parse sys_prompts.md and index code blocks by section ID (e.g. §ACT-MAIN-01)."""
    text = _PROMPTS_FILE.read_text(encoding="utf-8")
    prompts: dict[str, str] = {}
    # Match section headers like: ### §ACT-MAIN-01：Act Agent 主系统提示
    section_pattern = re.compile(r"###\s+(§[\w-]+)[:：]")
    # Match fenced code blocks
    code_pattern = re.compile(r"```\n([\s\S]+?)```", re.MULTILINE)

    sections = list(section_pattern.finditer(text))
    for i, match in enumerate(sections):
        section_id = match.group(1)
        start = match.end()
        end = sections[i + 1].start() if i + 1 < len(sections) else len(text)
        section_text = text[start:end]
        code_blocks = code_pattern.findall(section_text)
        if code_blocks:
            prompts[section_id] = code_blocks[0].strip()
    return prompts


def load_prompt(prompt_id: str, **variables: str) -> str:
    """Load a prompt template by its ID and substitute variables.

    Args:
        prompt_id: Section ID from sys_prompts.md, e.g. "§ACT-MAIN-01"
        **variables: Variable substitutions for {{variable_name}} placeholders

    Returns:
        The prompt string with variables substituted.

    Raises:
        KeyError: If the prompt_id is not found.
    """
    prompts = _load_all_prompts()
    if prompt_id not in prompts:
        raise KeyError(f"Prompt '{prompt_id}' not found in sys_prompts.md. "
                       f"Available: {sorted(prompts.keys())}")
    prompt = prompts[prompt_id]
    for key, value in variables.items():
        prompt = prompt.replace(f"{{{{{key}}}}}", str(value))
    return prompt
