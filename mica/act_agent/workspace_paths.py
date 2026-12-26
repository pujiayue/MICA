"""Translate transport-specific checkout roots in a derived redo prompt."""
import re


def rewrite_workspace_references(text: str, workspace: str, task_id: str) -> str:
    patterns = [
        r"/workspace/[A-Za-z0-9_.-]+",
        r"/[^\s\"'`]*?/overlay2/[0-9a-f]+(?:/diff/testbed)?",
    ]
    if task_id:
        patterns.append(
            r"/(?:[^/\s\"'`<>]+/)*image_(?:oci_)?"
            + re.escape(task_id) + r"_[A-Za-z0-9_.-]+"
        )
    for pattern in patterns:
        text = re.sub(pattern, lambda match: workspace, text)
    return text
