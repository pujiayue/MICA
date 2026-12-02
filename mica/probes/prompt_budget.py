"""Bound only MI probe context to the dedicated hook server's context window.

This never changes the task shown to the Act Agent or an error locator.  Long
SWE-bench issue bodies can exceed the 8k-token direct HookLLM capacity even
though the Act endpoint accepts much longer contexts.
"""

MAX_PROBE_GOAL_CHARS = 12_000
GOAL_HEAD_CHARS = 8_000
GOAL_TAIL_CHARS = 3_000


def mi_probe_goal_excerpt(goal: str) -> str:
    if len(goal) <= MAX_PROBE_GOAL_CHARS:
        return goal
    return (
        goal[:GOAL_HEAD_CHARS]
        + "\n[Middle of long issue omitted only in MI probe context.]\n"
        + goal[-GOAL_TAIL_CHARS:]
    )
