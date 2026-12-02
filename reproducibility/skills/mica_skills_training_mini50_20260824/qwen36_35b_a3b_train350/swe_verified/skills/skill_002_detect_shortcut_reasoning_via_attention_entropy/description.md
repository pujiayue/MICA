# detect_shortcut_reasoning_via_attention_entropy (v1.0)

**Applicable error types**: ['shortcut_reasoning']

## Analysis Procedure

['1. **Identify the Error Context**: Note the file and function where the error is raised (e.g., `image.py` in `imshow`).', "2. **Check Agent's Focus**: Use `get_attention_to_goal` to see if the agent is focusing on the core problem or distracted by surface-level cues (e.g., the file being edited). A score < 0.2 suggests distraction.", "3. **Assess Uncertainty**: Use `get_logits_entropy` to measure the agent's uncertainty. A score > 1.5 suggests high uncertainty, indicating the agent is not confident in its reasoning.", '4. **Trace the Root Cause**: Manually or via code analysis, trace the error back to its origin. Determine if the error is in the called function or a dependency (e.g., `LogNorm` in `colors.py` vs `imshow` in `image.py`).', '5. **Verify Fix Semantics**: Ensure the proposed fix addresses the root cause, not just the symptom. If the agent is editing the wrong file, flag this as a shortcut reasoning error.', '6. **Confirm with Tests**: Run the test suite. If tests pass but the root cause was not addressed, the fix is likely superficial or the tests are insufficient.']

## Tool Calls

get_attention_to_goal, get_logits_entropy

## Success Criteria

Attention to goal < 0.2 AND logits entropy > 1.5 indicates shortcut reasoning. The agent should be redirected to investigate the root cause module (e.g., `colors.py`) rather than the surface-level file (e.g., `image.py`).

