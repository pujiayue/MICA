# attention_sink_root_cause_localization_variant_2 (v1.0)

**Applicable error types**: ['attention_sink']

## Trigger Keywords

- attention_sink
- agent incorrectly hypothesized
- modified ... but the actual bug is in
- unrelated to the root cause
- would break legitimate
- revert that change and investigate
- incorrectly reset
- state corruption
- unpickling
- __setstate__

## Gotchas

- The agent's modification might seem to fix the immediate symptom or error message, but it is likely a side-effect fix that breaks other functionality (e.g., legitimate unit sharing). Do not accept fixes that modify unrelated components (like `set_units`) to solve a problem in a different component (like `stackplot` or `twinx` rendering).
- The error might be a system-level issue (e.g., file permission error Errno 13) rather than a reasoning error. However, if the error type is 'attention_sink', the root cause is still likely a reasoning failure where the agent lost focus on the actual bug, possibly due to state corruption during unpickling or state restoration. Distinguish between the surface error and the underlying reasoning failure.
- Shared axes and twin axes interactions are complex. Changes to axis properties (like units) can have unintended side effects on shared axes. Always verify that a fix does not break shared axis behavior.
- The agent might get stuck in a loop of modifying the same file or component. Look for evidence of 'attention sink' where the agent's attention is stuck on a wrong hypothesis.
- The fix should be in the component where the bug actually occurs (e.g., `stackplot` or shared axis update logic), not in a peripheral component (like `set_units`).

## Analysis Procedure

1. Identify the agent's current hypothesis and the modification it made. 2. Verify if the modification actually fixes the root cause or just a symptom. 3. Check if the modification breaks other functionality (e.g., shared axis behavior). 4. If the modification is incorrect, revert it. 5. Investigate the actual component where the bug occurs (e.g., `stackplot`, `twinx`, shared axis update). 6. Use probe tools (get_attention_to_goal, get_logits_entropy) to identify if the agent is stuck in an 'attention sink' (low attention to goal, high entropy, anomaly in hidden states). 7. Provide corrective feedback to redirect the agent to the correct component. 8. Validate the fix by running the test suite and ensuring no regressions.

## Tool Calls

get_attention_to_goal, get_logits_entropy

## Success Criteria

The agent correctly identifies the root cause in the actual buggy component (e.g., `stackplot` or shared axis update) and provides a fix that resolves the issue without breaking other functionality. The attention to goal should increase, and the entropy should decrease, indicating the agent has refocused on the correct hypothesis.

