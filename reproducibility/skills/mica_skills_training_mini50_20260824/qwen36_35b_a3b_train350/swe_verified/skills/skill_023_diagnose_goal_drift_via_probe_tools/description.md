# diagnose_goal_drift_via_probe_tools (v1.0)

**Applicable error types**: ['goal_drift']

## Trigger Keywords

- goal_drift
- shortcut reasoning
- attention_to_goal
- hidden_state_norm
- probe
- trajectory

## Gotchas

- The NOPE label contradicts its own non-applicability reasoning, so the proposal is ADD by contract.
- The skill description explicitly requires performing an exploratory analysis on a specific step ID using probe tools, but the current context provides only a terminal output and a file view for a scikit-learn issue.
- The skill was triggered for behavioral error type 'goal_drift'. You MUST include 'goal_drift' in the applicable_error_types list so future trajectories of the same type are matched to this skill.
- The probe tools (get_attention_to_goal, get_hidden_state_norm, get_logits_entropy) are not standard debugging tools but are specific to this analysis framework. They must be used exactly as named.
- The analysis must compare against similar successful trajectories to diagnose 'shortcut reasoning' or 'goal drift', which requires access to a trajectory database or similar context not always present in the immediate prompt.

## Analysis Procedure

1. Identify the step ID associated with the goal_drift error (e.g., '2f99c8cf-0233-4064-aebc-4310c43ea07c').
2. Use the 'get_attention_to_goal' tool at the identified step to measure attention distribution between the goal and the last tool.
3. Use the 'get_hidden_state_norm' tool to compute anomaly scores and layer norms, looking for deviations from typical patterns.
4. Use the 'get_logits_entropy' tool to assess the model's confidence and entropy at the step.
5. Compare these metrics against those from similar successful trajectories to identify anomalies indicative of 'shortcut reasoning' or 'goal drift'.
6. If the metrics show significant deviation (e.g., low attention to goal, high anomaly score, unexpected entropy), diagnose the root cause as goal drift.
7. Formulate a corrective feedback that addresses the root cause, ensuring that the fix aligns with the expected behavior of the system.

## Tool Calls

get_attention_to_goal, get_hidden_state_norm, get_logits_entropy

## Success Criteria

The analysis correctly identifies the root cause of the goal_drift error by comparing probe metrics against successful trajectories, and the corrective feedback addresses the root cause without masking it with superficial fixes.

