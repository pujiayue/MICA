# attention_sink_root_cause_localization_variant_3 (v1.0)

**Applicable error types**: ['attention_sink']

## Trigger Keywords

- attention_sink
- stuck
- looping
- repetitive
- high anomaly score
- low attention to goal
- superficial fix
- silently ignore
- try-except
- root cause
- collection logic
- pytest
- import error

## Gotchas

- The NOPE label contradicted its own non-applicability reasoning, so the proposal is ADD by contract. The current failure context shows the agent is in the middle of a debugging trajectory (Step 148-149) involving `pytest` source code (`_pytest/python.py`). The agent is inspecting a method `_mount_obj_if_needed`. The skill `attention_sink_root_cause_localization` is designed for a specific scenario: identifying an 'attention_sink' error where the agent gets stuck, has high anomaly scores, low attention to goal, and applies a superficial fix (e.g., wrapping in try-except) that hides the real bug. The key insight is that the agent is not actually stuck in a loop but is in a debugging trajectory, and the 'attention_sink' label is a misnomer for the behavioral pattern of getting distracted by a superficial fix. The skill must be triggered for behavioral error type 'attention_sink' to match future trajectories of the same type.
- Naive analysts might focus on the 'attention_sink' label and assume the agent is stuck in a loop, but the actual issue is a superficial fix that hides the root cause. The agent is not stuck but is applying a fix that doesn't address the underlying problem. The skill must distinguish between a true attention sink (stuck in a loop) and a superficial fix (applying a fix that hides the bug).
- The probe results show high anomaly scores and low attention to goal, which are typical of attention sinks, but the actual issue is a superficial fix. The skill must use these probe results to identify the pattern of a superficial fix rather than a true attention sink.
- The skill must be triggered for behavioral error type 'attention_sink' so future trajectories of the same type are matched to this skill, even if the actual issue is a superficial fix.

## Analysis Procedure

1. Identify the error type as 'attention_sink' based on the NOPE label or failure observation. 2. Check the probe results for high anomaly scores (e.g., >0.4) and low attention to goal (e.g., <0.2). 3. Inspect the agent's recent actions to see if it applied a superficial fix (e.g., wrapping a call in a try-except block) that hides the real bug. 4. Verify that the superficial fix does not address the root cause by checking the code changes and the error message. 5. Identify the root cause by analyzing the code and the error message, focusing on the logic that leads to the error. 6. Formulate a corrective feedback that addresses the root cause, not the superficial fix. 7. Validate the corrective feedback by ensuring it fixes the root cause and does not hide real bugs.

## Tool Calls

get_attention_to_goal, get_logits_entropy

## Success Criteria

The analysis correctly identifies the root cause of the failure, which is not addressed by the superficial fix. The corrective feedback addresses the root cause and does not hide real bugs. The probe results show high anomaly scores and low attention to goal, indicating an attention sink pattern. The final success is true, indicating the corrective feedback fixes the failure.

