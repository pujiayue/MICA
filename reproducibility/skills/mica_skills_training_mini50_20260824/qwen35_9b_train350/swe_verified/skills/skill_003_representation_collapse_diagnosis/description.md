# representation_collapse_diagnosis (v1.0)

**Applicable error types**: ['representation_collapse']

## Trigger Keywords

- repetitive loop
- cycling
- stuck
- cd cat ls
- high attention to last tool
- low top-1 probability

## Gotchas

- High attention to goal (e.g., >0.5) can mask representation_collapse if the agent is fixated on a sub-goal rather than the main objective.
- Low top-1 probability alone does not indicate collapse; it may also indicate exploration or uncertainty in a valid decision space.
- Anomaly scores can be elevated due to environmental changes (e.g., new files, permissions) rather than agent looping.
- The agent may appear to be looping but is actually waiting for a tool response that never arrives (e.g., hanging process), which is a different failure mode.
- Shell command loops (cd, cat, ls) are often misdiagnosed as 'lack of planning' rather than 'representation_collapse' because the agent seems to be exploring the filesystem.

## Analysis Procedure

["1. Observe the agent's command history for repetitive patterns (e.g., >3 instances of cd, cat, ls without new context).", '2. Check probe metrics: get_attention_to_goal and get_attention_to_last_tool.', '3. If attention to last tool is high (>0.6) and attention to goal is moderate/low (<0.5), suspect representation_collapse.', '4. Verify top-1 probability: if low (<0.4), the model is uncertain, supporting the collapse hypothesis.', '5. Check anomaly score: if high (>3.0), it indicates deviation from expected behavior.', '6. Cross-check with get_hidden_state_norm to see if the hidden state is converging to a fixed point (low variance over time).', '7. If all above align, diagnose as representation_collapse and recommend intervention (e.g., reset context, change tool, or inject goal reminder).', "8. If attention to goal is high, consider 'goal fixation' instead of representation_collapse."]

## Tool Calls

get_attention_to_goal, get_logits_entropy

## Success Criteria

Attention to last tool > 0.6 AND attention to goal < 0.5 AND top-1 probability < 0.4 AND anomaly score > 3.0

