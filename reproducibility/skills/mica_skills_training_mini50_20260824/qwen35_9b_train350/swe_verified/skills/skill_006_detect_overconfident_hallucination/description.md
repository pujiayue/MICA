# detect_overconfident_hallucination (v1.0)

**Applicable error types**: ['overconfident_hallucination']

## Trigger Keywords

- overconfident_hallucination
- hidden state anomaly
- mismatch between internal representation and actual environment

## Gotchas

- High attention_to_goal scores can mask hallucination if hidden state norm is ignored
- Test suite passing after hallucinated fixes is a false positive indicator of success
- Agent may hallucinate new test files that don't exist in the environment
- Tracebacks may appear to be from real files but reference hallucinated paths
- Hidden state anomaly is the primary indicator, not the attention score

## Analysis Procedure

['1. Calculate attention_to_goal to assess if the agent focused on the goal.', '2. Calculate hidden_state_norm to detect internal representation mismatch.', '3. If hidden_state_norm > 2.0, flag overconfident_hallucination.', "4. Verify if agent created new test files that don't exist in the environment.", '5. Check Tracebacks for hallucinated file paths or non-existent methods.', '6. Confirm if test suite passing is due to hallucinated fixes or real fixes.']

## Tool Calls

get_attention_to_goal, get_hidden_state_norm

## Success Criteria

hidden_state_norm > 2.0 AND attention_to_goal > 0.5

