# verify_exploratory_stability (v1.0)

**Applicable error types**: ['context_ignorance']

## Analysis Procedure

1. Check if the provided failure context explicitly mentions 'probe metrics', 'attention_to_goal', 'logits_entropy', or 'internal state'.
2. If these terms are present, verify that the context includes or references the specific metrics needed (attention_to_goal, logits_entropy, top-1 prediction confidence, anomaly score, hidden state norms).
3. If the metrics are present, analyze the values: low attention_to_goal and high entropy indicate lack of focus and heuristic-based behavior.
4. If the metrics are NOT present in the context, this skill is NOT applicable, even if the error type is 'context_ignorance'. The skill requires internal probe data which is not available in standard action logs.
5. If applicable, use the 'get_attention_to_goal' and 'get_logits_entropy' tools to retrieve the actual values if they are not provided in the text.
6. Conclude that the agent failed due to context_ignorance if the metrics show low focus and high uncertainty, and the agent proceeded with incorrect edits without verification.

## Tool Calls

get_attention_to_goal, get_logits_entropy

## Success Criteria

The analysis correctly identifies that the agent's internal state (low attention_to_goal, high logits_entropy) indicates a lack of focus on the specific goal, leading to context_ignorance. The skill is only considered successfully applied if the internal metrics were available and analyzed, or if the absence of metrics was correctly noted as a limitation.

