# verify_exploratory_stability (v1.0)

**Applicable error types**: ['other']

## Analysis Procedure

1. Identify the step in the trajectory where the probe metrics are available (e.g., Step 50 or later). 2. Extract the following metrics: attention_to_goal, logits_entropy, top-1 prediction confidence, anomaly score, and hidden state norms. 3. Check if attention_to_goal is > 0.08 (indicates goal focus). 4. Check if logits_entropy is high (> 0.9) but top-1 prediction confidence is also high (> 0.75), indicating exploration with confidence. 5. Verify that anomaly score is 0.0 and hidden state norms are stable (no spikes or drops). 6. If all conditions are met, classify the step as a 'normal exploratory phase or verification step' and not a failure. 7. If any condition fails (e.g., attention_to_goal < 0.08, anomaly score > 0, or hidden state norms unstable), re-evaluate for potential failure modes (e.g., hallucination, goal drift).

## Tool Calls

get_attention_to_goal, get_logits_entropy, get_hidden_state_norm

## Success Criteria

The step is correctly classified as non-failing if: attention_to_goal > 0.08, logits_entropy > 0.9, top-1 prediction confidence > 0.75, anomaly score = 0.0, and hidden state norms are stable. This indicates the agent is in a stable, exploratory state rather than a failure state.

