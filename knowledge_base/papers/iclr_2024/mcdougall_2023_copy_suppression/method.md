# Copy Suppression: Comprehensively Understanding an Attention Head — Method

## Method

**Copy Suppression Detection**:
1. Create test set: sequences where a token appears multiple times
2. For each repetition position, measure logit of repeated token before/after head L10.H7
3. Suppression score = P(token | without head) - P(token | with head)
4. High suppression score → head suppresses repeated token

**When Copy Suppression Fails (MICA Error Type)**:
If the agent repeats the same failed action without variation, copy suppression mechanism may be under-active. Symptoms:
- Agent calls the same tool multiple times with same arguments
- Logits show high probability on previously-failed actions
- AttentionProbe shows L10.H7 (or equivalent) has low activation

Error type: 'copy_suppression_failure' → feedback: explicitly list actions already tried
and instruct agent to try fundamentally different approaches.
