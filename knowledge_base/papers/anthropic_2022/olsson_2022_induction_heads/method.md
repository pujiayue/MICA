# In-context Learning and Induction Heads — Method

## Method

**Induction Head Detection**:
1. Create a repeated token sequence: [A][B][...][A][B] where [A][B] appears twice
2. Compute attention patterns on the second [B] — an induction head attends strongly    to the first [B] (one position after the previous [A])
3. Compute 'induction score' = mean attention to the correct offset token

**vLLM-Hook Application**:
- Extract attention matrices for each layer/head via Hook server (port 8011)
- For each step in the agent trajectory, compute induction score on the instruction   tokens vs action tokens
- Low induction score on goal tokens → the model is not properly copying/matching   previous successful actions → indicates in-context reasoning failure

**MICA Probe Code**:
```python
# Pseudo-code for induction head detection
attn = probe_server.get_attention(layer=8, head=3)  # typical induction head
goal_positions = find_goal_token_positions(tokens)
induction_score = attn[current_pos, goal_positions].mean()
if induction_score < 0.15:
    error_type = 'in_context_reasoning_failure'
```
