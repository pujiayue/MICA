# Locating and Editing Factual Associations in GPT — Method

## Method

**Causal Tracing Protocol**:
1. Run model cleanly on prompt S = 'The Eiffel Tower is in' → records all hidden states h_l,t
2. Corrupt subject tokens (add Gaussian noise to embeddings) → model outputs wrong answer
3. Restore individual hidden states h_l,t one at a time → measure recovered probability
4. 'Indirect Effect' = P(correct | restore h_l,t) - P(correct | corrupted)
5. High indirect effect at (l, t_last_subject) → that MLP stores the fact

**MICA Application**:
Use hidden state probing at the last subject token position to detect when the agent model has 'forgotten' or misrepresented factual information about the task. Compare hidden state similarity between successful and failed trajectories at the step where the error occurs.

```python
# HiddenStateProbe application
hs = probe_server.get_hidden_states(token_position=-1, layers=[12, 16, 20])
# Compare with success_entry.internal_states from ContrastiveMemory
similarity = cosine_sim(hs[layer], success_hs[layer])
if similarity < 0.7:
    error_type = 'factual_hallucination'
```
