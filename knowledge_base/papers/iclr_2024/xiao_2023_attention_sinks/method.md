# Efficient Streaming Language Models with Attention Sinks — Method

## Method

**Attention Sink Detection**:
attention_to_first = A[:, :, :, 0].mean()  # attention weight to position 0
If attention_to_first > 0.3 in many heads → attention sink phenomenon

**Anomalous Sink Behavior in Agent Errors**:
Normal: attention sink = 0.2-0.4 (sink absorbs excess attention without semantic meaning)
Error signal: attention_to_sink > 0.6 → model is 'dumping' attention heavily
This means model is NOT attending to any meaningful tokens → random action selection

**MICA AttentionProbe Interpretation**:
goal_attention_ratio = mean(A[action, goal_tokens]) / mean(A[action, all])
Low goal_attention_ratio is meaningful only when attention_to_first is NOT anomalously high.
If attention_to_first > 0.5: attention is dumped to sink, not misallocated → different fix:
Feedback should restart the agent's context window (summarize and re-prompt).
