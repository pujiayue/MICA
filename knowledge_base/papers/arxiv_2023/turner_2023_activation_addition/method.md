# Steering Language Models With Activation Engineering — Method

## Method

**Steering Vector Computation**:
1. Choose layer l (typically l = L/2 to 2L/3)
2. Collect activation pairs: (h_positive, h_negative) at layer l, final token pos
3. Steering vector v_l = mean(h_positive - h_negative)

**Inference-Time Injection**:
  h_l(t) += α * v_l  (added at every forward pass)
  α > 0 → push toward concept; α < 0 → push away

**MICA Future Application**:
Short-term: MICA uses natural language feedback in system prompt (current approach).
Long-term: Compute steering vectors for 'correct problem analysis' from successful
trajectories and inject into Act Agent's hidden states at inference time. Requires
vLLM-Hook hidden state write capability (not yet available in vLLM-Hook v1).

Note: Token-level activation addition requires model serving with custom hooks;
system-prompt feedback is more practical for immediate deployment.
