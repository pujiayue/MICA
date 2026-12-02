# Interpreting GPT: the Logit Lens — Method

## Method

**Logit Lens Computation**:
  pred_l = softmax(layer_norm(h_l) · W_U)
where h_l is the residual stream at layer l, W_U is the unembedding matrix.

**Layer-wise Entropy Tracking**:
  H_l = -sum(pred_l * log(pred_l))
Low entropy at early layers → model already confident early
High entropy at late layers → model uncertain until final layer

**MICA Application (LogitsEntropyProbe)**:
The current LogitsEntropyProbe computes H at final layer only (via vLLM logprobs=50).
Extension: compute H at intermediate layers using vLLM-Hook hidden state server.
Rapid entropy drop at layer ~12 (early) → confident but potentially shallow reasoning
→ flag as potential overconfident_hallucination.
Entropy stays high until layer ~28 → deep deliberation → lower hallucination risk.
