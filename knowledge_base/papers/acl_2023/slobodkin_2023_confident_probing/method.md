# Curious Case of Hallucinations in Neural Machine Translation — Method

## Method

**Three-Signal Hallucination Detector**:
1. Attention Entropy: H_attn = -sum(a_ij * log(a_ij)) averaged over heads
   Threshold: H_attn > 0.8 * H_random → anomalous attention
2. Hidden State Norm: ||h_L|| at final layer
   Anomaly: norm < μ - 2σ or > μ + 2σ (computed over training set)
3. Logit Gap: P(top1) - P(top2) at output
   Small gap (< 0.05) → model is uncertain between two outputs

**MICA Application**:
Combine LogitsEntropyProbe + AttentionProbe + HiddenStateProbe to build a composite
hallucination score:
  hallucination_score = w1*H_attn + w2*(1/logit_gap) + w3*(|norm-μ|/σ)
where w1=0.4, w2=0.4, w3=0.2 (calibrated on SWE-bench failures)

If hallucination_score > 2.0 at step k → error_type = 'overconfident_hallucination'
