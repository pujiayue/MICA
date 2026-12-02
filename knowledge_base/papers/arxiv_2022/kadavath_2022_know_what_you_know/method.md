# Language Models (Mostly) Know What They Know — Method

## Method

**P(True) Confidence Metric**:
1. Generate K candidate answers A_1...A_K to question Q
2. For each A_i, prompt: 'Q: {Q}\nA: {A_i}\nIs the proposed answer correct? Yes or No'
3. P(True|A_i) = P(token 'Yes') / (P('Yes') + P('No'))
4. Final confidence = P(True|selected answer)

**Logits Entropy Alternative**:
Compute entropy of the logits at the answer token position:
  H = -sum(p_i * log(p_i)) for top-K logits
Low entropy → high confidence (model assigns probability mass to few tokens)
High entropy → uncertain (flat distribution across many tokens)

**MICA Integration**:
LogitsEntropyProbe computes H at each step. When H > threshold (e.g., 3.0 nats), the agent is uncertain about its action choice. Combined with overconfident token selection (argmax despite high entropy) → overconfident_hallucination error type.

Threshold calibration from this paper: well-calibrated models have H < 2.0 at confident correct answers; H > 3.5 at uncertain incorrect ones.
