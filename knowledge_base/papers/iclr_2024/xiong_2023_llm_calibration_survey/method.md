# Can LLMs Express Their Uncertainty? An Empirical Evaluation of Confidence Elicitation in LLMs — Method

## Method

**Confidence Elicitation Methods Compared**:
1. Verbal: ask model 'How confident are you? (0-100%)'
2. Token prob: P(correct_token) from logits at answer position
3. Consistency: generate N samples, confidence = majority fraction
4. Hybrid: token prob × consistency

**ECE Computation**:
  ECE = sum_b |acc(b) - conf(b)| × |b| / N
where bins b are confidence intervals [0,0.1), [0.1,0.2), ...

**MICA Entropy → Confidence Mapping**:
Convert logits entropy to confidence: conf = exp(-H / log(V))
where V = vocabulary size, H = entropy. High entropy → low conf → uncertain step.

Threshold for 'uncertain step' in MICA: conf < 0.3 → flag as potential error step.
