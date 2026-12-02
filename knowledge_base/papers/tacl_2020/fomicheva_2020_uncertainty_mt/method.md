# Unsupervised Quality Estimation for Neural Machine Translation — Method

## Method

**Token-Level Quality Signal**:
H_t = -sum_{k=1}^{V} p_t(k) * log(p_t(k))  [full vocabulary entropy]

In practice (MICA uses logprobs=50):
H_approx = -sum_{k=1}^{50} p_t(k) * log(p_t(k))  [top-50 approximation]
Correction: H_approx underestimates true entropy by ~log(V/50) ≈ 3.6 nats

**Step-Level Entropy (MICA)**:
Since MICA probes at step level (not token level), aggregate:
H_step = mean(H_t for t in action_tokens)  [tokens of the agent's action text]

**Calibration**:
From 355 labeled steps in train_labeled.jsonl:
- Error steps: H_step ≈ 2.8 nats (mean), σ=0.9
- Success steps: H_step ≈ 1.9 nats (mean), σ=0.7
Optimal threshold: H_step > 2.4 → 68% precision, 55% recall for error detection
