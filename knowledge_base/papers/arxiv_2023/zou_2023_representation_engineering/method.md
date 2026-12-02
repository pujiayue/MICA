# Representation Engineering: A Top-Down Approach to AI Transparency — Method

## Method

**Concept Direction Extraction**:
1. Create paired stimuli: [concept-present, concept-absent] prompts
   e.g., [honest statement, deceptive statement]
2. Extract hidden states h_l for both at layer l, token position t
3. Compute direction: d_l = mean(h_positive) - mean(h_negative)
4. Normalize: d_l /= ||d_l||

**Concept Monitoring (Probing)**:
  P(concept | h) = sigmoid(h · d_l + b)
where b is calibrated on held-out set.

**Activation Steering**:
  h_l' = h_l + α * d_l  (inject concept at inference time)

**MICA Application**:
Extract 'planning confidence' direction:
- positive: steps where agent correctly identifies next action
- negative: steps where agent is confused about approach
Use as HiddenStateProbe signal: low planning_confidence_score → analysis_failure type
