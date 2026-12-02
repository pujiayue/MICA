# Learning to Generate Explanations from Neural Networks with Reinforcement Learning — Method

## Method

**Contrastive Explanation Structure**:
'The model chose A instead of B because [feature differences]'

**Contrastive Feature Analysis**:
1. Identify foil (what should have been done): foil = successful action
2. Compare features: fail_features vs success_features
3. Report top-K differing features with magnitude

**MICA ContrastiveMemory Integration**:
compare_step_internals() computes DiffReport:
  attn_diff = fail_attn - success_attn  (by head)
  logit_diff = fail_logits - success_logits  (by token)
  hidden_diff = cosine_sim(fail_hs, success_hs)  (by layer)

Convert to natural language: 'Compared to the successful trajectory:
- Attention to goal tokens is 0.3 lower (you are less focused on the task)
- Logit entropy is 1.2 nats higher (you are less certain about the action)
→ Recommended: re-read the issue description before taking this action.'
