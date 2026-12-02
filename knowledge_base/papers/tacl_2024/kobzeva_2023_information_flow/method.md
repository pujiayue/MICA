# Lost in the Middle: How Language Models Use Long Contexts — Method

## Method

**Positional Attention Bias**:
Attention weight as function of position follows U-shape:
  A(first 20%) ≈ 0.35  (strong attention to start)
  A(middle 60%) ≈ 0.15  (weak attention to middle)
  A(last 20%) ≈ 0.50  (strongest attention to recent context)

**MICA Agent Application**:
When agent trajectory is long (>20 steps):
- Task description (step 0) gets high attention (start)
- Critical intermediate findings (steps 10-15) get LOW attention (middle)
- Recent failed attempts (steps 18-20) get high attention (end)

This explains why agents repeat failed approaches — they attend to recent failures
but forget middle context insights.

Feedback strategy: explicitly repeat key findings at the END of the feedback message
(not just the beginning) to maximize attention in next execution.
