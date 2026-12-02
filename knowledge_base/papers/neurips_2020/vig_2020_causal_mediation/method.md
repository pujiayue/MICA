# Investigating Gender Bias in Language Models Using Causal Mediation Analysis — Method

## Method

**Natural Indirect Effect (NIE) Computation**:
- Treat each attention head / MLP as a 'mediator' M between input X and output Y
- NIE(M) = E[Y(X=x, M=M(x')) - Y(X=x, M=M(x))]
- High NIE → component M carries causal information

**MICA Application for Agent Error Analysis**:
When comparing a failed vs successful step, use NIE to identify which attention heads are responsible for the performance difference. High NIE heads at error step = causal components of the failure. Target these heads in feedback generation.
