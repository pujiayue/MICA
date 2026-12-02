# Large Language Model-Based Agents for Software Engineering: A Survey — Method

## Method

**Failure Taxonomy (3 levels)**:
L1 Task-level: final answer is wrong despite correct intermediate steps
L2 Step-level: specific action is wrong (most common, ~60% of failures)
  - 2a: wrong tool selection
  - 2b: wrong tool arguments
  - 2c: misinterpretation of tool output
L3 Observation-level: model hallucinates observation content

**Compounding Error Pattern**:
Early error at step t → cascades to steps t+1...T
Probability of cascade: P(cascade | early_error) ≈ 0.73 (from 300 analyzed trajectories)

**MICA Integration**:
This taxonomy aligns with MICA's error localization approach:
- AgentTracer v2 localizes the earliest wrong step (earliest L2 error)
- CA MI analysis determines the error sub-type (2a/2b/2c)
- Feedback addresses the specific sub-type
