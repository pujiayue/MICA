# Autonomous Evaluation and Refinement of Digital Agents — Method

## Method

**GUARD Framework**:
1. Trajectory evaluation: critic model scores each step on 3 dimensions:
   - Goal progress: is the agent moving toward the task goal?
   - Action validity: is the action syntactically/semantically correct?
   - Observation use: is the agent correctly interpreting observations?
2. Error localization: first step with score < threshold = error_step
3. Feedback generation: step-specific critique + suggested action
4. Re-execution: agent replays from error_step with feedback

**Key Insight for MICA**:
Feedback specificity is critical:
- 'You made an error' → +2pp improvement
- 'At step 5, you chose the wrong directory' → +10pp improvement
- 'At step 5, you searched /src instead of /lib; next time check setup.py first' → +18pp

MICA's MI analysis enables the third level of specificity (pinpoint root cause + mechanism).
