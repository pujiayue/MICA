# ReAct: Synergizing Reasoning and Acting in Language Models — Method

## Method

**ReAct Trajectory Format**:
  Thought_t: [reasoning about current state and next action]
  Act_t: [action to take]
  Obs_t: [environment feedback]

**Common Failure Modes Identified**:
1. Repetitive Action Loop: agent repeats same action 3+ times
   → Logits: high probability on previously-used action tokens
   → Fix: add 'already tried' context to system prompt
2. Irrelevant Focus: agent attends to irrelevant parts of observation
   → Attention: goal_attention_ratio < 0.5
   → Fix: summarize and emphasize task goal in feedback
3. Premature Stopping: agent outputs DONE before task complete
   → Logits: high entropy on action type, overconfident on DONE
   → Fix: require explicit verification step before DONE

**MICA Error Type Mapping**:
- Repetitive action → copy_suppression_failure
- Irrelevant focus → attention_misallocation
- Premature stopping → overconfident_hallucination
