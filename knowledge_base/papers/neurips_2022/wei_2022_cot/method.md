# Chain-of-Thought Prompting Elicits Reasoning in Large Language Models — Method

## Method

**CoT Prompting Format**:
Few-shot examples include: [Question] → [Reasoning steps] → [Answer]
Zero-shot CoT: append 'Let's think step by step.' to any question.

**Failure Modes in Multi-Step CoT**:
1. Error propagation: wrong intermediate step → cascading errors
2. Step skipping: model jumps over crucial steps when confident
3. Anchoring: early CoT choice anchors all subsequent reasoning

**MICA Agent Thought Analysis**:
When analyzing agent 'thought' at error step:
1. Count reasoning steps in thought: fewer than 3 for complex task → step skipping
2. Check if thought references prior observations: missing reference → anchoring
3. Check if thought contains explicit verification → no verification → risk of error prop.
Map to error types: step_skipping → planning_failure, anchoring → attention_misallocation
