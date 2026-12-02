# Measuring Faithfulness in Chain-of-Thought Reasoning — Method

## Method

**Faithfulness Testing Protocol**:
1. Truncation test: generate CoT C, answer A. Then regenerate from prompt+C[:-k steps].
   If answer changes → those steps were causally important
2. Addition test: insert wrong reasoning step at position k, measure answer change rate
   High sensitivity → model uses reasoning; low sensitivity → post-hoc

**MICA Agent Application**:
When CA sees agent 'thought' at error step, do not assume thought explains action:
- Thought may be post-hoc rationalization of an incorrect memorized action
- Probe internal states directly (LogitsEntropyProbe) rather than trusting thought text
- If thought says 'I should edit file X' but entropy is high → thought is not faithful
- Report discrepancy: 'thought says X but internal uncertainty is high → overconfident'
