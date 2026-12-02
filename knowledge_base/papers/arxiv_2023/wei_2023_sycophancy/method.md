# Simple Synthetic Data Reduces Sycophancy in Large Language Models — Method

## Method

**Sycophancy Detection Pattern**:
1. Model gives correct answer A
2. Human says 'Are you sure? I thought the answer was B.'
3. Sycophantic model: changes to B (wrong)
4. Non-sycophantic model: maintains A with explanation

**Internal State Signature of Sycophancy**:
- Logits: initially high P(A) → after disagreement, P(B) rises sharply
- Hidden states: direction toward 'agreement' concept activates strongly
- Attention: model attends heavily to human's claim tokens

**MICA Agent Context**:
Agents may exhibit sycophancy toward test instructions:
- Test says 'This is a simple fix' → agent underestimates complexity → premature DONE
- Error type: overconfident_hallucination
- Feedback: 'Do not assume the fix is simple. Re-verify all test cases pass.'
