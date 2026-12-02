# cot_unfaithfulness_diagnostic (v1.0)

**Applicable error types**: ['cot_unfaithfulness', 'early_commitment']

## Trigger Keywords

- high entropy
- low top1 probability
- exploring multiple potential solutions
- failed to correctly trace
- reasoning inconsistent with actions
- wrong root cause
- failed to connect

## Gotchas

- High entropy alone does not indicate failure; it may indicate genuine uncertainty in ambiguous cases.
- Low top1 probability is not always a failure; it may reflect the model's correct assessment of multiple plausible paths.
- The model may have access to the necessary context but fail to connect it due to attention mechanisms or reasoning gaps.
- Chain-of-thought (CoT) may appear logical but diverge from actual code execution paths.
- The HTML writer may not call _set_col_formats() even if formats parameter is passed, due to implementation details not obvious from documentation.
- Naive analysts may assume high entropy = failure without checking if the model is actually exploring valid alternatives.

## Analysis Procedure

['1. Measure model entropy and top1 probability during the failure.', '2. If entropy > 2.0 and top1 < 0.3, suspect genuine uncertainty rather than early commitment.', "3. Compare the model's CoT reasoning with actual code execution paths.", '4. Identify if the model missed a critical implementation detail (e.g., function call chain, parameter passing).', '5. Check if the model had access to the necessary context but failed to connect it.', '6. Verify if the failure is due to reasoning inconsistency rather than lack of knowledge.', '7. Locate the specific code path that was missed (e.g., st_html.py, _set_col_formats() call).']

## Tool Calls

get_attention_to_goal, get_logits_entropy

## Success Criteria

Entropy > 2.0 AND top1 < 0.3 AND CoT reasoning diverges from actual code execution path

