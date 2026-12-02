# nitpick_literal_false_positive (v1.0)

**Applicable error types**: ['early_commitment']

## Trigger Keywords

- nitpick
- Literal
- py:class
- cross-reference
- missing reference
- typing.Literal

## Gotchas

- The bug manifests as a nitpick warning (missing reference), but the root cause is in the cross-reference resolver (nitpick.py), not the AST parser (python.py).
- Modifying the AST unparser or parser to handle ast.Constant nodes is a superficial fix that does not address the nitpick extension's incorrect flagging of literal values as class references.
- The error type 'early_commitment' is triggered by the agent's premature attempt to fix the issue in the wrong file, but the actual failure is a logical error in the nitpick extension's handling of typing.Literal annotations.
- Do not focus on the AST parsing logic; focus on the cross-reference resolution logic that processes py:class targets.

## Analysis Procedure

1. Identify the error message or warning related to 'nitpick' and 'Literal' values being flagged as missing references.
2. Locate the cross-reference resolver logic in sphinx/util/nitpick.py or the relevant resolver that processes py:class targets.
3. Inspect how the resolver handles values inside typing.Literal annotations.
4. Verify that the resolver incorrectly treats literal values (e.g., 'string') as py:class references.
5. Modify the resolver to explicitly skip or ignore values inside typing.Literal annotations, preventing them from triggering cross-reference resolution.
6. Test the fix to ensure that literal values no longer trigger nitpick warnings while maintaining correct behavior for other references.

## Tool Calls

get_attention_to_goal, get_logits_entropy

## Success Criteria

The nitpick extension no longer flags literal values inside typing.Literal annotations as missing py:class references. The fix is localized to the cross-reference resolver (nitpick.py) and does not involve modifying the AST parser (python.py).

