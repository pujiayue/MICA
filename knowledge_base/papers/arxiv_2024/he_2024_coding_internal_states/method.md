# Interpretability of Code Language Models via Sparse Autoencoders — Method

## Method

**Code-Specific Feature Categories**:
Layer 1-8:  Lexical features (token type, indentation, brackets)
Layer 9-16: Syntactic features (function signatures, control flow)
Layer 17-24: Semantic features (variable scopes, API calls)
Layer 25-32: Abstract features (error patterns, solution quality)

**MICA Coding Agent Application**:
For Qwen3-35B (48 layers), scale proportionally:
Layer 35-45: Abstract reasoning about solution correctness

When HiddenStateProbe detects anomaly at layer 40:
- Compare with successful steps: 'error handling' feature cluster
- If absent from error step → agent not considering exception paths
- error_type = 'planning_failure' (missing error handling in proposed fix)
- Feedback: 'Ensure your fix handles edge cases and exceptions'
