# xdist_exception_serialization_loss (v1.0)

**Applicable error types**: ['attention_sink']

## Trigger Keywords

- exception chain
- pytest-xdist
- serialization
- deserialization
- root-cause localization
- corrective feedback
- MI evidence
- recovery outcome
- key insight
- research paper
- probe tool
- formalize
- skills library
- gotchas
- analysis_procedure
- tool_calls
- success_criteria
- example
- paper_references

## Gotchas

- The bug is in pytest-xdist, not pytest core. Searching pytest core code (e.g., assertion/rewrite.py) is a waste of time.
- The agent might be stuck in an 'attention_sink' loop, repeatedly analyzing the same incorrect code path.
- The failure is due to loss of `__cause__` and `__context__` attributes during serialization/deserialization in xdist's `dsession.py`.
- The agent might not realize that xdist serializes exception reports, leading to loss of chain information.
- The agent might focus on AST rewriting issues in pytest core, which are unrelated to the actual problem.

## Analysis Procedure

1. Identify the failure context: Check if the agent is stuck in a loop or making a critical reasoning error. 2. Verify the error type: Confirm if the error type is 'attention_sink' by checking for high anomaly scores (>0.9) and low attention to the goal. 3. Localize the root cause: Search for exception chain handling code in pytest-xdist, not pytest core. 4. Identify the serialization issue: Look for serialization/deserialization code in xdist's `dsession.py` or relevant modules. 5. Confirm the loss of chain information: Check if `__cause__` and `__context__` attributes are lost during serialization. 6. Provide corrective feedback: Edit the serialization code to explicitly serialize and deserialize `__cause__` and `__context__` attributes. 7. Validate the fix: Ensure that the exception chain information is preserved after serialization/deserialization.

## Tool Calls

get_attention_to_goal, get_hidden_state_norm, get_logits_entropy

## Success Criteria

The agent successfully identifies the root cause in pytest-xdist's serialization code and provides a fix that preserves exception chain information. The anomaly score should be >0.9, and attention to the goal should be low (<0.2).

