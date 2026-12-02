# attention_sink_diagnosis (v1.0)

**Applicable error types**: ['attention_sink']

## Trigger Keywords

- attention was captured by irrelevant tokens/context
- missed the key information
- irrelevant boilerplate
- stack traces
- long boilerplate

## Gotchas

- The agent may mistakenly believe the failure is in the test logic itself rather than its own attention allocation, because the test output looks normal.
- Stack traces and long boilerplate are often present in all test failures, so their presence alone does not indicate an attention sink.
- The agent might focus on the first error message and ignore the fact that the test suite passed, which is the real signal of the attention sink.
- The agent may assume the model is correct and the test is wrong, when in fact the model is failing to attend to the correct test output.
- The agent might not realize that the test output is the key signal, because it is often buried in the middle of a long stack trace or log.

## Analysis Procedure

["Step 1: Identify the failure signal. Look for the test output that indicates success (e.g., 'ok') in the middle of a long stack trace or log.", "Step 2: Check for attention sink. If the agent's attention was captured by irrelevant tokens/context (e.g., long boilerplate, stack traces), causing it to miss the key information, then the agent is suffering from an attention sink.", "Step 3: Verify the key information. Confirm that the key information is indeed the test output that indicates success (e.g., 'ok').", "Step 4: Use tools to confirm. Use 'get_attention_to_goal' to check if the agent's attention is focused on the key information. Use 'get_logits_entropy' to check if the agent's attention is distributed across irrelevant tokens/context.", "Step 5: Conclude. If the agent's attention is focused on irrelevant tokens/context and the key information is missed, then the agent is suffering from an attention sink."]

## Tool Calls

get_attention_to_goal, get_logits_entropy

## Success Criteria

The agent's attention is focused on the key information (e.g., test output that indicates success) and the irrelevant tokens/context are ignored.

