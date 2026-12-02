# attention_sink_root_cause_localization (v1.0)

**Applicable error types**: ['attention_sink']

## Trigger Keywords

- attention_sink
- agent incorrectly concluded
- fixed the wrong part
- didn't recognize this as the root cause
- probe_results
- anomaly_score
- attention_to_goal

## Gotchas

- The agent may create a test script that simulates the bug but incorrectly concludes the bug is fixed or non-existent because it fails to simulate a critical state transition (e.g., unpickling, deserialization, or state restoration) that triggers the actual failure path.
- The agent may focus on the wrong code location (e.g., `__init__` or initialization logic) when the root cause lies in a state restoration method (e.g., `__setstate__`, `__reduce__`, or deserialization hooks) that recreates objects with incorrect parameters.
- The agent may misinterpret a symptom (e.g., a value being updated to an incorrect state) as the bug itself, rather than recognizing it as evidence of the root cause occurring in a different method.
- The agent may apply a fix to the wrong method (e.g., adding a guard in `__init__`) that prevents the symptom but leaves the root cause intact, or fails to address the actual state corruption.
- The agent may not recognize that the 'attention_sink' error type indicates a failure in the agent's reasoning process (e.g., getting stuck on a local optimum or misinterpreting evidence) rather than a code bug per se, requiring a meta-analysis of the agent's own steps.

## Analysis Procedure

1. Identify the 'attention_sink' error type in the trajectory, indicating the agent got stuck or made a critical reasoning error.
2. Retrieve the probe results (attention_to_goal, hidden_state_norm, logits_entropy) to confirm the anomaly score is high (e.g., >0.9) and attention to goal is low (e.g., <0.3), indicating the agent lost focus on the actual bug.
3. Analyze the agent's test script and observations: Look for cases where the agent simulates the bug but misses a critical state transition (e.g., unpickling, deserialization, or state restoration) that triggers the failure.
4. Identify the symptom: Note any values that are updated to incorrect states (e.g., `_original_dpi` being updated to a scaled DPI) and recognize this as evidence of the root cause, not the bug itself.
5. Locate the root cause: Trace the state transition to the method responsible for recreating the object (e.g., `__setstate__`) and identify where the incorrect parameters are passed or state is corrupted.
6. Formulate the correct fix: Specify the exact code change in the state restoration method (e.g., `__setstate__`) to preserve the original state or handle the parameters correctly, rather than modifying initialization logic.
7. Verify the fix: Ensure the fix addresses the root cause in the state restoration method and prevents the state corruption during the critical transition.

## Tool Calls

get_attention_to_goal, get_hidden_state_norm, get_logits_entropy

## Success Criteria

The analysis correctly identifies the root cause in the state restoration method (e.g., `__setstate__`) rather than the initialization method (e.g., `__init__`), and the proposed fix addresses the state corruption during the critical transition (e.g., unpickling). The anomaly score from probe results should be >0.9, and attention to goal should be <0.3, confirming the agent's reasoning error.

