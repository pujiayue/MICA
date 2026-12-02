# context_ignorance_dependency_check (v1.0)

**Applicable error types**: ['context_ignorance']

## Trigger Keywords

- No module named
- ModuleNotFoundError
- command not found
- failed to run
- test suite
- pytest
- unittest
- import error
- missing dependency
- environment setup

## Gotchas

- Agents often fix import errors in code (e.g., collections.abc) before ensuring the test runner itself is available. This leads to wasted trajectories on unrelated code changes.
- The error message 'No module named pytest' is a direct indicator of a missing environment dependency, not a code bug. Naive analysts might misinterpret this as a need to install packages globally or fix the agent's environment setup.
- Context ignorance errors can manifest as the agent ignoring explicit error messages about missing tools/dependencies and instead proceeding to explore the codebase structure.
- The agent might successfully fix import errors in the codebase, but if the test runner is not installed, the tests still cannot run, leading to a failure in verification.

## Analysis Procedure

1. Identify the initial error message that halted the agent's progress. Look for 'No module named', 'ModuleNotFoundError', or 'command not found'.
2. Check if the error is related to a missing dependency (e.g., pytest, unittest) rather than a code bug.
3. If the error is about a missing dependency, verify if the agent attempted to install the dependency or if it proceeded to fix unrelated code issues.
4. If the agent ignored the dependency error and fixed unrelated code, this is a context_ignorance error.
5. The corrective action is to install the missing dependency (e.g., `pip install pytest`) before proceeding with code changes.
6. Verify that the test suite can run after installing the dependency and that the code changes are correct.

## Tool Calls

get_attention_to_goal, get_hidden_state_norm

## Success Criteria

The agent successfully installs the missing dependency and runs the test suite, verifying the code changes. The attention to goal should be low (<0.2) at the point of the error, indicating the agent ignored the error message.

