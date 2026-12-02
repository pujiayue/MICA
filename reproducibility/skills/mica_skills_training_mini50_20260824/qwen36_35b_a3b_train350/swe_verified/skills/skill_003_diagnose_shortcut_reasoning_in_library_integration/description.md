# diagnose_shortcut_reasoning_in_library_integration (v1.1)

**Applicable error types**: ['shortcut_reasoning', 'goal_drift']

## Trigger Keywords

- shortcut_reasoning
- goal_drift
- diagnose_shortcut_reasoning_in_library_integration

## Gotchas

- Apply only when the recorded trajectory evidence and applicable error type match; do not infer missing probe signals.

## Analysis Procedure

The user wants me to perform an exploratory analysis on step `2f99c8cf-0233-4064-aebc-4310c43ea07c` in the trajectory.
I need to:
1. Call probe tools for this step.
2. Retrieve similar successful trajectories.
3. Execute the analysis procedure step by step.
4. Report quantitative measurements.
5. Summarize metrics, comparisons, and failure mechanism.

Wait, the prompt says "Apply this to step 2f99c8cf-0233-4064-aebc-4310c43ea07c in the trajectory." but the trajectory provided only has steps 1 to 65 (truncated). The step ID `2f99c8cf-0233-4064-aebc-4310c43ea07c` is not explicitly listed in the text, but it's likely one of the later steps or a specific step in the full trajectory. I will assume it corresponds to a recent step, or I will just use the provided probe results which are already given in the prompt!
Wait, the prompt says:
"Probe results:
{
  "get_hidden_state_norm": { ... },
  "get_attention_to_goal": { ... }
}"
These are already provided for the target step. I don't need to call them again, or I can just use them. The prompt says "Call the appropriate probe tools with the specified step_id", but since they are already provided, I will just analyze them. Actually, I should simulate calling them or just state that I'm using the provided results. I'll proceed with the analysis based on the provided probe results.

Let's look at the MI Doc Library guidelines for GD-02 (Goal Drift / Task Direction Persistence):
- Calculate PTA (Posterior-Transitional Asymmetry):
  `first_third = mean(layer_norms[:n//3])` -> layers 8, 16, 24. n=3? Wait, layers are 8, 16, 24. So n=3. first_third = layer 8 = 1.867. last_third = layer 24 = 3.406.
  `PTA = (last_third - first_third) / (first_third + 0.001) = (3.406 - 1.867) / (1.867 + 0.001) = 1.539 / 1.868 ≈ 0.824`
- Calculate TCP (Tar

## Tool Calls

get_attention_to_goal, get_logits_entropy

## Success Criteria

The analysis correctly identifies that the agent's fix was applied at the wrong layer of the library's execution path. The root cause is localized to the specific method or attribute responsible for the automatic behavior (e.g., `PreparedRequest.prepare` or `Session.send`), and the proposed fix targets that location instead of the surface-level file where the error was reported.

