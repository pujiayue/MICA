# diagnose_context_ignorance (v1.0)

**Applicable error types**: ['context_ignorance', 'cot_unfaithfulness']

## Trigger Keywords

- uncertain
- struggled
- incomplete
- failed to locate
- high entropy
- low top1 probability

## Gotchas

- High entropy alone does not guarantee failure; it may indicate a complex but correct search space.
- Low top1 probability may occur in large codebases even when the correct file is found, if the search is broad.
- The agent may have found the correct file but failed to extract the correct logic due to context mismatch, not search failure.
- The task description may contain implicit constraints (e.g., 'combined' implies JOIN) that are not explicit in the codebase, leading to search term uncertainty.
- The agent's reasoning may appear logical but be based on a hallucinated file path or snippet, making verification difficult without tool calls.

## Analysis Procedure

['1. Identify the failure point: Locate the exact step where the agent failed to locate or reason about a code snippet.', "2. Check search term uncertainty: Use 'get_logits_entropy' on the search query to measure model confidence. High entropy (>2.0) indicates ambiguity.", "3. Check attention alignment: Use 'get_attention_to_goal' to verify if the model's attention is focused on the task-relevant parts of the codebase.", "4. Compare search terms: List all plausible search terms (e.g., 'combined', 'union', 'none') and check their logits probabilities.", "5. Verify context usage: Check if the agent used the task description (e.g., 'combined queries') to guide the search term selection.", '6. Localize the correct snippet: If entropy is high and attention is misaligned, the agent failed to use context to disambiguate the search term.', "7. Formulate recovery: Create a new search term based on task constraints (e.g., 'combined' -> 'JOIN') and re-execute the search."]

## Tool Calls

get_attention_to_goal, get_logits_entropy

## Success Criteria

Entropy < 1.5 AND top1 probability > 0.5 for the correct search term, or attention score > 0.8 on task-relevant code sections.

