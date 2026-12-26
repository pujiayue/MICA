# Appendix D source ablation

Use one baseline failure and the original frozen locator decision. Keep Qwen3.5-4B, bfloat16, temperature 1.0, top-p 0.95, up to 8192 output tokens, and up to three 500-step rounds per arm. Supply all inputs privately. The repository contains no case record.

## Preparing inputs

Before measuring or replaying, freeze a JSON object outside version control. Pass it with `--case-spec`. Use the following fields.

| Field | Meaning |
| --- | --- |
| `task_id` | Identifier of the selected failed task |
| `step` | Integer step index from the immutable attribution |
| `source_index` | Earlier observation index in the same trace |
| `hypotheses` | Two distinct explanations in H0, H1 order |
| `checks` | Two corresponding diagnostic checks, in the same order |
| `applicable_skill_ids` | Ordered list of applicable skill IDs from the frozen training library |

Use only public task information and the failed trace to form the explanations and checks. Never provide a solution, reference patch or hidden test. The optional excerpt must occur verbatim in the source observation. Keep the full frozen library, the attribution and input hashes fixed across arms. A change requires a new run directory.

The paper entry point supplies the first 50 characters of each selected procedure to all arms. The private manifest may omit `skill_excerpt_chars` or set it to 50. Other values fail validation.

## Retrieval and feedback

1. Search the same frozen index with the full locator query, its condensed task/entity/error/reason fields, and a fixed description of the redo and validation procedure. Score each skill by its highest cosine across the three views. Retain compatible skills with a score of at least 0.30 and take the top three, breaking ties by ID. This procedure is specific to Appendix D. Ordinary MRR uses the full query alone.
2. Intersect the shortlist with the predeclared applicable IDs in list order. An ID cannot override retrieval, eligibility or the threshold. Record all three view scores, ranked matches and the actual feedback subset separately. Deliver no skill on an empty intersection.
3. Mask and restore the observation. Score each complete hypothesis by mean continuation log probability per token with both orders of the labels. Subtract the masked H0-minus-H1 gap from the restored gap. Reject invalid likelihoods, missing token boundaries and inconsistent directions.
4. Give every arm the diagnosis, excerpt, hypotheses and identical applicable skills. Withhold shifts from the first arm. Give only the shifts as additional information to the second. The third also receives the first diagnostic check for two positive shifts or the second check for two negative shifts.
5. Compare actual actions, changes and independent test reports across the arms. A score shift alone cannot establish a successful repair.

[Measurement and feedback](../mirca/evaluation/source_ablation.py) · [Runner](../scripts/run_case_study.py) · [Commands](REPRODUCTION.md)
