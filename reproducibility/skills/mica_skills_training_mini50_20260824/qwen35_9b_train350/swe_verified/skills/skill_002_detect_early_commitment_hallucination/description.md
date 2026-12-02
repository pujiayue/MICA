# detect_early_commitment_hallucination (v1.1)

**Applicable error types**: ['overconfident_hallucination', 'early_commitment']

## Trigger Keywords

- hallucinate
- non-existent fix
- misidentify
- uncertain
- proceeded with incorrect edit

## Gotchas

- High logit entropy does not always mean uncertainty; it can indicate the model is exploring multiple plausible but ultimately wrong paths before committing.
- Hidden state norms in deep layers (e.g., layer 24) can mimic complex reasoning but actually signal overconfident assumption of a fix that isn't needed.
- Test suite passing (OK) after the 'fix' is the strongest evidence that the edit was redundant or hallucinated, not that it fixed a bug.
- The model may hallucinate a permission check fix even when the logic already exists in a different function (e.g., has_add_permission), leading to redundant code addition.
- Naive analysts might focus on the 'failure' in the task description and assume a bug exists, missing the fact that the codebase already handles the scenario correctly.

## Analysis Procedure

The agent's attention split between the goal and the last tool output (0.59 vs 0.52) indicates a loss of focus on the primary objective. The high anomaly score (2.43) and increasing layer norms (20.61 -> 35.34 -> 81.45) suggest the model's internal representation is becoming unstable and 'excited' in deeper layers, consistent with a drift away from the intended task trajectory. The agent is likely prioritizing the immediate tool output over the original goal, leading to a sub-optimal action.

Recovery evidence: igrations.test_autodetector.AutodetectorTests)
Tests autodetection of renamed models while simultaneously renaming one ... ok
test_rename_referenced_primary_key (migrations.test_autodetector.AutodetectorTests) ... ok
test_rename_related_field_preserved_db_column (migrations.test_autodetector.AutodetectorTests) ... ok
test_renamed_referenced_m2m_model_case (migrations.test_autodetector.AutodetectorTests) ... ok
test_replace_string_with_foreignkey (migrations.test_autodetector.AutodetectorTests)
#22300 - Adding an FK in the same "spot" as a deleted CharField should ... ok
test_same_app_circular_fk_dependency (migrations.test_autodetector.AutodetectorTests)
A migration with a FK between two models of the same app does ... ok
test_same_app_circular_fk_dependency_with_unique_together_and_indexes (migrations.test_autodetector.AutodetectorTests)
#22275 - A migration with circular FK dependency does not try ... ok
test_same_app_no_fk_dependency (migrations.test_autodetector.AutodetectorTests)
A migration with a FK between two models of the same app ... ok
test_set_alter_order_with_respect_to (migrations.test_autodetector.AutodetectorTests)
Setting order_with_respect_to adds a field. ... ok
test_set_alter_order_with_respect_to_index_constraint_foo_together (migrations.tes

## Tool Calls

get_attention_to_goal, get_logits_entropy, get_hidden_state_norm

## Success Criteria

High logit entropy (>2.0) combined with low top1 probability (<0.5) and deep-layer hidden state norms (>80) alongside passing tests after the edit.

