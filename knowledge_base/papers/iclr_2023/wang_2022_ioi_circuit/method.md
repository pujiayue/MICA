# Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small — Method

## Method

**Activation Patching Protocol**:
1. Run model on clean prompt: 'When Mary and John went to store, John gave a drink to' → 'Mary'
2. Run model on corrupted prompt (names swapped) → wrong answer
3. For each component (head, MLP), patch its activation from clean→corrupted
4. Measure logit difference P('Mary') - P('John') after patching
5. Components with high logit difference = circuit members

**Head Functional Groups in IOI**:
- Name Mover Heads (L9.H6, L9.H9, L10.H0): move correct name to output
- S-Inhibition Heads (L7.H3, L7.H9): suppress repeated subject name
- Induction Heads (L5.H5, L6.H9): pattern match repeated tokens
- Duplicate Token Heads: detect when subject appears twice

**MICA Application**:
For agent trajectories, use activation patching to find which step's key-value writes
are causally responsible for the final wrong action. This identifies error_step_id
more precisely than LLM-based localization.
