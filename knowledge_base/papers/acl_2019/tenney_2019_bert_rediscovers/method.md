# BERT Rediscovers the Classical NLP Pipeline — Method

## Method

**Layer Information Hierarchy in BERT-Large**:
Layer 2-4:   POS tagging (surface syntax)
Layer 5-7:   Constituency parsing (syntactic structure)
Layer 8-10:  Dependency parsing (grammatical relations)
Layer 11-16: Semantic role labeling (predicate-argument)
Layer 17-24: Coreference resolution (discourse)

**Extrapolation to Code LLMs (MICA)**:
For Qwen3-35B (48 layers), approximate mapping:
Layer 10-15: token-level syntax (bracket matching, variable names)
Layer 20-30: statement-level semantics (function calls, imports)
Layer 35-45: task-level planning (file navigation, edit decisions)

HiddenStateProbe should focus on layers 35-45 for planning-level errors
and layers 10-15 for syntax-level errors.
