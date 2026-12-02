# Interpretability of Code Language Models via Sparse Autoencoders

This paper applies sparse autoencoders to decompose CodeLlama's internal representations, identifying features corresponding to programming concepts: variable types, control flow patterns, API usage, and debugging patterns. Key findings: (1) layer 24/32 of CodeLlama contains dedicated features for 'error handling' patterns; (2) features for 'import statement' and 'function definition' appear in early layers; (3) abstract concepts like 'correct solution' and 'bug location' appear in late layers.
