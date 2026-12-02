# What Does BERT Look At? An Analysis of BERT's Attention

This paper analyzes the attention patterns of BERT, identifying that different attention heads specialize in different linguistic tasks. Some heads attend to syntactic relations, others to coreference, and some implement positional patterns (e.g., always attending to the next token). The paper introduces attention probing: using attention weights as features to predict linguistic structures. Key findings: head-5-4 tracks coreference; head-8-10 tracks syntactic dependency relations; head-1-1 attends to [SEP] token.
