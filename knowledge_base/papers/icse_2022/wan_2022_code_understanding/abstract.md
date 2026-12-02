# What Do They Capture? A Structural Analysis of Pre-Trained Language Models for Source Code

This paper probes pre-trained code LLMs (CodeBERT, GraphCodeBERT) to understand what structural properties of source code they capture. Using linear probing classifiers, the paper shows: (1) early layers capture token-level syntax; (2) middle layers capture statement-level semantics; (3) late layers capture function-level semantics and API usage patterns. The paper also finds that data flow relationships (variable dependencies) are not well-captured without explicit supervision.
