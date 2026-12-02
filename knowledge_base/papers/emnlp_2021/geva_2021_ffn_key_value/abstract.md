# Transformer Feed-Forward Layers Are Key-Value Memories

This paper shows that the feed-forward network (FFN) layers in transformers function as key-value memories: the first layer of each FFN stores keys that activate when specific patterns are present in the input, and the second layer stores values (output distributions over vocabulary). The paper identifies 'memory slots' in FFN layers that correspond to specific factual associations and linguistic patterns. Key finding: FFN layers in lower/middle layers store syntactic patterns while upper layers store factual/semantic knowledge.
