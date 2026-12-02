# Transformer Feed-Forward Layers Are Key-Value Memories — Method

## Method

**Key-Value Memory Analysis**:
FFN(x) = W_2 · ReLU(W_1 · x)  [simplified]
- Keys: rows of W_1 (each key k_i activates on specific patterns)
- Values: rows of W_2 (each value v_i is added to residual when key activates)
- Memory slot i active when: ReLU(k_i · x) > 0

**Value Distribution Interpretation**:
  value_token_dist = softmax(W_U · v_i)
Top tokens in value_token_dist → what fact/pattern this memory slot stores

**MICA Application**:
When HiddenStateProbe detects hidden state drift at layer l:
1. Identify which FFN memory slots are most active at error step
2. Compare with successful step: different memory slots active → knowledge retrieval failure
3. error_type = 'knowledge_retrieval_failure' → feedback: provide explicit context
   about the domain knowledge that the agent seems to be misremembering
