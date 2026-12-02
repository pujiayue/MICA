# A Mathematical Framework for Transformer Circuits — Method

## Method

The framework decomposes a transformer's residual stream into additive contributions from each attention head and MLP layer. For attention head h in layer l:

  out_h = A_h · (x · W_V^h) · W_O^h
  A_h = softmax(x · W_Q^h · (W_K^h)^T · x^T / sqrt(d_head))

**QK Circuit**: W_Q^h · (W_K^h)^T — determines which tokens attend to which.
**OV Circuit**: W_V^h · W_O^h — determines what information is moved.

**Composition Types**:
- K-Composition: head 2 attends based on output of head 1 written to residual
- Q-Composition: head 2's query influenced by head 1's output
- V-Composition: head 2's value influenced by head 1's output

**Application to MICA**: Use OV circuit analysis to detect attention misallocation. When an agent step shows anomalous attention patterns (high entropy, off-target attribution), trace the specific QK circuit responsible. High attention entropy on goal tokens with low OV transfer suggests attention misallocation error type.
