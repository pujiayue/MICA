# Towards Monosemanticity: Decomposing Language Models With Dictionary Learning — Method

## Method

**Sparse Autoencoder Training**:
  Encode: f = ReLU(W_enc · (x - b_pre) + b_enc)
  Decode: x' = W_dec · f + b_pre
  Loss: ||x - x'||^2 + λ · ||f||_1  (reconstruction + L1 sparsity)

**Feature Analysis**:
- For each feature i, find top activating examples in dataset
- Examine what inputs maximally activate feature i
- Features are 'monosemantic' if top examples share a single concept

**MICA Application**:
SAE analysis can identify which semantic features activate at error steps vs success steps.
However, training SAEs requires access to model weights and large compute — not directly
available in MICA's vLLM serving setup.
Practical alternative: use HiddenStateProbe to compare activation magnitudes at
individual layer positions and detect when anomalous feature groups activate.
Error signal: hidden state cosine similarity < 0.7 with successful step → feature mismatch.
