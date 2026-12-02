# What Does BERT Look At? An Analysis of BERT's Attention — Method

## Method

**Attention Head Specialization Analysis**:
1. Extract attention matrix A ∈ R^{L×L} for each head at each layer
2. Compute 'attention dependency score': for each dependency arc (i,j),    measure if A[j][i] > threshold (head attends from dependent to head)
3. If score > 0.5 for syntactic dependencies → head specializes in syntax

**Goal Attention Ratio (MICA metric)**:
goal_attention_ratio = mean(A[action_tokens, goal_tokens]) / mean(A[all, all])
High ratio (>2.0) → model correctly focuses on goal when generating actions
Low ratio (<0.5) → attention misallocation; model not attending to task requirements

This maps directly to AttentionProbe's goal_attention_ratio output.
