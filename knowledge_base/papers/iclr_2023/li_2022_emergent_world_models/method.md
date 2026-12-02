# Emergent World Representations: Exploring a Sequence Model Trained on a Synthetic Task — Method

## Method

**World State Probing Protocol**:
1. Train GPT on move sequences (no board state supervision)
2. At each step t, extract hidden state h_t from layer l
3. Train linear probe: board_state = W · h_t + b (64-dim binary output)
4. Measure probe accuracy: 99% at layer 8 of 8-layer model

**Causal Intervention Test**:
Identify direction d such that h_t + α*d changes probe output for one cell
Verify: after intervention, model plays legal moves for modified board

**MICA Application (Planning Failure Detection)**:
Code agents maintain implicit 'file system world model' in hidden states:
- At each step, hidden states should represent current working directory, open files, etc.
- Train simple probe on hidden states to predict current directory from trajectory context
- Low probe accuracy at error step → agent has wrong model of file system state
- error_type = 'planning_failure' (agent acts on stale/wrong world model)
