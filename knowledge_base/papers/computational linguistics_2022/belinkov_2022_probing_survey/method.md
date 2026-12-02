# Probing Classifiers: Promises, Shortcomings, and Advances — Method

## Method

**Standard Probing Protocol**:
1. Freeze pretrained model weights
2. Extract hidden states h_l at layer l for labeled dataset
3. Train linear classifier: y = softmax(W · h_l + b)
4. Report accuracy on held-out set
5. Compare with control tasks (shuffled labels) and MDL probe

**MICA Probe Calibration**:
Use probing methodology to calibrate MICA's probes:
- Training data: labeled success/failure steps from train_labeled.jsonl
- Features: [logits_entropy, goal_attention_ratio, hidden_state_norm]
- Labels: [correct_step=0, error_step=1]
- Simple logistic regression probe achieves ~70% error step detection
This calibration should be rerun after collecting 200+ labeled examples.
