# SelfCheckGPT: Zero-Resource Black-Box Hallucination Detection for Generative Large Language Models — Method

## Method

**SelfCheckGPT Consistency Score**:
1. Generate N=20 responses r_1...r_N to same prompt
2. For each sentence s in r_1, compute consistency with r_2...r_N:
   score(s) = 1 - mean(NLI(s, r_i) == 'entailed' for i in 2..N)
3. High score → sentence likely hallucinated

**MICA Lightweight Version**:
For efficiency, generate 3 samples per uncertain step:
- If N=3 samples agree on action → high confidence, likely correct
- If 2/3 disagree → uncertain; flag as potential hallucination
This adds minimal compute (3× inference) but significantly reduces false CA negatives.

Trigger: only sample when LogitsEntropyProbe H > 2.5 nats (already uncertain step).
