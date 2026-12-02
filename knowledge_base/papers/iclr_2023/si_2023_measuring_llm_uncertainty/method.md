# Prompting GPT-3 To Be Reliable — Method

## Method

**Reliability Prompting**:
Add to system prompt: 'When you are uncertain about your answer, express it by saying
'I think', 'I believe', or 'I'm not sure'. Only state facts confidently when you are
certain.'

**Self-Verification Step**:
After generating action A_t, append: 'Let me verify this action is correct: [...]'
If verification produces hedge language → flag step as uncertain → lower entropy threshold

**MICA Integration**:
Add self-verification to Act Agent system prompt for uncertain cases.
When LogitsEntropyProbe H > 2.0 at step t, extract verification text from thought.
Presence of hedge language in verification → error_type probability += 0.3 for
overconfident_hallucination.
