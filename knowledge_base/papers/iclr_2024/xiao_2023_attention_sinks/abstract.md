# Efficient Streaming Language Models with Attention Sinks

This paper discovers and analyzes 'attention sinks' in autoregressive language models: a small number of tokens (particularly the first token) receive disproportionately large attention weights regardless of the semantic content. The paper shows that attention sinks serve as 'dump tokens' that prevent attention entropy collapse. Key finding: attention sink behavior is universal across GPT-2, LLaMA, and other models. The paper also shows that without sink tokens, model performance degrades catastrophically in streaming settings.
