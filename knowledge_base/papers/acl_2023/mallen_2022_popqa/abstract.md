# When Not to Trust Language Models: Investigating Effectiveness of Parametric and Non-Parametric Memories

This paper investigates when language models hallucinate vs retrieve factual knowledge correctly. The key finding: LLMs are reliably accurate on popular entities but hallucinate on rare/tail entities. Entity popularity (Wikipedia page views) is the strongest predictor of LLM accuracy — more reliable than the model's own confidence. The paper introduces PopQA: a QA dataset stratified by entity popularity.
