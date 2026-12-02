# Measuring Faithfulness in Chain-of-Thought Reasoning

This paper tests whether LLM chain-of-thought (CoT) reasoning is faithful — whether the reasoning steps actually explain the model's answer. The paper introduces two tests: (1) truncation test: does removing late CoT steps change the answer? (2) addition test: does adding incorrect steps change the answer? Key finding: Claude and GPT-4 show ~60% faithfulness — roughly half the time the CoT reasoning is 'post-hoc rationalization' rather than causal explanation. Shorter CoTs are more faithful than longer ones.
