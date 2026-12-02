# ROSCOE: A Suite of Metrics for Scoring Step-by-Step Reasoning — Method

## Method

**ROSCOE Metric Suite**:
1. Step-wise Faithfulness: NLI(reason_step, conclusion)
   Low faithfulness → reasoning does not support conclusion → post-hoc rationalization
2. Step-wise Informativeness: 1 - semantic_similarity(step, premise)
   Low informativeness → step repeats input without adding reasoning
3. Coherence: semantic_similarity(step_i, step_{i+1}) across sequence
   Low coherence → non-sequitur steps → incoherent reasoning chain
4. Groundedness: NLI(step, context)
   Low groundedness → step asserts facts not in context → hallucination

**MICA Agent Thought Quality**:
Apply ROSCOE to agent 'thought' at error step:
- Low faithfulness: thought does not explain why action was chosen
- Low groundedness: thought references code not in observed context
Both → overconfident_hallucination (agent thinks it knows code without seeing it)
