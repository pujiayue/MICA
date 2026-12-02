# When Not to Trust Language Models: Investigating Effectiveness of Parametric and Non-Parametric Memories — Method

## Method

**Popularity-Accuracy Relationship**:
monthly_wiki_views < 1000 → LLM accuracy ≈ 20% (unreliable)
monthly_wiki_views > 100K → LLM accuracy ≈ 80% (reliable)

**MICA Application for Code Agent Hallucination**:
Code libraries/frameworks have varying 'popularity' analogous to Wikipedia views:
- Common libraries (requests, numpy, django): agent accurate ~85%
- Uncommon libraries (obscure Python packages): agent hallucinates API ~60%

When error_type = 'overconfident_hallucination' and step involves rare library:
feedback should include: explicit API documentation or correct function signature.
Detect from error observation: 'AttributeError' or 'ImportError' → rare library issue.
