# SWE-bench Verified: Challenges and Lessons in Software Engineering Agent Evaluation — Method

## Method

**SWE-bench Failure Category Definitions**:
1. Navigation failure: agent cannot find the file/function to modify
   Symptoms: edits to wrong files, 'file not found' errors, no diffs produced
2. Incomplete fix: agent finds right location but solution is partial
   Symptoms: some tests pass but regression tests fail
3. Wrong approach: correct location found, but fundamentally wrong fix strategy
   Symptoms: all tests fail after edit, or fix introduces new bugs
4. Environment issue: setup/import errors prevent task execution

**Mapping to MICA Error Types**:
Navigation failure → attention_misallocation (not attending to file structure)
Incomplete fix → planning_failure (insufficient verification step)
Wrong approach → overconfident_hallucination or knowledge_retrieval_failure
Environment issue → external (not addressable by MI analysis)

MICA's no_error_detected path should check: environment issues first (skip if found)
