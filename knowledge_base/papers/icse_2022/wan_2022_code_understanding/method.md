# What Do They Capture? A Structural Analysis of Pre-Trained Language Models for Source Code — Method

## Method

**Code Structure Probing Tasks**:
1. Variable type prediction (e.g., int/str/list) → probed at layer 4/12
2. Statement type prediction (assignment/call/return) → layer 6/12
3. Scope resolution (where is variable defined?) → layer 9/12
4. API function category (file I/O / string / math) → layer 11/12

**Layer Accuracy Pattern**:
Variable type: early layers (acc=78%), late layers (acc=91%)
API category: only late layers (acc=85% at L11, acc=52% at L4)

**MICA HiddenStateProbe Guidance**:
For coding agents on SWE-bench:
- Navigation errors: probe early layers for file path representations
- API hallucination: probe late layers for API name representations
- Function location: probe middle layers for scope representations

Diagnosis: if late layer similarity is low but early layer is fine → API knowledge gap
error_type = 'knowledge_retrieval_failure' → feedback: provide correct API signature
