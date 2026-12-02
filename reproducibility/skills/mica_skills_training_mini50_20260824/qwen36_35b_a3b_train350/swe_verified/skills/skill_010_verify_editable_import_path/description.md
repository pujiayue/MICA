# verify_editable_import_path (v1.0)

**Applicable error types**: ['context_ignorance']

## Trigger Keywords

- import error
- module not found
- editable install
- sys.path
- reproduction script
- test script
- astropy
- local source

## Gotchas

- The agent may create a test script that runs successfully but against the wrong version of the library (e.g., the installed package instead of the local editable source). This leads to false negatives where the bug is not reproduced, or false positives where the error is masked by a different version's behavior.
- Import errors in the test script are often misdiagnosed as environment setup issues rather than a failure to correctly point the Python path to the local source code.
- The agent may spend significant time debugging environment issues (Steps 9-38) instead of verifying that the test script actually exercises the code under development.
- The NOPE label might contradict its own non-applicability reasoning, leading to incorrect classification if the root cause is a simple path/import issue rather than a behavioral drift.

## Analysis Procedure

1. Identify the step where the agent creates a test script or reproduction case (e.g., Step 7). 2. Inspect the test script for import statements of the target library (e.g., `import astropy`). 3. Check if the script explicitly modifies `sys.path` to include the local source directory (e.g., `sys.path.insert(0, '/workspace/astropy')`) before the import. 4. If `sys.path` modification is missing, verify if the agent encounters import errors or unexpected behavior in subsequent steps (e.g., Steps 8, 14, 24). 5. If import errors occur, confirm that the agent spends time debugging environment issues rather than fixing the import path. 6. Propose the corrective action: Add `import sys; sys.path.insert(0, '<local_source_path>')` before the library import in the test script. 7. Verify that this change ensures the test runs against the editable local source code, allowing accurate reproduction of the bug.

## Tool Calls

get_attention_to_goal, get_logits_entropy

## Success Criteria

The test script successfully imports the local editable version of the library without import errors, and the reproduction case accurately reflects the bug in the local source code. The agent should not spend excessive time debugging environment issues unrelated to the actual bug.

