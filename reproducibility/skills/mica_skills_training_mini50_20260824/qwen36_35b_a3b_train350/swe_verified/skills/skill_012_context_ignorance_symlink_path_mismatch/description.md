# context_ignorance_symlink_path_mismatch (v1.0)

**Applicable error types**: ['context_ignorance']

## Trigger Keywords

- context_ignorance
- symlink
- editable install
- path mismatch
- wrong file
- not taking effect
- directory listing fails
- rewind
- cache

## Gotchas

- Editable installs (pip install -e) create symlinks that point to the source directory. If the agent views a file in the symlinked path (e.g., /testbed/...) but the actual execution environment or cache points to a different location (e.g., /workspace/... or a cache directory), edits made to the viewed file will not affect the running code.
- Directory listings may fail or show unexpected results if the agent is looking in the wrong directory due to symlink confusion. The agent might think it's in the repository root but is actually in a cache or temporary directory.
- The 'rewind' or 'cache' in the path suggests a cached or cached-rewound version of the repository. The agent must verify the actual file being executed by Python, not just the file it views in the IDE/editor.
- Case-insensitivity in regex patterns is a common source of 'Unrecognized line' errors in parsers. If the bug description mentions case issues, the agent should check for missing case-insensitive flags in regex patterns.
- The agent might focus on the error message (e.g., 'Unrecognized QDP line') and try to fix the logic, but the root cause is a path mismatch leading to editing the wrong file or not seeing the actual code being run.

## Analysis Procedure

1. Identify the error type as 'context_ignorance' and check if the failure involves file path confusion, symlink issues, or edits not taking effect.
2. Verify the actual file being executed by Python. Check for editable installs (pip install -e) and symlinks. Compare the path viewed by the agent with the path in the cache or workspace.
3. If a path mismatch is found, correct the agent's focus to the actual file location. Ensure edits are made to the correct file.
4. Analyze the error message for clues about case sensitivity or pattern matching. If the error is 'Unrecognized line' or similar, check regex patterns for missing case-insensitive flags (e.g., re.IGNORECASE or (?i)).
5. Use probe tools to confirm the agent's attention to the goal and the entropy of its decisions. High entropy and low attention to goal may indicate confusion about the file path or the correct fix.
6. Apply the fix to the correct file and validate that the error is resolved.

## Tool Calls

get_attention_to_goal, get_logits_entropy

## Success Criteria

The agent correctly identifies the actual file being executed by Python, makes edits to the correct file, and the error is resolved. The attention to goal should be > 0.5 and entropy should be < 2.5, indicating focused and confident decision-making.

