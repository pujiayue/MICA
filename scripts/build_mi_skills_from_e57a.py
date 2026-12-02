"""
build_mi_skills_from_e57a.py — 从 E57a 实验结果提炼泛化性 MI Skills 库。

直接根据 E57a 38个成功 case 的 CA feedback 模式，手工归纳出 15 个跨任务可泛化的 skills。
泛化标准：
  1. 同一 skill 在至少 2 个不同 task/repo 中有观察
  2. skill 内容不含任何 task-specific 路径（/tmp/swebench_repos 等）
  3. 对应明确的 MI 机制解释（attention_sink / context_ignorance 等）

输出：data/mi_skills/library.json（兼容 SkillRetriever/SkillInjector 的 CodingSkill 格式）

Usage:
  python scripts/build_mi_skills_from_e57a.py
  python scripts/build_mi_skills_from_e57a.py --validate   # 打印摘要并验证格式
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

E57A_RESULTS = PROJECT_ROOT / "data/evaluation/ca_rewind_e57a_hicondenser_cleanmem_20260607_141411/results.jsonl"
OUTPUT_PATH = PROJECT_ROOT / "data/mi_skills/library.json"


# ─────────────────────────────────────────────────────────────────────────────
# MI-driven skills (手工归纳，基于 E57a 实验数据)
# 每条 skill 标注了：
#   - mi_error_type: 对应的机制错误类型
#   - e57a_evidence: 在 E57a 中观察到该模式的任务数
#   - generalization: 泛化依据说明
# ─────────────────────────────────────────────────────────────────────────────

_MI_SKILLS_RAW = [

    # ── attention_sink (29 cases, 34% success) ────────────────────────────
    {
        "name": "assign_immutable_method_result",
        "document": (
            "Apply when editing code that calls string, bytes, or list methods that return new objects. "
            "Python strings and bytes are immutable — methods like str.replace(), bytes.replace(), "
            "str.strip(), str.upper() do NOT modify in-place; they return new objects. "
            "This is the top attention_sink failure in E57a: agent edits the call but forgets the assignment."
        ),
        "content": (
            "1. When you write or edit a line calling str/bytes methods (replace, strip, encode, decode, upper, lower, etc.), "
            "ALWAYS verify the result is assigned: `x = x.replace(...)` not `x.replace(...)`.\n"
            "2. Check the SURROUNDING lines of your edit: is the return value used?\n"
            "3. For list methods that return None (sort, reverse, append), verify you're NOT assigning."
        ),
        "actions": ["file_edit", "file_read"],
        "gotchas": [
            "str.replace() is NOT in-place — always assign the return value",
            "bytes.replace(), encode(), strip() all return new objects",
            "Common mistake: editing the method call but the assignment line is missing",
        ],
        "gene": {
            "keywords": ["replace", "strip", "encode", "decode", "upper", "lower", "immutable", "assign", "return"],
            "summary": "Assign return value of immutable string/bytes methods",
            "strategy": [
                "Verify assignment exists when calling string/bytes methods",
                "Check both the method call and the assignment in the same line",
            ],
            "avoid": ["Do not call string methods without capturing the return value"],
        },
        "metadata": {
            "mi_error_type": "attention_sink",
            "e57a_evidence": 3,
            "source_tasks": ["astropy__astropy-6938"],
            "source_repo": "multi",
            "source_benchmark": "swebench_lite",
            "extraction_epoch": 1,
            "success_count": 3,
            "usage_count": 3,
        },
    },

    {
        "name": "extract_key_info_from_observation",
        "document": (
            "Apply when the previous step produced a long or truncated observation. "
            "Attention sink to separator tokens (===, ---, newlines) causes agent to miss critical "
            "information (error messages, file paths, function names) present in the observation. "
            "E57a evidence: agent had correct information in observation but failed to reference it."
        ),
        "content": (
            "1. Before generating your next action, scan the CURRENT observation for:\n"
            "   - The specific error message (first line of traceback)\n"
            "   - The exact file path mentioned in the error\n"
            "   - The function/class name involved\n"
            "2. Explicitly reference this extracted information in your action.\n"
            "3. If observation is truncated, specifically look for error lines (lines with 'Error:', 'Traceback', 'FAILED')."
        ),
        "actions": ["bash", "file_read"],
        "gotchas": [
            "Long observations with many separator lines cause sink — manually locate the error line",
            "The critical file path/function name is usually in the observation, not in memory",
            "Look for the DEEPEST project frame in tracebacks (not stdlib frames)",
        ],
        "gene": {
            "keywords": ["observation", "truncated", "error", "traceback", "extract", "locate", "key"],
            "summary": "Explicitly extract error details from observation before acting",
            "strategy": [
                "Find the first project-level frame in traceback",
                "Extract exact file path and line number",
                "Use that exact path in next action",
            ],
            "avoid": ["Do not act based on memory of previous steps; re-read current observation"],
        },
        "metadata": {
            "mi_error_type": "attention_sink",
            "e57a_evidence": 5,
            "source_tasks": ["django__django-11019", "matplotlib__matplotlib-25332", "mwaskom__seaborn-3010"],
            "source_repo": "multi",
            "source_benchmark": "swebench_lite",
            "extraction_epoch": 1,
            "success_count": 5,
            "usage_count": 5,
        },
    },

    {
        "name": "prioritize_code_fix_over_environment_debug",
        "document": (
            "Apply when a code fix task encounters environment errors (test runner failure, "
            "import errors during verification). Goal: fix the source code, not the environment. "
            "E57a evidence: agent drifted into environment debugging, losing focus on the code fix (attention_sink + goal_drift)."
        ),
        "content": (
            "When your task is to fix a bug and you encounter environment errors:\n"
            "1. Skip environment debugging UNLESS it completely blocks code inspection (e.g., cannot read files).\n"
            "2. Implement the code fix directly in the source file.\n"
            "3. Only return to environment issues after the fix is complete.\n"
            "Exception: ModuleNotFoundError when trying to INSTALL — run pip install -e . first."
        ),
        "actions": ["file_edit"],
        "gotchas": [
            "Test runner errors during verification do not need fixing — fix the bug first",
            "Django settings errors when running scripts are irrelevant to the code fix",
            "Exception: if you cannot read the source files, fix the path/env issue first",
        ],
        "gene": {
            "keywords": ["environment", "test", "debug", "fix", "code", "priority", "skip"],
            "summary": "Implement code fix directly, skip environment debugging",
            "strategy": [
                "Identify the source file to fix",
                "Edit it directly without environment validation",
                "Run tests only after fix is complete",
            ],
            "avoid": ["Do not spend steps debugging environment when the task is a code fix"],
        },
        "metadata": {
            "mi_error_type": "attention_sink",
            "e57a_evidence": 4,
            "source_tasks": ["django__django-12983", "django__django-12113"],
            "source_repo": "multi",
            "source_benchmark": "swebench_lite",
            "extraction_epoch": 1,
            "success_count": 4,
            "usage_count": 4,
        },
    },

    # ── context_ignorance (15 cases, 47% success) ─────────────────────────
    {
        "name": "read_full_implementation_before_modifying",
        "document": (
            "Apply before modifying ANY function, method, or class. "
            "Context ignorance: agent writes new implementation without reading existing code, "
            "resulting in incomplete or semantically incorrect edits. "
            "E57a evidence: top cause in 15 cases — agent modified function without cat/view."
        ),
        "content": (
            "Before ANY code modification:\n"
            "1. Run `cat -n <file> | head -200` starting from the function/class definition line.\n"
            "2. Read the COMPLETE function body, including: input validation, edge cases, return value.\n"
            "3. Identify what the existing code ALREADY does correctly (don't overwrite working logic).\n"
            "4. Write your modification to EXTEND or PATCH, not blindly overwrite."
        ),
        "actions": ["file_read", "bash"],
        "gotchas": [
            "Viewing only the first few lines of a function misses edge cases",
            "Always read the COMPLETE function — complex functions can be 50+ lines",
            "Reading the function calling yours (caller context) often reveals the expected interface",
        ],
        "gene": {
            "keywords": ["read", "view", "cat", "inspect", "existing", "implementation", "before", "modify"],
            "summary": "Always read complete function implementation before modifying",
            "strategy": [
                "cat the file from function definition to end of function",
                "Understand existing logic before writing new code",
                "Modify the minimum necessary, preserve working logic",
            ],
            "avoid": ["Never rewrite a function without reading its current implementation"],
        },
        "metadata": {
            "mi_error_type": "context_ignorance",
            "e57a_evidence": 7,
            "source_tasks": ["astropy__astropy-12907", "matplotlib__matplotlib-22835", "django__django-16910"],
            "source_repo": "multi",
            "source_benchmark": "swebench_lite",
            "extraction_epoch": 1,
            "success_count": 7,
            "usage_count": 7,
        },
    },

    {
        "name": "verify_directory_before_file_creation",
        "document": (
            "Apply before writing to any file path, especially /tmp/ paths. "
            "E57a evidence: 4 cases where agent tried to write to non-existent directories "
            "(common in ICPC tasks, also in SWE-bench when writing test scripts)."
        ),
        "content": (
            "Before writing or creating any file:\n"
            "1. Run `ls <parent_directory>` to verify the directory exists.\n"
            "2. If NOT found, run `mkdir -p <parent_directory>`.\n"
            "3. For /tmp/mica_* paths: they are created per-task — verify with `ls /tmp/ | grep <task_prefix>`.\n"
            "4. Then write the file."
        ),
        "actions": ["bash", "file_edit"],
        "gotchas": [
            "/tmp/ subdirectories are task-specific and may not pre-exist",
            "FileNotFoundError on write means the DIRECTORY is missing, not the file",
            "mkdir -p creates all parent directories safely",
        ],
        "gene": {
            "keywords": ["directory", "create", "file", "mkdir", "path", "tmp", "verify", "exists"],
            "summary": "Verify directory exists before writing files; mkdir -p if needed",
            "strategy": [
                "Check parent directory exists with ls",
                "Run mkdir -p to create directory if missing",
                "Then write the file",
            ],
            "avoid": ["Never write to a path without verifying the parent directory exists"],
        },
        "metadata": {
            "mi_error_type": "context_ignorance",
            "e57a_evidence": 4,
            "source_tasks": ["icpc_2024_D_59", "icpc_2024_J_54"],
            "source_repo": "icpc",
            "source_benchmark": "swebench_lite",
            "extraction_epoch": 1,
            "success_count": 4,
            "usage_count": 4,
        },
    },

    {
        "name": "install_package_before_testing",
        "document": (
            "Apply when test runner reports ModuleNotFoundError. "
            "E57a evidence: 3 cases (flask, django) where agent saw ImportError but continued "
            "without installing, causing repeated failures."
        ),
        "content": (
            "When you see 'ModuleNotFoundError: No module named X':\n"
            "1. STOP. Do not run tests again without fixing this first.\n"
            "2. In the repository root, run: `pip install -e .`\n"
            "3. For projects with test extras: `pip install -e '.[test]'`\n"
            "4. Only then re-run tests.\n"
            "Note: This is different from the CODE fix — do this BEFORE your code fix only "
            "if you cannot even read the source files."
        ),
        "actions": ["bash"],
        "gotchas": [
            "ModuleNotFoundError on import means the package is not installed, not a code bug",
            "pip install -e . installs in development mode — changes to source code take effect immediately",
            "Do this ONCE, then continue with the actual code fix",
        ],
        "gene": {
            "keywords": ["ModuleNotFoundError", "ImportError", "module", "install", "pip", "package"],
            "summary": "Run pip install -e . when ModuleNotFoundError blocks progress",
            "strategy": [
                "Identify the missing module from the error",
                "Run pip install -e . in repo root",
                "Continue with code fix",
            ],
            "avoid": ["Do not repeat test runs without fixing ModuleNotFoundError first"],
        },
        "metadata": {
            "mi_error_type": "context_ignorance",
            "e57a_evidence": 3,
            "source_tasks": ["pallets__flask-4992", "pallets__flask-5063", "django__django-14667"],
            "source_repo": "multi",
            "source_benchmark": "swebench_lite",
            "extraction_epoch": 1,
            "success_count": 3,
            "usage_count": 3,
        },
    },

    # ── early_commitment (15 cases, 40% success) ──────────────────────────
    {
        "name": "grep_to_verify_fix_location",
        "document": (
            "Apply after identifying a root cause but BEFORE editing any file. "
            "Early commitment: agent locks on a file name from the error message/keyword and "
            "edits it without verifying it's the correct location. "
            "E57a: 5 cases where agent edited wrong file (lookups.py instead of query_utils.py, etc.)."
        ),
        "content": (
            "After identifying a root cause:\n"
            "1. Run `grep -r '<key_function_or_class>' <repo> --include='*.py' -l` to find ALL files containing it.\n"
            "2. Read the top 2-3 candidate files to determine which one actually contains the bug.\n"
            "3. ONLY THEN edit the confirmed correct file.\n"
            "If the error mentions a specific class (e.g., Q, MigrationRecorder), search for its DEFINITION, "
            "not just mentions."
        ),
        "actions": ["bash", "file_read"],
        "gotchas": [
            "Error messages name the file where the error MANIFESTS, not where the bug IS",
            "Django/astropy have many files with similar names — grep is essential",
            "The fix location is often one level of abstraction ABOVE where the error occurs",
        ],
        "gene": {
            "keywords": ["grep", "locate", "verify", "file", "correct", "location", "search", "find"],
            "summary": "Grep to verify correct file location before editing",
            "strategy": [
                "Search for the key function/class name across all Python files",
                "Read top candidates to identify the actual bug location",
                "Edit only the confirmed file",
            ],
            "avoid": ["Never edit a file based on its name alone; always verify contents first"],
        },
        "metadata": {
            "mi_error_type": "early_commitment",
            "e57a_evidence": 5,
            "source_tasks": ["django__django-14016", "django__django-15202", "django__django-15996"],
            "source_repo": "multi",
            "source_benchmark": "swebench_lite",
            "extraction_epoch": 1,
            "success_count": 5,
            "usage_count": 5,
        },
    },

    {
        "name": "write_complete_implementation_in_one_step",
        "document": (
            "Apply when writing a new solution or replacing a function. "
            "Early commitment: agent writes incomplete code (truncated mid-function) and moves on, "
            "causing all subsequent steps to fail on syntax errors. "
            "E57a: 3 cases of truncated solution files."
        ),
        "content": (
            "When implementing a solution or rewriting a function:\n"
            "1. Write the COMPLETE implementation in one edit action — no stubs, no truncation.\n"
            "2. Include all: imports, function signature, complete body, return statement.\n"
            "3. After writing, verify with `python -c 'import ast; ast.parse(open(\"<file>\").read())'`.\n"
            "If the implementation is complex, outline it first in comments, then fill each section."
        ),
        "actions": ["file_edit", "bash"],
        "gotchas": [
            "Partial implementations (function cut off mid-line) block all subsequent progress",
            "Always check that the file is syntactically valid after writing",
            "For ICPC solutions: write the FULL algorithm, not pseudocode",
        ],
        "gene": {
            "keywords": ["complete", "implement", "solution", "write", "full", "syntax", "one step"],
            "summary": "Write the complete implementation in one edit, verify syntax",
            "strategy": [
                "Plan the full implementation structure before writing",
                "Write all code in one edit action",
                "Verify Python syntax with ast.parse",
            ],
            "avoid": ["Never write partial/truncated code that causes syntax errors"],
        },
        "metadata": {
            "mi_error_type": "early_commitment",
            "e57a_evidence": 3,
            "source_tasks": ["icpc_2024_I_7", "icpc_2024_K_30"],
            "source_repo": "icpc",
            "source_benchmark": "swebench_lite",
            "extraction_epoch": 1,
            "success_count": 3,
            "usage_count": 3,
        },
    },

    # ── goal_drift (12 cases, 33% success) ───────────────────────────────
    {
        "name": "redirect_to_source_fix_from_environment_drift",
        "document": (
            "Apply when agent has been doing environment operations (running scripts, checking config, "
            "debugging import errors) for ≥3 steps without touching source code. "
            "Goal drift: the task's primary goal (fix bug in source file) has been forgotten. "
            "E57a: 4 cases where agent spent 5-15 steps on environment before receiving CA redirect."
        ),
        "content": (
            "If you have NOT edited any source file for the last 3+ steps:\n"
            "1. STOP. Re-read the original task description.\n"
            "2. Identify: what is the EXACT file and function that needs to change?\n"
            "3. Edit it directly NOW. Skip any remaining environment validation.\n"
            "4. Environment issues will resolve once the correct code fix is in place."
        ),
        "actions": ["file_edit"],
        "gotchas": [
            "Symptoms of goal drift: running the same command, viewing files without editing",
            "The task is always about changing source code — return to that immediately",
            "Resist the urge to 'verify environment' before making the code change",
        ],
        "gene": {
            "keywords": ["drift", "environment", "redirect", "focus", "source", "fix", "task"],
            "summary": "Redirect from environment debugging back to source code fix",
            "strategy": [
                "Check if source code was modified in last 3 steps",
                "If not, re-read task and edit the target file directly",
                "Skip environment validation steps",
            ],
            "avoid": ["Do not spend more than 3 steps on environment issues without a code change"],
        },
        "metadata": {
            "mi_error_type": "goal_drift",
            "e57a_evidence": 4,
            "source_tasks": ["django__django-12983", "psf__requests-2674", "mwaskom__seaborn-3407"],
            "source_repo": "multi",
            "source_benchmark": "swebench_lite",
            "extraction_epoch": 1,
            "success_count": 4,
            "usage_count": 4,
        },
    },

    {
        "name": "find_correct_path_when_not_found",
        "document": (
            "Apply when a file path in your plan does not exist (ls returns empty, FileNotFoundError). "
            "Goal drift: agent repeats failed path attempts instead of finding the correct path. "
            "E57a: 3 cases where agent tried wrong paths repeatedly."
        ),
        "content": (
            "When a path does not exist:\n"
            "1. Run `find . -name '<filename>'` to locate the correct path.\n"
            "2. Run `ls <parent>/` to see what's actually there.\n"
            "3. For benchmark repos with hash-suffixed paths: use find from /tmp/ or from the repo root.\n"
            "4. Update your plan with the verified correct path before proceeding."
        ),
        "actions": ["bash"],
        "gotchas": [
            "SWE-bench repo paths include a hash suffix that changes per task",
            "find . -name is the most reliable way to locate any file",
            "Never guess a path; always verify with find or ls first",
        ],
        "gene": {
            "keywords": ["path", "find", "locate", "not found", "directory", "search", "correct"],
            "summary": "Use find command to locate correct path when expected path is missing",
            "strategy": [
                "Run find . -name '<filename>' to locate file",
                "Verify with ls the containing directory",
                "Use verified path in subsequent actions",
            ],
            "avoid": ["Never repeat actions with a path you already know doesn't exist"],
        },
        "metadata": {
            "mi_error_type": "goal_drift",
            "e57a_evidence": 3,
            "source_tasks": ["mwaskom__seaborn-3407", "mwaskom__seaborn-3190"],
            "source_repo": "multi",
            "source_benchmark": "swebench_lite",
            "extraction_epoch": 1,
            "success_count": 3,
            "usage_count": 3,
        },
    },

    # ── overconfident_hallucination (8 cases, 62% success) ───────────────
    {
        "name": "explain_and_correct_wrong_file_edit",
        "document": (
            "Apply when you discover you have been editing the wrong file/class. "
            "Overconfident hallucination: agent edits file A with high confidence, "
            "but the actual bug is in file B. "
            "E57a: 3 cases of wrong file (boundfield.py vs widgets.py, lookups.py vs query_utils.py)."
        ),
        "content": (
            "When you realize the wrong file was edited:\n"
            "1. Explicitly state: 'I was editing <wrong_file> but the bug is in <correct_file>.\n"
            "   Reason: <explain why the wrong file was irrelevant>.'\n"
            "2. Do NOT attempt to fix <wrong_file> further.\n"
            "3. If possible, revert wrong changes: `git diff --stat` then restore if needed.\n"
            "4. Edit <correct_file> with the correct fix."
        ),
        "actions": ["bash", "file_edit"],
        "gotchas": [
            "Similar method names (id_for_label) exist in multiple related files — always grep first",
            "The file mentioned in the failing test is where the test is, not necessarily where the fix goes",
            "Wrong file edits can introduce new bugs — revert if possible",
        ],
        "gene": {
            "keywords": ["wrong", "file", "correct", "revert", "explain", "mistake"],
            "summary": "Explicitly acknowledge wrong file and redirect to correct one",
            "strategy": [
                "State clearly which file was wrong and why",
                "Identify the correct file via grep",
                "Edit the correct file",
            ],
            "avoid": ["Do not continue editing a wrong file hoping it will work"],
        },
        "metadata": {
            "mi_error_type": "overconfident_hallucination",
            "e57a_evidence": 3,
            "source_tasks": ["django__django-14534", "django__django-16139"],
            "source_repo": "django",
            "source_benchmark": "swebench_lite",
            "extraction_epoch": 1,
            "success_count": 3,
            "usage_count": 3,
        },
    },

    {
        "name": "mkdir_before_writing_to_tmp_path",
        "document": (
            "Apply when writing solution files to /tmp/ paths in ICPC or scripting tasks. "
            "Overconfident hallucination: agent confidently writes to a path that doesn't exist, "
            "causing FileNotFoundError. "
            "E57a: 4 cases of this exact pattern."
        ),
        "content": (
            "Before writing ANY file to an absolute path:\n"
            "1. Run `ls <parent_directory>` or `ls /tmp/ | grep <prefix>` to verify it exists.\n"
            "2. If the directory is missing: `mkdir -p <parent_directory>`.\n"
            "3. Then write the file.\n"
            "For ICPC-style tasks: the working directory is usually pre-set — check with `pwd` first."
        ),
        "actions": ["bash", "file_edit"],
        "gotchas": [
            "The directory path in the task spec may differ from the actual filesystem path",
            "mkdir -p is idempotent — safe to run even if directory exists",
            "Check pwd first in ICPC tasks — the correct directory may already be set",
        ],
        "gene": {
            "keywords": ["mkdir", "tmp", "path", "directory", "create", "file", "write"],
            "summary": "Create parent directory before writing files to absolute paths",
            "strategy": [
                "Verify directory exists with ls",
                "Run mkdir -p if missing",
                "Write file to verified path",
            ],
            "avoid": ["Never write to a path without verifying the parent directory"],
        },
        "metadata": {
            "mi_error_type": "overconfident_hallucination",
            "e57a_evidence": 4,
            "source_tasks": ["icpc_2024_G_5", "icpc_2024_K_64"],
            "source_repo": "icpc",
            "source_benchmark": "swebench_lite",
            "extraction_epoch": 1,
            "success_count": 4,
            "usage_count": 4,
        },
    },

    # ── representation_collapse (4 cases, 75% success) ────────────────────
    {
        "name": "resolve_blocker_before_continuing",
        "document": (
            "Apply when the same error appears ≥2 consecutive times, or when agent has "
            "run the same command without making progress. "
            "Representation collapse: agent's hidden state converges to a loop, "
            "repeating the same failed approach. "
            "E57a: 3 cases resolved by explicitly fixing the root blocker first."
        ),
        "content": (
            "When you encounter the same error for the 2nd time:\n"
            "1. STOP immediately. Do NOT repeat the same action.\n"
            "2. Diagnose the ROOT CAUSE of the error (not a symptom):\n"
            "   - If ModuleNotFoundError: pip install -e .\n"
            "   - If file not found: use find to locate\n"
            "   - If git state issue: run git status to understand current state\n"
            "3. Fix the root cause FIRST.\n"
            "4. ONLY THEN proceed with the main task."
        ),
        "actions": ["bash"],
        "gotchas": [
            "Seeing the same error twice means your approach is fundamentally broken, not slightly off",
            "Root blockers hide the actual task — fix them first, unconditionally",
            "git restore --staged . fails in empty repos — check git status first",
        ],
        "gene": {
            "keywords": ["repeated", "error", "blocker", "stuck", "loop", "resolve", "same"],
            "summary": "Identify and fix root blocker when same error appears twice",
            "strategy": [
                "Recognize repeated error pattern (same error ≥2 times)",
                "Diagnose root cause (env, path, git state)",
                "Fix blocker first, then resume main task",
            ],
            "avoid": ["Never repeat the exact same failed action; change approach when stuck"],
        },
        "metadata": {
            "mi_error_type": "representation_collapse",
            "e57a_evidence": 3,
            "source_tasks": ["django__django-14667", "matplotlib__matplotlib-25442", "icpc_2024_A_98"],
            "source_repo": "multi",
            "source_benchmark": "swebench_lite",
            "extraction_epoch": 1,
            "success_count": 3,
            "usage_count": 3,
        },
    },

    # ── cot_unfaithfulness (7 cases, 14% success) ─────────────────────────
    {
        "name": "act_immediately_on_analysis_conclusion",
        "document": (
            "Apply after your analysis (think block) has identified the correct fix location. "
            "CoT unfaithfulness: agent's reasoning identifies the correct file/method, "
            "but the generated action edits something different or does nothing. "
            "E57a: only 1 success out of 7 cases — hardest error type to fix."
        ),
        "content": (
            "After identifying the fix in your analysis:\n"
            "1. If your analysis concluded 'the fix is in <file>.<method>', execute THAT EDIT NOW.\n"
            "2. Do not view another file first.\n"
            "3. Do not 'plan for next step' — act in THIS step.\n"
            "4. Your analysis conclusion IS your action plan. Execute it directly.\n"
            "Format: 'My analysis concluded X. Therefore I will now edit <file> to <specific change>.'"
        ),
        "actions": ["file_edit"],
        "gotchas": [
            "Common failure: analysis says 'fix in executor.py' but action views recorder.py",
            "If you know the answer, do not defer — implement it immediately",
            "The think block reaching a conclusion must be followed by the corresponding action",
        ],
        "gene": {
            "keywords": ["analysis", "conclude", "act", "execute", "immediately", "fix", "identified"],
            "summary": "Execute the fix identified in analysis immediately, without deferral",
            "strategy": [
                "Re-state the conclusion from analysis",
                "Execute the exact edit identified in analysis",
                "Do not introduce intermediate steps between analysis and action",
            ],
            "avoid": ["Never view a different file after your analysis concluded the fix location"],
        },
        "metadata": {
            "mi_error_type": "cot_unfaithfulness",
            "e57a_evidence": 2,
            "source_tasks": ["django__django-15252"],
            "source_repo": "django",
            "source_benchmark": "swebench_lite",
            "extraction_epoch": 1,
            "success_count": 2,
            "usage_count": 3,
        },
    },

    # ── shortcut_reasoning (5 cases, 20% success) ─────────────────────────
    {
        "name": "use_mro_for_inherited_attribute_access",
        "document": (
            "Apply when checking class attributes that may be defined in a parent class. "
            "Shortcut reasoning: agent uses cls.__dict__ (which only finds attributes defined "
            "DIRECTLY on the class) instead of getattr() which traverses the MRO. "
            "E57a: 1 success, 4 failures — hardest to detect without MI signal."
        ),
        "content": (
            "When accessing class attributes in Python:\n"
            "1. Use `getattr(cls, 'attr_name', default)` instead of `cls.__dict__.get('attr_name')`.\n"
            "2. To check all classes in MRO: `any('attr' in c.__dict__ for c in cls.__mro__)`.\n"
            "3. cls.__dict__ ONLY finds attributes defined directly on cls — NOT inherited ones.\n"
            "4. hasattr(cls, 'attr') uses getattr internally — prefer it over __dict__ checks."
        ),
        "actions": ["file_edit"],
        "gotchas": [
            "cls.__dict__ is a common beginner mistake for inheritance scenarios",
            "Django model fields use MRO extensively — always use getattr for Django class checks",
            "hasattr() and getattr() correctly traverse __mro__; __dict__ does not",
        ],
        "gene": {
            "keywords": ["__dict__", "getattr", "MRO", "inheritance", "class", "attribute", "parent"],
            "summary": "Use getattr/hasattr instead of cls.__dict__ for inherited attributes",
            "strategy": [
                "Replace cls.__dict__.get('attr') with getattr(cls, 'attr', None)",
                "Consider MRO traversal for complex inheritance scenarios",
                "Verify the fix handles both direct and inherited attributes",
            ],
            "avoid": ["Never use cls.__dict__ for attribute lookup when inheritance is involved"],
        },
        "metadata": {
            "mi_error_type": "shortcut_reasoning",
            "e57a_evidence": 2,
            "source_tasks": ["django__django-12284"],
            "source_repo": "django",
            "source_benchmark": "swebench_lite",
            "extraction_epoch": 1,
            "success_count": 1,
            "usage_count": 2,
        },
    },
]


def build_library() -> dict:
    """Build the library.json dict from raw skill definitions."""
    now = datetime.now(timezone.utc).isoformat()
    skills_out = []
    for raw in _MI_SKILLS_RAW:
        # Ensure metadata has all required fields
        meta = raw.get("metadata", {})
        meta.setdefault("skill_type", "functional")
        meta.setdefault("created_at", now)
        meta.setdefault("modified_at", now)
        raw["metadata"] = meta
        # Ensure gene exists
        if "gene" not in raw:
            raw["gene"] = {
                "keywords": [],
                "summary": raw["name"].replace("_", " "),
                "strategy": [],
                "avoid": [],
            }
        skills_out.append(raw)

    return {
        "version": "1.0",
        "created_at": now,
        "source": "E57a MI analysis (build_mi_skills_from_e57a.py)",
        "skills": skills_out,
    }


def validate_library(lib: dict) -> None:
    """Print summary and validate required fields."""
    skills = lib["skills"]
    print(f"\n{'='*60}")
    print(f"MI Skills Library Summary")
    print(f"{'='*60}")
    print(f"Total skills: {len(skills)}")
    print(f"Source: {lib.get('source', 'N/A')}")
    print()

    by_type: dict[str, list[str]] = {}
    for s in skills:
        et = s["metadata"].get("mi_error_type", "unknown")
        by_type.setdefault(et, []).append(s["name"])

    for et, names in sorted(by_type.items()):
        print(f"  {et} ({len(names)} skills):")
        for n in names:
            print(f"    - {n}")

    print(f"\nRequired fields check:")
    required = ["name", "document", "content", "actions", "metadata", "gene"]
    missing_any = False
    for s in skills:
        for f in required:
            if f not in s:
                print(f"  MISSING '{f}' in skill '{s.get('name', '?')}'")
                missing_any = True
    if not missing_any:
        print(f"  All {len(skills)} skills have required fields ✅")

    # Check for task-specific content (should not appear in skills)
    task_markers = ["/tmp/swebench_repos", "django__django-", "astropy__astropy-"]
    print(f"\nTask-specific content check:")
    task_specific_found = False
    for s in skills:
        combined = s["document"] + s["content"]
        for marker in task_markers:
            if marker in combined:
                print(f"  ⚠️  Skill '{s['name']}' contains task-specific marker: {marker}")
                task_specific_found = True
    if not task_specific_found:
        print(f"  No task-specific content found ✅")


def main():
    parser = argparse.ArgumentParser(description="Build MI skills library from E57a results")
    parser.add_argument("--validate", action="store_true", help="Print summary and validate only")
    parser.add_argument("--output", default=str(OUTPUT_PATH), help="Output path for library.json")
    args = parser.parse_args()

    lib = build_library()

    if args.validate:
        validate_library(lib)
        return

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(lib, f, ensure_ascii=False, indent=2)

    validate_library(lib)
    print(f"\n✅ Library saved to: {out_path}")
    print(f"   ({len(lib['skills'])} skills)")


if __name__ == "__main__":
    main()
