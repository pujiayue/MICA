"""Shared main-L1 input policy; no locator or outcome-dependent selection."""
import json
import os
import re
from pathlib import Path

CORE = ('locator_only', 'mi_only', 'skills_only', 'mi_skills')
ARMS = CORE + ('llm_only', 'threshold020', 'threshold040')
MI_ARMS = {'mi_only', 'mi_skills', 'threshold020', 'threshold040'}
SKILL_ARMS = {'skills_only', 'mi_skills', 'threshold020', 'threshold040'}

def arm():
    value = os.environ.get('MICA_ABLATION_ARM', 'mi_skills')
    if value not in ARMS:
        raise ValueError(value)
    return value

def threshold(value):
    return {'threshold020': .20, 'threshold040': .40}.get(value, .28)

def record(event, value):
    folder = os.environ.get('MICA_ABLATION_JOB_DIR')
    if folder:
        with (Path(folder)/(event+'.jsonl')).open('a') as stream:
            stream.write(json.dumps(value, ensure_ascii=False, default=str)+'\n')

def analysis_inputs(probes, guide, paper, skills):
    """Project before the original CA analysis call, retaining raw skills in audit."""
    variant = arm()
    return (probes if variant in MI_ARMS else {},
            guide if variant in MI_ARMS else '',
            paper if variant in MI_ARMS else '',
            re.sub(r'(?m)^Success criteria: ([^\n]*)',
                   lambda match: 'Success criteria: '+repair_check(match.group(1)),
                   skills) if variant in SKILL_ARMS else '')


_MI_METRIC = re.compile(
    r'\b(?:entropy|hidden[ -‑]state norm|attention to goal|top[ -‑]?1 probability|'
    r'top[ -‑]?1[ -‑]top[ -‑]?2 margin|logits? margin)\b', re.I)
_NUMERIC_COMPARISON = re.compile(r'(?:[<>≤≥]=?|\b(?:above|below|exceeds?|at least|at most))\s*\d', re.I)


def repair_check(criteria):
    """Replace frozen case heuristics with an externally checkable criterion."""
    if _MI_METRIC.search(criteria) and _NUMERIC_COMPARISON.search(criteria):
        return 'Verify the issue-specific behavior with a targeted test.'
    return criteria

def sections(guidance):
    tags = ('Applicable scenarios:', 'Analysis procedure:', 'Success criteria:', 'Gotchas:')
    result = {}
    for index, tag in enumerate(tags):
        if tag not in guidance:
            result[tag] = ''
            continue
        tail = guidance.split(tag, 1)[1]
        for later in tags[index+1:]:
            tail = tail.split(later, 1)[0]
        result[tag] = tail.strip()
    return result

def compact(text, limit):
    text = re.sub(r'\s+', ' ', str(text)).strip()
    if len(text) <= limit:
        return text
    # Prefer the end of a sentence; annotate any unresolved clipping.
    head = text[:max(0, limit-12)]
    ends = [m.end() for m in re.finditer(r'[.!?。！？](?:\s|$)', head)]
    return (head[:ends[-1]] if ends and ends[-1] > limit//2 else head) + ' [excerpt]'

def skill_summary(skill, budget=330):
    pieces = sections(skill.guidance)
    # Reserve separately for procedure, caution and validation. Never use the
    # serialized title/cosine prefix as a substitute for those contents.
    overhead = len(f'[{skill.skill_id}] Do: ; Avoid: ; Check: ')
    available = budget - overhead
    if available < 65:
        raise ValueError('skill field budget too small')
    procedure = int(available * .50)
    caution = int(available * .22)
    validation = available - procedure - caution
    return (f'[{skill.skill_id}] '
            f'Do: {compact(pieces["Analysis procedure:"], procedure)}; '
            f'Avoid: {compact(pieces["Gotchas:"], caution)}; '
            f'Check: {compact(repair_check(pieces["Success criteria:"]), validation)}')

def prerequisite(skill_id, query):
    """Conservative prerequisites derived from frozen skill procedures, not evals.

    These reject mismatched *domains* only; no held-out outcome is consulted,
    no metric threshold is fitted and no claimed mechanism is confirmed here.
    """
    text = query.lower()
    required = {
        'skill_004_nested_compoundmodel_separability_error': r'compoundmodel|separability',
        'skill_005_detect_overconfident_hallucination_pipeline_len': r'pipeline',
        'skill_006_detect_exponent_dimension_error': r'exponent.{0,50}dimension|_collect_factor_and_dimension',
        'skill_007_handle_tool_name_mismatch': r'unknown tool|tool.{0,30}(?:not found|not available|invalid)|ambiguous truth|truth value of an array',
        'skill_009_detect_relative_path_in_file_editor': r'path.{0,80}(?:absolute|relative)|(?:absolute|relative).{0,40}path',
        'skill_010_shortcut_reasoning_unstacked_dataset_bug': r'unstack|stacked_array|mergeerror',
        'skill_011_detect_missing_tool_and_fallback': r'command not found|no module named|modulenotfounderror|not found in path|missing (?:tool|dependency|package)',
        'skill_012_detect_file_editor_error': r'file.?editor.{0,80}(?:null|empty|error)|invalid .?path.? parameter|no replacement was performed|path.{0,80}does not exist',
    }
    pattern = required.get(skill_id)
    return pattern is None or re.search(pattern, text, re.S) is not None

def compose(localization, evidence, next_actions, calibrated_summary):
    if localization.abstained or not evidence.automatic_redo_ready:
        raise RuntimeError('incomplete frozen location or real audit evidence')
    variant = arm()
    pure = localization.locator_feedback
    if not pure or len(pure) > 4100:
        raise ValueError('missing or oversized frozen pure feedback')
    if variant == 'locator_only':
        record('feedback_composed', {'arm': variant, 'feedback': pure,
            'localization': dict(localization.__dict__), 'audit_only_evidence': evidence.to_audit_dict(),
            'next_actions_used': '', 'summary_chars': 0})
        return pure
    before = localization.immutable_digest
    limit = min(1900, 6000 - len(pure) - 2)
    lines = ['[Task-specific redo guidance; frozen location unchanged]']
    if variant in MI_ARMS:
        lines += ['MI evidence ('+', '.join(evidence.mi_doc_ids)+'): '+compact(calibrated_summary, 300),
                  'These diagnostic measurements are not causal proof about the original Act run.']
    correction = 'Current correction and issue-related verification: '+compact(next_actions, 850)
    lines += [correction]
    if variant in SKILL_ARMS:
        if evidence.no_skill_match:
            lines += ['Skills: no_skill_match']
        elif evidence.skills:
            budget = (limit - len('\n'.join(lines)) - len(evidence.skills)) // len(evidence.skills)
            lines += [skill_summary(s, budget) for s in evidence.skills]
    # Generated feedback is an actionable <=900-char main-entry instruction;
    # later rounds consume the actual revised instruction, not a cached one.
    addon = '\n'.join(lines)
    if len(addon) > limit:
        raise ValueError('structured redo summary exceeded sealed 1900-char budget')
    result = pure+'\n\n'+addon
    assert len(result) <= 6000 and result.startswith(pure)
    assert localization.immutable_digest == before
    record('feedback_composed', {'arm': variant, 'feedback': result,
        'localization': dict(localization.__dict__), 'audit_only_evidence': evidence.to_audit_dict(),
        'next_actions_used': next_actions, 'summary_chars': len(addon)})
    return result
