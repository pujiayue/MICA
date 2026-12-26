#!/usr/bin/env python3
"""Distill training failure mechanisms into conditional repair records."""

import argparse
import hashlib
import json
import re
from pathlib import Path


ALGORITHM = 'contract_divergence_replay_v20'


STAGES = {
    'acceptance_contract': 'SPEC',
    'behavioral_owner': 'OWNER',
    'state_context': 'STATE',
    'bounded_progress': 'PROGRESS',
    'interface_reality': 'SHAPE',
    'edit_integrity': 'DELTA',
    'runtime_proof': 'PROOF',
}

PROTOCOL_INSTRUCTION = (
    'Activate a WHEN clause only when the issue, loaded code, or an existing test supplies '
    'evidence. Before editing, ledger exact requested/preserved observations, the real path to '
    'each final effect, and actual boundary values/types/API/terminal states. Use the nearest '
    'existing test or its code to locate the first contract divergence; only then select the edit '
    'boundary—proximity and fewest lines are not ownership. After editing, replay the same ledger '
    'in the supplied runtime.'
)

DECISION_PRECEDENCE = [
    'issue_exact_observables_and_explicit_preservation',
    'loaded_existing_test_and_runtime_contract',
    'first_contract_divergence_on_each_evidenced_path',
    'smallest_complete_behavior_delta',
    'same_ledger_replay_and_final_diff',
    'new_tests_or_speculation',
]

CONFLICT_POLICY = [
    'Exact issue and existing-test evidence beats symmetry, normalization, and general cleanup.',
    'Select an edit boundary by the first demonstrated contract divergence; locality and line '
    'count do not establish behavioral ownership.',
    'A loaded existing test outranks a self-authored snippet; neither new tests nor scaffolding '
    'can close an unresolved existing failure.',
]

CAUSAL_ABSTRACTION = (
    'complete training diagnosis plus verified successful-redo patch shape -> clause-local '
    'applicability, exact changed/preserved observations, executable path replay, first contract '
    'divergence, actual interface and terminal representations, complete product delta, and '
    'same-test runtime proof; regexes route but never replace source evidence'
)

CORRECTION_POLICY = (
    'retain safe supplied correction clauses at source scope; attach only operation clauses that '
    'match a routed claim, mark unmatched claims diagnosis-only instead of projecting unrelated '
    'correction text, and exclude environment workarounds, validation substitutes, scope evasion, '
    'and unsupported product-edit bans; render only merged general safeguards'
)

COMPLETION_RULE = (
    'Stop only when the same ledger replays: requested outputs are exact, preserved observations '
    'are unchanged, every evidenced final effect is reached, and terminal paths terminate. '
    'Inspect the whole diff. Only relevant existing assertions with zero exit in the supplied '
    'runtime close work.'
)

CORRECTION_EXCLUSION_RULES = [
    (
        'environment_only_workaround',
        r'\bpip install\b|\bsitecustomize\b|DJANGO_SETTINGS_MODULE|'
        r'\bgit (?:add|commit)\b|\bproxy package\b|'
        r'\bconfigure (?:the )?(?:project|settings|environment)\b',
    ),
    (
        'validation_only_substitute',
        r'\b(?:add|create|write) (?:(?:a|new|a new) )?(?:unit |regression )?test(?:s| case)?\b|'
        r'\btest.only (?:fix|change|patch)\b',
    ),
    (
        'unsupported_product_scope_ban',
        r'\bdo not modify (?:the )?(?:core|library|source)|'
        r'\bwithout modifying (?:the )?(?:core|library|source)|'
        r'\bdo not modify [^.]{0,40}(?:internal code|source files?)',
    ),
    (
        'scope_evasion_workaround',
        r'\buse (?:a )?(?:custom )?(?:wrapper|subclass|proxy) instead\b|'
        r'\bmonkey[ -]?patch\b',
    ),
]

# Each dependency is a condition -> action -> verification obligation. Its
# diagnosis patterns establish applicability. Correction patterns retain only
# general operations from feedback that led to a successful redo; neither kind
# of regex is itself treated as evidence or rendered as a target solution.
CAUSAL_DEPENDENCIES = {
    'state_partition': {
        'mechanism': 'acceptance_contract',
        'condition': 'one issue contains alternatives, examples, a directional request, or behavior to preserve',
        'action': 'record each explicit requested observable and evidenced preserved neighbor without inventing an inverse or reciprocal requirement',
        'check': 'replay the same observations through production and compare every requested and preserved result exactly',
        'prompt': 'explicit observations -> requested and preserved ledger -> exact replay',
        'patterns': [
            r'blanket', r'unconditional', r'intended behavior', r'only .* should',
            r'original implementation correctly', r'pre.provided vocabular',
            r'default method', r'expects? (?:an? |one )?(?:argument|value)',
            r'Content.Length', r'flag .* argument', r'preserv',
        ],
        'correction_patterns': [
            r'\bonly\b', r'\bremove\b', r'\brevert\b', r'\bguard\b',
            r'\bpreserv', r'\bspecial', r'\bmap\b', r'\binstead\b',
        ],
    },
    'exact_observable': {
        'mechanism': 'acceptance_contract',
        'condition': 'text, type, order, conversion, template shape, or side effect is observable',
        'action': 'record literal value, type, order, quoting, qualification, delimiters, context, and side effects from the issue or existing tests without normalization',
        'check': 'compare the final production observable to that authoritative representation, not to a plausible self-authored expectation',
        'prompt': 'authoritative observable and context -> no normalization -> exact replay',
        'patterns': [
            r'mis.orders? conditions', r'captured output', r'reordered arguments',
            r'dimension(?:less|s|al)?', r'conversion logic',
            r'unsigned.to.signed', r'signed.to.unsigned',
            r'corrupts? the captured',
        ],
        'correction_patterns': [
            r'\boutput\b', r'\breturn\b', r'\bformat', r'\bprint', r'\bconvert',
            r'\bdimension', r'\border', r'\bheader', r'\bescape', r'\bassert',
        ],
    },
    'artifact_reachability': {
        'mechanism': 'behavioral_owner',
        'condition': 'the visible behavior may have multiple constructors, hooks, entry paths, or a different loaded owner',
        'action': 'trace each evidenced observable from its real entry through transforms to the final emitter and locate the first contract divergence before selecting an edit boundary',
        'check': 'each evidenced path executes the behavior change and reaches its required final effect',
        'prompt': 'evidenced paths -> first contract divergence -> edit boundary -> final effects',
        'patterns': [
            r'wrong repository copy', r'applied to the wrong repository',
            r'code path .* never exercised',
            r'(?:never|not) (?:exercised|executed|used|reached|modified)',
            r'left the original .* unchanged', r'line was never executed',
            r'correct change.*wrong', r'wrong .*installation', r'local source tree',
        ],
        'correction_patterns': [
            r'\binspect\b', r'\blocate\b', r'\bopen\b', r'\bcorrect path\b',
            r'\blocal source\b', r'\bactual\b', r'\bundo\b', r'\brestore\b',
        ],
    },
    'value_propagation': {
        'mechanism': 'behavioral_owner',
        'condition': 'a replacement, shared state, or borrowed mutable value crosses calls',
        'action': 'observe where the value first violates an established mutation or propagation contract and repair that boundary while preserving demonstrated callers',
        'check': 'the value actually consumed downstream is correct without a stale original, one-caller shield, or masked symptom',
        'prompt': 'cross-call value -> first contract divergence -> consumed downstream value',
        'patterns': [
            r'still passed', r'not used consistently', r'original .* unchanged',
            r'conversion .* never exercised', r'duplicated and not used',
        ],
        'correction_patterns': [
            r'\bpass', r'\buse\b', r'\breplace', r'\bassign', r'\bsort',
            r'\bcallee\b', r'check_cv', r'materiali[sz]',
        ],
    },
    'option_state': {
        'mechanism': 'state_context',
        'condition': 'absent, bare, falsy, defaulted, explicit, duplicate, or sentinel forms differ',
        'action': 'inspect definitions, callers, and actual runtime representations before branching instead of inferring states from truthiness',
        'check': 'missing, false, true, empty, default, explicit, duplicate, and sentinel forms remain distinct where evidenced',
        'prompt': 'actual runtime forms -> evidenced state ledger -> no truthiness collapse',
        'patterns': [
            r'default method', r'expected one argument',
            r'requiring (?:an? )?argument', r'reordered arguments',
        ],
        'correction_patterns': [
            r'store_true', r'\bdefault', r'\brequired', r'\bargument',
            r'\bhandle', r'\bmap', r'\bspecial', r'\ballowed',
        ],
    },
    'lifetime_state': {
        'mechanism': 'state_context',
        'condition': 'input is borrowed, mutable, cached, consumable, reused, or representation depends on parent context',
        'action': 'reproduce the evidenced call or phase order, observe the value actually retained or consumed, and locate its first lifetime or context divergence',
        'check': 'fresh, repeated, opposite, standalone, nested, and ordered reuse preserve only the semantics evidenced for them',
        'prompt': 'retained or consumed value -> reproduce order -> first divergence -> replay',
        'patterns': [
            r'original .* unchanged', r'not used consistently',
            r'exhausted (?:iterator|generator)', r'single.pass',
            r'empty score list', r'materiali[sz]e a generator',
            r'captured output', r'reordered arguments',
        ],
        'correction_patterns': [
            r'\bcopy\b', r'check_cv', r'materiali[sz]', r'\breus', r'\bpreserv',
            r'\bcontext', r'\border',
        ],
    },
    'finite_progress': {
        'mechanism': 'bounded_progress',
        'condition': 'a loop, parser, retry, or consumer can reach a terminal state',
        'action': 'inspect the real sentinel representation, compare exact termination before broad content predicates, and require consume, advance, return, or raise on every pass',
        'check': 'end, empty, malformed, and exception paths terminate and expose completion; one timeout triggers progress inspection, never an unchanged retry',
        'prompt': 'actual sentinel -> exact terminal first -> monotonic progress or exposed exit',
        'patterns': [
            r'exhausted (?:iterator|generator)', r'single.pass',
            r'empty score list', r'materiali[sz]e a generator', r'repeated calls?',
            r'terminal (?:value|marker|sentinel)', r'\b(?:hang|timeout)\b',
        ],
        'correction_patterns': [
            r'check_cv', r'materiali[sz]', r'\breus', r'\bempty\b', r'\bstop\b',
            r'\breturn\b',
        ],
    },
    'binding_scope': {
        'mechanism': 'interface_reality',
        'condition': 'a name, helper, member, import, or class marker changes',
        'action': 'locate its loaded definition, import, declaration or metaclass rules, lifecycle, and adjacent house pattern before editing',
        'check': 'lookup, import, class construction, exact representation, and an existing caller succeed without an invented helper or structural rewrite',
        'prompt': 'loaded binding or declaration -> actual house rules -> construction plus caller',
        'patterns': [
            r'undefined', r'NameError', r'never imported', r'forgot to import',
            r'missing import', r'import .* never added', r'non.existent attribute',
            r'missing .* function',
        ],
        'correction_patterns': [
            r'\bimport\b', r'\bdefine\b', r'\bfully qualified\b', r'\bclass\b',
            r'\bfunction\b', r'\battribute\b', r'\bindent',
        ],
    },
    'call_contract': {
        'mechanism': 'interface_reality',
        'condition': 'an API, option, or signature changes',
        'action': 'inspect the loaded helper definition and existing call sites for parameter types, mutation, cursor movement, return semantics, grammar, and version signature before invoking it',
        'check': 'each evidenced form reaches the implementation, consumes the intended result, and preserves existing call shape',
        'prompt': 'helper definition plus call sites -> actual input and return contract -> consumed result',
        'patterns': [
            r'not implemented', r'unimplemented method', r'method signature',
            r'expects? (?:an? |one )?(?:argument|value)', r'argparse .* requiring',
        ],
        'correction_patterns': [
            r'\bcall', r'\bsignature\b', r'\bargument', r'\bmethod\b', r'\boption',
            r'\bwrapper\b', r'\bcheck',
        ],
    },
    'patch_application': {
        'mechanism': 'edit_integrity',
        'condition': 'a mechanical edit can miss its target or checkout',
        'action': 'after locating the first divergence, anchor the smallest complete behavior delta to loaded production source before adding validation artifacts',
        'check': 'the executing boundary and every evidenced path changed; tests, docs, fixtures, settings, debug code, or scratch alone do not close work',
        'prompt': 'first divergence established -> complete loaded product delta -> inspect diff',
        'patterns': [
            r'(?:str_)?replace', r'did not match', r'wrong (?:location|file path)',
            r'incorrect file path', r'file_editor', r'never applied', r'not modified',
            r'no change', r'faulty string replacement',
        ],
        'correction_patterns': [
            r'\blocate\b', r'\bexact\b', r'\breplace\b', r'\bopen\b', r'\binspect\b',
            r'\bcurrent content\b', r'\bfile path\b',
        ],
    },
    'structural_scope': {
        'mechanism': 'edit_integrity',
        'condition': 'an edit touches indentation, a class or function body, or a mapping',
        'action': 'preserve existing container and declaration structure and remove speculative, reciprocal, duplicate, debug, setup, and scratch hunks',
        'check': 'reread the complete final diff and parse or import each changed production file before behavior replay',
        'prompt': 'preserve structure -> task-only final diff -> parse then replay',
        'patterns': [
            r'indent', r'syntax', r'wrong indentation', r'stray lines', r'duplicat',
            r'corrupt', r'insert(?:ed|ing).* inside', r'outside the dict',
        ],
        'correction_patterns': [
            r'\bindent', r'\binside\b', r'\bremove\b', r'\bclean\b', r'\brevert\b',
            r'\brestore\b', r'\bduplicate', r'\bstructure\b',
        ],
    },
    'runtime_identity': {
        'mechanism': 'runtime_proof',
        'condition': 'a result depends on setup, dependency, checkout, or import origin',
        'action': 'use the supplied wrapper and nearest existing focused test against the loaded checkout; do not substitute a host interpreter or self-authored snippet',
        'check': 'relevant existing assertions ran after the final edit and exited zero against the changed production path',
        'prompt': 'loaded runtime -> supplied wrapper plus existing test -> changed path and zero',
        'patterns': [
            r'environment', r'installation', r'repository copy', r'import path',
            r'dependenc', r'local source tree', r'not properly (?:configured|initialized)',
            r'wrong .*installation', r'shadow', r'settings (?:module|configuration)',
            r'missing (?:the )?(?:package|dependency)', r'ModuleNotFoundError',
        ],
        'correction_patterns': [
            r'\brun\b', r'\bpath\b', r'\bsource tree\b', r'\binstall', r'\bsetup\b',
            r'\bimport\b', r'\bconfigured\b', r'\brestart\b',
        ],
    },
    'fresh_terminal': {
        'mechanism': 'runtime_proof',
        'condition': 'state can be stale or execution can outlive its caller',
        'action': 'establish the failure with the nearest existing test when feasible, then repeat that same authoritative path after the final edit in the evidenced order',
        'check': 'assertions and zero exit are required; a custom pass, failure, skip, crash, hang, timeout, missing output, or non-execution reopens the first divergence',
        'prompt': 'authoritative failure path -> final edit -> same path zero or reopen',
        'patterns': [
            r'running Python session', r'test collection', r'stale',
            r'compiled pattern', r'import failures?',
        ],
        'correction_patterns': [
            r'\brestart\b', r'\breload\b', r'\bre.run\b', r'\brun the tests?\b',
            r'\btest suite\b', r'\bimport\b', r'\bexception\b',
        ],
    },
}


def _patterns_for(mechanism):
    return [
        pattern
        for dependency in CAUSAL_DEPENDENCIES.values()
        if dependency['mechanism'] == mechanism
        for pattern in dependency['patterns']
    ]


# The rules are public. Supply actual instruction text in the private registry.
ROUTING = {name: _patterns_for(name) for name in STAGES}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def _changed_files(patch):
    """Return the exact file paths named by a unified git diff."""
    return list(dict.fromkeys(re.findall(
        r'^diff --git a/(.*?) b/.*$', patch, re.M
    )))


def _is_validation_artifact(path):
    """Separate product paths from tests and local validation scaffolding."""
    parts = path.split('/')
    name = parts[-1]
    return (
        'tests' in parts
        or name.startswith(('test_', 'tests_'))
        or name in {'tox.ini', 'pytest.ini', 'test_settings.py'}
    )


def _successful_redo_evidence(task_id, trajectory_path):
    """Bind an asserted redo to its actual successful, nonempty product patch."""
    path = Path(trajectory_path)
    if not path.is_file():
        raise ValueError('missing successful redo trajectory')
    raw = path.read_bytes()
    records = [
        json.loads(line)
        for line in raw.decode().splitlines()
        if line.strip()
    ]
    if not records or records[0].get('record_type') != 'meta':
        raise ValueError('invalid successful redo trajectory')
    if records[0].get('task_id') != task_id:
        raise ValueError('successful redo task mismatch')
    finishes = [record for record in records if record.get('record_type') == 'finish']
    if len(finishes) != 1 or finishes[0].get('success') is not True:
        raise ValueError('successful redo did not finish successfully')
    patch = finishes[0].get('final_patch')
    if not isinstance(patch, str) or not patch.strip():
        raise ValueError('successful redo has empty patch')
    changed_files = _changed_files(patch)
    if not changed_files:
        raise ValueError('successful redo patch has no changed files')
    validation_files = [
        filename for filename in changed_files if _is_validation_artifact(filename)
    ]
    production_files = [
        filename for filename in changed_files if filename not in validation_files
    ]
    if not production_files:
        raise ValueError('successful redo lacks a production change')
    return {
        'excluded_workaround':exclusion_reason("",patch),
        'trajectory_sha256': sha(raw),
        'final_patch_sha256': sha(patch.encode()),
        'changed_files': changed_files,
        'production_files': production_files,
        'validation_files': validation_files,
    }


def _diagnosis_clauses(diagnosis):
    """Keep the diagnostic clauses around matches, not only matched keywords."""
    normalized = ' '.join(diagnosis.split())
    return [
        clause.strip()
        for clause in re.split(r'(?<=[.!?;])\s+', normalized)
        if clause.strip()
    ]


def _excluded_correction_clauses(correction):
    """Identify supplied prescriptions that cannot support a general repair claim."""
    excluded = []
    for clause in _diagnosis_clauses(correction):
        for reason, pattern in CORRECTION_EXCLUSION_RULES:
            if re.search(pattern, clause, re.I):
                excluded.append({'clause': clause, 'reason': reason})
                break
    return list({item['clause']: item for item in excluded}.values())


def _correction_routes(correction, dependency_names):
    """Attach only claim-relevant corrective operations.

    A correction regex is routing evidence, not permission to project every
    safe sentence onto every claim.  The complete safe correction remains at
    source scope; an unmatched claim is marked diagnosis-only and gets no
    fabricated corrective operation evidence.
    """
    clauses = _diagnosis_clauses(correction)
    excluded = _excluded_correction_clauses(correction)
    excluded_text = {item['clause'] for item in excluded}
    routed = {}
    modes = {}
    eligible = [clause for clause in clauses if clause not in excluded_text]
    for name in dependency_names:
        patterns = CAUSAL_DEPENDENCIES[name]['correction_patterns']
        selected = list(dict.fromkeys(
            clause
            for clause in eligible
            if any(re.search(pattern, clause, re.I) for pattern in patterns)
        ))
        if selected:
            routed[name] = selected
            modes[name] = 'matched_operation_clauses'
        elif eligible:
            routed[name] = []
            modes[name] = 'diagnosis_only'
        else:
            raise ValueError('no non-conflicting corrective operation')
    return routed, modes, excluded


def _classify(diagnosis):
    """Return ordered mechanisms and clause-local applicability evidence.

    The complete diagnosis is preserved independently in every source record.
    A mechanism receives only the clauses that actually matched one of its
    dependency patterns, avoiding cross-claim projection from a broad category.
    """
    clauses = _diagnosis_clauses(diagnosis)
    cues = {}
    for name, patterns in ROUTING.items():
        matched = [
            clause
            for clause in clauses
            if any(re.search(pattern, clause, re.I) for pattern in patterns)
        ]
        if matched:
            cues[name] = list(dict.fromkeys(matched))
    return list(cues), cues


def _routing_evidence(diagnosis):
    """Return the exact clauses that caused each diagnosis-to-card route.

    The complete diagnosis remains the authoritative cue.  These clause links make
    the routing decision auditable without treating a matched keyword as the causal
    abstraction or copying the supplied corrective prescription.
    """
    clauses = _diagnosis_clauses(diagnosis)
    routed = {}
    for name, patterns in ROUTING.items():
        matched = [
            clause
            for clause in clauses
            if any(re.search(pattern, clause, re.I) for pattern in patterns)
        ]
        if matched:
            routed[name] = matched
    return routed


def _dependency_routes(diagnosis, mechanisms):
    """Link complete diagnoses to supported condition/action/check records."""
    clauses = _diagnosis_clauses(diagnosis)
    links = {mechanism: [] for mechanism in mechanisms}
    evidence = {}
    for name, dependency in CAUSAL_DEPENDENCIES.items():
        mechanism = dependency['mechanism']
        if mechanism not in links:
            continue
        matched = [
            clause
            for clause in clauses
            if any(
                re.search(pattern, clause, re.I)
                for pattern in dependency['patterns']
            )
        ]
        if matched:
            links[mechanism].append(name)
            evidence[name] = matched
    if any(not dependencies for dependencies in links.values()):
        raise ValueError('mechanism lacks causal dependency')
    return links, evidence


def source_diagnosis(row, original, methods):
    """Only for the new AdaMAST-only source route. Do not infer a failure
    mechanism from a fixed before-edit reminder shared by all examples.
    """
    if methods != ['L1-AdaMAST']:
        return original
    evidence = row.get('redo_evidence_audit') or {}
    text = str(evidence.get('mi_interpretation') or '').strip()
    if not (row.get('method_id') == 'L1-AdaMAST' and row.get('localization_reused')
            and evidence.get('mi_probe_ran') is True and evidence.get('mi_doc_ids')
            and evidence.get('mi_raw_values') and text):
        raise ValueError('AdaMAST source requires a case-specific training diagnosis')
    return ' '.join(text.split())


def recovery_fields(row, successful_round):
    """Prefer what Act actually received over the locator's formatting."""
    full = str(successful_round.get("ca_feedback") or "")
    item=row.get("successful_guidance") or {}
    if item and item.get("round")!=successful_round.get("round_num"):
        raise ValueError("successful round mismatch")
    original=(item.get("diagnosis") or (row.get("localization_result") or {}).get("error_reason")
              or row.get("locate_reason") or "")
    mechanism=item.get("mechanism") or (row.get("redo_evidence_audit") or {}).get("mi_interpretation") or ""
    correction=item.get("correction") or ""
    if "4. Redo and verification [PRESERVE]" in full:
        delivered=full.rsplit("4. Redo and verification [PRESERVE]",1)[1].strip()
        if correction and delivered!=correction:
            raise ValueError("recorded advice differs from delivered advice")
        correction=delivered
    legacy=re.search(r"Diagnosis:\s*(.*?)\s*Corrective guidance:",full,re.S)
    if legacy:
        original=original or legacy[1]
        correction=correction or full[legacy.end():].strip()
    if not (original or mechanism) or not correction or correction not in full:
        raise ValueError("missing verified diagnosis or delivered correction")
    return " ".join((original+" "+mechanism).split()),correction


def exclusion_reason(correction,patch):
    for clause in _diagnosis_clauses(correction):
        if re.search(r"\b(?:never|do not|avoid|without|must not|don't)\b",clause,re.I):
            continue
        if re.search(r"\b(?:pip install|conda install|sitecustomize|monkey[ -]?patch|test.only (?:fix|change|patch))\b",clause,re.I):
            return "workaround or test-only repair"
    if re.search(r"(?mi)^\+(?!\+\+).*(?:\bmonkeypatch\.|\bpip install\b|sys\.path\.(?:append|insert))",patch):
        return "runtime/environment workaround in patch"
    return ""


def build(combined, source_manifest, train_path, test_path, out):
    old = json.loads(source_manifest.read_text())
    if __package__:
        from .study_protocol import ids
    else:
        from study_protocol import ids
    if __package__:
        from .vep_card_instructions import read_cards
    else:
        from vep_card_instructions import read_cards
    instructions, registry_hash = read_cards(STAGES, old.get("card_instructions_sha256"))
    train,test=ids(train_path),ids(test_path)
    if not old.get("source_model") or not old.get("source_benchmark") or old.get("split_role","train")!="train":
        raise ValueError("missing training source identity")
    excluded={}
    train_sha = sha(('\n'.join(sorted(train)) + '\n').encode())
    test_sha = sha(('\n'.join(sorted(test)) + '\n').encode())
    if sha(combined.read_bytes()) != old['source_results_sha256']:
        raise ValueError('source results checksum mismatch')
    if old.get('train_ids_sha256') not in (None, train_sha):
        raise ValueError('train ids checksum mismatch')

    original = set(old['source_task_ids'])
    # Exclude targets before their result rows or feedback are inspected.
    sources = original - test
    if not old['frozen'] or not sources or not original <= train:
        raise ValueError('invalid frozen training provenance')

    rows = {}
    for line in combined.read_text().splitlines():
        row = json.loads(line)
        if row['task_id'] in sources:
            if row['task_id'] in rows:
                raise ValueError('duplicate training source')
            rows[row['task_id']] = row
    if set(rows) != sources:
        raise ValueError('training coverage mismatch')

    evidence = []
    groups = {name: [] for name in STAGES}
    group_cues = {name: {} for name in STAGES}
    group_dependencies = {name: {} for name in STAGES}
    group_dependency_evidence = {name: {} for name in STAGES}
    group_claim_evidence = {name: {} for name in STAGES}
    for task_id, row in sorted(rows.items()):
        methods=set(old['source_methods'])
        if not methods <= {'L1-AgentTracer','L1-LLMJudge','L1-AdaMAST'} or row.get('method_id') not in methods:
            raise ValueError('L1 source arm mismatch')
        if row.get("pure_success_fallback_used") or row.get("training_write_error"):
            raise ValueError("invalid source or incomplete training transaction")
        if row.get("ground_truth_assisted"):
            if not (row.get("ground_truth_prior_result_sha256") and row.get("ground_truth_sha256")
                    and "train" in str(row.get("ground_truth_source","")).lower()):
                raise ValueError("assisted source lacks train-only reference provenance")
        rounds = [item for item in row.get('rounds', []) if item.get('rewind_success') is True]
        if not rounds:
            raise ValueError('missing successful redo')
        successful_round = rounds[0]
        full = str(successful_round.get('ca_feedback') or '')
        diagnosis,correction = recovery_fields(row,successful_round)
        if exclusion_reason(correction,""):
            excluded[task_id]="workaround or test-only repair"
            continue
        diagnosis = source_diagnosis(row, diagnosis, old['source_methods'])
        labels, cues = _classify(diagnosis)
        routing_evidence = _routing_evidence(diagnosis)
        dependency_links, dependency_evidence = _dependency_routes(diagnosis, labels)
        if not labels:
            raise ValueError('unclassified source: ' + task_id)
        if set(routing_evidence) != set(labels):
            raise ValueError('inconsistent diagnosis routing: ' + task_id)
        dependency_names = [
            dependency
            for mechanism in labels
            for dependency in dependency_links[mechanism]
        ]
        correction_evidence, correction_modes, excluded_corrections = _correction_routes(
            correction, dependency_names
        )
        excluded_text = {item['clause'] for item in excluded_corrections}
        eligible_corrections = list(dict.fromkeys(
            clause
            for clause in _diagnosis_clauses(correction)
            if clause not in excluded_text
        ))
        redo_path = successful_round.get('new_trajectory_path')
        if not isinstance(redo_path, str) or not redo_path:
            raise ValueError('missing successful redo provenance')
        try:
            redo_patch_evidence = _successful_redo_evidence(task_id, redo_path)
        except ValueError as exc:
            if "lacks a production change" not in str(exc):
                raise
            excluded[task_id]="no production change"
            continue
        if redo_patch_evidence.pop("excluded_workaround"):
            excluded[task_id]="runtime workaround"
            continue
        if row.get('final_success') is not True:
            raise ValueError('source redo is not a final success')
        validation_protocol = row.get('validation_protocol')
        if not isinstance(validation_protocol, str) or not validation_protocol:
            raise ValueError('missing successful redo validation protocol')
        successful_redo = {
            'rewind_success': True,
            'final_success': True,
            'round_num': successful_round.get('round_num'),
            'trajectory_path': redo_path,
            'validation_protocol': validation_protocol,
            **redo_patch_evidence,
        }
        semantic_claims = {
            dependency_name: {
                'condition': CAUSAL_DEPENDENCIES[dependency_name]['condition'],
                'action': CAUSAL_DEPENDENCIES[dependency_name]['action'],
                'check': CAUSAL_DEPENDENCIES[dependency_name]['check'],
                'applicability_evidence': dependency_evidence[dependency_name],
                'corrective_operation_evidence': correction_evidence[dependency_name],
                'operation_evidence_mode': correction_modes[dependency_name],
                'successful_redo': successful_redo,
            }
            for dependency_name in dependency_names
        }
        for name in labels:
            groups[name].append(task_id)
            group_cues[name][task_id] = cues[name]
            for dependency in dependency_links[name]:
                group_dependencies[name].setdefault(dependency, []).append(task_id)
                group_dependency_evidence[name].setdefault(dependency, {})[task_id] = (
                    dependency_evidence[dependency]
                )
                group_claim_evidence[name].setdefault(dependency, {})[task_id] = (
                    semantic_claims[dependency]
                )
        evidence.append({
            'task_id': task_id,
            'split_role':'train',
            'ground_truth_assisted':bool(row.get('ground_truth_assisted')),
            'ground_truth_sha256':row.get('ground_truth_sha256',''),
            'prior_failure_sha256':row.get('ground_truth_prior_result_sha256',''),
            'mechanisms': labels,
            'mechanism_cues': cues,
            'routing_evidence': routing_evidence,
            'mechanism_dependencies': dependency_links,
            'dependency_routing_evidence': dependency_evidence,
            'semantic_claims': semantic_claims,
            'eligible_correction_clauses': eligible_corrections,
            'excluded_correction_clauses': excluded_corrections,
            'diagnosis': diagnosis,
            'supplied_correction': correction,
            'full_supplied_feedback': full,
            'feedback_sha256': sha(full.encode()),
            'source_model': old.get('source_model', 'gpt-oss-20b'),
            'extraction_policy': (
                'preserve the complete diagnosis while routing only clause-local applicability '
                'into semantic condition/action/check claims; retain safe correction context at '
                'source scope, attach only matched operation clauses, label unmatched claims '
                'diagnosis-only, exclude environment, validation-only, scope-evasion, and '
                'unsupported prescriptions, bind the actual successful redo trajectory and '
                'nonempty product patch shape, and render only compact merged general claims'
            ),
        })

    represented_sources = {
        task_id
        for task_ids in groups.values()
        for task_id in task_ids
    }
    sources-=set(excluded)
    if not sources:
        raise ValueError("no eligible sources remained")
    if represented_sources != sources:
        raise ValueError('incomplete source-to-mechanism coverage')

    skills = [
        {
            'name': 'l3v3_' + name,
            'content': content,
            'document': (
                'Conditional obligation gate grounded in clause-local diagnosis, matched '
                'correction when present, and actual successful-redo product-patch evidence.'
            ),
            'metadata': {
                'stage': STAGES[name],
                'source_tasks': groups[name],
                'source_cues': group_cues[name],
                'source_routing_evidence': {
                    task_id: next(
                        item['routing_evidence'][name]
                        for item in evidence
                        if item['task_id'] == task_id
                    )
                    for task_id in groups[name]
                },
                'causal_dependencies': [
                    {
                        'name': dependency_name,
                        'condition': dependency['condition'],
                        'action': dependency['action'],
                        'check': dependency['check'],
                        'prompt': dependency['prompt'],
                        'source_tasks': group_dependencies[name][dependency_name],
                    }
                    for dependency_name, dependency in CAUSAL_DEPENDENCIES.items()
                    if (
                        dependency['mechanism'] == name
                        and dependency_name in group_dependencies[name]
                    )
                ],
                'source_dependency_evidence': group_dependency_evidence[name],
                'source_claim_evidence': group_claim_evidence[name],
                'repair_record': dict(zip(('condition', 'action', 'check'),
                    [part.removeprefix(prefix).strip() for part, prefix in zip(
                        content.split('; ', 2), ('WHEN ', 'DO ', 'CHECK '))])),
                'activation': (
                    'precase_all_merged_once; issue, loaded code, existing tests, and runtime '
                    'determine applicability; locate first divergence and replay the same evidence '
                    'before completion'
                ),
            },
        }
        for name, content in instructions.items()
        if groups[name]
    ]
    library = {
        'schema_version': 3,
        'algorithm': ALGORITHM,
        'composition': 'ordered_contract_divergence_replay',
        'application_protocol': {
            'instruction': PROTOCOL_INSTRUCTION,
            'stage_order': [STAGES[name] for name in STAGES if groups[name]],
        },
        'causal_abstraction': CAUSAL_ABSTRACTION,
        'correction_policy': CORRECTION_POLICY,
        'completion_rule': COMPLETION_RULE,
        'decision_precedence': DECISION_PRECEDENCE,
        'conflict_policy': CONFLICT_POLICY,
        'skills': skills,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / 'library.json').write_text(json.dumps(library, indent=2, sort_keys=True) + '\n')
    (out / 'source_evidence.jsonl').write_text(
        ''.join(json.dumps(item, sort_keys=True) + '\n' for item in evidence)
    )
    manifest = {
        'schema_version': 3,
        'knowledge_id': 'K_L1_new_v3',
        'card_instructions_sha256': registry_hash,
        'frozen': True,
        'source_method': old['source_methods'][0] if len(old['source_methods']) == 1 else 'L1-new-combined',
        'diagnosis_source': 'training_recovery_and_delivered_correction',
        'source_methods': old['source_methods'],
        'excluded_sources':excluded,
        'assisted_source_ids':sorted(x['task_id'] for x in evidence if x['ground_truth_assisted']),
        'split_role': 'train',
        'test_trajectory_count': 0,
        'source_task_ids': sorted(sources),
        'excluded_before_abstraction': sorted(original & test),
        'official_resolved_source_count': len(sources),
        'experience_count': len(skills),
        'semantic_claim_count': sum(
            len(skill['metadata']['causal_dependencies']) for skill in skills
        ),
        'source_model': old.get('source_model', 'gpt-oss-20b'),
        'transfer_policy': old.get('transfer_policy', 'shared GPTOSS training experiences'),
        'source_benchmark': old.get('source_benchmark'),
        'source_results_sha256': sha(combined.read_bytes()),
        'source_manifest_sha256': sha(source_manifest.read_bytes()),
        'train_ids_sha256': train_sha,
        'test_ids_sha256': test_sha,
        'library_sha256': sha((out / 'library.json').read_bytes()),
        'source_evidence_sha256': sha((out / 'source_evidence.jsonl').read_bytes()),
        'abstraction_algorithm': ALGORITHM,
        'method_development': (
            'training-only evidence-closed abstraction using complete L1 diagnoses, safe matched '
            'correction clauses, and actual successful redo product-patch shapes; exact '
            'observation ledger, evidenced-path replay, first contract divergence, actual API and '
            'terminal representations, clean product diff, and same existing-runtime proof were '
            'revised adaptively from test diagnostics; no held-out performance claim'
        ),
        'adaptive_test_diagnostics_used': True,
        'adaptive_test_content_in_prefix': False,
        'target_case_content_used_for_abstraction': False,
    }
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('combined', 'source-manifest', 'train-ids', 'test-ids', 'output-dir'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(
        args.combined,
        args.source_manifest,
        args.train_ids,
        args.test_ids,
        args.output_dir,
    )))
