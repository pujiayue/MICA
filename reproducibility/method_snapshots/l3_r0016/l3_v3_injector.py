"""Inject every diagnosis-backed repair record once before the case."""

import hashlib
import json
import re
from pathlib import Path

from l3_campaign_injector import L3V2Bundle, L3V2Injector


MAX_PREFIX_CHARS = 8192
EXPECTED_ALGORITHM = 'contract_divergence_replay_v20'

EXPECTED_STAGES = {
    'acceptance_contract': 'SPEC',
    'behavioral_owner': 'OWNER',
    'state_context': 'STATE',
    'bounded_progress': 'PROGRESS',
    'interface_reality': 'SHAPE',
    'edit_integrity': 'DELTA',
    'runtime_proof': 'PROOF',
}

EXPECTED_PROTOCOL_INSTRUCTION = (
    'Activate a WHEN clause only when the issue, loaded code, or an existing test supplies '
    'evidence. Before editing, ledger exact requested/preserved observations, the real path to '
    'each final effect, and actual boundary values/types/API/terminal states. Use the nearest '
    'existing test or its code to locate the first contract divergence; only then select the edit '
    'boundary—proximity and fewest lines are not ownership. After editing, replay the same ledger '
    'in the supplied runtime.'
)

EXPECTED_PRECEDENCE = [
    'issue_exact_observables_and_explicit_preservation',
    'loaded_existing_test_and_runtime_contract',
    'first_contract_divergence_on_each_evidenced_path',
    'smallest_complete_behavior_delta',
    'same_ledger_replay_and_final_diff',
    'new_tests_or_speculation',
]

EXPECTED_CONFLICT_POLICY = [
    'Exact issue and existing-test evidence beats symmetry, normalization, and general cleanup.',
    'Select an edit boundary by the first demonstrated contract divergence; locality and line '
    'count do not establish behavioral ownership.',
    'A loaded existing test outranks a self-authored snippet; neither new tests nor scaffolding '
    'can close an unresolved existing failure.',
]

EXPECTED_CAUSAL_ABSTRACTION = (
    'complete training diagnosis plus verified successful-redo patch shape -> clause-local '
    'applicability, exact changed/preserved observations, executable path replay, first contract '
    'divergence, actual interface and terminal representations, complete product delta, and '
    'same-test runtime proof; regexes route but never replace source evidence'
)

EXPECTED_CORRECTION_POLICY = (
    'retain safe supplied correction clauses at source scope; attach only operation clauses that '
    'match a routed claim, mark unmatched claims diagnosis-only instead of projecting unrelated '
    'correction text, and exclude environment workarounds, validation substitutes, scope evasion, '
    'and unsupported product-edit bans; render only merged general safeguards'
)

EXPECTED_COMPLETION_RULE = (
    'Stop only when the same ledger replays: requested outputs are exact, preserved observations '
    'are unchanged, every evidenced final effect is reached, and terminal paths terminate. '
    'Inspect the whole diff. Only relevant existing assertions with zero exit in the supplied '
    'runtime close work.'
)

EXPECTED_CARD_CONTENT = {
    'acceptance_contract': (
        'WHEN examples, alternatives, exact output, or preserved behavior appear; DO record exact '
        'requested and explicitly preserved observations only—no invented inverse or '
        'normalization; CHECK the same final production outputs.'
    ),
    'behavioral_owner': (
        'WHEN data/state crosses calls or an effect has multiple evidenced paths; DO trace each '
        'real path and find its first established-contract divergence before editing; CHECK the '
        'value consumed at every evidenced final effect.'
    ),
    'state_context': (
        'WHEN absent/falsy/default/duplicate/sentinel/fresh/retained/parent states may differ; DO '
        'inspect definitions, callers, and actual values; CHECK each evidenced state/order '
        'without truthiness collapse.'
    ),
    'bounded_progress': (
        'WHEN a loop/parser/worker/retry/iterator can finish; DO inspect the actual sentinel, test '
        'exact termination before content predicates, and consume/advance/return/raise every pass; '
        'CHECK end/malformed/exception paths terminate; one timeout means inspect, not retry.'
    ),
    'interface_reality': (
        'WHEN changing/calling a helper, option, signature, class, or grammar; DO inspect its '
        'loaded definition and call sites for input type, mutation, cursor movement, return '
        'meaning, and house rules; CHECK the consumed result without assumed APIs.'
    ),
    'edit_integrity': (
        'WHEN the first divergence is located; DO make the smallest complete behavior delta in '
        'loaded production source; CHECK the whole diff plus parse/import; remove scaffolding, '
        'speculative rewrites, debug/scratch/duplicate/unrelated hunks.'
    ),
    'runtime_proof': (
        'WHEN validating; DO replay the nearest existing test through the supplied wrapper after '
        'the final edit; CHECK it exercises the changed path and exits zero; custom/host pass, '
        'skip/failure/crash/hang/timeout/non-execution reopens the divergence.'
    ),
}

EXPECTED_DEPENDENCIES = {
    'state_partition': {
        'mechanism': 'acceptance_contract',
        'condition': 'one issue contains alternatives, examples, a directional request, or behavior to preserve',
        'action': 'record each explicit requested observable and evidenced preserved neighbor without inventing an inverse or reciprocal requirement',
        'check': 'replay the same observations through production and compare every requested and preserved result exactly',
        'prompt': 'explicit observations -> requested and preserved ledger -> exact replay',
    },
    'exact_observable': {
        'mechanism': 'acceptance_contract',
        'condition': 'text, type, order, conversion, template shape, or side effect is observable',
        'action': 'record literal value, type, order, quoting, qualification, delimiters, context, and side effects from the issue or existing tests without normalization',
        'check': 'compare the final production observable to that authoritative representation, not to a plausible self-authored expectation',
        'prompt': 'authoritative observable and context -> no normalization -> exact replay',
    },
    'artifact_reachability': {
        'mechanism': 'behavioral_owner',
        'condition': 'the visible behavior may have multiple constructors, hooks, entry paths, or a different loaded owner',
        'action': 'trace each evidenced observable from its real entry through transforms to the final emitter and locate the first contract divergence before selecting an edit boundary',
        'check': 'each evidenced path executes the behavior change and reaches its required final effect',
        'prompt': 'evidenced paths -> first contract divergence -> edit boundary -> final effects',
    },
    'value_propagation': {
        'mechanism': 'behavioral_owner',
        'condition': 'a replacement, shared state, or borrowed mutable value crosses calls',
        'action': 'observe where the value first violates an established mutation or propagation contract and repair that boundary while preserving demonstrated callers',
        'check': 'the value actually consumed downstream is correct without a stale original, one-caller shield, or masked symptom',
        'prompt': 'cross-call value -> first contract divergence -> consumed downstream value',
    },
    'option_state': {
        'mechanism': 'state_context',
        'condition': 'absent, bare, falsy, defaulted, explicit, duplicate, or sentinel forms differ',
        'action': 'inspect definitions, callers, and actual runtime representations before branching instead of inferring states from truthiness',
        'check': 'missing, false, true, empty, default, explicit, duplicate, and sentinel forms remain distinct where evidenced',
        'prompt': 'actual runtime forms -> evidenced state ledger -> no truthiness collapse',
    },
    'lifetime_state': {
        'mechanism': 'state_context',
        'condition': 'input is borrowed, mutable, cached, consumable, reused, or representation depends on parent context',
        'action': 'reproduce the evidenced call or phase order, observe the value actually retained or consumed, and locate its first lifetime or context divergence',
        'check': 'fresh, repeated, opposite, standalone, nested, and ordered reuse preserve only the semantics evidenced for them',
        'prompt': 'retained or consumed value -> reproduce order -> first divergence -> replay',
    },
    'finite_progress': {
        'mechanism': 'bounded_progress',
        'condition': 'a loop, parser, retry, or consumer can reach a terminal state',
        'action': 'inspect the real sentinel representation, compare exact termination before broad content predicates, and require consume, advance, return, or raise on every pass',
        'check': 'end, empty, malformed, and exception paths terminate and expose completion; one timeout triggers progress inspection, never an unchanged retry',
        'prompt': 'actual sentinel -> exact terminal first -> monotonic progress or exposed exit',
    },
    'binding_scope': {
        'mechanism': 'interface_reality',
        'condition': 'a name, helper, member, import, or class marker changes',
        'action': 'locate its loaded definition, import, declaration or metaclass rules, lifecycle, and adjacent house pattern before editing',
        'check': 'lookup, import, class construction, exact representation, and an existing caller succeed without an invented helper or structural rewrite',
        'prompt': 'loaded binding or declaration -> actual house rules -> construction plus caller',
    },
    'call_contract': {
        'mechanism': 'interface_reality',
        'condition': 'an API, option, or signature changes',
        'action': 'inspect the loaded helper definition and existing call sites for parameter types, mutation, cursor movement, return semantics, grammar, and version signature before invoking it',
        'check': 'each evidenced form reaches the implementation, consumes the intended result, and preserves existing call shape',
        'prompt': 'helper definition plus call sites -> actual input and return contract -> consumed result',
    },
    'patch_application': {
        'mechanism': 'edit_integrity',
        'condition': 'a mechanical edit can miss its target or checkout',
        'action': 'after locating the first divergence, anchor the smallest complete behavior delta to loaded production source before adding validation artifacts',
        'check': 'the executing boundary and every evidenced path changed; tests, docs, fixtures, settings, debug code, or scratch alone do not close work',
        'prompt': 'first divergence established -> complete loaded product delta -> inspect diff',
    },
    'structural_scope': {
        'mechanism': 'edit_integrity',
        'condition': 'an edit touches indentation, a class or function body, or a mapping',
        'action': 'preserve existing container and declaration structure and remove speculative, reciprocal, duplicate, debug, setup, and scratch hunks',
        'check': 'reread the complete final diff and parse or import each changed production file before behavior replay',
        'prompt': 'preserve structure -> task-only final diff -> parse then replay',
    },
    'runtime_identity': {
        'mechanism': 'runtime_proof',
        'condition': 'a result depends on setup, dependency, checkout, or import origin',
        'action': 'use the supplied wrapper and nearest existing focused test against the loaded checkout; do not substitute a host interpreter or self-authored snippet',
        'check': 'relevant existing assertions ran after the final edit and exited zero against the changed production path',
        'prompt': 'loaded runtime -> supplied wrapper plus existing test -> changed path and zero',
    },
    'fresh_terminal': {
        'mechanism': 'runtime_proof',
        'condition': 'state can be stale or execution can outlive its caller',
        'action': 'establish the failure with the nearest existing test when feasible, then repeat that same authoritative path after the final edit in the evidenced order',
        'check': 'assertions and zero exit are required; a custom pass, failure, skip, crash, hang, timeout, missing output, or non-execution reopens the first divergence',
        'prompt': 'authoritative failure path -> final edit -> same path zero or reopen',
    },
}

EXPECTED_EXCLUSION_REASONS = {
    'environment_only_workaround',
    'validation_only_substitute',
    'unsupported_product_scope_ban',
    'scope_evasion_workaround',
}

EXPECTED_CORRECTION_PATTERNS = {
    'state_partition': [
        r'\bonly\b', r'\bremove\b', r'\brevert\b', r'\bguard\b',
        r'\bpreserv', r'\bspecial', r'\bmap\b', r'\binstead\b',
    ],
    'exact_observable': [
        r'\boutput\b', r'\breturn\b', r'\bformat', r'\bprint', r'\bconvert',
        r'\bdimension', r'\border', r'\bheader', r'\bescape', r'\bassert',
    ],
    'artifact_reachability': [
        r'\binspect\b', r'\blocate\b', r'\bopen\b', r'\bcorrect path\b',
        r'\blocal source\b', r'\bactual\b', r'\bundo\b', r'\brestore\b',
    ],
    'value_propagation': [
        r'\bpass', r'\buse\b', r'\breplace', r'\bassign', r'\bsort',
        r'\bcallee\b', r'check_cv', r'materiali[sz]',
    ],
    'option_state': [
        r'store_true', r'\bdefault', r'\brequired', r'\bargument',
        r'\bhandle', r'\bmap', r'\bspecial', r'\ballowed',
    ],
    'lifetime_state': [
        r'\bcopy\b', r'check_cv', r'materiali[sz]', r'\breus', r'\bpreserv',
        r'\bcontext', r'\border',
    ],
    'finite_progress': [
        r'check_cv', r'materiali[sz]', r'\breus', r'\bempty\b', r'\bstop\b',
        r'\breturn\b',
    ],
    'binding_scope': [
        r'\bimport\b', r'\bdefine\b', r'\bfully qualified\b', r'\bclass\b',
        r'\bfunction\b', r'\battribute\b', r'\bindent',
    ],
    'call_contract': [
        r'\bcall', r'\bsignature\b', r'\bargument', r'\bmethod\b', r'\boption',
        r'\bwrapper\b', r'\bcheck',
    ],
    'patch_application': [
        r'\blocate\b', r'\bexact\b', r'\breplace\b', r'\bopen\b', r'\binspect\b',
        r'\bcurrent content\b', r'\bfile path\b',
    ],
    'structural_scope': [
        r'\bindent', r'\binside\b', r'\bremove\b', r'\bclean\b', r'\brevert\b',
        r'\brestore\b', r'\bduplicate', r'\bstructure\b',
    ],
    'runtime_identity': [
        r'\brun\b', r'\bpath\b', r'\bsource tree\b', r'\binstall', r'\bsetup\b',
        r'\bimport\b', r'\bconfigured\b', r'\brestart\b',
    ],
    'fresh_terminal': [
        r'\brestart\b', r'\breload\b', r'\bre.run\b', r'\brun the tests?\b',
        r'\btest suite\b', r'\bimport\b', r'\bexception\b',
    ],
}

EXPECTED_EXCLUSION_RULES = [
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


def _clauses(text):
    normalized = ' '.join(text.split())
    return [
        clause.strip()
        for clause in re.split(r'(?<=[.!?;])\s+', normalized)
        if clause.strip()
    ]


def _expected_correction_evidence(correction, dependency):
    clauses = _clauses(correction)
    excluded = []
    for clause in clauses:
        for reason, pattern in EXPECTED_EXCLUSION_RULES:
            if re.search(pattern, clause, re.I):
                excluded.append({'clause': clause, 'reason': reason})
                break
    excluded = list({item['clause']: item for item in excluded}.values())
    excluded_text = {item['clause'] for item in excluded}
    eligible = [clause for clause in clauses if clause not in excluded_text]
    selected = list(dict.fromkeys(
        clause
        for clause in eligible
        if any(
            re.search(pattern, clause, re.I)
            for pattern in EXPECTED_CORRECTION_PATTERNS[dependency]
        )
    ))
    if selected:
        return selected, 'matched_operation_clauses', excluded
    if eligible:
        return [], 'diagnosis_only', excluded
    return [], '', excluded


class L3V3Injector:
    def __init__(self, library_path, manifest_path, *, max_chars=4096, variant='v3'):
        if not isinstance(max_chars, int) or max_chars <= 0:
            raise ValueError('max_chars must be a positive integer')
        self.variant = variant
        self.max_chars = min(max_chars, MAX_PREFIX_CHARS)
        library_path = Path(library_path)
        manifest_path = Path(manifest_path)
        manifest = json.loads(manifest_path.read_text())
        library = json.loads(library_path.read_text())
        if (
            not manifest.get('frozen')
            or manifest['library_sha256']
            != hashlib.sha256(library_path.read_bytes()).hexdigest()
        ):
            raise ValueError('frozen library checksum mismatch')

        evidence_path = library_path.parent / 'source_evidence.jsonl'
        if not evidence_path.is_file():
            raise ValueError('missing source abstraction evidence')
        if (
            manifest['source_evidence_sha256']
            != hashlib.sha256(evidence_path.read_bytes()).hexdigest()
        ):
            raise ValueError('full-source abstraction evidence mismatch')

        source_ids = manifest.get('source_task_ids') or []
        self.sources = set(source_ids)
        self.skills = library.get('skills') or []
        names = [skill.get('name') for skill in self.skills]
        evidence_rows = [
            json.loads(line)
            for line in evidence_path.read_text().splitlines()
            if line.strip()
        ]
        evidence_ids = [row.get('task_id') for row in evidence_rows]
        evidence_by_id = {row.get('task_id'): row for row in evidence_rows}
        expected_links = {}
        expected_dependency_links = {}
        expected_dependency_routing = {}
        expected_claim_links = {}
        evidence_valid = True
        for row in evidence_rows:
            full_feedback = row.get('full_supplied_feedback')
            correction = row.get('supplied_correction')
            mechanisms = row.get('mechanisms')
            mechanism_cues = row.get('mechanism_cues')
            routing_evidence = row.get('routing_evidence')
            mechanism_dependencies = row.get('mechanism_dependencies')
            dependency_routing = row.get('dependency_routing_evidence')
            semantic_claims = row.get('semantic_claims')
            eligible_corrections = row.get('eligible_correction_clauses')
            excluded_corrections = row.get('excluded_correction_clauses')
            dependency_names = set()
            if isinstance(mechanism_dependencies, dict):
                dependency_names = {
                    dependency
                    for dependencies in mechanism_dependencies.values()
                    if isinstance(dependencies, list)
                    for dependency in dependencies
                }
            expected_correction_records = {}
            expected_excluded_corrections = []
            expected_eligible_corrections = []
            if isinstance(correction, str):
                for dependency in dependency_names:
                    if dependency in EXPECTED_CORRECTION_PATTERNS:
                        selected, mode, excluded = _expected_correction_evidence(
                            correction, dependency
                        )
                        expected_correction_records[dependency] = (selected, mode)
                        expected_excluded_corrections = excluded
                excluded_text = {
                    item['clause'] for item in expected_excluded_corrections
                }
                expected_eligible_corrections = list(dict.fromkeys(
                    clause
                    for clause in _clauses(correction)
                    if clause not in excluded_text
                ))
            if (
                not isinstance(row.get('task_id'), str)
                or not isinstance(row.get('diagnosis'), str)
                or not row['diagnosis'].strip()
                or not isinstance(full_feedback, str)
                or not full_feedback
                or row.get('feedback_sha256')
                != hashlib.sha256(full_feedback.encode()).hexdigest()
                or not isinstance(correction, str)
                or not correction
                or not isinstance(mechanisms, list)
                or not mechanisms
                or len(mechanisms) != len(set(mechanisms))
                or not all(isinstance(item, str) and item for item in mechanisms)
                or not isinstance(routing_evidence, dict)
                or not isinstance(mechanism_cues, dict)
                or set(mechanism_cues) != set(mechanisms)
                or not all(
                    isinstance(values, list)
                    and values == routing_evidence.get(mechanism)
                    for mechanism, values in mechanism_cues.items()
                )
                or set(routing_evidence) != set(mechanisms)
                or not all(
                    isinstance(clauses, list)
                    and clauses
                    and len(clauses) == len(set(clauses))
                    and all(
                        isinstance(clause, str)
                        and clause.strip()
                        and clause in row['diagnosis']
                        for clause in clauses
                    )
                    for clauses in routing_evidence.values()
                )
                or not isinstance(mechanism_dependencies, dict)
                or set(mechanism_dependencies) != set(mechanisms)
                or not all(
                    isinstance(dependencies, list)
                    and dependencies
                    and len(dependencies) == len(set(dependencies))
                    and all(
                        dependency in EXPECTED_DEPENDENCIES
                        and EXPECTED_DEPENDENCIES[dependency]['mechanism'] == mechanism
                        for dependency in dependencies
                    )
                    for mechanism, dependencies in mechanism_dependencies.items()
                )
                or not isinstance(dependency_routing, dict)
                or set(dependency_routing) != dependency_names
                or not all(
                    isinstance(clauses, list)
                    and clauses
                    and len(clauses) == len(set(clauses))
                    and all(
                        isinstance(clause, str)
                        and clause.strip()
                        and clause in row['diagnosis']
                        for clause in clauses
                    )
                    for clauses in dependency_routing.values()
                )
                or not isinstance(semantic_claims, dict)
                or set(semantic_claims) != dependency_names
                or not all(
                    isinstance(claim, dict)
                    and set(claim) == {
                        'condition', 'action', 'check', 'applicability_evidence',
                        'corrective_operation_evidence', 'operation_evidence_mode',
                        'successful_redo',
                    }
                    and claim['condition'] == EXPECTED_DEPENDENCIES[dependency]['condition']
                    and claim['action'] == EXPECTED_DEPENDENCIES[dependency]['action']
                    and claim['check'] == EXPECTED_DEPENDENCIES[dependency]['check']
                    and claim['applicability_evidence'] == dependency_routing[dependency]
                    and isinstance(claim['corrective_operation_evidence'], list)
                    and len(claim['corrective_operation_evidence'])
                    == len(set(claim['corrective_operation_evidence']))
                    and all(
                        isinstance(clause, str)
                        and clause.strip()
                        and clause in correction
                        for clause in claim['corrective_operation_evidence']
                    )
                    and claim['operation_evidence_mode'] in {
                        'matched_operation_clauses',
                        'diagnosis_only',
                    }
                    and (
                        bool(claim['corrective_operation_evidence'])
                        == (claim['operation_evidence_mode'] == 'matched_operation_clauses')
                    )
                    and (
                        claim['corrective_operation_evidence'],
                        claim['operation_evidence_mode'],
                    ) == expected_correction_records.get(dependency)
                    and isinstance(claim['successful_redo'], dict)
                    and set(claim['successful_redo'])
                    == {
                        'rewind_success', 'final_success', 'round_num',
                        'trajectory_path', 'validation_protocol',
                        'trajectory_sha256', 'final_patch_sha256',
                        'changed_files', 'production_files', 'validation_files',
                    }
                    and claim['successful_redo']['rewind_success'] is True
                    and claim['successful_redo']['final_success'] is True
                    and isinstance(claim['successful_redo']['round_num'], int)
                    and claim['successful_redo']['round_num'] > 0
                    and isinstance(claim['successful_redo']['trajectory_path'], str)
                    and bool(claim['successful_redo']['trajectory_path'])
                    and isinstance(claim['successful_redo']['validation_protocol'], str)
                    and bool(claim['successful_redo']['validation_protocol'])
                    and isinstance(claim['successful_redo']['trajectory_sha256'], str)
                    and re.fullmatch(
                        r'[0-9a-f]{64}',
                        claim['successful_redo']['trajectory_sha256'],
                    ) is not None
                    and isinstance(claim['successful_redo']['final_patch_sha256'], str)
                    and re.fullmatch(
                        r'[0-9a-f]{64}',
                        claim['successful_redo']['final_patch_sha256'],
                    ) is not None
                    and isinstance(claim['successful_redo']['changed_files'], list)
                    and bool(claim['successful_redo']['changed_files'])
                    and len(claim['successful_redo']['changed_files'])
                    == len(set(claim['successful_redo']['changed_files']))
                    and isinstance(claim['successful_redo']['production_files'], list)
                    and bool(claim['successful_redo']['production_files'])
                    and isinstance(claim['successful_redo']['validation_files'], list)
                    and all(
                        isinstance(filename, str) and filename
                        for key in ('changed_files', 'production_files', 'validation_files')
                        for filename in claim['successful_redo'][key]
                    )
                    and set(claim['successful_redo']['changed_files'])
                    == (
                        set(claim['successful_redo']['production_files'])
                        | set(claim['successful_redo']['validation_files'])
                    )
                    and not (
                        set(claim['successful_redo']['production_files'])
                        & set(claim['successful_redo']['validation_files'])
                    )
                    for dependency, claim in semantic_claims.items()
                )
                or not isinstance(eligible_corrections, list)
                or eligible_corrections != expected_eligible_corrections
                or not eligible_corrections
                or len(eligible_corrections) != len(set(eligible_corrections))
                or not all(
                    isinstance(clause, str)
                    and clause.strip()
                    and clause in correction
                    for clause in eligible_corrections
                )
                or not isinstance(excluded_corrections, list)
                or excluded_corrections != expected_excluded_corrections
                or not all(
                    isinstance(item, dict)
                    and set(item) == {'clause', 'reason'}
                    and isinstance(item['clause'], str)
                    and item['clause'].strip()
                    and item['clause'] in correction
                    and item['reason'] in EXPECTED_EXCLUSION_REASONS
                    for item in excluded_corrections
                )
                or len([item['clause'] for item in excluded_corrections])
                != len(set(item['clause'] for item in excluded_corrections))
                or any(
                    item['clause'] in claim['corrective_operation_evidence']
                    for item in excluded_corrections
                    for claim in semantic_claims.values()
                )
            ):
                evidence_valid = False
                continue
            for mechanism in mechanisms:
                expected_links.setdefault(mechanism, set()).add(row['task_id'])
                for dependency in mechanism_dependencies[mechanism]:
                    expected_dependency_links.setdefault(mechanism, {}).setdefault(
                        dependency, set()
                    ).add(row['task_id'])
                    expected_dependency_routing.setdefault(mechanism, {}).setdefault(
                        dependency, {}
                    )[row['task_id']] = dependency_routing[dependency]
                    expected_claim_links.setdefault(mechanism, {}).setdefault(
                        dependency, {}
                    )[row['task_id']] = semantic_claims[dependency]

        skill_links_valid = True
        for skill in self.skills:
            name = skill.get('name')
            mechanism = name[len('l3v3_'):] if isinstance(name, str) and name.startswith('l3v3_') else ''
            metadata = skill.get('metadata') or {}
            tasks = metadata.get('source_tasks') or []
            actual_cues = metadata.get('source_cues')
            actual_routing = metadata.get('source_routing_evidence')
            actual_dependencies = metadata.get('causal_dependencies')
            actual_dependency_routing = metadata.get('source_dependency_evidence')
            actual_claim_evidence = metadata.get('source_claim_evidence')
            record = metadata.get('repair_record')
            expected_cues = {
                task_id: evidence_by_id[task_id]['mechanism_cues'][mechanism]
                for task_id in expected_links.get(mechanism, set())
                if task_id in evidence_by_id
            }
            expected_routing = {
                task_id: evidence_by_id[task_id]['routing_evidence'][mechanism]
                for task_id in expected_links.get(mechanism, set())
                if task_id in evidence_by_id
            }
            expected_dependencies = [
                {
                    'name': dependency_name,
                    'condition': dependency['condition'],
                    'action': dependency['action'],
                    'check': dependency['check'],
                    'prompt': dependency['prompt'],
                    'source_tasks': sorted(
                        expected_dependency_links.get(mechanism, {}).get(
                            dependency_name, set()
                        )
                    ),
                }
                for dependency_name, dependency in EXPECTED_DEPENDENCIES.items()
                if (
                    dependency['mechanism'] == mechanism
                    and dependency_name in expected_dependency_links.get(mechanism, {})
                )
            ]
            expected_source_dependency_evidence = expected_dependency_routing.get(
                mechanism, {}
            )
            expected_source_claim_evidence = expected_claim_links.get(mechanism, {})
            if (
                not mechanism
                or metadata.get('stage') != EXPECTED_STAGES.get(mechanism)
                or not isinstance(tasks, list)
                or len(tasks) != len(set(tasks))
                or set(tasks) != expected_links.get(mechanism, set())
                or actual_cues != expected_cues
                or actual_routing != expected_routing
                or actual_dependencies != expected_dependencies
                or actual_dependency_routing != expected_source_dependency_evidence
                or actual_claim_evidence != expected_source_claim_evidence
                or not isinstance(record, dict)
                or set(record) != {'condition', 'action', 'check'}
                or not all(isinstance(value, str) and value.strip() for value in record.values())
                or skill.get('content')
                != 'WHEN ' + record['condition'] + '; DO ' + record['action']
                + '; CHECK ' + record['check']
                or skill.get('content') != EXPECTED_CARD_CONTENT.get(mechanism)
            ):
                skill_links_valid = False

        expected_names = [
            'l3v3_' + mechanism
            for mechanism in EXPECTED_STAGES
            if mechanism in expected_links
        ]
        expected_stage_order = [
            EXPECTED_STAGES[name[len('l3v3_'):]] for name in expected_names
        ]
        protocol = library.get('application_protocol')
        if (
            library.get('schema_version') != 3
            or library.get('algorithm') != EXPECTED_ALGORITHM
            or library.get('algorithm') != manifest.get('abstraction_algorithm')
            or library.get('composition') != 'ordered_contract_divergence_replay'
            or library.get('causal_abstraction') != EXPECTED_CAUSAL_ABSTRACTION
            or library.get('correction_policy') != EXPECTED_CORRECTION_POLICY
            or library.get('completion_rule') != EXPECTED_COMPLETION_RULE
            or library.get('decision_precedence') != EXPECTED_PRECEDENCE
            or library.get('conflict_policy') != EXPECTED_CONFLICT_POLICY
            or protocol != {
                'instruction': EXPECTED_PROTOCOL_INSTRUCTION,
                'stage_order': expected_stage_order,
            }
            or manifest.get('schema_version') != 3
            or manifest.get('split_role') != 'train'
            or manifest.get('test_trajectory_count') != 0
            or manifest.get('adaptive_test_diagnostics_used') is not True
            or manifest.get('adaptive_test_content_in_prefix') is not False
            or manifest.get('target_case_content_used_for_abstraction') is not False
            or not self.sources
            or len(source_ids) != len(self.sources)
            or set(evidence_ids) != self.sources
            or len(evidence_ids) != len(set(evidence_ids))
            or not evidence_valid
            or not skill_links_valid
            or not names
            or len(names) != len(set(names))
            or names != expected_names
            or any(not str(skill.get('content') or '').strip() for skill in self.skills)
            or manifest.get('experience_count') != len(self.skills)
            or manifest.get('semantic_claim_count') != sum(
                len(skill['metadata']['causal_dependencies']) for skill in self.skills
            )
            or manifest.get('official_resolved_source_count') != len(self.sources)
        ):
            raise ValueError('full-source abstraction evidence mismatch')

        self.protocol = protocol
        self.completion_rule = library['completion_rule']
        if variant == 'v2':
            self.old = L3V2Injector(
                library_path.parents[2] / 'v2/library.json',
                library_path.parents[2] / 'v2/manifest.json',
            )

    def _render_prefix(self):
        lines = [
            '## Training-derived conditional repair gates',
            self.protocol['instruction'],
        ]
        for skill in self.skills:
            lines.append('%s — %s' % (skill['metadata']['stage'], skill['content']))
        lines.append('STOP — ' + self.completion_rule)
        prefix = '\n'.join(lines)
        if not prefix.strip():
            raise ValueError('empty precase prefix')
        if len(prefix) > self.max_chars or len(prefix) > MAX_PREFIX_CHARS:
            raise ValueError('precase budget exceeded')
        return prefix

    def build_for_case(self, case_id, case_context):
        if case_id in self.sources:
            raise ValueError('training/test overlap')
        if not isinstance(case_context, str) or not case_context.strip():
            raise ValueError('missing issue text')
        if self.variant == 'baseline':
            return L3V2Bundle(case_id, '', (), (), {}, {})
        if self.variant == 'v2':
            return self.old.build_for_case(case_id, case_context)
        prefix = self._render_prefix()
        return L3V2Bundle(
            case_id,
            prefix,
            tuple(skill['name'] for skill in self.skills),
            tuple(sorted(self.sources)),
            {},
            {},
        )
