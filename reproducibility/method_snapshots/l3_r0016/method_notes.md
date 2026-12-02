# r0016 — contract-divergence replay

## Execution validity and comparison boundary

Execution validity was checked before interpreting any outcome delta. The r0015 diagnosis
index's `method_execution_validity` object is empty, so it is not affirmative validity evidence.
The corrected `comparison.json` is affirmative: Qwen3.5-4B, Qwen3.5-35B-A3B, Qwen3.5-9B, and
GPTOSS each have 50/50 verified actual-system-prompt deliveries, no missing IDs, and
`valid_l3_execution: true`. Reading every accepted attempt's delivery record confirms adapter
`l3_system_prompt_delivery_v0019_20260929`, exactly one system event, `delivery_verified: true`,
and the same injected-prefix hash `b45a4d...a97a78`; each attempt made at least ten wire requests.
Thus the r0015 cases below received the declared v19 prefix once before the case.

Executions before delivery v0019 used an ignored legacy `system_message` argument. Their raw
results remain historical records, but they are invalid method executions. Prefix-change deltas
from them cannot establish abstraction causality and are not used as causal evidence here.

The comparator remains the fixed historical baseline; it was not rerun and has different
executor/report coverage. R0015 ended at 18 resolved, 31 unresolved, and one eval error for
Qwen-4B versus the fixed count of 22; 30/20 for Qwen-36B versus 27; 22/27/one eval error for
Qwen-9B versus 16; and 22/28 for GPTOSS versus 17. Qwen-4B is below baseline, while Qwen-9B is
nonbinary. Therefore `all_four_strictly_better` is false. This revision uses the same 50 test
cases adaptively and is not an independent generalization estimate. Case-level associations
motivate the method change but do not prove that prefix wording caused an outcome.

## Corrected Qwen-4B diagnosis

The 3,296-character v19 prefix repeatedly instructed the model to choose the “narrowest owner,”
make the “smallest” delta, cover issue-named paths, and run an existing test. The trajectories
show a failure mode not captured by those labels: locality and line count were used to choose an
owner before an authoritative execution contract was established, and custom checks were treated
as closure even when they did not exercise the official path.

| Case | Actual r0015 patch and official failure | General diagnosis |
|---|---|---|
| `django__django-12039` | Changed only `IndexColumns`; the existing descending-index path through `Columns` still emitted `("headline"DESC)`. The trajectory's custom script raised/errors and printed false comparisons, yet the model repeatedly concluded the fix worked. | An issue example is not closed by a nearby branch. Replay the authoritative observations through every evidenced final path; a self-authored expectation cannot replace an existing test. |
| `django__django-12193` | Copied attributes in `SplitArrayWidget`, while the issue itself identified `CheckboxInput.get_context()` as the mutating callee. The official direct callee test still observed mutation. | “Narrowest” became a one-caller shield. Behavioral ownership must be selected at the first demonstrated mutation-contract divergence, not by lexical proximity. |
| `django__django-12262` | Treated keyword-only defaults like a positional sequence and indexed a mapping with `0`; four official tag tests raised `KeyError: 0`. | Inspect the actual runtime representation and helper contract before branching; do not infer list shape from a nearby positional structure. |
| `django__django-12304` | Rewrote enum inheritance/metaclass behavior and added a large duplicate test module for a request that needed a small template-callability marker. Class construction raised `TypeError: Cannot extend enumerations`. | Smallest complete means smallest after the first contract divergence is known; it does not license a structural rewrite or new-test substitute. |
| `sphinx-doc__sphinx-8035` | Added a private-option converter and branch logic, but the official private-field observable still contained eight extra entries. | Converter syntax is not the acceptance contract. Record absent/bare/list forms and replay the final documented-member list. |
| `sphinx-doc__sphinx-8265` | Parenthesized every tuple, changing `Tuple[int, int]` into `Tuple[(int, int)]`. | Preserve context-sensitive neighbors. Exact output in one context does not authorize normalization in another. |
| `sphinx-doc__sphinx-8721` | Cleared retained state during doctree reading, but module pages were still generated later; the official EPUB final-effect test failed. | A state cleanup is not closure if a later emitter recreates the effect. Trace to the final emitter before choosing the boundary. |
| `sphinx-doc__sphinx-9281` | Converted a value to `str()` in argument-list rendering, while the existing failure was in `object_description()` and still produced `<MyEnum.FOO: 1>`. | Follow the loaded existing-test path to the first divergence instead of editing a plausible display site. |

R0015 had four Qwen-4B recoveries and eight regressions against the fixed baseline. Against valid
v0019 r0014, it gained four successes but lost ten. The additional lost cases reinforce the same
pattern: constructor state was discarded before save (`django__django-12209`), a dict with tuple
keys was unconditionally JSON-serialized (`django__django-12308`), a warning was suppressed
without retaining generated toctree entries (`sphinx-doc__sphinx-10673`), and domain rendering
was edited although the failing positional-only parser lived in a different loaded helper
(`sphinx-doc__sphinx-7757`). These are adaptive diagnostics, not injected solutions.

## Successful behavior to preserve

V19 was not uniformly harmful. Qwen-36B resolved all eight Qwen-4B baseline-regression cases with
the same valid prefix. Its patches demonstrate the intended transferable behavior: it covered
both SQL rendering classes, copied mutable attributes in the mutating callee, treated keyword-only
defaults as a mapping, added a small enum marker, preserved option forms, parenthesized tuples only
outside subscript context, guarded the final page emitter, and changed the common enum-description
helper. Qwen-9B also resolved the private-member and final-page-emitter cases; GPTOSS resolved the
mapping-default, final-page-emitter, and enum-description cases. Across all models, r0015 retained
many small effective production edits and produced no empty final patches.

The revision therefore retains exact requested/preserved observations, actual state forms,
interface inspection, clean production diffs, and existing-runtime proof. It does not revert to a
generic “edit the provider” rule. Instead, it makes edit-boundary selection conditional on the
first observed contract divergence, which admits either a shared provider or a path-local emitter
when loaded evidence supports it.

## Parser, termination, and runtime distinctions

Qwen-4B's `sphinx-doc__sphinx-7590` result is product nontermination, not infrastructure
recovery. Its loop checks `.isalpha()` on a truthy alphabetic EOF marker, so EOF continues to
satisfy the body while the cursor advances without a real character. The official run collected
25 tests, completed one, and timed out at 1,800 seconds. Repeating the unchanged run would not
provide new evidence.

GPTOSS failed the same task differently: it passed an uncompiled regex string to a helper whose
loaded definition calls `.match()` on a compiled pattern, and its patch consumed but discarded
the suffix's semantic result. Fourteen official tests failed. These two outcomes support a single
general conditional safeguard: inspect the actual sentinel, helper parameter type, cursor effect,
and consumed return semantics before changing a parser; every loop pass must advance or expose an
exit. No case-specific parser code is injected.

The r0014 Qwen-9B `sphinx-doc__sphinx-7985` timeout is also a patch failure: it concatenated a
normalized `OrderedDict` configuration value to a string inside a worker; the exception occurred
before the worker published completion, leaving the caller waiting. R0015 Qwen-9B on the same task
had a separate external-network transport problem. Proxy-corrected reevaluation of the unchanged
r0015 patch completed as officially unresolved. The infrastructure correction is not evidence of
method improvement, and r0014 remains incomplete because its unchanged patch still deadlocks.

## Training-only mechanism trace

The builder consumes the frozen GPTOSS L1 rows in
`inputs/train_l1_combined_results.jsonl`. The 31 source IDs, complete feedback text, feedback
hashes, and successful-redo patch hashes were cross-checked against the supplied r0015 verified
`source_evidence.jsonl`; they are unchanged. Test IDs are subtracted before result rows or
feedback are inspected. Assisted/fallback sources, duplicates, missing sources, checksum changes,
empty successful patches, training/test overlap, and successful redos without production files
remain rejected.

Concrete training support for the revision is:

- `django__django-11206`, `psf__requests-1142`, and
  `scikit-learn__scikit-learn-10908`: unconditional edits broke preserved behavior. These support
  explicit requested/preserved observations and no inferred reciprocal behavior.
- `pytest-dev__pytest-7521`, `sympy__sympy-15345`, and `sympy__sympy-24066`: a control character,
  order, mapping placement, and dimensional semantics are exact contextual observables rather
  than plausible normalized output.
- `scikit-learn__scikit-learn-13135` and `scikit-learn__scikit-learn-25973`: an edit did not
  execute, and a generator was materialized while the exhausted original was still consumed.
  These support tracing the value actually used at the final effect.
- `pydata__xarray-4966` and `pylint-dev__pylint-6386`: an unimplemented decode route and a
  callable with the wrong option contract support inspecting loaded definitions, parameter
  forms, and semantic return paths before editing.
- `django__django-11276`, `django__django-11555`, `django__django-13012`,
  `matplotlib__matplotlib-26342`, and `sympy__sympy-16766`: failed replacements, missing imports,
  invented attributes, and misplaced definitions support a clean complete diff plus parse/import.
- `pydata__xarray-4695`, `sympy__sympy-16450`, `sympy__sympy-20916`, and
  `sympy__sympy-23534`: wrong checkout/import origin and stale process state support the supplied
  wrapper and same existing-test replay. Host snippets are not authoritative proof.

Regexes remain routing aids only. Complete diagnoses and safe correction clauses remain at source
scope; clause-local routes determine applicability, unmatched operation prose is not projected
onto claims, and excluded environment/test-only/scope-evasion prescriptions cannot support the
rendered prefix. The successful-redo trajectory hash, patch hash, changed files, production files,
and validation files remain attached to every semantic claim.

## Causal hypothesis and actual revision

The causal hypothesis is that smaller-model regressions arise when several broad, partly
conflicting instructions can be satisfied independently: “narrowest” selects a local shield,
“smallest” stops after one path, and a custom check supplies a convenient but non-authoritative
expectation. A short, ordered evidence replay should reduce that ambiguity: establish exact
observations and real execution contracts first, locate the first divergence second, choose the
boundary third, and replay the same authoritative observations last.

`contract_divergence_replay_v20` changes the actual abstraction and injected text:

1. Replaces the finite inverse/neighbor matrix with an explicit observation ledger, preventing
   invented reciprocal cases while retaining exact preserved behavior.
2. Replaces “narrowest owner” with first demonstrated contract divergence. Proximity and line
   count are explicitly non-evidence; minimality becomes a post-localization tie-breaker.
3. Defines path coverage by evidenced final effects and the value actually consumed, rather than
   only paths named in issue prose.
4. Requires actual helper input type, mutation, cursor movement, semantic return, and sentinel
   representation when those interfaces are implicated.
5. Makes the nearest loaded existing test (or its code for localization) authoritative. A custom
   snippet or host run cannot close an unresolved existing test.
6. Uses same-ledger replay as the stop condition, including exact output, preserved observations,
   all evidenced final effects, and termination.
7. Compresses the unconditional precase text from 3,296 to 2,501 characters while retaining all
   seven CARDS, all 31 sources, and once-precase case-independent injection.

No target ID, target patch, hidden-test content, repository-specific solution table, online
selection, intervention, rewind, oracle patch, per-case tuning, or sampling/scoring change appears
in the algorithm. Diagnoses from this test set were used adaptively and are documented here; the
prefix itself is a general abstraction grounded in the frozen training mechanisms.

## Local verification

- `python3 -m py_compile build_l3v3_library.py l3_v3_injector.py algorithm_tests.py`: passed.
- `python3 -m unittest -v algorithm_tests.py`: six tests passed.
- Verified build: 31 sources, seven experiences, 13 semantic dependency types, nonempty
  2,501-character once-precase prefix, and all successful-redo production-patch bindings intact.
- Tests cover CARDS/public signatures, exact identity with supplied training evidence, full source
  return coverage, pre-abstraction overlap exclusion, injection overlap refusal, checksum and
  semantic tamper rejection, prefix invariance/bounds, first-divergence semantics, and absence of
  all held-out instance IDs from algorithm code.
