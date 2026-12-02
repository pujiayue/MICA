# L2 adaptive current-step v3 — r0002 method notes

## r0002 pre-experiment service-startup repair

No held-out test trajectory was generated in r0001. All four Verified/GPT-OSS
services died during model startup because vLLM appended a 36-character UUID to
the long absolute per-service `TMPDIR`, exceeding Linux
`sockaddr_un.sun_path`. The failure was infrastructure-only and occurred before
calibration or selected-case generation.

Each service now receives a deterministic, UID- and output-hash-scoped symlink
under `/dev/shm`. The symlink points to that service's cache directory under
`output_root`; both `TMPDIR`/`TMP`/`TEMP` and `VLLM_RPC_BASE_PATH` use short
subpaths beneath the alias. The launcher rejects non-symlinks, foreign-owner
aliases, wrong/dangling targets, cache escapes, and targets not owned by the
launching UID. It also verifies that the target is on the same device as
`output_root`, so cache and socket inodes remain on the data volume rather than
consuming `/dev/shm` storage.

Before a service is started or a matching live service is resumed, the launcher
binds and removes real AF_UNIX sockets with vLLM-length names through both the
temporary and RPC alias paths. It records the alias path and target, UID/device
ownership, resolved storage paths, maximum socket lengths, and bind results in
`services/<name>.runtime_alias.json`; the process ownership record links the
same evidence. A mismatched existing alias fails closed and is never replaced.

This repair changes only launcher/runtime packaging and its integration tests.
The L2 policy, thresholds, model precision, sampling, checkpoints, action
budget, service GPU plan, and parent write boundary are unchanged. The CPU-only
suite now has 59 tests, including real socket binding and hostile-alias target
checks. The parent-owned launcher checker and sealed-source `--spec` preflight
are rerun as release gates; no GPU service or official evaluator is launched.

## r0001 pre-experiment packaging repair

The sealed r0000 preflight failed before any held-out trajectory was generated
because one launcher integration test explicitly created its temporary output
directory beneath `campaign.ROOT`. The parent intentionally exposes the sealed
candidate as source read-only and permits writes only beneath the cell output,
with `TMPDIR`, `TEMP`, and `TMP` pointing there. The test now uses the ambient
temporary-directory contract, so it follows the parent-provided writable root
and no longer attempts a source-tree write. Its service-plan, GPU, worker-cap,
command, and service-environment assertions are unchanged.

This is a test-packaging repair only. The algorithm sources, runtime settings,
threshold behavior, launcher implementation, and generation behavior are byte
identical to sealed r0000. Verification ran all 57 tests, the current
parent-owned launcher checker, and the real `campaign_runner.py --spec`
preflight through the parent's write-confinement wrapper. In that final run the
candidate was readable but not writable, the output directory was the only
writable root, all temporary variables pointed inside it, and preflight passed
with no missing assets, no train/test overlap, and no GPU/model process start.

## Hypotheses and development evidence

The supplied v7 development review exposed a short trajectory whose first
meaningful source edit and ordinary assistant-message completion both occurred
outside the old every-five-actions sampler. No real MI event was produced, and
an ordering-sensitive change escaped L2. The supplied v6 review separately
showed that a successful grep was described as erroneous merely because it
produced no patch, and that ungrounded null/type advice could be more harmful
than the original action. These are repeatedly inspected development examples,
not untouched-test gains and not runtime case lookups.

The revision tests three general hypotheses:

1. Sampling the first meaningful source/config edit and both tool-based and
   ordinary-message finish boundaries, in addition to sparse-5/dense-1
   monitoring, closes short-run coverage without locating a historical step.
2. Separating executed-tool status from patch production protects useful reads,
   greps, listings, diffs, and status checks from an invalid error rationale.
3. Code-rendered calibrated comparisons plus repository and visible-contract
   evidence make threshold-2 current-action redo safer than free-form numeric
   or causal MI narration.

## Preceding rejection diagnosis

The parent-owned launcher check rejected the prior candidate for concrete
implementation defects, not for a scientific result:

- one global executor limited aggregate work but allowed more than two workers
  to reach one Act replica;
- `file_editor` was treated as an edit tool family, so `command=view` consumed
  the first-edit event and lost read/exploration protection;
- immutable fingerprints omitted `obs_max_chars` and
  `obs_smart_truncate`, causing all eight asset/config preflights to fail;
- the refreshed checker also required the proven GPT-OSS native Harmony header
  recovery at the serving parser rather than relying only on worker-side tool
  name compatibility.

The launcher now uses a two-slot semaphore per Act endpoint, classifies the
structured operation rather than the tool family, fingerprints both observation
settings, and starts GPT-OSS through a sealed local native-permissive recovery
helper. The helper retains strict parsing for valid output and replays only the
original sampled token IDs for the exact known header exception; it neither
rewrites tokens nor resamples and records a campaign-local audit.

## Implemented algorithm fixes

- `current_step_events.py` classifies executed structured operations. `view` is
  exploration; `create`, `str_replace`, `insert`, `undo_edit`, and shell edits
  are edits. A per-case tracker emits auditable reasons for first meaningful
  source edit, explicit finish, sparse interval, and dense mode.
- `dual_agent_runner.py` runs the tracker in the real observation callback and
  additionally materializes the SDK's actual agent `MessageEvent` completion as
  a finish action before it is accepted. Both paths execute real served-logit,
  direct-attention, and direct-hidden-state probes through the same scheduler.
  A rejected finish replacement restores a terminal continuation; a pre-action
  replacement restores an active conversation. Workspace, conversation,
  action/observation history, tool executors, probe state, cursor, remaining
  action budget, and per-action output-token budget are audited.
- `grounded_redo.py` derives values, thresholds, directions, and crossing flags
  in code from the frozen phase table. LLM prose cannot provide numbers, reverse
  metric direction, claim diagnostic causality, invent paths, or reject a
  successful exploratory action for producing no patch. Invalid or unsupported
  guidance becomes keep/abstain.
- `semantic_guard.py` requires successful repository/API exploration before a
  source replacement and visible contract or test evidence for generic null,
  ordering/deduplication, type, and serialization boundary changes. Added and
  removed boundary logic are checked. This is local safety evidence, never an
  issue-resolution label.
- `l2_train_calibrate.py` freezes model/dataset/phase thresholds from 60
  deterministic disjoint train cases with an independent fit/dev split. It
  requires real probe provenance, adds an executed train-only test-phase
  coverage action without changing the workspace or agent context, builds
  same-model diagnostic skills from natural actions, records
  `no_skill_match`, and freezes all artifacts before selected test generation.

## Launcher and infrastructure fixes

- `campaign_runner.py` implements the required `--spec` preflight/generate
  interface for all eight model/dataset cells. It validates frozen case order,
  train/test disjointness, model identity, immutable Act settings, and source
  hashes. It uses only GPUs 2–5 and records PID, start ticks, UID, process group,
  command, model, dataset, GPUs, and source identity for every service.
- Small models use three one-GPU Act replicas and one one-GPU combined hook;
  qwen36 uses a two-GPU Act replica and a two-GPU combined hook. Endpoint-local
  semaphores enforce at most two case workers per Act replica. Case worker
  records bind a deterministic lane, replica, and logical GPU group.
- Before allocating a GPU, generate freezes a complete official-image manifest.
  Exact canonical snapshots are inspected on the audited target daemon,
  serialized from the verified source daemon when available, or fetched by the
  historical launcher's bounded exact-tag fallback. Every transport has an
  image identity and log receipt. Workers still require the canonical image and
  fail closed rather than falling back to a host repository.
- Matching live services are resumed even while still loading. A changed or
  stale recorded service is retired only after exact PID/start-ticks/UID,
  command, and process-group checks; no substring kill is used. Service startup,
  unowned-port waits, probes, terminal calls, calibration, and case generation
  have explicit bounds. Unrelated physical GPU allocations are observed and
  waited out as required.
- Every technical attempt now receives a physical `result.json`, including a
  worker that exits before producing its own result. Infrastructure, syntax,
  and empty-generation failures alone may retry up to three attempts; semantic
  evidence failure is not a best-of signal. Selected terminal pointers and the
  execution manifest never use an official outcome.

## Source evidence and frozen settings

- `WORKFLOW_CODE_AUDIT_20261015.md`, the v6/v7 current-case reviews, and their
  selected result/trajectory/probe/official files supplied development failure
  evidence only. Their IDs, patches, and outcomes are absent from algorithm
  routing and Act prompts.
- The historical r0009 launcher supplied exercised checkpoint paths, vLLM and
  Docker transport conventions, model names, precision choices, and service
  ownership patterns. Frozen L3 runtime YAMLs supply only the Act model,
  temperature, top-p, seed, output budget, observation/condenser settings, and
  500-action limit; all L3/pre-case content is removed.
- The parent's frozen reference file supplies exact prospective membership and
  comparator metadata. Generation validates membership but does not expose
  comparator outcomes to the Act model or use them to select attempts.

Monitoring remains sparse every five accepted actions and latches to every
action above threshold 1, with additional first-edit and finish events. The
calibrated phase set is `explore`, `edit`, `test`, and `finish`. Thresholds use
predeclared Bonferroni-controlled marginal quantiles for the six-metric OR gate;
fit values are checked on independent dev and are never tuned on selected test
feedback. Threshold 2 can request only one replacement of the sampled current
action, and grounded keep/abstain remains allowed. There is no locator, L1
candidate score, L3 prefix, historical rewind, case-ID dispatch, or hidden/gold
test metadata in generation.

## Verification and limitations

The final CPU-only suite contains 59 unit/contract tests covering event
reachability, editor-view semantics, structured create detection, exploration
protection, numeric direction validation, semantic boundary checks, finish
continuation restoration, probe health and timeouts, native Harmony recovery,
official-image receipts, per-replica concurrency, technical-attempt diagnostics,
immutable config binding, verified short runtime aliases, real AF_UNIX socket
binding, hostile-alias rejection, and the mocked end-to-end launcher contract. The
parent-owned independent checker passes. A real `campaign_runner.py --spec`
preflight passed with the frozen Verified/GPT-OSS config, all assets present,
zero train/test overlap, the immutable fingerprint matched, test exit code 0,
and no GPU/model process started. The parent-owned checker separately exercised
asset/config preflight for all eight cells.

No GPU generation or official evaluation was run during preparation. The
combined hook and GPT-OSS server helper can be fully load-tested only when the
parent starts their exact checkpoints. Fresh real-probe calibration is
intentionally expensive and may fail closed if its predeclared phase coverage
or provenance checks are not met. The semantic gate reduces generic hazards but
cannot prove issue correctness. Scientific improvement, full resolved counts,
and baseline-success retention remain entirely contingent on prospective parent
generation and independent official CPU evaluation.


r14: MI risk triggers an evidence-first source-preserving CURRENT-action replacement. The normal Act agent consumes the actual diagnostic observation and may then edit. No locator, historical replay, oracle fallback or test-label threshold calibration. Public test search ranks the whole tree before shortlisting; changed API bodies and runner defaults are visible evidence. Original frozen L1 bank and all Act settings unchanged.


r14: MI risk triggers an evidence-first source-preserving CURRENT-action replacement. The normal Act agent consumes the actual diagnostic observation and may then edit. No locator, historical replay, oracle fallback or test-label threshold calibration. Public test search ranks the whole tree before shortlisting; changed API bodies and runner defaults are visible evidence. Original frozen L1 bank and all Act settings unchanged.


r15: One first-source-edit observable contract-debt inspection (switch inspect_first_source_edit) in addition to unchanged train/dev MI thresholds. No claim of a numerical crossing or known error. Real MI and frozen skill retrieval still precede current-step source-preserving redo. Full API owner selected by changed workspace lines; exact public selector chains. Guidance reasoning medium, still 4096 tokens; Act settings and two empty-completion continuations unchanged. Empty continuation permits task-based reproduction, not hidden tests or fabricated patches.


r15: One first-source-edit observable contract-debt inspection (switch inspect_first_source_edit) in addition to unchanged train/dev MI thresholds. No claim of a numerical crossing or known error. Real MI and frozen skill retrieval still precede current-step source-preserving redo. Full API owner selected by changed workspace lines; exact public selector chains. Guidance reasoning medium, still 4096 tokens; Act settings and two empty-completion continuations unchanged. Empty continuation permits task-based reproduction, not hidden tests or fabricated patches.
