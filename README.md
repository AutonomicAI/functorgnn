# Functor GNN

Commit-indexed, reproducible graph inference with a runnable fraud/back-GNN benchmark.

Functor GNN is a proof-of-architecture implementation of the **Functor Model** for Graph Neural Networks (GNNs). It separates model state from model execution by storing trained weight states in a commit-addressed store, then makes the selected commit part of the inference input. The repository also demonstrates deterministic replay, rollback, graph canonicalization, prepared steady-state execution, projection-aware inference, and probe-induced equivalence classes.

The primary runnable project is [`gnn/`](gnn/). The most prominent benchmark is the fraud-oriented back-GNN workflow in [`gnn/back_gnn/`](gnn/back_gnn/).

> **Scope:** This repository demonstrates an architecture and its execution properties. The included synthetic, chemistry, ESOL, BACE, projection, and fraud examples must not be interpreted as validated clinical, biological, molecular-activity, or production fraud-detection models.

## Repository layout

```text
functorgnn/
├── README.md
├── .gitignore
└── gnn/
    ├── run_all.sh                 # Canonical end-to-end workflow
    ├── cli.py                     # Dataset, training, inference, and replay CLI
    ├── requirements.txt
    ├── back_gnn/
    │   └── run_back_bench.sh      # Fraud/back-GNN benchmark entry point
    ├── functor_gnn/
    │   ├── canonicalize.py        # Canonicalization and adjacency preparation
    │   ├── chemistry.py           # Restricted atom/bond feature encoding
    │   ├── commit_store.py        # Commit ID to immutable weight state
    │   ├── dataset.py             # Dataset generation/loading
    │   ├── inference.py           # Commit-indexed inference and prepared runtime
    │   ├── logger.py              # Structured JSONL inference log
    │   ├── model.py               # Message-passing GNN
    │   ├── projection.py          # Projection lenses and probe responses
    │   └── train.py               # Training and checkpoint commits
    ├── data/                      # Generated locally; not source-controlled
    ├── commits/                   # Generated model commits/checkpoints
    └── logs/                      # Generated inference records
```

Generated directories and filenames may vary by workflow. The important boundary is that source and configuration belong in Git; generated datasets, checkpoints, caches, logs, and benchmark outputs do not.

## Quick start

From a fresh clone:

```bash
git clone <repository-url> functorgnn
cd functorgnn/gnn

# Optional when run_all.sh does not create/manage the environment itself:
python3 -m pip install -r requirements.txt

./run_all.sh
```

`run_all.sh` is the canonical end-to-end entry point. Run it from `gnn/` so that its relative paths resolve against the runnable project rather than a machine-specific directory.

## Fraud / back-GNN benchmark

The back-GNN benchmark exposes the fraud-oriented configuration selected as the best all-around benchmark workflow during development:

```bash
cd functorgnn/gnn
./back_gnn/run_back_bench.sh
```

The benchmark script is the supported entry point for that experiment. Keeping it behind one command makes the environment, data preparation, model configuration, and measurement sequence inspectable and repeatable. Benchmark reports should always record the code revision, dataset/configuration, seed, dependency versions, operating system, and hardware; do not compare results across environments without recording those differences.

No benchmark score is claimed in this README because results depend on the checked-out revision and execution environment. Use the output produced by the script as the result for the current run.

## Generated artifacts and `.pt` files

PyTorch `.pt` files in this project are generated artifacts—for example serialized datasets, trained weights, commit snapshots, and checkpoints. They should **not** be committed to Git.

The repository `.gitignore` should include at least:

```gitignore
*.pt
__pycache__/
*.py[cod]
```

The intended lifecycle is:

```text
clone source
  -> install dependencies
  -> generate or obtain permitted source data
  -> train/run the benchmark
  -> create local .pt artifacts
```

Before committing, verify that no generated binary artifacts are staged:

```bash
git status
git ls-files '*.pt'
```

If a future release requires a deliberately distributed pretrained model, document its provenance, license, integrity hash, size, and retrieval mechanism explicitly rather than silently adding it to ordinary source control.

## Core architecture

### Canonicalized inference

Let \(\mathcal C\) be an input category and \(\mathcal D\) an output category. A model is treated as a structure-preserving map

\[
F : \mathcal C \to \mathcal D.
\]

Before evaluation, an input is mapped to a canonical representative:

\[
X \longmapsto C(X) \longmapsto F(C(X)).
\]

If \(X \sim Y\) and canonicalization is consistent on the equivalence class, then

\[
C(X)=C(Y)
\quad\Longrightarrow\quad
F(C(X))=F(C(Y)).
\]

The implication above is conditional on a genuine canonical labeling. The
existing `canonicalize_graph` function instead provides **legacy deterministic
tensor ordering** (degree, feature norm, original index). It does not produce
identical tensors for all isomorphic inputs. It remains unchanged to preserve
model execution, commit-indexed replay, and prepared artifacts. Its hashes are
representation fingerprints, not complete graph-isomorphism keys.

### Explicit structural equivalence evidence

**Not a Contribution under Apache License 2.0.**

`gnn/functor_gnn/equivalence.py` separates exact isomorphism testing from legacy
ordering and from molecular behavioral equivalence:

- `find_labeled_graph_isomorphism(left, right)` compares finite, simple,
  undirected graphs with binary adjacency and exact node/edge tensor labels.
  It returns a bijection (`mapping[left_index] = right_index`) or `None` after
  exact rejection. Metadata is not part of this low-level relation.
- `RestrictedStructuralEquivalence` accepts explicit atom/bond metadata from
  `build_molecule_graph`, validates it against the tensors, and preserves atom
  identity, formal charge, aromatic flags, and bond type. Unsupported or
  inconsistent attributes fail closed. Graph IDs and task labels are not
  structural labels.
- Evidence records the rule/version/scope, context, ordered-input SHA-256
  digests, result, reason, and witness. Its four outcomes are `equivalent`,
  `not_equivalent`, `unsupported`, and `undetermined`. JSON serialization is
  available via `to_dict()`. Digests bind the encoded ordered inputs, not
  equivalence classes; they are not canonical cache keys.
- `EquivalenceRule` is a protocol for future context-dependent rules.
  `EquivalenceContext` carries task, projection identity/definition digest,
  commit, seed, and named conditions. The structural rule records but does not
  use context to infer behavior. Custom rules need their own validation.

Example (with `gnn/` on the Python import path):

```python
from functor_gnn.equivalence import EquivalenceContext, RestrictedStructuralEquivalence

evidence = RestrictedStructuralEquivalence().evaluate(
    left_graph, right_graph,
    context=EquivalenceContext(task="structural-comparison"),
)
# If equivalent, evidence.atom_mapping is an exact label-preserving witness.
# evidence.prediction_reuse_authorized is always False.
```

Search uses necessary label/neighborhood invariants followed by exhaustive
bijection testing, not hash equality or degree heuristics. Worst-case cost is
exponential; the default 100,000 candidate-assignment budget yields
`SearchLimitExceeded` at the low level and `undetermined` in rule evidence.
This is not a scalable canonical-labeling implementation.

The restricted relation does **not** model stereochemistry, isotopes,
implicit/explicit-H normalization, resonance, tautomers, conformations, or
chemical transformations. Unknown atom attributes are rejected rather than
silently dropped. Previously discarded attributes cannot be recovered.
Tensor-only MoleculeNet graphs are unsupported by this chemistry rule because
their encodings omit distinctions such as stereochemistry; benchmark loading
and inference remain available and unchanged.

Structural isomorphism does not establish identical toxicity, solubility, or
other molecular behavior. Equal toy projection/probe responses do not establish
it either. No prediction cache is implemented. Structural evidence alone never authorizes
reuse; the computational verifier below is separate. A reuse policy must validate endpoint/context, complete molecular-state
representation, projection definition, model commit, preprocessing version,
randomness, and the scope/provenance of the supporting evidence.

Run local tests with `python3 -m pytest -q gnn/tests gnn/back_gnn`.

### Versioned molecular state and projection policies

**Not a Contribution under Apache License 2.0.**

The optional foundation modules `functor_gnn.molecular_state` and
`functor_gnn.equivalence_policy` do not participate in inference, training,
benchmark loading, or prepared-artifact lookup.

**Molecular-state schema 1** is an immutable restricted representation:

- Explicit ordered atoms (symbol, integer formal charge, aromatic flag) and
  bonds (endpoints and bond type). Protonation is represented only through
  those explicit atoms, charges, and bonds; no tautomer or protonation-state
  normalization is inferred.
- Stereochemistry is either `unknown` or caller-declared `not_applicable`.
  Specified stereochemistry and isotopes remain unsupported.
- Optional conformational, environment, interaction/induced-fit, and temporal
  state references identify externally described states. They do not contain
  generated coordinates, dynamics, probability distributions, or validation.
  `None` means unknown, not absence, identity, or a wildcard. Known absence
  requires a documented reference (for example a namespaced no-target state).
- Strict `to_dict()/from_dict()` round trips include the schema version; loaders
  reject unknown versions and fields rather than silently degrading them.
  Future schema migrations must be explicit and loss-aware. `from_graph()`
  requires validated restricted chemistry metadata, not tensor-only benchmarks.
- State digests bind the full serialized representation, including context
  references. They are not isomorphism-class keys. Atom or bond reordering may
  change the digest without changing structural equivalence.

**Projection policy schema 1** binds policy ID/version, task, projection
ID/definition digest, required condition names, and the exact restricted
structural rule/version. `projection_definition_digest()` hashes every current
projection descriptor field, including probe weights; it does not replace
executable-code versioning.

For each source and target computation, `ReuseRequest` requires endpoint,
projection definition, model commit, seed, preprocessing version, and execution
version. Execution version should identify numerical backend/determinism
configuration as well as relevant code. Named conditions use exact strings:
callers must supply documented units and conventions; no unit conversion,
physical validation, or tolerance is inferred.

Policy evaluation requires matching computation provenance, all policy-required
conditions, exact structural isomorphism, and known/equal declared state
dimensions. Currently no projection may silently ignore a state dimension.
Nonmatching structure/context yields `denied`; unknown state, missing required
conditions, or exhausted structural search yields `undetermined`. Passing
these necessary checks yields only `eligible_for_validation`, **not behavioral
equivalence or authorization**. Decisions bind policy/state digests, both
computation requests, reasons, and fresh structural evidence in a JSON-ready
audit record. Unknown dimensions never become known by matching each other.

```python
from functor_gnn.molecular_state import MolecularState

state = MolecularState.from_graph(restricted_graph)
payload = state.to_dict()
assert MolecularState.from_dict(payload) == state
# Context is initially unknown; this cannot authorize prediction reuse.
```

**Evidence required before future chemical-endpoint reuse:**

1. Endpoint-specific validation establishing the proposed relation's
   applicability domain, conditions, and error/uncertainty bounds. Structural
   isomorphism or equal toy probe responses are not substitutes.
2. A trusted, verifiable validation artifact binding policy/relation versions,
   the source/target states, and complete computation contexts, including any
   transformations and their applicability. An artifact ID or caller assertion
   alone is not validation.
3. Verified source-result integrity and provenance tying the stored result to
   its state, projection, model commit, preprocessing, execution configuration,
   and randomness.

These are reported as outstanding requirements, not accepted as caller-settable
authorization flags. The schema-1 planning decisions still never grant reuse.
There is no behavioral policy or computational cache; the separate computational verifier below can
now grant only exact pair-specific inference reuse. Matching opaque
state references is only a prerequisite for validation, not physical proof.
Chemical endpoint reuse would still require a trusted domain-validation
artifact contract and independently validated endpoint policy.

### Pair-specific computational reuse validation

**Not a Contribution under Apache License 2.0.**

`functor_gnn.reuse_validation` provides the first **positive computational-only**
authorization, without modifying GNN mathematics or implementing a cache.
It does not authorize chemical, toxicological, or empirical endpoint claims.

#### Mathematical justification and scope

For a permutation matrix $P$, let $X'=PX$, $A'=PAP^T$, and permute both atom
axes of the bond tensor $E$. A fixed feature projection acts on feature
channels, so $(PX)D=P(XD)$. Adding self-loops and row normalization commute
with simultaneous node permutation. The fixed bond-strength contraction and
elementwise edge scaling therefore give a message matrix $M'=PMP^T$.

Inductively, shared affine maps, pointwise ReLU, and aggregation satisfy
$H'_k=PH_k$: $M'H'_{k-1}=PMH_{k-1}$, and row-shared bias and activation
commute with $P$. Finally,
$\mathbf{1}^T PH_k/n=\mathbf{1}^T H_k/n$, so the mean-pooled classifier
(or regression head) has identical logits **in exact real arithmetic**.
Legacy degree/norm/index ordering need not be canonical: it only introduces
another permutation, which does not invalidate this argument.

This proof applies to the concrete reviewed FunctorGNN operations only.
It assumes exact preservation of every encoded atom/bond attribute, identical
weights, feature projection, preprocessing semantics, and evaluation mode.
It does not establish completeness of the molecular encoding or validity of
a predicted molecular endpoint.

#### Independently checked artifact and numerical evidence

`build_validation_artifact()` generates schema-1 JSON evidence binding:

- Exact source/target state digests, isomorphism witness, relation/version,
  policy identity/version/digest, and complete source/target reuse requests.
- Commit ID, committed-file SHA-256, loaded weight-content identity, and
  concrete model configuration.
- Full projection definition digest; reviewed source fingerprints covering
  inference, preprocessing, model, state, policy, and commit handling; proof,
  validation, and verifier versions/fingerprints.
- Concrete CPU environment, Python/PyTorch/NumPy/build/CPU information, runtime
  settings, float32 dtype, single-thread execution, and deterministic algorithms.
- Four fresh forward executions (source, target, source, target), raw logit
  bytes, shapes, and formatted prediction fields.

Deterministic execution of one representation **does not imply bitwise
equality after permutation**: summation order can change floating-point
rounding. The artifact records repeated-input reproducibility separately from
pairwise numerical equality. No tolerance, equal rounded predictions alone,
or finite probe suite is promoted into a universal numerical theorem.

`authorize_inference_reuse()` independently regenerates and compares the
entire artifact against the current inputs, committed weights, code, and
environment, and checks the supplied source prediction against replay.
It grants only when both representations and their repetitions are
**bitwise equal**, including the unrounded logits. Model/projection/context/
version changes, modified evidence or source results, nonfinite output,
unreviewed semantics, and numerical disagreement deny reuse. The artifact
must be reverified at the point of use; possession of JSON, a digest, a policy,
or an isomorphism witness is not authority.

The grant covers only the specified source/target pair's prediction fields
(`logits/probs/predicted_class`, or ESOL `prediction`), not entire inference
events, timestamps, run IDs, future commits, other permutations, or other
machines. Existing structural-policy decisions remain non-authorizing.

The verifier trusts the local interpreter, reviewed code, and immutable inputs
during checking; it is not a cryptographic remote-attestation scheme or a
defense against malicious in-process monkeypatches. Source changes require
explicit review of the proof and an update of the pinned semantics fingerprint
and validation version. Validation's optional settings context manager changes
process-global determinism/thread flags and restores them afterward; do not
run it concurrently with unrelated execution. Model construction preserves
caller RNG state. No stochastic inference behavior was introduced.

#### Controlled opportunity measurement

Run from the repository root:

```bash
PYTHONPATH=gnn python3 -m functor_gnn.reuse_benchmark
```

The benchmark uses the 11 toy molecular graphs, each followed by three seeded
atom permutations: **44 representations, 11 structural classes, 33 structural
reuse opportunities (75%)**. One is an identical serialized-state repeat;
32 are differently ordered state representations. An untrained committed
13D FunctorGNN (initialization seed 123), permutation seed 2026, and fixed
`assay_charge` projection make the workload reproducible.

The recorded local legacy-order run authorized **30/44 requests (68.18%)**, or **30/33
structural opportunities (90.91%)**. Three structurally equivalent pairs
failed bitwise numerical equality and were denied. Originals alone yielded
0/11 opportunities. The full local environment and per-pair results are in
`gnn/benchmarks/reuse_opportunities.json`; numerical counts may differ on
other environments.

This is deliberately permutation-enriched, **not** an estimate of naturally
occurring duplicates in real molecular datasets. Pair validation executes both
representations and currently costs more than direct inference; these are
opportunity counts, not measured speedups or computational savings. There is
no prediction cache. The next stage is a separately reviewed way to amortize
validation while preserving evidence validity, not generalized chemical reuse.

### Canonical execution study: resolving the three legacy failures

**Not a Contribution under Apache License 2.0.**

Reproduce both numerical traces and local timings:

```bash
PYTHONPATH=gnn python3 -m functor_gnn.reuse_analysis
PYTHONPATH=gnn python3 -m functor_gnn.reuse_benchmark --execution-order canonical
```

Full results are recorded in
`gnn/benchmarks/canonical_execution_study.json`. Historical indices refer to
the same 44-representation controlled workload, not external chemical data.

| Pair | First aligned numerical difference | Maximum absolute logit difference |
|---|---|---:|
| Ethyne 8→9 | Mean pooling: two float32 channels differ | 2.9802322387695312e-8 |
| Ethanol 24→25 | First shared affine layer: 21 float32 entries differ | 1.4901161193847656e-8 |
| Ethanol 24→27 | First shared affine layer: 21 float32 entries differ | 1.4901161193847656e-8 |

For all three pairs, projected atom features, normalized adjacency, bond
attributes, message matrices, and the first aggregate are bitwise identical
after alignment using an independently checked isomorphism witness. The
legacy sorter nevertheless produces different **unaligned** tensor orders
because degree/norm ties use original indices. No atom/bond information was
lost; no projection, normalization, dtype, weight, or stochastic difference
was found.

For ethyne, all aligned per-node activations remain bitwise equal through
both layers. Reordering the final right-hand activations back to the left
order before mean pooling eliminates the entire discrepancy. The output's
second logit differs by two float32 ULPs.

There is also a reproducible **within-graph message-dot-product asymmetry**
in ethyne: its symmetric carbon rows already differ in the first aggregate.
The two carbon-feature values are 1.2000000476837158 versus
1.1999999284744263, and the degree-channel values are 2.700000047683716
versus 2.6999998092651367. The message matrix and input features are
unchanged by the carbon/hydrogen-exchange automorphism, but finite-precision
matrix multiplication is not exactly equivariant under that automorphism.
This propagates into eight distinct channels between the symmetric hydrogen
embeddings. Both graph representations preserve those values under witness
alignment; swapping their reduction positions then causes the *inter-input*
pooling failure. The regression suite isolates this deterministic dot-product
effect as well as the final pooling effect. No higher precision or tolerance
was substituted in inference to remove it.

For both ethanol pairs, the first affine layer differs despite bitwise-equal
aligned aggregate inputs: moving nodes into/out of zero-based batch row 8 (the ninth row) changes the
local backend's numerical evaluation of `Linear`. Restoring aggregate row
order **before** the same affine operation gives exact left-hand results.
An isolated nine-identical-row input to that affine layer reproduces ten
differing float32 outputs between rows 0 and 8 (maximum difference
5.960464477539063e-8). This local CPU/backend row-position effect is consistent
with different bulk/tail kernel arithmetic; the exact machine-instruction
sequence has not been established. It is not a graph-feature discrepancy or
randomness. Each ethanol pair also has an independently isolated pooling-order
effect. Counterfactual second-layer aggregation with hidden values held fixed
has no difference in these three cases, so the trace does not misattribute
inherited affine error to neighbor accumulation. Each ethanol logit difference
is one float32 ULP. Backend-specific traces are not universal numeric goldens.

#### Separate, opt-in canonical execution

`canonical_execution_graph()` sorts **full feature labels**, then exhaustively
minimizes the full labeled adjacency (including every bond channel) within
equal-feature blocks. Thus isomorphic inputs get identical tensors, including
the same row/column order and accumulation order. Automorphisms may yield
different witness permutations but not different resulting tensors. Signed
zeros are distinguished too.

This is exact labeled canonicalization, not the legacy degree/norm heuristic.
Its factorial search is intentionally limited to 100,000 candidate orders,
checked before enumeration. Exceeding the budget fails closed; there is no
heuristic fallback or relaxed verification. It is unsuitable for large
symmetric graphs without a more scalable, independently verified labeler.

The model equations, weights, precision, bond strengths, mean pooling, and
activation functions are unchanged. CLI inference, prepared artifacts, and
legacy replay still use their original order by default. Opt-in validation
uses `execution_order="canonical"` with preprocessing identity
`canonical-labeled-order-v1` on **both** reuse requests. Artifacts explicitly
bind the order mode; the validation version is now
`exact-isomorphism-cpu-replay-v2`, with updated reviewed-source fingerprints.
Old validation versions and cross-mode evidence are rejected.

This is mathematically equivalent execution, **not a promise of the old
representation's original floating-point output**. A legacy result cannot be
silently relabeled as canonical. It must be recomputed/revalidated under the
new execution identity. Neither mode changes existing structural-policy gates
or claims molecular behavioral equivalence.

In the new local controlled run, canonical execution gives **33/33 verified
structural opportunities**, up from 30/33. This is **33/44 requests (75%)**
rather than 30/44 (68.18%), with **zero** bitwise mismatches. All traced stages
of each formerly failing pair are now identical even without row alignment.
This remains an enriched toy benchmark, not real-world duplicate prevalence.

#### Runtime accounting: opportunity is not a realized speedup

Warm, single-thread float32 CPU medians for the nine-atom ethanol case
(seven samples; forward batches of 100; no disk/logging in forward timing):

| Component | Local measured cost |
|---|---:|
| Prepared canonical GNN forward | 38.28 microseconds |
| Prepared legacy GNN forward | 38.03 microseconds |
| Legacy graph construction/preparation + forward | 240.76 microseconds |
| Exact canonical graph construction/preparation | 5.429 milliseconds |
| Artifact creation (four forwards plus checks) | 24.084 milliseconds |
| Independent authorization (four more forwards plus checks) | 24.320 milliseconds |
| Creation + authorization | 48.404 milliseconds |

For prospective amortization only, a synthetic dictionary access with an
already computed key took about 27 nanoseconds. This is **not** a measured
valid cache hit: it excludes canonicalization, key construction, applicability
and evidence-invalidation checks, locking, persistence, and serialization.
No molecular predictions are cached by the microprobe.

Let `V` be creation+verification cost, `F` a prepared forward, and `H` the
cost of a hypothetical subsequently authorized hit. Net savings after `N`
such hits would be `N*(F-H)-V`; break-even requires `F>H` and
`N>V/(F-H)`. Using only the optimistic 27-nanosecond lookup lower bound gives
about **1,266 subsequent prepared hits per validated pair** to amortize setup.
This is an optimistic bound, not an implemented safe-hit path or a speedup
claim. Actual applicability/invalidation work raises that requirement.

For raw, unprepared requests, even the optimistic hit lower bound
(canonical preparation + lookup) is about **22.6 times slower** than legacy
preparation+inference here. With standalone replay-based authorization on every call
there are no runtime savings at all. Even though an ideal zero-overhead
44-request/11-class workload would avoid 75% of forwards (4x forward-only
upper bound), actual validation and canonicalization dominate this tiny GNN.

That study motivated the offline registry and guarded membership lookup below;
scalable exact labeling and a result-integrity/invalidation lifecycle remain
necessary before enabling a prediction cache. No general cache or chemical
behavioral-equivalence rule has been implemented.

### Offline equivalence registry and guarded runtime lookup

**Not a Contribution under Apache License 2.0.**

`functor_gnn.equivalence_registry` separates offline certification from runtime
membership checks. Registry schema **1** stores a scope manifest, concrete
execution binding, structural representatives, full admitted molecular states,
and independently checked versioned validation artifacts. Class IDs are local
representative/scope identities, not canonical chemical identifiers.

**Offline admission and loading**
- `certify(state)` uses an invariant candidate index, then exact structural and
  context verification. Each admission constructs a canonical pair artifact
  and independently replays it through the existing verifier: eight forwards
  in total. A class representative also needs verified self-evidence.
- Canonicalization remains offline, with the existing fail-closed search
  budget. No model equations, weights, precision, or legacy inference defaults
  were changed.
- `save(path)` writes an atomic JSON snapshot. `load_verified(path, **scope)`
  treats disk contents as untrusted and independently replays **every**
  persisted admission (four forwards per member). No serialized
  `verified=True` flag is trusted. Versions, scope, evidence, representative
  consistency, and duplicate equivalent classes are checked.
- Snapshots contain raw/rounded replay outputs **as evidence**, not as a
  prediction-cache API. Runtime decisions do not return predictions or certify
  the integrity of an arbitrary separately stored result.

**Two indexes, neither an authority**
- A three-round labeled neighbor-refinement fingerprint
  (`wl-3-restricted-v1`) selects structural candidates. It includes supported
  atom identity, charge, aromaticity, degrees, and bond types. Work scales
  with graph size, neighbor sorting, and final color sorting, not enumeration
  of vertex permutations. Fingerprint buckets use ordinary dictionary lookup.
- A genuine refinement collision—one six-carbon cycle versus two disjoint
  three-carbon cycles—is covered by tests. Exact isomorphism rejects the
  collision; the graphs remain separate classes. Fingerprint matches never
  establish structural equivalence or numerical admission.
- The hot membership index uses the full immutable state representation,
  including molecular context. Its hash only selects a bucket; **full state
  equality** against an independently admitted member is required. Forced
  membership-hash collisions are tested too. Python hashes are rebuilt on
  load, not persisted as identities.

**Runtime sessions**
`open_runtime()` checks the bound committed-file hash, reviewed semantics,
verifier versions/source, and concrete execution environment, then seals an
admitted-state snapshot. Each `lookup()` checks:
1. Exact model-commit/request, projection definition, policy, preprocessing and
   execution versions, task, seed, and named conditions.
2. Live CPU execution settings and deterministic float32 probes for common
   denormal/rounding-mode changes.
3. Device/inode/size/mtime/ctime change stamps for bound package sources,
   committed weights, and the loaded registry file.
4. Full state equality against a certified member, not its fingerprint.

Known-member lookup does **no canonicalization, graph construction, exact
isomorphism search, or GNN forward**. Its decision identifies the class,
representative, evidence digest, and complete session-binding digest; it
authorizes only that admitted representation's canonical computation. It is
not a permission to reuse arbitrary results under the same class ID.

Unseen representations are never automatically admitted. Candidate matches
undergo exact structural/context checks and return `needs_certification`,
not authorization—even when isomorphic. Misses, unsupported chemistry,
unknown context, search exhaustion, and oversized candidate buckets fail
closed. Unknown-candidate processing is bounded but can be much slower than
a hot hit; exact search is still worst-case exponential. There are at most
64 runtime candidates and 100,000 candidate assignments per exact check.

An observed file/environment change permanently invalidates the session;
restoring flags does not silently revive it. Reopen/reverify to obtain a new
session. Runtime snapshots do not automatically gain later offline admissions.
State conditions remain exact strings: no unit conversion, chemistry inference,
or biological validity is implied.

The change-stamp optimization assumes trusted local filesystem metadata and
trusted in-process code. It is not cryptographic remote attestation, protection
against malicious monkeypatching, or support for concurrent mutation of bound
files/global execution settings during a lookup. Guard probes do not claim to
enumerate every possible hidden backend condition.

Example lifecycle (all inputs use the same canonical scope):

```python
from functor_gnn.equivalence_registry import EquivalenceRegistry

registry = EquivalenceRegistry(**scope)  # policy, canonical request,
# projection, CommitStore, and exact model_config
registry.certify(representative)
registry.certify(reordered_state)       # expensive offline stage
registry.save("equivalence-registry.json")

verified = EquivalenceRegistry.load_verified("equivalence-registry.json", **scope)
session = verified.open_runtime()
decision = session.lookup(
    reordered_state, request=scope["request"],
    policy=scope["policy"], projection=scope["projection"],
)
assert decision.prediction_reuse_authorized
# This returns evidence references, NOT a cached prediction.
```

#### Measured offline versus runtime costs

Reproduce with:
`PYTHONPATH=gnn python3 -m functor_gnn.registry_benchmark`.
Full environment, per-admission timings, counts, and formulas are recorded in
`gnn/benchmarks/registry_costs.json`. This remains the deliberately enriched
44-representation toy workload: **11 classes, 42 unique admitted states,
44/44 successful known-state decisions**, and **33 duplicate-representation
opportunities**. Successful membership checks include class representatives;
they are not 44 actual cache hits. Unseen isomorphic input returns
`needs_certification`.

| Offline work (one observed run) | Cost |
|---|---:|
| 44 certification attempts, including repeated representations | 635.93 ms |
| Save snapshot | 28.74 ms |
| Reload and independently verify 42 unique admissions | 268.52 ms |
| Activate guarded runtime session | 20.80 ms |
| Total cold lifecycle | 953.99 ms |

| Warm runtime operation (ethanol case, median of seven batches) | Cost |
|---|---:|
| Known-member lookup, including environment/file/scope/native-mode guards | 120.68 microseconds |
| Unknown isomorphic candidate check (not authorization) | 1.493 ms |
| Non-equivalent miss | 213.70 microseconds |
| Candidate fingerprint only | 96.70 microseconds |
| Prepared canonical GNN forward | 37.13 microseconds |
| Raw canonical graph preparation + forward | 5.462 ms |

Known lookup timing includes real guards and exact membership equality—not the
earlier synthetic 27-nanosecond dictionary probe. Input parsing/state creation,
future result retrieval and result-integrity checks, miss certification, and
invalidation-triggered reloads are excluded. Offline costs are single observed
runs; runtime uses warm medians, not a latency bound or production scale test.
The snapshot is 268,962 bytes and duplicates evidence
metadata; storage is not yet optimized.

#### Break-even accounting, including expensive offline replays

With setup cost `S`, evaluation cost `F`, and guarded lookup cost `H`,
strict positive net savings require `N*(F-H)>S`. If `F<=H`, no number of
hits amortizes setup.

- **Prepared current GNN:** no break-even; guarded lookup costs more than its
  tiny forward. A registry is not inherently faster than computation.
- **Raw canonical current GNN:** 179
  subsequent admitted hits across the registry amortize the measured cold
  lifecycle, under the exclusions above. This comparison preserves canonical
  execution semantics. Legacy preparation+forward is measured separately as
  a cost reference, not a bitwise-interchangeable baseline.
- **Simulated one-second molecular evaluation:** purely an economic scenario,
  not an implemented/validated evaluator. Charging the *same offline replay
  protocol* one second per evaluation is essential: 44 attempts × 8 replays
  plus 42 persisted admissions × 4 reload replays = **520 evaluations**.
  Conservatively retaining all measured GNN setup overhead gives about
  520.954 seconds of simulated
  setup, requiring **522**
  subsequent admitted hits for positive savings.
- A single incremental member requires eight expensive replay evaluations,
  plus measured admission/session overhead in this scenario: **9**
  subsequent hits to amortize it. This must not be confused with paying GNN
  certification costs once and then claiming authorization for another
  expensive evaluator.

That registry study introduced no result store or biological validation.
The narrowly scoped experimental result store below now implements guarded
leases and evidence-bound integrity. A real expensive evaluator still requires
its own relation/proof, evidence, applicability domain, environment binding,
and numerical validation. Unseen-representation certification, scalable
offline labeling, and large/adversarial index benchmarks remain open work.

### Experimental certified result store: actual reuse, not just membership

**Not a Contribution under Apache License 2.0.**

`functor_gnn.certified_results` adds an opt-in local result store for the
existing independently certified canonical GNN computations only. It is not
a general callable cache, a chemistry equivalence rule, or part of default
CLI inference. No GNN equations, precision, randomness, or legacy replay
semantics were changed.

#### Lease, provenance, and integrity contracts

An `ExecutionLease` has frozen version, binding digest, and result-verifier
source identity. Its verified registry session carries a sealed copy of model
commit/configuration, projection definition, preprocessing and execution
versions, endpoint/seed/conditions, execution environment, numerical-mode
probes, admitted molecular states/contexts, and evidence. Caller request
objects are defensively copied per operation; there is no implicit switch
to a new model head, projection, or mutable context.

Every read/write uses exact admitted membership and **pre/post** live guards.
The post guard avoids repeating graph membership checks, source hashing, or
numerical replay. It rechecks source/weight/registry file stamps, live CPU
execution settings, and numerical modes before releasing a result. Observed
invalidation is permanent. A stale or invalidated operation returns **no
payload**. No batched skip of per-operation guards was introduced.

Cooperating store operations and revocation serialize through a process-wide
reentrant lock. Reads return verified snapshots; writes use fsync plus atomic
replacement. Simultaneous valid writes are deterministic, and readers see
complete records, not partially written JSON. Tests cover multiple store
handles, concurrent reads/writes, revocation ordering, external mutation
during I/O, and failed atomic replacement. This is correctness-oriented
serialization, not a parallel-throughput optimization.

Result schema **1** records:
- Representative/class identities, full lease binding, source-evidence digest,
  result-verifier digest, and versioned computation provenance.
- Actual raw float32 logit bytes/shape and the original formatted prediction
  fields from independently replayed evidence.
- SHA-256 hashes over the payload and provenance-containing body.
- Optional HMAC-SHA256 over the versioned envelope, using an externally
  supplied key that is never persisted in a result record.

**Hashes are not authenticated evidence.** They detect accidental corruption,
but an attacker can recompute them. A result must also exactly match the
trusted evidence-derived provenance and payload; a self-declared checksum
cannot authorize it. Optional HMAC authenticates key-holder content, **not**
mathematical, biological, or toxicological truth. Even a correctly MACed
wrong prediction is rejected against replay evidence. HMAC does not replace
registry verification; key rotation/downgrade mismatches deny reuse. It does
not provide confidentiality, third-party signatures, or replay freshness
outside this immutable computation scope.

The warm fast path compares **every byte** of the disk record with a sealed,
evidence-derived expected record (including its hashes/MAC), not merely a
fingerprint or digest. This is exact equality, not relaxed verification.
Alternate valid JSON formatting uses the full hash/provenance/HMAC verifier.
Disk is read and parsed on every hit; deleting or corrupting a warm file is
not hidden by an in-memory result cache. Malformed, oversized, duplicate-key,
wrong-version, corrupted, and stale records fail closed. Tests compare the
fast and full verifiers, including recomputed checksums and forged valid MACs.

#### Narrow API and limits

```python
from functor_gnn.certified_results import ExecutionLease, CertifiedResultStore

lease = ExecutionLease.open(verified_registry.open_runtime())
results = CertifiedResultStore("experimental-results", lease)
# Optional authentication_key=external_secret_bytes (at least 32 bytes).
results.put_certified(representative, **runtime_scope)
outcome = results.get(certified_reordering, **runtime_scope)
assert outcome.status == "hit"
prediction = outcome.payload["prediction"]
```

`runtime_scope` supplies the exact request, policy, and projection.
`put_certified` populates only from already replayed computations;
`put_result` accepts a newly evaluated result only if its full payload exactly
equals that evidence. A miss never automatically evaluates or certifies
anything. Unseen isomorphic representations still need offline admission.
Fingerprint matches, class-ID assertions, structural similarity, or a cached
decision flag alone cannot retrieve results.

The lease is a local-process contract, not a mechanism for freezing arbitrary
external programs or malicious framework setters. Uncoordinated persistent
file/environment changes are detected by pre/post guards; arbitrary transient
changes wholly between observations, hostile filesystem metadata, and
malicious in-process mutation remain outside the trusted execution boundary.
Returned values are snapshots bound to their provenance, not indefinite
capabilities after revocation. No cross-process revocation service, eviction,
TTL, encryption, key-management service, durable transaction log, or protection
against storage exhaustion is provided. Atomic replacement is not a claim of
power-loss durability for the containing directory.

#### Measured actual effectivity

Reproduce:
`PYTHONPATH=gnn python3 -m functor_gnn.result_benchmark`.

Results, environment, methodology, and formulas are recorded in
`gnn/benchmarks/result_store_costs.json`. The 44 representations still form
11 classes and 42 unique admitted state records. Both cold-cache streams
perform **11 real evaluations/fills and 33 actual disk hits**. Once populated,
all 44 requests are verified disk hits. Every hit avoids both factorial
canonicalization and a GNN forward; unsupported/unseen inputs never enter
this path.

| Warm operation (median of seven local batches) | Measured cost |
|---|---:|
| Actual SHA-only disk hit with pre/post guards | 326.76 microseconds |
| Full-verifier disk hit, byte fast path disabled | 373.65 microseconds |
| HMAC disk hit with pre/post guards | 323.51 microseconds |
| Certified key absent from storage | 271.19 microseconds |
| Disk read + strict JSON parse alone | 37.47 microseconds |
| Exact-record verification alone | 4.79 microseconds |
| Full hash/provenance verification alone | 46.41 microseconds |
| One live invalidation guard | 109.71 microseconds |
| Atomic population with fsync | 730.06 microseconds |
| Prepared GNN evaluation producing the same result fields | 46.20 microseconds |

The exact-byte fast path reduces verification work while retaining full
evidence equality. Live guards dominate hit latency; the tiny prepared GNN
is **cheaper than a cache hit**, so there is no steady-state break-even for it.
On the single measured 44-request stream, prepared uncached evaluation took
3.80 ms; cold-cache processing took
60.25 ms. The store is not
presented as a speedup for this tiny workload.

The expensive-evaluator test is **only a latency emulator**: a requested
10-ms sleep followed by the unchanged
certified GNN. It produces exactly the same outputs, which `put_result`
checks before accepting a fill. Scheduling overshoot makes its measured
median 15.11 ms. It is not a molecular
simulation, a new evaluator certificate, or evidence of chemical accuracy.

In that measured 44-request delayed stream:
- Uncached: **620.26 ms**.
- Cold cache, including 11 evaluations/fills and 33 hits:
  **253.28 ms**
  (2.45x speedup).
- Already populated cache, all 44 reads:
  **57.28 ms**
  (10.83x relative to that uncached stream).

These are single stream observations, not extrapolations from one ethanol
hit median. The cold one-time lifecycle was
**912.13 ms**: 574.37 ms certification,
313.00 ms save/reload/lease activation, and
24.76 ms populating both SHA-only and HMAC stores.
Prepared frame/state construction is excluded from steady-state costs in
both baselines. Filesystem caches are warm; operations are process-serialized.
HMAC timings use a public benchmark-fixture key, never a deployment secret.
Rejection costs (corruption, stale evidence, context, first file invalidation,
and expired lease) are reported separately in the JSON.

For `S` setup, `F` evaluation, and `H` verified hit cost, positive savings
require `N*(F-H)>S`. The measured latency-only wrapper amortizes current GNN
certification/population after **62**
subsequent hits. That is not a free certificate for another expensive evaluator.
Charging all **520** existing offline replays the *measured incremental*
wrapper latency gives an estimated **8.746 seconds**
of setup and **592**
hits to amortize it. Actual scientific evaluation would require its own
validation and could have very different costs.

#### Offline validation cost investigation

No existing replay or preprocessing check was removed:
- Exact duplicate admission attempts: two. Guarded deduplication of these
  full state/context requests could reduce protocol evaluations **520→504**,
  not by assuming that matching graph fingerprints imply equality.
- Independent phase-local immutable preprocessing could reduce repeated
  canonicalization **8→4 per distinct pair**, while retaining all repeat
  forwards and a fresh, separately verified preprocessing phase. This needs a
  reviewed verifier version; blindly memoizing the verifier is not allowed.
- The benchmark independently compares complete input bytes, dtype, shape,
  device, and layout: the 44 inputs have **11 exact execution frames**. A
  future representative-frame certificate could potentially require **132**
  rather than 520 forwards, provided every member's structural/context
  relation and independently re-derived frame equality are checked. This is
  an investigation, **not an implemented replacement** for per-member replay.
- A MAC/signature on registry JSON cannot substitute for independent numerical
  verification or certify an unrelated endpoint.

Next work should review a versioned representative-frame certificate, model
ownership/isolation, and cross-process invalidation/key lifecycle. More
efficient guards must not silently drop per-operation checks. The experimental
store should remain opt-in until those contracts and larger/adversarial
benchmarks are established.

### Minimal chemistry grammar and Pure Variant candidates

**Not a Contribution under Apache License 2.0.**

The optional `chemical_grammar` and `chemical_taxonomy` modules form a
separate constitution-level construction layer. Existing molecular-state
schemas, GNN mathematics, equivalence rules, certification, registry policies,
result-store authorization, and inference defaults are unchanged. No grammar
identity, taxon, formula, or variant evidence grants prediction reuse.

#### Restricted typed language

Grammar profile `neutral-chon-trees-v1` supports:
- Neutral, nonaromatic **C, H, N, O**, using fixed formal valences 4, 1, 3, 2.
- Explicit single/double/triple bonds and connected acyclic structures.
- Immutable open fragments with computed remaining bond-order capacities;
  these slots are construction abstractions, **not physical radicals or
  reagents**. Reusing a fragment makes disjoint copies of its atoms.
- Explicit hydrogen capping. No implicit-H normalization or chemical reaction
  is inferred. Rings, aromaticity, charges, other elements, isotope/stereo
  annotations, spin states, and physical transformation contexts are outside
  this grammar profile.

The typed syntax is `F := Atom | Join(F,F,ports)`, `M := Cap(F)`.
`AtomTerm`, `JoinTerm`, `MoleculeTerm`, and `JoinPorts` are immutable
dataclasses; input arity/types, bond endpoints, duplicate bonds, valence
capacity, connectedness, cycles, and positive construction budgets are
checked. The default term budget is 128 expanded nodes and depth 32. Reused
subterms count separately toward the budget, so sharing a recipe cannot
silently fuse chemical atom identity or evade expansion limits.

Example: construct ethanol constitution, without asserting stereochemical or
physical-state completeness:

```python
from functor_gnn.chemical_grammar import (
    AtomTerm, JoinTerm, JoinPorts, MoleculeTerm, construct,
)

c, o = AtomTerm("C"), AtomTerm("O")
cc = JoinTerm(c, c, JoinPorts(0, 0))
ethanol = construct(MoleculeTerm(JoinTerm(cc, o, JoinPorts(1, 0))))
state = ethanol.state  # explicit C2H6O, default unknown physical context
```

Generated states do not invent assay contexts, training targets, conformers,
stereochemical completeness, or authorization. Their grammar identities and
audit evidence remain in a separate `DerivedMolecule` wrapper; injecting them
as extra molecular-graph metadata is still rejected by existing validation.

#### Pure Variant contracts and independently checked obligations

`PureVariant` selects one of three fixed version-1 deterministic operations,
not an arbitrary callable or caller-asserted preservation flag:

| Candidate | Typed input → output | Checked obligations |
|---|---|---|
| Join ports | two `OpenFragment` values + `JoinPorts` → `OpenFragment` | atom/element inventory and charge additive; original internal bonds retained; only declared connecting bond added |
| Cap hydrogens | `OpenFragment` → `MolecularState` | original atoms/internal bonds retained; only terminal single-bonded H added to fill fixed valence; physical context remains unknown |
| Reindex | closed `MolecularState` + `ReindexMap` → `MolecularState` | bijective atom map; all labeled bonds, elemental inventory, charge, and opaque context values preserved |

`verify_variant()` checks the input/output relation independently rather than
trusting the emitted audit JSON. Evidence binds versions, parameters,
input/output digests, inventories, and declared obligations, with no reuse
authorization. Constants/contracts and outputs are immutable.

For `permutation[new]=old`, sequential maps `p` then `q` compose as
`r[i]=p[q[i]]`; tests check equality of sequential and composed applications.
Reindexing copies opaque reference *values*, not externally stored
atom-indexed coordinates. Consumers must separately validate/remap such data;
the operation does not establish physical-state or behavioral equivalence.
No bond-rewriting reaction, synthesis feasibility, kinetics, conformer
generation, solvation, or molecular dynamics is implemented.

#### Three distinct equivalence domains

- `structural_relation()`: exact supported labeled-graph isomorphism via the
  existing authority, with a witness. This is not a chemistry-assay claim.
- `chemical_relation()`: explicitly **unsupported**. No resonance, tautomer,
  stereochemical, energetic, or behavioral equivalence rule is supplied.
- `transformation_relation()`: exact equality of declared reindex operators
  on the same index domain. Structurally equal outputs on one symmetric
  molecule do not prove equality of computational transformations. General
  equivalence of arbitrary programs or reaction pathways is not attempted.

All findings are non-authorizing. New grammar states with unknown contexts
still fail existing policy eligibility checks; `DerivedMolecule` itself is
not accepted as a certified state.

#### A checkable chemical invariant, not a behavioral inference

For every atom, the sum of incident integer bond orders must equal its fixed
profile valence. Independently recounting incidence gives the handshake law
`Σ_v V(atom_v) = 2 Σ_edges bond_order`. For a heavy-only CHON skeleton capped
with H, the independently predicted hydrogen count is:

`H = 4*C + 3*N + 2*O - 2*Σ_heavy_bonds bond_order`.

Elemental nuclei and total formal charge are invariant under reindexing;
joining adds the input inventories, and capping adds the explicitly accounted
H inventory without deleting heavy atoms. Tests check these relations for
methane, water, ammonia, ethane, ethene, ethyne, methanol, ethanol, dimethyl
ether, and methanal, using direct counters separate from construction.

This establishes formal bookkeeping/valence consistency only, not molecular
stability or a complete electronic state. A saturated ring can satisfy the
invariant while remaining outside the tree grammar. Ethanol and dimethyl ether
both have C2H6O and charge zero but are **not structurally isomorphic**; no
chemical or toxicological equivalence follows from their equal inventories.

#### Overlapping DAG-based taxonomies

`Taxon` declarations contain an explicit meaning, positive requirements, and
joint-membership exclusions. `Taxonomy` declares parent→child hierarchy edges.
`ChemicalOntology` merges shared IDs only when definitions/constraints agree,
supports multiple parents and overlapping membership, and computes
parent/requirement closure.

Each taxonomy is checked for cycles. This minimal consistency profile also
requires the **union of hierarchy and requirement edges** to be acyclic:
a union of individually acyclic graphs is not assumed automatically acyclic.
Unknown references, conflicting shared declarations, transitive
requirement/exclusion conflicts, and mixed hierarchy/dependency cycles are
rejected. Exclusions forbid joint membership if either node declares them;
missing membership is not a closed-world assertion of absence.

The example ontology overlaps composition and functional-group taxonomies.
A separate, restricted explicit-pattern classifier recognizes O-H,
O-H attached to saturated carbon, and O bonded to two saturated carbons.
Carbonyl-adjacent acid/ester oxygen is not mislabeled as an alcohol/dialkyl
ether motif. A C-O-C-C-O skeleton capped with H belongs to **both** restricted
alcohol and ether motif categories. These labels are not disjoint partitions,
assay predictions, or hydrogen-bond/solvation validation. Generic taxonomy
assignments remain curated; no external OWL/OBO ontology or general chemical
reasoner is implemented.

#### Grammar identities and measured discovery costs

Reproduce:
`PYTHONPATH=gnn python3 -m functor_gnn.grammar_benchmark`.

Construction identities hash the versioned typed recipe, not a canonical
molecular structure. Reindexing carries the original recipe identity as a
candidate hint. Independent recipes can produce isomorphic structures with
different IDs; a forged/shared identity can name non-isomorphic isomers.
Therefore recipe hints only **prioritize candidates**, followed by exact
verification. A WL-index fallback handles missing/incomplete recipe identity.
Neither key matches nor misses replace exact structural comparison.

The controlled workload has **11 recipes, 44 representations, 10 exact
structural classes**, including two independently written ethanol recipes.
Every strategy returns the same partition; a forged ethanol identity on
dimethyl ether still yields two separate classes.

| Structural discovery method | Exact checks | WL fingerprint computations | Median cost |
|---|---:|---:|---:|
| Linear exact search | 242 | 0 | 22.915 ms |
| Existing WL candidate index + exact checks | 34 | 44 | 7.294 ms |
| Grammar priority + WL fallback + exact checks | 34 | 11 | 5.218 ms |

On pre-encoded graphs, recipe priority is
1.40x faster
than WL-only discovery here, saving fingerprint work, **not exact checks**.
Separately observed setup costs: 4.125 ms for the
11 constructions, 10.027 ms for 33 reindex
applications/evidence records, and 4.686 ms for
graph encoding. A known membership-closure query costs about
3.79 microseconds; example motif classification
including ontology construction/validation costs about
68.65 microseconds.
Full methodology/results are in `gnn/benchmarks/grammar_discovery.json`.

These timings cover structural discovery only. All numerical certification,
replay, environment, result-integrity, and cache authorization checks remain
unchanged. There is **no measured reduction in numerical certification costs
or new prediction reuse**. The workload is deliberately recipe-enriched, not
a real-world prevalence benchmark. Hints are useful only when provenance is
already available; reconstructing a recipe from an arbitrary graph is not
implemented. The persisted derivation/replay layer below now supplies versioned input/output
mapping checks. Numerical certification optimizations or broader chemical
transformation rules remain separate, unapproved work.

### Persisted chemical derivations and independent replay

**Not a Contribution under Apache License 2.0.**

`functor_gnn.chemical_derivation` persists constitution derivations for the
existing neutral CHON tree grammar. Derivation schema **1** and verifier
`chemical-derivation-replay-v1` are separate from numerical certification,
registry admission, and result-store authorization. None of those existing
interfaces, policies, source files, or GNN equations were modified.

#### What a record binds

A frozen `DerivationRecord` holds canonical JSON, not mutable nested caller
data. Atomic JSON persistence uses a SHA-256 checksum envelope and bounded,
duplicate-key-rejecting parsing. Records contain:
- Grammar version, reviewed definition-source digest, checker version/source
  digest, and explicit resource limits.
- Source atom/open-fragment values and a topologically ordered production DAG.
  Every step records its rule/version, typed input references, source-value
  digests, parameters, output, constraints, preservation obligations, and
  construction/preservation classification.
- The hydrogen-capping result followed by an explicit sequence of supported
  reindex maps. Reusing a fragment reference makes disjoint atom copies,
  never shared physical atom identity.
- Final full molecular-state schema and independently re-derived encoded
  node, adjacency, and bond-feature arrays.
- Overlapping taxonomy declarations, membership interpretation/seeds, and
  checked closure. No unknown fields or scientific annotations are dropped.

Limits include a 4-MiB persisted envelope, 256 steps/atoms, 128 expanded
grammar-term nodes, and depth 32. References must point strictly backward.
Dependency cycles, forward/self references, orphan steps, incomplete roots,
unsupported attributes, and rule/type/version mismatches fail closed.
Files are atomically replaced; frozen objects do not imply write-once media.

SHA-256 detects accidental corruption and binds content; **it does not
authenticate authorship, intent, or a filename**. Anyone can replace a file
with another internally valid statement or recompute its checksum. Consumers
requiring a particular original statement need a trusted expected record ID
or a separately designed authentication layer. Mathematical validity comes
from replay, not the checksum.

#### Independent producer and verifier paths

The producer uses existing Pure Variant operations to record applications.
The verifier uses a **separate small-step kernel**, not `construct()` or
`PureVariant.apply()`, to regenerate each typed output from already replayed
inputs. It independently recounts bond-order incidence for H capping,
reconstructs reindexing, invokes preservation-relation checks, and compares
complete outputs and encoded graphs. Input/output digests alone never suffice.
Tests disable producer methods while verifying valid evidence.

Definitions are loaded from trusted local code with a pinned source digest
covering grammar, taxonomy, molecular-state, and chemistry encoding modules.
Changing the grammar version, definitions, checker implementation, constraints,
or budgets invalidates evidence; no silent migration is performed. The pinned
profile/version must be explicitly reviewed before admitting new definitions.
The local verifier/interpreter remains trusted; this is not remote attestation,
a formally verified compiler, or protection against malicious monkeypatching.

A successful replay yields an immutable, sealed **in-memory** proof object,
not a persisted approval flag. Public record-based discovery/comparison entry
points replay untrusted records. A fresh process/reload must verify again.
`derivation_discovery.discover_verified_derivations(proofs)` accepts only genuine
immutable in-memory replay proofs, rechecks definition/checker versions at each
batch, and includes graph encoding. It permits amortizing prior verification
without trusting disk flags. The benchmark isolates its pre-encoded search
component; it does not describe a checksum-only loading shortcut.

Example API and a checked-in reproducible artifact:

```python
from functor_gnn.chemical_derivation import (
    create_derivation, load_verified_derivation,
)
from functor_gnn.chemical_grammar import ReindexMap

record = create_derivation(
    ethanol_term,
    transformations=(ReindexMap(tuple(reversed(range(9)))),),
)
record.save("ethanol-derivation.json")
proof = load_verified_derivation("ethanol-derivation.json")
assert not proof.prediction_reuse_authorized
```

```bash
PYTHONPATH=gnn python3 -m functor_gnn.chemical_derivation   --verify gnn/derivations/ethanol_reindexed.v1.json
```

The checked-in example is reverified by tests; grammar/checker changes require
review and regeneration, not acceptance of its previous checksum.

#### Preservation is not shared ancestry or behavioral equivalence

Atom seeds, fragment joining, and H capping are **construction** operations:
they can create new constitutions/add nuclei. They are not chemical reaction
mechanisms or assertions that inputs and outputs represent equivalent molecules.
Only bijective reindexing is classified as constitution-preserving here.
Its complete labeled atom/bond relation and inventory obligations are checked
at every step. Physical state references remain unknown; no coordinate,
stereochemical, tautomer, resonance, solvation, or toxicological validation is
inferred.

For a sequence of maps `p[new]=old`, replay accumulates the final-to-construction
map `P`. If two independently replayed records have **literally equal full
construction states** `B`, their final states are `T_P(B)` and `T_Q(B)`.
The candidate bijection is `w(i)=Q_inverse(P(i))`. The implementation then
checks, rather than assumes:
1. `w` is a complete bijection.
2. Every mapped atom attribute matches.
3. The complete undirected labeled-bond multiset matches.

This checks exact structural isomorphism in linear-sized evidence rather than
searching for a bijection. It also preserves degree-derived encoding features.
A shared hash, formula, taxon, ancestor, or recipe ID is **not** the equality
condition. Different construction states (including alternate valid ethanol
recipes) use the existing exact-isomorphism search, whose returned witness is
also checked. Ethanol and dimethyl ether remain distinct despite C2H6O and
shared construction vocabulary.

#### Ontology consistency and interpretation

Persisted declarations are reconstructed into the existing ontology classes.
Each hierarchy and the union of hierarchy/requirement edges must remain
acyclic; conflicting shared declarations, unknown dependencies, and exclusion
conflicts reject the record.

Default `trusted-demo-motifs` mode must exactly match trusted example
definitions and independently recomputed explicit-motif assignments. Custom
ontologies use `curated-closure-only`: the verifier proves logical consistency
and closure, **not the chemical truth of arbitrary category meanings**. Neither
mode is a behavioral equivalence policy or a numerical prediction authority.

#### Separated benchmark costs

Reproduce:
`PYTHONPATH=gnn python3 -m functor_gnn.derivation_benchmark`.

The controlled workload persists **44 records from 11 recipes**, giving the
same **10 structural classes** under all discovery methods. Each accepted
pair still has exact label-preserving evidence:

| Discovery on already replayed, pre-encoded data | Exact searches | Direct witness checks | Median |
|---|---:|---:|---:|
| Existing WL index | 34 | included in search | 7.362 ms |
| Recipe hints + WL fallback | 34 | included in search | 5.305 ms |
| Verified equal-root derivations + WL fallback | 1 | 33 | 1.689 ms |

This is a reduction in **search**, not elimination of exact verification.
The new route is 4.36x faster
than WL-only discovery once live proofs and graphs already exist. The following
costs are reported separately, not hidden in that ratio:

| Stage | Measured local cost |
|---|---:|
| Produce 44 complete records | 73.50 ms |
| Atomic persistence of all 44 | 26.44 ms |
| Checksum load/strict parsing of all 44 | 20.91 ms |
| Independent derivation replay of all 44 | 74.22 ms |
| Graph encoding for all 44 | 4.62 ms |
| Cold replay + encode + new discovery, from parsed records | 80.54 ms |
| Existing numerical certification of **one** ethanol member | 48.60 ms |

The numerical probe uses an explicitly external synthetic known-context fixture,
with its representative already admitted. Persisted derivations themselves
retain unknown physical context. Numerical member certification still performs
**four generation forwards plus four independent replay forwards**. No
derivation shortcut is passed to that system. Units/workload sizes differ:
44 grammar records must not be compared as if they were one GNN member.

Cold replay costs more than saved structural search on this tiny workload.
Fresh disk loading adds checksum/parse cost too. Benefits require amortizing
verified immutable evidence; they are not first-use savings or real-world
duplicate prevalence. Production/save/encoding were observed once; replay and
discovery use three-batch medians. Full environment, definitions, costs,
assignments, and witness edges are in
`gnn/benchmarks/chemical_derivations.json`
(353,526 bytes of persisted test records).

#### Remaining proof obligations before numerical optimizations

The record and checker establish **constitution derivation and structural
mapping only**. They do not approve the previously proposed reduction in
numerical certifications. That would separately require a versioned argument
for exact projected/canonical/normalized tensor bytes and layouts, complete
task/model-commit/preprocessing/context/environment binding, immutable execution
ownership, floating-point reproducibility, and result-integrity/invalidation
semantics. Isomorphic graphs or equal compositions alone cannot supply it.

Other limitations remain: restricted neutral CHON trees, unknown stereochemistry
and electronic/physical states, no synthesis feasibility or chemical behavior
rules, no authenticated provenance service, conservative source-digest
invalidation, bounded replay, and worst-case expensive fallback isomorphism
search. Existing cache policies and replay requirements remain untouched.

### Experimental execution-frame certificate: necessary conditions, not a replay waiver

**Not a Contribution under Apache License 2.0.**

`functor_gnn.execution_frame` investigates
`canonical-cpu-frame-identity-v1`, a versioned immutable certificate with
independent checking and explicit invalidation. **No existing numerical
verification, registry admission, cache policy, GNN equation, or prediction
authorization is replaced.** Every full check still performs eight forwards.

#### Sufficient-condition argument and its unresolved premise

Verified derivation maps preserve every supported atom/bond label. For two
records with the same literal construction state, the replayed reindex maps
supply a checked bijection. Full labeled canonicalization enumerates the same
candidate representatives for those isomorphic inputs. With the same projection
and successful bounded canonicalization, both execution preparations should
therefore select the same ordered labeled data. The certificate does not rely
on this argument alone: it reconstructs both frames and compares exact bytes
and layout metadata after projection, node/edge ordering, self-loop addition,
and row normalization.

Let the numerical implementation consist of transitions
`S[k+1] = T[k](S[k])`. If:
1. Both invocations have identical input/model bits, tensor ABI/layout, and
   logical operation order;
2. The complete relevant initial machine state is identical; and
3. Every `T[k]` is a deterministic function of that bound state,
then induction gives identical intermediate and final **bits**.

This statement is stronger than real-arithmetic permutation invariance.
The first condition can be inspected substantially. Conditions 2–3 are
**not fully established for the current native PyTorch/BLAS execution stack**.
A deterministic-framework flag, equal graph, matching checksum, or finitely
many successful repetitions is not an independent universal proof of them.
The certificate consequently records unresolved obligations and always reports
`numerical_replay_reduction_authorized=False` and
`prediction_reuse_authorized=False`.

| Condition | Established how | Scope/remaining gap |
|---|---|---|
| Reindexing preserves constitution | Independent derivation replay and full labeled-bijection check | No physical/behavioral implication |
| Canonical frame equality | Fresh preparation and exact logical bytes/metadata comparison | Canonical search is still bounded/factorial |
| Shape, dtype, device, stride, layout, offset | Concrete CPU float32 descriptors | Only owned contiguous zero-offset inputs are supported |
| Signed zero and parameter values | Raw bytes, not numerical tolerance or norm equality | No approximate equality is accepted |
| Input/model alias structure | Owned input storage checks and parameter storage-alias groups | Arbitrary external mutation is not made impossible |
| Model/operation identity | Commit ID/content hash, complete parameter snapshots, module graph/bytecode identity, pinned source, logical operation sequence | Native internal micro-operation order remains unbound |
| Context and preprocessing | Full source/target request, state, policy, projection definition, model configuration, and canonical preprocessing identity | Unknown/changed contexts fail existing eligibility |
| CPU environment | Deterministic CPU flags, thread counts, native float-mode probes, Torch build/CPU settings | Not a complete machine-state description |
| Selected backend files | SHA-256 of Torch extension, CPU library and c10 where present | Not all transitive/system BLAS libraries or loaded memory are attested |
| Native dispatch/allocation purity | Not proved | Absolute/intermediate addresses, adaptive/native state, races and hardware faults remain unresolved |

Identical real-valued inputs with different strides or row order need not have
the same floating-point behavior. Existing pooling/affine counterexamples
remain valid; no tolerance, float64 substitution, summation-order change, or
new executor was introduced to force agreement.

#### Certificate contents and independent checker

A frame certificate binds:
- Verified derivation identities/definitions and explicit execution states.
  Grammar-generated records stay unknown-context; benchmark-only synthetic
  context overlays are separately declared, never inserted into derivations.
- Source/target task, seed, model commit/configuration, policy, full projection
  descriptor, preprocessing and execution versions.
- Full logical tensor bytes, shapes, strides, dtype/device/layout, storage
  offsets/sizes, contiguous/gradient flags, and observed alignment modulo 64.
- Loaded committed model values/layouts, parameter flags/relative storage
  aliases, per-module training/type/forward-code metadata, and logical
  bond-scaling→aggregation→affine→ReLU→pool→head/postprocessing ordering.
- Reviewed semantics/checker digests, concrete CPU settings, numerical-mode
  probes, selected native-library hashes, and baseline numerical observations.
- Explicit **unproven** native-state/allocation obligations. Absolute addresses
  and intermediate allocations are deliberately not claimed to be sealed.

`build_frame_certificate()` produces the frame/model manifest and an existing
four-forward baseline artifact. `check_frame_certificate()` regenerates the
manifest/artifact (four forwards), then invokes the unchanged numerical verifier
(four more). Exact serialized comparison rejects forged data, missing
obligations, altered operation order, or self-declared authorization flags.
Global module hooks, owned-module hooks and compiled dispatch are unsupported.

`FrameCertificate.save/load` uses bounded strict JSON with a checksum envelope.
This detects corruption, not authorship; independent checking remains mandatory.
On-disk hashes of selected native files are process-cached **only under
unchanged device/inode/size/mtime/ctime stamps**, with before/after checks on
hashing. They are not complete runtime-library or remote attestation.

`FrameInspectionSession` activates only after a full eight-forward check,
then privately owns fresh input frames and the concrete committed model.
Repeated `inspect()` compares scope, all retained tensor/model bytes/layouts,
module metadata, file stamps and live environment before/after inspection.
Changes permanently expire the session. It executes **zero GNN forwards** and
does not authorize results, register new members, or bypass the old verifier.
Frozen metadata is not hardware memory protection; no contract prevents
arbitrary uncoordinated native/Python mutation.

Sketch (using explicit known-context fixtures or otherwise independently
validated external context inputs):

```python
from functor_gnn.execution_frame import (
    build_frame_certificate, check_frame_certificate, FrameInspectionSession,
)

certificate = build_frame_certificate(left_record, right_record, **execution_inputs)
certificate.save("experimental-frame.json")
checked = check_frame_certificate(certificate, left_record, right_record, **execution_inputs)
assert checked["frame_identity_verified"]
assert not checked["numerical_replay_reduction_authorized"]

session = FrameInspectionSession(certificate, left_record, right_record, **execution_inputs)
inspection = session.inspect(**inspection_scope)  # bound states/requests/policy/projection/config
assert not inspection["prediction_reuse_authorized"]
```

This is not an alternative type of `ValidationArtifact` or a registry approval.
Different construction roots, even independently derived isomorphic ethanol
paths, are conservatively unsupported by this first frame-certificate profile.

#### Measured costs and the non-interchangeability warning

Reproduce:
`PYTHONPATH=gnn python3 -m functor_gnn.frame_benchmark`.

Full results are in `gnn/benchmarks/execution_frames.json`.
Case: one nine-atom ethanol/reversed-representation pair, unchanged seed-123
GNN and canonical projection-aware execution.

| Stage | Local measured cost | Forwards |
|---|---:|---:|
| First certificate construction, empty native-hash cache | 168.69 ms | 4 |
| Warm certificate construction | 43.12 ms | 4 |
| Independent full frame-certificate check | 68.11 ms | 8 |
| Existing numerical check without frame certificate | 48.00 ms | 8 |
| Inspection-session activation | 90.99 ms | 8 |
| Repeated, **non-authorizing** frame inspection | 874.13 microseconds | 0 |
| Prepared GNN forward | 37.09 microseconds | 1 |
| Certificate save / checksum-only load | 1.21 / 0.62 ms | 0 |

Construction plus independent checking therefore performs 12 forwards, not
eight or zero. Activation performs eight plus fresh assembly. The
0.874-ms inspection cost is **not a numerical
certification speedup**: it establishes less. Full certificate checking is
currently more expensive than the existing verifier, and even inspection is
more expensive than the tiny prepared forward. No break-even or certification
savings is claimed until a valid replay-reduction policy exists.

Warm figures are five-sample medians; inspection batches contain 20 operations,
prepared-forward batches 100. Initial construction empties the process-local
native digest cache but does not flush filesystem caches. Selected binary
hashing includes the approximately 208-MB CPU library on this installation;
not every platform has the same files. The serialized certificate is
39,204 bytes. Numerical flag/file mutation, signed-zero,
noncontiguous layout, altered strides/offsets, hooks, mutable model/frames,
forged metadata, and changed derivation/context cases have regression tests.

#### Remaining preservation argument

The next approval step needs a separately reviewed deterministic transition
contract for an isolated numerical executor/backend, including intermediate
layout/allocation and dispatch behavior, complete relevant native/rounding
state, immutable model/frame ownership, and invalidation/result-integrity
semantics. The canonical-byte proof alone cannot discharge those obligations.
Finite empirical eight-forward reproducibility remains observational evidence,
not a proof for every future invocation or backend state.

No cross-molecule behavioral reuse, toxicological claims, new neural mathematics,
or proposed reduction in numerical certification has been enabled.

### Commit-indexed model state

Let \(K\) be a set of model commits and \(W\) the space of weight states. The commit store implements

\[
\pi : K \to W,
\]

where \(\pi(c)\) resolves a commit identifier \(c\) to one serialized model state. Commit-indexed inference is

\[
\widetilde F(c,G,\omega)=S(\pi(c),G,\omega),
\]

with graph \(G\), execution controls \(\omega\) (including the seed), and evaluator \(S\).

The commit is therefore an explicit argument rather than hidden mutable state. Subject to a fixed software/hardware environment and deterministic operators, this provides:

1. **Referential transparency** — execution is determined by explicit inputs rather than the current training process.
2. **Rollback** — selecting an earlier state means resolving an earlier commit.
3. **Replay** — a recorded commit, graph, seed, and configuration can be executed again.
4. **Auditability** — an inference record can identify the exact model state used.

Bit-identical replay is an empirical property of a controlled runtime, not a universal promise across arbitrary PyTorch versions, hardware, numerical kernels, or nondeterministic operators.

### Projection-aware inference

The inference tuple can include a deterministic projection context \(p\):

\[
\widetilde F(c,G,\omega,p)
=S\!\left(\pi(c),C(P_p(G)),\omega\right).
\]

Here \(P_p\) is a feature lens carrying metadata such as task, assay context, or reference frame. The demo registry includes contexts such as `assay_polarity`, `assay_aromaticity`, `assay_size`, `assay_hydrophobicity`, `assay_charge`, and `assay_topology`.

These projections are deterministic, hand-authored feature transformations. They demonstrate how contextual interpretation can be made explicit and replayable; they are not learned assays or validated biochemical models.

### Probe-induced equivalence

For a fixed suite of graphs, each projection can be mapped to a response vector \(Y(p)\). The demo declares two projections empirically equivalent at tolerance \(\tau\) when

\[
\lVert Y(p_i)-Y(p_j)\rVert_\infty \le \tau.
\]

Clustering under this rule illustrates response-behavior compression. The resulting classes depend on the probe suite and tolerance and are not theorem-level equivalence or molecular validation.

### Experimental 3D state and rigid-transformation evidence

**Not a Contribution under Apache License 2.0.** This isolated research layer
adds no GNN inputs, inference operations, prediction-cache permissions, or
reduction of the existing eight-forward numerical verification.

`molecular_geometry.py` defines a frozen **schema-2 Cartesian wrapper** around
an unchanged schema-1 `MolecularState`. It binds atom-index-aligned binary64
coordinates, explicit angstrom/nanometer units, a conformer **label**, and
immutable source/method/frame/parent provenance. It does not generate or
validate conformers. The original schema, grammar, model preprocessing and
registry remain unchanged; there is no implicit conversion of a 3D state into
a registry-authorized schema-1 state. Unknown fields, specified stereo,
isotopes, nonfinite coordinates and implicit unit conversion fail closed.
Atom identity here means the original ordered constitution index, not an
inferred cross-molecule atom correspondence.

`rigid_geometry.py` supplies typed, active translations and origin-centered
proper rotations, bounded immutable transformation-chain records, independent
replay and a separate geometric-observable transfer API. Rotations use exact
rational coefficients, either supplied directly or derived from a nonzero
integer quaternion; arbitrary floating/trigonometric matrices are not accepted
as approximately orthogonal. Every rotation is checked with exact arithmetic
for `R R^T = I` and `det(R) = +1`; for a square matrix this also gives
`R^T R = I`. Reflections, scale, shear and unsupported transformations fail.
Translations must use the state's unit. Operations act in the declared frame;
they do **not** implicitly move an external receptor, solvent or field.

#### Preservation argument and its numerical boundary

For exact points `x_i` and `f(x) = R x + t`, the atom map is the identity and the
full labeled constitution/context is unchanged. For any pair, in exact arithmetic,

```text
||f(x_i) - f(x_j)||^2
  = (x_i - x_j)^T R^T R (x_i - x_j)
  = ||x_i - x_j||^2.
```

Thus Euclidean distances (nonnegative square roots) are mathematically
preserved. Composition follows by induction. Determinant `+1` restricts the
maps to proper rotations; distance invariance alone would also allow
reflections. This argument is not a chemical, stereochemical or behavioral
validation, nor a formal verification of the Python implementation.

The checker separately propagates exact rational ideal coordinates and replays
the prescribed binary64 operations, independently of the producer. It checks
all recorded values, atom/bond attributes, units, context and provenance,
including signed-zero output representations. It reports exact-coordinate
realization at **each** step. Only when the final stored coordinates equal the
composed ideal coordinates as rationals can an independently verified source
**exact rational pairwise squared-distance table** be transferred to that
stored target. Intermediate numerical errors need not be assumed zero; the
final equality is independently tested. A valid ideal rigid map alone does
not authorize this transfer.

No tolerance is used, and **floating-point distance routines are not an
authorized transferable observable**. Regression tests demonstrate both:

- Translation by `1e20` can collapse distinct stored points, so transfer fails.
- A proper cyclic axis permutation maps `(1e8, 1, 1)` exactly but changes a
  left-associated binary64 squared norm from `1e16` to `1e16 + 2`. The exact
  rational squared norm remains `10000000000000002` in both frames.

General rational rotations commonly round and therefore fail the exact-target
transfer requirement. There are no inferred error bounds, cross-platform
bitwise guarantees, conformational/binding/toxicological equivalences, or
cross-molecule prediction reuse.

#### Persistence, independent checking and selected observable reuse

The checked-in synthetic example can be replayed from the repository root:

```python
from functor_gnn.rigid_geometry import (
    load_verified_chain, exact_squared_distances,
    verify_distances, reuse_exact_distances,
)

proof = load_verified_chain("gnn/transformations/water_rigid.v1.json")
table = exact_squared_distances(proof.source)
checked_table = verify_distances(proof.source, table)  # Independent source recomputation once.
transfer = reuse_exact_distances(proof, checked_table)  # No pairwise recomputation/copy.
assert transfer.observable.values is table.values
assert not transfer.prediction_reuse_authorized
```

Use `PYTHONPATH=gnn` for that example. The returned transfer retains the
original source-bound immutable payload and separately identifies its verified
target and transformation record. It is not a general cache or a result-store
authorization. Conformer IDs are inherited as lineage assertions only.

Records bind the source structure/coordinates, typed operations, every output,
lineage, relation/checker/observable versions and relevant source-code digests.
Loading verifies a bounded SHA-256 envelope; `load_verified_chain` additionally
performs independent replay. Recomputing a checksum does not make a forged
chain valid. Source edits after import require a fresh trusted process, and
old persisted records require recertification after definition changes.
Checksums detect corruption/content changes, **not authenticated authorship**.
Process-local factory-only evidence objects are not a sandbox against malicious
Python code or compromised dependencies. Upstream provenance hashes are
assertions, not verified signatures or physical-coordinate validation.

Limits: 512 atoms, 32 transformations, 8 MiB persisted evidence and bounded
rational inputs. Pairwise source-table creation/checking is quadratic.
Transformation arithmetic has no pair loop, but offline replay also invokes
unchanged schema-1 graph validation, which allocates dense graph tensors; it
must not be advertised as a fully linear pipeline. Repeated transfers perform
live code/version/source-binding checks with no pair loop or tensor forward.
Each different target needs its own independently checked chain.

#### Local cost measurements

Run `PYTHONPATH=gnn python3 -m functor_gnn.geometry_benchmark`.
[`gnn/benchmarks/rigid_geometry.json`](gnn/benchmarks/rigid_geometry.json) records
warm median wall-clock timings (five samples, 100 transfers/sample) on CPython
3.13.3, macOS arm64, PyTorch 2.9.1 (8 intra-op/12 inter-op threads for the
inherited graph validator). Structures are grammar-capped explicit-H alkanes
with **synthetic integer-grid coordinates, not physical conformers**. The
three-step chain is translation, quarter-turn rotation, translation.

| Atoms / pairs | Transform chain | Record creation incl. transforms | Independent chain check | Source table check | Direct target exact table | Repeated transfer |
|---|---:|---:|---:|---:|---:|---:|
| 62 / 1,891 | 0.905 ms | 3.258 ms | 10.610 ms | 11.718 ms | 6.991 ms | 0.115 ms |
| 122 / 7,381 | 1.730 ms | 6.269 ms | 21.688 ms | 44.461 ms | 26.452 ms | 0.108 ms |
| 242 / 29,161 | 3.348 ms | 11.595 ms | 40.690 ms | 172.488 ms | 104.772 ms | 0.109 ms |

Against **the same exact-rational observable**, steady-state transfer was
60.8x / 244.0x / 962.6x cheaper. This is **not** an end-to-end first-use speedup:
including source-table checking, record creation and replay made first use
slower (0.27x / 0.36x / 0.47x direct recomputation speed), even excluding the
shared initial source-table calculation. Conservatively charging those setup
costs, repeated use of the **same certificate** breaks even at 4 / 3 / 3 uses.
This excludes persistence I/O; per-record atomic save was 1.08 / 1.55 / 2.44 ms,
and checksum-checked loading alone was 1.17 / 2.11 / 4.01 ms (replay additional).

Once a source table has been independently checked, each **new** target still
requires construction and replay: relative speeds were 0.50x / 0.94x / 2.00x
versus direct exact recomputation. Ordinary binary64 direct tables took
0.588 / 2.075 / 8.411 ms; these are a different numerical observable and their
reuse is **not authorized**. These local Python/Fraction results do not predict
optimized geometry-engine, GNN or QSAR workload speedups. Both rounded
counterexamples were denied at every benchmark size.

Validation: `python3 -m pytest -q` passed **482 tests in 17.99 s**, preserving
all 365 baseline tests and adding 117 tests for geometry, evidence, adversarial
inputs, invalidation, concurrency and benchmark behavior.

Remaining obligations include validated coordinate-import and reference-frame
semantics, authenticated provenance where required, any separately specified
approximate/numerical observable contracts, implementation-level verification,
and domain-specific physical validation. Establish those contracts before
connecting 3D observables to projection or prediction-reuse policies.

## Prepared steady-state runtime

The project separates the audit-oriented inference path from repeated steady-state execution.

`run_inference(...)` resolves a commit, fixes seeds, prepares a graph, performs inference, creates reproducibility metadata, and appends an audit record. `PreparedFunctorRuntime` moves invariant work out of the repeated forward path:

```python
runtime = PreparedFunctorRuntime.from_commit(store, commit_id)
prepared_graphs = runtime.prepare_graphs(graphs)
batch = runtime.prepare_batch(prepared_graphs)

logits = runtime.forward(batch)
```

Model construction, commit loading, projection application, canonicalization, adjacency normalization, edge-tensor permutation, and batch construction occur before repeated `forward` calls. The underlying message-passing, edge scaling, pooling, and prediction mathematics remain the same.

Use the prepared path for steady-state performance measurement. Use the complete logged path when measuring audit-oriented execution. A benchmark must state which path it measures.

## CLI workflow

The shell scripts are the recommended starting points. The CLI remains useful for focused experiments from `functorgnn/gnn`.

### Generate a dataset

```bash
python3 cli.py generate --dataset synthetic
```

Other repository-supported dataset selectors may include:

```bash
python3 cli.py generate --dataset chemistry
python3 cli.py generate --dataset esol
python3 cli.py generate --dataset bace
```

Availability can depend on the checked-out revision and optional data dependencies. The generated dataset is local and should remain untracked.

### Train and create model commits

```bash
python3 cli.py train --epochs 30 --commit-every 10
python3 cli.py commits
```

Training writes commit metadata and serialized weight states. A commit ID is derived from serialized model state and identifies the corresponding checkpoint within the local commit store.

### Infer and replay

```bash
python3 cli.py infer --graph cycle_00 --seed 42
python3 cli.py equiv-demo --graph cycle_00 --seed 42
python3 cli.py rollback-demo --graph cycle_00 --seed 42
```

To run against an earlier model state:

```bash
python3 cli.py infer --graph cycle_00 --commit <commit-id> --seed 42
```

### Projection and probe demonstrations

```bash
python3 cli.py infer --graph ethanol --projection assay_polarity --seed 42
python3 cli.py projection-demo --graph ethanol --seed 42
python3 cli.py probe-equiv-demo --tau 0.05
```

### Inspect the inference log

```bash
python3 cli.py log --tail 10
```

## Dataset demonstrations

### Synthetic cycle/tree task

The synthetic task classifies cyclic and acyclic graphs. Node features are derived deterministically from graph structure:

\[
f_v=
\left[
\deg(v),
\deg(v)^2,
\frac{1}{\deg(v)},
\mathbf 1_{\{\deg(v)=1\}}
\right].
\]

| Graph type | Label | Structural property |
|---|---:|---|
| Cycle \(C_n\) | 1 | Every node has degree 2 |
| Tree | 0 | A nontrivial finite tree has leaves |

The structural features are permutation-equivariant, but their degree/norm ties do not supply a graph-canonical node order. Use exact labeled-graph comparison for structural equivalence.

### Restricted chemistry task

The chemistry example is intentionally narrow and dependency-light. It uses explicit atom and bond fields rather than providing a production cheminformatics pipeline.

Supported atom types are `C`, `H`, `N`, `O`, `S`, `F`, `Cl`, and `Br`. Supported bond types are `single`, `double`, `triple`, and `aromatic`. Invalid self-bonds, duplicate bonds, unsupported fields, and formal charges outside `{-1, 0, +1}` are rejected.

Each atom is encoded as:

```text
[atom-type one-hot (8), formal-charge one-hot (3), aromatic flag, explicit degree]
```

This produces 13 node features. Bond types use one-hot edge features and deterministic demonstration-scale strengths:

| Bond | Strength |
|---|---:|
| Single | 1.0 |
| Double | 2.0 |
| Triple | 3.0 |
| Aromatic | 1.5 |

The demo does not parse SMILES, infer valence, add implicit hydrogens, generate conformers, model pharmacokinetics, or establish chemical feasibility. No personalized-medicine or human-body-chemistry conclusion should be drawn from its outputs.

### ESOL and BACE

ESOL and BACE entry points provide additional graph-data workflows when their required data and dependencies are available. They should be treated as reproducibility and architecture demonstrations unless a separate, documented validation protocol establishes endpoint quality, split methodology, uncertainty calibration, and domain applicability.

## Inference records

The audit-oriented path appends structured JSONL records under `gnn/logs/`. A record can include:

```json
{
  "run_id": "3fa8c12d",
  "commit_id": "f51e3b0c9a724d88",
  "seed": 42,
  "graph_id": "cycle_00",
  "projection_id": "default",
  "predicted_class": 1,
  "probs": [0.08241, 0.91759],
  "logits": [-1.20341, 1.40221],
  "timestamp": "2025-04-14T10:00:00.000000+00:00"
}
```

Treat numeric values above as schema examples, not benchmark claims.

## Reliability and reproducibility guidance

- Run entry-point scripts from `gnn/`.
- Pin and record dependency versions for published benchmark results.
- Record the Git revision, model commit, dataset identity/hash, seed, configuration, execution mode, hardware, and operating system.
- Keep generated model/data artifacts out of Git; regenerate them through documented workflows.
- Validate clean-clone execution before publishing a release.
- Test canonicalization, commit resolution, rollback, replay, CLI error handling, and generated-artifact exclusions.
- Do not silently compare audit-path timing with prepared-runtime timing.
- Do not claim cross-platform bit identity without testing the exact environments involved.

## Limitations

- This is a proof of architecture, not a production decision system.
- Fraud results require evaluation on representative, properly governed data before operational use.
- Projection contexts are hand-authored deterministic lenses.
- Probe-equivalence classes are empirical and suite-dependent.
- Chemistry examples do not validate mQSAR, molecular activity, personalized medicine, or physiological effects.
- Generated commits are local artifacts unless a separate artifact registry and retention policy are configured.
- CPU execution is supported; runtime and memory requirements depend on the selected dataset and benchmark configuration.

## Legal notice

This session-generated README is designated **“Not a Contribution”** under the Apache License 2.0. Repository licensing and contribution terms should be stated separately in the repository's `LICENSE` and contribution documentation.

