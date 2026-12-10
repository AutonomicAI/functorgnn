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

