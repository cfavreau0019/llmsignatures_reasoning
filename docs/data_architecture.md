# Data architecture

[Design index](README.md) · [Experiments](experimental_design.md) · [Build sequence](implementation_sequence.md)

**Proposed design.** Separate the logical problem from a particular presentation, and both from what the model did. One problem can produce multiple prompts. One prompt can produce many forward passes. One pass can support several analyses.

## Package boundaries

Use a single proposed import root, `llmsignatures`. Keep the existing import paths usable during migration. The names below describe responsibilities. Introduce a module when a consumer needs it.

| Proposed location | Responsibility | Existing material to reuse |
|---|---|---|
| `src/llmsignatures/reasoning/` | Statements, circuit definitions, bound steps, chains, generators, validation and logical edits. Runs on CPU without a model. | [Step and ReasoningChain](../src/reasoning_trajectories/reasoning/chain.py), [registry](logical_circuits.jsonl), [proof skeletons](../scripts/synthetic_entailmentbank.py) |
| `datasets/` under that root | Readers, source-specific metadata and faithful prompt renderings. | [Loaders](../src/reasoning_trajectories/datasets/), [typed schemas](../src/reasoning_trajectories/schemas/) |
| `transformers/` | Model addressing, token alignment, trace requests, interventions and outputs. Keep NNsight behind a backend interface. | [Model wrapper](../src/reasoning_trajectories/extraction/model.py), [layer conventions](../src/reasoning_trajectories/extraction/layers.py) |
| `signatures/{behavioral,mechanistic,geometric}/` | Pure measurements over observations, including comparisons across passes. | [Geometry](../src/reasoning_trajectories/trajectories/geometry.py) and [summaries](../src/reasoning_trajectories/trajectories/features.py) |
| `experiments/`, `statistics/`, `storage/` | Run orchestration, paired analysis and durable artifacts. | [Pipeline](../src/reasoning_trajectories/pipeline.py) and [RunStore](../src/reasoning_trajectories/storage.py) |
| `studies/` at repository root | Study-specific configurations, hypotheses, analysis and reports. | [Existing trajectory study](../studies/hidden_state_trajectories/) |

Use fully qualified package imports to avoid shadowing Hugging Face `transformers` or Python's `statistics`. Keep the logical registry accessible as versioned data, with a single authoritative copy. If it moves out of `docs/`, test installed-package access and update links in the same change.

## 1. Reasoning records

These are logical record types. They can be embedded typed objects or rows in files. No database service is required. Preserve the source record or a verifiable pointer to it.

| Record and grain | Minimum information and constraints |
|---|---|
| `GenerationRun` · one import or generation | Source revision, dataset version, configuration, seed, generation or solver method, validation summary and artifact digest. |
| `Statement` · one scoped proposition, definition or expression | Stable ID, context, text and optional typed expression tree. Bind entity names within a scope. A statement can serve as an output in one step and an input in another. |
| `LogicalCircuit` · one versioned pattern | ID, kind, symbolic input and output slots, guards, arity, semantics and verification status. Distinguish inference, rewrite and Boolean evaluation. Retain existing invalid patterns for controlled contrasts. |
| `Step` · one grounded operation | Step ID, optional circuit reference, ordered slot bindings to statements, output ID, cited rule and validation status. Multiple inputs can be jointly required. Preserve repeated arguments such as A OR A. |
| `ReasoningChain` · one reference computation or candidate derivation | ID, ordered steps, dependencies, initial givens, target, source and role. A theory can have several proofs. Keep candidate presentation order separate from dependency order. |
| `Task` · one question and scoring convention | Task kind, logic semantics, allowed outputs, scoring location, prompt protocol and label mapping. Support expression evaluation first. Add equivalence, entailment, step checking, proof checking and conclusion generation as needed. |
| `Perturbation` · one controlled edit | Parent, target field or node, operation, before/after values, intended contrast and verified effects. A presentation edit can leave all logical labels unchanged. |
| `ContrastGroup` · one matched family | Group ID, shared problem or template, factors, pairing keys and split group. Related variants stay together. A split group can span multiple contrast groups. |
| `Sample` · one rendered task instance | Unique sample ID, generation, source and pair IDs, condition, assignment, question, exact prompt, order, expected output, applicable gold labels and reference or submitted chain IDs. |

**Keep truth, proof status and prediction separate.** Compute expression truth under an assignment. Validate cited steps against the permitted rules. Determine global entailment from the whole consistent theory. Store the expected answer for the particular task. A prediction belongs to a model pass. Leave inapplicable fields empty and record why a requested validation failed. Under open-world semantics, absence of a proof alone does not establish falsity.

For verified reference chains, reject unbound symbols, dangling dependencies, cycles and inconsistent output bindings. For deliberately faulty submissions preserve the defect with a typed validation result. Never silently repair a shuffled candidate by topologically sorting it. If a source supplies only text, retain it with unknown structure.

## 2. PropLogic-MI adapter

Read the two [upstream generator outputs](literature_review/README.md) as two orders of the same problems. Expand each source row into a clean and an edited sample. The reference computation is derived annotation. Never append its evaluated answers to the model input.

| Source fields | Local interpretation |
|---|---|
| `id`, `prompt_order`, side | Namespace the source ID by dataset version. Use the same contrast ID for both orders and both sides. Add order and side to the sample ID. |
| `rule`, `category`, `formal_definition` | Keep the source label and version. Attach a verified operation tree and optional registry links with a mapping rationale. |
| `facts`, `corrupted_facts` | Bind each variant's scoped symbols to truth values. Recompute derived values after every edit. |
| `intermediate_var`, `intermediate_expr_symbolic` | Optional intermediate definition and step. Preserve the expression tree even when a whole formula is represented by one source step. |
| `expr_symbolic`, `corrupted_expr_symbolic` | Final query on each side. Preserve expression replacements separately from fact changes. |
| `clean_prompt_symbolic`, `corrupted_prompt_symbolic` | Exact source prompts. Store the chat-rendered text and input IDs used by each backend separately. |
| `label`, `label_corrupted`, `meta.corruption` | Boolean gold values plus edit provenance. Re-evaluate independently, record mismatches and quarantine failures. |

**Example.** The seed-42 pair `double_negation_two_u95` binds Q and R to True. It defines V as `not not Q` and queries `V and R`. The edited side changes Q to False. The reference trace becomes V = False, then result = False. Both computations are well formed.

| Reference step | Inputs | Output | Operation |
|---|---|---|---|
| 1 | `sent1` for Q | `int1` for V | Apply NOT twice |
| 2 | `int1` and `sent2` for R | `hypothesis` for the query value | Evaluate AND |

The table uses the legacy serializer’s statement IDs. A generic record should retain stable step IDs in addition to statement IDs. Store depth in declared source steps separately from primitive operator depth. Distinguish a dependency present in the expression tree from one that can affect the outcome under this assignment.

**Registry pitfalls.** Local `PROP.IDENTITY` derives P from P. The upstream identity family evaluates P AND True or P OR False. Likewise a source row labeled commutative can ask only for P AND Q. It supplies no evidence that the model performed `REWRITE.AND_COMMUTE`. Use a namespaced source pattern and explicit mappings. Never infer a proof operation from a matching name.

The [current example validator](../src/reasoning_trajectories/schemas/common.py) expects a `Reasoning:` suffix. The [answer parser](../src/reasoning_trajectories/reasoning/generate.py) and [paired corruption schema](../src/reasoning_trajectories/schemas/paired_corruption.py) also encode task-specific conventions. Preserve them for legacy tasks. A direct Boolean sample needs its own protocol, including the option of no completion. Use prompt positions for this case. An empty completion must not silently become a one-token trajectory.

## 3. Transformer records

| Record | Identity and contents |
|---|---|
| `Run` and `Model` | Run ID, study, code revision, model and tokenizer revisions, backend, dtype, device, seed, sanitized configuration, sampling and split manifests. |
| `Component` | Model, architecture, zero-based block, site, optional query-head index, tensor axes, hook path and convention. Distinguish pre-projection head output from the mixed attention output. |
| `TokenMap` | Sample, tokenizer, rendered input, token IDs, role spans, special tokens, answer position, source offsets and alignment status. A role may cover multiple tokens or occurrences. |
| `Intervention` | ID, method, one or more component sites, position scope, reference values or donor pass, alignment, and control type. A simultaneous head set is one intervention. |
| `ForwardPass` | Unique pass ID, run, sample, token map, intervention or baseline, reference baseline pass, repeat and status. Distinguish an edited input from an intervention on the model. |
| `Activation` | Pass, observation site, position selection, axis order, shape, dtype, reduction, array reference and checksum. |
| `ModelOutput` | Pass, scoring protocol, raw emission or token logits, parsed answer, parse status and scoring result. Preserve both when decoding and restricted logits are compared. |
| `Measurement` | Pass or explicit pair of passes, readout location, trajectory definition if applicable, metric name and version, value, units, validity and exclusion reason. |

**Indexing.** The current trajectory point 0 is the embedding output. Zero-based transformer block `b` writes residual point `b + 1` under the existing block-output convention. In a 36-block model, block 35 writes point 36. Record whether a residual is observed before or after the block and before or after normalization. Verify the convention against known inputs before comparing two backends.

**Site identity.** One possible pass pair, with illustrative IDs only, is shown below. A comma-separated sequence of residual points denotes the ordered trajectory axis.

| Pass | Sample | Manipulation | Observation | Metric |
|---|---|---|---|---|
| P0 | S1 | Baseline | Answer position | Gold-aligned probability margin |
| P1 | S1 | Mean ablate block 19, head 12 | Answer position | Same margin |
| P0 | S1 | Baseline | Residual points 24, 25, 26 at one token | Curvature |
| P1 | S1 | Mean ablate block 19, head 12 | Same points and token | Curvature |

Link P1 to P0. Compute changes between compatible measurements. A curvature measurement has its own site even when the intervention targets an attention head. Require the same input, model revision, scoring protocol and readout definition for a baseline comparison. A clean-to-edited patch additionally records its donor, distinct from the recipient's baseline.

## 4. Persistence and comparison

- Preserve the current `chains.jsonl`, `features.parquet` and NPZ reader. The current [writer](../src/reasoning_trajectories/storage.py) uses the example ID for array filenames. Give new runs an explicit schema version and key new arrays by pass and observation to prevent overwrites.
- Keep small metadata and item-level outcomes queryable. Store requested arrays separately. Estimate bytes before execution from the requested shapes, dtype and passes. Use the same signed convention for every intervention effect within a study.
- Choose the trajectory axis and pooling rule before extraction. Retain selected position vectors when head or token resolution matters. Layer means cannot reconstruct them. Keep token-pooled trajectories available for the historical baseline.
- Count samples by unique sample ID, passes by pass ID and independent groups by the declared split key. One sample can yield many features. A replay should load stored observations, recompute a feature and reproduce its comparison without calling the model.
- Record skipped or failed passes explicitly. Reject duplicate IDs, missing baselines, incompatible axis definitions and cross-split fitted references in confirmation runs. Keep credentials and model weights outside run artifacts.
