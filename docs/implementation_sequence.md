# Proposed implementation sequence

[Design index](README.md) · [Review prompt](agent_review_prompt.md) · [Architecture](data_architecture.md) · [Experimental design](experimental_design.md)

**The plan is awaiting independent review.** Only the documentation has been drafted. The next agent's first output is a written critique. Stop after the critique and wait for the project owner's explicit authorization to implement a revised plan.

## Before the build

Review the proposal against [the repository baseline](https://github.com/cfavreau0019/llmsignatures_reasoning/tree/f5bba8d9e920ee1faa409706175d98d85703314f) and identify any subsequent code changes. Resolve the following questions in the review.

- Can a small, end-to-end PropLogic-MI comparison be delivered with fewer changes? Which interfaces need a firm definition now?
- Which existing commands, serialized records and imports must stay usable? Is a package rename justified at this point?
- Can the same measurement definition be implemented faithfully in both the reference backend and NNsight?
- Are the splits, controls and proposed statistical units adequate for the claims? What result would change the plan?

The sequence below is a proposal for **after** that decision. Each phase should leave a runnable repository. If a scientific result is negative, report it. If a test is blocked by unavailable hardware or weights, report the missing prerequisite and complete independent CPU checks.

## 1. Align the objective and protect existing behavior

**Depends on** the review and authorization.

- Reconcile the approved changes with the [objectives](research_objectives.md). Update the root README with the scientific question, a map of the reasoning and model packages, a single working entry point and links to these documents. Mark planned features clearly.
- Record the current test results, public imports, configuration examples and results of reading an existing run. Create small deterministic fixtures for a reference chain, an edited pair, a generated-text example and stored geometry.
- Inventory imports in scripts, tests, studies and notebooks before moving any code. Check how installed packages access circuit data.

**Exit check.** A clean checkout can exercise a documented CPU example. The baseline distinguishes pre-existing failures, skipped optional tests and actual regressions.

## 2. Make logical reasoning independently usable

**Depends on** phase 1.

- Expose statements, the circuit registry, bound steps and chains through one discoverable reasoning package. Preserve existing serializers and imports with forwarding modules during migration. Avoid two independent copies of the registry.
- Separate the source-specific EntailmentBank constraints from generic reasoning data. Keep the current chain constructors and perturbations working. Preserve a candidate's submitted order alongside the reference dependencies.
- Add the minimal task, sample and contrast metadata needed for Boolean direct answers. Support independently verified label-changing and label-preserving edits. Keep formal correctness separate from language quality judgments.
- Make one deterministic generator bind a small set of typed Boolean operations to a chain. Leave the LLM-assisted EntailmentBank generator available for language experiments.

**Exit check.** Without loading a model, validate registry uniqueness, round-trip old and new chains, preserve repeated arguments, detect a missing dependency, and distinguish a false value from an invalid step. Existing synthetic and paired-corruption fixtures still work.

## 3. Bring in a small PropLogic-MI fixture

**Depends on** phase 2. This is the first adapter test. Full benchmark work remains in phase 6.

- Read a small deterministic selection from both orders. Cover a one-hop fact edit, an expression replacement, a two-hop blocking gate and an input-sensitive pair. Include the [worked example](data_architecture.md) as a regression case.
- Store original IDs and exact prompts. Recompute both answers and annotate the reference operations. Keep generated derivations out of direct-answer prompts. Establish the contrast and split keys before inference.
- Test malformed records, cross-order mismatch and swapped gold labels. Check upstream reuse terms before committing generated fixtures. Equivalent hand-authored examples can exercise the reader in CI.

**Exit check.** For N aligned source pairs in both orders, obtain N contrast IDs and 4N distinct sample IDs. Source prompt strings round-trip byte for byte. An alternate order never crosses a split.

## 4. Extract a shared transformer execution path

**Depends on** phase 3 for inputs. The interface can be reviewed earlier.

- Extend the current NNsight wrapper with a direct scoring path, a component resolver, token maps and a request for selected activations. Preserve the existing local and NDIF options. Keep credentials out of persisted configuration.
- Implement one mean ablation of one pre-projection head and one aligned donor patch. Separate a donor pass, a recipient baseline and an intervention pass. Log the positions and reference values used.
- Give every pass a distinct storage key. Record scoring method, failure status and the observation site. Run a small baseline and no-op control before requesting large traces.

**Exit check.** A deterministic tensor fixture proves the intended head and positions changed and all others at that intervention site were untouched. A model-backed check verifies baseline/no-op agreement within a recorded tolerance, correct next-token indexing and no mutation on the next clean pass. An unavailable model leaves the model-backed check outstanding.

## 5. Compare three signatures on the same examples

**Depends on** phase 4.

- Keep the existing geometric functions independent of model code. Provide adapters for the historical token and pooled-layer paths plus fixed-token residual depth. Add head-specific trajectories only where the axis and basis are meaningful.
- Persist raw answer scores and per-example intervention differences. Compute one downstream curvature comparison from the same baseline and intervened passes. Test short trajectories, repeated points, guard exclusions and replay from disk.
- Add a small study that displays the exact input, manipulated component, downstream readout and paired effects together. Include a control head and a no-op.

**Exit check.** Recompute the demonstration from saved data without a model. Verify the old trajectory features against the baseline fixtures. Confirm that adding a second geometric feature changes neither sample counts nor accuracy.

**First end-to-end deliverable.** One command or documented notebook produces a linked behavioral, mechanistic and geometric comparison. Record time and storage per example here before scaling up.

## 6. Replicate PropLogic-MI and run an independent check

**Depends on** phase 5 for aligned readouts. CPU generation and validation of the full source files can start after phase 3.

- Validate full generator counts using the [source checklist](literature_review/README.md). Run a small Qwen3-8B facts-first comparison with the upstream implementation. Check tokenization, answer scoring, layer addressing, reference means and individual intervention agreement.
- Estimate compute from the pilot. Reproduce the published eight-head comparison under the reference protocol, then run the disjoint confirmation protocol. Save separate manifests, selected IDs, head lists, per-example effects, exclusions and controls.
- Document which parts of the paper were attempted. Additional model families, orders and figures are follow-ups. A single reproduced table cell is a scoped replication.

**Exit check.** The R1 report distinguishes source values from observed values and explains mismatches. The R2 report verifies split separation, includes uncertainty and distinguishes a group ablation from individual tests. If no confirmation groups remain, report the limitation and generate a fresh test set before claiming confirmation.

## 7. Run the original studies

**Depends on** a validated measurement path and documented findings from phase 6. A null effect can change which components enter the next test.

- Execute R3 and R4 together using the matched gate pilot. Compare copyable and genuinely multi-input first steps. Use independent controls for relevance and answer polarity.
- Extend the generator to R5 with alternative proofs and independent validation of cited routes and global entailment. Evaluate transfer across graph structures, then natural language.
- Publish a study record containing the question, revision, exact configuration, group assignment, exclusions, outcome, limitations and regeneration instructions. Preserve null effects.

**Exit check.** A reviewer can trace a figure to item-level observations and reconstruct its comparison without relying on a chat, hidden notebook state or a model rerun.

## Regression and resource checks

The current repository uses the following commands from its root. Reconfirm them against the checkout before execution. These are for the authorized build, outside the read-only review.

```bash
python -m pytest -q
RT_MODEL_TESTS=1 python -m pytest tests/test_model_hidden_states.py -q
```

The second command is opt-in and can download a model. It checks the existing extraction path. Add targeted coverage for new interventions. Keep large-model studies outside the fast test suite. Save a short report for each change with the tests run, skipped checks, compatibility impact and any decision that affects scientific interpretation.
