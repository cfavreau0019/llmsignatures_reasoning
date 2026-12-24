# Independent review prompt

Copy the text below into the reviewing agent's first message.

---

Review the proposed expansion of [cfavreau0019/llmsignatures_reasoning](https://github.com/cfavreau0019/llmsignatures_reasoning). The proposal is on branch `docs-reasoning-experiments` under [docs/](https://github.com/cfavreau0019/llmsignatures_reasoning/tree/docs-reasoning-experiments/docs). The code baseline is `f5bba8d9e920ee1faa409706175d98d85703314f`. Check for later changes to `main` and identify the revisions you actually inspect.

**Your only task in this turn is to evaluate the plan and give me feedback.** Work read-only. Do not edit files, switch branches in my working tree, install dependencies, run builds or model jobs, create commits, open pull requests or begin implementation. Use repository views or read-only inspection. Treat the documents as proposals you may challenge. If access is incomplete, say precisely what is unverified.

I want a reproducible experimenter that connects formal reasoning problems to behavioral, mechanistic and geometric measurements. The first target is a focused PropLogic-MI replication. The research question is whether the components that use logically relevant evidence also produce measurable geometric changes, and eventually whether a model distinguishes proof validity from conclusion entailment.

Inside `docs/`, read `README.md`, `research_objectives.md`, `experimental_design.md`, `data_architecture.md`, `implementation_sequence.md` and `literature_review/README.md`. Compare the proposal to the actual code, existing docs, registry, configs, tests, studies and the pinned PropLogic-MI implementation. Trace a real two-hop sample through the proposed flow and identify the first point at which the current implementation would fail or change its meaning.

Please evaluate the following.

1. Which design decisions should we keep, simplify, defer or replace? Challenge the package rename, abstractions and sequence. Identify the smallest end-to-end comparison worth building.
2. Can the schema represent expression truth, inference validity, proof validity, global entailment and model correctness independently? Look for missing bindings, leaked answers, faulty perturbation assumptions and loss of source fidelity.
3. Can NNsight and the upstream implementation be compared reliably? Check model inputs, layer conventions, head addressing, intervention and observation sites, fitted means, token alignment, pooling, storage and replay.
4. Does the design separate reproduction from confirmation? Audit selection overlap, repeated templates, study units, contribution of individual heads versus sets, multiple testing, controls, power assumptions and claims about geometric mediation.
5. What would break for existing users? Identify migration risks and tests for scripts, notebooks, saved runs, configs and public imports. Estimate the main compute and storage drivers. Call out assumptions that need a measured pilot.

Return a concise review in this order.

- **Verdict** — proceed, revise first or redesign, with your three strongest reasons.
- **Prioritized findings** — for each blocker, major issue or minor issue, cite a file and line range or stable link, explain the failure and propose a concrete fix and acceptance test. Separate verified facts from inferences.
- **Worked example** — show what the model sees, what remains reference-only, what is changed and what is measured.
- **Revised sequence** — give dependencies, deliverables, regression checks and the earliest useful experiment. Explain what you would remove from the original plan.
- **Decisions for me** — ask only questions that materially change the work. Recommend a default for each.

End after the written review. Wait for my explicit approval of the revised plan before making any changes, even if your verdict is to proceed.
