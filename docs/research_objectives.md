# Research objectives

[Design index](README.md) · [Experiments](experimental_design.md) · [Architecture](data_architecture.md)

## The scientific question

A conclusion can follow from a set of facts even when the proof offered for it contains a mistake. A language model can therefore give the right answer while failing to check the reasoning. **Can we identify which internal computations support these two judgments, and can we explain their effects through the geometry of the model's representations?**

We propose to construct logical problems whose dependencies are known, alter one dependency at a time, and measure how those changes propagate through a transformer. The project connects three observations about each input. What did the model answer? Which components influenced that answer under a specified intervention? How did the representation change at a downstream location?

A separate engineering goal is to make these comparisons repeatable. A researcher should be able to change the rule, proof structure, rendering, model or intervention while preserving the other experimental conditions and their provenance.

## What varies independently

| Object of study | Question | Example |
|---|---|---|
| Expression truth | What is the value under this assignment? | With A false, A AND True is false. |
| Logical equivalence | Do the formulas agree under every assignment? | A AND True is equivalent to A. |
| Step validity | Do the cited premises license this conclusion by the stated rule? | A and A → B license B. B and A → B do not license A. |
| Proof validity | Does the submitted derivation reach its target through justified steps? | A proof citing a missing rule can fail even if another route exists. |
| Entailment | Must the target follow from the whole theory? | D and D → C entail C independently of the submitted proof. |
| Model correctness | Does the prediction match the gold answer to this task? | A model that answers False to the first example is correct. |

A **logical circuit** is an abstract rule or computation used to specify a problem. A **neural circuit** is a proposed collection of model components and interactions that contributes to behavior. A known logical dependency gives us an intervention to try. It does not establish that the model implements the reference algorithm.

## Questions in order of evidence

| Study | Hypothesis | What would weaken it? |
|---|---|---|
| R1 · Replication | On the specified PropLogic-MI condition, ablating the authors' selected fact-retrieval heads reduces correct-answer support more than comparable random sets. | The difference disappears with matched inputs and faithful execution, or is equally large for controls. |
| R2 · Independent confirmation | A subset of the selected heads has reproducible individual effects on fresh problem groups. | The group result persists while individual ranks or effects fail to transfer. Redundancy and selection noise remain possible explanations. |
| R3 · Logical relevance | A fact's influence changes when the last operation makes that fact irrelevant. Some interventions reduce this selectivity. | The apparent effect follows symbol position, answer polarity or general model damage across both conditions. |
| R4 · Geometry | A preselected geometric feature carries information about relevance or proof validity beyond length, answer and a matched representation baseline. | It fails on unseen groups or vanishes under label, length and lexical controls. |
| R5 · Proof verification | Components that support judging a submitted route can be distinguished from those supporting global entailment. | Effects follow a shared answer label, or the model cannot perform both tasks reliably before intervention. |

R1 is the replication target. R2–R5 are extensions. The first original experiment joins R3 and R4. The broader proof-verification claim requires R5. A positive result on a Boolean gate alone cannot support that claim.

## Strength of evidence

1. **Behavior.** Establish that the model answers each task above a relevant shortcut baseline, including label-preserving edits.
2. **Representation.** Show that an activation or geometric feature predicts a condition on unseen problem groups. Compare with a simple probe on the same examples.
3. **Intervention.** Show that a specified perturbation of the model changes a paired outcome relative to controls. Report intervention site, magnitude, direction and uncertainty.
4. **Mechanism.** Test a specific account of information flow. For example, restore an independently identified downstream activation component after upstream ablation and test selective recovery against matched controls. Changing both geometry and behavior through one ablation alone leaves their causal relationship unresolved.

## Scope and deliverables

- Begin with Qwen3-8B, one prompt order and a single published comparison. Preserve both orders in the importer. Expand to additional orders, model families and natural language as explicit transfer tests.
- Preserve the current OpenBookQA and EntailmentBank trajectory workflows. EntailmentBank supplies grounded proof structure for transfer, with uncertainty retained when a symbolic rule assignment depends on unstated knowledge.
- Deliver an inspectable problem generator and adapters, a shared model execution path, item-level measurements, and a report that can be regenerated from saved outputs. Include negative results and failures.
- Defer autonomous experiment selection, a general knowledge graph service, training new models and exhaustive searches over the registry. Each needs a concrete use in a study before it enters the build.

A successful first release lets another researcher trace a reported effect back to a problem, its matched alternatives, the exact model inputs, the manipulated component, the measured representation and the analysis that produced the estimate.
