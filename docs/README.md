# LLM reasoning validation

**Design proposal · awaiting review.** The current package studies hidden-state trajectories. The proposed extension asks when a transformer uses a particular fact, how that use changes its internal representations, and whether the model can distinguish a correct conclusion from a valid proof.

Start with [the independent review prompt](agent_review_prompt.md) if you are reviewing this plan. The first handoff is for written feedback only. Implementation starts after the project owner has reviewed that feedback and authorized the build.

## Reading guide

| Question | Document |
|---|---|
| What would count as a scientific contribution? | [Research objectives](research_objectives.md) |
| Which experiments should we run and what could refute each hypothesis? | [Experimental design](experimental_design.md) |
| How does one logical problem become comparable model measurements? | [Data architecture](data_architecture.md) |
| What do we inherit from earlier work? | [Literature and replication sources](literature_review/README.md) |
| What changes first and how do we check it? | [Implementation sequence](implementation_sequence.md) |

The first useful demonstration is small. Trace one unchanged Boolean prompt twice, intervening on a single head in one pass. Recover the behavioral change and a downstream geometric change from the same paired records. A working demonstration establishes measurement capability. Scientific conclusions require the separate tests in the experimental design.

## Where the current work lives

| Resource | Starting point |
|---|---|
| Installation, existing commands and current feature definitions | [Repository README](../README.md) and [trajectory study](../studies/hidden_state_trajectories/README.md) |
| Logical patterns and reasoning chains | [Circuit registry](logical_circuits.jsonl), [Step and ReasoningChain](../src/reasoning_trajectories/reasoning/chain.py) |
| Dataset choices and experimental contrasts | [Existing survey](logic_reasoning_datasetoverview.md) |
| EntailmentBank ingestion and generation | [Schema guide](entailmentbank_schema.md), [schemas](schemas/), [synthetic generator](synthetic_entailmentbank.md), [generation experiments](synthetic_entailmentbank_experiments.md) |
| Model execution | [NNsight wrapper](../src/reasoning_trajectories/extraction/model.py), [NDIF model notes](ndif_models.md) |

The source links describe the [review baseline](https://github.com/cfavreau0019/llmsignatures_reasoning/tree/f5bba8d9e920ee1faa409706175d98d85703314f). Proposed module names, record layouts and studies are design choices open to revision. Existing commands remain documented in the repository README.
