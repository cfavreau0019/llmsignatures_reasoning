# Literature and replication sources

[Design index](../README.md) · [Experimental protocol](../experimental_design.md) · [Broader dataset survey](../logic_reasoning_datasetoverview.md)

This page connects each proposed experiment to the source that informs it. The existing survey remains the longer comparison of datasets and generators.

## What earlier work establishes

| Source | What to reuse | What remains to test here |
|---|---|---|
| Chen, Yan, Wang and Pan, [Towards a Mechanistic Understanding of Propositional Logical Reasoning in Large Language Models](https://aclanthology.org/2026.emnlp-main.1260/), EMNLP 2026. [Accepted manuscript](https://arxiv.org/html/2601.04260v2) | PropLogic-MI, direct Boolean predictions, staged processing, token patching and head roles. Use Table 2 and Appendices A, B, C and F. | Whether individual effects survive independent selection and whether a retrieved fact affects the answer selectively. |
| Marín, *The Geometry of Validity*, July 2026 manuscript, [project notes in §6.6](../logic_reasoning_datasetoverview.md) and [current implementation](../../studies/hidden_state_trajectories/README.md) | Full-width geometric estimators on token and depth trajectories, length controls and a linear probe comparison. | Whether localized geometry adds information under controlled logical changes and causal interventions. |
| Zhang and Nanda, [Towards Best Practices of Activation Patching in Language Models](https://arxiv.org/abs/2309.16042) | Sensitivity of localization to corruption and readout choices. | Report one primary metric and check whether conclusions depend on the intervention baseline or score. |
| Sun et al., [An Enigma of Artificial Reason](https://arxiv.org/abs/2606.01462) | Evaluating flawed mathematical solutions with correct answers, including interventions on answer representations. | Independently manipulate the availability of another proof while keeping the proposed route fixed. |
| Dalvi et al., [Explaining Answers with Entailment Trees](https://aclanthology.org/2021.emnlp-main.585/) | Natural-language premises, intermediate claims and proof structure. | Assess transfer after explicit symbolic checks. Audit any assumed formal rule correspondence. |

### Where to look in the released code

The [pinned PropLogic-MI repository](https://github.com/yanqiyao1/Propo-MI/tree/9412b00ca7f6d11763120895f228e3b77affc601) is the reference implementation for R1. Record any deviations from this revision. The local experimenter can use [NNsight for activation patching](https://nnsight.net/tutorials/tutorials/causal_mediation_analysis/activation_patching/) once the hook semantics have been compared with the reference.

| Concern | Source | Check |
|---|---|---|
| Data generation | [Shell recipe](https://github.com/yanqiyao1/Propo-MI/blob/9412b00ca7f6d11763120895f228e3b77affc601/scripts/dataset_create.sh), [generator](https://github.com/yanqiyao1/Propo-MI/blob/9412b00ca7f6d11763120895f228e3b77affc601/src/data/generate_dataset.py), [templates](https://github.com/yanqiyao1/Propo-MI/blob/9412b00ca7f6d11763120895f228e3b77affc601/src/data/template_rules.py) | One-hop fallback can change the expression. Two-hop generation binds an intermediate and a gate. |
| Behavioral answers | [Inference](https://github.com/yanqiyao1/Propo-MI/blob/9412b00ca7f6d11763120895f228e3b77affc601/src/eval/inference.py), [head readout](https://github.com/yanqiyao1/Propo-MI/blob/9412b00ca7f6d11763120895f228e3b77affc601/src/heads_analysis/common.py#L82-L122) | Generated-token parsing and probability restricted to two answer tokens can disagree. |
| Selection | [Runner](https://github.com/yanqiyao1/Propo-MI/blob/9412b00ca7f6d11763120895f228e3b77affc601/src/heads_analysis/run_all.py#L78-L151), [discovery selector](https://github.com/yanqiyao1/Propo-MI/blob/9412b00ca7f6d11763120895f228e3b77affc601/src/eval/io_utils.py#L27-L61), [validation selector](https://github.com/yanqiyao1/Propo-MI/blob/9412b00ca7f6d11763120895f228e3b77affc601/src/heads_analysis/step3_validate_fast.py#L159-L191) | Inspect actual IDs. Same ordered input and balanced sampling can produce nested subsets. |
| Role labeling | [Discovery and classification](https://github.com/yanqiyao1/Propo-MI/blob/9412b00ca7f6d11763120895f228e3b77affc601/src/heads_analysis/step1_discover_fast.py) | Head rankings come from mean ablation effects. Six attention statistics feed a rule-based classifier. |
| Validation | [Sample selection and replacement means](https://github.com/yanqiyao1/Propo-MI/blob/9412b00ca7f6d11763120895f228e3b77affc601/src/heads_analysis/step3_validate_fast.py#L797-L876), [aggregation](https://github.com/yanqiyao1/Propo-MI/blob/9412b00ca7f6d11763120895f228e3b77affc601/src/heads_analysis/step3_validate_fast.py#L633-L667) | Distinguish variation across sampled head sets from uncertainty across problems. |

## Input checks for the pinned generator

Run the following in a fresh checkout of **the upstream repository** after installing its generator dependencies. These commands generate data only. Keep outputs outside version control.

```bash
git checkout 9412b00ca7f6d11763120895f228e3b77affc601
bash scripts/dataset_create.sh
```

The script writes `dataset/proplogic_mi.jsonl` and `dataset/proplogic_mi_expr_first.jsonl`. The following checks use seed 42 before filtering on any model. They provide regression expectations for this generator revision.

| Check | Expected count |
|---|---:|
| Paired rows per order, sharing IDs between orders | 20,000 |
| One-hop / two-hop rows | 9,523 / 10,477 |
| Changed assignment / replacement expression | 19,808 / 192 |
| Total prompt presentations over both sides and orders | 80,000 |

### Independent diagnostic of logical dependence

For each side of a two-hop row, call the intermediate result M. Hold the gate fixed and evaluate the **final** query once with M true and once with M false. When both answers agree, the gate alone suffices. Otherwise enumerate assignments of the first expression to decide whether it is constant. Apply these tests in that order.

| Mutually exclusive category | Clean | Edited |
|---|---:|---:|
| Gate alone suffices | 5,349 | 3,246 |
| Gate passes a constant intermediate | 2,587 | 2,675 |
| Gate passes an input-sensitive intermediate | 2,541 | 4,556 |

The counts are from a local audit of the generated records. Both sides are input-sensitive in 1,882 pairs, all from identity, idempotence or double negation. This is a property of the tasks. Determining which shortcut, if any, a model uses requires intervention.

**Structural diversity check.** Use one order. Traverse the intermediate expression if present, the clean query and the edited query in that order. Replace scoped variable names consistently with consecutive identifiers on first occurrence. Preserve operator order, repeated arguments, parentheses and literals. Key on the source family plus these three normalized expression strings. The reference audit finds 28 such patterns. Append the clean and edited values for each free variable in the same canonical order to obtain 120 configurations. These counts depend on the specified normalization. Neither is automatically an effective sample size.

When adding a source, document the task, source revision, unit of analysis, what is directly observed, which claims are interpretations and the smallest experiment that could challenge the proposed interpretation.
