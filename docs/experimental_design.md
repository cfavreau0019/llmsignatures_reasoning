# Experimental design

[Design index](README.md) · [Research questions](research_objectives.md) · [Record definitions](data_architecture.md) · [Source map](literature_review/README.md)

**Proposed protocol.** The numbers labeled *published* come from Chen et al. The dataset counts below are checks on regenerated inputs. This document reports no new model results. Freeze the primary comparisons, exclusions, thresholds, analysis unit and compute budget before examining confirmation outcomes.

## R1. Reproduce one published head-group effect

**Target.** Use Qwen3-8B, facts first, symbolic Boolean prompts, no chain-of-thought generation. Compare the eight highest-ranked fact-retrieval heads ablated together with the unmodified model and with equally sized random sets outside the selected pool. [Table 2](https://arxiv.org/html/2601.04260v2) gives these published reference values.

| Condition | Accuracy on the head-validation cohort | Mean shift in gold-aligned margin |
|---|---:|---:|
| Baseline | 96.6% | 0 by definition |
| Eight fact-retrieval heads | 74.6% | −0.40 |
| Eight random outside heads | 97.1% | +0.01 |

The full behavioral cohort has a different denominator. For the same model and order, Table 5 reports 86.98% clean accuracy and 15,087 of 20,000 pairs correct on both sides. Keep the full-cohort, filtered and intervention-stage predictions separate. Check any discrepancy between text generation and restricted answer scoring.

### Data and sampling

1. Generate both orders from the [pinned release](literature_review/README.md). Verify uniqueness of source IDs per order, cross-order correspondence, gold labels, and exact prompt preservation. Record generator environment and checksums.
2. Run a small behavioral check before full inference. Inspect the actual chat template, thinking flag, special tokens, next-token position and True/False token IDs. Keep parse failures in the denominator. Report accuracy per side and the probability both answers are correct.
3. For replication, apply the upstream dual-correct selection. Save attempted, included and excluded IDs at every stage. Track unequal token lengths and token alignment failures. The resulting population describes successful pairs. Keep errors available for separate analysis.
4. Follow the [Qwen3-8B wrapper](https://github.com/yanqiyao1/Propo-MI/blob/9412b00ca7f6d11763120895f228e3b77affc601/scripts/qwen3_head_analysis.sh#L84-L115). Its initial screen requests 256 examples, refinement and classification request 2,000 each, validation curves use 1,000 and the accuracy comparison uses 500. These budgets can overlap. Report actual counts. Record the actual candidate count too. With 512 requested heads and a pool multiplier of four, the refinement limit can cover all 1,152 heads.
5. Preserve the upstream ranker, role scores, mean replacement, intervention scope and random-set sampling for the reproduction. Record the actual head lists, reference cohort and control draws. Treat assigned roles as hypotheses.

### Readout and comparison

At the answer position, restrict the softmax to the two answer tokens. Let $p_y$ be the resulting probability of the gold token. Define the signed effect for example $i$ and intervention $h$ by

$$
M_i = 2p_{y_i}-1,\qquad
\Delta_{i,h}=M_{i,h}-M_{i,0}.
$$

A negative shift means support for the gold answer fell. For a head set, intervene on all selected heads in the same pass. Summing single-head effects would assume additivity. The primary reproduction statistic is the mean targeted shift minus the mean random-set shift on matching examples. Report the accuracy changes on their own specified cohort, with percentage points clearly labeled.

Use upstream TransformerLens as the numerical reference for comparison with NNsight. Run the same small batch through both paths before scaling. Compare token IDs, positions, unmodified answer logits, replacement tensors and one intervened margin. Record a numerical tolerance based on precision and repeatability before comparing outputs. If parity fails, report the first divergent stage. Do not tune the implementation to hit a published percentage.

Report the estimated contrast, uncertainty, distance from the reference and deviations in protocol. Reproduction of the direction, agreement in magnitude and successful execution are three separate outcomes.

## R2. Confirm individual head effects independently

The [released runner](https://github.com/yanqiyao1/Propo-MI/blob/9412b00ca7f6d11763120895f228e3b77affc601/src/heads_analysis/run_all.py#L78-L151) can pass the same pool to discovery and validation. Its two balanced selectors can return nested prefixes. Validation can also estimate replacement means on its selected inputs. Actual published run IDs are unavailable here. Reproduce that behavior in R1 where applicable, log intersections, and label the following stricter analysis separately.

- **Split before selection.** Keep both sides, prompt orders and exact duplicates together. For generalization beyond symbol names, group also by canonical formula, assignment contrast and proof structure. Report the distinct groups and rule coverage on either side. Hold out entire template families for a claim about novel structures.
- **Protect confirmation data.** Select heads, fit replacement means, choose controls and fix analysis settings using discovery inputs only. If R1 used the entire benchmark to select the candidates, generate fresh disjoint groups or repeat discovery on the restricted split. Merely relabeling previously inspected rows gives no independent test.
- **Freeze a small family.** For example, select eight candidates for one model and order. Test each individually against its own unmodified pass on the same inputs. Report the simultaneous set effect separately. Include layer-matched control heads and randomized sets. Keep the upstream outside-pool control for comparability.
- **Preserve per-example effects.** The upstream [summary export](https://github.com/yanqiyao1/Propo-MI/blob/9412b00ca7f6d11763120895f228e3b77affc601/src/heads_analysis/step1_discover_fast.py#L653-L698) loses the individual shifts. Retain those shifts before aggregation. Variation across random head draws answers a different question from variation across problems.

### Statistical unit and decision rule

The same 2,000 examples can each be evaluated on 1,152 heads. That yields up to 2,304,000 measurements and at most 2,000 distinct input examples. Estimate uncertainty over the problem groups relevant to the claim. Never count conditions, heads, token positions or prompt orders as independent replications of one problem.

For the proposed primary analysis, average within group, give groups equal weight, and resample whole groups with all paired conditions intact. Report 95% bootstrap intervals, the group count and the resampling seed. When the number of groups is small, show per-group effects and leave-one-group-out sensitivity. Where a group-level test is justified, specify its assumptions and apply Holm correction at family-wise 0.05 across the frozen heads. Label wider searches exploratory and report their comparison family and false-discovery control. Test a head-by-rule interaction directly for selectivity.

For planning only, a paired two-sided t-test with 80% power and independent normally distributed differences at $n=2{,}000$ detects a standardized mean shift of about 0.063 for one prespecified head, 0.080 with Bonferroni correction for eight, or 0.110 for 1,152. These assumptions are optimistic for repeated templates. Recalculate power from discovery-side group variance and the smallest effect worth detecting. Binary accuracy needs its own paired analysis of discordant outcomes.

## R3. Test whether a fact matters to the answer

Let $M=\neg\neg A$ and query $M\land G$. Vary A while holding G fixed within each pair.

| Gate | A | M | Gold result | Expected response to flipping A |
|---|---|---|---|---|
| True | False | False | False | Changes |
| True | True | True | True | Changes |
| False | False | False | False | Stays fixed |
| False | True | True | False | Stays fixed |

For OR, the passing gate is False. Counterbalance operator, fact order, symbol identity, answer polarity and edit direction. Keep all four cells of a matched set together. Include label-preserving edits and failures. An answer-flip filter would delete the blocking condition.

**Proposed pilot.** Generate 16 symbol assignments for each combination of three first-step families (identity, idempotence, double negation) and two final operators. Cross each of 96 groups with two gate conditions and two prompt orders. This gives 384 pairs, or 768 model inputs. Reject overlap with reference prompts. All three first steps can reduce to copying. Add nontrivial two-input expressions and an unseen topology before generalizing beyond gating.

Use $s=p(\mathrm{True})-p(\mathrm{False})$ with a fixed token orientation, unlike the gold-aligned R1 margin. For each group and intervention compute

$$
D_h=[s_h(1,\mathrm{pass})-s_h(0,\mathrm{pass})]
    -[s_h(1,\mathrm{block})-s_h(0,\mathrm{block})].
$$

The ideal Boolean oracle gives $D_0=2$ for both operators. The primary intervention effect is $D_h-D_0$, compared with matched controls. Report the four cells so general damage is visible. An upstream head can retrieve a fact in both conditions while downstream components determine its relevance.

## R4. Compare geometry on the same passes

Start with the residual stream at the last input token before the answer, traced through depth. Define the downstream window on discovery data and retain only interventions with enough points to compute the chosen feature. Compare with the current token-pooled depth trajectory and with a fixed-layer token trajectory. Never join head vectors at different layers as though their coordinates were aligned without validating that choice.

- Use mean discrete curvature as the proposed first geometric outcome. Preserve the existing estimator, guards, valid point counts and excluded fraction. A trajectory with fewer than three usable points has no curvature estimate.
- Compute the same four-cell contrast as R3 for the geometric outcome. Report its paired change alongside the behavioral change. Test incremental held-out prediction against length, lexical, answer-only and simple linear representation baselines. Fit all transforms on discovery groups.
- Include no-op patching, matched random heads, a position control and a polarity swap. Measure a downstream representation outside the overwritten tensor. A change at the edited coordinates is mechanically expected.
- If both outcomes move, try restoring a discovery-defined downstream component while retaining the upstream intervention. Compare recovery with matched random directions and unrelated donors. State exactly which representation was restored. A correlation alone cannot establish mediation.

## R5. Separate proof checking from entailment

Keep facts A and D, rule B → C, query C and submitted route A → B → C fixed. Each world supplies one rule in each of the two variable slots below. E has no support. Use open-world semantics.

| World | First rule | Other route | Submitted proof valid? | Is C entailed? |
|---|---|---|---|---|
| Standard | A → B | D → F | Yes | Yes |
| Redundant | A → B | D → C | Yes | Yes |
| Rescued | E → B | D → C | No | Yes |
| Unsupported | E → B | D → F | No | No, unknown |

Ask two separate questions per world. Compare redundant with rescued to vary proof validity while preserving entailment, then rescued with unsupported to vary entailment while holding the submitted proof invalid. Standard versus redundant controls for additional support. An unsupported C is distinct from an entailed negation of C.

Validate the submitted route independently from all-path reachability. Counterbalance rule order, distractors, variable names and answer labels. Inspect the model's baseline performance on the two questions before interpreting any dissociation. Compare intervention effects across questions on matched worlds. A selective claim needs both evidence for the intended change and a prespecified tolerance for a negligible effect on the other judgment. Repeat on held-out graph structures before transferring to language.
