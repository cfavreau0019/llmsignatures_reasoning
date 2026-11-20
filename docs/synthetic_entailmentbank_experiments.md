# Synthetic EntailmentBank chains: objective, attempts and results

A running log of the attempt to create new EntailmentBank-style entailment trees with NVIDIA Data Designer:
what we are trying to achieve, what has been tried, how results are judged, and what each attempt produced.
How to run the pipeline is in [`synthetic_entailmentbank.md`](synthetic_entailmentbank.md); the real data's
format is in [`entailmentbank_schema.md`](entailmentbank_schema.md).

Last updated 2026-11-20. Every number below comes from a run of the tooling in `scripts/`, except where marked
*user-reported*. Statements marked **hypothesis** are untested.

## 1. Objective

Produce additional, **valid multi-step entailment trees** in the raw EntailmentBank v3 format (task_1, task_2 and
task_3), generated with NVIDIA Data Designer (the `data-designer` package, version 1.0.1) and an OpenAI model,
so that they load through the repo's `EntailmentBank` class and become `Example`, `Step` and `ReasoningChain`
objects exactly like the real data.

What makes a sample usable:

* **Well-formed.** The proof graph is a valid derivation (every leaf and intermediate id used correctly, every
  encoding of the proof consistent). This is guaranteed by construction and re-checked.
* **Logically valid.** Each step's conclusion must actually follow from its premises taken together, every premise
  must be needed, and each step must add something new. Nothing guarantees this by construction; it is the hard part.
* **True and answerable.** The facts are true grade-school science, and the hypothesis states the correct answer
  to the question.
* **Deeper than the real data.** The sampler is skewed toward proofs of 3+ steps (real data: about 50 % have
  3 or more; the sampler weights give about 88 %), because the repo's `PairedCorruption` is used with a minimum
  of 3 steps per chain, so deeper valid chains give more usable pairs.
* **Kept separate.** Synthetic records use `SYN_` ids and live in their own directory; they are never mixed into
  the real train/dev/test splits.

## 2. Pipeline common to both attempts

1. **Sampled axes:** domain, topic, question style and the number of proof steps `n_steps` (1-12).
2. **Skeleton:** a custom column samples the proof *graph* (linear or branched, fan-in, an occasional shared
   leaf). The shape is sampled, not prompted, because LLMs are poor at hitting a target shape.
3. **Sentences:** an LLM writes the question, answer, hypothesis, leaf facts and intermediate conclusions for that
   exact skeleton, as structured output.
4. **Assembly:** deterministic code builds the raw task_1 record from the skeleton and the sentences and checks
   the structural invariants.
5. **Judge:** a model scores the result on four criteria (section 3). Scores are stored as columns and filtered
   at export.

Models configured in `.env` when this was written: writer `gpt-6-luna` (`OPENAI_MODEL`), judge `gpt-6-sol`
(`OPENAI_JUDGE_MODEL`). `OPENAI_REVISE_MODEL` was not set, so the revision step used the writer model.
(The `.env` setting is what the config reads now; the 50-record run is assumed to have used it.)

## 3. Criteria used to judge results

**Structure (automatic, `structure_valid`).** The record is rebuilt from the skeleton and the LLM's sentences and
checked by `build_record` and `check_task1_record`: leaf and intermediate ids match the skeleton exactly,
question, answer and hypothesis are non-empty, no sentence is reused for two ids, and every encoding (`proof`,
`lisp_proof`, `polish_proof`, `full_text_proof`) regenerates identically from the proof structure. A failure
here is never exported.

**LLM judge (1-5 on each of four scores, `judge` / `judge_first`).** The judge sees the domain, question, answer,
hypothesis and the proof written out step by step. It does not see the reviser's notes.

| Score | What it asks | 5 means | 3 means | 1 means |
|---|---|---|---|---|
| `step_validity` | For every step, do the premises together entail the conclusion, using only what they state plus common sense? | every step follows strictly | one step needs a clearly unstated assumption | the chain is mostly non-sequiturs |
| `factual_correctness` | Are all facts and conclusions true as grade-school science? | excellent | borderline | wrong |
| `answer_consistency` | Does the hypothesis faithfully state the question's answer, and is that answer correct? | excellent | borderline | wrong |
| `non_triviality` | Is every premise needed, and does each conclusion say something new rather than restating a premise or the hypothesis? | every premise needed, every step adds content | some premises or steps are redundant | mostly restatement |

(4 is "good" or "one slight looseness"; 2 is "several steps do not follow" or "many are redundant". The exact
wording is `_scores()` in [`synthetic_entailmentbank.py`](../scripts/synthetic_entailmentbank.py).)

**Pass rule.** A sample **passes** if it is structurally valid **and every one of the four scores is at least 4**
(`--min-judge-score`, default 4). The pass rate is the headline metric. Derived comparisons: how many samples a
revision *fixed* (fail then pass) or *broke* (pass then fail), the mean of each score, which scores fall below 4
in the failed rows, and the pass rate by number of steps, domain and question style.

## 4. Attempts

### Attempt 1: generate the whole tree in one go from a reasoning skeleton

One LLM call writes every sentence for the sampled skeleton (hypothesis first, then leaves, then intermediates),
under a system prompt that asks for textbook-style true facts, steps that follow from their premises taken
together, and no redundant premises.

Results:

* Two 10-record previews passed 7/10 and 2/10, so 9/20 (45 %) overall.
* A 50-record run was *user-reported* at about 35 %; its output was not kept here.
* The first-attempt column of the 50-record run below, judged by the same judge: **16/50 (32 %)**.
* Failures are dominated by `step_validity` (leaps and modality jumps, for example "can" turning into "does") and
  `non_triviality`; see the table in section 5.2.

### Attempt 2: add a revision step

A second LLM call (column `revision`) reads the first attempt and reviews it step by step: does each conclusion
follow, is every premise needed, does each step add a deduction; it looks for unstated assumptions,
overgeneralisations, redundant premises and unsupported comparative claims, and revises the premises,
intermediate conclusions and hypothesis. **The graph topology, all node ids and all dependencies are fixed.**
The question should be kept where possible but *may be changed* to correct an unsupported final conclusion.
The output uses the original schema plus two fields: `coherent` (an explicit "cannot be made coherent" signal)
and `revision_notes`. The final record is built from the revision; `revision_status` records what happened. With
`--judge both` the judge scores both the first attempt (`judge_first`) and the revised proof (`judge`). The
prompt is `REVISE_PROMPT` in the generator.

Results: section 5.

## 5. Results of the 50-record run with `--judge both`

Output file `artifacts/synthetic_entailmentbank_preview_50.parquet` (saved 2026-11-20 10:43, in the main
checkout's `artifacts/`, gitignored). Summary produced by
`scripts/inspect_synthetic_entailmentbank.py summary <file>`; the pasted output is reproduced in the appendix and
I re-ran it on the file to confirm it matches. Per-pass breakdowns marked † are not in the pasted output and come
from re-running `summary --pass first` and from comparing the stored trees.

### 5.1 Headline

| | First attempt | Revised |
|---|---|---|
| Passed (structure OK and all scores >= 4) | **16 / 50 (32 %)** | **25 / 50 (50 %)** |
| 95 % interval (Wilson) | 21-46 % | 37-63 % |
| Revision status | n/a | 50 / 50 `revised`, 0 incoherent, 0 invalid |

Row by row: 12 fixed (fail then pass), 3 broken (pass then fail), 13 passed both, 22 failed both (12 + 3 + 13 +
22 = 50). An exact two-sided sign test on the 15 rows that changed outcome gives p of about 0.035. The two
intervals overlap, the judge is noisy, and this is one run, so treat the gain as probable and its size as uncertain.

### 5.2 Scores

Mean scores (all 50 rows judged on both passes):

| Score | First | Revised | Change |
|---|---|---|---|
| `step_validity` | 3.52 | 4.16 | +0.64 |
| `factual_correctness` | 4.66 | 4.78 | +0.12 |
| `answer_consistency` | 4.96 | 5.00 | +0.04 |
| `non_triviality` | 3.74 | 3.76 | +0.02 |

Rows scoring below 4 on each criterion (of 50 rows; a row can appear under several):

| Score | First † | Revised |
|---|---|---|
| `step_validity` | 25 | 12 |
| `factual_correctness` | 3 | 2 |
| `answer_consistency` | 0 | 0 |
| `non_triviality` | 25 | 21 |

Of the 25 revised rows that still fail, 21 (84 %) fail on `non_triviality` and 12 (48 %) on `step_validity`
(percentages from the pasted summary). Revised score distributions (count per score):

| Score | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| `step_validity` | 0 | 3 | 9 | 15 | 23 |
| `factual_correctness` | 0 | 0 | 2 | 7 | 41 |
| `answer_consistency` | 0 | 0 | 0 | 0 | 50 |
| `non_triviality` | 0 | 9 | 12 | 11 | 18 |

First-attempt distributions †: `step_validity` 9 / 16 / 15 / 10 at scores 2 / 3 / 4 / 5;
`non_triviality` 8 / 17 / 5 / 20; `factual_correctness` 3 at score 3, 11 at 4, 36 at 5;
`answer_consistency` 2 at 4, 48 at 5.

### 5.3 By number of steps

| Steps | Rows | Passed, first † | Passed, revised |
|---|---|---|---|
| 1 | 1 | 1 | 1 |
| 2 | 9 | 6 | 6 |
| 3 | 8 | 2 | 7 |
| 4 | 7 | 4 | 5 |
| 5 | 8 | 2 | 5 |
| 6 | 5 | 1 | 0 |
| 7 | 5 | 0 | 1 |
| 8 | 2 | 0 | 0 |
| 9 | 3 | 0 | 0 |
| 11 | 2 | 0 | 0 |
| **<= 5 steps** | **33** | **15 (45 %)** | **24 (73 %)** |
| **>= 6 steps** | **17** | **1 (6 %)** | **1 (6 %)** |

The revision helped proofs of up to 5 steps (45 % to 73 %) and did nothing for proofs of 6 or more (1 of 17
before and after). Of the 25 revised passes, 24 have 5 steps or fewer and 18 (72 %) have 3 or more, against a
sampler target of about 88 % at 3 or more, so filtering on the judge pulls the kept set toward shallower proofs.

### 5.4 By domain and question style (revised pass)

| Domain | Passed | | Question style | Passed |
|---|---|---|---|---|
| physical science | 8 / 16 | | which is an example of ... | 5 / 8 |
| life science | 5 / 10 | | which of the following best describes ... | 5 / 9 |
| space science | 5 / 9 | | what is the purpose or function of ... | 4 / 7 |
| earth science | 4 / 8 | | which tool, material or object is best ... | 4 / 8 |
| environment and human impact | 2 / 3 | | predict the outcome of a described situation | 3 / 5 |
| human body and health | 1 / 2 | | what happens when ... (cause and effect) | 2 / 6 |
| scientific method and measurement | 0 / 2 | | why does ... / what causes ... | 2 / 7 |

Domains cluster near 50 %. The weakest question styles are the cause-and-effect ones (2 of 6 and 2 of 7), but each
cell has only 2-16 rows, so none of these differences is established.

### 5.5 What the reviser changed †

Comparing the first attempt's tree with the revised tree for every row:

* **0 of 50 rows were left unchanged.**
* The **question** changed in 24 / 50 rows, the **answer** in 23 / 50 and the **hypothesis** in 21 / 50.
* On average 56 % of the leaf sentences and 67 % of the intermediate sentences were rewritten.
* The reviser never answered `coherent: false` (50 / 50 `revised`), including for the 17 proofs of 6+ steps of
  which only one passes.

The revision is therefore closer to a rewrite than a patch, and about half the revised samples ask a different
question from the one the sampler and writer started with. Whether the sampled question style and topic are
preserved was not measured. Typical notes: "narrowed the landfill claim ... and stated the tree-wood comparison
explicitly"; "changed the question from asking which tool is best because suitability alone does not establish a
comparative claim".

## 6. Observations

Facts from this run:

* The revision raised the pass rate from 32 % to 50 % and the mean `step_validity` from 3.52 to 4.16.
* After revision `non_triviality` is the most common failing score; it barely moved (3.74 to 3.76) and
  accounts for 21 of the 25 failures.
* `answer_consistency` is 5 on every revised row, so it currently discriminates nothing, and
  `factual_correctness` is 5 on 41 of 50. The effective filter is `step_validity` plus `non_triviality`.
* Deep proofs (6+ steps) are almost never accepted, before or after revision.
* The `coherent` flag gave no signal in this run.

Hypotheses (not tested):

* `non_triviality` does not improve because the revision cannot remove a redundant premise: the topology is fixed,
  so it can only reword the premise to make it seem needed.
* Fixing the topology is also why deep proofs do not improve: a long chain with a fixed shape may simply not
  admit a valid, non-redundant set of sentences.
* The gain in passes is partly the judge rewarding a rewrite that reads more carefully, rather than proofs
  becoming more valid.

## 7. Limits of this evidence

* **One run of 50.** The first and revised pass rates have overlapping intervals, and per-domain or per-style
  cells have 2-16 rows.
* **One judge, no human check.** The same judge model scores both attempts. Its scores are not ground truth and
  no passing sample has been read by a person for this write-up. The judge can also be noisy: the same proof may be
  scored differently on a rerun, which was not measured.
* **Cost not recorded here.** Token and dollar cost per record for the 3-call (4 with `--judge both`) pipeline
  were not captured in this log.
* **Entailment is only judged.** Passing means the judge accepted the proof, not that it is logically valid.

## 8. Candidates for the next attempt (not decided or built)

* Read 20 or so passing revised samples by hand, including some whose question changed, to check the judge.
* Constrain the reviser to minimal edits and a fixed question, so improvements are attributable and the sampled
  style and topic are preserved.
* Address `non_triviality` directly, for example by allowing the reviser to drop a premise (changing the
  skeleton) or by sampling the skeleton so that fewer premises are redundant.
* Change the step distribution, since proofs of 6+ steps almost never pass; or build deep proofs bottom-up, one
  verified step at a time, instead of in one call.
* Rerun the same 50 to measure judge noise.

## Appendix: pasted summary output (second pass, `--judge both`)

```
status (pass = structure ok and every score >= 4):
  pass                        25/50 (50%)
  judge                       25/50 (50%)

revision status (what the reviser did with each first attempt):
  revised                     50/50 (100%)

first attempt vs revised proof (50 rows judged on the first attempt; a row that could not be revised counts as failing the second):
  pass rate        first 16/50 (32%)   second 25/50 (50%)
  fixed by revision (fail -> pass): 12   broken by revision (pass -> fail): 3   pass both: 13   fail both: 22
  mean first       step_validity=3.52  factual_correctness=4.66  answer_consistency=4.96  non_triviality=3.74
  mean second      step_validity=4.16  factual_correctness=4.78  answer_consistency=5.00  non_triviality=3.76

judge scores (50 judged rows; count per score):
       step_validity  factual_correctness  answer_consistency  non_triviality
score                                                                        
1                  0                    0                   0               0
2                  3                    0                   0               9
3                  9                    2                   0              12
4                 15                    7                   0              11
5                 23                   41                  50              18
  mean   step_validity=4.16  factual_correctness=4.78  answer_consistency=5.00  non_triviality=3.76

which score is below 4 in the 25 judge-failed rows (a row can count under several):
  step_validity         12/25 (48%)
  factual_correctness   2/25 (8%)
  answer_consistency    0/25 (0%)
  non_triviality        21/25 (84%)

pass rate by n_steps:
  1   1/1 (100%)
  2   6/9 (67%)
  3   7/8 (88%)
  4   5/7 (71%)
  5   5/8 (62%)
  6   0/5 (0%)
  7   1/5 (20%)
  8   0/2 (0%)
  9   0/3 (0%)
  11  0/2 (0%)

pass rate by domain:
  earth science                      4/8 (50%)
  environment and human impact       2/3 (67%)
  human body and health              1/2 (50%)
  life science                       5/10 (50%)
  physical science                   8/16 (50%)
  scientific method and measurement  0/2 (0%)
  space science                      5/9 (56%)

pass rate by question_style:
  predict the outcome of a described situation             3/5 (60%)
  what happens when ... (cause and effect)                 2/6 (33%)
  what is the purpose or function of ...                   4/7 (57%)
  which is an example of ...                               5/8 (62%)
  which of the following best describes ...                5/9 (56%)
  which tool, material or object is best for a given task  4/8 (50%)
  why does ... / what causes ...                           2/7 (29%)
```
