# Literature Review: Datasets

**Project:** LLM Reasoning Validation  
**Focus:** Formal entailment, logical inference, proof structure, causal mechanistic interpretability, and representation geometry  
**Review date:** December 1, 2026  
**Status:** Living, targeted literature review (not a systematic review)

## 1. Executive summary

The project's goal is to identify internal mechanisms and geometric signatures of entailment, distinguishing formal inference from semantic association, factual plausibility and surface-language shortcuts. The dataset is an experimental instrument for this goal, not necessarily a novel research contribution in itself.

Three conclusions follow from the literature:

1. **Do not rebuild general-purpose proof generation.** FLD/FLD×2, ProverGen and PrOntoQA-OOD already provide configurable symbolic-to-linguistic reasoning generation; Unigram offers a declarative, solver-backed alternative. ProofWriter provides a mature source of rule-application graphs.
2. **Do not claim causal localization of entailment is unexplored.** Hong et al. (2025), Kim et al. (2025), and Chen et al. (2026) directly investigate logical reasoning circuits, including interventions and cross-model comparisons. Chen's PropLogic-MI is particularly close to the proposed single-/two-step, rule-stratified design. SemEval-2026 Task 11 already explicitly separates validity from content plausibility.
3. **Retain the unified research data layer, but make custom generation selective.** The strongest possible directions to investigate are transfer across logical families and realistic language, formally checked matched perturbations, distinctions between local derivation validity and global entailment, and the relationship between causally identified neural components and representation geometry. These are candidate gaps, not established novelty claims.

### Recommended initial reading and reuse order

| Priority | Resource | Why |
|---|---|---|
| P0 | PropLogic-MI / Chen et al. (2026) | Most direct overlap with proposed multi-rule mechanistic experiments; establish baseline before designing a new one. |
| P0 | A Implies B / Hong et al. (2025) | Direct precedent for causal mediation and component-level propositional reasoning. |
| P0 | Kim et al. (2025) | Syllogism circuits and belief-bias controls; relevant to semantic invariance. |
| P0 | FLD×2 + FLD-generator | Reusable diverse symbolic deduction and proof generation. |
| P0 | ProverQA + ProverGen | Top-down proof construction with richer contexts; closest to conclusion-first generation. |
| P0 | SemEval-2026 Task 11 | Direct content-versus-formal-validity controls. |
| P1 | ProofWriter / PrOntoQA / PrOntoQA-OOD | Rule application, proof topology and generalization. |
| P1 | LogicBench / Multi-LogiEval | Rule-stratified evaluation, individual operations and composition. |
| P1 | FOLIO / Unigram / LogicNLI | Formal alignment, broader logical coverage, semantic generalization. |
| P1 | FOL-Traces / ProofGrid / LogicSkills | Formal-only proof checks, trace interventions and countermodels. |
| P1 | EntailmentBank | Transfer to natural scientific reasoning and replication of Geometry of Validity. |
| P2 | NLI and logical-phenomenon diagnostics | Shortcut and linguistic control experiments, not primary proof sources. |

## 2. Scope and reading conventions

The review includes resources discussed in the project conversation and additional primary papers, author repositories, and dataset cards found through targeted searches. Search terms included formal logic deduction, first-order entailment, proof generation, logical reasoning datasets, matched perturbations, and mechanistic interpretability of propositional and syllogistic reasoning. Recent 2025–2026 papers were included alongside foundational work. Paper dates refer to publication unless a preprint is explicitly identified.

- **Previously discussed** means the resource appears in the accessible project/chat context; it does not mean every historic conversation was exhaustively searched.
- **New** means added in this review relative to that context.
- Counts refer to the stated release or unit (questions, premise sets, proofs, or examples); different releases and splits must not be summed as independent data.
- Formal annotations are not equivalent to a verified natural-language realization. Solver guarantees apply to the formalized problem and its assumed semantics.
- Dataset availability links are entry points, not evidence that the files have been downloaded, licensed for redistribution, or executed here.

## 3. Core datasets and generators

### 3.1 RuleTaker — Clark, Tafjord & Richardson (2020), IJCAI [New; foundational]

*Transformers as Soft Reasoners over Language.* [Paper](https://www.ijcai.org/proceedings/2020/537) · [Code and data](https://github.com/allenai/ruletaker)

Synthetic theories of facts and rules in restricted English, with queries requiring different numbers of rule applications. The original framing uses a closed-world style of query classification. ParaRules adds human paraphrases to the rule-based family.

**Use:** Basic conditional reasoning, depth, language invariance and a precursor baseline for ProofWriter. **Limit:** Not a comprehensive classical logic proof system; absence of a proof and classical contradiction should not be identified. Prefer ProofWriter for explicit proof graphs and open-world labels.

### 3.2 ProofWriter — Tafjord, Dalvi & Clark (2021), Findings ACL [Previously discussed]

*ProofWriter: Generating Implications, Proofs, and Abductive Statements over Natural Language.* [Paper](https://aclanthology.org/2021.findings-acl.317/) · [Original dataset archive](https://aristo-data-public.s3.amazonaws.com/proofwriter/proofwriter-dataset-V2020.12.3.zip)

Extends RuleTaker with explicit derivations, open-world and closed-world tasks, iterative implication generation and abduction. The D0/D1/D2/D3/D5 families have approximately 100,000 questions per depth configuration; questions share underlying theories and some configurations are related. The neural model is pretrained T5 fine-tuned either for complete proofs or iterative one-hop reasoning.

**Logical scope:** Predominantly Datalog-style forward application of rules with conjunctions, variables and possibly explicitly negative literals. Not unrestricted FOL: general contraposition, arbitrary disjunction elimination, existential witness reasoning, and quantifier alternation are not automatically available.

**Use:** Import statements, rules, grounded steps, proof alternatives, distractors and depth. Sample matched queries within a theory, or compare pretrained versus deduction-fine-tuned models. **Limit:** A false/unknown query is not necessarily an explicit invalid proof. Generate attempted wrong steps separately and check whether a different valid proof remains. Do not count all depth/world variants as independent observations.

### 3.3 EntailmentBank — Dalvi et al. (2021), EMNLP [Previously discussed]

*Explaining Answers with Entailment Trees.* [Paper](https://aclanthology.org/2021.emnlp-main.585/) · [Code/data](https://github.com/allenai/entailment_bank)

1,840 annotated multistep entailment trees for science QA. Provides leaf facts, intermediate conclusions, hypothesis, proof serialization and task variants involving retrieval and distractors.

**Use:** Natural-language transfer, proof graph adapter, local versus global entailment and replication of trajectory-geometry work. **Limit:** The annotations are not a complete machine-checkable classical FOL formalization; many steps depend on implicit background knowledge. Symbolic circuit classification should permit unresolved or multiple candidate matches. Existing synthetic EntailmentBank graph-generation work in this project is best reserved for cases not supplied by other generators.

### 3.4 PrOntoQA — Saparov & He (2023), ICLR [Previously discussed]

*Language Models Are Greedy Reasoners: A Systematic Formal Analysis of Chain-of-Thought.* [Paper](https://openreview.net/forum?id=qFVVBzXxR2V) · [Generator](https://github.com/asaparov/prontoqa)

Synthetic ontologies and questions generated from formal world models, with reference reasoning chains. Fictional concepts and real-world-like ontologies permit comparison of reasoning against prior knowledge. The generator supports controlled premise ordering.

**Use:** Simple logical chains, ontology-controlled semantics, variable depth, behavioral proof analysis and Geometry of Validity replication. **Limit:** The original task emphasizes particular families of deductive operations; do not equate depth diversity with broad rule diversity.

### 3.5 PrOntoQA-OOD — Saparov et al. (2023), NeurIPS [New]

*Testing the General Deductive Reasoning Capacity of Large Language Models Using OOD Examples.* [Paper](https://proceedings.neurips.cc/paper_files/paper/2023/hash/09425891e393e64b0535194a81ba15b7-Abstract.html) · [Generator](https://github.com/asaparov/prontoqa)

Broadens the PrOntoQA rule space and tests generalization along depth, width and composition of inference rules.

**Use:** Direct test of whether mechanisms identified on elementary rules transfer to novel proof compositions and broader structures. **Limit:** Synthetic ontology style; keep a natural-language transfer corpus separate. This extension should not be conflated with original PrOntoQA.

### 3.6 FLD — Morishita et al. (2023), ICML [Previously discussed]

*Learning Deductive Reasoning from Synthetic Corpus based on Formal Logic.* [Paper](https://proceedings.mlr.press/v202/morishita23a.html) · [Corpus](https://github.com/hitachi-nlp/FLD-corpus) · [Generator](https://github.com/hitachi-nlp/FLD-generator)

Uses a foundational set of formal deduction rules to construct multistep symbolic proofs and realize them as natural-language examples. The rule inventory is chosen for expressive composition rather than ad hoc task-specific rules.

**Use:** Populate the logical circuit registry, generate proofs with controllable elementary rules and collect valid/invalid/unknown task conditions. **Limit:** The generated distribution is determined by the proof construction and realization procedure. Audit the actual rules, unsupported labels, and exact formal/natural-language pairs before sampling.

### 3.7 FLD×2 — Morishita et al. (2024), NeurIPS [Previously discussed]

*Enhancing Reasoning Capabilities of LLMs via Principled Synthetic Logic Corpus.* [Paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/8678da90126aa58326b2fc0254b33a8c-Abstract-Conference.html) · [Dataset](https://huggingface.co/datasets/hitachi-nlp/FLDx2) · [Generator](https://github.com/hitachi-nlp/FLD-generator)

Extends FLD to about 50 rules, including foundational and derived inference patterns, with more linguistic variation, unknown facts and challenging distractors. The project offers backward-style proof expansion rather than relying on LLM-generated graphs alone.

**Use:** First choice for rule-rich synthetic generation and compositional experiments; reuse rule definitions rather than rebuilding them. **Limit:** Its training-oriented sampling is not necessarily matched for causal interventions. Obtain the exact split counts from the selected dataset configuration rather than relying on an earlier reported corpus size.

### 3.8 LogicBench — Parmar et al. (2024), ACL [Previously discussed]

*LogicBench: Towards Systematic Evaluation of Logical Reasoning Ability of Large Language Models.* [Paper](https://aclanthology.org/2024.acl-long.739/) · [Repository](https://github.com/Mihir3009/LogicBench) · [Dataset](https://huggingface.co/datasets/cogint/LogicBench-v1.0)

Covers 25 individual inference patterns across propositional, first-order and nonmonotonic logic. Natural-language QA is designed to isolate the use of a single inference rule.

**Use:** Rule-level behavioral screening before activation studies, and natural-language examples for individual circuit families. **Limit:** Rule-conditioned examples do not automatically provide exact token-matched clean/corrupt pairs; nonmonotonic logic must be treated with its own semantics.

### 3.9 Multi-LogiEval — Patel et al. (2024), EMNLP [New]

*Multi-LogiEval: Towards Evaluating Multi-Step Logical Reasoning Ability of Large Language Models.* [Paper and associated materials](https://aclanthology.org/2024.emnlp-main.1160/)

Extends rule-stratified evaluation to multistep problems, covering multiple logical families and depths up to five.

**Use:** Compare a rule's mechanism in isolation and in composition. Complement LogicBench and FLD×2. **Limit:** Check available formal traces and rule annotations at row level before assuming that all examples can be represented as machine-verifiable proof graphs.

### 3.10 FOLIO — Han et al. (2024), EMNLP [Previously discussed]

*FOLIO: Natural Language Reasoning with First-Order Logic.* [Paper](https://aclanthology.org/2024.emnlp-main.1229/) · [Data/code](https://github.com/Yale-LILY/FOLIO)

Human-authored natural-language arguments paired with first-order formalizations, checked using an inference engine. The published paper reports 1,430 distinct conclusions over 487 sets of premises.

**Use:** Bridge synthetic formal circuits and real-world-like discourse, validate semantic-to-symbolic adapters, evaluate true/false/unknown and held-out contexts. **Limit:** Relatively small; not necessarily equipped with a unique, step-by-step proof or token alignment for each instance. Split by premise set and paraphrase family.

### 3.11 LogicNLI — Tian et al. (2021), EMNLP [New]

*Diagnosing the First-Order Logical Reasoning Ability Through LogicNLI.* [Paper](https://aclanthology.org/2021.emnlp-main.303/) · [Dataset site](https://omnilabnlp.github.io/dataset/dataset.html)

Synthetic NLI focused on isolating first-order reasoning from commonsense, with entailment, contradiction, neutral and paradox categories and diagnostic dimensions of robustness and generalization.

**Use:** Four-way label design, consistency controls and comparison with the proposed mutation registry. **Limit:** Verify paradox semantics against the project's explicit inconsistent-context policy; do not blindly map labels. Natural-language patterns may be generator-specific.

### 3.12 Unigram / declarative grammars — Sileo (2024), EMNLP [New]

*Scaling Synthetic Logical Reasoning Datasets with Context-Sensitive Declarative Grammars.* [Paper and software/data links](https://aclanthology.org/2024.emnlp-main.301/)

Generates paired simplified-English and TPTP representations using declarative grammars, then obtains entailment/contradiction/neutral labels from a theorem prover. Covers equality and quantificational phenomena with semantic constraints on generation.

**Use:** Important alternative to constructing proofs first. Directly addresses the project's desire for reusable symbolic/semantic mappings and configurable logic families. Useful for obtaining less proof-generator-biased examples. **Limit:** Prover timeout does not prove independence; inspect how the original system establishes neutral labels and domains. Generated English is not automatically natural or unambiguous.

### 3.13 ProverQA / ProverGen — Qi et al. (2025), ICLR [New]

*Large Language Models Meet Symbolic Provers for Logical Reasoning Evaluation.* [Paper](https://proceedings.iclr.cc/paper_files/paper/2025/hash/862819c227b16f9af64dd6ad6cfdf275-Abstract-Conference.html) · [Generator](https://github.com/opendatalab/ProverGen) · [Dataset](https://huggingface.co/datasets/opendatalab/ProverQA)

Hybrid generator: an LLM proposes a background narrative; top-down logical skeleton construction uses symbolic provers (including Prover9); formal statements are translated into natural language. It closely overlaps the proposed conclusion-first strategy, especially the combination of diverse semantic contexts and formal backward expansion.

**Use:** Highest-priority generator audit alongside FLD×2. Reuse the solver-backed skeleton and compare its semantic diversity/translation accuracy with EntailmentBank. **Limit:** Symbolic validity alone does not verify natural-language alignment, and downstream contrast matching remains a separate concern.

### 3.14 LogicAsker — 2024, EMNLP [New]

*LogicAsker: Evaluating and Improving the Logical Reasoning Ability of Large Language Models.* [Paper and materials](https://aclanthology.org/2024.emnlp-main.128/)

Rule-driven diagnostic generation for evaluating and improving logical reasoning. Focuses on identifying specific inference rules models fail rather than only aggregated benchmark accuracy.

**Use:** Select experiments by baseline competence; compare formal circuit taxonomy and rule-specific examples. **Limit:** Verify the release's exact schema and supported rules before integrating; improvement through training or prompting is not causal localization of internal circuits.

## 4. Formal-symbolic and proof-validation resources

### 4.1 DeepMind Logical Entailment — Evans et al. (2018), ICLR [New]

*Can Neural Networks Understand Logical Entailment?* [Paper](https://arxiv.org/abs/1802.08535) · [Dataset and generator](https://github.com/google-deepmind/logical-entailment-dataset)

Symbolic propositional-formula pairs and entailment judgments, with controls intended to avoid superficial decision rules. A useful baseline predating current LLM research.

**Use:** Pure formula-level entailment, controlled symbolic mutations and embedding/decoder comparisons. **Limit:** Binary non-entailment may mix contradiction and independence; no natural-language proof is required. Use a solver to refine labels where necessary.

### 4.2 FOL-Traces — Lee, Liaw & Yogatama (2026), Findings EACL [New]

*FOL-Traces: Verified First-Order Logic Reasoning Traces at Scale.* [Paper](https://aclanthology.org/2026.findings-eacl.115/) · [Dataset](https://huggingface.co/datasets/fol-traces/fol-traces) · [Code](https://github.com/iglee/fol-traces)

The published work reports 7.4 million training examples and approximately 3.5 billion tokens of programmatically verified symbolic reasoning traces. Includes step-level diagnostics such as masked operation prediction and step completion. Earlier preprint title: FOL-Pretrain.

**Use:** Direct symbolic-reasoning baseline, proof step annotation and learning dynamics; test whether causal signatures in natural language also appear in symbolic transformations. **Limit:** Formula manipulation and rewriting are not identical to natural-language premise-to-hypothesis entailment. Large corpus size does not guarantee diverse semantic content or minimal matched counterfactuals.

### 4.3 ProofGrid — Arkoudas & Batzoglou (2025), Findings EMNLP [New]

*Stress-Testing the Reasoning Competence of Language Models With Formal Proofs.* [Paper and data links](https://aclanthology.org/2025.findings-emnlp.661/)

Over 10,000 formal deduction problems and proofs in a compact natural-deduction-style language, including propositional and equational tasks. Tests proof checking, construction and gap filling.

**Use:** Particularly valuable for local proof validity versus answer correctness, proof corruption and formal proof verification. **Limit:** Abstract formal syntax rather than richly realized natural language; proof checking and entailment classification are distinct tasks.

### 4.4 LogicSkills — Rabern et al. (2026), Findings EMNLP [New]

*LogicSkills: A Structured Benchmark for Formal Reasoning in Large Language Models.* [Paper and associated materials](https://aclanthology.org/2026.findings-emnlp.98/)

Separately evaluates formal symbolization, validity assessment and finite countermodel construction.

**Use:** Strong complement to the bidirectional statement-to-circuit architecture and to formal validation of neutral/non-entailing examples. **Limit:** A finite countermodel establishes invalidity when correctly constructed, but failure to find one is not evidence of validity. Inspect exact data availability and proof formats before adoption.

## 5. Natural-language inference and confound diagnostics

These corpora should be used primarily to test semantic transfer and nuisance-variable controls, not as substitutes for annotated formal proofs.

| Resource | Main contribution | Research use / caveat |
|---|---|---|
| [SNLI (Bowman et al., 2015)](https://nlp.stanford.edu/projects/snli/) | ~570k human-written NLI sentence pairs | Broad semantic baseline; annotation artifacts and implicit knowledge make it unsuitable as formal ground truth. |
| [HANS (McCoy et al., 2019)](https://aclanthology.org/P19-1334/) | Diagnostic entailment examples targeting lexical overlap, subsequence and constituent heuristics | Distinguish shallow linguistic heuristics from abstract inference. |
| [HELP (Yanaka et al., 2019)](https://aclanthology.org/S19-1027/) · [Data](https://github.com/verypluming/HELP) | ~36k pairs focused on monotonicity and lexical substitution | Investigate quantifier context and polarity; not a general proof graph corpus. |
| [MED (Yanaka et al., 2019)](https://aclanthology.org/W19-4804/) | Monotonicity entailment diagnostic | Upward/downward context transfer and semantic abstraction. |
| [ConjNLI (Saha et al., 2020)](https://aclanthology.org/2020.emnlp-main.661/) | Conjunctive sentence inference | Natural-language conjunction, coordination and perturbation controls. |
| [LogiQA (Liu et al., 2020)](https://www.ijcai.org/Proceedings/2020/501) / [LogiQA 2.0](https://github.com/csitfun/LogiQA2.0) | Exam-derived logical comprehension; 2.0 also provides ~35k NLI pairs | Out-of-domain behavioral validation; lacks uniformly formal proof annotations. |
| [OpenBookQA (Mihaylov et al., 2018)](https://aclanthology.org/D18-1260/) | Science QA requiring facts and commonsense | Replicate the Geometry of Validity comparison; distinguish the original QA corpus from later annotated chain variants. |
| [FraCaS and syllogistic NLI survey / benchmarks](https://link.springer.com/article/10.1007/s10849-023-09410-4) | Fine-grained linguistic inference; survey and new quantifier-rich/syllogistic resources | More natural quantifier scope and semantic complexity; inspect original dataset releases and labels. |
| [SemEval-2026 Task 11](https://aclanthology.org/2026.semeval-1.450/) | Multilingual syllogistic benchmark disentangling content and formal reasoning | High priority: content-effect and validity controls, with/without distractors; compare to custom 2×2 belief-bias designs. |
| [Explaining Textual Entailment with Lexical Entailments (2026)](https://aclanthology.org/2026.akbc-1.22/) | Dataset connecting sentential entailment to necessary lexical relations | Useful for making implicit lexical knowledge explicit in natural arguments. |

Additional ecosystem resources: [LogiTorch](https://github.com/LogiTorch/logitorch) provides dataset wrappers; [GLoRE](https://github.com/csitfun/GLoRE) aggregates reasoning evaluation resources; [Empowering LLMs with Logical Reasoning: A Comprehensive Survey (IJCAI 2025)](https://ijcai.org/proceedings/2025/1155) provides broader dataset and methods coverage. Use these for discovery rather than treating their aggregate datasets as independent proof corpora.

## 6. Direct mechanistic precedents and their experimental datasets

This section is essential to novelty assessment. It includes papers discussed previously and newly identified work that may overlap with the scientific objective rather than only the data engineering.

### 6.1 Yang et al. (2025), ICML — Emergent Symbolic Mechanisms Support Abstract Reasoning in Large Language Models [Previously discussed]

[Paper](https://arxiv.org/abs/2502.20332)

Uses abstract sequence-pattern tasks (e.g., ABA/ABB-style relationships with arbitrary tokens). Reports a staged mechanism involving early symbol abstraction, intermediate induction over abstract symbols, and later retrieval of the value associated with the predicted symbol.

**Relevance:** Provides a methodological and experimental precedent for separating symbolic role from surface-token identity. Sequence-pattern prediction is not equivalent to classical entailment, but the experimental controls are directly useful. Replicate the abstraction/induction/retrieval measurements on inference tasks rather than assuming those same heads implement entailment.

### 6.2 Li & Webb (2026), preprint dated Nov. 9, listed as forthcoming NeurIPS 2026 — What drives the emergence of symbolic mechanisms in large language models? [Previously discussed]

[Paper](https://arxiv.org/abs/2611.13270)

Trains models from scratch on abstract sequence tasks and varies data diversity and architectural factors; also examines entity–attribute binding. Uses causal mediation, attentional and representational analyses. Reports stronger symbolic signatures with greater data diversity and emergence across multiple architectures.

**Relevance:** Motivation for independently varying predicate, entity, rule and realization diversity; useful for small-model controlled training. Does not by itself establish the causal mechanism for formal deduction. The conference status is as stated on the preprint; do not treat it as a verified final proceedings version.

### 6.3 Hong et al. (2025), NeurIPS — A Implies B: Circuit Analysis in LLMs for Propositional Logical Reasoning [New; critical]

[Paper](https://papers.neurips.cc/paper_files/paper/2025/hash/2c4477572f06102b2ae3bd2b2ffcebf9-Abstract-Conference.html) · [Experimental code](https://github.com/guanzhehong/prop-logic-transformer-circuit)

Studies controlled propositional reasoning tasks requiring several facts, including conjunction/disjunction conditions, in a small trained Transformer and pretrained Mistral/Gemma models. Uses causal mediation to identify sparse circuits, separates four functional subcircuits, and finds analogous but nonidentical mechanisms across models.

**Overlap:** Directly precedes the proposed idea of applying causal mediation to propositional logical reasoning. Reuse its synthetic task generator, clean/corrupted construction and output measure before designing a new one. A claim of being first to discover logical reasoning attention heads would be untenable. Potential extensions: richer logical families, predicate/quantifier binding, natural-language invariance and causal–geometric linkage.

### 6.4 Kim, Valentino & Freitas (2025), Findings ACL — Reasoning Circuits in Language Models: A Mechanistic Interpretation of Syllogistic Inference [New; critical]

[Paper](https://aclanthology.org/2025.findings-acl.525/) · [Code](https://github.com/neuro-symbolic-ai/Mechanistic-Interpretation-Syllogism)

Uses controlled syllogistic arguments and interventions to identify a circuit involving suppression of the middle term. Evaluates generalization across syllogistic schemes and model families, and identifies interference associated with commonsense/belief bias. Reported circuit sufficiency/necessity is bounded by the tested tasks and model competence.

**Overlap:** Direct evidence that content-independent aspects of syllogistic reasoning can be causally studied, and that factual plausibility can contaminate those mechanisms. Strong baseline for the proposed semantic-versus-logical distinction. Does not establish a universal reusable logical primitive across all logic families.

### 6.5 Chen et al. (2026), EMNLP — Towards a Mechanistic Understanding of Propositional Logical Reasoning in Large Language Models / PropLogic-MI [New; highest priority]

[Published paper](https://aclanthology.org/2026.emnlp-main.1260/) · [Earlier preprint](https://arxiv.org/abs/2601.04260) · [Author publication/code links](https://danchunchen.github.io/publications/)

PropLogic-MI is a controlled benchmark of 11 propositional rule categories across one- and two-hop reasoning tasks. The published analysis uses Qwen3, Llama and Mistral families. It reports staged computation, aggregation at boundary tokens, continuing causal access to fact tokens and functionally specialized attention heads.

**Overlap:** Very close to the proposed project: rule-level experiments, proof depth, causal internal analysis, and early/middle/late computational organization. The study makes a broad claim of discovering rule-specific or staged reasoning mechanisms an insufficient novelty statement. The paper and code should be audited before undertaking a nearly identical experiment.

**Candidate follow-up:** Test whether the identified mechanisms support generalization to first-order quantification, matched belief-bias contexts and paraphrases; test whether their causal effects explain trajectory geometry, including the orthogonal complement to a validity probe. These are hypotheses to check against further related work, not established open problems.

### 6.6 Marín (July 30, 2026) — The Geometry of Validity: What a Reasoning Chain’s Trajectory Shows That a Probe Does Not [Previously discussed]

Source: project-accessible copy previously identified as `The_Geometry_of_Validity-4.pdf` (author Javier Marín, version dated July 30, 2026). Public canonical URL and publication status not verified in this review.

Studies hidden-state trajectory curvature, torsion and other geometric measures on OpenBookQA-derived annotated chains, EntailmentBank and PrOntoQA, with valid and corrupted chains. Reports smoother trajectories for valid reasoning in most runs, controls for text length, and a linear-probe baseline that the geometry does not significantly surpass. Internal causal interventions are not performed.

**Relevance:** Motivates the project’s geometric work and provides a direct replication baseline. A central alternative explanation is that the geometric signal tracks semantic coherence or the corruption procedure rather than formal validity. The absence of ProofWriter or FLD from the experiments is not proof that the author overlooked them; no explicit reason has been established.

**Dataset recommendation:** Replicate the existing comparison, then add solver-verified, semantically matched logical fallacies and proof-preserving controls from the formal resources above. Compare pooled residual geometry with head-specific or causally mediated geometry under the same conditions.

## 7. Comparative matrix: fit to the proposed data model

Legend: Y = core feature; P = partial/conditional; N = not a core feature; ? = inspect release. This is a qualitative synthesis, not an audited feature inventory. A corpus with a formal generator may not expose every formal field in its public rows.

| Resource | Formal structure | Natural language | Rule identity | Proof steps | Controlled generator | Direct causal MI precedent |
|---|---|---|---|---|---|---|
| ProofWriter | Y | Y | P | Y | Y | N |
| EntailmentBank | N | Y | N | Y | N | N |
| PrOntoQA | Y | Y | P | Y | Y | N |
| PrOntoQA-OOD | Y | Y | Y | Y | Y | N |
| FLD / FLD×2 | Y | Y | Y | Y | Y | N |
| LogicBench | P | Y | Y | P | P | N |
| Multi-LogiEval | P | Y | Y | P | P | N |
| FOLIO | Y | Y | P | P | N | N |
| LogicNLI | Y | Y | P | ? | P | N |
| Unigram | Y | Y | P | P | Y | N |
| ProverQA | Y | Y | P | Y | Y | N |
| FOL-Traces | Y | N | Y | Y | Y | N |
| ProofGrid | Y | N | Y | Y | P | N |
| LogicSkills | Y | Y | P | P | ? | N |
| Hong et al. | Y | Controlled text | Y | P | Y | Y |
| Kim et al. | Y | Controlled text | Y | P | P | Y |
| PropLogic-MI | Y | Controlled text | Y | Y | P | Y |
| SemEval Task 11 | Y | Y | Y | P | P | N* |

*Task overview and participant papers include approaches involving internal interventions; the benchmark itself is primarily a content/validity evaluation. Inspect relevant system papers separately.

## 8. Implications for the project's data architecture

Maintain the lightweight architecture already agreed upon: `statements`, `logical_circuits`, `steps`, `reasoning_chains`, `samples` and generation provenance. Do not reproduce every upstream schema or build a fully normalized enterprise database. The purpose is to preserve reusable statements, local symbolic roles, proof topology and experimental conditions across sources.

| Entity | Reuse/import strategy |
|---|---|
| `statements` | Import text and context-scoped entity IDs; preserve original ID, domain and source. Premise/hypothesis roles belong to usage, not the statement. |
| `logical_circuits` | Crosswalk FLD rules, LogicBench categories, PropLogic-MI patterns, and existing local registry. Distinguish a formal inference pattern from a neural circuit. |
| `steps` | Bind statements to abstract input/output slots; preserve candidate symbolic matches, rule guards, scope and formal-vs-semantic validation status. |
| `reasoning_chains` | Import grounded proof graphs, alternative proofs, depth/length/width, initial givens and target. Preserve jointly required inputs as hyperedges. |
| `samples` | Represent presented context, exact target text, expected output, entailment label, mutated variant, contrast group, language and matching checks. |
| `generation_runs` | Store source version, original ID/split, generator/solver settings, prompt/configuration hashes, code version and validation outcomes. |

Keep source-specific labels and logic semantics alongside normalized ones. Open-world unknown, closed-world false, and a formally contradicted hypothesis are not interchangeable. For consistent premises Γ and hypothesis H, use SAT/model-finding checks on Γ∧H and Γ∧¬H to distinguish entailment, contradiction and independence. First check consistency of Γ. A timeout or failure to establish either side is **unverified**, not independent. A valid derivation from inconsistent premises must be flagged separately.

## 9. Experimental plan and matching requirements

### Phase 0 — Direct replication

Replicate one narrow published causal result (Hong, Kim or Chen) using the original task distribution and output metric. Establish reproducible baseline behavior on a model that can perform the task. Avoid committing to a new metric or generator until the replication is informative.

### Phase 1 — Formal-rule comparisons

Start with a small set of well-understood inference rules (identity, modus ponens, modus tollens, conjunction, disjunction, and quantified modus ponens). Import from FLD×2 and LogicBench/PropLogic-MI; use a symbolic solver for custom patterns. Study necessary/sufficient components and differences across rule families. Compare within-family contrasts to between-family transfer.

### Phase 2 — Orthogonal contrasts

Construct matched experimental groups with explicit checks, rather than declaring that a mutation changes only validity. Suggested factorial contrasts:

- Formal validity × factual plausibility: valid plausible, valid implausible, invalid plausible, invalid implausible. SemEval Task 11 and Kim et al. are existing precedents.
- Logical family × semantic realization: preserve a symbolic pattern while substituting domain, entities and paraphrases; hold target fixed in a separate validity contrast.
- Local inference validity × global target entailment: a wrong annotated step may coexist with another valid proof; a partial valid derivation may fail to reach the target.
- Proof topology × rule family: vary depth/width independently where feasible; PrOntoQA-OOD and FLD×2 are useful starting points.
- Formal symbols × natural language: compare symbolic-only and paired verbalized arguments; distinguish parsing from inference.

For activation patching/CMA, record exact rendered prompts; confirm token identity at the target and the positions being patched; match answer-token semantics and tokenization; record changes in premise length, syntactic polarity and lexical overlap. Balance verbalizer mappings and presentation order. Use multiple corruption designs because one negation or entity-replacement mutation can create a shortcut. Verify the intended label with a solver and the symbolic-to-text match separately. Prefer within-theory or within-contrast paired analyses and group-level splits; do not let related queries, paraphrases or alternate proofs leak between development and held-out sets.

### Phase 3 — Causal and geometric synthesis

Compare pooled hidden-state geometry, linear probes and component-specific geometry for the same matched samples. Determine whether ablating/patching identified components changes behavior and trajectory measures together, and whether geometry remains informative after controlling for length, polarity, lexical overlap and probe direction. Interpret causal claims narrowly: intervention effects depend on chosen clean/corrupt pairs, intervention site, output metric and model/task distribution.

### Phase 4 — Natural-language transfer

Use FOLIO and EntailmentBank for increasingly realistic discourse. For EntailmentBank, retain uncertainty about the formal rule where implicit knowledge or semantic ambiguity prevents a faithful circuit match. Do not treat a nearest inferred symbolic template as verified ground truth.

## 10. Unresolved questions and next audit

1. Inspect actual records and generator interfaces for PropLogic-MI, Hong et al., FLD×2 and ProverGen; determine which already provide exact clean/corrupted pairs, symbol-to-token mappings, proof DAGs and formal labels.
2. Compare the project's existing `entailment_rule_mutation_registry.yaml` and `logical_circuits` definitions against the actual upstream rule inventory. Deduplicate equivalent patterns while retaining rule-specific decompositions and scope constraints.
3. Investigate more directly whether a study has already connected causal attention-head interventions with formal-validity trajectory geometry. The present search is not exhaustive enough to claim this is new.
4. Verify publication versions, dataset licenses, split counts, raw IDs and machine-readable proof formats before importing or redistributing data. Pin code/data revisions and keep the original release identifiers.
5. Search citations of Hong, Chen, Kim, Yang and Marín for additional work on inference circuits, abstraction, belief bias, geometric validity and controlled logical perturbations.

## 11. Bottom line

The largest engineering overlap is with FLD×2, ProverGen, Unigram and ProofWriter. The largest scientific overlap is with PropLogic-MI, A Implies B, and Reasoning Circuits in Language Models. The largest content-confound overlap is with SemEval-2026 Task 11 and the syllogism belief-bias literature.

The recommended path is to reuse available generators and benchmarks, reproduce a causal mechanistic baseline, then extend it toward a clearly identified limitation. Custom data generation is justified when it supplies an experimental contrast missing from available resources, not simply because the current project can generate a larger corpus.

**Review limitations:** This is a targeted scoping review based on public paper pages, selected search results, repository documentation and prior project context. It is not a full-text systematic review, code execution audit, formal verification of external corpora or proof of novelty. Some resources have not been inspected at row level, and licenses and exact release sizes are deliberately not asserted where not verified. The Marín reference is based on the project copy and prior discussion. The prioritization and suggested experiments are authorial recommendations for this project, not claims made by the cited papers.
