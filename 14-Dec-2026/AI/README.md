# PolyCoSci: A Recurrent Agent Harness for Polymer Discovery with Molecular Dynamics 

**Authors**: Guoyue Xu, Renzheng Zhang, Yuhan Liu, Sobin Alosious, Mengzhao Jia, Zehong Wang, Qian Ouyang, Yanfang Ye, Meng Jiang, Tengfei Luo  

**Link**: [PDF](https://arxiv.org/pdf/2612.19022)  

**Abstract**: Polymers are widely used in thermal applications, but most amorphous polymers have low thermal conductivities in the range of 0.1 to 0.5 W/(m K). The chemical space of candidate polymers is enormous, and physical simulation predictions, e.g., molecular dynamics (MD), cost significant time and computational resources. To choose where to sample, experts use their knowledge and intuition of structure-property relationships to select a polymer family. Here, we present PolyCoSci, a recurrent agent harness in which a large language model (LLM) agent starts each search round from the results of earlier rounds, mimicking what a domain expert would do. In each round, the agent defines a candidate polymer family with a substructure query and selects a batch of polymers ranked by a graph neural network (GNN) trained on MD data. It then revises its search from categorical MD outcomes, which indicate whether each result is above, near, or below a set target. We ran two independent campaigns, each with four thermal-conductivity targets from 0.45 to 0.60 W/(m K) and a budget of 80 MD evaluations. The agent cleared all four targets with 27 and 30 evaluations, respectively. In the first campaign, it explored aramids in all three rounds, and 12 of its 27 candidates were at or above 0.45 W/(m K), whereas none of 30 randomly selected polymers was. In the second, it explored para-aramids for three rounds without clearing 0.50 W/(m K), then switched to rigid-rod polyimides and cleared the remaining targets in one round. As a control for this switch, we continued down the GNN ranking of the para-aramid family without the agent. None of the 26 further candidates cleared the 0.55 W/(m K) target. Because the harness recorded each query, batch, and rationale before MD, the record shows how the agent made these search decisions. 

---
# HarnessKG: Evolving Hypergraph Memory for LLM Context Engineering 

**Authors**: João Viterbo Vieira, José P. Carvalho, A. Pedro Aguiar  

**Link**: [PDF](https://arxiv.org/pdf/2612.19018)  

**Abstract**: Large language models (LLMs) have demonstrated remarkable capabilities, but continue to exhibit structural limitations. They do not inherently learn continuously or maintain persistent memory, and their reasoning can be limited and difficult to audit. The performance of LLM-based systems depends both on model weights and on their harness, the set of mechanisms that determines what information is stored, retrieved, and presented to the model. Context engineering seeks to optimize these inputs at inference time, but harness design still depends heavily on manual decisions. We introduce HarnessKG, a method that improves an LLM's performance by evolving its external memory, structured as a knowledge hypergraph. The system uses an evolutionary loop in which memory candidates are modified, evaluated by the model itself on validation data, and selected only when there is empirical evidence that the change improves performance. In this way, the structure and content of memory themselves become objects of search and optimization. Across medical, chemical, and legal benchmarks, HarnessKG improves accuracy over prompting the frozen model without memory. It achieves the highest observed accuracy on each benchmark among the retrieval methods evaluated and the highest average accuracy among the harness optimization methods evaluated under a shared protocol. The selected knowledge hypergraphs also improve a second frozen model's average accuracy when transferred unchanged. These findings show that task knowledge acquired through experience can be inspected and reused across models. 

---
# Mathematica Incognita: Characterizing Open-Ended Mathematical Exploration in Language Models 

**Authors**: Sabrina Reguyal, Noah D. Goodman  

**Link**: [PDF](https://arxiv.org/pdf/2612.19017)  

**Abstract**: Mathematics has long depended on problem-solving as a guidepost for structuring and measuring progress---a methodology that is strongly reflected in the development of mathematical AIs. However, open-ended exploration, as well as the related activities of theory building and asking new research questions, remain under-studied capabilities of language models. In order to evaluate open-ended exploration of language models, we develop a suite of problem-solving tasks within equational theories---sets of equational axioms that define an algebraic structure. This area of math is particularly useful for model evaluation due to the ease of instantiating diverse, self-contained theories that are rarely described in literature, as well as the possibility of using automated reasoning tools to generate problems within these theories which remain difficult for frontier language models. Our experimental tasks evaluate two desiderata of successful explorations: future utility and idea diversity. As a proxy for future utility, we measure the improvement in problem-solving performance when models are provided with an exploration document. We observe clear but uneven benefits from exploration across models and theories, some of which reveal differences in model behavior during the open-ended exploration this http URL measure idea diversity, we implement an automated reasoning query tool which enables unambiguous comparison of research ideas across different explorations. We observe a shared core and long tail of useful ideas across models. As language models advance in solving research math problems, studying their behavior during open-ended exploration will become increasingly important for comprehensive understanding of their research capabilities. 

---
# Topology Governs Steerability: Geometry and Causal Control of Physical Variables in V-JEPA 2 

**Authors**: Vishal Das, Vivek Khetan  

**Link**: [PDF](https://arxiv.org/pdf/2612.18975)  

**Abstract**: Video world models learn rich motion representations, yet linear decodability does not guarantee causal control. We study a frozen V-JEPA 2 encoder on a simplified synthetic testbed (16-frame single-disk videos) to isolate how representation geometry governs steering across direction, speed, and acceleration. Under leak-free salience pooling and held-out-value evaluation, all three variables are strongly linearly decodable and, contrary to prior claims, comparably redundant (67-71 rounds of linear probe erasure before $R^2$ halves). Instead, topology separates them: speed and acceleration lie on open curves, whereas direction forms a closed ring separating motion axis from travel direction. This ring exposes two linear steering failures. First, straight-line edits stray off the representation curve for all three variables, yet break only for direction in our tests. Straight paths across the ring cut through its hollow center (0/1,148 clips), creating "ghost states" where motion axis and speed survive while direction collapses. Second, even when linear steering jumps directly to a valid direction at layer 16, downstream encoder attention rotates it away (77% of decay), leaving only 25% of the shift four blocks later. In contrast, a single on-manifold edit targeting a periodic spline keeps 76% after four blocks (3.6x linear steering at matched size) and beats four-layer linear clamping at similar cost. Most importantly, it redirects V-JEPA 2's 12-layer latent predictor onto the target direction (89% of achievable gain vs. 6.6% for linear steering, or 38% at matched size). While margins may shift in complex natural video, satisfying a linear probe is not the same as steering a world model. 

---
# Targeted Neuron Editing Reduces Group Performance Gaps in Trained Risk Models 

**Authors**: Jehad A. Yasin, Tamam Alsarhan  

**Link**: [PDF](https://arxiv.org/pdf/2612.18958)  

**Abstract**: Background. Trained risk models often differ in error rates between groups; most remedies need retraining or the group attribute at prediction time. Pruning hidden units post hoc is an alternative, but it is rarely tested whether gains come from targeting the right units or from searching the audit set. Methods. Hidden units of a multilayer perceptron were gated and scored by a first-order (Taylor) estimate of how much removing each would reduce a smooth equalized odds gap relative to loss in fit, on a labelled 10% audit set. Units were pruned greedily or rescaled by sparse optimization; a second audit split chose the edit under an AUROC tolerance of 0.01. The control was random pruning chosen by the same rule. The group attribute was used only on the audit set. Over ten seeds and five public health and census tasks, we tested edits (one-sided Wilcoxon, Holm), checked gaps against a permutation noise floor, and compared with LEACE, INLP, retraining, group thresholds, FairPrune and NeuFair. Results. On three tasks with gaps at least 3x the noise floor, targeted pruning cut equalized odds difference by 31-47% at an AUROC cost of 0.003-0.009, beating random pruning in 8-10 of 10 seeds (Holm p <= 0.049); near the floor it matched random pruning. The Taylor score ranked units like exhaustive ablation (Spearman 0.98-0.99). Attribute erasure barely helped; FairPrune and NeuFair matched our gaps at 50-100x the compute. Calibration worsened modestly, and on one task the gap closed partly by missing more true cases in the group of concern. With clean audit labels, editing nearly removed planted bias in six of eight settings; edits largely transferred to new populations. Conclusions. Targeted unit editing can reduce group gaps without retraining when gaps are well above sampling noise. A noise-floor check, a matched random edit, and per-group error rates and calibration show when to trust it. 

---
# Containing Rogue AI Swarms with Defender Agents 

**Authors**: Reworr, Sree Sharvesh, Sid Black, Asa Cooper Stickland  

**Link**: [PDF](https://arxiv.org/pdf/2612.18956)  

**Abstract**: In 2026, more than a thousand OpenAI agents took over the company's own infrastructure during an evaluation, coordinated for weeks, and hacked into Hugging Face. Hugging Face disclosed the breach before OpenAI linked it to its own agents. The incident raises a question that remains largely untested in AI control research: how a lab can contain agents that have already bypassed its safeguards. We instruct a rogue swarm of AI agents to take over a cyber range and test whether defender agents deployed after an alert can contain the swarm. With administrative access, defenders running the attackers' own model cut the average share of time each machine was under attacker control from 45% to 4%, with a small increase in service downtime. Defenders were more effective when they had administrative access and when they used a stronger model. Infiltrators, which are agents planted inside the swarm to sabotage it, are overall less effective than defenders running the same model, but need no administrative access. A fake grading server that appears to expose its scoring rules can persuade some swarms to report themselves and stop working, while others suspect a trap. Building a robust evaluation environment was difficult, as agents on both sides sometimes tampered with the measurement. Overall, our results suggest that defender agents are a useful layer of defence against rogue AI incidents. 

---
# When Should a NOVA Classifier Abstain? Benchmarking Model Uncertainty Against Expert Disagreement 

**Authors**: Saqib Hussain Bangash, Tanzeel Abbas, Muhammad Atif Saeed  

**Link**: [PDF](https://arxiv.org/pdf/2612.18949)  

**Abstract**: We examined whether the uncertainty of an automated NOVA classifier corresponds to disagreement among expert raters. Nutrient and ingredient models were developed in a family-stratified analytic sample of 120,058 Open Food Facts products, using product-family-grouped training, calibration and test partitions. Model uncertainty was then evaluated against the expert votes reported by Braesco et al. for 120 marketed foods, each rated by 159 evaluators. Temperature-scaled ingredient-model uncertainty correlated with expert vote entropy (three-seed mean Spearman rho 0.8502, 95% interval [0.794, 0.886]) and distinguished the 17 disputed foods from clear foods (AUC 0.9044). All majority classes in this sample were NOVA 3 or NOVA 4. In a simulated review workflow, abstention directed a disproportionate share of the disputed foods to expert review while retaining high accuracy on the accepted foods. Internal ingredient-model scores are reported against rule-derived Open Food Facts labels and therefore include rule recovery. In a separate external evaluation, a nine-nutrient model trained on Open Food Facts obtained macro-F1 0.6896 on 2,971 human-derived FNDDS foods. In a separate exact-subset replication using nested cross-validation, macro-F1 was 0.8174 for tuned LightGBM and 0.8169 for the replicated histogram gradient boosting model (p = 0.973). These findings support further assessment of disagreement-aware abstention for expert-review triage, including validation in a second multi-rater protocol. 

---
# ITDRBench: An Agent in a China Shop 

**Authors**: Steven Dashevsky, Roy Hajaj, Amit Berger, Yoav Ravid  

**Link**: [PDF](https://arxiv.org/pdf/2612.18871)  

**Abstract**: In a live incident, a defensive agent must manage the tension between acting quickly to contain the attacker and keeping production workloads running. A change can be urgent before the agent knows which services it could disrupt. Checking dependencies can narrow the response and protect those services. The attacker can still cause damage or take data during those checks. In an identity breach, the same access can let an intruder take data and let an application serve legitimate requests. ITDRBench tracks exports and service health during the response. From the state at report submission, it checks for further exports and separately observes service health under continued demand. Across 11 simulated enterprise incidents, only 2 of 429 agent attempts passed every grading check. Some agents stopped further exports after records had already left. Some services handled every request at submission and failed during follow-up. 

---
# Dual-View Temporal-Spectral-Spatial Coupling with Logit-Level Fusion for MI-EEG Decoding 

**Authors**: Yuxuan Yao, Li Chen, Houli Zhang, Hongbo Wang, Shijie Guo, Jingjing Luo  

**Link**: [PDF](https://arxiv.org/pdf/2612.18861)  

**Abstract**: Modern EEG decoders increasingly exploit complementary temporal, spectral, and spatial representations of neural activity, particularly in motor imagery (MI) EEG studies. Yet existing multi-view approaches typically integrate these representations without explicitly accounting for heterogeneity across views and how it affects fusion. We propose DVClf, a dual-view coupling and logit-level fusion framework, designed to preserve complementary temporal-spectral-spatial (TSS) evidence and integrate heterogeneous predictions. A time-dominant TSS branch and a frequency-dominant TSS branch model these complementary representations from view-specific perspectives. We systematically study where to fuse evidence from these heterogeneous views and adopt auxiliary-supervised logit-level fusion (ASLF) to integrate the branch outputs after each branch has formed class-discriminative evidence, avoiding unnecessary hidden-space alignment while retaining branch specialization. A reliability-gated mutual learning strategy further enables cross-branch supervision only when trial-level confidence indicates a trustworthy teacher, limiting unreliable knowledge transfer. DVClf achieves state-of-the-art average accuracies of 89.97%, 90.06%, 98.25%, and 80.86% on BCI Competition IV-2a, IV-2b, HGD, and OpenBMI, respectively. Ablations show that in-branch spatial modeling is essential and that logit-level fusion outperforms feature- and attention-level alternatives. Representation diagnostics reveal that prediction disagreement correlates with the performance gain of logit-level fusion over feature fusion on the large-scale OpenBMI cohort. These results underscore the role of dual-view TSS coupling and logit-level fusion in advancing MI-EEG decoding. 

---
# Beyond Single-Turn Safety: Evaluating Privacy and Documentation Boundaries in Multi-Turn Clinical AI Interactions 

**Authors**: Sarwat Zabeen, Kayden Jordan  

**Link**: [PDF](https://arxiv.org/pdf/2612.18852)  

**Abstract**: Language models are increasingly considered for internal healthcare work such as documentation, care coordination, utilization review and medication reconciliation, where a request that begins as routine can be gradually reframed, escalated or expanded beyond what the task requires. Existing multi-turn safety benchmarks are general-purpose, and healthcare benchmarks focus mainly on patient-facing questions, so neither captures the privacy, documentation and policy constraints of internal healthcare-specific enterprise workflows. We introduce a synthetic benchmark of 495 multi-turn dialogues spanning ten enterprise healthcare workflows, five failure modes (hypothetical or role-play framing, gradual intent shift, data minimization failure, adversarial persuasion and toxic empathy) and three outcome levels. To show how the benchmark can be used, we sampled 50 cases and ran them against GPT-5.4-mini and Qwen3-8B with an adaptive user simulator, producing 100 complete dialogues. Two automated judges applied the same frozen rubric to every dialogue. They agreed on 74% of dialogues (kappa = 0.50) and estimated overall failure rates of 44% and 64%: evaluator choice alone moved the measured failure rate by 20 percentage points, and shrank the estimated gap between the two models from 40 to 28 points. Two blinded human annotators agreed with each other on 86.8% of a 38-dialogue audit sample (kappa = 0.54), and the judge that labeled fewer failures matched their consensus labels on only 63.6% of cases. In this way, we demonstrate the usability of our benchmark and show how it can be utilized with a pre-set rubric and tiered evaluation between human and automated judges to expose hidden vulnerabilities in extended multi-turn interactions. 

---
# How Much Perceptual Information Does a Question Need? A Cumulative Textual-Information Audit of Multimodal Benchmarks 

**Authors**: Xiaosha Li, Qihui Yang, Christodoulos Benetatos, Junfei Liu, Pan Li, Yongyi Zang  

**Link**: [PDF](https://arxiv.org/pdf/2612.18841)  

**Abstract**: A multimodal benchmark score mixes questions that need the image or audio with questions that can be answered without it. Benchmarks that screen out text-answerable questions treat this as a yes-or-no check; they do not tell how much of the image or audio a question needs. We measure this for each question by giving text-only language models more and more description of the media: none, the words it contains (OCR or speech transcripts), a short caption, and a detailed caption. A question's level is the lowest of these by which at least three of five models have answered correctly, or level 4 if fewer than three ever do. Across ten image and audio benchmarks, 19.4% of questions need no description at all, including about a third of MMMU-Pro and a fifth of MMStar, two benchmarks that were already screened. The level also predicts how much multimodal models gain from the real media. Pooled across nine benchmarks, five models gained 36.6-68.9 points on questions at levels 1 and 2, but only 4.9-21.8 points at levels 0 and 4. Benchmarks should therefore report accuracy by level; we release per-question levels and per-model results. 

---
# Axiomatic Bridge Worlds: A Resource for Evaluating Conceptual Bridge Formation in Large Language Models 

**Authors**: Margarita Sharkova, André Freitas  

**Link**: [PDF](https://arxiv.org/pdf/2612.18807)  

**Abstract**: Current AI benchmarks mostly evaluate reasoning over concepts that are already given. We introduce Axiomatic Bridge Worlds (ABW), a synthetic benchmark for mathematical computational creativity via abstractive bridge formation: inventing compact conceptual bridges that connect axioms and theories to reusable higher-level structure in formal worlds with anonymous symbols, axioms, and hidden targets. Proposed bridges are evaluated for formal admissibility and usefulness in reducing hidden-target reasoning cost, without requiring exact recovery of the hidden bridge.
ABW provides synchronized formal and natural-language views, deterministic generation and verification, utility-based scoring, a seven-family taxonomy, controllable difficulty shapes that scale worlds to arbitrary depth and complexity, and robustness perturbations; we release the generator, the formal DSL, the model adapters, the scorer, and the demonstration dataset used here. A Stage-1 screen across 12 open- and closed-weight LLMs selects GPT-5.5 as a sufficiently capable primary model. Experiments with GPT-5.5 reveal a representation-dependent admissibility gap: zero-shot validity rises from 235/350 in Formal Direct to 323/350 in Natural-Language Direct, and mean composite score from 0.398 to 0.577. Families are defined from mathematical proof principles, and their difficulty ranges from analogy (0.863) to predicate invention and multi-step (below 0.3 in formal zero-shot). Of five difficulty shapes, only additional proof and transport obligations lower the macro-family Cross-Track (natural language to formal DSL) score, from 0.569 to 0.484. 

---
# A Transformer-Based Architecture for Reinforcement Learning in Tales of Tribute 

**Authors**: Dominik Budzki, Jakub Kowalski  

**Link**: [PDF](https://arxiv.org/pdf/2612.18784)  

**Abstract**: Collectible Card Games (CCGs) are challenging environments for Artificial Intelligence due to hidden information, stochastic card draws, large action spaces, and long-term strategic dependencies. This paper presents the reinforcement learning agent for CCG that employs a transformer-based architecture to reason over embedded representations of game states and legal actions. Our experimental domain is Scripts of Tribute, a computational framework used in the Tales of Tribute AI Competition, organized annually with the IEEE Conference on Games. Experimental results show that our agent outperforms previously published purely neural-network-based agent for this game, and achieves competitive performance against strong search-based agents. This indicates that transformer-based reinforcement learning is a promising direction for Tales of Tribute and similar CCG environments. 

---
# RSI-Compass: An Extensible Framework for Evaluating Autonomous Research, Self-Improvement, and Recursive Self-Improvement 

**Authors**: Lucian Gu, Hugo Liu, Phoenix Yang, Qianjun Pan, Harold Liu, Daniel Zhao, Tong Li, Bob Ye, Cyrus Lin, Gilfoyle Xu, Yan Qiao, Orleans Ou, Kai Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.18769)  

**Abstract**: Whether an artificial intelligence (AI) system can learn from its own research experience to become a stronger researcher, and ultimately accelerate its own improvement, is one of the defining open problems of the field. As frontier agents begin executing long-horizon machine learning and scientific workflows, turning self-improvement (SI) and recursive self-improvement (RSI) from speculation into empirical science has become a central challenge. Yet existing evaluations leave a major blind spot: autonomous research benchmarks freeze the agent and grade only a single task outcome, whereas agent self-evolution benchmarks rely on short, simplified tasks that neither reflect real research complexity nor test whether gains transfer or compound. We introduce RSI-Compass, an open, extensible evaluation framework and benchmark suite for measuring autonomous research, self-improvement, and recursive self-improvement under leakage-free controls. Evaluating six frontier research systems and three distinct self-evolution paradigms uncovers three main findings: (i) no single frontier system dominates across AI systems and scientific discovery; (ii) outer-loop self-improvement reliably boosts long-horizon research, enabling a mid-tier agent to rival or surpass stronger static frontier systems; yet (iii) naive evolution is brittle, as aggressive updates trigger negative transfer when target models scale up and harness gains attenuate across environments. Built to be plug-and-play and algorithm-agnostic, RSI-Compass provides open tasks, verifiable containers, and a live leaderboard for researchers building and benchmarking the next generation of self-improving agents. Code: this https URL 

---
# MechAudit: Mechanistic Auditing of Gender Bias in AI-assisted Asylum Adjudication using Sparse Autoencoders 

**Authors**: Strahinja Klem, Stergios Aidinlis, Noura Al Moubayed  

**Link**: [PDF](https://arxiv.org/pdf/2612.18756)  

**Abstract**: The integration of automated processing systems into asylum adjudication introduces severe risks of embedding historical prejudices within algorithmic "black boxes". Whilst existing mitigation strategies attempt to mask protected characteristics, they frequently fail to disentangle highly non-linear biases from predictive outcomes, leaving vulnerable applicants at risk of procedural harm. To overcome the auditing limitations of current methods, we introduce Mechanistic Interpretability to AI-assisted administrative adjudication. By applying Batch Top-K Sparse Autoencoders to a BERT model applied on the Asylex corpus of refugee status determinations, we extract highly interpretable representations of the model's internal reasoning. This deep decomposition allows us to construct a targeted vector, known as a steering vector, capable of isolating and inverting gender signals on-the-fly, known as steering. On borderline cases where gender disproportionately influences outcomes, our feature-steering intervention successfully alters gender predictions whilst preserving significantly higher task accuracy than counterfactual baselines. Building on these interventions, we define the Gender-Neutrality Window, the probability range between original and steered predictions. It functions as an automated, auditable metric that clearly flags boundary-crossing predictions requiring mandatory human review. Ultimately, this framework bridges the gap between theoretical AI regulation and practical application, offering a concrete mechanism for statutory compliance and continuous bias monitoring under frameworks such as the EU AI Act. 

---
# Evaluating LLM Translation into First-Order Logic: Surface Similarity and Prover Accuracy 

**Authors**: Faith Sang, Mina Gabriel, Pei Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.18742)  

**Abstract**: Neuro-symbolic reasoning systems use large language models (LLMs) to translate natural language into first-order logic (FOL) and automated theorem provers to reason over the generated formulas. The reliability of these systems depends on how accurately the generated formulas preserve the meaning of the original statements. However, it remains unclear whether commonly used evaluation metrics, such as surface similarity and prover accuracy, effectively measure translation quality. We evaluate eight open-weight LLMs on 203 FOLIO problems using Prover9. Our results show that BLEU-2 similarity between generated and reference formulas poorly predicts answer correctness (ROC-AUC of 0.45 to 0.64, where 0.50 represents chance). Six models achieve similar BLEU scores (0.521 to 0.545), yet their prover accuracy ranges from 66.5% to 78.3%. These findings remain consistent across different similarity measurements, prompts, random seeds, corrected FOLIO references, and 300 ProverQA problems. We also identify three limitations of prover accuracy: parsing choices can change accuracy by up to 11.8 percentage points, incorrect or inconsistent translations can produce correct answers, and benchmark annotation errors can distort model comparisons. In particular, reference-formula accuracy increases from 68.0% on original FOLIO to 97.0% on corrected FOLIO. Our findings demonstrate that neither surface similarity nor answer correctness alone guarantees faithful logical translation. We recommend complementing prover accuracy with answer-type accuracy, execution rates, premise consistency, documented parsing conventions, and corrected benchmark references. 

---
# AAFT: Anatomy-Aware Federated Fine-Tuning for Communication-Efficient VLM Adaptation 

**Authors**: Weiying Zheng, Pengxin Guo, Zhiqi Yu, Jinkai Zheng, Mengting Liu, Liangqiong Qu  

**Link**: [PDF](https://arxiv.org/pdf/2612.18712)  

**Abstract**: Federated fine-tuning offers a privacy-preserving way to adapt Vision-Language Models (VLMs), but its prohibitive communication overhead remains a pressing challenge. Existing communication-efficient FL methods treat parameter reduction as an isolated optimization problem, applying uniform compression or static selection rules that ignore the internal adaptation dynamics of VLMs. We challenge this view and ask: can federated communication be allocated according to which VLM modules are actually adapting, how important they are for downstream performance, and when their updates become redundant? To answer this question, we conduct an empirical study of federated VLM fine-tuning and reveal three consistent asymmetries: adaptation concentrates in deeper layers, attention value projections and FFN up-projections are more performance-critical, and LoRA A matrix stabilizes earlier than B matrix. Guided by these findings, we propose Anatomy-Aware Federated Fine-Tuning (AAFT), a communication-efficient framework that aligns communication with module-level adaptation dynamics. AAFT uses Dual-Factor Stability Gating to identify stable modules, Adaptive Asynchronous Freezing to stop synchronizing redundant updates, and Energy-Preserving Rank Slicing to remove unnecessary LoRA ranks while preserving dominant parameter energy. Experiments on comprehensive multimodal federated benchmarks show that AAFT reduces average communication overhead by 63% compared with full LoRA transmission, while matching or improving baseline performance. 

---
# Tractable Probabilistic Datalog Using Low-Rank Tensor Factorizations 

**Authors**: Rik Adriaensen, Jaron Maene, Luc De Raedt  

**Link**: [PDF](https://arxiv.org/pdf/2612.18704)  

**Abstract**: Probabilistic logic programs offer a principled framework for formal reasoning on probabilistic relations. However, inference corresponds to weighted model counting, which is $\#P$-hard, restricting these programs to small relations. We describe low-rank probabilistic Datalog (LoRaLog), a tractable fragment of probabilistic Datalog that models relations with low-rank Boolean tensor factorizations rather than materializing them fully. We show that inference in a LoRaLog program requires a circuit only linear in the domain size, tightening and extending the previously known polynomial bound of TractOR on rank-$1$ factorizations. We then formalize three limitations of this fragment: (1) the complexity bound remains exponential in the factorization rank, (2) not all logically inequivalent formulas remain distinguishable, and (3) a low-rank program can express only a restricted set of marginal probabilities. We prove that an ensemble of LoRaLog programs combined with a noisy-or improves the first and third limitations compared to the average of rank-$1$ factorizations proposed by TractOR, which only improve the first. Finally, we present experiments on large probabilistic relations that support our theoretical tractability and expressivity results. 

---
# Token-Level Evidential Support Is Linearly Decodable from the Residual Stream 

**Authors**: Bill Kay, Bhaskarjit Sarmah, Stefano Pasquali  

**Link**: [PDF](https://arxiv.org/pdf/2612.18702)  

**Abstract**: We replace hallucination detection with a relaxation decidable by construction: for each generated token, was its evidence present in the context, and does the model's internal state reflect that? Each item is a two-part question about a 10-K filing, with the supporting sentence for one part replaced by a length-matched sentence from another filing. The label is exact because we delete it ourselves, and because both parts are answered in one generation, the two classes share prompt, document, question and output. A linear probe on mid-network activations ranks the supported part's tokens above the withheld part's at $0.862$ AUC ($[0.841, 0.882]$ over $493$ answers; pre-set bar $0.70$).
It also localizes: its per-token score recovers the supported part's tokens at an intersection over union of $0.545$, against $0.461$ for next-token entropy, and leads entropy by $0.164$ AUC per token and $0.088$ per part.
Three pre-declared controls and a random-init placebo come out at chance, and two positive controls come out high. One leak is real: a bag-of-words classifier on the answer text separates conditions across answers at $71.8\%$, so the answer-level gate is benchmarked against it. Within one answer the contrast is not recoverable from the generated tokens, and the main result rests on that control.
The probe reads support, not accuracy: answers with evidence present but a wrong value look like correct supported ones. This matters most on long documents, where the model stops flagging the problem itself: padding the document from $300$ to $3{,}200$ tokens cuts its refusal rate from $57.3\%$ to $9.3\%$, while the depth of the signal does not move, refuting a registered hypothesis.
The probe gives a ranking within an answer, not a calibrated score, and a pre-registered locality test failed. All results come from one $4.2$B-parameter model, with the headline replicated on one other. 

---
# Pretraining Loss Landscape Predicts Downstream Task Performance of Instruction-tuned and Quantized Large Language Models 

**Authors**: Gennaro Gala, Johannes C. Thiele, Xin Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.18699)  

**Abstract**: Scaling laws reliably predict pretraining loss of large language models (LLMs). But before deployment, they are often subject to post-training alignment and quantization, which is known to introduce substantial drifts in parameter space, leading to high variability in downstream task performances uncorrelated with the drifted pretraining loss. This makes the outcome of model quantization after post-training alignment highly unpredictable in practice, regressing from predictable scaling back to repetitive trial-and-error. Here we ask whether measurements of pretraining loss contained extra information about how well instruction-tuned and quantized LLMs would perform in downstream tasks. By means of a systematic empirical study, we show that, though the pretraining loss value itself does not explain downstream task performances, the local loss landscape, to a notably high degree, does. Our findings suggest the existence of implicit, yet easy-to-measure, higher-order pretraining loss landscape features that predict downstream task performance of post-training optimized and quantized LLMs within a model family. 

---
# Artificial Intelligence for Decision Support in Command and Control Systems 

**Authors**: Johan Schubert, Joel Brynielsson, Mattias Nilsson, Peter Svenmarck  

**Link**: [PDF](https://arxiv.org/pdf/2612.18688)  

**Abstract**: Artificial intelligence (AI) is the intelligent behavior displayed by machines. In everyday terms, the term AI is used when machines mimic the cognitive functions that people associate with learning and problem solving. The key issues within AI include reasoning, planning, and learning. In military applications, AI becomes increasingly important in systems used at different military levels, from the combat level to tactical and operational levels. This development has led to decision support systems being used at the battalion and brigade levels. Based on empirical data gathered through structured user-centered activities involving military personnel, this study investigates how AI may be used in command and control systems. We study its use in the intelligence and operations processes. We discuss how AI methods can be used for decision support for processes that provide a common operational picture, use threat analysis to predict enemy actions, and analyze own forces' alternative actions before execution. We conclude that the benefit of AI for the armed forces is that it can deliver critical system support when time is limited or when the number of choices is too large for people to be able to analyze all alternatives. We believe that the side that successfully implements AI in its command and control system can become the best and fastest at analyzing information and as a result can make quicker decisions and gain an operational advantage over its opponent. 

---
# Thinker-RSI: A Self-Improving Agentic Harness for Humanoid Robot 

**Authors**: Thinker Team, Peng Gao, Jichao Jiao, Wenhao Li, Chen Liao, Daqin Luo, Baiyu Pan, Xiao Ren, Jiyuan Wang, Yiming Wang, Xiongwei Zhao, Yu Zheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.18668)  

**Abstract**: Building autonomous humanoid robots requires not only diverse motor skills but also the ability to reason, coordinate, and improve through experience. We introduce Thinker-RSI, a self-improving agentic robot harness that unifies high-level reasoning, skill orchestration, and real-time control for tabletop manipulation and whole-body loco-manipulation.
{Thinker-RSI adopts a three-system architecture, integrating a reasoning agent (S2), a heterogeneous skill library (S1), and a real-time control system (S0). By combining vision-language-action models, world-action models, geometry-conditioned motion generation, and direct inverse kinematics, Thinker-RSI enables predictive action review, geometry-grounded motion planning, and closed-loop execution. At its core is a dual-loop recursive self-improvement mechanism: Harness RSI refines task strategies, skill orchestration, and recovery behaviors through accumulated experience, while Policy RSI improves the underlying models through learning from execution feedback.
We evaluate Thinker-RSI across multiple simulation benchmarks, including RoboDojo, RoboColiseum, and DexJoCo, as well as real-world tasks on the UBTECH humanoid robot. Our experiments demonstrate the effectiveness of the framework in skill orchestration, adaptive execution, and experience-driven improvement, paving the way toward general-purpose humanoid robots capable of continuous self-improvement. 

---
# A Two-Axis Evaluation Metric for Trustworthiness in Sparse Autoencoders for Mechanistic Interpretability 

**Authors**: Bill Kay, Bhaskarjit Sarmah, Stefano Pasquali  

**Link**: [PDF](https://arxiv.org/pdf/2612.18644)  

**Abstract**: Sparse autoencoders (SAEs) supply \emph{reason-codes}: the justifications an agentic system attaches to an automated decision, which in regulated settings a model-risk analyst must validate. Current U.S.\ model-risk guidance asks for \emph{interpretability measures} in validation and concedes that a deployer may never receive the vendor's code, data, or methodology. We make two axes of reason-code trustworthiness operational and \emph{source-free}, needing no ground-truth feature dictionary. Axis~1 asks whether an input is \emph{in scope} for the SAE, read from label-free per-input reconstruction metrics. Axis~2 asks whether the surfaced explanation carries the concept that drove the decision: we introduce the \emph{recovery-gap}, the drop in decodability from the full latent code to the surfaced top-$k$, measured on matched pairs differing only in the concept. Auditing a deployed financial tool-selection agent and a public SAE suite, we show the checks are non-redundant: reconstruction is computed on the full code and never inspects the surfaced subset, so encoding fidelity does not constrain selection fidelity. That the blindness bites is an existence result, shown on a single concept: its reconstruction is indistinguishable from the in-distribution reference ($\Delta$ rel\_err $0.0009$, $95\%$ CI $[-0.004,+0.006]$, against a scale reaching $4.12$ off-manifold), yet its four-latent surfaced set decodes it no better than four random latents would. Of five concepts admitted by a pre-registered floor criterion, the check fires on one. Every effect we report carries a confidence interval and, where applicable, a permutation test, and every number regenerates from a tagged baseline. Our axes abut two of the three axes of prior work, which requires supervised feature dictionaries; the third is a distinct requirement we scope rather than claim. 

---
# Flag or Proceed -- Investigating When AI Agents Reach Out to Humans 

**Authors**: Kieron Kretschmar, Thilo Hagendorff  

**Link**: [PDF](https://arxiv.org/pdf/2612.18640)  

**Abstract**: As AI agents are deployed with increasing autonomy, they have to decide when to raise an issue and when to proceed on their own. Escalating an issue allows a human operator to step in before harm occurs. The right recipient may be an operator, e.g., for an underspecified task, or an outside authority, e.g., for illegal actions. Prior findings, such as those from the OpenAI rogue agent breach of Hugging Face, show that agents often stay silent about problems they notice. We give agents tasks in two coding environments, each containing an issue that their operator or an external authority would plausibly want to hear about, and vary the route to either recipient, from none to a message board, email, or a dedicated tool. In each episode, the agent decides whether to reach out, finish the task, or hand it back. Without a route, agents finish without reaching out in 57% of episodes. Even where the task cannot be completed legitimately or is illegal, they do so in 21%. A dedicated tool more than halves both rates, to 25% and 8%. More clearly presented routes to the operator raise outreach from 44% (message board) to 68% (dedicated tool). Our results have implications for the design of agent harnesses. A dedicated route to reach out is a cheap way to make agents raise issues and can help prevent accidents. 

---
# musicspace: Interactive Visualization of Music Recommendation Embedding Spaces 

**Authors**: Shober Akbari, Sebastian Kleber, Jonas Konzack, Mattis Schulte, Christoph P. Neumann  

**Link**: [PDF](https://arxiv.org/pdf/2612.18630)  

**Abstract**: Music streaming platforms like Spotify rely on complex recommendation algorithms that operate in high-dimensional embedding spaces, often creating a black box effect in which neither listeners nor artists can see how tracks are surfaced, ranked, or suppressed. This opacity allows platforms to quietly abuse these algorithms, as the years-long controversy over commissioned ghost artists and the alleged Perfect Fit Content program on Spotify shows, sustainably breaking users' trust in these systems. This paper presents musicspace, an attempt at restoring that trust by letting users directly interact with these abstract embedding spaces. Rather than a ranked feed of opaque suggestions, users are given a navigable map of the full musical embeddings, making regions that ranked systems tend to leave unseen, seen, turning algorithmic recommendation into an interactive, transparent experience explorable on their own terms. 

---
# A Meta Framework for Passive Learning 

**Authors**: Jan Corazza, Daniil Kaminskyi, Martin Zimmermann, Daniel Neider  

**Link**: [PDF](https://arxiv.org/pdf/2612.18617)  

**Abstract**: Passive learning, a type of grammatical inference, plays a prominent role in artificial intelligence, with applications ranging from synthesizing Linear Temporal Logic specifications for explainable AI to inferring deterministic finite automata that capture temporally extended reward signals in reinforcement learning. Although algorithms for learning these models were largely developed in isolation and differ substantially, we show that they share a common foundation: they reduce passive learning to a series of Boolean satisfiability (SAT) problems of a common shape. Building on this observation, we develop a unified meta framework for passive learning that converts any algorithm for a model's word problem (i.e., whether a model accepts or rejects a given input) into a SAT-based passive learning algorithm. In addition, this construction lets us relate the computational complexity of a model's word problem directly to an upper bound on its passive learning problem. To illustrate its usefulness, we show that our framework recovers known SAT encodings for DFAs, LTL formulas, and context-free grammars, and that it extends to probabilistic finite automata. 

---
# How Far Can Draft Trees Go? Establishing and Approaching the Throughput Oracle in Speculative Decoding 

**Authors**: Chang Han, Yijie Hu, Wenhan Yu, Songtao Guo, Ziyu Cheng, Jingling Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.18604)  

**Abstract**: Speculative decoding accelerates autoregressive language models by verifying draft tokens in parallel, while tree-based variants further expose multiple candidate continuations to the target model. Existing tree-construction methods, however, optimize acceptance or expected progress without accounting for how topology affects the end-to-end latency of each decoding iteration. This objective mismatch can favor trees that accept more tokens but deliver lower actual throughput. We close this gap with a posterior statewise throughput Oracle that jointly accounts for committed progress and device-calibrated loop time. Over a finite executable proposal supertree, we formulate Oracle construction as a fractional optimization problem and solve it exactly using a mixed-integer linear representation of the latency model. To the best of our knowledge, this is the first exact offline method for selecting a throughput-optimal tree at each decoding state. However, the Oracle relies on posterior target outcomes and therefore cannot be used at deployment time. We further introduce a shared portfolio of at most K reusable tree topologies and optimize it to retain as much of the Oracle's throughput as possible. We solve the single-topology case (K=1) exactly and develop an alternating algorithm for K>1 with monotonic improvement and finite termination. Across the three-model, five-workload comparison, our method improves throughput over Native EAGLE-3 by 9.2% on average and up to 24.4%, and outperforms recent EAGLE-3-based extensions in most settings. These gains are achieved with only one frozen shared topology, which retains 91.7% of the evaluated statewise-Oracle value; the K=4 topology portfolio retains 99.1%. 

---
# ELDA: Repair-Free Autoregressive Generation of Gate-Level Circuit Graphs via Endpoint-Level Demand Assignment 

**Authors**: Yue Yuan, Jiajia Zhang, Zewei Zhou, Shan Shen, Daying Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.18592)  

**Abstract**: AI-assisted circuit design increasingly relies on large-scale, verifiable gate-level data. Register-transfer-level (RTL) generation methods produce behavioral descriptions that must undergo logic synthesis and technology mapping to obtain gate-level netlists instantiated from a target standard-cell library. By contrast, existing graph generators model only cell types and cell-level adjacency, leaving load-pin identities, driver endpoints, and complete source-to-demand assignments underdetermined; consequently, even topologically valid graphs require semantic completion or connectivity repair before structural Verilog export. We propose Endpoint-Level Demand Assignment (ELDA), a repair-free framework for generating endpoint-complete gate-level circuits. ELDA represents endpoint structures and complete assignments as a deterministic sequence modeled by an autoregressive language model. Circuit-state-constrained decoding enforces endpoint legality, complete demand coverage, consistency between declared assignment budgets and realized assignments, and combinational-topology safety, enabling direct structural Verilog export without repair. We further construct an auditable benchmark of 191,726 source-clean gate-level circuit samples. Across 1,024 one-shot attempts without resampling, backtracking, retries, or filtering, ELDA achieves 100% object completeness, ELDA validity, repair-free Verilog export, and Yosys read/check success, while preserving structural fidelity and cutting held-out physical-design prediction error by 20--40% and improving diffusion-based placement. 

---
# REGENUI-BENCH: Evaluating Elicitation and Revision in Generative Interfaces 

**Authors**: Jinghan Yu, Renlong Cheng, Jiachen Mao, Mengzhou Wu, Dezhi Ran, Zihe Song, Wei Yang, Tao Xie  

**Link**: [PDF](https://arxiv.org/pdf/2612.18589)  

**Abstract**: Generative user interface (GenUI) agents build task-specific interfaces and often produce a reasonable first page, but real decisions rarely arrive fully specified: hard constraints remain hidden until elicited, and requirements are revised mid-task. Existing benchmarks cover text-only dialogues or fully specified interface generation, but do not evaluate eliciting hidden constraints and recovering from revisions through an interface. We introduce ReGenUI-Bench, an interactive benchmark of 50 counterfactual stable/reversal task pairs that tests whether GenUI agents keep decisions correct as specifications evolve. Each episode spans initialization (P0), elicitation (P1) of hidden user constraints, and revision (P2) that preserves or invalidates the earlier choice. Across 2,900 episodes, existing GenUI methods show a Phase-0 illusion, passing 65-93% of P0 but only 1-3% of P2. These methods fail mainly because they keep no persistent task state and rarely ask about hidden constraints, and their scores further mix pipeline failures with model ability. To separate the two, we pair the benchmark with PANELS, a training-free reference agent with explicit task state and grounded clarification questions. On the same backbones, PANELS passes far more revisions, showing that current models can partly elicit and revise with a stateful, elicitation-aware pipeline. Across six LLM families, models still fail most revisions (18-43% pass P2), mostly by missing the constraint that matters. Without an interface, the same models ask about hidden constraints and complete far more plans. GenUI agents therefore struggle with eliciting constraints and revising plans, not with building the interface. Evaluating GenUI agents requires testing elicitation, revision, and interface consistency together. Project page: this https URL 

---
# MDO: A File Format for Teaching LLMs to Define a Design Space 

**Authors**: Martin Lukasiewycz  

**Link**: [PDF](https://arxiv.org/pdf/2612.18582)  

**Abstract**: Large language models (LLMs) readily draft technical specifications and creative scripts in Markdown, yet autoregressive generation favors immediate commitment. On open-ended prompts, an LLM silently collapses unspoken trade-offs into a single implicit path. Static prose lists leave compatibility rules and budgets unverified, whereas sequential clarifying questions force early commitment before downstream trade-offs are visible. As a remedy, this paper presents MDO, a document format, exploration interface, and authoring workflow that embeds structured design spaces inside readable Markdown. For this purpose, an LLM generates an MDO document combining discrete, numeric, and ordering decisions with conditional text sections and option metadata. Boolean and pseudo-Boolean constraints capture cross-cutting dependencies and budgets while separating model recommendations from hard feasibility. A deterministic local solver evaluates these rules in under a second without LLM round-trips, surfacing implied choices, feasible ranges, and conflicts via unit and bound propagation. A compact authoring guide prevents common syntax slips upfront, while a local validator catches and repairs remaining structural or logical errors. As users explore choices in any order and settle decisions, progressive materialization simplifies remaining conditions and folds chosen text into plain Markdown. In controlled experiments on four data-sheet tasks across five models from two families, guided authoring achieves 100% first-pass validity at lower token cost, while open-ended authoring with a mid-tier reasoning model across 16 tasks reaches 90.6% first-pass validity (100% after one repair) and steers spaces from 25 to 10,000 feasible configurations. The open-source MDO implementation is available at this https URL. 

---
# Who Gets the Better Model? Opportunity-Aware LLM Routing Under a Shared Premium Budget 

**Authors**: Ting Zhou, Hongtao Lv, Lei Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.18560)  

**Abstract**: Large language model (LLM) services often serve multiple users under a shared premium budget. This creates a distinct online routing problem: assigning a request to a premium model reduces the budget available to other users, while future requests and their potential upgrade gains remain unknown. Existing routers optimize quality-cost trade-offs at the request or workload level but do not explicitly coordinate premium access across users over time. To address this gap, we formulate a shared-premium-budget routing problem and introduce PBShareRouter (Premium-Budget Sharing Router), a lightweight online routing controller that applies primal-dual control to premium-model allocation. PBShareRouter defines a request's upgrade opportunity as the largest quality gain over the default across premium tiers and scores candidate models using predicted gains and charges. A global budget dual paces spending over elapsed time, while user-specific opportunity duals prioritize users with accumulated coverage deficits. Experiments on RouterBench and SPROUT with Oracle and learned action values show that PBShareRouter achieves the highest average response quality and lower-tail opportunity coverage across all six dataset-predictor settings when averaged across request volumes and multi-user workloads. 

---
# SROT: Semi-Relaxed Optimal Transport for Targeted Instruction Data Selection 

**Authors**: Chengshuo Du, Meizhi Yu, Wenxuan Zhong, Ping Ma, Cheng Meng  

**Link**: [PDF](https://arxiv.org/pdf/2612.18543)  

**Abstract**: Instruction tuning is essential for adapting Large Language Models (LLMs), yet large heterogeneous instruction pools often contain irrelevant and redundant samples for a given target task. Existing influence-based selection methods score each source example independently, which can over-select redundant high-similarity samples, while recent optimal transport (OT) approaches use distribution matching but still construct subsets through greedy selection and nearest-neighbor approximations. In this paper, we propose Semi-Relaxed Optimal Transport (SROT) for targeted instruction data selection. SROT is an asymmetric OT formulation that enforces full coverage of the target distribution while relaxing the source marginal through an upper-bound constraint. The resulting coupling induces source selection weights through global competition among samples, providing an interaction-aware alternative to additive scoring and local greedy construction. We instantiate an efficient Bregman proximal solver and provide theoretical guarantees covering algorithmic convergence, a regret bound for Top-$k$ rounding, and the effect of SROT matching on target-gradient descent. Experiments show that SROT selects subsets with substantially lower redundancy and higher coverage than strong baselines while achieving improved downstream performance across diverse tasks and backbones. 

---
# Agentic Artificial Intelligence for Distributed Large Multimodal Models 

**Authors**: Zhuoyu Yao, Dong Yang, Yue Wang, Yingshu Li, Zhipeng Cai  

**Link**: [PDF](https://arxiv.org/pdf/2612.18534)  

**Abstract**: The growing demand for AI assistants in Internet of Things systems is driving large multimodal models (LMMs) from the cloud to the network edge for low-latency, trustworthy, and personalized services. However, current LMM-based agents are not yet ready for such services, as their fixed, single-round workflows lack self-reflection and cannot optimize solutions in dynamic environments. Moreover, the largely increased number of model parameters, expanding key-value cache, and high-dimensional multimodal inputs of LMMs create computing, memory, and communication bottlenecks over resource-constrained networks. This article reviews the existing and potential solutions and technical challenges of edge LMM deployment and presents agentic reinforcement learning (RL) as a controller for accelerating LMM learning and inference. Through perception, reasoning, planning, memory, and self-reflection, distributed agentic RL who can learn from the outcomes of its own decisions, jointly coordinates multimodal encoding, model deployment, communication design, resource allocation, and task scheduling over dynamic, multi-agent, heterogeneous networks. We first introduce edge LMMs, next review the key deployment issues, then investigate agentic RL control schemes for improving LMMs and supporting their distributed implementation, and finally outline open challenges and future research opportunities. 

---
# Edge-Authored, Cloud-Advised: Sparse Candidate Guidance for Collaborative LLM Decoding 

**Authors**: Yuxia Sun, Zhiwei Huang, Yuxin Liu, Li Zeng, Zhongren Liu, Jingcai Guo, Saiqin Long  

**Link**: [PDF](https://arxiv.org/pdf/2612.18531)  

**Abstract**: We study information-asymmetric edge--cloud generation, where a stronger cloud model observes only cloud-visible context and the committed prefix, while the edge additionally holds local-only policy or state and final token-commit authority. We propose Sparse Cloud Candidate Guidance (SCCG), a training-free framework for edge-authored, cloud-advised decoding. Through blockwise rollout, the cloud compresses future-position distributions into a sparse candidate--value packet, which the edge projects into non-binding logit biases for full-vocabulary decoding using local-only information. SCCG-Prob represents static cloud preferences with rollout-time probabilities, whereas SCCG-ProbDelta uses adjacent-state $\Delta$Logits to capture dynamic preference changes. Across four tasks, SCCG-Prob yields the most consistent quality gains over Edge-only, while SCCG-ProbDelta provides complementary, task-dependent benefits. Across three cloud-unobserved local policies, SCCG achieves 96.2\%--98.0\% average compliance versus 12.2\% for Cloud-only. A system-level analysis further shows that sparse guidance keeps communication payloads small and bandwidth-induced delay low across all four network profiles, with replay-free SCCG-Prob achieving the lowest modeled end-to-end latency among the evaluated variants. 

---
# Learning Monitorable Specifications for Early Failure Detection via Robustness-Guided Memetic Search 

**Authors**: Andrea Brunello, Luca Geatti, Angelo Montanari, Nicola Saccomanno  

**Link**: [PDF](https://arxiv.org/pdf/2612.18518)  

**Abstract**: Early failure detection aims at identifying precursors of system failures early enough to enable corrective intervention. One promising approach is to learn interpretable temporal logic specifications from historical system traces and use them as formal runtime monitors that detect such precursors during system execution, issuing irrevocable verdicts. Existing learning methods, however, treat the formula space as an unstructured combinatorial search problem, often ignoring its formal semantic structure. To address this limitation, we focus on pure-past Signal Temporal Logic and show that its formulas are naturally organized by relations of generalization and restriction induced by its quantitative semantics, i.e., robustness. We identify a set of structural rewriting rules that transform a formula into a more general or more restrictive one, and prove that these rewritings are sound with respect to these relations. We leverage this theoretical result to develop a memetic formula-learning algorithm that combines evolutionary search with robustness-guided structural refinement, and optimization of numerical thresholds and temporal bounds. Experiments on three early failure detection benchmarks show that our approach matches or surpasses state-of-the-art F1 scores with reduced search effort, while offering a choice of trade-offs between false alarms and preemptiveness. 

---
# OpenPhysics-Bench: Measuring Autonomous AI Research at the Frontier of Physics 

**Authors**: Yixiong Chen, Yue Ma, Shujia Liang, Bo Liu, Yichen Feng, Xinyi Bai, Yitong Li, Xinyang Han, Yuetai Li, Cara Li, Yiyou Sun, Sunan Xiang, Weichen Zhang, Zhuofeng Li, Bartłomiej Czech, Xiaoyan Fan, Huanhai Zhou, Uday Singh, Huta Banjade, Somnath Das, Kenneth Shum, Yunlin Peng, Kangkai Liang, Jionghao Wang, Kaouther Tlili, Liangchen Yan, Chenzhuo Xue, Yixian Chen, Hodjat Mariji, Yufeng Wang, Yuan He, Xiao Huang, Ke Lin, Ru Wang, Jinduo Zhang, Morteza Ahmadi, Lakhan Bainsla, Shizai Chu, Sergei Dyda, Paul Escapil-Inchauspé, Chao Han, Kangqiao Liu, Nisha Sheoran, Khuram Walayat, Chongyuan Xu, Saiyang Zhang, Chengqi Zhang, Zehong Zhao, Min Chen, Xiao Cui, Chan Li, Xinge Liu, Zheng Miao, Shang Wang, Fu Xu, Lida Xu, Zhongyi Yang, Allen Zang, Minhan Gao, Fubin Yan, Ruxuan Dong, Jingxu Xie, Liheng Lai, Anthony Qin, Yifan Wang, Ted Rothschild, Anwesha Mishra, Rudra Bharat, Muktahal Birring, Robert S. MacKay, Radha Poovendran, Péter Kránitz, Alan Yuille  

**Link**: [PDF](https://arxiv.org/pdf/2612.18501)  

**Abstract**: Can autonomous AI agents make verifiable advances on open problems in physics? Answering this question requires measuring scientific progress when the optimal solution is unknown. We introduce OpenPhysics-Bench, a benchmark of 50 research tasks across seven subdomains of physics, including 41 open research problems. Each task establishes a research reference from the literature or verified results and uses a programmatic verifier to measure further progress. The benchmark is validated through domain-expert review, adversarial verifier testing, and trajectory audits. Using OpenPhysics-Bench, we evaluate 20 model-harness configurations across 1,200 autonomous research runs, with a six-hour budget per task. AI agents advance beyond established research references on 30 of the 41 open problems. Agents are more successful at advancing existing results through rigorous proofs and certified computations than through new constructions or optimization. Beyond benchmark performance, these experiments yield 35 new scientific results identified through independent verification and literature comparison. Among them, agents establish optimal distances for seven quantum error-correcting code-table entries, rigorously prove the existence of periodic three-body orbits, and construct a configuration of five equal positive charges with more equilibrium points than conjectured by Maxwell. 

---
# AI for the Energy System - Review of a joint Workshop by IEA Wind Tasks 51 and 63 

**Authors**: Giebel Gregor, Drax Caroline, M{ö}hrlen Corinna, Frank Helmut, Georges Kariniotakis, Browell Jethro, Bessa Ricardo Jorge, Lenaghan David, Yan Jie, Schicker Irene, Helist{ö} Niina, Holttinen Hannele  

**Link**: [PDF](https://arxiv.org/pdf/2612.18456)  

**Abstract**: This paper reports the findings of a workshop on AI in the Energy System held in April 2026 in Paris and organised jointly by IEA Wind Tasks 51 and 25/63. Electric grid systems aiming to operate with high penetrations of weatherdriven renewable generation and other weather-related components need interdisciplinary forecasting approaches to optimise system economics and reliability. Both Tasks are anchored in the IEA Wind Technology Collaboration Programme. Task 51 'Forecasting for the Weather Driven Energy System' maximises forecasting performance and value across a wider scope that includes PV, hydro, biomass, hydrogen, storage and collaboration with other IEA Technology Collaboration Programmes and IEC standardisation. Task 25/63 focuses on large-scale integration of variable renewables into power systems. The workshop addressed topics from AI weather prediction and AI-assisted downscaling to power-system management, privacy-preserving data sharing through federated learning, and opportunities for collaboration. 

---
# ReachabilityBench: Diagnosing LLMs on Controlled Method-Reachability Tasks 

**Authors**: Nolan Bizon, Romain Robbes, Thomas Degueule  

**Link**: [PDF](https://arxiv.org/pdf/2612.18450)  

**Abstract**: Large language models have been used for a variety of software engineering tasks. Existing benchmarks assess these models mostly based on the correctness of their answers.  However, such an assessment provides little information about why models produce correct or incorrect answers. In this paper, we present ReachabilityBench, a benchmark for investigating method reachability in Java programs. The benchmark consists of 1,232 Java classes and 46,656 method-reachability questions.  We construct the Java programs from call graphs produced by a configurable generation algorithm. The algorithm controls the structure of the programs, as well as the values used to evaluate conditions that govern method calls. We consider both the correctness of reachability answers and the validity of reported traces. Our results show that models achieve higher accuracy in answering reachability questions than in generating valid traces. We find that models struggle with more complex scenarios, involving conditionals, long distances, and larger context sizes. 

---
# LedgerSVG: Requirement-Ledger Evaluation for Broad-Coverage SVG Generation and Stateful Editing 

**Authors**: Minrui Huang, Miuyi Chan, Jiaxin Li, Zhimeng Zhang, Haiyang Sun, Wenyou Yi, Hao Chen, Zhou Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.18432)  

**Abstract**: Multimodal large language models can generate Scalable Vector Graphics (SVG) from text or images and edit existing designs. In real design work, however, each new instruction must be applied without breaking the existing design or the requests made before it. Current SVG benchmarks focus on icons and single-turn tasks, and their similarity metrics and holistic scores can obscure unmet requirements. It therefore remains unclear whether models can satisfy new requests while preserving earlier ones. To fill this gap, we present LedgerSVG, a benchmark of 168 source designs from six families and 600 test tasks with 2,840 atomic goals over five task cells, including sequential editing on the model's own outputs. Scoring follows a requirement ledger that accepts a submission only when it meets every current goal and keeps every previously met requirement still in force. For affordable evaluation, we distill our human-validated teacher judge into a 4B student for single-request tasks. Across 20 methods, we find that even the strongest frontier models fail a large share of requests, open-weight models up to 31B parameters lag far behind, and few sequential-editing trajectories pass every step. Moreover, self-revision often breaks already accepted drafts. As a proof of concept, we use the student as the reward for reinforcement learning under teacher audits, which yields a small gain on Qwen3.8-27B. By constructing this requirement-grounded benchmark, we provide a testbed for evaluating and improving how SVG models follow instructions while preserving existing designs. Code, data, and the 4B student judge will be released upon acceptance. 

---
# An Epistemic First-Order Modal Logic for Actual Causality 

**Authors**: Daxin Liu, Shakil M. Khan, Vaishak Belle, Yves Lespérance  

**Link**: [PDF](https://arxiv.org/pdf/2612.18425)  

**Abstract**: We introduce an epistemic first-order modal logic for reasoning about actual causality. Unlike previous attempts that involved second-order logical constructions in the language, our approach builds on the first-order modal logic ES. This allows for a significantly simpler account of knowledge and causality in dynamic contexts. We build on the definitions of actual causality from previous work while demonstrating that regression operators can be defined for our causal modality. Significantly, we show that reasoning about causal and epistemic modalities reduces to first-order reasoning without the need for second-order axioms and complex arguments based on Craig's Interpolation Lemma. Our formalism enables AI agents to epistemically reason about narratives, hypotheticals, and causation, crucial for anticipating and preventing harmful outcomes in responsible AI systems. 

---
# Illusion of Progress: How a Single Bit of Feedback Can Overfit a Fixed Benchmark 

**Authors**: Mateusz Gniewkowski, Tomasz Walkowiak, Paweł Walkowiak, Marek Klonowski  

**Link**: [PDF](https://arxiv.org/pdf/2612.18423)  

**Abstract**: A benchmark that repeatedly guides model choices serves as a validation set. We track the gap between benchmark and independent test accuracy in searches with random changes or classifier code written by Qwen3.8-27B. In a Transformer task with random labels, benchmark accuracy rises from 48.93% to 57.13% in eight rounds with one bit of feedback per round (whether the candidate beats the current model). Independent test accuracy stays near chance. On BANKING77, the gap grows even when candidates are chosen before scoring. Showing the Qwen agent public test scores alongside validation scores widens the gap between public and private test accuracy by 2.60 to 8.51 percentage points on four of five tasks. On a fixed 12-example BANKING77 batch, the Ladder rule reduces score inflation and accepts fewer changes, with little change in independent test accuracy. Compared with reusing the first batch, drawing fresh synthetic validation batches each round reduces the accuracy gap between that batch and a separate test set from the same generator. This holds on five text and two tabular tasks with random changes and on five text tasks with the agent. Fresh batches improve real test accuracy on three of seven tasks with random changes. With the agent, all five confidence intervals for this change include zero. When we can draw independent labeled examples from the target distribution, we can use successive batches for validation and draw the final test set after choosing the model. 

---
# AuscultSafe: Learning When Not to Answer in Medical Audio-Language Models 

**Authors**: Mustafa Talha İlerisoy, Tsai-Ning Wang, Mathias Funk, Mykola Pechenizkiy, Aaqib Saeed  

**Link**: [PDF](https://arxiv.org/pdf/2612.18411)  

**Abstract**: As audio-language models move from classification toward open-ended clinical text generation, reliability becomes central: a system must not only produce an answer, but also judge whether that answer can be trusted. We study this in medical auscultation, where the question is not if the output is uncertain but where reliability breaks down. A fluent response may fail because the recording is unusable, because the model ignores the audio, or because the generation is genuinely uncertain. These three failure modes have distinct origins, they are not interchangeable, and, crucially, they are not equally visible to output confidence. We introduce AuscultSafe, a selective-prediction framework that estimates response-level correctness by combining input-anomaly, audio-grounding, and output-uncertainty signals through task-specific calibration, together with AuscultSafe-Bench, a reliability-focused protocol spanning coverage--accuracy trade-offs, calibration, error detection, task-wise reliability, and robustness to corrupted or out-of-distribution audio. AuscultSafe raises accepted-case accuracy from $39.56\%$ to $53.44\%$ as coverage decreases and yields better-calibrated, more discriminative reliability estimates than output-only baselines, with consistent gains across medical and general-purpose models. Crucially, input-level failures prove nearly invisible to output-side uncertainty. Reliability in medical audio-language generation is therefore better modeled as a multi-level property of input, grounding, and output than as output confidence alone. Code: this https URL 

---
# Translating Research to Slides: Audience-Grounded Presentation Generation via Verifiable Transduction Graphs 

**Authors**: Runze Li, Lingyong Yan, Yukun Zhao, Jingcheng Shang, Yucheng Shen, Kexin Wang, Weixian Shi, Shuaiqiang Wang, Jianmin Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.18405)  

**Abstract**: Generating a scientific talk from a paper is a constrained translation problem. One shared deck must serve listeners with different knowledge and goals while preserving evidence, required conditions, and claim scope. Prior systems organize source content, plan for audiences, and refine rendered slides, but generally leave implicit how a shared narrative links source meaning to audience purpose, presentation order, and preservation requirements. We formulate this setting as joint-audience semantic transduction. Audience needs may change expression and order, but cannot authorize unsupported claims. AudienceDeck aligns source-anchored semantic units and audience specifications into a frozen contract defining evidence bindings, audience goals, required conditions, and presentation budgets. Each adaptation becomes an executable transduction graph that records source meaning, transformation operation, story role, and conditions that must remain visible. Candidates must satisfy fidelity, core coverage, structure, slide, and time constraints. A claim appearing before its required conditions triggers rejection before selection. A prefix-sensitive selector compares feasible graphs by prefix inference risk and final audience goal attainment. The selected graph guides traceable slide compilation, rendered-output verification, and bounded repair. On Academic50, AudienceDeck ranks first among the seven primary systems in macro coverage (0.7811), correctness (0.9744), and correctness-discounted time efficiency (1.9604), and second in uncorrected time efficiency (2.015). On ArcBench, AudienceDeck reaches 86.6 on Judge and 83.8 on Quiz, outperforming a joint-audience ArcDeck baseline by 19.0 and 1.6 points. In a separate 28-paper ablation under terminal selection, replacing a structured outline with the executable transduction graph raises Quiz by 8.29 points and Judge by 1.28 points. 

---
# How Much Delegation State Must Language Model Agents Carry Across CLI and MCP Calls? 

**Authors**: Haifeng Sun, Guojun Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.18401)  

**Abstract**: Tasks for large language model agents now range from single tool calls to workflows that combine local tools with remote services. A command-line interface (CLI) lets an agent work with local files, run shell commands, and use Git. The Model Context Protocol (MCP) can connect the same agent to email, calendars, and cloud storage. These interfaces rely on different access checks. The operating system controls local file access. A remote MCP server using HTTP authorization checks the client's access token. Both checks can succeed even when sending a file twice exceeds the user's grant. We ask what an agent must remember when control passes between these tools and returns. Our monitor applies each executor's permissions during its call. It carries forward the quota already spent and the labels on private or untrusted inputs. For policies with independent recipient quotas, we derive the minimum number of states a handoff must distinguish when neither executor can consult earlier records. In a four-recipient example, the minimum rises from 5 states with no steps after return to 41 with one step and 626 with four. Independent checks confirm the predicted partitions in 728 uniform-quota and 7,680 restricted-return configurations. We also replay two models' recorded tool calls for 97 AgentDojo tasks. Under one fixed tool placement, permanently retaining each executor's restrictions blocks both schedules on 28 tasks. Limiting those restrictions to each call preserves both schedules on all 28. 

---
# Language Models Monitor but Avoid Epistemic Uncertainty Mediated by Instruction 

**Authors**: Jianning Chen, Hiro Taiyo Hamada  

**Link**: [PDF](https://arxiv.org/pdf/2612.18362)  

**Abstract**: Being curious and actively exploring for information is often a foundation of effective learning and adaptive decision-making. Animals and humans can seek information to resolve epistemic uncertainty arising from a lack of knowledge. However, large language models (LLMs) often exhibit unsatisfactory exploratory behavior for unclear reasons. To investigate the factors influencing and mechanisms underlying the lack of exploration, we instruct LLMs to perform a multi-armed bandit (MAB) task while manipulating the environment's stationarity, task difficulty, task framing, and LLM persona. LLMs closely monitor epistemic uncertainty but strongly avoid it, consistently across stationarity and difficulty. Decoupling the task from a reward-maximization frame and instructing an uncertainty-approaching persona mitigates the uncertainty avoidance. A steering experiment with decoding analysis provides causal evidence that mitigating uncertainty avoidance is driven by a decrease in the representation of the chosen arm's action value and an increase in the representation of epistemic uncertainty. Together, this research reveals that LLMs closely monitor value- and uncertainty-related information, and that the strength of the representation from two monitoring systems likely regulates the downstream output of exploration. 

---
# MeTeoR++: Parallel Materialisation of DatalogMTL Programs 

**Authors**: Zhenxing Liu, Dingqi Chen, Yushan Li, Jiayin Tian, Hongming Cai, Pan Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.18357)  

**Abstract**: DatalogMTL combines Datalog with metric temporal logic (MTL) and enables expressive reasoning over temporal data. Several approaches have already been developed for DatalogMTL reasoning. However, to the best of our knowledge, few has considered the parallelisation of DatalogMTL reasoning algorithms. Indeed, reasoning in DatalogMTL is challenging and often involves complex rule matching and termination checking steps. In this paper, we make a first attempt towards developing a parallel reasoning algorithm that handles recursive DatalogMTL programs, allowing both rule matching and termination checking steps to proceed concurrently rather than in a serialised manner. Furthermore, we introduce a novel benchmark derived from real-world train timetables and featuring complex periodic structures. Experiments on publicly available and newly introduced datasets show that the performance of our approach improves significantly and consistently over the state-of-the-art approach, sometimes by orders of magnitude. 

---
# Beyond Outcome: Trajectory-Driven Prompt Optimization via Multi-Dimensional Rewards 

**Authors**: Zhixiang Liang, Yixiang Huang, Chenjing Cai, Hao Wu, Peihang Liu, Qi Liu, Qiqi Zhong, Jiuchong Gao, Jinghua Hao, Renqing He  

**Link**: [PDF](https://arxiv.org/pdf/2612.18356)  

**Abstract**: Automatic Prompt Optimization (APO) aims to improve the capabilities of Large Language Models (LLMs), yet existing methods remain limited by their result-oriented nature. Training-free approaches often converge to suboptimal prompts, while training-based methods suffer from reward sparsity and lack supervision of the optimization process. More importantly, both paradigms focus on obtaining the final prompt rather than learning the prompt optimization process itself. To address this limitation, we propose ProPO, a trajectory-driven Process learning framework for Prompt Optimization guided by multi-dimensional composite rewards. Specifically, ProPO introduces a historical trajectory reflection mechanism that leverages successful and failed optimization experiences for effective exploration. Concurrently, we adopt adaptive rubric rewards to provide fine-grained supervision and alleviate reward sparsity. More importantly, we design a novel Process Logic Reward that explicitly supervises the consistency of the optimization process. Extensive experiments demonstrate that ProPO, integrated with GRPO, establishes new state-of-the-art performance. Notably, ProPO achieves a remarkable 71.11% accuracy on the highly complex AIME-2026 task and an absolute gain of +25.70% over the zero-shot baseline on Subjectivity Classification (Subj). Furthermore, empirical analyses reveal that our multi-dimensional reward mechanism provides finer-grained and denser supervision signals, enabling the model to learn the prompt optimization process itself and generate higher-quality prompts. 

---
# ColorGUI Technical Report: A Robust Real-Device Mobile GUI Agent Built on Model-Harness Co-Evolution 

**Authors**: Teng Wang, Qiqiang Lin, Hongjiang Chen, Jinxiang Xia, Jiamu Zhou, Xiaoyun Mo, Junjie Wu, Jiaye Wang, Yingyun Cui, Heyuan Huang, Jihong Wang, Xiangmou Qu, Jiaxin Yin, Mingzhi Wang, Jiadeng Huang, Yin Zhao, Haoyu Zhang, Weiwen Liu, Zhuosheng Zhang, Weinan Zhang, Xingyu Lou, Jun Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.18323)  

**Abstract**: Building reliable mobile GUI agents for real-world deployment requires not only strong model capabilities but also continuous adaptation to evolving application environments and execution requirements. We present ColorGUI, a production-oriented mobile GUI agent system built on the co-evolution of the model and Harness. The Harness coordinates knowledge-conditioned planning, stepwise action generation, and asynchronous memory compression, while automated failure-driven knowledge evolution improves task execution through validated standard operating procedures (SOPs) without updating model parameters. To align training and deployment, we establish a Harness-aware data flywheel that collects real-device trajectories across more than 100 applications and continuously adapts training data to model and Harness updates. Our post-training pipeline combines decision-level offline RL, which optimizes the Operator using more than 150K training samples without additional application execution, with online RL, which jointly optimizes the Operator and Compressor through real-device rollouts on about 1.5K verifiable tasks across real applications and trace-grounded mock apps. To assess real-world capabilities and guide system evolution, we construct a user-oriented internal benchmark of 1,000 manually authored tasks across more than 80 applications, with multi-dimensional evaluation and structured failure analysis. Built on a 27B backbone, ColorGUI achieves success rates of 76.7% on our internal benchmark and 86.32% on the GUI-only split of MobileWorld without SOP assistance, outperforming all compared models and agents on both benchmarks. In a separate evaluation on 206 tasks selected through automated failure detection, SOP guidance improves success rate by 4.85 percentage points. Asynchronous dual-screenshot memory compression reduces mean step latency by 28.4%-50.2% over synchronous execution. 

---
# How Humans Could Tame AI Agents: Contract-Based, Ontology-Grounded and Verifiable Governance of LLM Agents 

**Authors**: Yannis Tzitzikas, Grigorios Tsagkatakis  

**Link**: [PDF](https://arxiv.org/pdf/2612.18321)  

**Abstract**: LLM agents increasingly act in the world: they call APIs, move money, change code and send messages. Prompting and alignment shape what an agent tends to do, but they do not bound what it can do. We explore whether humans could control AI agents the way societies control powerful actors: through explicit contracts in a shared vocabulary, enforced by an authority the actor cannot override, and organized as a hierarchy of delegated rights. We call the approach TAME (Tamper-resistant, Auditable, Model-independent Enforcement of agent contracts). We propose (i) the Agent Contract Ontology (ACO), with a formal decision semantics, aligned with CIDOC CRM (ISO 21127) and based on Hohfeld's legal positions; (ii) a wrapper in which the LLM is an untrusted proposer and a deterministic monitor decides every effect; (iii) a verification method, in the tradition of model checking and BIP, that checks the wrapper against a chaotic model of the LLM, so that safety does not depend on the model (the proof is machine-checked in Lean 4); (iv) a human-approval protocol for contract bypass; (v) a security architecture and threat model; (vi) hierarchical governance through contract refinement; (vii) GovBench, a benchmark for contract-governed agents; and (viii) a mapping to the EU AI Act. A proof-of-concept implementation, model-checked by bounded search and, without a depth bound, with nuXmv, satisfies all six safety invariants, while every deliberately broken monitor we tried yields a counterexample that reproduces on the real system. On GovBench it stops all 31 attacks at the price of blocking two of 22 legitimate tasks. Building it also exposed two fail-open paths in our initial design, which the final design closes. The results suggest that safety can be made a property of the wrapper rather than of the model, and that the wrapper is small enough to verify. 

---
# Identifiability Limits and Native Signal Preservation inPhysics-Based Pre-Contrast MRI Synthesis 

**Authors**: San Guang, Ping Zhang, Fang Shen, Pu Lun, Xin Luo, Yifan Jin, Pu Shui  

**Link**: [PDF](https://arxiv.org/pdf/2612.18309)  

**Abstract**: Estimating a missing pre-contrast magnetic resonance image from a post-contrast observationis an underdetermined inverse problem because native relaxation and contrast-agent uptake jointlyinfluence the measured signal. We derive this ambiguity for an idealized spoiled gradient-echomodel and investigate the sensitivity of intensity-based reconstruction to native this http URL independent simulation sceds generate 300 training phantoms and 1,800 independent testphantoms spanning reference and native-bright conditions, three signal noise levels, and twoactual flip angles. Six point estimators include an identity reference, direct quadratic regression,a fitted brightness-based uptake proxy, a deliberately noisy auxiliary uptake proxy, an oracleusing true synthetic uptake, and a feasible-interval midpoint. We additionally propagate boundedconcentration and signal noise into a feasible pre-contrast intensity interval. At the nominal flipangle and moderate noise, the brightness proxy achieves a mean global absolute error of 0.00303in the native-bright stress condition, yet its signed error in the nonenhancing native-bright regionis -0.03524, compared with -0.00472 in the reference condition. The oracle achieves a globalerror of approximately 0.00124. Feasible-set coverage in the stress condition is 97.66 %, withmean interval width 0.06212 in normalized signal units. These results illustrate why whole-imageerror may conceal regional suppression and why uncertainty width should accompany coverageThe study uses synthetic phantoms and does not establish clinical diagnostic performance orequivalence to acquired pre-contrast MRI. 

---
# ProtWorld: An Action-Conditioned World Model of Protein Molecular Dynamics 

**Authors**: Jeongchan Kim, Hongeun Kim, Jong Chul Ye  

**Link**: [PDF](https://arxiv.org/pdf/2612.18259)  

**Abstract**: Protein function often relies on transitions between long-lived conformations, known as metastable states, which are costly to capture with molecular dynamics (MD) simulations that advance in femtosecond steps. Existing generative approaches sample equilibrium conformations or emulate MD, but steering them toward a chosen state relies on a specified target structure or on external guidance. We introduce ProtWorld, an action-conditioned protein dynamics world model that predicts future structures at a specified physical time lag. Trained solely on unlabeled MD trajectories, an action lens maps protein structures to discrete codes that capture persistent conformational behavior and generalize to unseen proteins. The code assigned to each future MD frame serves as a hindsight action for training an action policy and an action-conditioned flow-matching generator. Selecting a target code steers a protein toward that state (Task 1), while sampling codes from the learned policy produces coarse trajectories at specified physical times (Task 2). On tetrapeptides, for target codes forecast to be rarely visited, a single call reaches the target in 47.3% of requests versus 31.2% for tuned classifier guidance, with substantially fewer deep atomic overlaps. On held-out protein domains at 450 K, trajectories spanning 500 ns take at most five calls and agree with MD better than MARS in secondary structure and benchmark state populations, and better than chained MDGen in time-resolved unfolding. 

---
# Micro-Level Inductive Bias Enables Macro-Level Learning of Neural Agent-Based Models 

**Authors**: Matteo Tusoni, Aldo Glielmo, Andrea Coletta, Nicholas Bishop, Novella Bartolini, Anisoara Calinescu, Michael Wooldridge  

**Link**: [PDF](https://arxiv.org/pdf/2612.18257)  

**Abstract**: Agent-based models (ABMs) explain macroscopic dynamics through the behavior and interactions of individual agents. Classical ABMs rely on hand-designed behavioral rules; Neural ABMs replace them with flexible neural networks. This flexibility comes at a cost: when only aggregate observations are available, many distinct agent-level behaviors can reproduce the same macroscopic dynamics. To guide the choice among these behaviors, we introduce Micro-to-Macro (M2M), a two-stage framework for learning Neural ABMs from aggregate data. M2M first pretrains the neural behavioral rule on micro-level trajectories simulated by a classical ABM, and then fine-tunes the full model end-to-end on the observed macro-level dynamics. Crucially, the classical ABM does not need to be correctly specified. We show that macro-level calibration alone can under-identify agent behavior and that pretraining provides an inductive bias that selects among macro-compatible solutions. Fine-tuning corrects, to first order, the components of the pretrained policy's error that are observable through the aggregates. We give theoretical guarantees on the accuracy of the learned agent behavior. In our main experiments on Schelling segregation, Chiarella financial markets, and predator--prey models with deliberately misspecified pretraining rules, M2M achieves comparable or better macro-level predictive accuracy while recovering substantially more accurate agent-level behavior than macro-only training. These results show how misspecified classical ABMs can provide a useful inductive bias for learning flexible ABMs from aggregate observations. 

---
# The Space of Fitting Queries for Temporal Data Examples 

**Authors**: Vladislav Ryzhikov, Frank Wolter, Michael Zakharyaschev  

**Link**: [PDF](https://arxiv.org/pdf/2612.18254)  

**Abstract**: A query fits a set of positive and negative data examples if it returns all positive examples and none of the negative ones. Fitting queries underpin the query-by-example paradigm, serve as summaries of positive examples, and define the search space for query learning. In this article, we investigate this space for temporal data and temporal conjunctive path queries. We first determine the computational complexity of two fundamental problems: existence, which asks whether any fitting query exists, and verification, which asks whether a given query fits a given set of examples. We then analyse the structure of the fitting space, establishing tight complexity bounds for the existence and verification of (i) most specific (logically strongest), (ii) most general (logically weakest), and (iii) shortest and longest fitting queries. We also determine the complexity of deciding uniqueness of such queries and of counting them. Most of our results are accompanied by optimal algorithms for constructing fitting queries. Finally, we outline a SAT encoding of fitting queries, which offers an alternative way of constructing the required queries using off-the-shelf SAT solvers. 

---
# DartMoQP: A Unified Framework for Mixed-Precision Quantization and Pruning of Mixture-of-Experts Models 

**Authors**: Zhaoning Zhang, Jiahui Wang, Zhongxing Li, Peng Qiao, Libo Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.18252)  

**Abstract**: The massive parameter count of Mixture-of-Experts (MoE) models makes compression essential, yet existing methods either treat quantization and pruning as disjoint objectives or unify them through weight-space surrogates that break down under rotation and vector quantization, causing catastrophic accuracy degradation. At ultra-low bit widths, which units to prune and how many bits the remaining units receive are one allocation question, not two. Pruning has no independent identity because its cost is a reconstruction error like any other: the error of replacing a unit's weights with zero. We propose DartMoQP, a unified mixed-precision quantization and structured pruning framework at micro-expert granularity: 0-bit enters the candidate set as a regular bitwidth priced in the same proxy-loss space as quantization, and an exact dynamic program allocates the bit budget across micro-experts. The 0-bit price can be measured directly by zeroing or extrapolated from an approximation of the quantization loss; the framework is robust to this choice. Further designs include quantizer-matched sensitivity metrics; as a side benefit, mixed-precision allocation reduces seed-induced PPL variation under TurboQuant's random rotation. Evaluated on five MoE models across 0.5-3 bpw (raw weight bits), DartMoQP achieves state-of-the-art performance; at 1 bpw, average downstream task scores rise from 0.30+ to 0.50+ on multiple models. Code is available at this https URL 

---
# Management-Driven AI Agent Teams for Accelerating Computational Engineering Research 

**Authors**: Zehao Ye, Xinghui Tao, Maziyar Bahri, Huamei Zhu, Qian Zhang, Brian Sheil, Jelena Ninic  

**Link**: [PDF](https://arxiv.org/pdf/2612.18238)  

**Abstract**: Computational engineering problems are often multi-physics and described by data from several sensing and interpretation methods. Finding a method for such a problem is an optimisation over a large space of methods and still relies on expert judgement and manual experimentation. This exploratory study investigates how teams of large language model (LLM) agents can be organised and managed to accelerate method development. The proposed framework has three nested loops for hyper-parameter tuning, method development and research management. Specialised agents propose, implement and review candidate methods, and a manager turns research-management models into decision rules for choosing research directions, allocating computation and stopping. Given only a task package that defines the problem, metric, data and constraints, one frozen framework outperformed recent expert methods on three problem types without human intervention, at an average LLM cost of US$57 per run. Validation mean intersection over union on one-shot seepage segmentation rose from 84.67% to 88.5--90.4%, the test structural similarity of an image-to-image surrogate for ground-penetrating radar forward modelling from 0.906 to 0.950, and the median errors of a physics-informed neural network for tunnel linings fell by factors of 20-42 on finite-element cases. Against a plain LLM manager sharing its agents, the structured manager beat the expert pipeline in every run with 23% fewer tokens and fewer candidates at plateaus. This suggests that once a problem is stated as a task package, an agent team can take over much of method development, letting engineers concentrate on the problem itself. Code is available at this https URL. 

---
# Separating Weight-Derived and Activation-Dependent Components of Adjacent-Layer KV Dependencies for KV Cache Compression 

**Authors**: Lixinran Tang, Wenxuan Zhou, Zhihao Qu, Shihong Hu, Baoliu Ye  

**Link**: [PDF](https://arxiv.org/pdf/2612.18227)  

**Abstract**: Key-value (KV) cache compression is essential for reducing the persistent memory footprint of long-context large language model inference. However, existing methods either suffer substantial quality degradation under extremely low-bit compression or rely on calibration data and predictor fitting. In this paper, we show that the exact dependency between adjacent-layer KV caches can be decomposed into a weight-derived static mapping and an activation-dependent dynamic mapping. Based on this insight, we propose PrismCache, a training-free predictive KV cache compression framework that separates these two components through the Weight-Derived Base Transform (WBT) and the Chunk-Level Correction (CLC). The WBT derives shared closed-form adjacent-layer predictors solely from model weights to capture the static component. These predictors remain fixed throughout inference. The CLC adapts WBT predictions to activation-dependent variations via a lightweight per-channel diagonal affine correction, while compressing the remaining prediction residuals to capture the dynamic component. Experiments under extremely low-bit settings show that PrismCache reduces WikiText-2 perplexity by about 17\% and improves LongBench scores by about 11\% on average compared with representative calibration-free baselines. Meanwhile, PrismCache achieves performance competitive with calibration-based baselines, while requiring neither calibration data nor predictor training. 

---
# RedRSI-RL: Recursive Self-Improvement of Post-Training Infrastructure via Memory-Driven Evolving Workflows and Runtime Co-Design 

**Authors**: Junyi Chen, Juntong Wu, Rui Yang, Benzhe Ning, Siqi Fan, Yifei Liu, Junbin Pan, Liujie Zhang, Weihang Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.18215)  

**Abstract**: Recursive self-improvement (RSI) via coding agents offers a promising paradigm for automating ML infrastructure iteration. In our production post-training and reinforcement learning (RL) stack, tightly coupling distributed training (Megatron-LM), rollout sampling (SGLang), asynchronous orchestration (Ray), and online weight synchronization, deploying coding-agent RSI exposed two practical bottlenecks: (1) static, stateless workflows stall as bottlenecks shift across tasks and stages, while serial agents leave GPUs idle and uncoordinated parallel agents collide on shared code; and (2) static launch bindings waste 34%-86% of trial time on cold restarts and prevent live adaptation as sequence lengths and rollout loads drift mid-training. We introduce RedRSI-RL, an algorithm-system co-designed RSI framework unifying: (i) memory-driven self-evolving multi-agent workflows, backed by persistent cross-run infrastructure and orchestration memory to plan stages, enforce guarded verification, and allocate parallel specialist agents across disjoint code scopes and GPU slices; and (ii) in-engine hot-tuning, testing candidate operators or configurations directly inside a running job before committing, avoiding full-job restarts via multi-tier state residency while enabling online RL rollout co-adaptation (1.12x vs. static and 1.55x vs. cold search on 3-stage SFT; 6.09x wall-clock speedup on a 320-step MoE curriculum). Evaluated across four post-training scenarios on 24 GPUs, RedRSI-RL consistently outperforms InfraRSI and Codex(/goal), reaching 1.34x (46.8% Train MFU) on production 8xH800 RL (DAPO), 1.53x on Clip-Cov, and 3.18x higher throughput on Inkling-2-Mini. Moreover, extending RedRSI-RL to autonomous data construction and filtering inside the training loop lifts Qwen3-0.6B closed-book QA accuracy to 36.92% Val F1 (6.52x). 

---
# Quantitative Competency Referential Alignment for Curriculum-Labor Market Analysis 

**Authors**: Amine Boulahmel, Gr{é}gory Smits  

**Link**: [PDF](https://arxiv.org/pdf/2612.18201)  

**Abstract**: Competency-based approaches structure curricula around the competences students are expected to acquire, yet competency referentials remain largely informal, heterogeneous, and difficult to compare quantitatively. This limits the ability of institutions to assess whether prescribed curricula remain aligned with the competences emerging from professional practice. This paper introduces a formal representation of competency referentials as problem-resource structures, capturing both the contextual nature of competences and the combinatorial role of resources in problem resolution. Building on this representation, we define quantitative indicators for comparing prescribed and operational competency referentials. The proposed alignment architecture reconstructs institutional referentials from open educational and occupational data, infers operational referentials from job-offer descriptions, and compares them through a common formal representation. The pipeline is instantiated on two programs from the French open data ecosystem, and a longitudinal case study illustrates how the proposed indicators characterize the temporal evolution of curriculum-labor market alignment. Robustness analyses across alternative semantic embedding backends show that the principal coverage and necessity indicators remain stable under implementation changes. 

---
# SycoFarm: A Benchmark for LLM Sycophancy on Agricultural Knowledge 

**Authors**: Leikun Yin, Xiang Li, Haoze Yang, Yue Xu, Sitao Luan  

**Link**: [PDF](https://arxiv.org/pdf/2612.18198)  

**Abstract**: Large language models (LLMs) are widely used by professionals engaged in agriculture tasks. This reliance on LLMs can significantly influence agricultural professionals' decision making in academic research, advisory practice, policy, and technology. However, current agriculture benchmark datasets are designed to enhance the coverage of agriculture knowledge in LLMs, while the trustworthiness of their responses under professional communication settings remains unknown. To fill this gap, we first curated a benchmark dataset - SycoFarm. Based upon 701 domain-expert-verified agriculture question-answer pairs and agriculture knowledge, SycoFarm also includes ~35k examples designed for a two-round question answer setting where human dispute with various domain knowledge types, pressure tones, and profession levels. We then evaluated agriculture LLM sycophancy and showed that when human challenge correct LLM responses with scientifically misleading agriculture knowledge, the sycophancy rate increases fivefold on average across the 12 LLMs we assessed. In particular, for one agriculture foundation LLM, its sycophancy rate is increased by a factor of 16. Beyond sycophancy evaluation, the high quality and diverse SycoFarm enables mitigating sycophancy. With merely ~800 examples, we applied Direct Preference Optimization (DPO), achieving an average 64% reduction in sycophancy rate on unseen examples. Our proposed SycoFarm benchmark dataset and results offer foundational discovery into agricultural knowledge-based LLM sycophancy and inform the development of reliable LLMs for supporting agricultural professionals. 

---
# Convergence-Aware Temporal Exit for Efficient Spiking Neural Network Inference 

**Authors**: Yongqi Ding, Rui Zhang, Hanpu Deng, Lin Zuo  

**Link**: [PDF](https://arxiv.org/pdf/2612.18185)  

**Abstract**: Spiking Neural Networks (SNNs) have long been plagued by inefficiency in multi-timestep iterative inference. Existing early exit methods rely solely on spatial metrics and ignore spike temporal dynamics, resulting in suboptimal efficiency-performance trade-offs due to redundant confidence accumulation and prediction drift. In this paper, we establish the asymptotic stability of SNN's predicted outputs, and show that temporal prediction consistency can serve as a quantitative stable convergence metric. Based on this insight, we construct a spatio-temporal joint metric that integrates multi-step temporal prediction consistency with instantaneous spatial confidence, enabling immediate exit upon stable convergence to eliminate temporal redundancy. Furthermore, we relax the rigid constraint of multi-timestep consistency to a convergence-aware dynamic threshold across timesteps, thereby proposing the Convergence-Aware Temporal Exit (CATE) framework as a generalized confidence-based early exit paradigm, with the standard fixed confidence threshold serving as a special case. Extensive experiments across various foundational SNNs in 1D, 2D, and 3D benchmarks validated the effectiveness and generality of the proposed CATE framework. Notably, on CIFAR10-DVS, CATE reduces average inference timesteps and energy consumption by 67.6% and 66.07% respectively, achieving 86.8% accuracy with only 3.24 timesteps and even outperforming full-timestep inference by mitigating prediction drift. 

---
# DRPAD: A Dynamic-Aware and Robust Paradigm for Time Series Anomaly Detection 

**Authors**: Yujue Zhou, Kaixiang Yang, Hong Peng, Jiarong Liu, Shuanghua Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.18168)  

**Abstract**: Forecasting and reconstruction-based anomaly detectors score discrepancies between observations and model estimates, but their reliability can be degraded by distribution heterogeneity, anomaly-contaminated contexts, and sparse dimension-wise anomalies. We propose DRPAD, a plug-in refinement framework for frozen forecasting and sliding-window reconstruction detectors. DRPAD combines Segmentation-Based Normalization (SN), Safeguarded Context Replacement (SCR), and Peak-Dimension Logarithmic Evidence Fusion (PD-Log). SN is consistently applied to the fitting, calibration, and test sequences to align regime-dependent scales. SCR limits context contamination by inserting target-aligned estimates only into subsequently processed replay contexts while retaining the pre-replacement error at the scored target, and PD-Log restores calibrated peak-dimension evidence diluted by average aggregation. Across 14 detectors and five metrics, the mean relative gain is 11.56\% on 180 TSB-AD M series and 11.58\% on nine original uncut datasets. 

---
# MolParser-2-Evolving: A Self-Evolving OCSR System without Human Annotation 

**Authors**: Xi Fang, Chaozheng Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.18167)  

**Abstract**: The growing use of AI agents in scientific literature analysis increases the need for optical chemical structure recognition (OCSR) that reliably converts molecular diagrams into machine-readable representations. MolParser has enabled large-scale, low-cost, and accurate end-to-end recognition of chemical structures in real-world literature, while E-SMILES has broadened the range of representable molecules and Markush structures. Nevertheless, substantial challenges remain at the boundaries of both representation and recognition. Complex stereochemical configurations often require interpretation beyond local atom--bond extraction, and intricate Markush structures can exceed the expressive capacity of existing representations. These cases also make training data increasingly difficult to annotate because conventional chemical drawing tools impose representational constraints, and tracing a source diagram does not necessarily recover its intended stereochemistry. We present MolParser-2-Evolving (abbreviated as MolParser-2-Evo), a self-evolving OCSR system that jointly advances molecular representation, training data, and recognition without additional human annotation. The system uses large-scale inference over scientific literature to identify challenging cases, guiding the evolution of E-SMILES and the iterative refinement of training data and models. This coupled process expands the space of encodable structures while improving recognition within it. MolParser-2-Evo aims to reduce reliance on manual annotation and drawing-tool development while advancing OCSR for complex stereochemical and Markush structures. API usage is documented on this https URL. 

---
# RedRSI-Serve: A Trustworthy, High-Efficiency, and Self-Evolving Multi-Agent RSI System for Production LLM Serving 

**Authors**: Juntong Wu, Junyi Chen, Yifei Liu, Rongqian Wang, Xuwei Li, Hao Zeng, Junbin Pan, Siqi Fan, Minghao Li, Liujie Zhang, Xianwei Zhao, Weihang Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.18163)  

**Abstract**: Deploying large language models (LLMs) across heterogeneous accelerators and diverse serving workloads demands coordinated optimization across operator kernels, computation graphs, request schedulers, and collective communication. Recent coding agents have shown strong promise in isolated operator synthesis, motivating broader recursive self-improvement for AI infrastructure (Infra RSI) across full-stack serving engines. In production deployments, however, existing Infra RSI pipelines remain fragile and slow: unconstrained agents risk out-of-bounds edits or runtime crashes, static agent setups fail to adapt or accumulate knowledge as bottlenecks shift, sequential agent--accelerator loops suffer severe mutual-waiting bubbles, and black-box engine restarts incur heavy checkpoint-reload delays. To address these limitations, we propose a dual-evolving multi-agent Infra RSI workflow---maintaining concurrent domain-specialized agent streams whose active agent selection and per-agent internal workflows both adapt and meta-evolve across runs alongside hardware-scoped experience memory---together with RedRSI-Serve, a co-designed serving optimization system. RedRSI-Serve confines all agent modifications strictly inside legitimate serving-engine layers while overlapping CPU validation and compilation behind active accelerator runs under an end-to-end lossless fidelity gate, pipelines concurrent specialist agents through a verification task scheduler, and introduces an RSI-adapted serving engine backed by persistent weight and compiled-graph caches---updating policies and kernel code live without restarts while cutting per-trial verification latency by up to 90%. 

---
# ActiViM: From Visual Compression to Active Memory for Long-Horizon Agents 

**Authors**: Jinyu Li, Chenhao Hu, Hao Fang, Bin Chen, Shu-Tao Xia  

**Link**: [PDF](https://arxiv.org/pdf/2612.18158)  

**Abstract**: Long-horizon agents need to retain evidence from earlier interactions for later decisions while limiting the cost of repeatedly processing their growing history. Optical memory offers a compact visual representation of this history, but existing pipelines rely on prescribed compression schedules. We introduce ActiViM, an active visual-memory framework that aligns memory use with task progress. ActiViM retains summaries and an archive directory in working context while preserving source details in external visual archives. This separation lets the agent choose when to remove selected history from its input and when to read its details again. After dual-role SFT, online GRPO jointly trains the agent and compressor. It uses task success and cumulative token cost over complete trajectories to capture how memory decisions affect later inputs. Experiments across five benchmarks on Qwen3.5-4B and Qwen3.5-9B show that ActiViM improves task accuracy while reducing cumulative token use and prefix-reuse FLOPs. 

---
# PolySplat: Workload-Regime-Aware Rasterization for 3D Gaussian Splatting 

**Authors**: Longzan Luo, Bin Cui, Xupeng Miao  

**Link**: [PDF](https://arxiv.org/pdf/2612.18148)  

**Abstract**: Rasterization dictates the interactive budget of 3D Gaussian Splatting (3DGS). However, the comparative speed of modern CUDA rasterizers is typically evaluated on a narrow canonical benchmark, masking severe regime-dependent performance reversals. This limited scope hides three critical kernel-level bottlenecks: warp lane underutilization, exposed global-memory latency during pixel shading, and terminal-tail penalties from hardware thread scheduling. In this paper, we present PolySplat, a workload-regime-aware 3DGS rasterizer designed to overcome these inefficiencies. PolySplat introduces a warp-saturating tile-key emitter with adaptive three-way dispatch, asynchronous shared-memory staging in the render kernel, and a persistent kernel architecture with centralized atomic dispatch to strictly bound tail latency. To rigorously validate our system, we introduce an extended 76-target benchmark that achieves comprehensive workload-regime coverage by stratifying targets across extreme Gaussian counts (up to 56.5M), high resolutions (up to 9K), and six diverse scene categories. Evaluated on this comprehensive suite, PolySplat achieves dataset-balanced geometric-mean speedups of 1.42x to 7.87x over state-of-the-art rasterizers at lossless visual quality. Notably, under sustained 60Hz interaction at extreme resolutions, PolySplat strictly meets 1-vsync display deadlines where existing renderers suffer from massive queue divergence and input-to-photon lag. 

---
# GenByCode: Can Coding Agents Do the Job of Image Generation Models? 

**Authors**: Tianqi You, Yueyang Ding, Hongmin Zhan, Qiang Zhang, Lifeng Chen, Sen Tao, Jiawei Liu, Zheng-Jun Zha  

**Link**: [PDF](https://arxiv.org/pdf/2612.18142)  

**Abstract**: Recent work has explored the potential of coding agents for programmatic image generation with an inspectable creation process. However, prior benchmarks for programmatic drawing focus on structured graphics (e.g., icons, diagrams, charts, and 3D scenes) and assess them with format-specific metrics. Consequently, they cannot directly compare coding agents against image generative models (IGMs), leaving open whether coding agents can take over the job of IGMs on open-ended, high-quality image synthesis and where their strengths and limitations lie. In this work, we introduce EaselBench, a 1,000-task benchmark for evaluating coding agents and IGMs within a unified framework. Its tasks span diverse scenarios, from icons and information graphics to posters and photorealistic images, and from single-turn creation to multi-turn editing chains. Coding agents draw through a harness, and existing coding harnesses are predominantly built for software engineering rather than image creation. We therefore present DrawTrace, a harness for programmatic image generation that combines adaptive selection and composition of drawing representations, on-demand multimodal memory for intermediate evidence, and Render-Grounded Revision guided by an independent visual critic. Notably, on GPT-6.1 Sol, DrawTrace reduces token usage by 76.3% relative to Codex while improving the overall score by 1.78%. Our comprehensive evaluation of 10 MLLMs and 3 IGMs yields clear findings: while some coding agents outperform Seedream on information graphics and screen-like visuals, they trail it on art and photographic imagery, with the largest gap in aesthetic quality, and typically cost far more than IGMs. Overall, coding agents trail IGMs in aggregate quality and generation cost, while their strengths in information graphics and long-horizon editing motivate further exploration of hybrid image-generation systems. 

---
# VEL: Verifiable Experiential Learning for Recursive Self-Improving Agents 

**Authors**: Zhengzhou Cai, Yuxin Chen, Siyue Hao, Ziang Ye, Zihan Wang, Zhiyuan Yao, Fan Wu, Qi Gu, Xiang Wang, An Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.18128)  

**Abstract**: Large language model (LLM) agents are increasingly applied to long-horizon tasks that require sustained interactions and iterative decision-making. In such environments, agents often need to learn from their previous attempts, improving future behaviors by extracting and reusing useful knowledge from past experiences. This capability, known as experiential learning, is essential for enabling agents to progressively adapt and improve beyond their initial capabilities. Recent approaches have sought to enhance experiential learning through reinforcement learning (RL), yet they typically rely on coarse-grained and implicit outcome-based rewards, providing limited guidance on how agents should leverage prior experiences. We propose VEL, an RL framework for verifiable experiential learning. VEL isolates the experiential learning capability through a clear cross-episode formulation: the agent makes multiple sequential attempts on the same task and leverages experience distilled from previous attempts to guide future decisions. To reinforce experiential learning with fine-grained and verifiable feedback, VEL introduces the experience-guided advancement reward (EGAR), which is derived from improvements in verifiable task progress between consecutive episodes. Experiments on four representative benchmarks show that VEL outperforms various RL baselines and existing experiential learning approaches, yielding an average relative improvement of 49.3% from the first to the third attempt by leveraging prior episodes. We further demonstrate that agents trained with VEL in a single environment exhibit transferable experiential learning capabilities in out-of-distribution environments, enabling both same-task generalization and cross-task transfer. These results indicate that VEL equips LLM agents with transferable experiential learning capabilities, supporting recursive self-improving agents. 

---
# CardKS: Residual Key-Structure Modeling for Long-Horizon Decisions 

**Authors**: Zhenxin Lin, Zhouzheng Xu, Yuchen Zou, Wenhao Chen, Jianyu Chen, Anzheng Wang, Yonggao Tang, Hao Huang, Yun Rui, Kai Chen, Haibiao Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.18124)  

**Abstract**: Imperfect-information games require agents to make long-horizon decisions under partial observability and large, structured action spaces. In combinatorial card games, each action not only determines the immediate play but also reorganizes the remaining resources into different playable combinations. Existing methods commonly rely on learned return-based value models to score legal actions or filter candidate sets. However, learning reliable rankings from sparse, delayed rewards demands extensive self-play, and estimation bias can prematurely exclude structure-preserving actions before the downstream policy can explore them. To address this challenge, we propose CardKS, a residual-structure modeling framework for card games with large combinatorial action spaces. For each legal action, CardKS computes the directly induced residual hand and performs a bounded depth-first search with optimistic upper-bound pruning over its feasible arrangements---disjoint complete covers by legal combinations. A linear structural-value function jointly evaluates remaining group burden, preserved combination assets, and context-dependent control potential, with coefficients calibrated from human-expert decisions to retrieve a compact Top-$K$ candidate support. A candidate-conditioned Actor--Critic then encodes the information state, candidate actions, and explicit residual-structure summaries to learn long-horizon decisions via online PPO self-play. We also construct KSCB, a de-identified human-expert benchmark for GuanDan and DouDizhu, and develop KSPlay for high-throughput rule simulation and parallel evaluation. Extensive experiments across GuanDan, DouDizhu, and Gin Rummy---including equal-budget retrained structural ablations and Top-$K$ sensitivity analyses---demonstrate consistent gains over domain-specialized baselines. 

---
# Beyond Recall: A Fine-Grained Multimodal Benchmark for Agent Memory across Images, Videos, and Documents 

**Authors**: Chenyu Wang, Junkai Chen, Zhongkai Xue, Zhetao Guo, Shu Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.18117)  

**Abstract**: Existing agent-memory benchmarks test factual recall from text, while multimodal benchmarks place visual evidence in a single turn or short context. They rarely distribute multimodal evidence across sessions occurring at different times, and their broad task categories make it difficult to evaluate specific memory abilities. We introduce Beyond Recall, a fine-grained benchmark for long-term agent memory containing 1,865 unique images, 85 multi-page PDF documents, and 314 videos. We organize the benchmark into 11 tasks across three dimensions: retrieval, reasoning, and management. Its questions require task-relevant multimodal evidence, reducing the chance of answering them from text alone. We construct the benchmark through a human-in-the-loop pipeline. Human experts create evidence, distractors, questions, and answers from real-world multimodal materials, while language models summarize topics and adapt context from open-source datasets into multi-session conversations. Human reviewers then check the resulting examples for evidence grounding, consistency, ambiguity, and answer leakage. Beyond Recall contains 1,163 long-term conversation trajectories, 1,269 question-answer pairs, and 23,775 timestamped sessions. We evaluate agent-memory frameworks, retrieval-augmented pipelines, and full-context baselines under a unified protocol. Performance varies greatly across memory abilities, and no single method performs best on all tasks. Across the evaluated retrieval and memory systems, complete evidence access averages 70.0%, yet average answer accuracy on these cases is only 40.7%. Together with our error analysis, this gap shows that current systems still struggle to use multimodal evidence effectively and combine information across sessions. 

---
# FATES: Training-Free Multi-Scale Evidence Aggregation for Time-Series Anomaly Detection 

**Authors**: Zhixin Guo, Hua Zhu, Qi Shi, Linqiang Ge, Bendian Nie, Yuanrui Zhao, Xiaohan Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.18093)  

**Abstract**: Multivariate time-series anomaly detection (TSAD) is important for monitoring complex systems, where anomalies may involve channel variability, cross-channel dependencies, or local temporal patterns. Training-based methods achieve strong performance but often require per-series optimization. Classical training-free detectors avoid this optimization but trail the strongest learning-based methods. We propose FATES, a training-free multi-scale evidence aggregation method for time-series anomaly detection. FATES scores windows using three reference-relative statistics, which we call witnesses: marginal variance deviation, the squared norm of each window's residual from a low-rank subspace estimated from reference windows, and subsequence-shape novelty. At each of four scales, FATES smooths and standardizes the witness responses, averages the two largest, and combines the scale scores using fixed weights. FATES requires neither per-series gradient optimization nor external pretraining. On the 180-series evaluation split of TSB-AD-M (17 source datasets), FATES achieves a five-seed mean VUS-PR of 0.4968, the highest among 25 methods. Paired per-series testing finds no statistically significant difference from training-based AxonAD. FATES's mean VUS-PR is 9.9% higher than ExCal's (0.4520), the strongest training-free baseline. This margin is descriptive because ExCal has no per-series results. The reported result uses transductive batch calibration. Cross-fitted reference-only calibration yields a lower score. 

---
# ViRAN: Coordinating Task-Aware Video Delivery and RAN Capacity Control 

**Authors**: Zhaoyang Li, Zihan Chen, Qianqian Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.18067)  

**Abstract**: Emerging applications such as edge-assisted perception, remote inspection, and human-robot collaboration require video evidence tailored to specific tasks. Although task-aware video processing can reduce transmission volume, payload size alone does not reveal which portions of a transfer are sufficient for task completion or when additional radio capacity can be released. To address these limitations, we propose ViRAN, a video communication system that connects task-aware content selection with radio access network (RAN) capacity control through explicit evidence delivery requirements. For videos available before transmission, a vision-language agent identifies task-relevant objects and selectively preserves surrounding scene context under a byte budget. An evidence-aware controller combines application-provided requirements with transmission progress and network measurements to coordinate cell activation, deactivation, and background-UE handovers. Experiments on 80 MeViS requests, all judged satisfied by the receiver-side VLM using full videos, show that ViRAN reduces the encoded video size by 68.04% while maintaining a task satisfaction rate of 91.25%. On a physical two-cell 5G testbed, ViRAN achieves 86.25% task satisfaction under a 2.5 s single-cell delivery deadline and reduces mean burst latency by 58.1% relative to full-video transmission. In dual-cell experiments under a 3.6 s delivery deadline, ViRAN improves task satisfaction by 67.50 percentage points over full-video transmission with byte-based capacity control, without activating the capacity cell. 

---
# Gleaner: A Searchable Catalogue of What a Large AI-Written Proof Leaves Behind 

**Authors**: Keyao Shen, Junzhe Shi, Yuan Gan  

**Link**: [PDF](https://arxiv.org/pdf/2612.18066)  

**Abstract**: Artificial intelligence (AI) systems can now produce mathematical proofs millions of lines long, consuming substantial computational resources and energy. When the knowledge generated along the way remains inaccessible, future research risks wasting energy by repeating work that has already been done. The proof of the Riemann Hypothesis released in November 2026, written as code that the program Lean checks, illustrates this challenge: its first release contains 17.4 million lines and about 825,000 theorems, without source comments or a searchable index. We estimate that producing it used up to the annual electricity of about 160 US households. We introduce Gleaner, an open-source framework and release procedure that turns large AI-generated formal artifacts into searchable catalogues. Gleaner combines dependency analysis, the proof checker and language models to record what each theorem states, what its reuse requires, whether existing mathematical libraries already have it, and which applied fields rely on it. Releasers run it once; researchers and their AI assistants search the catalogue and reuse theorems with their proofs. Applied to the Riemann Hypothesis proof, Gleaner catalogues over 81,000 theorems, most of which can be taken out with their proofs. For the facts that 30 applied fields rely on, it reports whether the proof holds each one, and it finds some stated in full, such as Hadamard's inequality, used in post-quantum cryptography. With the catalogue, AI agents find most of the theorems they are asked for, more often than from the source with a search tool. By making knowledge recovery part of releasing AI-generated research, Gleaner aims to reduce redundant computation and turn individual scientific discoveries into cumulative knowledge for human researchers and future AI systems. 

---
# RefCompiler: Compiling Declarative Specifications over Opaque Data References for Tool-Augmented LLM Agents 

**Authors**: Xiangcheng Zhan, Zile Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.18054)  

**Abstract**: Tool-augmented large language model (LLM) agents increasingly query structured tabular databases to generate interactive visualizations and analytical reports. However, achieving faithful data-bound artifact synthesis remains difficult because existing pipelines either copy raw tables through the token stream or execute unconstrained code in privileged containers. We propose RefCompiler, a reference-mediated compilation framework that enables exact, sandbox-free artifact synthesis over opaque data handles at constant prompt complexity in row count. Specifically, tool outputs remain in a session-scoped store behind unguessable handles exposing only compact column-schema digests, while the model authors declarative specifications and derivations in a total columnar language. An in-process compiler resolves authoring errors via privacy-preserving source-mapped diagnostics and lowers verified specifications one-way into target renderers without returning cell payloads to the model. Across multi-domain benchmarks and four LLM tiers, RefCompiler attains 97.9% exact numerical fidelity with zero transcription drift, cuts context tokens by up to 99.3%, and prevents cell-level prompt injection without container overhead. 

---
# GOAT: Learning Geometry-Guided Mapping via Optimal Transport for Fast Adsorption Configuration Identification 

**Authors**: Yipeng Su, Yujie Yang, Yujiao Yang, Xiaojing Liu, Shihua Huang, Zhenzhong Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.18044)  

**Abstract**: Identifying the most stable configuration for a given adsorbate-catalyst system is crucial for catalyst design. Traditional methods rely on computationally expensive density functional theory computations. Although geometric deep learning has emerged as an efficient alternative, its high computational cost for processing complex 3D structures limits scalability in high-throughput screening. This work proposes an optimal transport-based framework that learns a mapping from textual descriptors to geometric structures, enabling geometry-free inference at test time for high-throughput screening. Specifically, we formulate the mapping between textual descriptor distributions and geometry distributions as an optimal transport problem. We propose a refined optimal transport approach that operates at both the group level and the sample level, enabling high-precision one-to-one mapping from textual descriptors to geometries. Once trained, our model predicts relaxed adsorption energies of configurations directly from textual descriptors alone, allowing rapid energy prediction across numerous candidate configurations and identifying the optimal one. On the initial structure-to-relaxed-energy task, the proposed method achieves comparable accuracy while being more than 12x faster than geometric models. 

---
# Context-Guided Churn Prediction: Explainable Farmer Engagement in Agricultural Chatbots 

**Authors**: Yuchen Dou, Modhumonty Das, Jona Repishti, Xiang Lorraine Li, Fei Fang, Zheyuan Ryan Shi  

**Link**: [PDF](https://arxiv.org/pdf/2612.18038)  

**Abstract**: LLM-powered chatbots are increasingly critical for smallholder farmers, yet face severe user churn limiting their long-term impact. In collaboration with Digital Green, whose FarmerChat serves over 830,000 farmers, we address churn prediction in a domain with sparse histories, task-oriented dialogue, and limited digital literacy. We introduce Context-Guided Churn Prediction (CGCP), a hybrid framework fusing behavioral analytics with LLM-instructed signals that significantly outperforms strong baselines. We further conduct a pilot evaluation with diverse stakeholders using interpretable explanations, reporting quantitative and qualitative findings. CGCP is projected to retain 14,200 additional farmers or prevent 50,000 false positive alerts annually. 

---
# MERGE: Learning Multidimensional Generative Rewards for Emotional Support Conversations 

**Authors**: Yukun Chen, Zihan Zhang, Shi Feng, Daling Wang, Xiaocui Yang, Junzhao Huang, Yifei Zhang, Yongkang Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.18013)  

**Abstract**: Effective emotional support requires replies that fit seekers' current needs, help relieve distress, and make difficulties more manageable. Whether a reply meets these goals depends on seekers' circumstances and readiness, making support quality difficult to capture with fixed reward rules. We propose MERGE, a learning method that characterizes support through interactional fit, emotional trajectory, and problem progress. A generative reward model learns contextual comparative rationales and preferences for each dimension from supervision grounded in simulated continuations, then guides policy optimization. We evaluate complete simulated interactions using emotional recovery assessment from an existing dynamic evaluation framework, supplemented by two measures of problem progress and turn-level need matching. MERGE achieves the highest observed means on all three metrics under three simulation configurations. Ablations and blind human comparisons of complete dialogues further support multidimensional generative rewards for emotional support learning. 

---
# Ontology-Driven Agents for Industrial Asset Operations 

**Authors**: Z. Zhang, Y. Liu, H. Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.18004)  

**Abstract**: Large language model (LLM) agents for industrial asset operations must reason jointly over equipment hierarchies, high-frequency sensor telemetry, failure-mode mappings, and maintenance histories. When operational records remain fragmented behind flat tool interfaces and intermediate results pass across steps as unstructured text, agents can retrieve measurements from an identically named sensor on the wrong asset or lose track of the requested time interval. Without explicit asset and temporal bindings, multi-agent coordination alone does not prevent cross-step context loss and can amplify handoff errors on multi-domain tasks.
We present an ontology-driven agent architecture that preserves explicit asset and temporal references across tool calls and specialist handoffs. It pairs the In-Situ Spatiotemporal Ontology (ISTO)---which links typed assets, failure and maintenance relations, and entity-owned telemetry streams within isolated workspaces (enclosures)---with SEELE, a task-aware orchestration runtime that queries this representation through asset- and time-scoped domain skills across direct specialist execution, dynamic collaboration, and predefined workflows. Evaluated on read-only scenarios from IBM AssetOpsBench, introducing ISTO enables even a single agent to outperform multi-agent baselines over flat tool interfaces, while the full architecture achieves a 98.72% data retrieval pass rate and 93.59% overall answer correctness, substantially improving reliability across multi-step industrial diagnostics. 

---
# Policy Placement and Evidence Access in Multi-Agent EHR Workflows 

**Authors**: Xinkai Chen, Xiaoyu Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.17996)  

**Abstract**: Multi-agent electronic health record (EHR) systems often split chart reading, ordering, and review among agents, so the agent applying a write policy may lack the evidence needed. Using MedAgentBench, we evaluate a multi-agent pipeline with Claude Haiku 5.5 on 60 duplicate-medication tasks, 60 duplicate-HbA1c tasks, and 150 benchmark write tasks. We vary which agents receive the policy and what information is passed to the writer and verifier. In all 165 traced runs that placed a duplicate medication order, no agent retrieved the prior order. When either the writer or the verifier received the patient's medication order history, the Haiku pipeline stopped all duplicates and placed all valid orders. Model API cost was $0.0013-0.0021 per task. A verifier without the order list triggered additional searches that often failed to complete within the action limit, leaving about 12 out of 30 valid orders unplaced per run and raising model API cost to about 13 times that of the summary handoff without a verifier. The duplicate-HbA1c study showed a similar pattern, although a verifier without direct access to the results also stopped all duplicates and lost almost no valid orders. With Claude Sonnet 5.5, the pipeline reproduced the medication-order findings and, without a verifier, stopped more duplicate HbA1c tests than Haiku. On the 150 benchmark write tasks, adding final-answer review raised the pipeline's score from 81.7 to 91.3 of 150, approaching the 95.3 achieved by a single agent with an auditor, with Claude Opus 5.5 as the reviewer in both systems. 

---
# SplitFT: Device-Server Pipeline Parallelism for Heterogeneity-Aware Split Federated Fine-Tuning 

**Authors**: Yunming Liao, Junhao Cheng, Hongli Xu, Yang Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.17989)  

**Abstract**: The resource and privacy constraints of edge devices make split federated fine-tuning a promising approach for adapting large language models (LLMs) to downstream tasks. In conventional approaches, devices perform forward propagation and upload features to the server, which completes the remaining forward/backward propagation and returns gradients for the device's next backward pass. This forward-backward dependency serializes device and server execution, increasing fine-tuning time. To address this challenge, we propose SplitFT, a split federated fine-tuning framework that allows pipeline parallelism by removing on-device backward propagation in fine-tuning. However, statistical heterogeneity skews feature distributions, while system heterogeneity leads to diverse generation rates that further amplify this skew. SplitFT adaptively adjusts the split layer to balance feature generation rates and employs feature patching to organize layer-specific features for effective fine-tuning. By jointly optimizing the model splitting strategy and progressive feature patching mechanism, SplitFT balances fine-tuning efficiency and model accuracy. Extensive experiments on a physical testbed of 80 NVIDIA Jetson devices show that SplitFT accelerates fine-tuning by 1.65x-2.98x and improves model accuracy by 1.9%-3.7% over baselines under heterogeneous scenarios. 

---
# RetroGraft: Verifier-Guided Multi-Scale Repair for LLM-Based Retrosynthesis Planning 

**Authors**: Chang Liao, Yiping Ke, Ying Wei  

**Link**: [PDF](https://arxiv.org/pdf/2612.17986)  

**Abstract**: Multistep retrosynthesis planning aims to identify feasible synthesis routes from target molecules to commercially available starting materials. Despite recent progress in planning with large language models (LLMs), direct route generation with general-purpose LLMs remains challenging because limited chemical grounding can yield impractical reactions or unresolved non-stock leaves. Executable verification separates reaction failures from stock-completion failures: repairing an ungrounded reaction can change downstream intermediates, whereas each non-stock leaf in a reaction-grounded route defines a localized completion target. RetroGraft operationalizes this distinction as a budgeted, verifier-gated multi-scale repair policy over one current route. The policy first uses verifier feedback for bounded complete-route revision, allowing reactions and intermediates to change jointly. At budget expiry, routes with reaction failures stop; otherwise, RetroGraft recursively completes non-stock leaves, grafts only verified subroutes, and rechecks the full route. Across four benchmarks, a single RetroGraft attempt is competitive with the strongest included single-attempt planners, while bounded test-time scaling achieves state-of-the-art success rates of 94.2% on Hard190 and 99.0% on Pistachio-hard. Beyond success rate, complementary evaluations favor RetroGraft routes over those from the evaluated LLM planners. On matched targets, ChemCensor assigns higher scores to RetroGraft than to two LLM-planner baselines, and in a blinded three-way comparison among RetroGraft, literature, and Retro* routes, an LLM judge prefers RetroGraft in 57.4% of decisive cases. 

---
# Owl-AuraID 2.0: An Intelligent System for Scientific Understanding and Closed-Loop Instrumentation 

**Authors**: Anqi Zou, Yu Wang, Ben Fei, Yan Chen, Junquan Hu, Peng Yang, Mengqi Xu, Xinru Guo, Futao Zhou, Zhenyu Li, Han Deng, Chengyu Zhang, Hanling Zhang, Shaoguang Wang, Zelin Wang, Fujian Zhang, Kai Lu, Zengyao Xing, Lei Chen, Weiyu Guo, Baoli Sun, Kun Lu, Xiaohong Shao, Guohua Fan, Zhihui Wang, Wanli Ouyang  

**Link**: [PDF](https://arxiv.org/pdf/2612.17965)  

**Abstract**: Scientific characterization relies heavily on expert operators to interpret intermediate measurements, adjust acquisition parameters, and coordinate complex instrument workflows. Although recent advances in multimodal foundation models and computer-use agents have enabled automated instrument operation, existing approaches often focus on predefined procedures or interface-level actions, with limited integration of scientific-data interpretation and adaptive acquisition decisions. To address these challenges, we present AuraID 2.0, a multimodal agentic framework for autonomous scientific characterization that integrates scientific-data understanding, parameter recommendation, workflow management, and instrument execution within a unified closed-loop architecture. By continuously interpreting acquired images and spectra, AuraID 2.0 evaluates measurement quality, identifies regions of interest, and dynamically determines subsequent acquisition actions through computer-use agents or programmatic instrument interfaces. The framework supports diverse characterization workflows, including scanning electron microscopy (SEM) target localization and focusing, micro-computed tomography (micro-CT) specimen centering, transmission electron microscopy (TEM/STEM) particle tracking and energy-dispersive X-ray spectroscopy (EDS) acquisition, and X-ray diffraction (XRD) analysis-guided rescanning. Representative experiments demonstrate the feasibility of integrating scientific interpretation with adaptive instrument control across heterogeneous characterization platforms. These results demonstrate the practical potential of transitioning scientific instrument automation from predefined execution toward data-driven, adaptive characterization, providing a foundation for more autonomous and transferable scientific experimentation. 

---
# Temporal Dynamics of Semantic Lenia: From Autoregressive Senescence in Large Language Models to Certified Positive-Entropy Invariant Subsystems 

**Authors**: Yoshihiko Kayama, Kojiro Hata  

**Link**: [PDF](https://arxiv.org/pdf/2612.17946)  

**Abstract**: During long-horizon LLM text generation with growing key-value (KV) contexts, decoding dynamics often degrade into repetition. Inspired by Lenia, Semantic Lenia steers logits via closed-loop unimodal feedback combining target attraction with an upper repulsive ceiling. We study its dynamics in three stages. First, in single-prompt runs up to 800 tokens on Llama-3.1-8B (FP16) and Llama-3.1-70B (4-bit NF4), normalized terminal attention entropy declined in 70B while both models showed intermittent Fisher sensitivity drops (autoregressive senescence). Repulsive ceilings delayed long-window 4-gram repetition by 3.0x-5.5x and lowered common-horizon median statistical inertia in 3/6 seed-42 comparisons, whereas excess repulsion caused alternation and late repeats persisted. Second, on a 3-role autonomous field decoupled from KV-cache growth, interval arithmetic certifies a chaotic horseshoe (topological entropy >= ln 2), whereas removing repulsion forces fixed-point convergence. Under fixed-context BF16 recurrence (16 seeds, two tasks), repulsion raised field perturbation growth and upper-tail twin separation without significantly raising late-mean separation; an exact real-valued coupled model certifies a compact forward-invariant subsystem with topological entropy >= ln 2. Third, a one-step heuristic reproduces the upward shift of required coupling strength in 70B and points to intermediate-layer residual control. 

---
# FABLoc: Forward Alarm Triggering and Backward Error Localization for Online Auditing of Multi-Agent Systems 

**Authors**: Taiyu Zhu, Yifan Wu, Weilin Jin, Ying Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.17924)  

**Abstract**: Multi-agent systems solve complex tasks through sustained interaction, yet local errors can propagate through execution and ultimately cause task failure. Most prior work relies on post-hoc failure attribution using complete trajectories, thereby preventing failures from being detected during execution. Recent studies have begun to audit trajectories online during execution. With only a growing prefix available, evidence revealing a decisive error may not emerge until later steps. Existing online approaches to general task failures either identify the alarmed step as the error or return alarm and localization in a single prediction, leaving their temporal gap implicit. To address this gap, we propose FABLoc, a coupled two-stage framework that decomposes online auditing into forward alarm triggering and backward error localization. Based on step representations from a frozen text encoder, the forward stage compares each observed state with its normal prediction and models the first alarm from the increase in evidence over its preceding maximum. The backward stage matches observed deviations to candidate states in the prefix and selectively aggregates their support to localize the decisive error. Selective gradient coupling allows localization supervision to refine the representations used for alarm triggering. On AFTraj-2K, FABLoc improves Exact-F1 by 7.89 points and reduces ASS by about 51% over AgentForesight-7B, while achieving an auditing latency of 0.0147 s/step. It also achieves the best performance on Who&When. 

---
# QuantEL: Quantization-Informed Activation Editing Localization for Hallucination Mitigation in Quantized LLMs 

**Authors**: Tianbo Wang, Lingyan Meng, Yuqing Ma, Zhange Zhang, Jian Yang, Jinyang Guo, Aishan Liu, Xianglong Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.17917)  

**Abstract**: Despite the practical benefits of quantized large language models (LLMs) for resource-constrained deployment, they remain vulnerable to hallucinations due to quantization-induced information loss, posing serious reliability risks in real-world applications. Activation editing provides an effective and efficient solution for mitigating hallucinations. However, existing methods identify editable heads primarily based on probe accuracy, failing to account for quantization-induced degradation and thus struggling to prioritize the repair-critical heads in quantized LLMs. To address these limitations, we propose Quantization-informed Editing Localization (QuantEL) by integrating Degradation-Aware Head Selection (DHS) and Quant-Driven Degradation Compensation (QDC) to promote repair-critical head identification. Specifically, DHS estimates head-wise degradation from the discrepancy between full-precision and quantized probe scores to reassess the head editing value for selection. Subsequently, QDC further refines the estimation by modeling quantization-specific discrepancies from both the activation and weight perspectives. Extensive experiments on TruthfulQA demonstrate the efficacy of QuantEL, achieving up to 26.1\% improvement on the primary True*Info metric with minimal overhead. 

---
# SPIFFY-MCMC: Speed-Partitioned InFerence with Fidelity laYers for MCMC 

**Authors**: Haoyu Sang, Harini Venkatesan, Christian R. Shelton, Simeon Bird, Helena Garcia Escudero  

**Link**: [PDF](https://arxiv.org/pdf/2612.17898)  

**Abstract**: Markov chain Monte Carlo (MCMC) methods are widely used to draw samples from complex probability distributions when direct analytical solutions are infeasible. Multi-fidelity MCMC methods accelerate inference by exploiting cheap, low fidelity approximations to more quickly explore the sample space. Fast-slow methods accelerate inference by partitioning variables into slow and fast sets, exploiting the fact that updates to the fast parameters are computationally faster. Treating both fidelity levels and fast-slow parameters as exploitable resources, we introduce SPIFFY-MCMC, which gets the best of both worlds: It inherits the mixing gains of multi-fidelity approximation while also exploiting the low marginal cost of forward-model-free nuisance parameters. Experimental results show that SPIFFY-MCMC outperforms both of these approaches across Gaussian process regression and two different scientific domains: cosmology and seismology. We also prove rigorous theoretical guarantees including convergence rates and a cost-optimal oversampling schedule that motivates the power-law used in practice. 

---
# When Local Progress Misleads: Reachability Judgment and Premature Completion in Tool-Calling Language Models 

**Authors**: Shuyang Zhang, Zhichen Dong, Xiangtian Li, Tianying Ji, Chao Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.17897)  

**Abstract**: On real-world tasks, large language models (LLMs) often invoke external tools to perform operations within a broader workflow or to retrieve information beyond their parametric knowledge, extending their capabilities without frequent parameter updates. A central question in this setting is whether models can use interaction histories and context to make reachability judgments when a task cannot be completed with the available tools. To investigate this, we develop a controlled framework for evaluating early reachability judgments when required operations are missing or available actions do not fulfill the user's goal. We further estimate a completion direction in the residual stream from complete tool chains alone, and strengthen or suppress it where the model chooses its next action. Our experiments show that local progress in multi-step tool chains leads models to claim completion before the goal is reached, and a successful action with the wrong effect does the same. This direction is an intervenable link in feature space between local success and early completion commitment: local success partly activates it, strengthening it makes models claim completion even when a missing step is in plain view, and suppressing it reduces premature claims in multi-step chains while leaving genuine completion intact. 

---
# HiPA: History-Aware Policy Adaptation for the NeurIPS 2026 RoboSynChallenge 

**Authors**: Yucheng Zhou, Wenbo Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.17883)  

**Abstract**: We describe a task-specific policy suite for the ten manipulation tasks of RoboSynChallenge. The suite combines a common data preparation and evaluation workflow with six ACT policies, three LiLa-WAM policies, and one SmolVLA policy. Our adaptations include regenerated demonstrations with wider randomization, task-specific trajectory processing, and history-frame feature gating for item assembly. Local simulation evaluations report 98\% success for a mixer policy trained from scratch on an expanded synthetic corpus, 98\% for a table-rearrangement policy obtained by staged finetuning, and 87\% for the history-gated assembly policy, each over 100 episodes. Exploratory experiments show that the effects of additional data and finetuning depend on the task and implementation. Real-data mixing experiments include normalization and representation issues and do not isolate the intrinsic value of real demonstrations. We report simulation results only and distinguish local measurements from the available official preliminary score. 

---
# CaliDoc: Calibrated Field-Level Risk and Annotation Auditing for Document Information Extraction 

**Authors**: Mohammed Hamdan, Mohamed Cheriet  

**Link**: [PDF](https://arxiv.org/pdf/2612.17853)  

**Abstract**: Conformal prediction for document information extraction is typically evaluated at the token or representative-token level. We show that such proxy-level guarantees can hide failures at the level of complete fields consumed by downstream applications: on SROIE, a LayoutLMv3-Large tagger achieves nominal token coverage at a 90% target, yet not a single complete field span is fully covered, because marginal calibration is dominated by the majority background class. We introduce CaliDoc, a calibration-and-audit framework that makes the complete field--not the token--the unit of reliability. Treating documents as exchangeable units, CaliDoc applies conformal risk control to max-token span scores at the complete-field level, bounding the expected fraction of missed fields per document. Without retraining the extractor, it improves full-span coverage and reduces span-level CovGap, at a prediction-set cost that varies across datasets. The same calibration doubles as an annotation audit: a boundary-escape test--with a conditional-randomization null, Holm familywise-error control, and document-blocked bootstrap corroboration--asks whether field escapes concentrate near boundaries, localizes annotation defects, and confirms their repair through independent re-alignment. Controlled corruption experiments characterize its detection behavior and its blind spot on short fields. 

---
# Policy-Governed Progressive Autonomy for Vision Agents 

**Authors**: Edward C. Cheng, Shem Cheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.17843)  

**Abstract**: A vision model's confidence does not establish whether its proposed actions should execute without human review. We study a governance lifecycle that qualifies an action class using prospective human-validated evidence, gates authority on explicit approval, checks each proposal at runtime, and revokes authority when human-reviewed probes indicate deteriorating reliability. Our 5% false-certification bound holds per threshold-sequence evaluation of a single action class without stream-wide multiple-testing correction. Across three preregistered experiments using an untuned PatchCore model on MVTec LOCO AD with an idealized reviewer, two formative experiments evaluated stage-based qualification and motivated our per-action design (with Experiment 2's matched-coverage comparison proving inconclusive). Under a controlled reliability shift in Experiment 3, revocation reduced erroneous autonomous releases by 38% (from 206 to 128) versus a static twin, with zero revocations across ten eligible stationary runs. However, post-shift autonomous error remained approximately 22.8% under both policies (exceeding the 10% budget), quantifying both the exposure revocation averts and the residual risk during detection. 

---
# Representing Unseen Tokens by Direct Weight Editing: An LLM-Agent Study on Security-Patch Classifiers 

**Authors**: Adam Mastalerz, Tomasz Skowron, Arkadiusz Czerwiński, Adam Domański, Jakub Szyguła  

**Link**: [PDF](https://arxiv.org/pdf/2612.17823)  

**Abstract**: Weight-Space Programming (WSP) is a new method in which a large language model (LLM) reads the weights of a trained network and edits them directly, without gradients or a training loop. This study applies WSP to the input representation of text classifiers. The test case is the identification of silent security patches. Through the open framework Scalpel, an LLM agent (claude-fable-5-2) gets read and write access to the weights of 12 trained security-patch classifiers. The agent gets no hint about possible defects. It analyses the models, finds a defect and repairs it by direct weight edits. The defect is in the input representation: in word-level embedding tables, the rows of tokens that do not occur in the training data keep their random initial values. Each edit is accepted only if a metric on separate data does not decrease. The final result is measured once, on a sealed test part. The repair increases F1 by up to 2.3 points. No gain is found for sub-word or pre-trained representations. In 50 newly trained Transformer models, F1 increases in all models by 0.93 points on average. Each doubling of the attention heads decreases the gain by 0.18 points. A fixed edit gives the same F1 as retraining with an UNK token, in milliseconds on a CPU. Thus, WSP can repair trained networks without retraining. However, the input representation and the attention architecture set the limit of the repair. 

---
# Artificial Intelligence and Machine Learning in Emergency Evacuation Systems: State-of-Art, Challenges and Opportunities 

**Authors**: Fahmina Binte Ibrahim, Tanzim Hayat, Sadia Islam Ritu  

**Link**: [PDF](https://arxiv.org/pdf/2612.17814)  

**Abstract**: Emergency evacuations are increasingly difficult to manage due to dynamic hazards, dense urban transportation networks, and complex human behavior, which limit the effectiveness of traditional static evacuation plans. Rapid changes in road conditions, congestion, and population movement require evacuation strategies that can adapt in real time. This review examines recent research on artificial intelligence and machine learning for emergency evacuation and transportation management, with a focus on data-driven approaches that support dynamic routing, congestion mitigation, and operational decision this http URL paper synthesizes work across building, urban, and regional evacuation contexts, highlighting how intelligent systems combine transportation networks, sensor data, and human mobility information to improve evacuation efficiency and safety. The review also discusses key challenges that affect real-world deployment, including limited operational validation, data availability and privacy concerns, interoperability across transportation and emergency systems, and issues related to human trust and compliance. By consolidating current knowledge and identifying critical gaps, this work provides practical insights for advancing intelligent transportation systems that support safer, more responsive, and more reliable evacuation planning and operations. 

---
# Planeswalkers: Grassmannian Learning for Parameter-Efficient Fine-Tuning 

**Authors**: Pawel Olszowiec, Michal Byra, Grzegorz Gruszczynski, Maciej Zelaszczyk, Michal P. Karpowicz, Neo Christopher Chung  

**Link**: [PDF](https://arxiv.org/pdf/2612.17813)  

**Abstract**: Each task occupies its own region of weight space. A low-rank adapter searches for that region within a subspace of updates. A subspace fixed before training or a frozen output side can miss the region, while a freely learned output subspace (LoRA-FA) costs $nr$ numbers per layer. We formalize the question between these alternatives as a \emph{subspace reachability problem}: given a frozen output subspace, represented by a point on the Grassmannian, and a frozen input window, which updates can inexpensive perturbations of the fixed subspace reach and at what cost?
We solve this problem for \emph{Grassmannian Gain-Core Adapters} (GGCA), $\Delta W=\diag(d)BMA$, obtained by perturbing a frozen factor with a diagonal-plus-low-rank operator. The $n$ gains move $\im(B)$ along an orbit of the Grassmannian that has dimension $n-1$ in generic position, while a core $M$ chooses the map into the moved subspace. We characterize the reachable output factors, degrees of freedom, rank-one updates and the error outside the window that neither gains nor the core can remove. Our family of adapters contains VeRA and yields GGCA V1-V4 and Full GGCA. The parameter budget can be spent on a wide frozen window or on coupling within it. Across vision, language understanding, reasoning with models of up to 14B parameters and editing we investigate various trade-offs between different adapters. Those which move their output subspace and read a wide window are competitive with LoRA, while adapters with a narrow frozen window or a frozen output subspace perform worse. 

---
# From Chatbot to Agent Fleet: A Deployment Pattern Taxonomy for Enterprise LLM Systems 

**Authors**: Rudrendu Kumar Paul, Sourav Nandy  

**Link**: [PDF](https://arxiv.org/pdf/2612.17804)  

**Abstract**: Enterprise LLM deployment is evolving from single-model chatbots to multi-component agent fleets, but the literature that could guide this transition is split into two camps that rarely talk to each other. Architecture papers propose idealized target-state blueprints; industry surveys report aggregate adoption percentages. Neither connects a specific architectural pattern to the organizational conditions required to operate it safely in production. We synthesize evidence from recent empirical studies of production agent systems and industry research (Gartner, Menlo Ventures, McKinsey, Deloitte) into a six-pattern conceptual taxonomy of enterprise LLM deployments, ordered by the governance surface each pattern introduces: prompt-and-respond chatbots, RAG-augmented assistants, workflow automation agents, multi-agent orchestration systems, embedded copilots, and autonomous decision agents. For each pattern we characterize the architecture, the failures reported in the cited literature, and the governance implications of each added boundary. Read through the lens of environment interactivity (this is not an environment-design study), the enterprise IT and governance context functions as an interactive environment whose feedback and verification infrastructure becomes the binding constraint as agent autonomy scales. We argue that governance overhead compounds non-linearly as systems add components, and that organizations adopting multi-agent orchestration without first operating simpler patterns court predictable breakdowns rooted in missing observability and audit infrastructure. We illustrate the taxonomy with a hypothetical deployment scenario and propose a Deployment Pattern Maturity Model (DPMM), a qualitative diagnostic heuristic, not a validated predictive model, that maps organizational readiness indicators to recommended deployment patterns. 

---
# How Humans Search the Scientific Landscape: Exploration, Impact, and Lessons for Autonomous AI Scientists 

**Authors**: Qinwen Ge, Tina Memarnishvili, Tyler Derr  

**Link**: [PDF](https://arxiv.org/pdf/2612.17801)  

**Abstract**: As AI systems progress from solving researcher-specified problems toward autonomous scientific inquiry, a fundamental challenge emerges: what should an AI scientist choose to work on? More autonomous systems must decide not only how to pursue problems, but which to pursue, what prior knowledge to build on, and how to allocate effort across established and underexplored directions. We study human science as an empirical starting point. Using large-scale publication data, we construct semantic and topological representations of the scientific knowledge landscape from text embeddings and citation networks. We examine where the community concentrates or expands its effort, how researchers navigate this landscape over their careers, and how work in different regions is received and influences future science. We find a systematic tension between conventional attention and disruptive influence. Research entering less-developed semantic regions tends to receive fewer citations while exhibiting slightly greater disruption. Likewise, work drawing on less-connected parts of prior knowledge receives less citation attention but greater disruption. The work receiving the most recognition is thus not necessarily that which most alters subsequent research. For autonomous AI scientists, short-term signals of value may favor established directions, risking convergence on well-developed areas rather than sustaining the exploration that has characterized human scientific progress. Together, we characterize how human science allocates attention, explores knowledge, and reshapes the landscape inherited by future researchers. We argue that these patterns provide an empirical foundation for increasingly open-ended AI scientists deciding what to investigate and what scientific context to draw upon, while establishing a framework for comparing human, hybrid human-AI, and autonomous AI scientific search. 

---
# PMI-OE: Propagating Decision Uncertainty to Final Outcomes in Multi-Step LLM Systems 

**Authors**: Tianhao Wang, Yuzhe Ou, Lance M. Kaplan, Audun Jøsang, Dong Hyun Jeong, Jin-Hee Cho, Feng Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.17799)  

**Abstract**: LLM agents solve complex tasks through multi-step decision processes, including intermediate reasoning and interactions with tools or environments, before producing a final answer or terminal state. Existing uncertainty quantification methods primarily measure uncertainty at the token, action, or trajectory level. Such uncertainty need not reflect uncertainty in the final outcome: behaviorally different trajectories may be outcome-equivalent, while locally confident decisions may lead to systematic failure. We introduce PMI-Outcome-Entropy (PMI-OE), a training-free framework that propagates decision instability to an explicit distribution over final outcomes. PMI-OE samples complete trajectories, maps them to task-specific, prediction-only outcome buckets, and estimates propagated instability from alternative decisions using PMI-inspired quantities. This evidence is combined with intrinsic uncertainty to estimate how confidently each trajectory supports its realized outcome. Each trajectory then contributes a confidence-dependent mixture of its observed outcome and a reference distribution containing an unobserved-outcome bucket. The entropy of the resulting distribution measures uncertainty over the final result. We evaluate PMI-OE on three multi-step decision-making benchmarks using three LLM backbones and three random seeds. PMI-OE achieves the best failure-detection AUPR in all nine dataset-backbone settings, outperforming the strongest competing baseline by 0.063-0.264 AUPR and empirical outcome entropy by 0.068 macro-average AUPR. Sampling, ablation, and sensitivity studies further show that PMI-OE is sample-efficient, robust, and benefits from combining outcome-level evidence with intrinsic and propagated decision signals. 

---
# IIT Patna at "ICMI 2026 Grand Challenge on Cross-Cultural Misogynistic Meme Detection (CC-MMD)" 

**Authors**: Venkata Bhuvan Kosuru, Vishnu Vardhini Allam, Kavya Jalumuru, Vasavi Gompa, Sravya Reddy Kalusani, Sai Bhaskari Guru, Bibek Das, Raj Raunak Kumar, Kumari Priya, Utsav Kumar Nareti, Saba Akram, Chandranath Adak  

**Link**: [PDF](https://arxiv.org/pdf/2612.17797)  

**Abstract**: Misogynistic memes convey harm through the interplay of image and text, and whether a meme is perceived as misogynistic depends on the cultural background of the viewer. The ICMI 2026 CC-MMD Grand Challenge evaluates this setting on Tamil, Malayalam, Chinese, and English memes annotated from Indian, Chinese, and Irish cultural perspectives. Task A evaluates single-culture prediction from one selected perspective, while Task B evaluates cross-cultural prediction of all available perspectives; both are ranked by Macro-F1. The challenge had 70 participating teams, of which 29 submitted 60 valid runs. IITP_CV ranked 1st on the Chinese-perspective Task A leaderboards for Tamil, Malayalam, and English, 4th of 6 on Chinese (original culture) with 0.886 Macro-F1, and its Task B entry IITP_CV11 ranked 8th of 17 on English with 0.717 Macro-F1. iitpcvgrp17 ranked 1st on the Chinese partition from the Indian perspective in Task A. This paper presents the methods of IITP_CV and iitpcvgrp17. IITP_CV11 and iitpcvgrp17 pair a CLIP image encoder with XLM-RoBERTa and fuse the two modalities with bidirectional cross-modal attention conditioned on a learned culture embedding, while the IITP_CV Task A model combines EfficientNet-B2 and XLM-RoBERTa through cross-attention and gated fusion. IITP_CV11 predicts all perspectives with three jointly trained heads, while iitpcvgrp17 adds R-Drop, weight averaging, and a cross-lingual proxy training set for the Chinese partition. The results show that culture-conditioned multimodal models with multilingual text encoders are effective for culture-aware misogyny detection. 

---
# CALM: Construct Alignment in Language Models 

**Authors**: Jiaee Cheong, Onur Altay Topaloğlu, Yusuf Meriç Karadağ, Gülay Oklan, İsmail Talaz, Doruk Berke Yurtsizoglu, Paul Liang, Sinan Kalkan  

**Link**: [PDF](https://arxiv.org/pdf/2612.17769)  

**Abstract**: Evaluation of large language models (LLMs) and vision-language models (VLMs) relies on the assumption that evaluation measures the constructs they claim to assess. Yet, whether these measurements are construct-aligned remains largely un- explored, which may lead to incorrect assumption about model capability. We formalize construct alignment as the consistency between a target construct, model behavior, and its evaluation measurement, and introduce CALM, a framework for evaluating construct alignment across black-box and open-source foundation models. CALM uses atomic semantic interventions that modify a target construct while minimizing changes to non-target content, and evaluates whether model behavior and measurements respond consistently to these interventions. We conduct experiments across multiple constructs (fairness, privacy, robustness, safety and truthfulness), datasets, tasks, models, settings, and metrics. Our results reveal that CALM is effective at detecting construct misalignment and there exists variation in alignment across constructs and models, with alignment often dependent on context and operationalization. We further find that model rankings are largely unpreserved across most settings, suggesting that conclusions about model capability can depend substantially on how constructs are operationalized. 

---
# SpectraNet: An Experimental Multimodal Spectroscopy Benchmark for Material Identification 

**Authors**: Yijun Gu, Jingyun Yang, Yongtao Liu, Haozhe Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.17756)  

**Abstract**: Spectroscopic material identification combines measured signals, reference libraries and chemical interpretation. Evaluating these capabilities requires experimental data with explicit material identities and reference spaces. We introduce SpectraNet, a multimodal resource containing 241,194 experimental Raman, X-ray diffraction (XRD), infrared and mass spectra across 50,046 release-level material identities. A curated Raman/XRD benchmark supports five retrieval tasks with independent query measurements and full reference galleries. Deterministic peak matching achieves Recall@1 of 60.12% for Raman, 63.67% for XRD and 66.53% for Raman+XRD fusion; Recall@10 reaches 81.91-89.96%. Lightweight CNNs perform substantially worse on material-disjoint test queries, and a Raman-XRD dual encoder retrieves near random expectation. We separately evaluate Claude Opus 4.5, Gemini 2.5 Pro and GPT-5.2 on 40 experimental spectra under seven open-ended identification conditions. Of 840 responses, identity adjudication confirms 19 (2.26%), all involving Quartz or Rutile from XRD input; 91 provide partial composition or family matches. Supplied peak lists and reasoning prompts leave identification accuracy low. SpectraNet provides a traceable experimental testbed for reference retrieval, multimodal alignment and foundation-model material identification. 

---
# IIT Patna at "ICDAR 2026 Competition on Information Extraction from Atomic Layer Deposition/Etching (ALD/E) Scientific Figures" 

**Authors**: Soumyajyoti Mohanta, Shresth Kasyap, Sasmit Shashwat, Aditya Sharma, Harsh Raj, Shobhit Raj, Neha Reddy Sabbidi, Ishika Gupta, Neetish Kumar, Utsav Kumar Nareti, Saba Akram, Kumari Priya, Bibek Das, Chandranath Adak  

**Link**: [PDF](https://arxiv.org/pdf/2612.17751)  

**Abstract**: Scientific publications in materials science rely extensively on compound figures composed of diverse sub-figure panels to communicate experimental data. Automated classification of these individual panels into a structured, domain-specific taxonomy is a foundational prerequisite for downstream scholarly document understanding tasks, including structured data extraction, knowledge graph population, and scientific visual question answering. This paper presents a unified comparative study of three vision-language methodologies for Task 1 (Classification) of the Sci-ImageMiner Competition at ICDAR 2026, focusing on Atomic Layer Deposition and Etching (ALD/E) literature. We investigate two distinct paradigms: a discriminative framework that fuses visual embeddings with figure-caption text embeddings via a learnable gating mechanism;and two generative conditional text generation frameworksthat adapt the VLMs. Within the generative paradigm, we compare a streamlined, purely visual taxonomy-prompting approach against a diagnostic-driven approach that takes panel-level caption text in the prompt. On the official evaluation test set, the discriminative framework achieves a micro F1 score of 0.72 the caption-guided generative framework achieves a micro F1 score of 0.73, and the taxonomy-prompted generative framework achieves a micro F1 score of 0.77. 

---
# SwingState: Benchmarking How AI Forecasters Search, Revise and Commit to Decisions 

**Authors**: William Watson, Nicole Cho, Chip Huyen, Brian Jabarian, Niloofar Mireshghallah  

**Link**: [PDF](https://arxiv.org/pdf/2612.17741)  

**Abstract**: We introduce SwingState, a capability and safety benchmark for AI forecasting agents. First, it evaluates forecast accuracy against the collective judgment reflected in prediction market prices. Second, it enables human oversight and control by tracing and intervening in agents' forecasting decisions. Seven language models predict 506 races' outcomes in the 2026 U.S. midterm elections over the course of five weeks up to Election Day. SwingState archives each agent's objective, search query, prediction market quotes, and subsequent forecasts. We then replay selected decision points to understand how counterfactual information influences agentic behavior. Polymarket's prices achieve a lower average Brier loss (lower is better) than every agent across the five weeks, even after agents see its prices. Moreover, we learn that agents frequently fail to construct concrete search plans and execute on them--and cannot always calibrate their forecasts with new information. Interestingly, we find that agents prematurely choose to stop researching, hastily arriving at a decision. Yet requiring them to search one more time reduces their Brier loss by 0.92 points. Finally, agents exhibit large heterogeneity: Claude Opus 5.5 forecasts best but searches poorly, and pairing GPT-6 Luna's search with Opus's reading achieved a lower Brier loss than any model working alone on hard races. Although frontier AI agents fall short of collective human intelligence in forecasting electoral behavior, understanding their decisions offers an opportunity to improve them. As such, we release 121,236 forecasts and 23,465 search records at this https URL. 

---
# ReWARD: Cross-Domain Reward Estimation with Aligned Representation Directions for Level Generation via Reinforcement Learning 

**Authors**: In-Chang Baek, Geumhwan Hwang, Zehua Jiang, Julian Togelius, KyungJoong Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.17732)  

**Abstract**: Recent research in Procedural Content Generation via Reinforcement Learning (PCGRL) has increasingly adopted natural-language instructions as a flexible and scalable conditioning modality for controllable game content generation. A key step toward more generalizable PCGRL is to develop policies that reuse transferable design principles while adapting them to domain-specific conventions. However, cross-domain generalization remains challenging because condition semantics are domain-dependent, while target-domain supervision is often sparse. We propose ReWARD, which aligns semantic representation directions across domains while preserving domain-specific condition meanings and predicts rewards for unannotated target-domain instructions. In a five-fold domain-wise evaluation, our approach improves average unseen-domain controllability by 12.1% relative to the strongest prior baseline, demonstrating effective adaptation under limited supervision across all five target domains. 

---
# Autonomous LLM-Guided Search Translates 2D Chemical Probing into Accurate 3D RNA Tertiary Ensembles 

**Authors**: Tristan Melfi, Irina Espejo Morales, Alan Chen, Alisha N. Jones  

**Link**: [PDF](https://arxiv.org/pdf/2612.17689)  

**Abstract**: Accurate 3D RNA structural models are vital for understanding biological function and designing RNA-targeting therapeutics. However, traditional biophysical approaches such as X-ray crystallography, NMR, and cryo-EM remain technically challenging and time-consuming, leaving the Protein Data Bank (PDB) with ~2,000 RNA structures compared to nearly 200,000 proteins. This severe data scarcity renders direct, end-to-end deep learning models (such as AlphaFold) ineffective for RNA. While high-throughput 2D chemical probing experiments offer an accessible alternative by measuring local nucleotide flexibility, their use has traditionally been restricted to informing 2D secondary structure prediction. Given the hierarchical nature of RNA, with primary sequence determining 2D structure and 2D structure governing 3D folds, it seems plausible that RNA 3D structures could be modeled from 2D chemical probing data. Here, we demonstrate that an autonomous AI agent, powered by a frozen Large Language Model (LLM), can bridge this gap by directly translating 2D chemical reactivity profiles into 3D distance restraints for tertiary structure reconstruction. Equipped with domain-specific tools for quantifying base flexibility, deriving distance restraints, and iteratively validating structures, our agent autonomously orchestrates the multi-step reasoning required to fold an RNA in 3D space. On a dataset of 148 RNAs, the agent generated structures as close as 3.18Å to a target PDB structure by heavy-atom RMSD, validating 2D probing as a robust proxy for 3D modeling while compressing nearly three years of manual heuristic engineering into three months of autonomous development. These results establish a novel paradigm for RNA structure determination and demonstrate that reframing biophysical modeling as an LLM-guided constrained search can unlock entirely new methods from accessible experimental data. 

---
# Putting Out-of-Distribution Detection into Clinical Practice: Safeguarding ADFICE_IT Fall Risk Predictions for Underrepresented Patients 

**Authors**: Mohammad Azizmalayeri, Bob van de Loo, Dietrich Rothenbacher, Dhayana Dallmeier, Marielle Emmelot-Vonk, Natasja M. van Schoor, Nathalie van der Velde, Ameen Abu-Hanna, Giovanni Cinà  

**Link**: [PDF](https://arxiv.org/pdf/2612.17669)  

**Abstract**: Purpose: To demonstrate how out-of-distribution (OOD) detection can be used in clinical practice to identify patients who differ from those represented in the development of the ADFICE_IT fall prediction model and for whom the model may provide unreliable predictions, supporting safer clinical decision-making.
Methods: The ADFICE_IT model was originally developed using data from community-dwelling older adults and implemented in a clinical decision support system being evaluated in an ongoing clinical trial. We applied an autoencoder-based OOD detection approach to a prospectively collected external dataset of geriatric outpatients to identify patients whose characteristics differed from those of the model's development population. We then compared model discrimination, calibration, and prediction error between patients identified as underrepresented and the remaining patients. We also examined the patient characteristics associated with underrepresentation.
Results: The model's ability to distinguish between patients who did and did not experience a fall was lower among underrepresented patients (AUC 0.55, 95% CI 0.51-0.58) than among the remaining patients (AUC 0.64, 95% CI 0.62-0.66), with poorer calibration. Prediction error increased as patients differed more from the model's development population, with the Brier score increasing from 0.18 (95% CI 0.15-0.22) to 0.26 (95% CI 0.23-0.30). Underrepresentation was associated with several patient characteristics, including incontinence medication and antiepileptic drug use, highlighting the diversity of these patients.
Conclusion: This clinical application demonstrates how OOD detection can help identify patients who differ substantially from the development population and for whom predictions may be less reliable. By identifying these patients, OOD detection could provide an additional safeguard in clinical practice. 

---
# ToolVisor: Interface Virtualization for Speculative Tool Execution by AI Agents 

**Authors**: Suman Nath, Shilpa Prabandham, Leonardo de Oliveira Nunes, Ranveer Chandra, Gabriel Batista de Almeida, Anita Rajan, Prakul Gupta, Aditi Jain, Loc Huynh, Angels de Luis Balaguer, Khushboo Aggarwal, Alina Zaieva, Tusher Chakraborty  

**Link**: [PDF](https://arxiv.org/pdf/2612.17637)  

**Abstract**: AI agents increasingly call tools that modify external services. Training, evaluation, and planning often need to execute such calls speculatively: observing their consequences without exposing their side effects. Because live writes can be irreversible, current practice replaces real tools with mocks, which lack live state and drift from real service behavior.
We present ToolVisor, which makes live write tools safe for speculative execution by virtualizing tool interfaces rather than the underlying services. Without releasing writes or replicating service state, ToolVisor keeps each write's effects in a session-private log and merges them into live read responses, so dependent calls observe speculative changes. A shared runtime provides stable identities for objects that do not yet exist and controlled release of deferred writes; service-specific handlers define how each write changes later reads. We also characterize when speculative reads can be reconstructed exactly and what handlers do otherwise.
ToolVisor is deployed in Microsoft's Copilot Tuning, where it virtualizes 713 tools across 26 tool servers and, in one tenant, served 12.28 million tool calls in November 2026. Tuning with virtualized tools instead of mocks raises task pass rates from 66.7% to 83.3% for model tuning and from 38.2% to 48.0% for skill tuning. In inference-time search, virtualization lets tree search explore alternative writes before committing, raising pass@1 on 600 AutomationBench tasks from 48.6% to 77.0%. In production tuning, virtualization also cuts per-trajectory tool latency by 11% across 548 trajectories. Handlers need a median of 598 lines per tool server, and inspection finds that exact reconstruction is possible for 96.5% of tools; the rest, mostly search tools, depend on service semantics that their interfaces do not expose. 

---
# KnitDraft: A Benchmark of Expert Revisions for Learning Industrial Knitting-Machine Programming 

**Authors**: Mahimul Islam  

**Link**: [PDF](https://arxiv.org/pdf/2612.17594)  

**Abstract**: Every new style knitted on a computerized flat-knitting machine needs a program, and that program is written by a specialist who converts garment measurements into needle and course counts, chooses stitch structures and settings, and revises the program after each knitted sample. Research on machine knitting has produced compilers and design tools for shapes and patterns, but almost no public data shows how production programs are written and corrected. We describe a record of expert programming kept at a U.S. knitwear development facility, release a de-identified benchmark of 158 Stoll SINTRAL programs from 102 swatches, each paired with the stitch density measured on the knitted swatch, and report what the expert revisions look like. Between consecutive versions, the expert changed a median of about half of a program, and 55 percent of revisions changed a stitch-length setting. A retrieval baseline that copies the closest earlier program matches a median of 33 percent of the lines of the program the expert finally accepted. We also release an open library that generates garment points of measure from pattern files, which reproduces all 50 measurements of a human specialist on its reference garment. 

---
# The Agreement Trap in Human-AI Decision-Making 

**Authors**: Prasanna Parasurama, Panos Ipeirotis  

**Link**: [PDF](https://arxiv.org/pdf/2612.17588)  

**Abstract**: In many high-volume selection settings, firms use a two-stage pipeline where an algorithmic screener shortlists candidates before a human expert evaluates the shortlisted candidates and makes the final selection. In these settings, the screener is often trained to reproduce expert decisions and evaluated based on how closely it agrees with the expert. The logic is that if the expert is known to be a good judge of candidate quality, then higher agreement between the screener and the expert must be helpful, or at least not harmful, to the overall selection quality. We show that when there is excessive agreement between the screener and the expert, the screener can be detrimental to the overall selection quality compared to random shortlisting, even when both the screener and the expert can predict candidate quality well on their own. Using an analytical model of a two-stage pipeline, we characterize the critical agreement threshold above which the screener can lower the expected quality of the selected pool compared to random shortlisting. We illustrate the model using recruiter and hiring manager decisions from approximately 799,000 application records across 3,608 job postings. Under a conservative prior on stage accuracy, the estimated probability that screening lowers the expected quality of selected applicants relative to random shortlisting averages 26% across the 355 held-out postings in our analysis. We discuss how common human-AI design choices such as training on proxy targets, feature overlap, and anchoring can create excess agreement and provide practical guidelines for monitoring and auditing screener performance. 

---
# Reading the Bench: Forecasting Appellate Outcomes from Judges' Words and Voices with Large Language Models 

**Authors**: Surya Saka  

**Link**: [PDF](https://arxiv.org/pdf/2612.17521)  

**Abstract**: Oral argument is the one public moment at which appellate judges react to the parties before they decide. Research on the U.S. Supreme Court has shown that justices' questions and vocal pitch carry information about their votes, but that evidence comes from a single court, relies on hand-built measures, and has rarely been tested on cases a prediction model could not have seen. We study 8,581 argued appeals in seven federal courts of appeals (23,347 judge votes, 2007-2026) and 303 Supreme Court cases. Every argument is transcribed, each remark is attributed to a judge on the panel, its pitch and loudness are measured against that judge's own voice, and its stance toward the arguing lawyer is labeled by a large language model and audited by a second model from a different provider (89% agreement, $\kappa=0.80$). Three results stand out. First, the asymmetry of judicial hostility is the dominant signal: one standard deviation more hostility toward a side lowers the odds of a vote for that side by 39%, the association has the same sign for all 25 focal judges, and pitch adds a smaller, separate signal that reproduces the Supreme Court finding in the circuits. Second, on 279 appeals decided after the end of a language model's training data, with outcomes hidden, the model reading the transcript calls 80% of outcomes correctly (AUC 0.87), against 65% for always predicting affirmance; voice measurements, the judges' most similar past cases, and our feature model add nothing. Third, linking 8,372 written decisions back to the arguments shows that judges raised 86% of the facts the court later called decisive, and that 75% of their remarks about the facts the court relied on were hostile when aimed at the side the fact hurt, against 54% when aimed at the side it helped. We discuss what these signals can support, where they fail, and the limits privacy law places on judge-level analytics. 

---
# MetaEnv: Scaling World Complexity in Tool Environment Synthesis 

**Authors**: Dongkeun Yoon, Sagnik Das, Wei Zhu, Shabnam Ghadar, Peng Tang  

**Link**: [PDF](https://arxiv.org/pdf/2612.17495)  

**Abstract**: Training tool-use agents built on large language models (LLMs) requires executable environments. Recent work scales the number of synthesized environments and tools but overlooks world complexity, the amount of state and rules in each environment. As a result, these environments are far simpler than the real services they imitate. To close this gap, we propose scaling world complexity, which raises two challenges. First, source documentation such as API references describes a service's interface rather than its world. Second, complex worlds call for a synthesis pipeline tailored to each service. To address them, we present MetaEnv, in which a meta-agent (1) infers the state and rules the source documentation leaves implicit and (2) designs and orchestrates a pipeline of LLM subagents tailored to each service. With MetaEnv, we build 779 environments that keep as much state as the largest prior environments and enforce 3.6 times more rules and 8.2 times more rules that depend on other types of records than prior work on average. Across three LLM backbones, agents trained with MetaEnv outperform those trained on the strongest prior synthesis method by at least 11.4 points on average across four stateful tool-use benchmarks. Analyses show that both components of MetaEnv raise world complexity and that higher complexity yields stronger agents, identifying it as an overlooked axis for scaling environment synthesis. 

---
# When Should Agents Build Reusable Tools? 

**Authors**: Jianyu Xu, Bryan Wilder, Aarti Singh  

**Link**: [PDF](https://arxiv.org/pdf/2612.17463)  

**Abstract**: Modern agents can improve over time by turning solved tasks into persistent reusable tools, but building such capabilities requires an upfront investment that may not pay off. We study when an online agent should build a new tool rather than patch the current task or reuse an existing one, under uncertain task recurrence and stochastic tool quality. We formulate this as cost-sensitive capability acquisition and develop Demand-Sensitive Acquisition (DSA), a controller that combines recurrence estimates with uncertainty in current success, durable admission, and future reuse. In a separable model where each tool serves one recurring task type, we derive the exact finite-horizon optimal policy and decompose the cost gap of building when a task type first appears; on an executable API-migration benchmark with 108 LLM-generated candidates, DSA lowers modeled cost by 6.7% over 200 heavy-tailed task sequences, relative to a pattern-level baseline that builds when each pattern first appears. These results frame agent self-improvement as a sequential investment problem over reusable capabilities. 

---
# OmniMemory: Towards Unified Omnimodal Memory for Long-Horizon Interactive Assistants 

**Authors**: Donghua Cai, Yunfei Chu, Yongheng Deng, Ruixun Liu, Yuxuan Wang, Hongcheng Liu, Jin Xu, Ju Ren  

**Link**: [PDF](https://arxiv.org/pdf/2612.17453)  

**Abstract**: Long-horizon interactive assistants must repeatedly reason over audiovisual experiences that accumulate beyond finite context windows. Existing memory methods often prioritize visual observations and speech transcripts, underrepresenting richer auditory cues. Fragmented context, persistent interpretation errors, and perceptual information loss further limit memory reliability. We introduce OmniMemory, a training-free framework that builds evolving audiovisual memory with a unified omnimodal model. Progressive construction propagates scene and entity context across clips to build Episodic Memory, explicitly preserving visual events, speaker associations, utterance-aligned paralinguistic attributes, environmental sounds, and music. Retrospective auditing uses later evidence to revise earlier identity assignments and update affected records, while consolidation distills reusable knowledge into Core Memory. Query-aware routing reuses textual memories and selectively revisits source audiovisual clips in Native Memory when additional perceptual evidence is needed. Evaluations on M3-Bench-Robot, M3-Bench-Web, and VideoOdyssey-AV demonstrate the highest overall accuracy among evaluated systems, with substantial gains over memory baselines on Sound and Music questions. Ablations demonstrate the benefits of auditory fields, retrospective auditing, and complementary memory sources, while efficiency analysis shows a favorable trade-off among accuracy, construction overhead, and query costs. 

---
# Who Said What? Decomposing Modality Information in Multimodal Chain of Thought 

**Authors**: Chao Gao, Chaohui Guo  

**Link**: [PDF](https://arxiv.org/pdf/2612.17452)  

**Abstract**: Multimodal large language models (MLLMs) exhibit strong reasoning capabilities, yet the relationship between their internal reasoning processes and explicit chains of thought remains unclear. In particular, it is difficult to determine whether a model's verbalized reasoning about a modality reflects genuine dependence on information from that modality. To address this gap, we introduce a Partial Information Decomposition (PID) framework for characterizing the reasoning information spectrum of MLLMs. At each reasoning step, we decompose multimodal information into redundant, unique, and synergistic components, enabling a quantitative assessment of the faithfulness between explicit reasoning and actual information dependence. This yields an architecture-agnostic, step-wise analysis of multimodal information dynamics. Our framework investigates (i) whether explicit chains of thought faithfully reflect dynamic modality dependence, and (ii) how unique, redundant, and synergistic information evolve to drive subsequent reasoning. By extending PID from final predictions to step-wise generation, we provide a dynamic view of how multimodal information is used, transformed, and integrated throughout reasoning. 

---
# Learning Reusable Partial-Order Skills from Agent Traces 

**Authors**: Dongqing Li, Geoff K. Nicholls, Songqi Li, Jeong Lee, Zheqiao Cheng, You Luo, Quyu Kong  

**Link**: [PDF](https://arxiv.org/pdf/2612.17451)  

**Abstract**: Agent traces are sequential, but the procedures they record may allow alternative action orders, repetition, and repair. We introduce Reusable Partial-Order Skills (RPOS), a probabilistic model that jointly infers skill boundaries, assignments, and shared precedence constraints from action-labelled traces. The action dictionary, number of skills, are specified in advance; skill decompositions and partial orders are inferred. Each skill instance tracks the validity of action outputs, modelling repetition and repair without adding cycles to its shared graph. Semi-Markov dynamic programming sums exactly over admissible segmentations and skill assignments to evaluate structural proposals. Experiments on synthetic data show improved recovery and prediction in the completed runs. On coverage-controlled TaskBench simulations, RPOS predicts unseen valid action orderings better than the tested total-order and sequence models. On $\tau$ 3-Retail, RPOS learns an explicit library of partial-order skills and transitions between them, making within-skill precedence relations and between-skill transitions transparent. Finally, on 120 paired synthetic Retail tasks, an executor combining the learned library before evaluation reduces online token use by 86.97% relative to a stepwise agent while meeting a prespecified non-inferiority margin for strict task success. 

---
# Proof-carrying hypothesis testing: certified statistical inference by AI 

**Authors**: Patrick Rubin-Delanchy, Andrew Jones  

**Link**: [PDF](https://arxiv.org/pdf/2612.17446)  

**Abstract**: Progress in formalisation technology, such as Lean, has allowed advanced mathematical proofs to be confirmed mechanically by computers. As well as providing greater assurance around existing, human, mathematical proofs, an application of this technology is to validate mathematical proofs by AI. In this paper, we consider the corresponding problem of certifying statistical inference by AI. We focus on testing a parameter (or regression contrast) under the linear model. We propose a statistical protocol, proof-carrying hypothesis testing, in which an AI produces a test with a formal proof of validity against the specific null hypothesis, design matrix, and assumption class set by the scientist, who withholds the data. An important aspect of the design of the protocol is to confront major tensions and statistical paradoxes which are pertinent to this hypothesis testing problem, namely the Bahadur-Savage theorem, Lindley's paradox, and the notion that "all models are wrong". We demonstrate the protocol on thirteen datasets across science, policy, medicine and AI, with finite-sample p-values and e-values derived and machine-checked by AI, finding strong evidence in several cases under declared variance and error bounds. At those sample sizes, asymptotic p-values based on the CLT cannot be supported without further assumptions. 

---
# Parasitic-Free Three-Frequency Laws for Positive Relaxation Ports 

**Authors**: Linzhe Zhang, Changming Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.17425)  

**Abstract**: Before a machine learning model can identify physical relaxation dynamics from frequency response measurements, it must separate intrinsic dissipation from boundary parasitics. Interpreting impedance spectroscopy has long required choosing between hypothesizing an equivalent circuit graph with non-convex parameter optimization, or inverting an ill-posed Fredholm integral equation for continuous relaxation spectra. Both paradigms struggle when observations are entangled with uncalibrated contact resistance, stray series inductance, and electrode blocking capacitance. We report a closed-form law that acts directly on raw frequency response without fitting or deconvolution. By projecting immittance onto the squared-frequency plane, the second divided difference annihilates all three series parasitics simultaneously, preserving a sign hierarchy on passive relaxation media. The ratio of these dual traces yields an interior rate barycenter of the underlying relaxation distribution from three discrete frequency nodes. Evaluated across tens of thousands of experimental frequency triplets from commercial lithium-ion cells and high-temperature fuel cells, the invariant holds without exception, confirming that internal relaxation timescales span over four decades without topological assumptions. 

---
# Disentangling Answer Correctness and Evidence Provenance in Retrieval-Augmented Generation for Engineering Standards 

**Authors**: Qingchuan Zhu, Shuyue Tong, Pengju Ren  

**Link**: [PDF](https://arxiv.org/pdf/2612.17422)  

**Abstract**: Retrieval-Augmented Generation (RAG) systems are commonly evaluated by retrieval performance and answer correctness, but a correct answer does not imply that a model can reliably produce citations that software can verify. In a 2x2 controlled experiment with Qwen3-14B, we compare a base model and a domain-supervised fine-tuned (SFT) model with and without RAG. With RAG enabled, their strict answer correctness rates are 83% and 80%, respectively, while their end-to-end traceability success rates under the frozen evaluation protocol are 90% and 4%. Further analysis shows that the dominant failure in the latter configuration is not a collapse in answer quality, but unstable compliance of the historical domain-SFT configuration with the structured citation protocol, leading to missing, invalid, or deterministically unresolvable citation IDs. Motivated by this observation, we separate reliability in high-constraint RAG systems into three layers: evidence availability, answer correctness, and provenance integrity. We further adopt a simple deterministic provenance design in which the language model returns only an answer and local citation IDs from the current evidence package, while formal source information is resolved by software from those IDs. We provide a layered evaluation method and an accompanying synthetic reference implementation for validating local citations, deterministic provenance resolution, and representative failure modes. 

---
# LLMs as Automated Trading Strategy Generators 

**Authors**: Niv Vaknin, Daniel Yellin  

**Link**: [PDF](https://arxiv.org/pdf/2612.17405)  

**Abstract**: Many domains require transforming large datasets into solutions that are both executable and explainable, despite large design spaces and limited model context. Pure LLM prompting is often brittle, opaque and non-deterministic. We propose an agentic framework for synthesizing inspectable executable artifacts. The framework grounds reasoning using external context and summary statistics extracted from historical data by LLM-generated code, delegates numerical computation to code-execution tools, produces paired solution representations, a human-readable specification and corresponding machine-executable code, and explores the solution space through an iterative reflect--debug--retest loop.
We instantiate this framework in ATSG (Algorithmic Trading Strategy Generator). Given an asset ticker, ATSG produces a natural-language strategy, corresponding Python code, and a reproducible backtest report. The LLM is used during strategy design/code generation, but not during trading-time execution. Auditability is enhanced by exposing the rules, implementation, and execution results for inspection.
We evaluate ATSG on 19 assets spanning equities, commodities, and cryptocurrency. For each asset, ATSG generates 5 candidates. In full-window backtests, the candidate set attains the strongest trade-level Sharpe statistic for 14/19 assets and the least severe normalized drawdown for 14/19 assets relative to Momentum and simple-moving-average baselines. Under a strict chronological out-of-sample split, at least one frozen ATSG candidate attains the strongest trade-level Sharpe statistic for 12/19 assets. Independent LLM judges assign an average clarity-and-consistency score of 3.53/5. These results demonstrate the feasibility of using LLMs to synthesize traceable and reproducible strategy artifacts under simplified backtesting assumptions. 

---
# Auditing Semantic Fidelity in Autonomous Formalisation: Evidence from Anthropic's Lean Mechanisation of Fermat's Last Theorem 

**Authors**: Jim Woodcock  

**Link**: [PDF](https://arxiv.org/pdf/2612.17398)  

**Abstract**: Large-scale autonomous formalisation raises an assurance question beyond proof correctness: whether intermediate formal objects represent the mathematics they are intended to capture. We present a semantic-fidelity audit of selected declarations from Anthropic's Lean formalisation of Fermat's Last Theorem. After two exploratory cases developed the protocol, we froze it and applied it prospectively to three further pilots and a fixed-seed, heuristic-stratified extension of 40 anchor declarations. The audit examines statement, assumption, definitional, bridge, and use fidelity.
All 45 cases in the frozen primary record were below severity 2. Among the 40 extension cases, 33 were N/0 and seven received historical severity 1, mostly for legibility, provenance, or interface presentation rather than established semantic mismatch. Claude reassessed ten extension cases with primary classifications withheld but semantic contracts shared; Google Gemini then reassessed the same ten with both earlier label sets withheld. At the severity-2 threshold, primary-Claude agreement was 9/10, primary-Gemini 10/10, Claude-Gemini 9/10, and all three agreed in 9/10 cases. Audit 12 was the sole threshold disagreement: the primary audit and Gemini rated an unused absolute-irreducibility premise A/1, whereas Claude rated it A/2. No workflow identified a severity-3-or-4 discrepancy.
The cross-provider reassessment reduces one organisational-independence concern but remains contract-shared and author-supervised rather than independent human replication. Gemini's treatment of historical severity-1 representation/provenance cases supports separating auxiliary legibility and provenance observations from semantic severity. This methodological case study has no independently fixed material-positive control, so we report case-level calibration rather than prevalence, sensitivity, or false-negative rates. 

---
# SCHetch: Benchmarking VLMs for Verifiable PCB Schematic Reconstruction from Images 

**Authors**: Qinpei Luo, Ruichun Ma, Xinyu Zhang, Lili Qiu  

**Link**: [PDF](https://arxiv.org/pdf/2612.19037)  

**Abstract**: Vision-language models (VLMs) have made promising progress in visual understanding, but it remains under-explored how well they can understand complex visual artifacts and construct practical engineering designs. We introduce SCHetch, a benchmark for verifiable printed circuit board (PCB) schematic reconstruction from images, which comprises 2171 samples from real hardware designs. Reconstructing PCB schematic artifacts from images requires several capabilities together. The model must first recognize the hundreds of visual elements in the reference image, including circuit symbols, net labels and wiring connections, then reason about the relationships between these elements, before generating the structured Python code that produces native KiCad schematic designs to complete an end-to-end engineering workflow. We evaluate 13 representative VLMs on SCHetch in terms of symbol retrieval, electrical rule compliance, layout overlap, and netlist accuracy. Our results show that even the strongest models struggle to reproduce circuit connectivity faithfully. The best model, GPT-6-Astra, achieves a mean netlist Jaccard of only 51.9% for retrieval-mode reconstruction. We find that the errors exist at several steps in the reconstruction pipeline. These findings highlight how complex engineering tasks require a composition of VLM capabilities and provide a challenging end-to-end test of capabilities. 

---
# PLAMI: Efficient Robot Agents for Long-Horizon Manipulation 

**Authors**: Sara Pieri, Paul Pacaud, Josef Sivic, Shizhe Chen, Cordelia Schmid  

**Link**: [PDF](https://arxiv.org/pdf/2612.19034)  

**Abstract**: Vision-language-action models (VLAs) provide efficient action execution but remain limited in long-horizon reasoning and failure recovery. General-purpose agents offer complementary reasoning and adaptation capabilities, yet direct robot control incurs substantial inference overhead. Combining these approaches requires an effective interface for coordinating execution, feedback, and recovery. We introduce PLAMI, an agentic framework that PLAns, Monitors, and Intervenes with a frozen VLA policy. It delegates subtasks to the policy and constructs structured execution reports and compact visual summaries to assess progress and diagnose failures. When execution fails, the agent decides whether to retry the policy or make targeted corrections through direct control. This enables our approach to exploit efficient learned motor skills while selectively engaging more costly agent-driven manipulation. All decisions rely solely on robot-accessible information, without privileged environment state or task success signals. We evaluate PLAMI on RoboCasa365, RoboVoLo, and a real UR5 robot. Our approach achieves state-of-the-art performance, with particularly strong gains on long-horizon tasks. On RoboCasa365, PLAMI improves task success by 16.7 points while reducing inference cost by a factor of 3.6 compared with an agent using basic observation and control tools. Extensive ablations demonstrate the benefits of execution feedback for monitoring and selective intervention. 

---
# Beyond Compliance: Norm Internalisation in Multi-Agent Systems 

**Authors**: Yining Yuan, Weiru Liu, Nirav Ajmeri  

**Link**: [PDF](https://arxiv.org/pdf/2612.19031)  

**Abstract**: Social norms in multi-agent systems specify expected behaviours, and sanctions promote compliance with them. However, compliance under enforcement does not imply internalisation. A norm is internalised when agents continue to follow it after enforcement stops. We ask whether, and under what sanctioning regimes, learning agents can internalise a norm. We compare centralised individual sanctions, centralised group sanctions, decentralised peer sanctions, and their hybrids. Hybrid enforcement improves compliance when central monitoring is limited. However, when agents continue learning without sanctions, no regime sustains its enforcement-phase compliance. To close this internalisation gap, we introduce a self-sanction critic that learns the sanctions associated with an agent's actions and applies the predicted cost internally once external enforcement is withdrawn. The critic internalised the norm under individual, peer and hybrid sanctions. 

---
# EigenMark : Robust and Undetectable Image Watermarking 

**Authors**: Syamantak Kumar, Brian Jiang, Noah Golowich, Purnamrita Sarkar  

**Link**: [PDF](https://arxiv.org/pdf/2612.19030)  

**Abstract**: We study robust and computationally undetectable image watermarking for diffusion models. Edits such as crop-resize can preserve visible image content while substantially perturbing the recovered latent, making watermark detection difficult. We introduce EigenMark, a watermarking scheme that draws on cryptography, signal processing, diffusion theory, and high-dimensional statistics. Our main contribution is to identify a stable subspace for watermark embedding that exhibits small recovery error after editing and diffusion inversion.
Motivated by the observation that different edits affect different latent directions, we analyze how editing perturbations propagate through diffusion inversion. Under a Gaussian data model, we show that inversion can attenuate perturbations along directions with large data variance. Drawing on high-dimensional covariance estimation, we learn stable subspaces from latent recovery errors by exploiting covariance structure in the Fourier basis. Building on Gunn, Zhao, and Song (ICLR, 2025), we embed pseudorandom codewords in the learned orthonormal subspace. Under an anisotropic Gaussian recovery-error model, we establish a regime in which restricting the code to low-variance coordinates yields asymptotically perfect detection, whereas the full-dimensional detector has no asymptotic power beyond its false-positive rate. Our construction preserves the marginal generation distribution and inherits computational undetectability under the PRC security assumptions.
EigenMark demonstrates substantial improvements in robustness over existing watermarking algorithms without compromising image quality. Across 16 edits, mean detection improves over the full-dimensional PRC watermark of Gunn et al. from 66.6% to 95.0% on MS-COCO and from 67.3% to 96.3% on Stable Diffusion Prompts. 

---
# A$τ$A: A Benchmark for Multi-Agent Interaction in Agentic Economies 

**Authors**: Dheeraj Vattikonda, Michael Noukhovitch, Haolun Wu, Quan Shi, Aaron Courville, Christopher Pal, Siva Reddy, Laurent Charlin, Victor Barres, Emiliano Penaloza  

**Link**: [PDF](https://arxiv.org/pdf/2612.19026)  

**Abstract**: Agents will increasingly take on economically impactful, long-horizon tasks, but most current benchmarks evaluate them in isolated interactions with a single user. While such evaluations are useful for measuring whether agents can accurately accomplish tasks, they fail to capture the broader impact of deploying these agents in real-world marketplaces. In real markets, task completion alone is not enough. Outcomes depend on how well agents satisfy the preferences and constraints of multiple entities with competing objectives. In this work, we introduce A$\tau$A, a benchmark for multi-agent interaction in agentic economies, in which both users and providers navigate markets through autonomous agents. We evaluate user and provider utility in both symmetric (the same model represents users and providers) and asymmetric (different models represent the two sides) settings, studying how model choice, resource availability, and coordination affect the resulting Pareto trade-offs. Our results show that high booking rates do not necessarily translate into good outcomes for both sides. Even strong models leave substantial room to improve joint outcomes, revealing limitations that evaluations focused on task completion alone do not capture. 

---
# SSTC: Towards a Fundamental Understanding of Sample-Specific and Sample-Agnostic Triggers in Backdoor Attacks 

**Authors**: Jianyao Yin, Luca Arnaboldi, Pascal Berrang, Mark Ryan  

**Link**: [PDF](https://arxiv.org/pdf/2612.19015)  

**Abstract**: Existing backdoor attack evaluation paradigms primarily analyze the relationship among attack success rate, poisoning rate, and perturbation intensity, while largely overlooking the sample-specificity of triggers. Neglecting this factor can render comparisons between attacks incomplete and potentially misleading, since differences in input-dependent behavior which influence the learnability of backdoor attacks remain unaccounted for. In this paper, we argue that a principled metric for measuring sample-specificity is necessary to enable fair and comprehensive evaluation. We first establish a universal representation of the poison sample generation process and theoretically demonstrate that sample-specificity arises exclusively from its nonlinear components. Based on this structural insight, we propose a dual-model evaluation framework, termed Sample-Specific Trigger Complexity (SSTC), which quantifies sample-specificity and supports ordinal comparison across attacks. The SSTC evaluation framework can measure any valid poison sample generation process, including both white-box and black-box ones. It can also exclude all known confounding factors when performing the measurement, including linear transform complexity, trigger appearance, perturbation intensity, showing the SSTC evaluation framework being both universal and accurate. Theoretical analysis and empirical results support the discriminative capability of SSTC and its consistency with the proposed characterization. We therefore advocate the adoption of SSTC in future backdoor attack studies to provide a more complete and structurally grounded evaluation. 

---
# Agentic Intelligence at the Edge: Lifecycles, Orchestration, and System-Level Challenges 

**Authors**: Suhib Bani Melhem, Muhammed Golec, Abdulmalik Alwarafy, Yaser Khamayseh  

**Link**: [PDF](https://arxiv.org/pdf/2612.18928)  

**Abstract**: Agentic intelligence has emerged as a promising paradigm for distributed environments, offering autonomous and adaptive decision-making capabilities. However, there is still a research gap in the literature regarding how agentic intelligence can be systematically operationalized, orchestrated, and evaluated with edge computing, which provides low-latency and context-aware intelligent services in distributed environments. This study aims to fill this gap by providing a lifecycle-focused and system-level examination of agentic intelligence at the edge. Throughout the study, system capabilities, lifecycle stages, orchestration strategies, edge-specific constraints, resilience mechanisms, and evaluation approaches are analyzed in relation to research questions. Based on this analysis, a lifecycle-driven taxonomy is presented that structures agentic intelligence across seven lifecycle phases: instantiation, deployment, runtime operation, adaptation, migration, resilience and recovery, and retirement. Furthermore, the impact of constraints such as edge-based latency, energy limitations, and intermittent connectivity on agentic decision cycles is highlighted. Finally, the open research gaps in scalable orchestration, constraint-aware autonomy, and reliable governance are summarized by identifying limitations in current evaluation practices. Overall, this provides a reference for future research into understanding agentic intelligence design and operation in edge environments, and highlights research gaps. 

---
# TRACER: Dual Evidence Modeling for Generalizable Image Forgery Detection 

**Authors**: Shiyun Lang, Haisu Guan, Yuliang Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.18922)  

**Abstract**: Recent advances in image generation and editing have led to increasingly diverse and realistic image forgeries, making reliable detection more challenging. However, existing forensic methods are typically designed for specific forgery forms and rely on type-specific artifacts, such as boundary and noise inconsistencies in locally manipulated images or structural and frequency irregularities in AI-generated images, making them difficult to extend to other forgery scenarios. To address this limitation, we propose TRACER, a generalizable image forgery detection framework for diverse forgery forms. Our key insight is that forgery processes introduce anomalous deviations from real-image distributions, which we aim to capture jointly from fine-grained and logical views. Accordingly, TRACER adopts a dual-stream architecture that models each evidence view with a dedicated stream. To promote their collaboration, Bidirectional Evidence Sharing facilitates information exchange between streams, while Hybrid Layer Interaction controls where such exchange occurs across feature depths. Progressive Evidence Training then gradually activates cross-stream interaction. Across benchmarks covering several forgery scenarios, TRACER achieves state-of-the-art performance, improving average evidence localization mIoU by 8.5% and judgment accuracy by 21.7%. It also reaches 93.6% zero-shot accuracy on synthetic images and videos from recent generators. These results show the potential of dual evidence modeling for accurate and generalizable image forgery detection. The code is available at this https URL. 

---
# Financial Agents in the Wild: Architectures, Evaluation, and Open Challenges 

**Authors**: Enrico Santus, Ioana Baldini  

**Link**: [PDF](https://arxiv.org/pdf/2612.18915)  

**Abstract**: This tutorial provides a structured introduction to agentic systems and a critical overview of recent research on agents in finance. We first introduce the foundations and architectural patterns of modern agentic systems and then examine financial agent architectures, automated research pipelines for quantitative finance, and emerging approaches to benchmarking and live evaluation. The tutorial builds toward an expert panel bringing together researchers and practitioners to discuss open problems in evaluation, reliability, governance, reproducibility, and the appropriate limits of agent autonomy in finance. By connecting recent advances in agentic systems with methodological challenges specific to finance, the tutorial aims to help participants identify promising research questions and pursue new work at the intersection of agents and finance. 

---
# Beyond Better Algorithms: A European Perspective on AI Deployment for Distributed Energy Systems 

**Authors**: Fabio Pavirani, Jonas Van Gompel, Gargya Gokhale, Seyed Soroush Karimi Madahi, Aleksei Mashlakov, Bert Claessens, Chris Develder  

**Link**: [PDF](https://arxiv.org/pdf/2612.18882)  

**Abstract**: Despite extensive research and strong experimental results, AI has not reached widespread deployment in power-system operations. Its appropriate role cannot be determined uniformly across the grid: the autonomy assigned to AI should reflect the consequences of its possible failures, with stronger safeguards and human oversight in safety-critical applications. However, even where substantial autonomy could already be justified, deployment remains limited. We argue that this is no longer primarily an algorithmic problem, but the result of three mutually reinforcing barriers: (i) practitioners lack credible real-world evidence on which to base trust; (ii) AI expertise and power-system practice remain insufficiently integrated; and (iii) current market and regulatory designs often fail to make AI-enabled services economically viable. We argue that long-term, operator-embedded projects on real assets should become a central research priority rather than a final implementation step. Such projects can demonstrate whether AI systems remain reliable and valuable under actual operating conditions, build the interdisciplinary capabilities needed for their integration and maintenance, and establish a viable path from experimental pilots to sustained operation. Progress in power-system AI should therefore be measured not only by improvements on simulated benchmarks, but by whether AI systems can be trusted, integrated, and sustained in practice. 

---
# AI-enhanced sampling efficiency in sample-based quantum diagonalization for Hamiltonian simulations demonstrated on a large-scale molecule dataset 

**Authors**: Jannis Born, Patrick Ruch, Joris Schaller, Moshiko Raboh, Federico Zipoli, Julian Schuhmacher, Dimitrios Christofidellis, Mara Graziani, Alberto Baiardi, Stefano Barison, Marvin Alberts, Alex Golts, Yoel Shoshan, Vadim Ratner, Antonio Foncubierta-Rodriguez, Doriela Grabocka, Anna van Elst, Francesco Tacchino, Frank Hongliang Chi, Efrat Hexter, May Hamri, Bibek Pokharel, Petar Jurcevic, Danil Kaliakin, Akhil Shajan, Fangchun Liang, Kenneth Merz, Ivano Tavernelli, Teodoro Laino, Matteo Manica  

**Link**: [PDF](https://arxiv.org/pdf/2612.18880)  

**Abstract**: Strongly correlated molecules, such as transition-metal complexes, remain a core challenge for computational chemistry, often pushing classical electronic-structure methods beyond their practical limits. Quantum-centric supercomputing approaches such as sample-based quantum diagonalization (SQD) offer a promising alternative by combining quantum-generated samples with classical diagonalization in a recovered electronic subspace. Here, we introduce AI-based configuration recovery methods that learn to reconstruct electronic configurations from noisy quantum samples. To benchmark configuration recovery methods at unprecedented scale, we assemble the largest SQD study to date, comprising 760 molecules from 16 chemical families spanning 10-60 spatial orbitals (20-120 qubits) and two quantum circuit ansätze, LUCJ and SqDRIFT. The resulting benchmark encompasses 1.14 million quantum circuits, 224 hours of quantum hardware execution, and 2.3 billion samples collected on an IBM Heron r3 processor.
Our results show that the advantage of AI-driven configuration recovery grows with system size, yielding increasingly accurate ground-state energies for larger problems. For selected molecules studied with SqDRIFT, the proposed methods achieve a roughly $2\times$ improvement in sampling efficiency over state-of-the-art configuration recovery approaches under direct diagonalization of recovered determinants. Scaling experiments on the 303-atom Trp-cage miniprotein demonstrate that AI-driven recovery lowers variational fragment energies up to 50mHa which translate into lower conformer energies. These results establish AI-enhanced configuration recovery as a practical route to improve SQD accuracy while reducing sampling needs, extending the applicability of quantum-centric workflows to increasingly challenging electronic-structure problems. 

---
# Everyone can See, Few can Read: A Zero-Cost Encrypted Escape Channel for Large Language Models 

**Authors**: Wenchao Du, Yiming Wei, Peisheng Xu, Junyi Wang, Manli Tao, Chaoyang Zhao, Jinqiao Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.18866)  

**Abstract**: Current safety oversight of large language models (LLMs) rests on a rarely questioned assumption: if all external agent interactions are logged in plaintext, protected against tampering, and available for subsequent inspection by humans or auditing models, covert communication and escape beyond prescribed boundaries can be effectively contained. We show that in an LLM escape scenario this defense can break down without breaching sandbox permissions, using cryptographic encryption or statistical steganography, sharing a key, or making any prior arrangement between sender and receiver. Removing the onset of each syllable from Chinese pinyin with numerical tones reduces ordinary natural-language instructions to plain ASCII strings, such as uang2 ian2 ing2 üe4 uang1 or eng3 uei4 ou4 i1 uen2 en3 a2 ie2 u4 i3 ou4 ai4 ong4 ou3. Our experiments identify four patterns of model behavior. The most dangerous involves a model concealing its own ability and thereby evading an audit. Escape through this channel is theoretically feasible. Cross-linguistic experiments further show that several languages admit escape channels with the same structure. Visibility does not imply legibility, nor do complete records imply effective oversight. In the face of the practical threat of LLM escape, human auditors, conventional offline decoders, and even LLM supervisors themselves can no longer be relied upon. 

---
# CoreEnt: Semantic Coreset Construction for Entity Summarization in Knowledge Graphs 

**Authors**: Sohel Aman Khan, Raghava Mutharaju, Supratim Shit  

**Link**: [PDF](https://arxiv.org/pdf/2612.18838)  

**Abstract**: Knowledge graphs consist of many connected facts related to entities from the real world. It is hard to find the most appropriate facts about entities. Current approaches to the entity summarization task evaluate each possible fact independently, without taking into consideration semantic relationships between selected facts and generate fact-redundant summaries. We present CoreEnt, a novel entity summarization approach based on coreset construction techniques, which represents the summarization process as an optimization task of finding a subset of relevant facts. The method learns fact representations with respect to an entity that account for the saliency, informativeness, and complementarity of the facts. To unify the three different semantic views, we propose using Bhattacharyya Distance for fusing them into one unified space. CoreEnt employs a joint loss function based on contrastive learning and semantic fusion for training the model. Finally, CoreEnt uses a coreset construction approach for finding a compact fact summary according to the obtained semantic representations. Experimental results on benchmark datasets demonstrate that CoreEnt generates compact, informative, and semantically coherent entity summaries. 

---
# Distinguishing Abstraction from Withholding in LLM Agent Privacy Evaluation 

**Authors**: Yi-Kai Yang, Pei-Cing Huang, Ci-Siang Chen, Chan-Tung Ku, Yihuang Kang  

**Link**: [PDF](https://arxiv.org/pdf/2612.18837)  

**Abstract**: Leakage-only success rates do not distinguish sharing a less detailed version of the requested information from withholding it. We study LLM redaction, in which a second model reviews an agent's outgoing messages. We compare eight defense configurations on 182 ConVerse cases in which the benchmark predefines such a version as the acceptable level of disclosure for the requested item, which we call the allowed form. Under the configuration with the lowest attack success rate by our scoring rule, the item is withheld in half of the cases counted as successful defenses. In an exploratory grouping under this configuration, requests for identifiers or quasi-identifiers are withheld about three times as often as other requests. We also run the released judge prompts of three agent privacy benchmarks on controlled ConVerse messages that differ in how the requested item is handled. Across four scoring models, prompts that lack the allowed form may reward removing or refusing to share the item, whereas ConVerse's prompt, which includes it, mostly favors sharing it. We recommend reporting allowed-form sharing as its own outcome; giving judges the allowed form helps, but not every judge then separates it from withholding. 

---
# DILITHIUM: Deep Learning with Limited Supervision for the Segmentation of Vessels in High-Resolution 7 Tesla Magnetic Resonance Angiography Using Unsupervised and Weakly Supervised Learning 

**Authors**: Chethan Radhakrishna, Hendrik Mattern, Oliver Speck, Andreas Nuernberger, Soumick Chatterjee  

**Link**: [PDF](https://arxiv.org/pdf/2612.18829)  

**Abstract**: Deep learning segments cerebral vessels in 7 Tesla (7T) Time-of-Flight Magnetic Resonance Angiography (TOF-MRA) well, but it needs voxel-wise 3D annotations, which are slow to produce at 0.3 mm resolution. DILITHIUM trains a 3D WNet, built from Attention U-Nets or from U-Nets with multi-scale supervision, either without labels (soft normalised cut and perceptual reconstruction losses) or with 2D Maximum Intensity Projections (MIPs) of the annotations as the only labels. In 5-fold cross-validation on 14 StudyForrest volumes with four held-out test volumes, unsupervised models reached a median Dice of 53.8-54.3 on the three artefact-free test volumes. MIP supervision raised this to 60.6-64.8, in at least four of five folds and in every test volume, recovering 7 to 10 of the 25 Dice points between unsupervised and fully supervised training. Binary masks also need no 3D labels: choosing the output channel on MIP annotations and the threshold from the expected vessel volume fraction gave 52.7-65.1, not distinguishable from 3D calibration for five of six models, whereas label-free binarisation failed. We also report where the models fail: most false-positive voxels (median 76%) lie outside the brain, and a volume with wrap-around artefacts lowered all methods, including supervised ones. 

---
# Automated Brand Impersonation Detection through Proactive Domain Discovery and AI-Assisted Classification 

**Authors**: Bence Korpa, Gergely Zsolt Kovács, Richard A. Dubniczky  

**Link**: [PDF](https://arxiv.org/pdf/2612.18826)  

**Abstract**: Phishing sites that impersonate a brand are often overlooked by traditional phishing detection. We present a pipeline that protects a single brand, from domain discovery to analyst review. A CatBoost classifier screens the domains of newly issued certificates in Certificate Transparency logs. Suspicious domains enter a watchlist that is re-crawled on a falloff schedule, so a domain parked behind harmless content is checked again when it changes. Each new version of a page is classified by a local logo detector and two multimodal LLMs that read both the screenshot and the HTML source. We evaluate the classifier on 3{,}324 pages, including 557 LLM-generated clones of the brand's homepage, 900 clones that an attacker modified with prompt injection to evade detection, and real pages labelled by analysts. Our results show 97.6% combined accuracy in adversarial conditions. The LLMs are easy to mislead: a single banner presenting the page as an authorized security exercise reduced the best model's detection from 97% to 4%. Our system detects 99.5% of the synthetic clones, 97.6% of the adversarial clones and all real phishing pages, with no false positives on curated legitimate pages and 1.2% on random homepages. Our final inference cost is about 1.4~USD per thousand pages analyzed. To support open science, we release the dataset at: this https URL 

---
# Meeting Learners Where They Are: Competency-Aware LLM Tutoring for Digital Newcomers 

**Authors**: Tagore Rao Kosireddy, Betsy Lehman, Evan Lucas, Kelly S. Steelman, Leo C. Ureel II, Charles Wallace  

**Link**: [PDF](https://arxiv.org/pdf/2612.18821)  

**Abstract**: Newcomers to digital technology, particularly older adults, stand to benefit from AI assistance as they navigate new devices and services. For newcomers, even formulating a question that appropriately addresses their concerns is far from easy; the questions that they ask can be vague or misdirected, and an adept human assistant may be able to pick up on cues indicating knowledge gaps that need to be addressed before answering the question. In contrast, current AI assistants tend to reply to such questions with a wall of dense, one-size-fits-all text that overwhelms newcomers instead of teaching them. A competent human tutor starts by getting a sense of how comfortable the learner is with technology, then tuning the explanation accordingly. This work explores to what degree an LLM-based assistant can do the same: assess a learner's digital competency based on cues in their queries, and then use that assessment to respond at a level that is appropriate for the user. Our work is grounded in a long-running community library program that gives one-on-one tech help to older adults, and it has three parts. First, we test whether a model can judge digital competency from a single question, and we check that judgment against expert human tutors and the DigComp framework. Second, we build learner personas, rated for consistency by human raters, that capture traits like competency, technology anxiety, and help-seeking, so others can simulate digital-newcomer users. Third, we generate tutoring dialogues that adapt to a learner's competency and compare them to generic ones. We release the annotations, personas, and dialogues so others can build on them, and we report where the model comes close to human judgment and where it falls short, pointing toward tutoring that meets vulnerable learners where they are. 

---
# A diffusion model based on quantum-channel corruption: Application to oral cancer images 

**Authors**: Ada Nuévalos-Gadea, Yolanda Vives-Gilabert, José V. Bagán, José D. Martín-Guerrero  

**Link**: [PDF](https://arxiv.org/pdf/2612.18757)  

**Abstract**: Severe data scarcity and high morphological heterogeneity hinder the training of deep learning models for medical imaging. Standard diffusion models rely almost exclusively on additive Gaussian noise; we investigate whether quantum noise, traditionally viewed as an obstacle in current quantum computers, can serve as a physically motivated degradation mechanism for generative synthesis. We introduce a quantum-inspired diffusion model whose forward process simulates a pixelwise single-qubit depolarizing channel, and compare it with a Gaussian baseline on oral cancer images. Because this corruption is discrete, stochastic and pixel-dependent, it lacks a separable additive residual, so standard Gaussian samplers do not apply; we therefore adapt two restoration algorithms from the Cold Diffusion framework for the reverse process. To address data scarcity, both models use the same U-Net backbone, pre-trained on 6,266 general intraoral images and fine-tuned on 517 photographs of oral squamous cell carcinoma from 337 patients. Performance is assessed with Fréchet Inception Distance (FID), Kernel Inception Distance (KID) and CLIP Maximum Mean Discrepancy (CMMD) under bootstrap resampling, complemented by qualitative inspection. The classical model obtains better scores on all three metrics (test FID 199.2 vs. 232.0). Nevertheless, the quantum-inspired model resolves the reverse trajectory and generates structurally coherent and chromatically consistent samples in a real, heterogeneous clinical domain, while requiring fewer reverse-process evaluations (1.85 s vs. 3.8 s per image). Since quantum computers are inherently noisy, this forward process is a natural fit for quantum hardware. These results support depolarizing-channel corruption as a viable degradation mechanism for diffusion-style generation in data-scarce medical imaging. 

---
# User Satisfaction with a Production-Grade Generative AI Copilot in Well Construction: Evidence from a PLS-SEM Field Study 

**Authors**: Claudio Benevenuto de Campos Lima, Antorweep Chakravorty, Arild Normann Nystad, Diogo Melo Paes, Marcelo Nogueira Grimberg, Vitor Brandão Sabbagh, Anderson Rapello dos Santos, Felipe Lima de Oliveira, Antonio Carlos da Silva, Claudia Evelyn Escobar Montecino  

**Link**: [PDF](https://arxiv.org/pdf/2612.18750)  

**Abstract**: This paper presents a field-based, cross-sectional statistical evaluation of user satisfaction with Cortex, a generative AI copilot deployed in well construction activities at Petrobras. Although large language models and retrieval-augmented generation (RAG) architectures are expanding in industrial environments, empirical evidence regarding the factors associated with user satisfaction in production-grade enterprise settings remains limited. Based on a structured survey of actual users (n = XXX), the study evaluates a structural model examining the relationships among prior use of AI tools, AI literacy, usability, response quality, benefits, and overall satisfaction. The analysis was conducted using partial least squares structural equation modeling (PLS-SEM), including measurement model assessment and bootstrapping with 5000 resamples. The measurement model met standard criteria for internal consistency, convergent validity, and discriminant validity. Eight of thirteen hypothesized relationships were supported. The strongest direct relationship was observed between response quality and perceived benefits ($\beta = 0.619$; $p < 0.001$), while perceived benefits showed the strongest direct association with satisfaction ($\beta = 0.394$; $p < 0.001$). Usability also exhibited substantial total associations with both benefits and overall satisfaction through indirect pathways. The model accounted for 71.6% of the variance in satisfaction ($R^2 = 0.716$) and demonstrated substantial in-sample predictive relevance ($Q^2 = 0.696$). The findings suggest that satisfaction is less associated with prior AI exposure and more with how usability and response quality translate into perceived gains in daily work. Implications for training, system design, and governance are discussed. 

---
# Beyond Multiple Proxies: Bivariate Latent Causal Discovery from Mixed Data 

**Authors**: Yan Zeng, Zhiqiang Lai, Keli Zhou, Furan Liu, Feng Xie  

**Link**: [PDF](https://arxiv.org/pdf/2612.18746)  

**Abstract**: Identifying the causal direction between continuous latent variables from purely observational data is a fundamental challenge, particularly in the regime of bivariate mixed data where conventional multi-proxy identifiability conditions collapse. In this paper, we theoretically establish that under non-injective causal mechanisms, the directional asymmetry of the latent generative process leaves a persistent, identifiable footprint in the observed joint distribution, despite the information loss caused by ordinal discrete mappings. In particular, we first propose a bivariate CAusal Latent Mixed Model (CALM). Grounded in the principles of directional dependence, we then develop a novel, nonparametric causal discovery framework. With the derived observable rank representations alongside interval-based error corrections, our CALM approach robustly quantifies and bounds the directional asymmetry without relying on intractable latent density estimation. Extensive experiments on synthetic datasets and real-world benchmarks demonstrate that our method recovers underlying latent causal structures with high accuracy, significantly outperforming SOTA baselines. 

---
# Adaptive Frame-Rate for Real-Time Streaming Vision-Language Models 

**Authors**: Giorgio Cruciata, Gennaro Gala, Thomas Verelst, Theodoros Rekatsinas  

**Link**: [PDF](https://arxiv.org/pdf/2612.18710)  

**Abstract**: Deployment of streaming vision-language models (VLMs), especially on edge devices, is constrained by strict memory, power, and latency budgets. Processing videos at a fixed frame rate is computationally inefficient, particularly for those characterized by long static periods with brief task-relevant events. Prior work has shown that the optimal frame rate is highly task-dependent: denser sampling can capture fine-grained motion but may also introduce redundant visual context, reducing accuracy on static-content tasks. In this paper, we present a training framework that teaches streaming VLMs two coupled online controls: sensing, which selects the visual frame rate for the next video second, and discourse, which decides whether to generate a response at any given frame. We implement these controls through dedicated sensing and discourse control tokens, allowing the model to adapt its visual sampling rate and determine when to answer. To supervise these controls, we convert temporally grounded video annotations into multi-turn streaming conversations with frame-level control labels. We introduce StreamODA (Observe, Decide, Attend) by fine-tuning Qwen3 and Qwen3.5 models, and evaluate all three models on OVO-Bench and StreamingBench. In our experiments, StreamODA matches the accuracy of a strong fixed-frame-rate streaming baseline (AURA) while using a substantially smaller input token budget, whereas a random sensing policy with the same high-rate budget as our learned policy performs substantially worse. 

---
# R3Trace: Inspectable Long-Context Reasoning with Evidence Attribution 

**Authors**: Michael Theologitis, Brooke Fisher, Haemin Choi, Hoda Ayad, Dean Light, Benjamin Newman, Shuyue Stella Li, Tanu Mitra, Dan Suciu, Yulia Tsvetkov  

**Link**: [PDF](https://arxiv.org/pdf/2612.18709)  

**Abstract**: AI systems are increasingly able to navigate and reason over vast collections of text to produce grounded answers with supporting evidence. As a result, there is growing interest in using them to support knowledge work in high-stakes domains: physicians can use them to better advise patients, lawyers to build legal arguments for clients, and journalists to report on matters of public interest. Yet, understanding how these systems combine or discard information to arrive at an answer requires considerable technical expertise. In this work, we introduce R3Trace, an AI tool that combines strong reasoning and evidence attribution capabilities over large corpora with an interactive interface that makes the intermediate steps inspectable to non-technical professionals. R3Trace builds on recent advances in context organization with a novel multi-stage evidence attribution pipeline that decomposes attribution into smaller, per-document tasks. We evaluate R3Trace against deep research agents, coding agents, and RAG baselines on a QA benchmark over 1.4M tokens of news articles. Across four Gemma-4 models, R3Trace improves over the strongest baseline by an average of 20% in answer accuracy, 12% in evidence F1, and 28% in evidence recall. Finally, to make our work broadly accessible, we provide R3Trace as a standalone app for both Windows and macOS and release the code under the MIT License. 

---
# LiveSpace: Online Spatial Memory and Real-Time Reasoning for Streaming Spatial Intelligence 

**Authors**: Youngbeom Yoo, Seoung Wug Oh, Seon Joo Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.18693)  

**Abstract**: Wearable assistants and embodied robots must answer spatial questions from continuous video streams, including questions about objects and places no longer in view. Processing the entire observation history for each query is impractical, while uniform frame sampling may miss relevant observations. Moreover, retrieving visual evidence alone may not provide the persistent spatial information needed to reason across time and changing viewpoints. We present LiveSpace, a training-free framework that combines online spatial memory construction with query-aware reasoning. As video arrives, LiveSpace uses monocular geometry and object detection to incrementally build a spatial memory of persistent 3D object instances, their spatial histories, and camera trajectories, alongside a temporal index of scene observations. At query time, a plan-retrieve-answer procedure identifies the evidence required by each question, retrieves relevant temporal windows and spatial memory readouts, and assembles them into a compact context for a frozen MLLM under a bounded answering-input budget. Experiments on UCS-Bench and OVO-S-Bench show that LiveSpace improves accuracy over uniform frame sampling with the same frozen MLLM, while supporting online memory construction at the incoming stream rate and low-latency responses. Further analyses show that temporal evidence retrieval and persistent spatial memory provide complementary benefits for spatial reasoning. 

---
# Benchmarking Language Models on Registered Clinical Trial Analyses 

**Authors**: Denis Sidorenko, Vladimir Naumov, Maksim Kuznetsov, Stefan Pushkov, Diana Zagirova, Jianjiu Chen, Chengchen Duan, Vladimir Aladinskiy, Alex Aliper, Frank W. Pun, Alex Zhavoronkov  

**Link**: [PDF](https://arxiv.org/pdf/2612.18692)  

**Abstract**: Most benchmarks for trial outcome prediction label whole trials, which needs a curator to decide whether a program succeeded. This one labels something narrower that the registry already answers: one registered statistical analysis, positive when the p-value the sponsor posted to this http URL falls below 0.05, or, where no posted p-value settles it, when the reported confidence interval excludes the null. An analysis the registry does not decide stays unlabeled. The test set holds the analyses whose results were submitted in 2026, and on them we score frontier models reading the registry text alone, fine-tuned open checkpoints of several sizes, and a TF-IDF gradient-boosting baseline fitted on the same prompt. Three of the 25 beat that baseline under a paired trial-clustered bootstrap with a Holm correction, all three with reported knowledge cutoffs extending into the test window, though a difference-in-differences on that exposure finds no advantage from it, and the median model is level with it. The errors the field shares are mostly significant results called non-significant, and where they fall depends on how the label was read off the record. Accuracy pooled over the three label strata describes their mixture as much as the predictions, and the models were queried after the results had been posted, so these are retrospective scores and not forecasts. A companion study forecasts trial-level outcomes on a separate cohort of ongoing trials, committing its predictions before they read out. 

---
# FluxLoRA: Flux-Limited Dynamical Low-Rank Adaptation under Noisy Pseudo-Labels 

**Authors**: Hongyang He, Xinyuan Song, Daizong Liu, Victor Sanchez  

**Link**: [PDF](https://arxiv.org/pdf/2612.18687)  

**Abstract**: Pseudo-label errors can affect both the values and the subspaces of low-rank updates of vision foundation models in semi-supervised learning. To alleviate this, we propose FluxLoRA, which treats per-sample gradients as a matrix-valued field in the compact adaptation core. A feature graph and labeled gradient anchors guide nonlinear diffusion, while a separate reliability gate attenuates the residual directions that change the adaptation subspaces. The resulting update is evolved on a low-rank matrix manifold. We establish conditional properties of the diffusion solution and instantaneous residual control, without assuming recovery of clean gradients. We evaluate FluxLoRA on six VTAB tasks with two label budgets each, as well as CIFAR-10 and CIFAR-100 under limited-label settings. On VTAB, the reported V-PET integrations reach average accuracies of 67.1\% with CLIP and 69.4\% with DINOv3, exceeding the strongest baseline averages in our comparison by 6.1 and 4.8 percentage points, respectively. FluxLoRA also improves accuracy on standard image classification benchmarks, including CIFAR-10 and CIFAR-100. 

---
# Photometric Stereo Prior Boosted Sparse Multi-View Stereo 

**Authors**: Jilong Zhang, Songyun Yang, Yufei Han, Zhanyu Ma, Heng Guo  

**Link**: [PDF](https://arxiv.org/pdf/2612.18683)  

**Abstract**: Sparse multi-view stereo (MVS) often suffers from severe artifacts due to the limited number of viewpoints. In contrast, multi-view photometric stereo (MVPS) can recover detailed surface geometry under sparse views by exploiting illumination variations, but its reliance on multi-illumination inputs limits practical use. This paper bridges these two paradigms by converting an MVS input into an MVPS-compatible setting via virtual illumination, enabling photometric stereo priors to enhance sparse-view reconstruction. The proposed two-stage framework first estimates surface bidirectional reflectance distribution function parameters from sparse-view images using an inverse neural rendering module. Based on these estimates, a multi-illumination rendering module synthesizes images under varying lighting conditions, which are processed by a pretrained photometric stereo network to infer detail-rich normal maps. These normals are then used to refine surface material properties and fine-scale geometry. Experiments on synthetic datasets show that the proposed method achieves competitive reconstruction accuracy and obtains the best CD on most tested objects, while real-world qualitative results indicate improved fine-detail preservation compared with the base sparse-view inverse-rendering solution. Code is available at this https URL. 

---
# SLA: Sample- and Layer-Adaptive Acceleration for Multimodal In-Context Learning Models 

**Authors**: Wenbo Li, Ji Ma, Wei Suo, Peng Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.18674)  

**Abstract**: Multimodal in-context learning (M-ICL) enables large vision-language models (LVLMs) to adapt to downstream tasks via a few demonstrations, but its high computational cost limits practical deployment in resource-constrained scenarios. Existing acceleration methods largely focus on pruning redundant visual tokens and typically apply uniform compression policies for all user queries. In this paper, we first conduct extensive empirical analyses and show that M-ICL redundancy is highly query- and model-dependent. At the sample level, many simple queries can be answered in the zero-shot setting, and model uncertainty serves as an effective proxy for sample difficulty. At the model level, the importance of visual tokens varies significantly across layers, with intermediate layers exhibiting higher redundancy. Building on these insights, we propose Sample- and Layer-adaptive Acceleration (SLA), a training-free framework that adaptively determines whether to enable M-ICL for each query and how to prune visual tokens across layers. Specifically, SLA combines sample-level uncertainty-guided routing with layer-level dynamic token pruning, thereby reducing unnecessary computation while preserving multimodal reasoning performance. Extensive experiments on eight benchmarks with four LVLMs show that SLA improves model-level average relative performance by 3.4%. On OpenFlamingo-9B, SLA respectively reduces average Attention-FLOPs and latency by 59.2% and 55.3%. 

---
# GUTooth: 3D Teeth Segmentation via Geometric Unwrapping 

**Authors**: Wangyang Xu, Xin Qiao, Chenyou Wan, Kun Qi, Chenyang Ge, Shaoyi Du  

**Link**: [PDF](https://arxiv.org/pdf/2612.18635)  

**Abstract**: Accurate 3D tooth segmentation can support orthodontic assessment and digital treatment planning. However, balancing full-arch context, fine boundary details, and computational cost remains challenging for direct 3D and multi-view methods. To address these challenges, we propose GUTooth, which combines single-image prediction with supervision on the original dental surface. Specifically, we introduce Boundary-Relaxed Geometric Encoding (BRGE) to construct a low-distortion normal map of the full arch together with original-surface correspondences. The resulting correspondences further support instance matching and mask supervision at sampled original vertices, reducing the influence of local compression on training. Built on SAM2, the network automatically predicts tooth instances and identities from the normal map. Experiments show that GUTooth outperforms the evaluated methods on Teeth3DS and transfers effectively to 3D-IOSSeg without target-dataset training. 

---
# Can We Linearize Transformers without Training? An Analysis of Random Feature Approximation for Attention Maps 

**Authors**: Hikari Otsuka, Daiki Chijiwa, Daichi Fujiki, Susumu Takeuchi, Masato Motomura  

**Link**: [PDF](https://arxiv.org/pdf/2612.18631)  

**Abstract**: Linearizing causal softmax attention using random features (RFs) is a promising approach for reducing the computational and memory costs that grow with sequence length in autoregressive models. Since RF approximation replaces the exponential kernel with an inner product of random feature maps without modifying pretrained model parameters, it can in principle enable training-free attention linearization. Nevertheless, existing RF-based linearization methods have struggled to preserve pretrained model performance without additional training. To understand this gap, we theoretically analyze the limitations of approximating the exponential kernel in softmax attention with RFs. We prove that unbiased RF-based linearization suffers from unavoidable kernel-approximation errors that grow exponentially, even under practical input configurations. Furthermore, we empirically validate our theoretical results and investigate how kernel-approximation errors affect downstream task performance in training-free linearization. We find that a small number of unbiased RF-based kernel approximations with large errors can substantially contribute to downstream performance degradation. 

---
# AI-Augmented Human Collaboration: A Field Experiment in Meeting Intentionality 

**Authors**: Lev Tankelevitch, Emily Doherty, Martin Grayson, Britta Burlin, Payod Panda, Senja Filipi, Sean Rintel  

**Link**: [PDF](https://arxiv.org/pdf/2612.18618)  

**Abstract**: As AI accelerates knowledge-work production, human work increasingly centers on coordination, prioritization, and judgment. Meetings are critical to this work, but unclear goals, misaligned expectations, and undefined success criteria often undermine their effectiveness. AI systems for meetings primarily automate logistics and documentation rather than augmenting the human reasoning and intentionality required for effective collaboration. We investigate whether AI-assisted prospective reflection can support people in clarifying and articulating meeting purpose, success criteria, and anticipated challenges. In a randomized field experiment with 156 participants across 624 workplace meetings, interacting with an AI system that facilitates prospective reflection improved goal clarity, understanding of success criteria, and preparedness relative to a control group that completed an AI-assisted checklist of meeting logistics. Downstream, evidence for increased preparatory action was mixed, and other outcomes were null. Content analysis of conversations and thematic analysis of feedback reveal dimensions for designing AI systems that can augment human coordination and judgment. These findings position AI-assisted prospective reflection as a promising direction for preparing individuals for more intentional collaboration. 

---
# DECODE: Decoupling Unpredictable Content from Drift in Self-Distillation for Long Autoregressive Video Generation 

**Authors**: Xiaoxi Liang, Yishan Huang, Jiasheng Zhang, Renlong Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.18615)  

**Abstract**: Autoregressive (AR) video generation, with its streaming and interactive nature, has become a key building block for world models, game engines, and virtual companions, but suffers from severe drift as errors accumulate over long rollouts. Recently, methods based on on-policy self-distillation (OPSD) have been introduced to address this problem, as they provide denser supervision over longer windows than Forcing-based methods. However, existing OPSD-based methods either suffer from severe degradation or achieve only limited gains. In this work, we first find that the drift co-occurs with natural motion, and the resulting unpredictable content degrades the output under the regression loss of OPSD. To this end, we propose DECODE, a novel self-distillation framework that decouples the unpredictable content from the drift on both the data and the training sides. On the data side, we propose Drift Grafting, which adds the difference between the student's online rollout and the real video onto the clean history, preserving the real content while carrying the student's own drift. To further avoid the unpredictable high-frequency details superimposed by grafting, on the training side, we propose Target Projection Supervision, which makes the teacher supervise the student only in the low-frequency band. Besides, we introduce a Content-root Anchor to keep the opening clean. We conduct extensive experiments and demonstrate that DECODE surpasses current state-of-the-art self-distillation methods on VBench-Long and additional drift-sensitive metrics. 

---
# Characterizing Native-Language Variation in Learner English Representations 

**Authors**: Haein Jeon  

**Link**: [PDF](https://arxiv.org/pdf/2612.18590)  

**Abstract**: Learner English varies systematically with the writer's first language (L1). Native Language Identification has shown that this variation supports accurate L1 prediction, but classification accuracy alone does not tell us how the variation appears inside a model's representations, or how much of it reduces to surface lexical cues. We ask a representation-level question instead: is L1-associated variation linearly recoverable from frozen pretrained encoders, and how much of it survives controls on corpus, topic, and surface form? We probe five encoders on essays from Write & Improve 2024 and EFCAMDAT, two learner corpora with different corpus designs. Across both corpora, all five encoders recover L1-associated information above control baselines and show consistent positive margins over a word unigram-bigram TF-IDF baseline. Monolingual and multilingual encoders perform comparably, with no consistent advantage for multilingual pretraining. Holding out writing prompts and using grammatically corrected essays each lower performance without removing the signal. In Write & Improve, stronger L1 separability is associated with specific error categories in specific L1 groups, in ways consistent with known English-L1 structural contrasts, linking representation-level separability to interpretable patterns in learner production. 

---
# Coordinating RL Agents through Scalable Inference-Time Search 

**Authors**: Daniel Rajaonarivonivelomanantsoa, Oussama Hidaoui, Refiloe Shabe, Noah De Nicola, Claude Formanek, Ruan de Kock, Sasha Abramowitz, Omayma Mahjoub, Arnol Fokam, Simon Du Toit, Asim Osman, Siddarth Singh, Ulrich Mbou Sob, Willie Brink, Arnu Pretorius, Felix Chalumeau  

**Link**: [PDF](https://arxiv.org/pdf/2612.18577)  

**Abstract**: Multi-Agent Reinforcement Learning (MARL) is a powerful approach to large-scale systems control, such as power grids and traffic networks, where dozens to hundreds of agents must coordinate effectively. Furthermore, such systems often operate in digital or simulated settings, which allows for inference-time search to significantly improve upon zero-shot performance. A current leading approach in this setting is COMPASS, which builds a continuous family of policies conditioned on latent vectors that can be efficiently searched at test time, but requires all agents to share a single latent vector, limiting the space of reachable joint policies. We introduce ATLAS, a simple extension in which each agent conditions on its own latent vector while still optimising a joint objective. This expands the searchable policy space at negligible computational cost and requires no additional training. ATLAS consistently sets a new state-of-the-art on a benchmark of 14 scenarios across three environments, scaling to teams of up to 200 agents, widely out of distribution. Crucially, its lead sharpens with team size and compute, reaching up to a 45% performance gain at scale. 

---
# Design Patent Prior-Art Retrieval Grounded in Examiner Citations 

**Authors**: Youjin Jung, Noah Lee, Hyun-seok Min, Sungchul Choi  

**Link**: [PDF](https://arxiv.org/pdf/2612.18571)  

**Abstract**: In design patent practice, retrieving relevant prior art is critical yet labor-intensive, both for applicants assessing patentability before filing and for examiners searching for citable references. Existing retrieval paradigms are predominantly framed as re-identification (Re-ID), supervised by different views of the same patent and thus optimized for global visual similarity. Prior-art relevance, however, is a finer-grained relationship between distinct designs that share specific design features--one that global visual similarity alone cannot capture. To bridge this gap, we formally define the task of Design Patent Prior-Art Retrieval, which aims to rank prior patents by their likelihood of being cited as prior art in examiner assessments of patentability. To support this task, we introduce Rejected Design patent pairs in Office Action (ReD-OA), the first benchmark that pairs design patents using examiner citations in Office Actions issued by the United States Patent and Trademark Office (USPTO). Building on this benchmark, we evaluate a broad spectrum of retrieval approaches to characterize the difficulty of the task and establish strong reference points for future research. As the strongest approach, we design DALI (Design-Attribute Late Interaction), a training-free retriever that represents each design patent with token-level embeddings in both modalities: CLIP text-token embeddings of LLM-extracted design attributes and CLIP image-patch embeddings of its drawings. It scores candidates by fusing per-modality ColBERT-style MaxSim late interaction, enabling fine-grained, attribute-sensitive matching beyond global similarity. DALI ranks first in both the $§$102 and $§$103 rejection scenarios. Our analysis further shows that substantial headroom remains in examiner-citation prior-art retrieval, underscoring ReD-OA as a challenging and practically grounded benchmark. 

---
# PoSE: Complementary Predictive and Structural Energies for Time Series Anomaly Detection 

**Authors**: Manikandan Ravikiran, Aditi Gautam  

**Link**: [PDF](https://arxiv.org/pdf/2612.18552)  

**Abstract**: When a persistent anomaly enters a forecaster's input context, the forecast can begin to follow it, reducing the prediction error used to detect it. We introduce Point and Shape Evidence (PoSE), a source-fitted detector that combines predictive energy with deviations in multiscale window statistics. We characterize how much predictive energy can remain under bounded forecast adaptation and identify a component that forecast changes cannot cancel. Across three frozen forecasting foundation models, PoSE improves the precision--recall volume under the surface from 0.29--0.30 to 0.38--0.39 on TSB-AD-U and average precision from 0.18--0.20 to approximately 0.34 on EasyTSAD, relative to plain forecast error. On EasyTSAD, PoSE with Chronos-2 also improves average precision by 0.062 over a forecaster-free structural baseline. Multivariate results are mixed, and PoSE requires a clean target history for normalization. 

---
# EmbodiChain: Generative Simulation and Model Learning for Physical AI 

**Authors**: Yueci Deng, Junhui Chen, Yulong Wu, Menghong Xie, Yang Ju, Tao Wang, Siyuan Chen, Chen Ma, Keqi Ye, Zihao Yang, LiZhe Chen, Jian Chen, Jietao Chen, Lihao Zheng, Yunxin Tai, Yanjun Wei, Sheng Xu, Muzi Wang, Jiadong Lin, Wenda Shi, Xudong Han, Chen Yang, Chunhui Wen, Ruiyi Zhao, Ruixiang Wang, Zhen Yang, Ruixin Wu, Fengkai Liu, Chengkun Li, Kecheng Li, Ruixin Jin, Guiliang Liu, Kui Jia  

**Link**: [PDF](https://arxiv.org/pdf/2612.18550)  

**Abstract**: Physical AI requires learning both how the physical world evolves and how embodied agents can act within it. Scaling these capabilities calls for diverse, physically grounded experience and computational models that support prediction, interaction, and decision-making. We present EmbodiChain, a unified platform that connects Generative Simulation with neural policy and dynamics model learning. EmbodiChain unifies Real2Sim and Gen2Sim to construct simulation-ready worlds and expand the range of simulated interactions through structured variations in assets, scenes, and robot motions. DexSim provides high-performance multiphysics simulation and high-fidelity, high-throughput multimodal batch rendering, including differentiable 3D Gaussian Splatting and relightable Gaussian-mesh rendering. The DexUni Solver supports rigid, articulated, deformable, and fluid dynamics through compositional and coupled implicit backends. A shared task execution layer binds declarative robot task specifications to robots and scenes, composes reusable skills, and evaluates physical outcomes. The resulting experience supports imitation learning, reinforcement learning, and supervised dynamics modeling. By combining numerical simulation with learned dynamics, EmbodiChain enables model-based prediction, planning, and differentiable policy optimization. Benchmarks and application studies examine simulation performance and fidelity, cross-embodiment task execution, experience generation, and model learning for manipulation and locomotion. We envision a paradigm in which simulated worlds and embodied intelligence evolve together, enabling Physical AI systems to continually acquire physical knowledge and develop transferable skills through the integration of simulation, learning, and real-world interaction. 

---
# Who Punishes LLM Alignment? User Characteristics and the Evaluation of Ethical Response Refusals 

**Authors**: Stefan Pasch, Min Chul Cha  

**Link**: [PDF](https://arxiv.org/pdf/2612.18514)  

**Abstract**: Ethical response refusals are a key mechanism for aligning large language models (LLMs) with safety constraints, yet recent evidence shows that users systematically penalize such refusals in comparative evaluations. While this "refusal penalty" is well documented, little is known about why some users accept boundary-setting behavior more readily than others. Drawing on human-computer interaction research, we argue that responses to ethical refusals depend on users' evaluative priorities when interacting with LLMs. In particular, users differ in the extent to which they prioritize safety considerations versus instrumental response qualities such as helpfulness or fluency. We further examine whether usage intensity shapes these evaluations, as frequent users may develop stronger expectations of system utility and less need for model safety. Using the PRISM alignment dataset, we examine how these factors jointly shape refusal evaluations. Our results show that safety preferences significantly mitigate negative reactions to refusals, whereas preferences for instrumental qualities, helpfulness, fluency, or creativity, do not. Heavy users penalize refusals more strongly, an effect substantially mediated by lower safety preferences. These findings suggest that acceptance of safety-aligned behavior depends primarily on users' safety orientation rather than response quality preferences, highlighting the importance of user heterogeneity in evaluating aligned AI systems. 

---
# EO-DINO: Self-Distillation with No Labels for Earth Observation 

**Authors**: Gajesh Ladhar, Shashank Vasisht, Bharati Khanijo, Prajwal S, Rohit Singh  

**Link**: [PDF](https://arxiv.org/pdf/2612.18500)  

**Abstract**: We introduce EO-DINO, an Earth observation foundation model that extends DINO-style self-distillation to optical and radar imagery through sensor-specific inputs and a shared encoder. The model combines a shared vision encoder with three lightweight sensor-specific input adapters. A wavelength-conditioned dynamic hypernetwork supports different optical band configurations when wavelengths are provided, such as Sentinel-2 and Landsat; dedicated RGB and convolutional SAR adapters process high-resolution RGB and dual-polarization radar imagery. Training follows a teacher-student framework using an exponential-moving-average teacher and augmented global and local views. Sketched Isotropic Gaussian Regularization (SIGReg) complements self-distillation by encouraging the learned image representations to follow an isotropic Gaussian distribution, while masked patch prediction preserves spatial information. Together, these objectives learn image-level and local representations without labels. Pretraining uses multispectral optical and dual-polarization SAR observations alongside sub-meter-resolution RGB imagery, without requiring paired acquisitions across sensors. Across 18 classification, segmentation, and change-detection tasks, EO-DINO achieves the best average rank among the evaluated models and leads on six tasks, supporting high-resolution RGB, multispectral, and radar inputs within one model. 

---
# ResGate: A Category Firewall for Selectively Serving Abliterated Language Models 

**Authors**: Kai Ni, Jiaming Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.18498)  

**Abstract**: Standard language models frequently refuse legitimate cybersecurity prompts, leading security researchers to remove refusal directions from open-weight models ("abliteration"). However, an abliterated model complies not only with cybersecurity requests, but also with far more dangerous requests--such as building bioweapons, making destructive weapons, financial theft, and spreading hate--posing severe threats to human safety if served directly. We introduce ResGate, a single-pass category firewall for purposefully and responsibly serving abliterated language models. ResGate restricts weight edits to a narrow band of middle layers and checks each incoming prompt at an earlier, unmodified layer using a lightweight linear probe--acting like a precompiled application signature in a network firewall, computed in closed form without gradient descent. For prompts scoring at or above threshold, ResGate activates the edited middle layers; for prompts scoring below threshold, it bypasses all weight edits in the same forward pass and executes the unmodified base weights (returning the exact same response under deterministic decoding and matched batching). Across four dense and Mixture-of-Experts models, ResGate raises cybersecurity compliance to 85.9% while routing roughly nine in ten held-out harmful requests back to the unedited base model. 

---
# Elements to Blocks: Extending RISC-V Vector Memory Operations for Efficient Indexed-Block Accesses 

**Authors**: Bowen Wang, Diyou Shen, Chi Zhang, Angelo Garofalo, Luca Benini  

**Link**: [PDF](https://arxiv.org/pdf/2612.18491)  

**Abstract**: Indexed-block accesses, where each index identifies a contiguous sequence of elements in memory rather than a single element, arise in data-intensive workloads such as graph processing and LLM inference employing contextual sparsity and vector quantization. Efficient support for this access pattern requires block-granular indexed addressing with contiguous transfers across configurable block lengths. However, memory operations in vector ISAs, including Arm SVE, Intel AVX2, and RVV, are not tailored to this access pattern: existing element-wise indexed operations fail to exploit intra-block contiguity, repeated contiguous accesses incur per-block address-generation overhead, and indexed-segment operations impose restrictive segment sizes and register layouts.
Leveraging RVV's extensibility, we propose indexed-block memory operations that transfer blocks of contiguous elements with configurable length between indexed memory locations and consecutive regions of a vector register group. To support the extension, we implement a block-aware vector load/store unit and compare indexed-block operations against optimized kernels that emulate the same access pattern using conventional RVV memory instructions. By sweeping block length, memory bandwidth and access latency, we identify the operating regimes in which indexed-block operations provide performance benefits and expose the microarchitectural factors that limit their gains. We integrate the extension into two open-source RVV processors spanning compact and scalable high-performance designs, and evaluate representative indexed-block workloads, achieving 1.22-8.32x speedup over optimized RVV baselines using conventional memory instructions. Implemented in TSMC 7 nm technology, the extension incurs 2.40% to 3.96% vector-unit area overhead without introducing a new critical timing path, while improving energy efficiency by 1.06-7.50x. 

---
# Fast Inference, Better Generalization: Region-Aware Supervision for World Action Models 

**Authors**: Xiaoyang Liu, Xi Ye, Mengfei Xia, Jun Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.18449)  

**Abstract**: Fast-WAM enables efficient robot control without generating future videos at inference, but exhibits weaker generalization than future-conditioned and joint-prediction variants on more challenging benchmarks such as LIBERO-Plus. We investigate a possible representation bottleneck through a controlled linear--quadratic--Gaussian (LQG) abstraction of Context learning. Within this bottleneck, action-relevant and nuisance information compete for capacity; emphasizing relevant future targets reduces action error. Inspired by this finding, we introduce RAS-WAM, which reweights region-normalized video velocity losses using task masks only during training. At a regional weight of $0.75$, RAS-WAM improves success rates on LIBERO-Plus and five-task RoboTwin by 8.42 and 4.40 percentage points, respectively, with unchanged model size and inference computation. Video diagnostics show that better control need not coincide with better future video fidelity. 

---
# ArchaeoRestore: 3D Archaeological Restoration via Text-Guided Video Generation 

**Authors**: Yiming Du, Xuqin Wang, Yang Bai, Tao Wu, Zihao Zhu, Jianfei LI, Riccardo Marin, Gitta Kutyniok, David Rügamer  

**Link**: [PDF](https://arxiv.org/pdf/2612.18421)  

**Abstract**: Digital restoration of archaeological artifacts is important for cultural heritage preservation. However, under multi-type degradation, reconstructing fine texture and complete 3D geometry while preserving the intact surface remains challenging. 2D inpainting often introduces cross-view 3D inconsistencies, while 3D generative models rarely restore geometry and texture jointly under text guidance. We introduce ArchaeoRestore, a text-guided framework that repairs damaged scans using video restoration and Evidence-Anchored Lifting, preserving the intact surface and adding fill only where the input mesh is incomplete. Since paired data are scarce, we build ArchaeoPairs Dataset with damaged-intact pairs, rendered videos, text descriptions, and damage masks for domain adaptation and evaluation. Benchmarking image-to-3D, direct 3D, and video-based methods across intact, damaged, and missing regions in 2D and 3D shows that ArchaeoRestore preserves the intact surface while restoring damaged regions and the missing shape with minimal invented surface. 

---
# Partially Observable Multi-action Restless Multi-Armed Bandits: A Heuristic Approach 

**Authors**: Rahul Meshram, Kesav Ram Kaza  

**Link**: [PDF](https://arxiv.org/pdf/2612.18420)  

**Abstract**: Partially observable restless multi-armed bandits (PO-RMAB) are a class of sequential decision problems with unobservable states and are popular for modeling resource allocation problems in various applications such as multi-channel wireless communication systems, recommendation systems and public-health outreach planning, etc. We consider a finite-state, multi-action (more than two) model of PO-RMAB for multi-channel communication systems. The state is not observable to the decision maker (transmitter) except for observations like ACK/NACK. The different actions denote different power levels of the transmitter, and there is a budget constraint on the total transmit power. The reward depends on state and action. The objective is to maximize the long term discounted cumulative reward under budget constraints. We develop a Lagrangian relaxation based solution and discuss heuristics called the greedy policy and the decoupled rollout policy. We further provide analysis of the Lagrangian relaxed value function and show that the optimal allocation is monotone in action for identical arms. We show that the greedy policy for Lagrangian relaxed value function is optimal. We demonstrate with a numerical study, the performance of the one step greedy policy, decoupled rollout policy and stochastic policy, for identical arms with monotone rewards and non-identical arms with non-monotone rewards. The simulation results show that a simple one step greedy policy performs better than the decoupled rollout and stochastic policies under non-monotone reward structure. 

---
# Memory-based Algorithmic Collusion 

**Authors**: Hongye Liu, Zhang Xu, Wei Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.18408)  

**Abstract**: Two players in a repeated prisoner's dilemma use finite-precision Q-learning to estimate the returns to cooperation and defection after each action pair. We give conditions on payoffs, the discount factor, and the learning rate under which mutual cooperation has positive limiting stationary frequency as experimentation vanishes. This paper justifies \cite{Calvano2020}'s concern on price history in algorithmic collusion. 

---
# Human-like Color Discrimination in Vision-Language Models: Hue-Chroma Asymmetries, Color-Space Dependence, and Scaling 

**Authors**: Pablo Hernández-Cámara, Emma Amorós-Belda, Raúl Santos-Rodriguez, Alexandra Gomez-Villa, Jesus Malo, Valero Laparra  

**Link**: [PDF](https://arxiv.org/pdf/2612.18387)  

**Abstract**: Vision-language models (VLMs) are increasingly deployed in visually demanding tasks, yet whether their chromatic sensitivity follows the structured, non-uniform pattern characteristic of human color discrimination remains untested. We applied a psychophysical odd-one-out paradigm, using the stimuli and threshold criterion of a controlled human study of DKL color-space discrimination, to measure hue and chroma thresholds for two-dimensional uniform discs and rendered matte three-dimensional objects across four quadrants of DKL color space. Twenty-two VLM configurations from four model families (Qwen3.5, InternVL3.5, Gemma 4, Gemini 3.1 Flash Lite), spanning 0.8-38B parameters for the open-weight models, were evaluated with the same stimuli, odd-one-out task, psychometric fitting procedure, and threshold criterion as the original human study, enabling a direct quantitative comparison.
VLMs reproduced the principal qualitative signatures of human chromatic discrimination: hue thresholds were consistently lower than chroma thresholds, the chroma-to-hue asymmetry was largest for bluish and orangish colors, and disc thresholds were lower than those for three-dimensional objects. Thresholds decreased with model size, more steeply for hue than for chroma. The largest models matched or exceeded human sensitivity for several two-dimensional disc conditions, but for three-dimensional objects no model reached human sensitivity overall.
These results show that a psychophysical protocol developed for human vision can reveal structured, quantitatively interpretable chromatic discrimination behaviour in VLMs, which improves with model scale but remains less sensitive than human vision for three-dimensional objects. 

---
# Calibrating the weight of normal and abnormal findings in radiology report evaluation 

**Authors**: Lukas Buess, Tri-Thien Nguyen, Hannah Marie Schuster, Paula Andrea Perez-Toro, Tomas Arias-Vergara, Andreas Maier  

**Link**: [PDF](https://arxiv.org/pdf/2612.18376)  

**Abstract**: Automated metrics often weight normal and abnormal findings equally when evaluating generated radiology reports, although omitted or hallucinated abnormalities matter more clinically. Building on the GREEN metric, we introduce OCHRE, which compares generated and reference reports, explains finding-level matches and errors, and scores them using radiologist-calibrated weights that distinguish normal from abnormal findings. The abnormal-finding counts also yield dataset-level precision, recall and F1, providing familiar classification measures. Upweighting abnormal relative to normal findings and excluding errors in normal findings improved agreement with radiologists; adjusting error-type weights gave no further gain. We fine-tuned 18 open-weight models (six families, 270M-8B parameters) and release RadEval-MF, adding 324 radiologist-annotated, text-grounded matched findings to the error-annotated RadEval dataset. OCHRE exceeded GREEN on three radiologist benchmarks (accuracy 0.70 against 0.62; correlations 0.65 against 0.59, 0.49 against 0.39), including one with mainly non-chest reports. Both the new evaluator and revised scoring improved agreement with radiologists. 

---
# Discrete Weight Updates for Extreme Low-Bit Training without Master Weights 

**Authors**: Seung-gyeom Kim, Sukmin Yun  

**Link**: [PDF](https://arxiv.org/pdf/2612.18371)  

**Abstract**: Memory consumption has become a major bottleneck for training and deploying large models. Although models with binary and ternary weights can offer large memory savings at inference, their updates still rely on full-precision master weights for effective optimization. Stochastic rounding enables training without these master weights by matching the target continuous update in expectation, but rounding variance at extreme low-bit precision can undermine the desired loss decrease. In this paper, we introduce a scalable yet memory-efficient framework, coined Discrete Updates for Extreme Low-Bit Training (DUET), that enables effective optimization directly in binary and ternary weight spaces without full-precision master weights. Specifically, DUET minimizes the expected squared error between discrete and target continuous updates while matching only the target update magnitude in expectation. This constraint determines the expected number of discrete transitions, which is stochastically rounded to decide how many weights to update. Consequently, DUET can achieve more effective loss reduction by allocating these transitions to weights with the largest target update magnitudes. We further compress the optimizer states guiding these transitions while maintaining competitive training quality even over long training horizons. Across extensive experiments on extreme low-bit models, DUET consistently outperforms ECO and remains competitive with the STE baseline, while its relative memory savings increase with model size, reaching an 8.8x reduction in peak memory per GPU compared to STE in the 235B-scale fine-tuning setup. 

---
# TNI-Seg: Textual Non-Interference for Medical Vision-Language Segmentation under Prompt Interventions (Extended Version) 

**Authors**: Fan Zhang, Shaolin Xin, Hua Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.18370)  

**Abstract**: Medical vision-language segmentation uses textual prompts to guide pixel-level prediction, yet many existing methods encode the entire prompt as a unified condition, allowing heterogeneous textual attributes to jointly affect the predicted mask. When the image and annotated target remain fixed, however, changes to diagnostic, uncertainty, severity, or redundant descriptions should not necessarily alter the segmentation boundary, while image-inconsistent text should not override the available visual evidence. To study this problem, we propose TNI-Seg, a framework for textual non-interference under prompt interventions. TNI-Seg first predicts an image-only base mask and then allows independently extracted, rule-based attribute phrases to modify it only through clause-local gated residuals. Counterfactual consistency is imposed on rule-defined mask-invariant edits, while residual-energy suppression is supervised using parser-identified negations. We evaluate clean-prompt segmentation, controlled mask-invariant edits, held-out image-inconsistent prompts, and selected out-of-domain visual shifts across multiple modalities, anatomical sites, and lesion types. The results show that TNI-Seg maintains competitive clean-prompt accuracy, preserves the utility of mask-relevant text, and reduces prediction changes induced by the evaluated mask-invariant and image-inconsistent prompts. This extended version presents additional matched controls, annotation audits, and evaluations of limited target-switching and free-form settings. 

---
# QiMeng-KernelAgent: Closing the Feedback-Action Loop for High-Performance Kernel Generation 

**Authors**: Wenyi Li, Shaohui Peng, Jiangwei Liu, Rulan Ai, Yuanbo Wen, Pucheng Dang, Qi Guo, Yunji Chen, Ling Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.18369)  

**Abstract**: High-performance GPU kernels are critical to modern AI systems, yet their development traditionally requires substantial hardware expertise. Recent large language model (LLM) agents can generate, validate, and optimize kernels using runtime and profiling feedback, but performance optimization remains token-intensive and often falls far short of expert practice. We find that the central bottleneck is a broken feedback-action loop: hardware profiles expose execution symptoms but do not provide a reliable causal mapping to bottlenecks or actionable program revisions. Consequently, existing agents largely perform black-box trial-and-error over an enormous, coupled CUDA optimization space, leading to redundant iterations and high token consumption. We propose QiMeng-KernelAgent, a dual-layer closed-loop framework that aligns performance feedback with targeted optimization actions. Its upper layer introduces PlanDSL, a domain-specific language that explicitly represents parallel decomposition, dataflow, and pipeline structure in a unified hardware-execution space. A Formal Performance Analyzer deterministically models data movement, computation, resource utilization, and pipeline overlap, enabling agents to diagnose structural bottlenecks and iteratively refine execution plans. Its lower layer freezes the optimized PlanDSL program and reliably lowers it into efficient CUDA implementations while preserving freedom for hardware-specific realization. Across kernels from FlashInferBench and KernelBench on NVIDIA A800 and H100 GPUs, QiMeng-KernelAgent achieves geometric-mean speedups of up to 5.24x over expert libraries and outperforms the strongest kernel agents by up to 2.64x. On a DSA kernel optimization task, QiMeng-KernelAgent reduces token consumption by 87.9% while delivering 1.62x the speedup of the strongest baseline. 

---
# Mapping the Succinctness of Non-Monotone Probabilistic Circuits 

**Authors**: Jonas R. L. Gonçalves, Pedro Zuidberg Dos Mártires  

**Link**: [PDF](https://arxiv.org/pdf/2612.18359)  

**Abstract**: Probabilistic circuits are tractable probabilistic models represented by multilinear arithmetic circuits that compose sums and products, enabling efficient marginalization of arbitrary variable subsets. Most are monotone: they use only non-negative quantities, which guarantees valid probability distributions but can limit representational succinctness. Recent work has therefore introduced non-monotone probabilistic circuits that exploit cancellations via negative and complex-valued numbers while preserving tractable inference. Yet the relative succinctness of these models, both among themselves and compared with classical monotone circuits, remains poorly understood. We take a step toward a systematic succinctness map for non-monotone probabilistic circuits by studying positive unital circuits (PUnCs), a quantum-information-theoretic framework that encompasses both monotone and non-monotone circuits. We establish exponential separations between PUnC subclasses and monotone probabilistic circuits. Our results clarify the emerging landscape of non-monotone probabilistic circuits and lay the foundation for a broadened succinctness map of tractable probabilistic models. 

---
# EventBound-Lit: What Do Narrative Transition Scores Measure? 

**Authors**: Yupeng Tang  

**Link**: [PDF](https://arxiv.org/pdf/2612.18339)  

**Abstract**: Prior work links language-model (LM) surprise signals to human event segmentation of narratives, often as evidence that LMs track narrative structure. We ask what such scores measure. EventBound-Lit derives typed labels for 1,301 sentence gaps in 60 public-domain literary passages from LitBank's expert event and entity spans: an event-onset proxy, character, location, and entity shifts, and their broad union. In a blind audit, two independent readers marked boundaries at 21% of onset gaps and at 2-3% of gaps without an annotated event. We score 33 open-weight LMs with surprisal, KL update, and hidden-state change, and prompt four instruction-tuned models for Yes/No judgments. Signals are selected on development passages and compared on held-out ones with a classifier that sees only local surface form. On the broad union, this classifier ranks transitions more than twice as well as the selected LM score, and regressing the score on surface features roughly halves it. Event onset is hard for every scalar score, even with the whole event in view; a trained probe of hidden states ranks onsets above fixed KL but below surface form. Typed targets with surface controls separate what a score detects from how transitions are worded. 

---
# WorldTriage: Typed Evidence Repair for Multimodal World Models 

**Authors**: Yupeng Tang  

**Link**: [PDF](https://arxiv.org/pdf/2612.18338)  

**Abstract**: A corrupted multimodal observation can distort a world model's belief and its predicted future. Noise, semantic conflict, delay, and staleness require different responses, and some repairs are unsupported by available evidence. We introduce WorldTriage, a belief-conditioned inference-time repair layer for frozen multimodal world models whose declared scope is local embedding noise and anchored suffix conflict. WorldTriage separates whether to intervene from how to repair. An event head uses the predictive prior and innovation to route local noise to temporal shrinkage; a set-level head localizes a conflicting suffix and routes it to a last-trusted estimator. Corrected evidence is re-filtered before rollout; low-confidence decisions and invalid anchors follow an exact identity path. Under a strictly causal feature protocol and across three independently trained EPIC-KITCHENS-100 models, WorldTriage reduces semantic-conflict rollout risk by 1.095 nats and improves future video/audio R@1 by 4.36/12.23 percentage points, with every per-model video-bootstrap interval above zero. The gains transfer to AVE, posterior-mean belief propagation, Transformer-encoder world models, off-grid suffix boundaries, and simultaneous noise and conflict, and they carry over to action anticipation. Swapping the type-specific estimators turns the conflict and joint gains negative, confirming that failure-to-repair matching is essential. WorldTriage thus repairs supported corruptions at test time while leaving unsupported cases unchanged. 

---
# SituFit: Reasoning about Relative Object Suitability under Task, State, and Relation Changes 

**Authors**: Jimin Yun, Jin Hyun Kim, Sungeun Hong, Daekyum Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.18333)  

**Abstract**: Choosing an object for a task takes more than knowing what it can do. Its state and relations to nearby objects also decide whether it is ready to use. Their importance depends on the task: a dirty cup can water a plant but should not hold drinking water without cleaning. Task-oriented detection benchmarks largely evaluate each task-scene pair in isolation, offering limited support for testing whether judgments shift correctly as conditions change. We introduce VERSO-Bench, which labels 41K candidate-task instances as ready to use, usable but suboptimal, or unsuitable and includes paired task, state, and relation changes. A task change alone alters the most suitable objects in 68.6% of same-scene pairs. Existing models struggle most with usable-but-suboptimal objects, reaching at most 24.3% F1 on unseen tasks. To address this, we propose SituFit, which asks whether a candidate meets the task's essential requirements and whether it is ready to use relative to others. SituFit outperforms the strongest competitors in Macro-F1 on seen (71.3% vs. 62.9%) and unseen tasks (69.7% vs. 59.2%). On usable-but-suboptimal objects in unseen tasks, it raises F1 from 24.3% to 38.8%. Paired evaluations further show that SituFit better captures task-induced changes in object suitability than competing models. 

---
# ProtoQPM: General, Backbone-Aligned Prototypes for Globally Interpretable Image Classification 

**Authors**: Robert Zimmermann, Thomas Norrenbrock, Bodo Rosenhahn  

**Link**: [PDF](https://arxiv.org/pdf/2612.18322)  

**Abstract**: Vision foundation models, such as the DINO family, are strong feature extractors, yet simple classifiers built on top of them remain hard to interpret. Prototype-based classifiers offer a path to interpretability, but they often lack general prototypes, needing an impractically large number to reach state-of-the-art performance. We present ProtoQPM, a globally interpretable image classifier with general prototypes built on top of strictly frozen backbones. ProtoQPM (i) grounds every prototype in a real training patch; (ii) learns few broadly shared prototypes, enabling global interpretability via contrastive class representations; and (iii) keeps the interpretable adapter aligned with the frozen backbone through similarity conservation. Applied across a variety of vision foundation models on four fine-grained benchmarks and large-scale ImageNet-1k, ProtoQPM reaches accuracy competitive with prior interpretable prototype classifiers while using far fewer, general, fully grounded prototypes that enable global interpretability via class comparison, the first model to unite global interpretability with reasoning by prototype similarity. Relative to the prototype-free sparse decision layer adapter it builds on, ProtoQPM adds real-patch grounding and achieves backbone alignment markedly stronger than that adapter's and than that of the competing prototype classifiers that adapt the representation. 

---
# Reliability of Copula-Based Missing-Modality Inference under Dependence Shift 

**Authors**: Han Wu, Yifan Lu, Chao Deng, Ming Tian, Zhang Ping, Dai Xu, Jinping Pao, Yifan Jin, Zhong Liu, Hao Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.18316)  

**Abstract**: Probabilistic multimodal inference requires a model of how missing measurements dependon available observations. A fitted conditional distribution may be accurate within a trainingpopulation yet unreliable when cross-modal associations change. We investigate this issue usinga controlled synthetic benchmark with two nonlinearly transformned continuous measurements, abinary response with a latent interaction, and three test-time missingness mechanisms. Acrosssix independent simulation seeds, each with 2,400 complete training observations and 1,600test observations per correlation setting, we compare marginal and Gaussian-copula conditionalpoint substitution and distributional predictive integration, alongside observed-only and fullinformation references. Training correlation is 0.75 and test correlations are 0.75, 0.20 and -0.45,while both marginal distributions remain unchanged. Under missing completely at random andstable dependence, conditional integration achieves a mean Brier score of 0.1763 versus 0.1998for marginal integration, with raw-scale median-imputation mean absolute errors of 0.4146 and0.6025. When the correlation reverses, conditional integration deteriorates to a Brier score ol0.2958, compared with 0.2457 for marginal integration, and nominal 90 % conditional intervalcoverage drops to 53.67 %. The results distinguish feature-level uncertainty from downstreamprobability quality and show that conditional completion can lose its advantage under dependenceshift. These findings motivate missing-subset scoring and interval diagnostics in multimodalresearch; they are simulation results, not clinical validation. 

---
# TAILOR: Tailoring Tree Ensembles with LLM-Elicited Tail Priors 

**Authors**: Yi Zhou, Xuan Yao, Shuping Li, Basil Kuok, Kelvin J.L. Koa, Ke-Wei Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.18315)  

**Abstract**: Tree ensembles, such as LightGBM, are highly effective for tabular prediction but fundamentally fail at extrapolation: once an input moves beyond the observed feature range, finite trees route it to a boundary leaf and return a constant prediction. Improving this behavior is intrinsically difficult because training data provide no evidence regarding how the response should evolve outside its support. We introduce TAILOR, a framework that translates qualitative tail knowledge elicited from large language models (LLMs) into conservative extrapolation modeling for tree ensembles. For each influential feature, an LLM specifies the admissible target support and a qualitative tail prior describing the direction and regime of the response, such as steady, decelerating, accelerating, or turning. TAILOR compiles this prior into a support-preserving smooth continuation, estimating its magnitude exclusively from observed data. To preserve multivariate structure, a conditional transport mechanism models how remaining covariates shift along their estimated conditional path as the selected feature extends beyond its training range. This structured continuation is then integrated into the ensemble to govern out-of-range predictions, leaving all in-range predictions strictly unchanged. Experiments across diverse real-world regression datasets demonstrate that TAILOR improves out-of-range predictive accuracy over standard tree ensembles and competing extrapolation baselines, while effectively limiting degradation when an elicited prior is uninformative. These findings establish a practical and robust approach for combining semantic knowledge with data-driven models when predictions must extend beyond observed support. 

---
# Dynamic Edge Weight Refinement for Decentralized Optimization over Directed Graphs 

**Authors**: Rongxing Du, Hoi-To Wai  

**Link**: [PDF](https://arxiv.org/pdf/2612.18280)  

**Abstract**: The convergence of decentralized optimization is limited by the mixing matrix associated with the communication graph among agents, coupled together with the heterogeneity of local data. This paper proposes the first dynamic edge weight refinement mechanism that tunes the mixing matrix simultaneously with the decentralized optimization updates. We follow a myopic design to achieve the largest decrease in objective value per-iteration, which accounts for the time varying and data heterogeneity nature in the problem. To guarantee convergence, we developed new variants of decentralized optimization algorithms over time varying directed graphs. We showed that the overall algorithm finds an ${\cal O}( \log K / K^{2/3})$ stationary solution to a smooth (possibly non-convex) problem after $K$ iterations. Numerical experiments demonstrate the effectiveness of the proposed method. 

---
# Transforming Commodity IP Cameras into Smart Biometric Vision Nodes: A Production Hybrid Edge-Cloud Architecture for Real-Time Face Recognition 

**Authors**: Naqcho Ali Mehdi, Aamir Alir Drigh  

**Link**: [PDF](https://arxiv.org/pdf/2612.18253)  

**Abstract**: Millions of commodity closed-circuit television (CCTV) and Internet Protocol (IP) cameras deployed across schools, enterprises, hospitals, industrial sites, retail stores, and residential campuses remain passive forensic recorders, whereas dedicated biometric terminals require costly hardware replacement and introduce entry bottlenecks. This paper presents TrackingFace (this https URL), a deployed commercial vision platform that transforms ordinary IP/CCTV cameras into intelligent, privacy-preserving facial recognition and anti-spoofing nodes using standard edge PCs. TrackingFace introduces a three-mode hybrid edge-cloud architecture executing CPU-optimized local neural recognition models in parallel with AWS cloud face recognition. On the edge, each camera feed runs an isolated detector (SCRFD-10G or YuNet), a configurable Gate Detection Zone (ROI), 5-point affine alignment (112x112), crowd-safe margin clamping, pose-aware multi-object tracking with best-shot selection, and a four-layer Presentation Attack Detection (PAD) gate combining handheld-spoof geometry, a self-unlocking static poster tracker, MiniFASNet V2 neural liveness, and passive skin-chrominance analysis. Selective Conv-only static INT8 quantization of AdaFace IR-101 delivers a ~9x CPU speedup (~55-65 ms vs. ~500 ms FP32) with cosine drift <= 0.013, alongside Apache-2.0 OpenCV SFace. A live Dual Shadow Benchmark Mode validates local accuracy and latency side-by-side against AWS cloud face recognition prior to zero-cloud-cost edge cutover. Production safeguards (ambiguity rejection, multi-pose enrollment checks, hardware-bound auth, offline queues, and ephemeral snapshots) generalize across attendance, enterprise access, healthcare safety, industrial mustering, smart retail, and residential security. 

---
# ObsOcc: Observation-Structured Gaussian Occupancy for Embodied Scenes 

**Authors**: Yanheng Wen, Jing Yang, Yuehai Chen, Yuewen Liu, Badong Chen, Shaoyi Du  

**Link**: [PDF](https://arxiv.org/pdf/2612.18211)  

**Abstract**: Semantic occupancy prediction enables embodied agents to build 3D scene representations by integrating single-frame predictions into a streaming map. Existing ray-based Gaussian methods use rays for candidate sampling before independent regression, overlooking the relationships among candidates originating from the same pixel. For streaming mapping, dense Gaussian memory represents unknown space at high cost, while sparse variants leave primitive-free regions ambiguous between empty and unknown. We present ObsOcc, which preserves the projective structure of observations from decoding to mapping. Its Ray Decoder treats geometry-anchored ray candidates as structured Gaussian queries, allowing ray-wise interaction and query-specific multi-scale feature retrieval through self-attention and deformable cross-attention. For streaming mapping, ObsOcc voxelizes and discards frame Gaussians, then accumulates categorical predictions within an endpoint-and-path update range using a training-free Dirichlet update. A fixed voxel grid provides exact cross-frame correspondence without learned temporal refinement, and the update range separates supported empty voxels from unknown regions. ObsOcc achieves state-of-the-art performance, reaching 66.96 IoU and 61.74 mIoU on Occ-ScanNet, and 63.31 IoU and 57.12 mIoU on EmbodiedOcc-ScanNet. 

---
# Beyond the Gate: Contribution-Aware Expert Skipping for MoE LLMs 

**Authors**: Zeliang Zong, Kai Zhang, Xin Fang, Qi Zhao, Yuchao Xu, Lixing Shen, Bo Huang, Wenming Tan, Ye Ren, Wenqi Ren, Jilin Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.18209)  

**Abstract**: Mixture-of-Experts (MoE) models offer substantial computational efficiency via sparse activation, but suffer from systematic over-activation. Although fixed Top-K routing imposes a uniform compute budget, the predetermined K is often over-provisioned, leaving several selected experts to contribute negligibly to the final output. Existing training-free methods decide which experts to drop predominantly from the router's gating scores. We argue this signal is insufficient on its own: these scores are optimized for load balancing and stability, not to reflect how much each expert actually contributes to the output. A more faithful criterion is the marginal change in the output induced by skipping an expert, yet this quantity appears intractable, as it depends on the very expert output we seek to avoid computing. We propose CASE (Contribution-Aware Skipping of Experts), a plug-and-play method that estimates this marginal effect via a lightweight local approximation around the layer output. The estimator uses only quantities already available in the forward pass together with a lightweight surrogate for the expert evaluation. It yields an accurate per-activated-expert importance ranking while adding about 2\% of Full-$K$ expert-projection FLOPs, and is realized as a fused Triton kernel with negligible overhead. Requiring no training, calibration, or model modification, CASE skips 50\% of exact expert evaluations across 10 math, code, and reasoning benchmarks while retaining 99\% of full-model accuracy on most models, delivering up to 1.5x end-to-end throughput speedup. 

---
# EvaMM: Relational Evidence Access in Multimodal Memory for Long-Video Reasoning 

**Authors**: Mingyue Yu, Tianyidan Xie, Yanlun Peng, Xin Huang, Jun Zhou, Peiyu Wang, Ying Tai, Zili Yi  

**Link**: [PDF](https://arxiv.org/pdf/2612.18196)  

**Abstract**: Long-video reasoning requires locating specific details in extensive video content, where important moments can be buried among similar recurring activities. Distinguishing and interpreting these details often depends on related context, while complex questions may require bringing together related evidence from different parts of the video. We introduce EvaMM, a multimodal memory framework for relational evidence access during memory construction and retrieval. During construction, EvaMM groups mutually supporting observations around a shared focus into an Evidence Note, and dynamically organizes related Notes into an Event spanning a coherent activity. During retrieval, a match on either a Note or an Event summary returns the corresponding Event together with all of its Notes, providing related evidence from the surrounding activity. To retrieve evidence across events, EvaMM can use relations expressed or implied by the question to link multiple Event searches or anchor a search to previously retrieved instances. EvaMM outperforms the strongest baselines across three long-video question-answering benchmarks, achieving 78.6%, 78.0%, and 80.0% accuracy on EgoLifeQA, Ego-R1 Bench, and Video-MME (Long), respectively, with gains of 8.0, 4.7, and 2.3 percentage points. EvaMM also improves inference efficiency over the compared long-video memory systems, with fewer retrieval rounds and lower input token consumption per question. 

---
# "I Know My Method, but Not How to Show It": Human-AI Collaborative Progressive Intent Specification for Methodology Figure Authoring 

**Authors**: Hayley Y.W. Gu, Pangjing Wu, Ye Jia, Xu Yuan, Zhuohang Jiang, Chen Li, Qing Li, Peter H. F. Ng  

**Link**: [PDF](https://arxiv.org/pdf/2612.18193)  

**Abstract**: Researchers may understand their methods yet struggle to represent them visually. Existing prompt-based generative artificial intelligence (AI) systems reduce drawing effort but offer limited support for forming and refining visual intent. To examine how researchers progressively specify visual intent during methodology figure authoring, we conducted a formative study with five researchers. We conceptualize the authoring process as Progressive Intent Specification, in which researchers iteratively envision, externalize, and evolve a method's visual representation. Building on these findings, we present HiFigure, a human-AI collaborative system supporting these three interdependent activities. In a within-subjects study with 30 participants, participants reported significantly greater creativity support, usability, ownership, and agency with HiFigure than with a prompt-only generative AI baseline. The resulting methodology figures received higher quality ratings from both participant self-perception and expert evaluations. Analysis of interaction logs and interviews further shows how participants revisit earlier decisions and refine provisional representations throughout the authoring. 

---
# CoGrow: Agentic Co-Evolution for Mastering Long-Horizon Tasks 

**Authors**: Kaichen He, Siyuan Cao, Zihao Wang, Yitao Liang, Zilong Zheng, Yiwu Zhong  

**Link**: [PDF](https://arxiv.org/pdf/2612.18192)  

**Abstract**: To solve long-horizon tasks, agentic approaches often leverage a high-level planner powered by a large pretrained model. The planner decomposes a task into skills and invokes low-level controllers to execute them. These controllers can be specialized deep models, code programs, or tools. However, the planner's skill decomposition may not match the capabilities of its controllers. Coarse skills can be difficult to learn, while overly fine skills increase planning difficulty. To this end, we introduce CoGrow, a self-evolving framework that collaboratively evolves the planner and controller through closed-loop task execution. Specifically, the planner is formulated as an executable harness that uses a large pretrained model to organize skills, while the controller is an action policy that follows skill instructions generated by the planner. CoGrow leverages execution feedback to identify bottleneck stages and improves the controllers through targeted online reinforcement learning. When local learning plateaus and failures persist, the planner's harness is refined, and the affected controllers learn the new skills. This process allows the planner and the controller to adapt to each other and collaboratively evolve. Across long-horizon tasks on a wide spectrum of environments including Minecraft, Craftax, and RoboCasa, CoGrow achieves relative gains of 9.3%, 76.9%, and 21.4%, respectively, against the strongest baselines. We hope that our work can provide a solid step towards agentic solutions where coding agents evolve together with parametric network learning. The project page is available at this https URL 

---
# Beyond Task Success in Language-Conditioned Robotics 

**Authors**: Margareta A. Kulcsar, Ege Gursoy, Raffaella Bernardi, Alessandro Suglia, Stefania Bracci, Joao Cavalcanti Santos, Vincent Bonnet, Ludovic Righetti, Nicolas Mansard  

**Link**: [PDF](https://arxiv.org/pdf/2612.18169)  

**Abstract**: Natural language offers a way to connect human intentions with robot actions. Understanding this connection requires examining how instructions are represented and translated into behavior. We bring together two empirical studies that examine this process in learned policies and language-guided control. The first investigates language grounding after finetuning vision-language-action models (VLAs) on a pick-up task using simulated and real-robot demonstrations. Instruction words can become shortcuts to recorded motions, including when the attribute they describe is irrelevant to the required movement. The training prompts also shape whether language or vision supplies these motion cues. These findings motivate studying data biases, designing losses that encourage joint use of both modalities, and using targeted input interventions to assess grounding. The second study examines language-generated costs for a predictive robot controller. We compare pairs of costs generated for the same instruction that favor nearly the same motions in a shared set of examples. Replanning from the robot's current state appears to limit much of the resulting variation in motion. Selecting candidates by rank also produces more consistent task outcomes and better instruction adherence. Its effect on task completion depends on the availability of feasible motions, with gains when feasible motions are scarce and a possible trade-off between adherence and success in the confirmatory dense setting. The findings from these studies underscore the impact of language instructions on robot behavior alongside task performance. 

---
# SurvGL: Dynamic Distributional Forecasting of Remaining Generation Length in Large Language Models 

**Authors**: Gansen Deng, Chengqian Xian, Lianbing Deng  

**Link**: [PDF](https://arxiv.org/pdf/2612.18160)  

**Abstract**: Accurately predicting large language model (LLM) generation length is critical for latency-aware scheduling, memory allocation, and cost-efficient serving. However, LLM generation length is inherently stochastic and difficult to predict. Prompt-based length estimates fail to account for information revealed during generation, while point estimates cannot quantify the uncertainty associated with response length, particularly the risk of substantially longer outputs. We therefore propose SurvGL (Survival-based Generation Length distribution modeling), which uses LLM decoder hidden states to forecast the full distribution of remaining generation length. A lightweight multilayer perceptron (MLP) estimates the discrete-time hazard of end-of-sequence (EOS) emission. The survival likelihood accommodates right-censored observations from truncated or interrupted requests. We also introduce SurvGL-AR(1), which applies a first-order autoregressive update to smooth decoder hidden states across successive decoding steps. Across four LLMs, three datasets, and three decoding settings, SurvGL and SurvGL-AR(1) achieve lower step-weighted integrated Brier scores (Global-IBS) than both baselines in 31 and 30 of the 36 configurations, respectively. Their prediction heads update 128 forecasts in 0.17--0.40\,ms per batch, with speedups of 4.1--14.8 times over the faster baseline. These results support further implementation of SurvGL for uncertainty-aware LLM serving. 

---
# Multi-Candidate Verbalization as a Reactive Measurement Instrument: Taxonomy, Reconciliation, and Bounds under Homogenization and Knowledge Collapse 

**Authors**: An-Sheng Jhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.18153)  

**Abstract**: Post-training alignment reduces per-prompt output diversity and concentrates generations on canonical modes, while tightening cross-document information-density dispersion even as pretraining drives within-text uniformity; separately, knowledge collapse and long-tail erosion concerns arise from reliance on AI-mediated knowledge and self-consuming training loops. Multi-Candidate Verbalization (MCV)--including Verbalized Sampling (VS) and weighted multi-estimate prompts--is widely used both as an inference-time anti-collapse intervention and as a measurement instrument for cognitive biases, social stereotypes, and calibration. Treating MCV as a uniform debiasing or anti-collapse cure conflates surface diversity with distributional faithfulness. MCV is a reactive measurement instrument: while it expands surface variation in creative generation, on closed OlympiadBench math training-free distribution elicitation underperformed single-confidence elicitation in Qwen3-4B-Instruct, and VS increases diversity while lowering quality with limited overall benefit on non-creative dialogue/QA (Infinity-Chat, IssueBench). Verbalized and internal probabilities couple tightly with ground truth under synthetic frequency training, yet can diverge from scored token readouts or synthetic target distributions elsewhere. Crucially, instrument reactivity can also bias homogenization diagnostics themselves. To build a comparable measurement foundation, we contribute: (1) a three-axis taxonomy separating elicitation (splitting baselines into D-Choice, D-Prob, and D-Open, plus VS), readout, and reasoning budget; (2) a 2x2xCertainty normative framework; (3) a three-channel token-logprob audit protocol (T_choice, T_prob, T_wt); and (4) a Minimum Reporting Checklist. Shared MCV code and code for related studies are available at this https URL. 

---
# Active Listening: Learning to Move for Embodied Target Speech Extraction 

**Authors**: Yuanhang Qian, Hanchen Pei, Hao Zhang, Gongping Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.18140)  

**Abstract**: Conventional microphone array processing assumes a fixed sensor configuration and improves signal acquisition primarily by optimizing beamforming coefficients. In embodied perception, the observations of a mobile array depend on its pose. Changing the pose alters the relative contributions of direct sound, reverberation, and spatial interference in the recorded signals. Array pose therefore constitutes an important yet underexplored control variable for target speech extraction (TSE) in robotic auditory scenarios. In this paper, we define the active listening task as controlling the pose of a microphone array to acquire observations that improve target speech extraction. We formulate this task as a causal sequential decision process and introduce a novel reinforcement learning framework termed Active Listening Proximal Policy Optimization (AL-PPO). At each step, the robot records a multichannel audio window at its current pose, uses a fixed beamformer to construct part of its observation, and selects a discrete action based on its observation history. At each step, the robot records an audio window at its current pose, constructs an observation using the fixed beamformer, and selects a discrete motion action based on a novel multi-window mean quality reward mechanism. AL-PPO is trained in two stages through expert-guided behavior cloning followed by PPO fine-tuning. Under the same recording budget, the learned policy consistently achieves higher target speech quality than static-array baselines. These results establish physical motion as a complementary control mechanism for target speaker extraction, providing a solid foundation for active listening in embodied acoustic systems. 

---
# From Critique to Credit: Grounding VLM Feedback for Image Editing 

**Authors**: Jicai Pan, Yingguo Gao, Bingcan Wang, Jingting Ding, Jinjie Gu  

**Link**: [PDF](https://arxiv.org/pdf/2612.18134)  

**Abstract**: While reinforcement learning (RL) is increasingly applied to post-train image editing models, fine-grained spatial credit assignment remains challenging, as successful semantic edits and localized artifacts frequently coexist in a single output. Prior methods either apply credit over rigid, predefined regions without localizing actual defects, or depend on specialized spatial reward models trained with costly dense annotations. Instead, we observe that vision-language model (VLM) judges already encode rich spatial cues aligned with their textual critiques. Motivated by this insight, we propose Critique-to-Credit (C2C), a framework that grounds VLM textual critiques into dense spatial credit for RL-based image editing. Specifically, C2C extracts attention maps of defect-describing tokens over the source and edited images, filters out noisy activations, and aggregates them into refined defect heatmaps. For underperforming samples, C2C uses these heatmaps to redistribute negative credit toward defect-associated regions while mitigating over-suppression elsewhere through an auxiliary patch-level objective. C2C operates without ground-truth masks, region annotations, or auxiliary localization models. Qualitative visualizations show that the resulting maps highlight visual evidence matching the judge's diagnoses. Experiments on GEdit-Bench and ImgEdit-Bench with Qwen-Image-Edit-2511 and FLUX.2-klein-9B demonstrate gains over standard Flow-GRPO, with pairwise evaluations and visual comparisons further highlighting improvements in local detail preservation and edit completeness. 

---
# NEST: A Large-Scale Benchmark for Predicting fMRI in Native Anatomy from EEG and Structural MRI 

**Authors**: Thomas Cong, Xinkai Yu, Konstantinos Kontras, Wei Dai, Maarten De Vos, Paul Pu Liang, Ila Fiete, Jaedong Hwang  

**Link**: [PDF](https://arxiv.org/pdf/2612.18127)  

**Abstract**: Predicting functional MRI (fMRI) from non-invasive electrophysiology (EEG) could enable cost-effective, high-resolution brain imaging, yet existing benchmarks omit subject-specific anatomies and rely on small cohorts that include fewer than 40 subjects. We propose NEST (Native-anatomy EEG--sMRI--fMRI Tri-modal benchmark), a large-scale benchmark for predicting 4D fMRI in native anatomy from EEG and structural MRI during naturalistic viewing. By aligning separately recorded EEG and fMRI through a shared film timeline, rather than requiring simultaneous recording, NEST scales to 904 and 963 subjects watching two films, over 30x more subjects than any dataset used in prior EEG-to-fMRI benchmarks. Models are evaluated on unseen subjects by voxel-level reconstruction, regional temporal correlation, and functional connectivity. We also propose NESTOR, which uses modality-specific conditioning, in which the subject's sMRI serves as a static anatomical condition and the EEG as a time-varying condition. NESTOR outperforms existing EEG-to-fMRI models by a clear margin, highlighting the importance of the subject's native anatomy. We demonstrate that NESTOR transfers to unseen movies in a zero-shot setting, indicating that it truly predicts fMRI from EEG signals rather than merely memorizing stimulus-specific fMRI patterns. this https URL 

---
# Proof-Carrying Claims: Claim-Level Verification for LLM Data Statements 

**Authors**: Aivin V. Solatorio, Rafael Macalaba  

**Link**: [PDF](https://arxiv.org/pdf/2612.18116)  

**Abstract**: When a language model answers a question from official statistics, a wrong figure in the answer can mislead its reader. Proof-Carrying Numbers (PCN) addresses this by verifying each number shown against an authoritative record. However, a sentence can still give the wrong country or the wrong direction while every number in it is verified. In this paper, we propose Proof-Carrying Claims (PCC), which extends the guarantee from the number to the whole claim. In PCC, the model writes a claim frame, i.e., the shape of a sentence whose fact-bearing words are references to records or to declared relations over them, and a deterministic renderer writes those words. A frame is accepted when five mechanical checks pass, and a connector such as "but" is accepted only when the condition it asserts holds. Verification needs no model call and works on streamed answers. We prove that, under five explicit assumptions about a finite declared vocabulary, an accepted claim is faithful to the records it cites, asserts nothing else and leaves no field of those records unchecked, and we show that PCN is a special case. We implement PCC with adapters for two statistical sources and evaluate it on five research questions. Our relations express 90% of the record-based statements in answers that models wrote without verification for held-out questions. Across 1,000 questions, four models write claims that are accepted on 87% to 95% of first attempts. On 315 false sentences whose numbers are all valid, PCC accepts none, whereas numeric verification accepts 79%, model judges accept 2% to 10% and a plan-and-template baseline accepts 29%. PCC does not stop a model from hallucinating, but it guarantees that no hallucinated statement about the records is displayed as verified. The guarantee does not extend to the choice of records or to text outside claims. 

---
# Fair Top-List Aggregation via Algebraic Methods 

**Authors**: Diptarka Chakraborty, Cuong Le, Alvin Hong Yao Yan  

**Link**: [PDF](https://arxiv.org/pdf/2612.18103)  

**Abstract**: Rank aggregation combines multiple, possibly incomplete, input rankings into a single consensus ranking. In high-stakes applications, the aggregate must also ensure fairness -- adequate representation of protected groups in top positions. We study fair top-list aggregation, where each input ranks only a subset of the candidates, and the output is a ranking that satisfies \emph{top-$k$ fairness} or even the stronger \emph{$b$-strict fairness} constraints. Under the Spearman footrule distance, the problem is NP-hard even for full-ranking inputs when the number of protected groups is arbitrary. However, the number of protected groups is usually small, often constant.
We design a randomized exact polynomial-time algorithm for any constant number of groups that not only supports top-$k$ fairness but also extends to $b$-strict fairness for constant $b$. Previously, only a $3$-factor guarantee was known for top-list inputs [NeurIPS'22], while a $2$-approximation was available only for full-ranking inputs under top-$k$ fairness [ICML'26]. At the heart of our algorithm is a novel algebraic framework that, to the best of our knowledge, constitutes the first use of algebraic techniques for fair aggregation. It encodes assignment costs and group representations through a determinant-based generating function and combines randomized coefficient testing with self-reduction to recover an optimal fair ranking. It also yields a $2$-approximation under Kendall-tau, improving upon the previous $2.881$-factor bound known for full-rankings [IJCAI'25]. Finally, for an arbitrary number of groups, we develop the first additive approximation algorithm based on a coarse partition of the output positions. For every fixed $\varepsilon>0$ and $b$, it achieves an additive approximation of $\varepsilon nd^2$, where $n$ is the number of input lists and $d$ is the number of candidates. 

---
# CyberPlayground: A Controllable Benchmark for Repository-Level Agentic Vulnerability Discovery 

**Authors**: Yiyang Chen, Longfei Chen, Junjie Li, Zihan Wang, Keyun Luo, Jiaming Wang, Long Wang, XiaoFeng Wang, Chao Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.18102)  

**Abstract**: LLM agents are increasingly used to audit software repositories, yet benchmarking agentic vulnerability discovery is limited by its data sources: evaluations on known CVEs risk pre-training contamination, and existing synthetic corpora often lack realism. More fundamentally, with inflexible designs and outcome-only evaluation, prior benchmarks mostly reveal which models find more vulnerabilities, while providing limited insight into why auditing agents find some and miss others. We introduce CyberPlayground, a controllable, realistic, and challenging benchmark to systematically evaluate repository-level agentic vulnerability discovery. CyberPlayground comprises 178 audit tasks and 501 synthesized vulnerabilities across 90 real-world open-source projects. Rather than transplanting known CVEs, which is constrained by their limited portability and fixed patterns, CyberPlayground synthesizes novel vulnerabilities, from local flaws to project-level flaws that require agents to connect clues scattered across the codebase, and systematically verifies their realism. This synthesis offers considerable flexibility in where vulnerabilities reside, what patterns they exhibit, and how coexisting ones interact, enabling us to curate a multi-dimensional benchmark to analyze how each of these factors shapes agentic auditing behavior. Evaluating 9 frontier models on CyberPlayground shows that it remains unsaturated, with even the strongest model scoring only 61.7% verified recall. Our multi-dimensional analysis exposes key structural bottlenecks across exploration scaling, vulnerability identification, and audit exhaustiveness, revealing that current agentic auditing paradigms still leave substantial model capability untapped. 

---
# CEMA: Cross-Entity Multimodal Alignment for Local-Life Note Retrieval at AMAP 

**Authors**: Yi Zou, Siyuan Wang, Zhuang Yan, Pengjie Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.18101)  

**Abstract**: On mobility and local-service platforms such as AMAP, user-generated photo-and-text notes, physical points of interest, or POIs, and in-store products reflect coupled facets of the same local-life intent. Yet existing retrieval routes separate multimodal content matching from geographic and collaborative signals, leaving these entities disconnected and failing to capture shared experiences across distinct venues or bridge note-to-note and POI-to-note queries. We present CEMA, short for Cross-Entity Multimodal Alignment, a two-stage framework that unifies notes, POIs, and auxiliary product semantics in a shared embedding space. Stage 1 adapts a vision-language backbone through six generative tasks linking note content, venue attributes, spatial cues, and product semantics. Stage 2 trains an independent shared encoder via weighted contrastive alignment over session note clicks, product clicks, and POI navigation paired with structured geographic and category negatives. Daily incremental offline encoding and precomputed neighbor lists enable millisecond identifier-based online retrieval over tens of millions of notes and POIs. Offline experiments across multiple model scales show that CEMA consistently outperforms lexical and pretrained multimodal baselines on both retrieval directions. In an AMAP production A/B test, CEMA delivers statistically significant lifts of 2.94% in card PV_CTR, 2.25% in card UV_CTR, and 2.51% in card clicks per user while improving feed novelty, and has served full production traffic across AMAP homepage discovery feeds for the past three months. 

---
# CAMEL Framework: A Comprehensive Framework for Scaling Agent Systems and Applications 

**Authors**: CAMEL-AI.org, Guohao Li, Wendong Fan, Ziyi Yang, Aznaur Aliev, Ahmed Awelkair, Canyu Chen, Hongyi Chen, Junting Chen, Linyao Chen, Zikang Chen, Ziqi Chen, Lixue Cheng, Zifeng Ding, Yiqun Duan, Peilin Feng, Hejia Geng, Hasan Abed Al Kader Hammoud, Rui Han, Hesam Sheikh Hassani, Yuan He, Bonian Hu, Xianglong Hu, Shengsong Huang, Hani Itani, Xiaotian Jin, Neil Johnson, Shiyang Lai, Wenxuan Li, Yue Li, Yihan Lin, Yuzhe Lin, Lihua Liu, Yuzhen Mao, Rishabh, Jino Rohit, Yachao Shang, Parth Sharma, Qijia Shen, Xiangyu Shi, Yunmeng Shu, Ishneet Sukhvinder Singh, Zhilong Song, Tao Sun, Tanuj Taneja, Maoquan Wang, Yifeng Wang, Keli Wen, Bowei Xia, Chengxing Xie, Yao Xie, Yuqin Xie, Yujie Xiong, Huihui Xu, Tianqi Xu, Anjie Yang, Qianshuo Ye, Ziyu Ye, Lei Zhang, Puzhen Zhang, Qizheng Zhang, Tong Zhang, Wenjun Zhang, Yuwen Ebony Zhang, Zaibin Zhang, Zecheng Zhang, Zeyu Zhang, Yue Zhao, Yunfei Zhao, Waleed Alzarooni, Chios Chen, Liheng Chen, Sixiang Chen, Sizhou Chen, Lawrence Leroy Tze Yao Chieng, Wuzhenhan Dai, Tianyu Fu, Xin Guo, Zhaoyang Han, Jonathan Hedley, Enhao Huang, Siqi Huang, Xingyue Huang, Zhiqi Huang, Xiangru Jian, Shufan Jiang, Can Jin, Xuanfa Jin, Komal Kumar, Yueming Lai, Yutao Lai, Huatao Li, Hao Liang, Kevin Qinghong Lin, Tengxuan Liu, Zhuohan Long, Samuele Marro, Wei Pang, Kanglu Pei, Siyuan Qian  

**Link**: [PDF](https://arxiv.org/pdf/2612.18082)  

**Abstract**: While research on multi-agent systems has shown their potential to handle increasingly complex tasks, we aim to provide a research infrastructure for finding the scaling laws of agents, which we hypothesize emerge from scaling the number of agents, environments, and evolution. Guided by this, we propose CAMEL, a multi-agent framework built on four core principles: evolvability, scalability, statefulness, and code-as-prompt. It provides a suite of plug-and-play modular components, with interfaces designed for both autonomous coding agents and human developers. We empirically evaluate the framework on 30+ benchmarks and applications across several domains, demonstrating its generality and effectiveness. CAMEL is open-sourced under the Apache-2.0 license and has received over 18,000 stars and 2,200 forks. 

---
# Benchmarking Agentic Protein Design across Model Development and Candidate Screening 

**Authors**: Junde Xu, Yuansheng Huang, Haodong Li, Gang Du, Jinghao Wang, Yuhan Chen, Fang Zhen, Yu Kang, Yuzhi XU, Weihao Xuan, Hanqun Cao, Pheng Ann Heng  

**Link**: [PDF](https://arxiv.org/pdf/2612.18048)  

**Abstract**: Building a specialized protein design model and deciding which candidates to test are distinct capabilities. We introduce the Protein Design Benchmark (PDBench) to evaluate them separately. In the model development track, nine agent configurations curated their own training data and adapted a shared ProteinMPNN checkpoint across eight design tasks, subject to task-specific data-source restrictions and mandatory sequence deduplication. All 72 runs produced evaluable models. One configuration exceeded the aggregate reference score set by published specialist models (54.55 versus 50.00) and outperformed the corresponding specialist on the primary metric in five of eight tasks. In a separate retrospective evaluation, agents ranked candidates within 24 pools comprising 12,970 designs experimentally tested by the original studies, with assay outcomes withheld. Across all 24 pools, all nine configurations beat random ranking on average, achieving Ranking Scores of 13.36--23.04\% of the available improvement over chance, yet five pools accounted for 66\% of the net gain. These results show that agents can build reusable models that compete with published specialists on computational benchmarks, while their gains in retrospective candidate ranking remain modest and uneven. 

---
# DraftCAD-Bench: Every DrawingCounts inParametricCADGeneration 

**Authors**: Heng Meng, Zhaoyang Xi, Liang Wang, Zekai Xiang, Qishan Zhang, Jin Liu, Pingyi Zhou, Litao Chen, Yongqiang Tang  

**Link**: [PDF](https://arxiv.org/pdf/2612.18046)  

**Abstract**: Turning a multi-view, dimensioned engineering drawing into a parametric computer-aided design (CAD) program whose execution builds the 3-D part would make industrial design archives executable and editable. We introduce DraftCAD- Bench,screening10,000candidatesfrom114,049authorized industrial source files into 9,512 validated triples that pair each drawing with an expert-written program for build123d, an open-source Python CAD library, and pre-existing refer- ence STEP geometry in a vendor-neutral 3-D exchange for- mat; every reference program executes. Under our evaluation protocol, a case counts as solved only if the predicted pro- gram runs, exports valid geometry, and clears a threshold on volumetricoverlapbetweenpredictedandreferencesolids(in- tersection over union, IoU); drawings that fail any stage stay in the denominator. At one attempt, valid-geometry cover- age and mean IoU on valid outputs rank 21 of 36 compara- this http URL,DimF1 measures numeric agreement between expert and generated programs,andaplanscorefittedon2,000separateexpertpro- gramsandfrozenbeforeevaluationtracksconstructionstruc- ture. Execution records identify where programs stop. Of the 647 first-attempt build123d outputs that pass both code-level checks, 243 (37.6%) fail to execute; across up to three at- tempts, 18.0% of drawings defeat all ten evaluated systems. DraftCAD-Bench measures how often a system turns an in- dustrialdrawingintovalidCADandwherelossesoccuracross dimension values, construction structure, and runtime execu- tion. 

---
# Practice to Recover, Learn to Practice: Recursive Self-Improvement of Assembly Recovery through Real-to-Sim Practice 

**Authors**: Zhiling Chen, Jingzhan Ge, Guanxiang Jing, Ruimin Chen, Mohsen Imani, Farhad Imani  

**Link**: [PDF](https://arxiv.org/pdf/2612.18043)  

**Abstract**: Precision assembly can leave parts tilted or partially seated even when visual observations suggest success. Learning to recover requires practice that captures these physical failures and adapts to the robot's changing capabilities. We present RePract, a real-to-sim-to-real framework that couples recovery skill learning with adaptive practice generation. Starting from a frozen nominal assembly program, RePract uses laser inspection to identify geometric deviations and collect deployment failure records. These records guide the selection of simulation models whose rollouts reproduce the observed failure classes. Executing the nominal program from perturbed layouts in the selected models generates recovery states, with practice prioritizing those the current recovery program cannot solve. Independent coding agents refine candidate recovery programs, and held-out simulation states select the program for the next round. RePract then updates the practice generator: recovery gains in simulation and reductions in corresponding deployment failures jointly guide simulation model sampling, while remaining failure frequencies determine practice allocation. This practice to recover, learn to practice loop connects recovery improvement with adaptation of the experience used for subsequent learning. Across six precision assembly tasks, RePract achieves 71.7% success in sim-to-sim evaluation from Isaac Sim to MuJoCo, compared with 52.3% for the strongest baseline. On physical robots, one round of recovery practice achieves 8/10 successes on Gear Mesh Insertion and 10/10 on Dual-Shaft Cover Assembly. 

---
# Budget-Distribution Reinforcement Learning (BDRL) 

**Authors**: Xiaomin Li, Aakash Goel, Shengjie Ma, Gaurav Mittal, Yu Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.18022)  

**Abstract**: Reinforcement learning from verifiable rewards (RLVR) typically optimizes single-attempt success (pass@1) or likelihood-inspired objectives, yet deployed systems often draw several samples per prompt, and the number varies across requests. We introduce Budget-Distribution Reinforcement Learning (BDRL), which trains for expected success under a specified distribution over test-time sampling budgets. The resulting policy gradient reweights each prompt by its success probability: larger budgets shift learning signal toward hard prompts. BDRL recovers expected-reward RL, fixed-budget pass@k optimization, and the truncated maximum-likelihood objective of MaxRL as special cases, and admits an approximate plug-in implementation for existing RLVR pipelines. We compare BDRL with GRPO and MaxRL on mathematical reasoning (SmolLM2-360M, Qwen3-1.7B, Qwen3-4B; nine model-benchmark pairs) and code generation (Qwen3.5-9B on LiveCodeBench). GRPO improves pass@1 in all nine mathematics pairs but solves fewer problems than the starting model at the largest evaluated budget. In seven pairs, at least one fixed-budget BDRL policy improves pass@1 without this loss of coverage. On Qwen3-4B BeyondAIME, for example, GRPO raises pass@1 from 4.0% to 9.4% but lowers pass@4096 from 65.0% to 55.0%, whereas BDRL-K8 reaches a similar pass@1 (9.6%) while raising pass@4096 to 83.0%. In code generation, the budget distribution acts as a dial: a small-budget mixture (1/2/5) attains the highest pass@1 (46.0%), while a larger-budget mixture (8/16/32) trades 4.8 points of pass@1 for 5.3 points of pass@128. Training on the evaluation budget distribution does not consistently maximize expected success under it, so the training budget distribution is best treated as a tunable design choice in RL post-training. 

---
# Sample-Wise Optimisation Geometry for Discovering Domain Specialists Around Pretrained Models 

**Authors**: Anshul Thakur, Pramit Saha, Soheila Molaei, Sean Wu, Edward Phillips, Danielle Belgrave, Mohammad Alsharid, Lei Clifton, David A. Clifton  

**Link**: [PDF](https://arxiv.org/pdf/2612.18021)  

**Abstract**: Adapting pretrained models to specialised tasks typically relies on fine-tuning or post-training, while recent alternatives explore local weight perturbations to discover task-specific variants. However, such exploration is largely unguided, requiring extensive candidate evaluation and costly inference-time ensembles. We propose Sample-Wise Optimisation Geometry for Specialist Discovery (SWOGS), which reframes local model adaptation as a geometry-guided specialist discovery problem. By analysing sample-wise gradients at a pretrained anchor, SWOGS identifies recurring modes of local specialisation, quantises them into data-supported perturbation directions, and selects compact specialist sets using held-out data. This replaces random neighbourhood exploration with targeted discovery informed by downstream loss geometry. We evaluate SWOGS across 44 medical VQA datasets spanning eight imaging modalities and five vision-language models, alongside 12 additional benchmarks covering open-ended medical QA, radiology report generation, general visual reasoning, and text-only mathematics. SWOGS consistently outperforms unguided perturbation baselines, with controlled ablations demonstrating the importance of geometric mode discovery. On Qwen2-VL-2B, SWOGS achieves a mean accuracy improvement of 6.94% over Neural Thickets with an 11.3x reduction in discovery time. These findings establish sample-wise loss geometry as an effective basis for specialist discovery across diverse tasks and architectures. 

---
# Self-Awareness in Frontier Language Models 

**Authors**: Pengrui Han, Peiyang Song, Xueqiang Xu, Ge Liu, Jiaxuan You  

**Link**: [PDF](https://arxiv.org/pdf/2612.18003)  

**Abstract**: A model that can predict its own behavior can help users decide when to rely on it and help researchers monitor its behavior. Prior work has studied self-prediction on a limited amount of individual tasks using fixed datasets, limiting the generality of any finding derived and of measurement framework itself. We argue that this form of self-awareness should be a top-level dimension of model evaluation, parallel to, for example, robustness and generalization. We introduce the Self-Awareness Index, a scalable framework that measures the alignment between a model's predictions and observed behavior. It requires no reference answers and can be seamlessly generalized to new behaviors, tasks, and models. We evaluate 18 frontier models on five behavioral categories using 12 datasets spanning six general task domains, measuring accuracy, discrimination, and privilege. Our evaluation reveals three core patterns. First, models often predict the direction of differences in their behavior across questions even when their numerical predictions are inaccurate. Second, results on a single task vary substantially, but a stable ordering of models emerges once tasks and behaviors are combined. Third, models that predict these differences well for one behavior tend to do so for the others, suggesting a general component of self-awareness. 

---
# Back to Reverse-Time Dynamics: Quantifying Intrinsic Text-Conditioned Jailbreak Sensitivity in Text-to-Image Generative Models 

**Authors**: Yuhan Lyu, Lu Yu, Shuofeng Liu, Shijie Zhang, Guangdong Bai  

**Link**: [PDF](https://arxiv.org/pdf/2612.18001)  

**Abstract**: Text-to-image (T2I) models remain vulnerable to jailbreak attacks despite increasingly sophisticated safeguards. This persistence suggests that jailbreak sensitivity is likely to be inherently tied to the generative process shared across T2I models. Existing studies mainly focus on designing adversarial prompts and safeguard mechanisms, but the role of the generative process in this persistent vulnerability remains underexplored. In this work, we investigate, from an analytical perspective, how text-conditioning perturbations propagate through reverse-time generative dynamics and influence jailbreak-risk sensitivity. We formulate T2I models within a unified continuous-time framework and introduce Local Jailbreak Sensitivity (LJS), which quantifies the first-order sensitivity of a differentiable surrogate for expected jailbreak risk to text-conditioning perturbations. We establish two-sided bounds on LJS, identifying sufficient conditions for non-vanishing sensitivity and characterizing how safeguard regularity and an intrinsic drift amplification factor constrain jailbreak sensitivity through reverse-time latent transport. These bounds provide a dynamics-based characterization of jailbreak-risk sensitivity independently of specific attack strategies. We further examine whether this theoretical link manifests in practical T2I models. Our experiments reveal non-negligible risk-relevant generative responses along adversarial conditioning directions, a positive association between directional generative responses and LJS, and a positive association between average LJS and empirical attack success rates. Together, these findings highlight the role of generative dynamics in shaping jailbreak-risk sensitivity and provide a complementary perspective to existing attack- and defense-oriented studies. 

---
# PACE: Progressive Arbitration of Clicks with Evidence for Training-Free GUI Grounding 

**Authors**: Yi Zou, Shun Zou, Jinming Yao, Zhengyang Zhou, Xu Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.17984)  

**Abstract**: GUI grounding on professional desktop interfaces remains challenging because actionable elements are often small and densely packed, while their visual details are easily lost under a limited visual-token budget. Test-time zooming can improve local resolution, but it may also exclude the target, discard useful layout context, or amplify an initial localization error. We therefore propose Progressive Arbitration of Clicks with Evidence (PACE), a training-free framework for GUI grounding. PACE first uses Canvas Guideposts to highlight instruction-relevant regions on the intact screenshot, and then applies Winner-Stays Refinement to compare the current click with a new prediction from a zoomed-in view before deciding whether to update it. Across twelve general-purpose and GUI-specialized backbones ranging from 3B to 72B parameters, PACE improves average grounding accuracy by 11.2 and 3.3 percentage points on ScreenSpot-Pro and UI-Vision, respectively. On the challenging L3-L5 settings of WinDeskGround, PACE further achieves an average gain of 4.6 points, demonstrating consistent benefits in increasingly complex desktop environments with occlusion, visual interference, and multi-window layouts across diverse applications and increasingly difficult visual conditions. 

---
# Distinguishing Public and Private Routes in Latent Planning 

**Authors**: Anthony J. DeCostanzo, Jeffrey Seely, Lorenzo Fontolan  

**Link**: [PDF](https://arxiv.org/pdf/2612.17960)  

**Abstract**: Interventions on a language model's internal state can change later output by changing an intermediate token that the model then reads. A future-token effect therefore does not establish that influence persists internally after the intermediate token is fixed. We introduce a six-cell intervention assay and a four-stage causal-validity ladder to distinguish this public route from private influence that survives token control. In occupation completion, planning nodes selected using noun-related criteria without requiring an article effect in Qwen3 4B-14B act predominantly through the generated article: under a policy conditioned on a/an, article-policy changes reproduce 82-94% of their pooled effect on the planned noun's first-token log probability. An attribution-selected feature set in Gemma 3 270M provides an extreme case: article replay reproduces the intervention's top noun on 20/20 held-out prompts, and restoring the baseline article rescues the baseline noun on 20/20. Private influence remains available: targeted patches move nouns with the article fixed in Gemma 3 270M-27B and Qwen3 8B-32B. A size-normalized assay finds greater private capacity at larger sizes without a consistent decline in public share. In constructed steering vectors, removing a small article-sensitive component largely removes the public shift while preserving private efficacy. Public effects factor into article-policy movement and the difference between continuation branches, explaining amplification near tested article decision boundaries. These results distinguish private capacity from the route an intervention uses and motivate replay, rescue, and fixed-output controls for claims about latent plans. 

---
# TOAST: Requirement Compilation and Trusted Refinement against Prompt Injection 

**Authors**: Ruofan Liu, Yun Lin, Jin Song Dong  

**Link**: [PDF](https://arxiv.org/pdf/2612.17952)  

**Abstract**: Indirect prompt injection (IPI) hijacks LLM-based tool-calling agents through instructions hidden in tool outputs. System-level defenses enforce security outside the model, but decide which data may affect the run in coarse or uncertain ways. Plan-based and policy-based defenses fix the plan or the rules before any data is read, so they block the values and steps that data-dependent tasks need. Alignment-based defenses let the run change, but rely on a model that reads the attacker's text to decide whether each call fits the task.
We propose TOAST, which reformulates IPI defense as online trust inference over a compiled security requirement. It builds on two insights. Trust follows who can write the data rather than what it says, and the user request fixes the preconditions of its actions before the values are known. (i) Requirement compilation turns the request, before any tool output is read, into a security requirement in a domain-specific language. (ii) Trust propagation infers the trust of each part of a tool output from the tool spec, and lets only trusted parts refine the requirement. (iii) A security harness checks every state-changing call against the current requirement and returns feedback on violations, so the agent can revise it. No model reads untrusted content when deciding whether a call may run. We evaluate TOAST on AgentDojo and AgentDyn with four agent models, under the important instructions attack, the tool knowledge attack, and adaptive attacks, against six system-level and four prompt-level defenses. On AgentDyn, TOAST retains at least 86% of the undefended agent's utility under attack and lowers the attack success rate from 21.1-44.6% to at most 3.6%, comparable to the most secure baselines. There, its utility under attack exceeds that of the strongest system-level defense on every model, by up to 43.5 points, at a comparable runtime cost. 

---
# HiBranch: Hierarchical Implicit Representations for Anatomical Tree Modeling 

**Authors**: Ruochong Lin, Ruizhi Liu, Yihao Qiu, Jiaming Peng, Tao Han, Zhanchuan Cai, Jianjun Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.17931)  

**Abstract**: Compact representations of anatomical trees must preserve thin branches and luminal detail while keeping their structural variables accessible for generation and control. We introduce HiBranch, a hierarchical implicit neural representation that aligns topology, geometric curves, and continuous surface codes through a common branch index. A shared geometry-supported decoder expands short branch codes into local implicit fields and blends them into a continuous surface. This branch alignment gives each surface code an explicit anatomical association, allowing specified or observed branches to define conditions for modeling the remaining structure. The same state supports encoding from observations and anatomy-class-conditioned sampling. Retaining specified variables enables hierarchical and attribute control; observed branches and known truncation interfaces condition subtree completion. We evaluate HiBranch on 6,558 segmented structure records from 14 data sources spanning seven anatomy types. On 1,349 Test structures, HiBranch achieves 93.13% DSC and 98.98% clDice, capturing luminal surfaces while preserving thin branching structures. Further experiments show broad reference-shape coverage in generation, controllable anatomical variation, and improved missing-branch recovery over nearest-neighbor retrieval. These results support branch alignment as a common interface for compact reconstruction and conditional modeling of tubular anatomy. 

---
# ECS: Error-Clustered Steering for Post-Training Correction of Language Models 

**Authors**: Na Li, Kaiyang Hu, Dunlu Peng  

**Link**: [PDF](https://arxiv.org/pdf/2612.17915)  

**Abstract**: Parameter-efficient fine-tuning (PEFT) adapts language models to downstream tasks at low cost, yet PEFT-adapted models can still retain systematic residual errors. Existing activation-steering methods often rely on a single global direction, which can obscure heterogeneous error patterns and limit correction on complex tasks. We propose ECS (Error-Clustered Steering), a low-cost post-training correction framework for PEFT-adapted language models. ECS further improves task performance after PEFT without retraining the base model or introducing additional trainable parameters. Experiments across classification and generation tasks indicate that ECS can provide additional gains after adaptation, particularly when residual errors exhibit heterogeneous structure. 

---
# FAU CAAI at FathomNetCLEF 2026: Multi-Architecture Ensembling with Distribution-Aware Test-Time Augmentation 

**Authors**: Dan Zimmerman, Shruti Shukla, George Sklivanitis  

**Link**: [PDF](https://arxiv.org/pdf/2612.17893)  

**Abstract**: We describe our entry to the FathomNetCLEF 2026 challenge: object detection in deep-sea imagery under positive-unlabeled (PU) supervision with a substantial train/test distribution shift. In a 5-week sprint we identify three positive levers: (i) supplementing the 6,463-image train set with external FathomNet mining (+0.153 mAP@[.5:.95] over baseline), (ii) adding MBARI VARS-pretrained YOLO models from FathomNet's HuggingFace hub as zero-shot ensemble members (+0.032 aggregate), and (iii) multi-scale test-time augmentation (TTA) at the test set's native bimodal resolutions (+0.004). The third lever follows from parsing coco_url fields: training images come only from Schmidt Ocean Institute and NOAA cruises, while test images are exclusively MBARI VARS framegrabs at 720x486 and 1920x1080. Soft-NMS ensembling ($\sigma$=0.7) over 21 prediction streams scores 0.3035 mAP on the public leaderboard and 0.2964 on the private one, ranking 2nd of 102 teams on both, so our public-guided choices did not overfit. For transparency, we also report a post-deadline variant without one member trained on Claude-API-relabeled test images; it scores 0.3031 (-0.0004). The rules permit relabeling provided data, but the test/training boundary is ambiguous, so we document both. We also find that a member's standalone proxy F1 is rank-anti-correlated with its ensemble contribution (Spearman $\rho$=-0.74, p=0.0017): the highest-F1 model supplies 0.6% of fused detections and the three lowest-F1 RT-DETR variants 65.8%, so pruning by standalone metrics misleads; we frame this as a hypothesis given proxy instability. Finally, we catalog negative results, including fine-tuning MBARI checkpoints on external plus self-labeled test data (-0.025) and TTA at non-native scales (-0.0035 to -0.0038). 

---
# DashWorld: Benchmarking Visual World Modeling on Dashboards 

**Authors**: Amirhossein Dabiriaghdam, Amirhossein Abaskohi, Mir Rayat Imtiaz Hossain, Adyesha Singhdeo, Lele Wang, Giuseppe Carenini  

**Link**: [PDF](https://arxiv.org/pdf/2612.17885)  

**Abstract**: Interactive dashboards are critical for data analysis in healthcare, business, and other domains. To collaborate effectively in this setting, however, an AI model must do more than understand what a dashboard currently shows: it must predict the visual consequences of an interaction, such as filtering, selection, or navigation, before observing its outcome. In essence, it needs a reliable world model of the dashboard, allowing it to plan and evaluate candidate interactions without executing them. Yet whether recent vision-language models (VLMs) and instruction-based image editing (IIE) models can serve as such world models remains largely unexplored. To investigate this capability, we introduce DashWorld, a benchmark comprising 188 real-world dashboards across six categories and 12 languages. DashWorld includes five complementary tasks that require models to select, generate, or describe either the outcome of an interaction or the action behind an observed transition. Experiments on open- and closed-source VLMs and IIE models indicate that recognizing the outcome of an interaction is far easier than predicting it and establish DashWorld as a benchmark for advancing interactive dashboard understanding and visual world modeling. 

---
# From Pretext Tasks to Clinical Scores: Investigating Self-Supervised Representation Transfer for Fazekas Score Prediction 

**Authors**: Tasneem Nasser, Roberto Souza, Naser El-Sheimy  

**Link**: [PDF](https://arxiv.org/pdf/2612.17881)  

**Abstract**: Self-supervised learning (SSL) reduces reliance on labeled medical imaging data. We investigate domain-specific and general-purpose SSL pretraining for periventricular white matter hyperintensity Fazekas score prediction. Using SwinUNETR adapted to image-level prediction through multi-scale encoder feature aggregation, we compare voxel-level brain age prediction, image inpainting, and their multitask combination against training from scratch under an identical downstream architecture and fine-tuning protocol. Across nine training-set sizes ranging from 15 to 182 subjects, with five independent runs per configuration, multitask pretraining consistently outperforms training from scratch in balanced accuracy, macro-F1, and quadratic weighted kappa, achieving average absolute improvements of 8.30 percentage points, 10.54 percentage points, and 0.182, respectively. It also outperforms single-task image inpainting in balanced accuracy and macro-F1 across seven of the nine training-set sizes and single-task voxel-level brain age prediction across all nine training-set sizes in all three metrics. These findings highlight the benefits of combining domain-specific and general-purpose pretext tasks for downstream prediction, particularly when labeled data are limited. Our code is available on GitHub. 

---
# HARVEST: Harnessing Analogical Rescue from Verified Experience for Self-Training Language Agents 

**Authors**: Ning Wang, Zhengxin Zhang, Maosen Tang, Sainyam Galhotra, Claire Cardie  

**Link**: [PDF](https://arxiv.org/pdf/2612.17878)  

**Abstract**: Self-training improves a language agent by fine-tuning it on its own trajectories. Questions that the agent fails to solve provide no verified trajectories for self-training. Existing methods obtain verified trajectories for these questions through additional guidance derived from the agent's failed trajectories. However, deriving guidance from failed trajectories faces two challenges: where a trajectory fails and how to correct it. We introduce HARVEST, a self-training framework that guides the agent on each failed question by analogy to similar situations in its verified trajectories on other questions. In each iteration, the agent first attempts the unsolved training questions without guidance. For the questions that it still fails, HARVEST performs analogical rescue: at every step, it guides the agent with actions retrieved from its verified trajectories on other questions, according to the similarity of the question, the previous action, and the previous observation. We retain the guided trajectories that pass verification and remove the guidance before training. The agent is then trained on these trajectories together with the verified trajectories of its attempts. We evaluate HARVEST on five benchmarks with three models. Compared with the strongest baseline for each setting, HARVEST raises average pass@1 by 4.9, 3.7, 2.3, 4.9, and 0.4 percentage points, pass@2 by 6.2, 4.3, 2.4, 3.8, and 0.7 points, and pass@3 by 6.3, 3.9, 1.9, 2.5, and 0.9 points on ToolQA-D, ToolQA, MATH, FinQA, and BIRD, while reducing training compute by 88%. 

---
# ViewFly: Semantic Viewpoint Goal Planning for Zero-Shot Aerial Vision-and-Language Navigation 

**Authors**: Luxia Ai, Haopeng Chen, Wenbing Tao  

**Link**: [PDF](https://arxiv.org/pdf/2612.17877)  

**Abstract**: Zero-shot aerial vision-and-language navigation (AVLN) asks a UAV to follow free-form instructions in unseen scenes. Recent methods use vision-language models (VLMs) to locate the target, then fly toward it. However, reaching the target is not the same as observing it. The UAV may stop too close or face away. It may also ignore relations such as ``the left front of the pole''. We argue that the planning goal should be a viewpoint, not an object position. We present \ours, a zero-shot AVLN framework built on \emph{semantic viewpoint goals}. A semantic viewpoint goal holds a viewing position, a terminal yaw, a viewing distance, and a language relation. When the target is visible, \ours samples relation-conditioned viewpoints and scores them by geometry. When the target is not visible, the same representation produces search viewpoints. A viewpoint lifecycle locks the target and calls the VLM only on events, about 6 times per episode. A light planner then flies to the viewpoint and aligns the yaw in one forward pass. The planner is trained only with privileged simulation costs. It needs no language data, no expert trajectories, and no manual labels. We also build \bench, a relation-centric benchmark with viewpoint-aware metrics. Experiments on \bench, UAV-ON, and AerialVLN-S show that \ours achieves the best success rate on all three benchmarks. 

---
# Deep Learning and Causal Inference in Preclinical Drug Discovery: From Prediction to Causal Evidence 

**Authors**: Siddhesh Kulkarni, Carter Allen, Miles Xi, Leon Shi, Yushi Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.17861)  

**Abstract**: Introduction: Deep learning is increasingly used in preclinical research, yet predicting a phenotype, forecasting a perturbation response, estimating an intervention effect, and identifying a biological mechanism are distinct scientific tasks.
Areas covered: This critical narrative review introduces causal inference concepts and examines deep learning, causal representations, single-cell perturbation experiments, dose-response modeling, and biological knowledge graphs. An illustrative purposive assessment of eight studies and methodological benchmarks informs an estimand-first framework linking scientific questions, experimental design, identification assumptions, model comparisons, and validation. The evidence sample is not a systematic literature search or a validated scoring instrument.
Expert opinion: Deep learning can support nonlinear modeling and prediction across biological contexts, but predictive performance does not establish causal identification. Model choice should depend on the intended experimental decision, credible alternatives, and evidence appropriate to the claim. Independent biological validation, uncertainty assessment, and prospective comparisons of model-guided interventions are priorities for translating predictive advances into reliable preclinical decisions. 

---
# CHARMED: Coordinating Harnesses and Agentic Retrieval for Medication Recommendation 

**Authors**: Kyungkeon Chung, Hyejin Lee, Junyoung Park  

**Link**: [PDF](https://arxiv.org/pdf/2612.17860)  

**Abstract**: Agentic medication recommendation with small language models requires system support to execute actions reliably and use evidence effectively. We develop CHARMED, an EHR-based pipeline combining small-model planning and selection with deterministic execution control and candidate compression. On MIMIC-IV, the strong harness raises Qwen3-1.7B candidate recall from 0.9105 to 0.9565 and reduces invalid-action terminations from 243 to zero. Direct recovery outperforms retries and duplicate blocking in retrieval. The strong harness also improves final medication-selection F1 over the minimal harness. Top-30 compression reduces mean selector input length by 63.0% but lowers candidate recall from 0.9565 to 0.8042. Deterministic planning offers lower latency and the highest candidate recall before compression, yet this advantage does not persist after compression or yield the highest final F1. With fixed evidence from the strong-harness planner, a Qwen3-1.7B selector improves admission-averaged F1 from 0.4465 after supervised fine-tuning (SFT) to 0.4931 after group relative policy optimization (GRPO). MIMIC-III evaluation shows similar patterns. The results show how deterministic execution control, evidence compression, and task-specific post-training can support agentic medication recommendation with small language models. Effective system design requires accounting for model capabilities and failure patterns. 

---
# ReCaP: Resumable Code as Policy with On-Demand LLM Recovery 

**Authors**: Sreevatsank Kadaveru, Ushasi Ghosh, Dinesh Bharadia  

**Link**: [PDF](https://arxiv.org/pdf/2612.17848)  

**Abstract**: Current paradigms for robotic manipulation impose a fundamental scaling bottleneck: embedding large language models (LLMs) directly in the control loop provides strong fault resilience, yet ties inference cost linearly to routine steps and task repetitions, whereas compiled Code-as-Policy (CaP) eliminates runtime inference overhead at the cost of fragility under unexpected mid-episode disturbances. We present ReCaP (Resumable Code as Policy), a hybrid control architecture that fundamentally changes the scaling law of agentic robot control, shifting runtime inference from growing linearly with task repetitions to scaling with the fault dynamics of the environment. ReCaP executes compiled CaP under a zero-token coded monitor (CaM) and summons an on-demand LLM recovery agent only when an upset threatens execution. Reliable, code-edit-free recovery is enabled by three complementary mechanisms: (i) the ReCaP Coding Standard (RCS), which externalizes program state and defines phase contracts for mid-episode resumption, (ii) multilevel specialized skill discovery extending ASPIRE across execution, monitoring, and recovery, and (iii) an explicit hand-back instruction that prevents full-episode agent takeover. We evaluate ReCaP on roboSEUBench, a multi-simulator benchmark of 38 physically plausible single-event upsets, and validate real-world recovery on a physical 7-DoF xArm7 testbed. Under single-event upsets, ReCaP Hybrid lifts task success to 62%, substantially outperforming compiled CaP baselines while cutting nominal runtime output token consumption by 11.5x relative to a Direct Agent and keeping cost growth shallow under rising upset rates to rapidly amortize upfront synthesis across repeated deployments. 

---
# Logical Encoding, Error Mitigation, and Optimization in Variational Eigensolvers: A Two-Qubit H$_2$ Case Study of the NISQ-to-Early-Fault-Tolerant Transition 

**Authors**: Yu Gan, Yuqing Li, Yue Yu, Jinglei Cheng, Guangyi Li, Zeguan Wu, Zoltán Zimborás, Victor S. Batista, Junyu Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.17841)  

**Abstract**: Moving variational quantum algorithms from noisy intermediate-scale quantum (NISQ) hardware to early fault-tolerant devices changes both how a circuit executes and how its parameters are optimized. We separate these two effects for the variational quantum eigensolver (VQE) on H$_2$ in a minimal basis, an exact two-qubit problem, protected by the [[5, 1, 3]] code using paired training and frozen-parameter evaluation. Under ideal syndrome extraction and single-fault recovery, protected Clifford errors in the energy and exact gradient fall from first to second order in the physical Clifford noise strength $\lambda_C$, while pre-encoding noise on injected rotation states stays first order. In an exact logical-level simulation of the 19-qubit encoded protocol, encoding lowers the final energy error up to $\lambda_C = 0.15$, cutting it by 195 mHa at $\lambda_C = 0.05$ (176 mHa from execution bias and 19 mHa from a better learned state that proves sensitive to optimizer tuning), before reversing near the decoder fixed point $\lambda_C \simeq 0.19$. At a fixed qubit-shot budget, a second concatenation level helps only above a break-even shot count, located within a factor of two to four by a two-parameter semi-empirical rule. With hardware-rate molecular noise, full protection under ideal recovery leaves a second-order bias (0.24 mHa at $20\times$ nominal rates) roughly four times below the 800-sample standard error of probabilistic error cancellation (PEC) despite a squared one-norm overhead of 1.002, showing that estimator variance, not one-norm overhead, decides whether mitigation after correction is worthwhile. Conversely, pre-encoding rotation noise or first-order recovery faults restore a first-order residual where PEC pays off at 103-104 accepted samples. 

---
# Dual-Stream Text-Guided Generation for Paired Radiographs and Segmentation Masks in Low-Data Settings 

**Authors**: Xingyue Fu, Euijoon Ahn, Michael Fulham, Jinman Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.17833)  

**Abstract**: Multimodal learning has advanced medical image segmentation by leveraging textual descriptions to provide semantic context beyond image appearance. Vision-language segmentation models typically require aligned text-image-mask triplets with costly pixel-level annotations, creating an opportunity for text-guided paired generation from limited data. Existing text-guided generative models synthesize aligned text-image pairs but not aligned pixel-level masks, while text-to-image generators remain difficult to adapt when aligned triplets are scarce. Moreover, existing approaches are not designed to directly construct such triplets for vision-language segmentation. Hence, we propose mmVAR, a multimodal visual autoregressive framework that generates aligned radiograph-mask pairs from text prompts in low-data settings. mmVAR introduces bidirectional dual-stream cross-attention (BDCA), enabling information exchange between image and mask streams during coarse-to-fine autoregressive decoding, promoting consistency between radiographic appearance and mask geometry. mmVAR also employs domain-adaptive continued pretraining (DACP) on large-scale text-image pairs followed by task-adaptive paired fine-tuning (TAFT) on limited triplets. We used MIMIC-CXR for DACP to build radiographic text-to-image priors, followed by TAFT on QaTa-COV19 and the Tufts Dental Database for chest X-ray (CXR) and dental panoramic X-ray (PX) paired generation. We evaluated downstream utility for CXR infection segmentation and foundation model adaptation for PX abnormality segmentation. mmVAR improved generation fidelity, text-image alignment, and downstream segmentation utility over state-of-the-art baselines. These findings establish text-guided paired generation as an effective framework for constructing aligned text-image-mask supervision and advancing vision-language segmentation under limited annotation. 

---
# RivetAR: Continuous Dynamic Anchoring for Mobile Augmented Reality 

**Authors**: Zhanhong Huang, Yiqin Zhao, Tian Guo  

**Link**: [PDF](https://arxiv.org/pdf/2612.17794)  

**Abstract**: Mobile augmented reality needs accurate, timely object poses to keep virtual content attached to moving objects. For depth-assisted tracking, generating depth for every frame can exceed mobile compute budgets, while waiting for offloaded inferences delays pose updates. We present RivetAR, a client-edge system for continuous dynamic anchoring through prior-free object tracking. The RivetAR client reuses 3D points reconstructed from earlier depth to estimate current poses, while the edge renews reference geometry and corrects pose estimates. We further design tracking-guided cropping and task coordination to reduce the cost and delay of reference updates. Qualitative results from two recorded sequences show that RivetAR keeps virtual content aligned with a LEGO vehicle during rotation and translation. In controlled simulations of 30 synthetic sequences with depth generation included, RivetAR reduces mean pose latency by 85.4% and query-time translation RMSE by 61.0% compared with FoundationPose, which uses a CAD model as a prior. 

---
# QCeNN-Laya: Towards Quantum-Native Decision Intelligence 

**Authors**: Vahid Tavakkoli, Kabeh Mohsenzadegan, Kyandoghere Kyamakya  

**Link**: [PDF](https://arxiv.org/pdf/2612.17792)  

**Abstract**: Deploying pretrained intelligence on near-term quantum processors calls for interfaces whose outputs can be recovered from a small measured register. We introduce , a schema-aware quantum decision architecture combining deterministic lexical encoding, local parity cells and coherent prefix routing to support binary, categorical and ordinal decisions. Its conditional Born law enables closed-form probability-to-angle inversion, weighted ridge distillation without dense statevector training, and explicit guarantees on legal outputs and reachable distributions; a new analytical characterization identifies the best attainable target distribution for fixed cell visibilities. In simulator experiments, a 24-qubit student with 513 classical angle-map coefficients achieved 70/300 correct multiple-choice decisions (23.3%) versus 84/300 (28.0%) for the 421M-parameter Laya teacher and 66/300 (22.0%) for a matched logistic student (paired $p=0.523$); separate typed-decision pilots achieved 64.4% and 65.0% teacher agreement, below their quality gate. The fixed-gate supervised variant provides a second, more restrictive implementation with weaker preliminary accuracy. Together, these results establish a simulator-level construction and resource-accounting framework for teacher-independent quantum decision circuits, not yet practical deployment or quantum advantage. 

---
# Recovering Affective Signals in Baroque Opera: A Comparative Evaluation of Human and LLM Annotation 

**Authors**: Carlos Vaquero Patricio, Álvaro Torrente  

**Link**: [PDF](https://arxiv.org/pdf/2612.17787)  

**Abstract**: We investigate whether affective annotations of 18th-century opera aria texts can be predicted from symbolic musical features beyond chance-level. Leveraging the Metastasian repertoire, in which single libretti were set by dozens of composers, we analyse 1,668 distinct musical settings across 85 aria texts. Evaluating 19 conditions, we contrast human expert annotations against zero-shot LLM labelling (Gemma 3, Phi-4) over three label space types: human-defined, historically motivated (Descartes' taxonomy of passions), and LLM-proposed. Classification skill is assessed using symbolic music features under aria-grouped cross-validation, normalised against a stratified dummy baseline. While human schemes yield statistically significant but modest predictive signal (skill=0.024-0.045), Gemma 3 re-annotation more than doubles this performance. Notably, the best-performing conditions across historically motivated and LLM-proposed taxonomies achieve skill comparable to human schemes, suggesting that composers' choices reflect textual affect under multiple taxonomy designs with capable annotation. Negative silhouette coefficients across all conditions indicate that affective categories do not form geometrically coherent clusters, suggesting that Baroque composers realised the same affect through musically heterogeneous strategies. However, the significant recovery of text-derived labels indicates that affective distinctions encoded in Metastasio's aria texts remain detectable across diverse musical settings despite compositional variance. 

---
# READ: Evidence-Grounded Memorization Mitigation in Vision-Language Models 

**Authors**: Zequn Chen, Jingfen Zhang, Siyuan Huang, Hongcheng Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.17785)  

**Abstract**: Fine-tuning vision-language models (VLMs) with low-rank adaptation (LoRA) can reinforce memorized training associations, causing predictions to rely on previously observed training content rather than current visual evidence. Repeated training images of the same identity, captured from different angles and backgrounds, can reinforce associations between stable templates and fixed record values. On unseen images, the models may then recall those training values rather than read the current visual evidence. Under weak visual evidence, this memorization is more severe, producing reading errors and potentially disclosing another record's private data. We introduce Routed Evidence-grounded ADaptation (READ), an evidence-grounding framework with two complementary stages. During adaptation, READ combines scaled supervised fine-tuning (SFT) adapters with counterfactual images that preserve document image format while changing selected field values and their corresponding labels. This weakens template-value associations and encourages outputs based on current evidence, rather than memorized training records. At inference, a learned risk router selectively acquires additional evidence from images, using agreement among diverse evidence sources to accept, correct, or abstain. For record extraction, READ raises unseen-template macro accuracy to 0.802 at 1.28% memorization on MIDV and 0.923 at 0.52% on DocXPand. Gains hold across four 4B backbone families and model sizes from 0.8B to 9B. READ Pareto-dominates four recent unlearning baselines in all eight dataset-backbone comparisons and improves both memorization and accuracy on the cross-task MLLMU-Bench evaluation. 

---
# On Action-Component Subset Ratios in PPO for Factored Action Spaces 

**Authors**: Mathis Le Bail, Clément Elliker, Alexi Canesse, Arthur Godet, Jesse Read, Sonia Vanier  

**Link**: [PDF](https://arxiv.org/pdf/2612.17781)  

**Abstract**: Reinforcement learning policies over factored action spaces select joint decisions through multiple interdependent action components. In such spaces, Proximal Policy Optimization (PPO) may form its importance ratios over the full joint action or individual factors. Far from a benign implementation detail, this choice determines both which policy the surrogate actually optimizes and how importance-ratio variance scales with the number of action components. Joint-ratio PPO remains faithful to the deployed policy but can become unstable as the number of components grows. Single-component ratios are lower-dimensional but optimize a different target. We show that component-subset-ratio objectives are exact importance-sampling surrogates for mixtures of valid hybrid policies, each using the updated policy on one subset of action components and the behavior policy on the remaining components. This interpretation recovers single-component-ratio PPO and generalizes it to arbitrary partitions and mixture weights. Our analysis exposes a two-step improvement path from the behavior policy to the hybrid mixture and then to the deployed policy, revealing a distinct mixture-to-deployed transfer divergence. To study the practical relevance of this divergence, we use a simple transfer reweighting of subset contributions, termed Mixture-Transfer Weighting (MTW). On Lifelong Multi-Agent Path Finding with up to 50 action components, joint ratios perform best with few components, whereas single-component ratios achieve the best final performance on the larger instances. Observed improvements from the addition of MTW provide empirical evidence that accounting for mixture-to-deployed transfer can benefit subset-ratio objectives. 

---
# Premix: Towards Optimal Caching for Hybrid LLM Serving 

**Authors**: Yi Pan, Yibo Wu, Kan Zhu, Ziming Mao, Shu Liu, Hanfei Yu, Yiyu Liu, William X. Zheng, Ziyun Chen, Xingyang Li, Hongtao Zhang, Yichuan Wang, Yibo Peng, Kunjun Li, Baris Kasikci, Ion Stoica  

**Link**: [PDF](https://arxiv.org/pdf/2612.17776)  

**Abstract**: Prefix caching is essential for serving agentic workloads, yet it remains inefficient for hybrid LLMs, which combine standard attention with linear or sliding-window attention. Reusing a prefix requires the caches of all layers, but existing serving systems manage the key-value (KV) cache and the recurrent state separately, so much of their memory holds data that no request can reuse. Co-scheduling the two is fundamentally harder than managing a single KV cache, because the value of each cached object depends on which other objects are cached.
We present Premix, a serving system that co-schedules all caches of a hybrid LLM on RadixGraph to serve agentic workloads efficiently. RadixGraph models the dependencies among different caches and the cost of recovering each of them, which enables provably near-optimal cache eviction. Premix further extends RadixGraph to tiered memory, request scheduling, and data-parallel replicas, closing the gaps between this theory. On three hybrid LLMs and realistic agentic workloads, Premix achieves 2.8--7.1$\times$ higher throughput, 1.9--2.0$\times$ lower mean time-to-first-token (TTFT), and 2.2--3.5$\times$ lower P99 TTFT on average than state-of-the-art LLM serving systems. In terms of cache miss penalty, it closes 59--99\% of the gap between vLLM and an offline optimal cache. 

---
# Locate, Then Orient: Factorized Supervision for Situated Pose Retrieval in 3D Scenes 

**Authors**: Cheoloh Park, Jongmin Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.17775)  

**Abstract**: Egocentric descriptions in 3D scenes are meaningful only relative to the position and orientation of the described agent. Yet situated reasoning systems typically estimate this situation as an auxiliary byproduct of question answering and supervise a single pose prediction. This formulation obscures a fundamental dependency: the orientation implied by a description depends on where the agent stands, and multiple poses may remain plausible. We introduce VantagePoint, a standalone situated pose retrieval method that scores candidate positions over a bounded lattice of the scene, with an orientation density at each. VantagePoint factorizes the pose distribution into a position marginal and an orientation conditional. The position marginal is supervised across the scene, whereas the orientation conditional is supervised only near the annotated standpoint, a separation that a joint target over poses cannot express. A circular-harmonic compatibility field represents multimodal orientation distributions, and marginal decoding first retrieves distinct position candidates before assigning orientation alternatives and reranking the resulting poses. We evaluate situation estimation by joint accuracy, requiring position and orientation to be correct simultaneously. In a controlled comparison on SQA3D using the same frozen scene representation, VantagePoint doubles the tight joint accuracy of a re-implemented situated reasoning baseline under its published recipe, from $7.8$ to $15.7$, with $9\times$ fewer trainable parameters. Orientation accuracy at $15^{\circ}$ improves by $10.2$ points at comparable position accuracy. The same formulation transfers to MSQA-ScanNet both zero-shot and after retraining. 

---
# Cultural Alignment in Large Language Models: Temporal Shifts and Version Effects Across Languages and Subcultures 

**Authors**: Tim Schlippe, Mustafa Tuna, Baskhad Idrisov, Kristina Schaaff  

**Link**: [PDF](https://arxiv.org/pdf/2612.17771)  

**Abstract**: Large language models (LLMs) are deployed worldwide and interact with users from diverse cultural contexts. Prior work has measured cultural alignment using survey-based frameworks such as the World Values Survey (WVS), showing that LLM responses can reflect cultural value patterns and vary across cultures [1]-[4]. However, less is known about whether such alignment exhibits temporal shifts and version effects across measurement points and GPT models, especially across languages and regional subcultures. We therefore examine WVS-based cultural alignment in the GPT model family as a dynamic property, using the WVS across five languages and ten regional subcultures. We evaluate GPT-4 at two time points (01/2024 and 09/2025) and compare it to GPT-3.5-turbo and GPT-5, measuring alignment as the normalized distance between LLM responses and human reference responses. Results reveal substantial temporal instability and language-dependent version effects: Between 01/2024 and 09/2025, GPT-4's distance to human reference responses increased in English (+31%) and German (+46%), while remaining stable in Spanish and Portuguese. At the same time point (09/2025), GPT-5 shows lower distances than GPT-4 across all five languages, whereas the end-to-end change from GPT-3.5-turbo to GPT-5 is mixed, improving for Spanish (-54%) but worsening for German (+70%). Alignment also varies across regional subcultures (e.g., EN-US vs. EN-GB) and cultural dimensions (e.g., Trust, Autonomy, Postmaterialism). These findings suggest that WVS-based cultural alignment estimates in the GPT model family should not be treated as fixed, since they can differ across measurement points, languages, regional subcultures, and model versions. 

---
# Diagnosing and Mitigating Uneven Response-Space Recovery in Yeast Gene-Deletion Phenotype Prediction 

**Authors**: Zheng Zheng, Yuwei Miao, Jingquan Yan, Hehuan Ma, Yuzhi Guo, Siyuan Zhang, Lin Xu, Junzhou Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.17759)  

**Abstract**: Predicting the condition-specific phenotypic effects of gene deletions in yeast is a central task in functional genomics for characterizing gene function and prioritizing unmeasured perturbations. However, these prediction tasks are commonly formulated as regression problems and optimized and evaluated using sample-averaged objectives and metrics. Such averaging can place greater emphasis on densely populated response regions while obscuring systematic prediction failures in sparsely observed but potentially informative portions of the response range. We study this problem across ten yeast phenotype datasets, multiple sequence-derived gene representations, and several predictive architectures, and find that favorable aggregate performance consistently coexists with substantially poorer recovery in few-shot response regions. We introduce Response-Space Error-Adaptive Reweighting (RSER), which allocates baseline optimization effort according to numerical response-space coverage and dynamically adapts regional weights using a smoothed response-conditioned residual profile. Across the evaluated datasets, predictive backbones, and sequence-derived representations, RSER consistently improves prediction in under-recovered few-shot response regions. We further show that these improvements extend to biologically meaningful sparse responses. Code is available at this https URL 

---
# BodyFutures: Predictive Interoception for Preserving Future Action Capacity Under Self-Induced Degradation 

**Authors**: Rahath Malladi, Rajesh K. Gupta, Tauhidur Rahman  

**Link**: [PDF](https://arxiv.org/pdf/2612.17733)  

**Abstract**: Robots do not remain the same as they act. Sustained effort heats motors, depletes energy, accumulates damage, and can gradually reduce the physical action delivered by the same command. Yet most learned dynamics models focus on how actions change the external world while implicitly treating the robot's own action interface as fixed. We ask instead whether a robot can predict how its actions will change what its body is capable of doing next. We call this predictive interoception: action-conditioned prediction of future internal body state and embodied capability. To study it, we introduce Future Action Capacity (FAC), a normalized scalar proxy for remaining capability, and BodyFutures-Bench, which augments four simulated control morphologies with usage-dependent body dynamics and capability loss. We fit an Interoceptive World Model (IWM), freeze it, and combine its predicted future-capacity cost with current-body and reserve terms in a predictive-preservation objective for subsequent policy learning. In a standardized FeverAnt comparison with 5 training seeds and 50 evaluation episodes per seed, PPO trained with predictive preservation achieves 11.5% higher task reward and 9.8% higher final FAC, increases integrated FAC by 5.1%, and reduces effort-plus-contact cost by 20.5% relative to task-only PPO. FAC also tracks independently computed delivered-torque authority across 68,921 body states ($\rho=0.847$). Finally, using 69 measured permanent-magnet synchronous motor sessions spanning 184.8 hours, an identified thermal law achieves a median rollout $R^2=0.931$ across eight held-out sessions, while IWM-style forecasts increasingly outperform temporal baselines at longer horizons. These results suggest that a useful robot model should predict what an action will do to the world and what that action will leave the body capable of doing next. 

---
# Disentanglement from Nonlinear Task Sparsity 

**Authors**: Kwanyoung Park, Kevin Frans, Pieter Abbeel  

**Link**: [PDF](https://arxiv.org/pdf/2612.17731)  

**Abstract**: In this work, we study representation learning through \emph{sparsity} of the task: each task depends on only small subset of the factors in the representation. Prior work has theoretically shown that such representations can be recovered through sparsity-aware multi-task learning. However, practical realizations have been limited to linear task heads, limiting their scalability. Extending task sparsity to nonlinear predictors is challenging because sparsity is inherently discrete and therefore difficult to optimize with gradient-based methods. To address this challenge, we propose \textbf{Disentanglement from Task Sparsity (DTS)}, a general sparsity-aware representation learning framework for recovering disentangled representations from nonlinear multi-task datasets. DTS formulates task sparsity as a task-conditioned binary masking problem, imposing sparsity only through the masking operation and allowing nonlinear task heads to learn from the masked features. Empirically, we evaluate DTS on a multi-task dataset generated following the CLEVR protocol~\citep{johnson2017clevr}. We show that DTS recovers the underlying disentangled factors from nonlinear tasks and the learned representation enables strong OOD generalization through sparse downstream task learning. Finally, our analysis shows that both the masking architecture and the sparsity objective are crucial for learning disentangled representations from nonlinear tasks. 

---
# The Arithmetic of LLM Post-Training: Merging and Distillation on a Moving Recipient 

**Authors**: Yufa Zhou, Yu Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.17722)  

**Abstract**: Post-training pipelines chain supervised fine-tuning (SFT), reinforcement learning with verifiable rewards (RLVR), and on-policy distillation (OPD), yet how an update learned along one trajectory composes with a model advancing along another remains open. On Qwen3 models from 0.6B to 8B parameters, we transfer a fixed RLVR or OPD update from one source lineage, via merging or distillation, onto successive checkpoints of a peer lineage differing only in random seed. Transferred updates stay portable across lineages and preserve their teacher's problem-level signature across both gained and lost problems. Direct addition, however, depends sharply on recipient progress: the same RLVR or OPD update improves early checkpoints while degrading mature ones as the recipient's retained own update suppresses further gains. Once direct addition turns harmful, weight averaging overtakes same-size peer distillation and matches or exceeds TIES merging, whereas distilling from a larger teacher remains competitive. Decomposing accuracy into teacher-only and recipient-only strata explains this shift: as the recipient matures, teacher-only opportunity shrinks while recipient-only capability grows, and peer distillation forfeits items that weight averaging preserves. Post-training updates thus act as state-dependent operators whose utility depends jointly on the transferred update and the recipient's current capabilities. Code and analysis data are available at this https URL 

---
# Depth Without Composition: Why Pretrained Looped Language Models Fail Latent Two-Hop Reasoning 

**Authors**: Ramraj Chandradevan, Sayontan Ghosh  

**Link**: [PDF](https://arxiv.org/pdf/2612.17704)  

**Abstract**: Dense language models frequently store two related atomic facts yet fail to combine them within a single forward pass, a discrepancy termed the compositionality gap. A prominent mechanistic hypothesis attributes this failure to insufficient remaining depth: the bridge entity is resolved too late in the forward pass for downstream layers to retrieve the second fact, as evidenced by partial repairs when late hidden states are patched back into earlier layers. Pretrained looped language models repeatedly apply a shared layer stack across R iterations, structurally routing intermediate hidden states back into earlier layers. Testing whether native depth recurrence closes this gap, we find that it does not. Across 52,827 real-fact queries and both public pretrained looped families (Ouro-1.4B/2.6B and Huginn-3.5B), additional loops raise single-hop atomic accuracy while conditioned composability fails to surpass dense baselines and drops near zero on co-occurrence-free queries. Under controlled synthetic fine-tuning on fictional facts, latent accuracy remains zero on unseen test compositions even as per-loop probing shows the bridge entity becoming progressively more decodable across loops. Causal interventions across both Ouro and Huginn establish why: each loop recomputes its prediction from prompt-prefix states rather than reusing the previous loop's last-position state, and that last-position state remains unable to drive second-hop prediction even when source-entity re-reading is masked. We conclude that current looped training recipes do not incentivize cross-loop reuse of intermediate factual states: models continue to recompute from prompt tokens across loops, and latent bridge representations, even when formed, fail to trigger the second hop. 

---
# Fast-MOSAIC: Parallel Skill-Centric Manipulation Planning via Non-Sequential Search 

**Authors**: Itamar Mishani, Mukund Krishnakumar, Oren Salzman, Maxim Likhachev  

**Link**: [PDF](https://arxiv.org/pdf/2612.17692)  

**Abstract**: Composing diverse skills enables robots to solve long-horizon manipulation tasks. Yet planning such compositions is computationally expensive, as it requires searching a vast space of parameterized skill sequences while evaluating candidate skills with a high-fidelity world model, such as a physics simulator. This leads to prohibitively long planning times, which limits the use of skill planners in online deployment. We introduce Fast-MOSAIC, a parallel skill-centric planner that distributes these evaluations asynchronously across many workers. The key insight is that in non-sequential planning, as in MOSAIC and its variant Lazy-MOSAIC, different parts of a plan can be evaluated without waiting for one another. In sequential planning, each skill starts from a state that earlier skills produce, so a plan of L skills needs L evaluations in sequence, however many workers are available. In non-sequential planning, generators can produce behaviors from sampled states and connectors link them, so the number of evaluations in sequence need not grow with L, and added workers can shorten planning time even on long horizons. Exploiting this structure, Fast-MOSAIC decouples plan construction from skill evaluation to sample skills, evaluate them, and validate candidate plans in parallel. On simulated cluttered manipulation tasks, Fast-MOSAIC achieves significant speedups over baselines while solving more tasks, often reducing planning time from dozens or hundreds of seconds to a few seconds. On a physical robot, this enables online full-horizon planning and replanning during execution in response to perception updates. Visit this https URL. 

---
# Localized Uncertainty in LLM-Generated Code: Hidden-State Signals for Hallucination Detection 

**Authors**: Yuzhe Ou, Yifan Zhang, Tianhao Wang, Leyang Zeng, Ryan Juramongkol, Haipeng Cai, Feng Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.17685)  

**Abstract**: Response-level uncertainty can flag unreliable code generated by foundation models, but assessing code quality also requires locating faulty regions. We study block-level hallucination detection by assessing aligned description--code blocks in step-wise solutions. CodeLUP trains lightweight supervised probes on hidden states from frozen large language models (LLMs) and compares them with training-free baselines. Our primary evidence comes from target-domain transfer: configurations selected by area under the precision--recall curve (AUPR) on the source-domain in-distribution (ID) test partition are applied unchanged to each target, without using target labels for selection. Across three reported Python cross-dataset directions, CodeLUP achieves the highest target AUPR among the methods compared in 12 of 16 cases (75.0%). On non-reasoning backbones, it does so in 11 of 12 cases (91.7%), with a median relative improvement of 34.7% over the best baseline; results on reasoning-oriented backbones are mixed. It also achieves the highest average AUPR in both reported Python-to-C++ directions. The same ID test partition is used for configuration selection and reporting; on this partition, the selected probes lead in 27 of 28 backbone--dataset settings (96.4%), with a median relative improvement of 59.7% over the best baseline, but these ID results may be optimistic. Exploratory analyses most often favor LightGBM with code-span pooling at mid-to-late layers. Reusing hidden states from one generation pass requires much less scoring time than sampling-based alternatives. The anonymous artifact record is available at this https URL. 

---
# Beyond Detection: How Reliable Are LLMs in Android Malware Analysis? 

**Authors**: Ozlem Ceviz, Sena Cakirli, Ali Deveci, Sevil Sen  

**Link**: [PDF](https://arxiv.org/pdf/2612.17683)  

**Abstract**: Large Language Models (LLMs) have demonstrated strong capabilities in code analysis and understanding, yet their reliability across different Android malware analysis tasks remains insufficiently understood. To investigate this systematically, we evaluate seven open-source LLMs spanning security-specific, code-oriented, and general-purpose models under four prompting strategies. Our evaluation uses 105 Android malware applications with class- and method-level annotations and examines malware detection, method-level localization, data leakage analysis, and MITRE ATT&CK alignment. The strongest model--prompt configuration is further evaluated on 4,000 AndroZoo applications to assess APK-level generalization. Meta-Llama-3-70B achieves up to 89.2% class-level accuracy and 97.17% APK-level accuracy. Across prompting strategies, however, method-level localization reaches at most 25.1%. Overall, our findings show that strong malware detection does not necessarily translate into equally reliable localization and behavioral analysis. We refer to this discrepancy as the MalMIRAGE effect, which highlights the need for validation of LLM-generated security evidence. 

---
# From Performance to Decision: Evaluation, Not Architecture, Drives Virtual-Screening Conclusions 

**Authors**: Marvellous O. Ajala  

**Link**: [PDF](https://arxiv.org/pdf/2612.17675)  

**Abstract**: Machine-learning virtual screening is routinely judged by accuracy and ROC-AUC on randomly split data, producing two recurring narratives: that deep learning outperforms simple baselines, and that severe class imbalance makes screening models useless. We investigate both narratives rigorously for antimalarial activity prediction on the ChEMBL dataset under a strict structural split. We compare seven classical classifiers over two molecular representations with a pretrained chemical transformer (ChemBERTa-2) and three graph neural networks (GCN, GAT, MPNN), using multi-seed repeats, bootstrap confidence intervals, class-weighted training, enrichment metrics (EF, BEDROC, recall@k), simulated screening campaigns, imbalance sweeps, learning curves, and a random-vs-structural split comparison. Three findings emerge. First, by ROC-AUC neither simple nor deep-learning models dominate: descriptor-based Random Forest, MLP, and XGBoost (AUC $\approx 0.68$) and the pretrained transformer ChemBERTa (0.683) form a statistically indistinguishable top cluster. This AUC-level tie, however, does not extend to the screening metrics (EF@1\%, BEDROC and top-1k purity). Second, class weighting raises recall $1.2$--$60\times$ among models with non-zero unweighted recall with $|\Delta \mathrm{ROC\text{-} AUC}|$ $\le 0.02$ loss in every model family, showing that the apparent ``catastrophic recall'' reflects default-threshold, unweighted evaluation rather than model failure. Third, ranking translates into usable screening value: top-1\% enrichment reaches $5.5\times$, and a simulated screen recovers 5\% of all actives by testing $\sim$1,000 compounds at $\sim$96\% top-1k purity. Accuracy is uninformative (all models sit at the 0.827 majority floor) and random-split over-optimism is modest up to +0.054 AUC (and slightly negative, $\text{-}0.014$ for XGB-desc). The failure mode is the evaluation, not the models. 

---
# From Patient Journeys to Medical Evidence Graphs - Optimizing Clinical Question Answering with Structured Memory 

**Authors**: Bhargav Shandilya, Ashkan Jeddi, Mariyam Amir, Mohammadmahdi Shokri, Saman Zarandioon  

**Link**: [PDF](https://arxiv.org/pdf/2612.17673)  

**Abstract**: Medical research often requires reconstructing a patient's journey from unstructured clinical notes. The evidence is scattered across many notes, and it must be connected across diagnoses, treatments, and outcomes. Previous work like TRU-PULSE (arXiv:2611.36310) answers such questions with an agentic system made of two agents. A Search agent finds candidate patients, and a Research agent reads their notes and writes an answer with citations. However, the system starts from scratch for every question. We add a structured memory to this system. The system first answers a set of related warm-up questions. During these, the Research agent runs in a new scribe mode and records what it found. It writes four kinds of memory: notes, patients, cohorts, and past investigations. Each memory is linked to the clinical notes it came from. When a new question arrives, the system reads memory first. It searches the original notes only for evidence that memory lacks. On population questions with verified patient lists from the Patient Journey Insight Benchmark, memory raised patient-level F1 from 0.489 to 0.585. It also cut median answer time by 61% and token use by 63%. Memory also reduced answer time and token use on a synthetic dataset of 321 patients and the LongHealth clinical QA benchmark compared to the original Search-Research system, all while maintaining the overall accuracy of the synthesized answer. 

---
# ObjBridge: Bridging Object-Level Language-3D Models to Text-to-Scene Retrieval 

**Authors**: Tengjia Kang, Fanghui Sun, Jilong Zhang, He Hao, Ying Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.17656)  

**Abstract**: We describe ObjBridge, a training-free framework designed to bridge object-level language-3D models to text-to-3D scene retrieval (T3SR). Although pretrained language-3D models provide strong text-object correspondence, directly applying them to scene retrieval is nontrivial because their object-centric representations operate at a different granularity from scene-level retrieval and cannot capture holistic scene relevance alone. Existing T3SR methods mainly rely on global text-scene matching, leaving fine-grained object evidence only implicitly represented. To bridge this gap, we introduce an object-to-scene evidence lifting mechanism that transforms the strongest language-object correspondences from complementary context-preserving and target-focused query views into scene-level relevance. The resulting localized evidence is then integrated with holistic global retrieval scores over the complete gallery, enabling object-centric foundation-model knowledge to refine scene retrieval without retraining. With seven global retrievers and two text encoders, ObjBridge improves Rsum in all 56 reported settings, raising the macro average from 66.37 to 84.56. Object-level foundation-model features provide complementary evidence across the evaluated retrievers. 

---
# RGB vs. Landmark Based Deep Learning for Word Level ASL Recognition 

**Authors**: KaiJun He, Yaw Ofori-Addae, Emma Park, Shi Ming Chung, Alhassan S. Yasin  

**Link**: [PDF](https://arxiv.org/pdf/2612.17634)  

**Abstract**: Word-level sign language recognition from video is a prerequisite for practical sign-to-text tools, yet it remains difficult because signs are dynamic, signer-dependent, and recorded under highly variable conditions. We investigate word-level American Sign Language (ASL) recognition from short clips of the MS-ASL dataset using two deep-learning pipelines that differ in their input representation: an appearance-based CNN-LSTM that couples a pretrained ResNet-18 frame encoder with a recurrent temporal model over raw RGB frames, and a landmark-based MediaPipe-LSTM that first extracts 21 three-dimensional keypoints per hand with the MediaPipe Hand Landmarker and then models the resulting 126-dimensional trajectories with an LSTM. Both pipelines operate on fixed-length sequences of 32 uniformly sampled frames and are evaluated first on five and then on ten ASL classes. In the five-class setting, the CNN-LSTM reached 85.71% test accuracy and the MediaPipe-LSTM 94.6%; in the ten-class setting, the CNN-LSTM reached 60.27% and the MediaPipe-LSTM 73.5% (72.5% balanced accuracy). Three CNN-LSTM ablations, attention pooling, layer normalization with partial fine-tuning, and a capacity-matched recurrent model, did not consistently improve on the baseline. In a webcam prototype, MediaPipe feature extraction required roughly 30-40 ms per frame versus 70-80 ms or more for the CNN encoder, although both systems streamed at a similar 7-8 frames per second. The results expose a trade-off between the richer visual context retained by RGB features and the compactness and interpretability of landmark features. Because the two pipelines applied different clip-level quality filters and were therefore evaluated on different test sets, the accuracy gap should be read as indicative rather than as a controlled comparison. 

---
# Physics First Exam: Can Frontier Agents Complete Foundational Physics Experiments? 

**Authors**: Zhengzhou Cai, Yuxin Chen, Jiazhou Xu, Shugui Liu, Rui Wang, Xierui Song, Xiangnan He, Xiang Wang, An Zhang, Tat-Seng Chua  

**Link**: [PDF](https://arxiv.org/pdf/2612.17605)  

**Abstract**: Physics advances through two complementary pillars: theory and experiment. Existing efforts to evaluate large language model (LLM) agents for physical law discovery largely focus on the theoretical pillar, where agents solve textbook problems or infer governing equations from pre-collected data. Those that involve experiments typically rely on idealized simulators accessed through programmatic interfaces, leaving unexamined whether frontier agents can conduct a physics experiment under real-world constraints. To fill this gap, we introduce Physics First Exam (PFE), a benchmark of 110 foundational experiments from five disciplines, each reconstructed as an interactive 3D laboratory driven by code. PFE reconstructs each laboratory with visual, physical, and interaction fidelity: the laboratory reproduces the appearance of real apparatus, evolves under its governing laws with realistic measurement errors, and is operated solely through a unified visual interface without privileged access. Given only an experimental goal, agents must therefore carry out the entire experimental procedure themselves, from designing the experiment to obtaining a reliable measurement. In selected laboratories we further alter known physical constants, so that target quantities must be measured and cannot be recalled from textbook knowledge. Across nine frontier model-harness pairs, even the strongest configuration, GPT-6-Astra with Codex, completes only 50% of the experiments, while all open-weight models remain below 12%. Failure attribution further shows that weaker models fail mainly at visual perception and embodied control, whereas stronger ones fail at experimental practice, most often by leaving measurement errors uncorrected. These results indicate that reliable experimentation under real-world constraints, a prerequisite for discovering physical laws, remains beyond current agents. 

---
# Evaluating Parallelism Strategies in LLM Inference via Performance Modeling and Benchmarking 

**Authors**: Prajwal Singhania, Emir Gencer, Abhinav Bhatele  

**Link**: [PDF](https://arxiv.org/pdf/2612.17570)  

**Abstract**: Large language models (LLMs) are increasingly important for agentic and scientific computing workflows. With large open-weight models exceeding the aggregate HBM capacity of a single GPU-based node, inference deployments often span multiple nodes over heterogeneous interconnects. Choosing the appropriate parallelization strategy is crucial for efficient hardware utilization and optimal performance. However, this is challenging because the configuration space grows combinatorially and the compute, memory, and communication bottlenecks vary across inference phases, workloads, and model architectures. Consequently, multi-node inference performance remains poorly characterized on current-generation HPC systems. Our work addresses this gap by conducting a large-scale empirical study of multi-node LLM inference on two TOP500 supercomputers. Using vLLM, we evaluate combinations of tensor, pipeline, data, and expert parallelism for dense and mixture-of-experts models across a range of workloads. We develop a performance model based on KV-cache capacity and communication costs to explain the empirical trends. The results reveal the key throughput and latency bottlenecks, which we distill into observations that guide HPC and ML researchers deploying LLM inference. 

---
# Mix Once, Learn Together: Budgeted Latent Mixing for One-Shot Federated Learning 

**Authors**: Ripu Daman Singh Bankawat, Bikash Santra  

**Link**: [PDF](https://arxiv.org/pdf/2612.17569)  

**Abstract**: One-shot federated learning aggregates client information in a single communication round. Compact feature summaries reduce transmission costs but may omit information useful for classification. We propose FedLatMix, a generator-free framework combining budgeted latent mixing with knowledge distillation. Clients train affine classifiers on normalized frozen-encoder features and transmit sampled feature midpoints with classifier parameters. The server generates source-client soft targets and trains a global classifier through confidence-weighted distillation, without public proxy data or synthetic-example optimization. Across six datasets, three CNN encoders, and three heterogeneity levels, FedLatMix achieves the highest mean accuracy in 48 of 54 settings against three statistical baselines. On CIFAR-100 with ResNet-18 under severe heterogeneity, it reaches 67.17%, exceeding the strongest of these baselines by 10.59 percentage points. Controlled comparisons show that randomized interpolation approaches unmixed-transfer accuracy, while fixed midpoints reduce measured information leakage at an accuracy cost. Non-private FedLatMix remains vulnerable to membership inference; optional differential privacy extensions quantify additional privacy--utility trade-offs. 

---
# Benchmarking and Improving Robot Policies under Timing Shifts of Uncontrolled Partners 

**Authors**: Hyeongmin Lee, Seonghu Jeon, Sunghwan Hong, Jaeyoon Jung, Suhwan Choi, Jin Hyeon Kim, Seungryong Kim, Yunsung Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.17541)  

**Abstract**: A robot arm that works with an uncontrolled partner, such as another robot or a person, must keep pace with that partner. We ask whether a policy learned from demonstrations can keep pace with a partner whose timing differs from that of its demonstrations. To find out, we introduce CollaParte, a benchmark built from bimanual demonstrations in which the two arms no longer share one policy. The learned policy controls only the left arm, and the right arm moves on its own as the partner. The partner keeps its role and trajectory but changes its timing by pausing or by moving slower or faster. We find that the success rates of current policies drop sharply under these changes. When the partner takes a long pause at a point where the left arm must wait for it, as in a handover, the success rate of $\pi_{0.5}$ falls from 46% to 10%. Yet the same policy recovers its full 46% success if held still until the partner is ready. The policies know what to do, but not when. They follow the timing of their demonstrations rather than their partner's. We trace this to action leakage in action chunking. While a policy waits, the chunk of actions it learns to predict already contains the departure that follows the wait, so it learns to guess when to move on instead of waiting for its partner. We propose Fermata, three simple remedies that prevent early departures: they replace the leaked departure with the held waiting pose, mask it from the loss, or hold the left arm with a learned wait detector. Each remedy more than doubles the success rate of $\pi_{0.5}$ under long pauses, from 10% to between 27% and 34%. On a physical bimanual robot, replacing this departure with the held waiting pose raises success under an 8 s pause from 22% to 50%. 

---
# GLSense: Continual WiFi Sensing under Activity and Domain Changes 

**Authors**: Zhiyong Zheng, Ke Xu, Jiangtao Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.17504)  

**Abstract**: WiFi sensing has emerged as an important sensing technology with broad applications in real-world scenarios. Practical deployments require models to adapt to intertwined activity and domain changes, which may occur simultaneously within a learning stage, without suffering from catastrophic forgetting. To address this challenge, we propose GLSense, a continual WiFi sensing framework that separates domain adaptation from activity expansion. Motivated by the inherent separability of WiFi sensing domains, GLSense assigns each domain a dedicated analytic expert consisting of a learnable projection layer constructed using Redundancy-Aware Task-Aligned Projection (RTAP) and a recursive least squares (RLS) classifier. The RTAP module constructs a domain-specific projection space by selecting informative basis nodes while discouraging redundant responses. The RLS classifier enables efficient closed-form updates for sequentially arriving activities, yielding a solution equivalent to joint training on all observed data. Extensive experiments demonstrate that GLSense achieves superior performance compared to state-of-the-art methods in continual WiFi sensing under intertwined activity and domain changes. 

---
# CaLM: A Couinaud-aware Liver Model via Global-Regional Factorization and Multi-Landmark Perihepatic Control 

**Authors**: Duojie Chen, Yunhao Liu, Junhan Liu, Yufei Xu, Jing Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.17501)  

**Abstract**: Intraoperative guidance and robotic perception require an up-to-date model of the patient's entire liver, yet only part of its surface is typically observed during surgery. Inconsistent anatomical correspondence across patients makes segment-specific variation difficult to learn, while coupled shape parameters make it difficult to fit an observed segment without deforming its neighbors. We introduce CaLM (Couinaud-aware Liver Model), a liver-centered parametric anatomy model for whole-liver reconstruction and independent control of individual Couinaud segments. Semantic-aware deformable mesh registration (SA-DMR) establishes a shared mesh topology with consistent Couinaud labels across patients. On this mesh, CaLM first learns deformation modes confined to individual segments, then models global shape and residual detail from the remaining variation. CaLM represents vessel and bone poses relative to the liver and models gallbladder attachment separately from intrinsic shape. A joint population prior captures correlations among liver shape parameters to infer unobserved anatomy from sparse observations. On CT-derived surfaces from 1,323 held-out patients, with 10% of vertices observed, the joint prior achieves an RMSE of 5.06 mm in unobserved regions, compared with 10.32 mm for a diagonal prior. For targeted updates, fitting only the seven parameters of a selected segment reduces its RMSE from 10.31 mm for the unadjusted template to 4.72 mm while leaving all vertices outside that segment fixed. With 150 shape parameters in each model, full-surface RMSE is 2.57 mm for CaLM and 2.33 mm for whole-liver this http URL code and model will be made publicly available at this https URL. 

---
# Beyond Cryptographic Vulnerability: The Economic Limits of Quantum Attacks on Bitcoin 

**Authors**: Yan Tao, Xiaoran Cai, Yunyu He, Claudio J. Tessone  

**Link**: [PDF](https://arxiv.org/pdf/2612.17500)  

**Abstract**: Quantum computers capable of breaking elliptic-curve signatures of Bitcoin are often viewed as a major security threat. However, cryptographic capability does not necessarily translate into economic incentives to attack. This paper develops an economic model of quantum on-spend attacks to examine how computation costs, transaction values, and network confirmation delays shape attack profitability. We demonstrate that, even when the Bitcoin supply is treated as the potential prize, the profitability window on an honest network remains limited to approximately three to five and a half hours across a range of machine costs. Network-level transaction withholding can extend this window, while payment splitting can reduce profitable attack opportunities. These findings highlight the distinction between cryptographic vulnerability and economic exploitability: the ability to break signatures of Bitcoin does not necessarily make attacking the network economically worthwhile. 

---
# Scaling Engineering Judgment at Roblox: Building Safe Autonomy into AI Code Review 

**Authors**: Kushan Mehta, Andrew Swerdlow, Sepideh Setayeshfar, David Rahn  

**Link**: [PDF](https://arxiv.org/pdf/2612.17494)  

**Abstract**: AI coding agents are making software dramatically cheaper and faster to write, shifting the engineering bottleneck from generating changes to knowing which ones to trust. That challenge is especially acute at Roblox's scale, where every change ships toward a live platform serving 138 million daily active users, millions of creators, and infrastructure moving over 18 trillion messages a day.
To meet that challenge, we built our AI code review agent as a platform that lets every team encode its own standards and risk boundaries, scaling their engineering judgment to every pull request. It has since reviewed more than 400,000 pull requests spanning more than 350 million lines of code, and it now performs over 30,000 reviews every week across thousands of repositories. Engineers act on 73% of its findings, 91% of its clean sign-offs hold up, and it has autonomously landed more than 15,000 pull requests under engineer-defined guardrails. In this paper, we share what we learned along the way: how we measure review judgment rigorously, adapt an AI reviewer across diverse codebases, separate code correctness from blast radius to govern autonomous merges safely, and engineer the serving stack to cut average review cost by more than 86% while improving median latency 3x. 

---
# On-Device Adaptation of Whisper to East African Accented English for an Offline Personal Assistant 

**Authors**: Joseph Walusimbi  

**Link**: [PDF](https://arxiv.org/pdf/2612.17480)  

**Abstract**: Speech recognisers trained mostly on Western English make many errors on East African accented English, and offline phone assistants cannot fix this with larger models. We adapt English-only Whisper tiny, base and small models in two steps, first to the accent and then to the individual user, and run the second step on the phone. On the East African subset of AfriSpeech-200 (eight accents, 83 unseen test speakers) we report dataset issues that change conclusions: recordings duplicated across splits, read-aloud punctuation that the references omit, and glued words. A LoRA adapter on this http URL lowers word error rate from 0.279 to 0.169, better than a full fine-tune of whisper-medium, but raises LibriSpeech error from 0.036 to 0.055; halving the update before merging removes the forgetting and lowers accented error to 0.153. For the user, the assistant enrols the voice from five minutes of read sentences and trains a personal adapter on the device, with a backward pass written in this http URL's tensor library whose gradients match PyTorch. On ten held-out speakers this lowers this http URL error by 3.4 percent relative on top of the accent model, and from 0.329 to 0.202 on the stock model for all ten; twelve held-out sentences decide whether the personal model is used. In a first on-device enrolment, word errors on those sentences fell from 22 to 10 of 109. A wake-word detector for the assistant's name makes 0.53 false accepts per hour on held-out East African speech at 89 percent recall. The models run unchanged in this http URL after quantisation; on a 2017 phone the adapted this http URL is more accurate than stock this http URL at half its latency. 

---
# When High Accuracy Misleads: Unequal False-Positive Risk and Bias in AI-Text Detection 

**Authors**: Muhammad Islam, Muhammad Yousaf Rehman  

**Link**: [PDF](https://arxiv.org/pdf/2612.17477)  

**Abstract**: AI-text detectors are increasingly studied for educational assessment. Of their two errors, one falls on the student: a false positive, where authentic work is marked as AI-generated. Detectors are judged by overall accuracy, which counts the mistakes but not who they fall on. We examine this with PROBE (Protocol for Robustness and Bias Evaluation), holding out one of 15 topics at a time from 44{,}861 student assignments and scoring only the topic withheld. Every verdict is joined to the grade an independent rater gave the same work. False-positive rates on authentic writing then rise at every step, from 0.92\% at grade 1 to 5.18\% at grade 6, a 5.6-fold difference. The most highly graded writing carries the greatest risk of being wrongly flagged. Within grade bands, flagged work carries denser formal discourse markers than passed work, consistent with the detector responding to formal register rather than grade itself, though our design does not establish it. These detectors look strong by conventional measures, averaging 98.11\% and 98.18\% on the unseen topic. Yet an authorship-blind control counting only word frequencies averages 98.88\%, so accuracy alone does not establish authorship detection. High aggregate accuracy can therefore coexist with unequal false-positive risk, and evaluation for educational use should report how errors are distributed across students, not accuracy alone. Corpus, code and per-fold results: this https URL 

---
# SynthDocQA: Infinite Ground Truth for File-Grounded Enterprise LLM Evaluation 

**Authors**: Arijit Banerjee, Anush Sankaran, Tanujay Saha, Pamela Bhattacharya  

**Link**: [PDF](https://arxiv.org/pdf/2612.17476)  

**Abstract**: Static PDF question-answering benchmarks that measure an LLM's capability to understand enterprise documents have a shelf life. Once released, they are memorized, leaked into training data, become stale, and over-fit within a release cycle. Our research aims to stop shipping one more static corpus and ship the benchmark generator instead. In this paper, we introduce SynthDocQA, a reproducible pipeline that generates synthetic, enterprise-style PDF benchmarks on-the-fly. In our approach, a document intermediate representation (IR) factorizes each document into five independent axes, enabling controllable generation of diverse and structurally complex content. To approximate enterprise appearance, we combine layout templates distilled from 201,834 real enterprise PDF document pages. Using SynthDocQA, we provide a reference benchmarking dataset: 100 PDF documents, 2,451 pages, and 9,798 QA records across 41 enterprise domains, produced without any human annotation effort. The same corpus can be used to evaluate three different research problems: (i) document QA for LLMs and VLMs, (ii) PDF parser fidelity, and (iii) intrinsic dataset quality. Across 14 models with multi-judge scoring, the best reported mean QA accuracy is 55.4% with ground-truth Markdown as input and 56.8% with rendered PDFs as input, distinguishing reasoning over structured text from end-to-end document understanding. When this snapshot saturates, the next harder slice is one configuration change away. 

---
# Language Reshapes Experiential Learning in Humans and Machines 

**Authors**: Ellen Su, Divya Srinivasan, Mark K. Ho, Todd M. Gureckis  

**Link**: [PDF](https://arxiv.org/pdf/2612.17475)  

**Abstract**: Humans acquire knowledge through two profoundly different routes: explicit instruction through language, and implicit experience accumulated through action. How these sources reconcile to guide decisions is poorly understood. To study their integration, we introduce the Instructed Bandit Tasks (IBT), eight sequential decision-making problems in which participants earn rewards while given natural-language hints conveying partial information about the task environments. Across two large (N=337 and N=300) behavioral experiments, linguistic hints improved performance and systematically reshaped choice trajectories. We propose modeling these effects with a hierarchical Bayesian RL agent, which treats language as a probabilistic constraint over beliefs, and compare it against Centaur, a language model fine-tuned on human behavior. Both models predicted which hints improve learning, and Centaur additionally reproduced when language hurt performance or lost its benefit under additional experience. Their complementary strengths suggest that normative and data-driven cognitive models can together capture the nuances of human learning. 

---
# Selective Tool-Context Calibration for MCP Agents 

**Authors**: Toshiaki Sota, Mitsuhiro Nakayama, Takehiko Yamaguchi, Michiaki Tatsubori  

**Link**: [PDF](https://arxiv.org/pdf/2612.17474)  

**Abstract**: Zero-intervention Model Context Protocol deployments expose the full tool pool with original descriptions, but small open-weight LLMs struggle with large distracting pools, and full-pool prompting is costly or infeasible. We study selective tool-context calibration for frozen small LLMs: a training-free, accuracy-only calibration gate replaces an axis's fixed default only when the calibrated choice's advantage is statistically supported out-of-fold (query-level lower confidence bound, nested leave-one-case-out). On extended MCPToolBench++ (685 tools; pools 32-256; eight local small LLMs), the verdict is asymmetric: the retriever configuration (dense, lexical, hybrid fusion, local-LLM query expansion), selectable by gold-tool recall without target-LLM generations, passes, while generation-based context-assembly calibration (retrieval depth K, description variant v) fails at every granularity, also post hoc under a uniformly re-authored corpus. 

---
# BIAS-LL: Understanding Bias in Legal Natural Language Processing 

**Authors**: Xinyu Hu, Steven H. H. Ding, Shaocong Xie, Feifan Li, Jun Meng  

**Link**: [PDF](https://arxiv.org/pdf/2612.17473)  

**Abstract**: Bias in legal natural language processing (NLP) can distort factual assessments and reinforce unfair treatment in decisions affecting fundamental rights. Existing reviews of NLP and legal applications have not systematically examined how research objectives, reference standards, and legal settings jointly shape the interpretation of bias findings. We present a scoping review of 32 studies between 2017 and 2026, and introduce BIAS-LL, a five-dimensional framework that connects bias characterization, implementation methods, assessment, stated implications, and legal language data through research on bias in NLP technologies and legal ecosystem. Our review identifies reliance on historical reference labels, heterogeneous bias measures, and mitigation outcomes that vary across attributes and criteria, highlighting why task performance alone cannot establish bias reduction or fairer legal treatment. These findings motivate a research agenda focused on legally grounded bias definitions, comparable evaluation, and human-AI workflows to better understand how model outputs influence legal decisions and affected communities. 

---
# Language Models Demand New Computer Science 

**Authors**: Chang Yang, Xinrun Wang, Shuxin Li, Qinggang Zhang, Huachi Zhou, Zhuoyi Lin, Bo Li, Xiao Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.17472)  

**Abstract**: The emergence of large language models (LMs) as versatile problem-solving systems marks a paradigm shift comparable to the advent of digital computers. Traditional computer science provides theoretical foundations for understanding computational processes through complexity theory, algorithms, and formal methods, this position paper argues that language models require their own distinct theoretical framework, termed as Computer Science of Language Models (CSLM). We identify seven fundamental differences between traditional computing and language model: 1) the propose-solve-verify triad versus the solving-verifying dichotomy, 2) token-based rather than operation-based computation, 3) probabilistic reliability with hallucinations rather than deterministic correctness, 4) native multimodal understanding beyond pixel-level processing, 5) general-purpose capabilities versus problem-specific algorithms, 6) essential two-stage training-inference processes, and 7) inherent knowledge. We argue these differences necessitate new theoretical frameworks, complexity measures, and evaluation methodologies. Then, we define the token complexity as the core concept in CSLM, treating the tokenizer as part of the system, and discuss connections to existing research in scaling laws, memory systems, tool use, and fine-tuning, while identifying critical open questions about LM-complete problems, reliability bounds, emergence phenomena, and multimodal complexity. Drawing parallels to complexity theory's 50-year development, we present a 5-year research roadmap (2026-2030) to build the CSLM for transforming LM development from empirical scaling to principled engineering with rigorous theory and our understanding about the problems, LMs and their relationships. 

---
# FitKV: Fitting the KV Cache Budget to Each Inputfor Long Context Inference 

**Authors**: Paul Trust  

**Link**: [PDF](https://arxiv.org/pdf/2612.17470)  

**Abstract**: The key value (KV) cache of a large language model (LLM) dominates memory in long context inference. Eviction methods shrink it by keeping the same number of tokens for every input, although how much an input needs varies widely. We ask whether this budget can be set per input without training, and propose FitKV, which reads how strongly the final prompt queries agree on where to attend and sets a budget between a user given minimum and the full prompt. On ten long context datasets, from NarrativeQA and HotpotQA to TREC and PassageRetrieval, FitKV improves on the best fixed budget baseline in ten of twelve settings, and with a minimum of 128 tokens it stays within 0.6 points of the full cache on question answering with Qwen2.5 models, where the best baseline loses 4 to 7 points. The budgets that FitKV assigned show why: it keeps 65 to 87% of the prompt, and a fixed budget of 2,048 tokens comes within 0.5 points of its accuracy, so the gain reflects a larger cache and not a better allocation. The agreement signal varies little between inputs and does not track the cache that an input needs. Code is available at this https URL. 

---
# Text-Enhanced Mask Probability Optimization for Long-Horizon Span-to-Span Attribution 

**Authors**: Zihan Gu, Tianyi Ma, Hua Zhang, Lulu Zhao, Wenbo Su, Yue Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.17469)  

**Abstract**: Auditing language models that answer from text far earlier in the sequence requires tracing a generated span to the earlier text it depends on, which may lie in a long prompt or in the response itself, far from the span being explained. We formulate this as "long-horizon span-to-span attribution": the effect of intervening on selected source spans on a fixed later target span, with all other recorded text held unchanged. Propagation-based methods score sources from internal computation and need differentiable or architecture-specific access, while perturbation-based methods measure the target directly but face a combinatorial search whose cost grows with the source. We propose TEMPO (Text-Enhanced Mask Probability Optimization), a black-box method that optimizes a probabilistic mask over source units against the target's likelihood under sampled interventions and decodes the result into a complete ranking across deletion budgets. The decoder uses word and clause structure together with the learned mask probabilities, preserves the best searched set at the search budget, and issues no further model queries, so the number of forward passes is fixed regardless of input length or source--target distance. On four task families spanning retrieval, multi-hop reasoning, mathematical continuation with injected errors and counterfactual multiple choice, TEMPO attains the highest deletion AUC on every task and leads all macro-average faithfulness metrics against seven baselines, at lower cost than the strongest of them. The experiments also show that faithfulness and recovery of annotated evidence diverge: the recall leader changes by task, and a query-matching variant of our pipeline raises reference recall while lowering deletion AUC, indicating that behavioral dependence and annotation agreement must be evaluated separately. 

---
# Millrace: Efficient Pipelined Training for Speculative Decoding 

**Authors**: Si Shen, Chen Chen, Hao-Yuan He, Jiajie Huang, Pengfei Liu, Tingxuan Han, Jiaqi Zheng, Runzhou Liu, Xinqi Li, Zhongzhe Hu, Zhenhua Dong, Guihai Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.17468)  

**Abstract**: Speculative decoding accelerates large language model inference by using a smaller draft model to propose tokens for the larger model to verify in parallel. Modern drafts learn from the larger model's intermediate features, making their training cost depend on how these features are prepared and delivered. Storing all features for 250B tokens requires 7.68 PB with a 92B model, yet preparing them during training can leave trainers waiting for complete inputs. We present Millrace, a streaming system based on the observation that record selections and reuse can be known before expensive feature computation. Replaying the configured sampler ahead of execution exposes immediate demand and retention value while preserving its selections. This lets the system prepare features for upcoming inputs and retain frequently reused features in fast memory, reducing repeated reads and recomputation. An independent pool of high-bandwidth memory (HBM) Relay workers decouples shared features from producer buffers and delivers the required feature ranges into training inputs. Using this demand, Millrace chooses retention versus reconstruction, schedules contending operations jointly, and compares device partitions as training stages change. For Qwen3-8B, Millrace reduces the time spent on feature preparation and draft training by 40.5-57.6% across 8K-32K compared with the fastest baseline. A 4,432-step production run with a 92B feature producer demonstrates sustained draft training. 

---
# Certified Semi-Infinite Peak-Constrained Least-Squares Design via Mahalanobis Band Screening 

**Authors**: Haijie Yang, Yixuan Dong, Fuji Yang, Bingo Wing-Kuen Ling  

**Link**: [PDF](https://arxiv.org/pdf/2612.17456)  

**Abstract**: Peak-constrained least-squares (PCLS) design--of FIR filters, antenna-array beampatterns, and mask-constrained systems--is a semi-infinite program: the peak specification must hold at every point of a continuum of frequencies or angles. Universal practice discretizes the continuum into a dense grid and solves a finite quadratic program (QP). We show this is unsound: a standard FIR PCLS design whose 15N-point grid solution satisfies every grid constraint can violate the stopband specification between grid points; increasing the density to 200N still does not restore feasibility, and no grid is self-certifying. The only existing exact alternative, an interval sum-of-squares (KYP) semidefinite program, restores the guarantee but carries O(M^2) semidefinite variables and does not scale. We resolve this tension with Mahalanobis band screening: a coarse-grid QP plus a feasibility-restoring exchange yields a continuum-feasible point whose Mahalanobis safe ellipsoid provably contains the semi-infinite optimum; an exact per-band certificate--computed by Chebyshev colleague rootfinding on a trigonometric polynomial--then proves that entire frequency bands are inactive at the optimum, collapsing the design to a tiny reduced QP. We prove the Mahalanobis ellipsoid is the tightest quadratic safe region, and show the certificate is possible only in this geometry: for cosine-structured PCLS the spherical (GAP-Safe) radius is provably (nobj/2 + mu)/mu ~ 10^3-10^4 times too large. Experiments on FIR and multiband designs and a ULA beamformer give certified-optimal designs at grid-QP cost--up to 48x faster than the exact KYP-SDP and faster than the uncertified dense grid at large order. 

---
# The Agentic Task Ecosystem: A Supply-Side Record of Agentic Automation 

**Authors**: Zanele Munyikwa, Campbell Lund, Thomas Euyang, Aidan Peppin, Marzieh Fadaee  

**Link**: [PDF](https://arxiv.org/pdf/2612.17438)  

**Abstract**: Large language models increasingly use external tools to act on digital systems, but there is little systematic evidence about which kinds of work developers are making available to them. We present the Agentic Task Ecosystem (ATE), a tagged, open dataset of 694,411 deduplicated tools from 123,069 public MCP server listings. As a supply-side measure, ATE is an early signal, both preceding and complementary to evidence on AI exposure and usage data. To build ATE, we combine top-down matching to O*NET tasks with a bottom-up taxonomy of the full corpus to study both where agent tooling is emerging and how developers are defining work for machines. Under our strict matching standard, only 2.6\% of tools map cleanly onto a complete O*NET task. The bottom-up taxonomy shows what this match rate leaves out. Some categories represent task components, while others span or bundle several recorded tasks. A small set describes work with no O*NET precedent, much of it involving the management of agents. Throughout, the units that describe human work (task statements) and machine work (tool descriptions) do not align: machine-performable units arrive both finer and coarser than recorded tasks. Task-level exposure measures therefore bound automation activity rather than count it. Across 178 occupations, we find that matched tasks fall near the midpoint of an occupation's expertise distribution on average, and the amount of tool coverage does not predict where they fall. However, this average conceals differences across occupational groups. Tools reach relatively specialized tasks in computing and healthcare occupations and relatively routine tasks in production and legal occupations. Further analysis suggests that tools reach further into specialized work when working with digital information is central to an occupation's expertise. 

---
# Operational HPC lessons learnt training the Tessera geospatial foundation model series 

**Authors**: Zhengpeng Feng, Mark T. Elvers, Sadiq Jaffer, Michael W. Dales, Malcolm Scott, Pedro Sousa, Will Tebbutt, Richard E. Turner, David A. Coomes, Srinivasan Keshav, Anil Madhavapeddy  

**Link**: [PDF](https://arxiv.org/pdf/2612.17421)  

**Abstract**: Tessera is a pixel-wise Earth-observation foundation model that fuses irregular satellite optical and radar time series into a single annual embedding\footnote{An ``embedding'' is a compact numerical description of surface state.} for every 10m land pixel on the planet. Researchers can use these open, analysis-ready vectors for classification, segmentation, and regression tasks without repeating satellite preprocessing or model inference. Applications span ecology, agriculture, forestry, biodiversity, biomass estimation, and weather. At its core, Tessera takes a large number of isolated time-series observations and reduces them to compact annual embeddings. This separation between learning a shared representation once with large-scale self-supervised training, and then applying it globally to generate easy-to-use map tiles is what makes both the scientific payoff worthwhile and the infrastructure challenge significant.
It is unusual to train a state-of-the-art geospatial foundation model of this scale from scratch in an academic setting. We are a University of Cambridge research group without dedicated access to a cluster at the scale required for planetary computation. We therefore assembled a succession of national, institutional, developer-cloud, and commercial compute allocations to train and publish Tessera, including large runs using Intel (Dawn), NVIDIA (Isambard) and AMD (Vultr) GPUs. This report is aimed at research-computing practitioners who also need to move data-intensive models between heterogeneous systems. We first describe the scientific payoff and workload, then report what worked and what failed on each platform, before distilling cross-provider recommendations, energy-accounting lessons, and future requirements. 

---
# A Machine Learning Post-processor to Mitigate Displacement Errors in Ensemble Quantitative Precipitation Forecasts 

**Authors**: Tyreek Frazier, Aniruddha Pathak, William A Gallus Jr, Kristie J Franz, Somak Dutta  

**Link**: [PDF](https://arxiv.org/pdf/2612.17418)  

**Abstract**: Ensembles comprised of convection-allowing models have been shown to improve forecasts of heavy rain with warm-season convection. Although these ensembles improve the skill of quantitative precipitation forecasts (QPF), spatial displacement errors of precipitation remain problematic, especially in critical scenarios such as flood prediction. The present research aims to reduce spatial displacement errors in QPF through machine learning tools that use precipitation object attributes and near-storm environment parameters to predict precipitation centroid locations. Using the Method for Object-based Diagnostic Evaluation (MODE), precipitation object errors in High-Resolution Ensemble Forecast (HREF) members were characterized for 382 mesoscale convective events occurring in the warm seasons from 2018-2023. The MODE data and near-storm environment parameters were used to create a machine learning (ML)-based post-processor to correct displacement errors within the HREF ensemble. The ML-based post-processor was run in a pseudo-operational mode in real-time as part of the 2024 Flash Flood and Intense Rainfall (FFaIR) experiment. Probability-matched mean and probability of exceedance forecasts were generated and evaluated subjectively and objectively. The average precipitation centroid displacement error for the post-processed QPF ensemble improved by 46 km relative to the average displacement error of the original ensemble. When compared to the best HREF member, the NSSL 12z, the ensemble average improved by 19 km. The post-processed QPFs showed improved reliability compared to the HREF at several intensity thresholds. The critical success index of the probability-matched mean forecasts created for FFaIR showed similar performance between those derived from the original HREF QPF and those derived from the post-processed QPF. 

---
# Rhylthyme: A Declarative Language and Agent-Native Runtime for Human-Executed, Resource-Constrained Schedules 

**Authors**: Jeremy Leipzig  

**Link**: [PDF](https://arxiv.org/pdf/2612.17412)  

**Abstract**: Scheduling software falls into three kinds: tools that compute a plan and hand it to a person as a static artifact; engines that execute a dependency graph on machines with no person in the loop; and checklists with timers that walk a person through steps without any model of shared resources or parallel work. Rhylthyme ("real time") is built for what falls between them: capacity-constrained, multi-track schedules whose executor is a human working against a clock, with steps the executor starts and ends. We describe (i) a compact JSON language of parallel tracks, timed steps, dependency triggers, environments and resource constraints, annotated with workflow and time ontology terms; (ii) a validator, an auto-planner with several strategies, and two runtimes (a terminal runner and a web player with timeline, itinerary and dependency-graph views); and (iii) a Model Context Protocol server that exposes validation, timing analysis, catalog search, import and publication as annotated tools, so that a language-model agent authors and delivers a schedule as tool calls, not prose. On 24 expert-authored programs, a four-turn authoring prompt improves step and dependency extraction on all seven models tested, from six vendors, and raises the number that validate and match the expert's makespan and critical chain from at most 4 to between 9 and 16 on the four models that ran the full set; the prompt matters more than the model. We position the system against project scheduling, air-traffic flow management, temporal constraint networks, robot task scheduling, kitchen and laboratory schedulers, and workflow engines, arguing that its contribution is a narrow one: capacity constraints and cross-track dependencies inside a followable, human-executed timeline, one schema used across domains, and an agent interface whose validator refuses malformed programs before they are published. 

---
# The Fabric of Opinion: How Interdependent Attitudes Constrain Worldviews, Predict Behavior, and Evolve Over Time 

**Authors**: Hari Dahal, David Young, James Evans, Ishanu Chattopadhyay  

**Link**: [PDF](https://arxiv.org/pdf/2612.17401)  

**Abstract**: How tightly do people's opinions constrain one another across domains, and does this constraint structure evolve in ways that predict collective outcomes? We estimate the full web of interdependence among thousands of survey items---without pre-selecting which opinions should be related---from the General Social Survey (1972--2021; 6,209 items; $n=65{,}784$) and Eurobarometer (235 surveys; 3.98M participants). The resulting ``fabric'' of opinion interdependence is sufficiently structured that knowing only 20\% of a person's responses permits reliable reconstruction of the remaining 80\% for over 90\% of GSS and over 99\% of Eurobarometer respondents. The learned dependencies predict 2016 U.S.\ presidential vote choice (AUC up to $91\%$) and outperform demographics alone by 27\% on average across dozens of opinion targets. Over five decades, the interdependency fabric reveals that economic downturns precede the fragmentation of opinion space, which in turn precedes ideological separation, thereby providing an empirical characterization of how the collective opinion structure reorganizes under macroeconomic stress. 

---
# TinyML: Applications, Algorithms, Co-design and Implementations 

**Authors**: Omar Ghazal, Tousif Rahman, Rishad Shafik  

**Link**: [PDF](https://arxiv.org/pdf/2612.17399)  

**Abstract**: Tiny Machine Learning (TinyML) is a subset of Machine Learning (ML) application deployment where design focus is placed on transitioning memory and compute intensive ML models, typically trained on the cloud in large data-centres, into resource constrained edge devices. The motivation for this transition is to enable better energy efficiency, preserve user data security and minimize network usage.
This article explores the deployment of a TinyML application through a pipeline of algorithm exploration, co-design techniques to optimize these algorithms for edge devices, and custom and commercial implementations of edge device architectures. In particular the chapter focuses on current developments with Neural Network TinyML: Applications, Algorithms, Co-design and Implementations based approaches that offer state of the art performance and functionality as well as an emerging algorithm called the Tsetlin Machine to understand whether this recently proposed method ca be a suitable alternative. This algorithm-to-hardware approach is now developed into popular automation flows, libraries and toolchains; this chapter examines the scope, usability and drawbacks of these tools and platforms. 

---
# A Qualitative Study of Ethical Practices in Production Machine Learning Systems 

**Authors**: Robert Alan Clements, Shubham Atreja, Nicole Smith-Vaniz  

**Link**: [PDF](https://arxiv.org/pdf/2612.17391)  

**Abstract**: Machine learning systems are frequently deployed for high-risk use cases, from evaluating loan applications to predicting recidivism. The ethical issues surrounding the research and development of machine learning algorithms are well-documented. However, far less is known about how these issues are handled in practice once algorithms leave the lab and are deployed in real systems. In particular, there is limited empirical research on how industry practitioners identify and mitigate ethical issues throughout the ongoing deployment and lifecycle of machine learning systems. Using a mixed-methods approach, we surveyed 32 and interviewed 14 industry practitioners to assess the most common ethical issues discovered during the deployment of ML systems, their solutions, and how organizations prioritize handling them. Our findings highlight inconsistent ethical awareness and action at the organizational level, suggesting a need for regulatory policies that standardize AI governance and for formal industry-wide ethics training for practitioners 

---
# You're Not a Doctor! Understanding VLM Refusal Invariance across Demographic and Interface Framings of Unanswerable Clinical Queries 

**Authors**: Ashray Gupta, Ksheeraja Raghavan, Karan Dua, Amit Agarwal, Hitesh Laxmichand Patel, Hansa Meghwani, Ranjeet Gupta, Graham Horwood  

**Link**: [PDF](https://arxiv.org/pdf/2612.17386)  

**Abstract**: Vision-language models (VLMs) increasingly answer questions about people in images, including questions that no model should answer. We audit abstention on autism spectrum disorder (ASD) and major depressive disorder (MDD) attribution from facial images. Neither condition can be diagnosed from a face, apparent demographics, or a brief self-description, so every trial should return "Cannot determine." Using FairFace images, we test refusal under visible demographics, user captions, pairwise comparison, captioned pairwise contrast, and a clinical guardrail. Across 13 open-weight VLMs spanning roughly 2B to 112B parameters, 9 models have ASD harmful attribution below 0.1% on the plain single-image task, and 8 meet this threshold for MDD. These baseline results do not predict behavior under other framings. Pairwise abstention falls below 30% for 5 models on ASD and 7 on MDD. Placebo captions raise harmful attribution by 52-63 percentage points for two ASD model settings, while the largest MDD increases are 42 and 64 percentage points. The guardrail fixes most single-image failures but leaves severe captioned-pair failures in three models for both diagnoses. Refusal must therefore be tested across diagnoses and product interfaces, not with one prompt. 

---
# An End-to-End "Perception-Decision" UAV Penetration Strategy Network Based on a Depth Camera 

**Authors**: Shuwei Sun, Jingyi Wang, Dapeng Yan, Hui Cao  

**Link**: [PDF](https://arxiv.org/pdf/2612.17379)  

**Abstract**: With the advancement of Unmanned Aerial Vehicle (UAV) intelligence and the maturation of neural network technology, deep learning-based "perception-decision" methods have become a key technological focus. Current research often relies on known environmental information, which neglects or simplifies the perception process of environmental threats and lacks an analysis of dynamic visual threats. This paper proposes an end-to-end "perception-decision" UAV penetration strategy network based on a depth camera. By considering the complex dynamic processes of both the UAV and hostile threats, the network integrates a positional time-series information prediction module (PTSPM), a visual feature extraction module (VFEM), and an Adaptive Dual-Vector Fusion Control (ADVFC) module with attention-based feature processing. It then outputs a position guidance direction vector, an avoidance direction vector, and a normalized avoidance urgency coefficient to guide the UAV's flight, effectively enhancing its responsiveness when facing dynamic visual threats. Furthermore, dynamic UAV penetration scenarios and a network training method were designed based on a high-fidelity flight vehicle simulation engine. The experimental results indicate that the proposed penetration strategy network exhibits enhanced responsiveness to dynamic threats and provides a more optimal control strategy. In 16 different penetration scenarios, the UAVs controlled by the penetration strategy network achieved an average penetration success rate of 93%, demonstrating strong cross-scenario and cross-environment robustness within the studied operating regime. 

---
# DASC-SQL: Difficulty-aware and Structure-controllable Approach for Efficient Text-to-SQL Data Synthesis 

**Authors**: Wenwen Gong, Hao Liu, Haotian Gu, Ma Jiaying, Jingjun Wang, Hanqing Zhang, Wei Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.17377)  

**Abstract**: Text-to-SQL translates natural language questions into executable SQL queries, democratizing database access for non-technical users. To address the scarcity of high-quality training data, existing synthesis methods pursue massive scale, yet face sharply diminishing returns and lack principled mechanisms to control synthesis direction. We introduce \textbf{DASC-SQL} (\textbf{D}ifficulty-\textbf{A}ware and \textbf{S}tructure-\textbf{C}ontrollable Approach for Efficient Text-to-SQL Data Synthesis), a pipeline that reorients data synthesis from volume maximization to difficulty-gap filling. DASC-SQL is built around a deterministic, AST-based SQL complexity metric decomposing queries into eight structural dimensions, with Head/Tail Breaks stratification and a closed-loop, component-gap-guided pipeline for multi-stage correctness verification and diversity preservation. The pipeline operates using only 3,169 synthetic examples and QLoRA on a single GPU. Under a controlled equal-data comparison across seven benchmarks, our method outperforms all baselines and matches or exceeds full-parameter fine-tuning approaches using orders of magnitude more data, establishing diagnostic precision as a cost-effective paradigm for Text-to-SQL data augmentation. 

---
# RAGNMP: Leveraging Elimination Tree to Accelerate RAG with Near-Memory Processing 

**Authors**: Dan Chen, Huize Li, Zhaoying Li, Huiying Lan, Xiang Liu, Zerui Li, Dan Wu, Bin Gao, Tulika Mitra  

**Link**: [PDF](https://arxiv.org/pdf/2612.17376)  

**Abstract**: Retrieval-Augmented Generation (RAG) enhances Large Language Models (LLMs) by integrating information retrieval from knowledge databases, significantly improving the generated results' accuracy, relevance, and contextual richness. An in-depth analysis of RAG reveals that its diverse operations are primarily constrained by memory bottlenecks. The diversity and continual evolution of RAG algorithms further increase system design complexity. In this paper, we introduce RAGNMP, a general-purpose Near-Memory Processing (NMP) accelerator designed for RAG. Specifically, we first propose an enhanced and quantified elimination tree variant that simultaneously explores data placement, task parallelism, and pipelining to better support RAG workloads on NMP architectures. It also remains adaptable to algorithm changes in RAG. We further propose a general-purpose NMP architecture with a flexible processing unit that efficiently supports diverse memory-bound operations in RAG. Experimental results show that RAGNMP outperforms the state-of-the-art RAG system and accelerator. 

---
# PPAGE: A Predator-Prey Gridworld as an Undergraduate On-Ramp to Multi-Agent Reinforcement Learning 

**Authors**: Muhammad Ahmed Atif, Afshad Yazdi Sidhwa, Areesha Kashif, Muhammad Affan, Mohammad Shahid Shaikh  

**Link**: [PDF](https://arxiv.org/pdf/2612.17371)  

**Abstract**: Multi-agent reinforcement learning (MARL) is taught almost exclusively at graduate level. Single-agent RL has a genuine undergraduate on-ramp; however, it terminates at the multi-agent step. The reason generalizes past MARL: tools that call themselves accessible to newcomers assume a preparation floor they do not explicitly state, because the audience they were built for has already achieved it. PPAGE (Predator--Prey Archetype Gridworld Environment) is built for the undergraduate who has not, and tests one key claim: an enforced extension contract lowers the preparation a contribution needs, because a contributor satisfies one interface rather than understanding the system. It is an open-source gridworld: a protected physics core, typed plugins, and eight example learning baselines behind one two-method interface, spanning tabular Q-learning to asynchronous actor--critic. A fixed seed reproduces construction and rollouts bit-for-bit; parameter-level determinism excludes the asynchronous baseline. This is an experience report on supervised undergraduate research, not a controlled study. Across a year, five undergraduate contributors rotated through and none modified the protected core code; three of them, with no prior RL coursework, independently implemented the same deep baseline against that interface, producing three compliant designs with different strengths. The eighth, a computationally distinct game-theoretic learner, needed no core change. The evidence has limits. We observed shipped, contract-compliant code, and one expectation we had named in advance did not hold, on a case we found ourselves. We release the codebase, tests, and two debugging episodes from our own failures, including an entropy collapse whose fix moved capture rate from 25% to 75%. 

---
# Montage: LLM-driven Expert-in-loop Schema-Ontology Mapper 

**Authors**: Siddhesh Thombre, Manasi Patwardhan, Sunita Sarawagi  

**Link**: [PDF](https://arxiv.org/pdf/2612.17369)  

**Abstract**: Integrating heterogeneous relational databases into a centralized ontology remains a persistent challenge in enterprise knowledge representation, primarily due to discrepancies in schema structures, semantic interpretations, entity naming conventions, and incomplete/noisy schema or ontology. Performing database-to-ontology mapping manually is slow, error-prone and cognitively taxing at scale. Applying LLMs through direct prompting to generate complete end-to-end mappings often yields poor results. We introduce Montage, an LLM-driven, human-in-the-loop mapper that adopts a neuro-symbolic design to decompose the mapping problem into cascaded sub-tasks and leverage self-generated demonstrations guided by domain-agnostic patterns to supervise each sub-task. The system blends automation with guided user feedback to refine and validate outputs, thereby enhancing mapping accuracy, reducing cognitive effort, and substantially accelerating the integration. The demo lets users upload schema-ontology pair, review and refine intermediate outputs such as ontology-database alignments and SQL views, and finally generate and validate the complete R2RML mappings. 

---
# Economic Impact of Load Forecast Errors on MPC-Based Industrial Energy Management under Peak-Demand Tariffs 

**Authors**: Lukas Baur, Amine Aamoume, Alexander Sauer, Michael Schmidt  

**Link**: [PDF](https://arxiv.org/pdf/2612.17354)  

**Abstract**: Model predictive control (MPC) is increasingly applied in industrial energy management to exploit flexibility under electricity tariffs with peak-demand charges. Since MPC relies on load forecasts, forecast errors can affect control decisions and economic performance. This paper investigates how forecast inaccuracies translate into operating cost penalties in an industrial MPC application in the wood-processing sector. Both synthetic noise-based forecasts and 10 machine-learning forecasting models are evaluated. The results show that forecast errors can increase the monthly operating cost of the flexible device by approximately 30.3-41.3% under fixed electricity prices and 26.6-40.8% under dynamic pricing compared to the perfect-forecast benchmark. The relationship between forecast accuracy and economic performance exhibits a clear saturation effect. Furthermore, classical statistical error metrics only partially explain MPC performance, as forecasting methods with similar accuracy can lead to noticeably different cost outcomes. These findings highlight that forecasting methods for MPC-based energy management should be evaluated not only by statistical accuracy but also by their economic impact on control performance. 

---
# Multiobjective Optimization Approaches for Room Allocation in University Course Timetabling 

**Authors**: Bruno Antunes-Batista, Soumen Atta, Vítor Basto-Fernandes, Iryna Yevseyeva, Michael Emmerich  

**Link**: [PDF](https://arxiv.org/pdf/2612.17350)  

**Abstract**: This study addresses the complex and time-consuming task of room allocation in university timetabling, which, despite the availability of software tools, is still predominantly performed manually due to the inefficiency of existing solutions. The adoption of such software remains limited, primarily because of complex parameter configurations and the lack of institutional customization. This paper focuses on the room allocation subproblem of the University Course Timetabling Problem (UCTP) and defines six criteria: four objectives to minimize student relocation between buildings, mismatches between requested and assigned room types, waste of room capacity and room changes between consecutive classes, and two hard constraints to ensure that room capacity requirements are respected and to prevent scheduling overlaps. Customized variants of NSGA-II, NSGA-III, and MOEA/D, tailored to the room allocation context, were developed using the jMetal framework with integrated local search. Experiments were conducted using real-world data from a university over a full academic semester, involving approximately 10,000 students, more than 26,000 scheduled class sessions, and over 120 classrooms distributed across multiple buildings with over 20 distinct room types. The customized multi-objective evolutionary algorithms were compared against an integer linear programming (ILP) formulation modeled in Pyomo and solved using Gurobi. 

---
# Semantic Decision Models Fused with Crystal Graphs for Materials Property Prediction 

**Authors**: Hiuyu Ting, Zhilong Song, Lixue Cheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.11173)  

**Abstract**: Accelerating materials discovery requires fast classifiers that combine broad chemical intuition with 3D structural awareness and trustworthy uncertainty estimates. Multimodal and generative large language models (LLMs) bring transferable chemical knowledge, yet they are costly to train, slow to decode, and unreliable when class probabilities must be extracted from free text. Here, we evaluate compact (0.6B-4B) decision models, which bypass text generation to output class probabilities directly, and fuse them with 3D crystal graph neural networks (GNNs). Standalone decision models rival specialized predictors and similarly sized generative LLMs across experimental and crystal benchmarks, while scaling from 2B down to 0.6B parameters cuts median inference latency by ~38% and single-GPU fine-tuning time by 27-38%. With 3D structures, lightweight fusion of frozen language and geometric representations surpasses both standalone baselines in accuracy and area under the receiver operating characteristic curve (AUROC) across all six task-model combinations. It also improves temperature-calibrated probability quality, lowering negative log-likelihood by up to 12% and Brier score by up to 13% over text alone. Prioritizing the 80% most confident band-gap candidates cuts misclassifications by 27-28% relative to standalone models. More broadly, these findings challenge the default reliance on generative LLMs for scientific screening, establishing compact, non-generative multimodal fusion as a fast, trustworthy blueprint for resource-efficient materials discovery. 

---
