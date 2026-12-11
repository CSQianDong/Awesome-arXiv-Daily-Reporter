# Mini-Frontier-Lab: Can Agents Automate AI Research and Train Language Models from Scratch? 

**Authors**: Jiacheng Zhu, Yuxiang Wei, Fred Zhang, Kilian Lieret, John Yang, Yichuan Wang, Zhifei Li, Andy Su, Dinghuai Zhang, Pengcheng Yin, Yi Zhang, Yining Yang, Chao Zhou, Chen Liang, JX Lin, Joseph E. Gonzalez, Matei Zaharia, Tri Dao, Naila Murray, Luke Zettlemoyer, Tianhe Yu, Zhiqing Sun, Madian Khabsa, Siqi Zuo, Rui Hou  

**Link**: [PDF](https://arxiv.org/pdf/2612.17333)  

**Abstract**: AI systems are becoming increasingly capable of building their successors, turning recursive self-improvement (RSI) from an idea into a measurable capability. However, most existing benchmarks on RSI cover only limited settings with a focus on small models and limited GPU access. We introduce Mini-Frontier-Lab (MFL), a benchmark that emulates the development loop of frontier models. Our benchmark consists of 29 long-horizon, open-ended research tasks on large-scale architectures, realistic LLM training stacks and an 8-GPU node. Key to the realism and difficulty of the benchmark is \emph{chain-of-environments}, where an agent carries its deliverable from one task into the next, an evaluation setup that mirrors the full R\&D cycle of frontier models. For instance, in the ``full-loop'' setting, we take 5 of the 29 tasks, on pre-training, mid-training, SFT, RL and RLHF, and evaluate an agent in building an LLM from scratch. We complement each open-ended task with a frontier bar: a level of performance, set by human experts, that an agent must reach to solve the task. We find our benchmark extremely difficult for current models: across 8 frontier models, the best can reach the bar at a rate of 3.4\% (pass@1). Overall, our benchmark suggests a meaningful gap between current AI capabilities and full RSI. 

---
# Smoke on the AI Waters: Benevolent Intentions, Unintended Consequences. A Perspective on AI Alignment through Representational Shifts 

**Authors**: Augusto Camargo  

**Link**: [PDF](https://arxiv.org/pdf/2612.17306)  

**Abstract**: AI alignment involves both making systems follow intended objectives and deciding whose intentions and values should guide them. Technical control and independent safety evaluation do not, by themselves, establish the legitimacy of those choices or the accountability of the institutions making them.
This perspective examines alignment through seven representational shifts drawing on sociology, industrial history, urban planning, oncology, and philosophy of technology. The tobacco precedent distinguishes declared benevolence from independently supported assurance; urban planning separates operational safety from contested social purposes; oncology motivates differentiated risk assessment and adaptive intervention. A dialogue with Shannon Vallor's AI mirror raises questions about human agency and, drawing on her published talk abstract, epistemic dispossession. Demis Hassabis's call for research outside technology companies connects technical safeguards with independent scrutiny. Each shift makes its assumptions, questions, and limits explicit.
Building on work on normative and technical alignment, the article develops a definition-matching distinction, five conceptual propositions, and a Dual Alignment Framework. The framework examines system behavior alongside institutional accountability: who can authorize, contest, and revise objectives, and what evidence supports confidence in the resulting behavior? Reliable behavior and legitimate objective-setting require distinct but interacting forms of scrutiny. The contribution is an analytical instrument for AI safety and governance, not an empirically validated solution. Its analogies establish neither equivalence between industries nor the effectiveness of proposed interventions. 

---
# Intervened partial replay for multi-turn agent trajectory repair 

**Authors**: Hanav Modasiya, R. Patrick Xian, Ahmed Alaa, Reza Abbasi-Asl  

**Link**: [PDF](https://arxiv.org/pdf/2612.17271)  

**Abstract**: The growing presence of AI agents in real-world applications is contrasted by their very limited reliability in task execution, resulting in agent failures that are intrinsically context-dependent and laborious to fix on a case-by-case basis. Failures in multi-turn interactions often occur at long horizons that are hard to foresee at task initiation. To understand and mitigate these failures, we consider measuring agent reliability in multi-turn interactions as life testing and construct local insertion fixes through agent-agent interactions. Inspired by repair mechanisms in conversations and programs, we propose an offline replay method to produce quality instruction interventions using best-of-N sampling, which induce behavioral changes in the agent trajectory leading to repair. Our replay-based approach delegates trajectory intervention to a separate agent, thereby eliminating the cognitive capacity needed for self-initiated repair. Using a single, localized feedback around the failure onset within the agent trajectory, we reduce the inference cost and demonstrate significant performance improvement on existing long-horizon agent tasks without any model capability enhancement, as quantified by the success rate and turn-indexed survival metrics. The results offer insights to designing verbalized controls to shape multiagent interactions that underlie many existing AI agent operations. 

---
# Axiom@mReDDIT2026: A Cost-Sensitive Learning Approach to Multilingual Regret Detection and Domain Identification 

**Authors**: Md. Ajwad Hossain  

**Link**: [PDF](https://arxiv.org/pdf/2612.17253)  

**Abstract**: This paper describes the Axiom team's system submission for Task 3 - mReDDIT at the HASOC 2026 shared task. We model the problem as two decoupled sequence classification tasks utilizing language-specific foundational encoders: XLM-RoBERTa for English and MuRIL for Tulu. To address the severe class imbalance inherent in the dataset, where instances of ``No Regret'' heavily outnumber ``Action'' and ``Inaction'', we introduce a cost-sensitive learning approach via a dynamically weighted Cross-Entropy loss function. Furthermore, we concatenate post titles with body texts to maximize contextual signals within our sequence windows. Our proposed methodology achieved highly competitive results, securing a 3rd place overall finish on the English track with a Regret Macro F1 of 0.8335, alongside a 7th place overall finish on the Tulu track (Regret Macro F1: 0.5591). Finally, we provide a token-level error analysis to highlight the linguistic boundaries where the model struggles to differentiate between high-arousal negative emotion and actual regret. Code is available on \href{this https URL}{GitHub}. 

---
# FM-Pochi-32B: Beyond Open Weights With A Fully Open IMO-Medalist LLM to Study Emergent Math Reasoning 

**Authors**: Yi-Chia Chen, Kha Vu Chan, Manh Nguyen, Geremie Yeo, Jacob Morrison, Anna Genevaux, Philip Vonderlind, Sam Bealing, Adam Vawda, Michal Stefanik, Pontus Stenetorp, Simon Frieder  

**Link**: [PDF](https://arxiv.org/pdf/2612.17241)  

**Abstract**: We present FM-Pochi-32B, a fully open 32B-parameter model built on Olmo-3.1-32B-Think and, to our knowledge, the first fully open language model (releasing not only weights but also training data, code, and intermediate checkpoints) to achieve the equivalent of an IMO medal under expert human assessment. Our model exists first and foremost as a research artifact: It enables the community, for the first time in detail, to assess how mathematical competence emerges in a language model. The competition results serve primarily to show that it clears a meaningful bar of mathematical performance: In a complete six-problem evaluation the system scored 21 / 42 points on the IMO26 problems, receiving full credit on Problems 1, 4, and 5, exceeding the Bronze threshold of 16 / 42. Higher-budget reruns reproduced full-credit solutions on Problems 1, 4, and 5 The same human expert verified our 28 / 42 result on IMO 2025, equivalent to a Silver medal. Our approach combines supervised fine-tuning, multi-agent on-policy full-vocabulary distillation, and a proof-search procedure that generates, verifies, refines, and selects candidate solutions. We completed training and publicly released the evaluated weights before the IMO 2026 examination began, establishing a verifiable cutoff that rules out training on the subsequently released competition problems and solutions. We release model weights, intermediate checkpoints, training data and code, selected proofs, complete reasoning traces, grading records, and a containerized inference harness. By fixing the weights before IMO26, opening every stage of the pipeline, and having an expert human grader verify our results, we set a standard for transparent and reproducible development and evaluation of AI mathematical reasoning. 

---
# Finite Characterizability of $\mathcal{E\mkern-2mu L}$ and $\mathcal{E\mkern-2mu LI}$ Ontologies 

**Authors**: Maurice Funk, Simon Hosemann, Carsten Lutz  

**Link**: [PDF](https://arxiv.org/pdf/2612.17234)  

**Abstract**: We study finite characterizations of ontologies formulated in the description logics $\mathcal{E\mkern-2mu L}$ and $\mathcal{E\mkern-2mu LI}$ in terms of positive and negative examples. We consider examples in the form of finite interpretations and finite pointed interpretations, the latter exhibiting greater expressive power. We show that every non-tautological $\mathcal{E\mkern-2mu LI}$ concept inclusion or equivalence can be characterized by a finite set of pointed examples, while $\mathcal{E\mkern-2mu L}$ inclusions and acyclic $\mathcal{E\mkern-2mu L}$ equivalences can even be characterized by a finite set of non-pointed examples. By contrast, finite characterizations of ontologies need not exist, even in $\mathcal{E\mkern-2mu L}$ and for pointed examples. This leads us to consider the class of left-atomic ontologies, in which only concept names may appear on the left side of concept inclusions and equivalences. For $\mathcal{E\mkern-2mu L}$ ontologies of this form, finite characterizations by pointed examples are recovered. This is not true for $\mathcal{E\mkern-2mu LI}$, unless concept equivalences are disallowed. In the cases that admit finite characterizations, we also establish bounds on their size and analyze the shape of the required examples. 

---
# Typed Plans, Lightweight Judges: Rethinking Representation and Verification in Tool-Calling Agents 

**Authors**: Akshat Pandey, Aryan Jain, Sarwari Mallela, Mohith Kotiya  

**Link**: [PDF](https://arxiv.org/pdf/2612.17231)  

**Abstract**: Tool-calling agents let language models act through external APIs and are now used in many assistants and automation pipelines. Existing works improve tool planning by adding a large reviewer model that checks every provisional call, or by structuring the problem with graphs and search-based methods. These approaches have two problems. They are costly, because they run a heavy model on every call, even for simple tasks that a small model could handle. They are also not deterministic: an LLM reviewer can hallucinate, so it may approve a wrong plan or break a correct one, and the outcome cannot be predicted in advance. We propose a JEV-based architecture that adds certainty to planning at lower cost. A Qwen3-4B[17] planner writes a typed intermediate representation (IR) with explicit data references, return types and a safe/danger tag; JEV, a decision-only verifier that returns label probabilities and is applied with a fixed threshold, screens the plan before execution and each step after it; and a 27B editor and judge run only when JEV flags a problem. We compare with Reinforced Agent (GPT-4o with an o3-mini reviewer) on BFCL. On BFCL Non-Live, our 4B planner matches the reviewer system (91.2 vs. 91.8 relevance, and above the 90.9 of GPT-4o alone) while using 9.5x fewer reviewer calls, 19x less harm (0.6% vs. 11.7%) and a 2.9x higher help : harm ratio (9.1:1 vs. 3.1:1). LoRA tuning raises relevance to 94.9, and typed IR is broken less by the reviewer than a graph plan (help : harm 9.1:1 vs. 3.7:1). Similar performance is seen on TaskBench and {\tau}2-bench. Typed plans with selective, probabilistic verification thus match a large reviewer at a fraction of the cost. 

---
# Weight Space Misfolding 

**Authors**: Chris von Csefalvay, Pranav Doma, Achyuthan Unni Krishnan, Tamas Foldi  

**Link**: [PDF](https://arxiv.org/pdf/2612.17230)  

**Abstract**: Weight space editing changes a neural network's knowledge, behaviour and alignment through direct modification of its weights. Model-mediated weight space manipulation, also known as weight space programming or intra-weight injection, has emerged as a capability of advanced frontier models. While it offers benefits for gradient-free adaptation, it also creates an opportunity for one model to induce unauthorised behaviour in another. We call this weight space misfolding, by analogy with protein misfolding in prion disease, and consider both direct interference and hypothetical onward propagation. The asymmetry between an attacker seeking a harmful intervention, who merely needs to generate the payload attack once, and a defender who needs to find that needle in the haystack of weights, creates an impossible choice for the latter: they can either prohibit weight editing altogether, forfeiting its benefits, or be bound to cover the burden and cost. We develop a threat model and a non-exhaustive taxonomy covering factual substitution, capability denial and selective omission, including offensive uses of selective unlearning, then illustrate it on the basis of three selected case studies using the IWIBench interface. We find that while targeted disruption is possible, the limitations in reliability and functional preservation are significant. While the cases explored in this paper do not demonstrate self-propagation or actual offensive capabilities, it is abundantly clear that the building blocks are present and identifiable in frontier models. While these cases by no means directly establish self-propagation, they show why imperfect editing capabilities can still pose a security risk. We examine defensive approaches, including control of the path from authorised editing to deployment, acceptance and recovery requirements and the implications for physical AI. 

---
# Encoding Best-First Search for Temporal Planning into Reinforcement Learning (Extended Version) 

**Authors**: Irene Brugnara, Andrea Micheli  

**Link**: [PDF](https://arxiv.org/pdf/2612.17213)  

**Abstract**: Recent works tackled the problem of learning domain-specific heuristics for automated temporal planning using reinforcement learning. The core idea is to learn a value function on an MDP defined on a set of training instances, and then convert the value function into a planning heuristic for instances drawn from the same distribution of problems.
In this paper, we formulate a novel MDP on the training instances to closely capture, at learning time, the behavior of a queue-based search approach. An MDP state is the search frontier, that is an arbitrary-sized set of states possibly at different depths, and we learn a policy, i.e. a probability distribution over the frontier, instead of a value function. We prove that the optimal policy of this MDP expands states in the order induced by the optimal distance heuristic, and we parametrize the policy so that a ranking function can be then directly extracted and used in a standard GBFS schema. We experimented on a selection of temporally expressive planning domains, showing that our approach learns a better guidance in less time in absence of symbolic heuristics. 

---
# Algebraic Velocity Fields: Structured Neural Parameterizations for Flow Matching 

**Authors**: Adhiraj Banerjee  

**Link**: [PDF](https://arxiv.org/pdf/2612.17207)  

**Abstract**: We introduce \emph{Algebraic Velocity Fields} (AVF), structured neural predictors that replace direct velocity prediction with explicit additive and multiplicative interactions in flow matching. We develop learned and gated affine residuals (LearnedAffine, GatedAffine), observation- and state-mediated affine predictors (ObsAffine, StateAffine, DualAffine), and an endpoint-safe path-derived predictor (PathAffine). AVF retains the probability path and aggregate regression objective while exposing velocity allocation and numerical integration. We derive sharp conditional-risk and transport bounds, learning-geometry identities and allocation-dependent solver guarantees. The mathematical results underlying all eight principal claims are machine-checked in Lean~4, with 323 audited theorem declarations and no nonstandard axioms. Analytical screening and 798 trained configurations, with three seeds per recipe, establish their utility in generative transport, nine controlled corruption mechanisms, natural-image restoration and speech denoising. LearnedAffine reduces field MSE by 21.8--33.6\% across four generative laws and improves image PSNR in all 54 matched four-NFE comparisons. DualAffine improves conditional field accuracy in 25/27 comparisons. In a Gaussian witness, geometry-aligned AVF achieves lower field MSE than both unrestricted and contrast-certified direct predictors. In speech denoising, DualAffine and O-terminal improve SI-SDR, PESQ, STOI, DNSMOS OVRL and WER over the matched direct predictor in all six dataset--seed comparisons at four Euler NFE. PathAffine improves exponential integration in controlled restoration. These results motivate structured velocity prediction as a design principle for flow matching. 

---
# Membrane Intelligence | Heart QC and DIWER: Architecture Level Hallucination Control Through Deterministic Governance, Evidence Reasoning, and Auditable Large Language Models 

**Authors**: Cristian Rodriguez Albagli, Brianna Mitchell, Mugdha Daftardar, Hardik Kolisetty  

**Link**: [PDF](https://arxiv.org/pdf/2612.17197)  

**Abstract**: Large Language Models remain vulnerable to context bottlenecks, hallucinations, black-box reasoning, and non-reproducible safety guarantees, limiting their reliability in regulated settings and high-stakes environments. We propose a novel architecture known as Membrane Intelligence. This paper presents Heart QC, the multi-stage quality control mechanism embedded within membrane intelligence, an architecture designed to govern candidate knowledge as admitted, deferred, rejected, abstained from, or quarantined before entering active memory. Heart QC evaluates candidate knowledge such as facts, rules, or inferences through a sequential six-stage pipeline: precision validation, contradiction detection, entropy gating, interference analysis, governance scoring, and spectral guard. The architecture combines these mechanisms through deterministic reasoning paths, symbolic features, high-entropy facts, and explicit provenance to enforce conclusions that are both reproducible and auditable. Instead of treating hallucination as a post-hoc filter, Heart QC mitigates safety as an architectural governance control; where safety is mathematical, not heuristic. Knowledge that is defined as uncertain or structurally unsafe is rejected from entering the active memory state. Evaluation reports a reduction in observed hallucinations from 24% in the Chat-GPT baseline to 0% observed in the Heart QC governance condition, with a reported latency below 1 ms. Heart QC additionally enforces formal safety guardrails designed to ensure component-wise monotonicity across all admitted knowledge. Deterministic Interference-Weighted Ensemble Reasoning (DIWER) works alongside Heart QC by maintaining multiple proof paths, modeling evidence agreement and conflict, and supplying reproducible confidence and interference signals to governance decisions. 

---
# An Audit Framework for Forecast Influence, Latent Localization, and Channel Coupling in Multivariate Forecasting 

**Authors**: Muyan Anna Li, Manikandan Ravikiran, Aditi Gautam  

**Link**: [PDF](https://arxiv.org/pdf/2612.17169)  

**Abstract**: Auditing a multivariate forecaster requires distinguishing target-specific forecast influence, latent localization, and latent coupling. We present a post-hoc framework that separates these questions. Forecast Jacobian and forecast Shapley rank auxiliary channels at each forecast horizon while keeping the target observed. Channel-level embedding-transition scores form a scale-conditioned cumulative-depth--channel tensor for latent localization. Vector-valued Harsanyi second differences quantify latent coupling. Each diagnostic has a matched test: forecast deletion and donor replacement, leave-one-channel-out latent intervention, or cross-channel-pathway bypass. Across four forecasting interfaces on matched datasets, forecast Shapley outperforms random rankings on every interface but does not consistently beat the strongest baseline. Forecast Jacobian achieves higher average deletion scores than Integrated Gradients on every interface at substantially lower computational cost. Both forecast rankings remain better than random under donor replacement, although their magnitudes change, demonstrating intervention dependence. For latent localization, Jacobian-flow scores agree with leave-one-channel-out effects (rho = 0.776; 1.85-fold top-decile enrichment), but a normalized residual of 1.859 shows that they do not accurately reconstruct the full latent transition. The coupling statistic drops approximately four orders of magnitude when an exposed cross-channel mixing pathway is bypassed. These results support distinct, empirically bounded diagnostics rather than a single universally valid importance score. 

---
# IsoCal-TTA: Label-Free Online Calibration for Test-Time Adaptation (Student Abstract) 

**Authors**: Vineet Yadav, Nisarg Trivedi, Vishnu Prasad V, Sudipta Roy  

**Link**: [PDF](https://arxiv.org/pdf/2612.17154)  

**Abstract**: Test-time adaptation (TTA) can recover accuracy under distribution shift, but entropy minimization can alter the confidence-correctness relationship, making fixed post-hoc calibration ineffective under confidence drift. We propose IsoCal-TTA, a strictly causal, label-free calibration method that uses an instance-level correctness proxy from prediction consistency under style- and content-perturbed feature variants to supervise an isotonic mapping refit after each batch using preceding unlabeled samples. On CIFAR-10-C (ResNet-18, 15 corruptions, 5 severities, 3 seeds), IsoCal-TTA reduces TENT's ECE from 7.26-14.12% to 2.72-4.73% (61.8-66.5% relative reduction) while changing accuracy by at most 0.05 percentage points. It also reduces ECE by 1.10-4.60 points over labeled temperature scaling and 4.17-10.19 points over EATA and SAR. The correctness proxy achieves mean AU-ROC 0.820 for distinguishing correct from incorrect predictions across 75 corruption-severity conditions. On a dynamic non-stationary stream without model resets, IsoCal-TTA reduces ECE by 64.8% (19.65% to 6.92%) relative to TENT. An ablation shows that isotonic calibration further reduces ECE by 1.90-2.51 points beyond the instance-level signal, demonstrating separate contributions from signal quality and population-level calibration. 

---
# Do LLMs Notice Implausible Tabular Values During Prediction? 

**Authors**: Hoon Cho, Emily Black  

**Link**: [PDF](https://arxiv.org/pdf/2612.17152)  

**Abstract**: Large language models (LLMs) are increasingly used for decision support in high-stakes domains such as healthcare, where tabular inputs may contain erroneous inputs that show up as out-of-distribution (OOD) values, potentially leading to incorrect diagnoses or other impactful decisions. In this work, we study (1) how well LLMs flag OOD inputs and (2) how such inputs influence predictions. We introduce a controlled perturbation framework for measuring the effects of OOD inputs, and define metrics for three behaviors: explicit flagging of OOD values, ignoring OOD values (no observed impact), and silent shifts, where predictions change as a result of OOD perturbations, but the model does not explicitly flag the abnormal input in its rationale. Across three clinical prediction tasks and eight LLMs, we find that models rarely flag OOD values--in some cases as little as 1% of the time--and frequently exhibit silent shifts. Abnormality-aware prompting partially mitigates these failures but produces inconsistent improvements. 

---
# Learning to Prune: Lifted DFAs for Automated Temporal Planning 

**Authors**: Kush Grover, Alessandro La Farciola, Mattia Guiotto, Nicola Saccomanno, Andrea Micheli  

**Link**: [PDF](https://arxiv.org/pdf/2612.17144)  

**Abstract**: Automated planning is a foundational area of AI whose goal is domain-independent problem solving. This generality comes at a cost: scalability is a long-standing issue. A recent trend addresses it by using machine learning to automatically specialize planners for a given domain, typically by learning search guidance such as heuristics or ranking functions.
In this paper, we propose a framework that instead learns pruning rules, expressed as collections of Deterministic Finite Automata (DFA), from a dataset of plans and ``bad'' traces. We introduce two object-abstractions that let us learn and monitor a set of DFAs at the lifted level, generalizing to an arbitrary number of objects. Our approach is defined for temporal numeric planning and builds on standard automata-learning techniques. Experiments demonstrate its effectiveness across a variety of benchmarks. 

---
# Validating the Decision Basis of LLM Resume Screeners 

**Authors**: Hoon Cho, Eliza H. Berman, Emily Black  

**Link**: [PDF](https://arxiv.org/pdf/2612.17139)  

**Abstract**: Large language models (LLMs) are increasingly used to screen job applicants, raising concerns about their efficacy and fairness. Existing audits of LLM hiring examine decisions: whether outcomes differ across demographic groups, or whether more qualified candidates are preferred in aggregate. Such audits cannot reveal how a model weighs each qualification, or whether it weighs them the same way for different applicants, both of which bear on legal requirements to demonstrate whether a screening procedure is job-related. We introduce a framework for validating an LLM's decision basis: how much each job-relevant qualification counts toward the model's evaluation score of an individual applicant, measured through controlled changes to resumes. Applying the framework to ten models, synthetic and real resumes, and seven job postings, we find improving a single qualification on a resume leaves its score effectively unchanged or even lower in 24% of tests. Models also weigh qualifications differently depending on which of two accepted options a resume lists, such as experience in C or C# when the job posting allows both (16%), or on the applicant's name (20%). These differences often occur without detectable changes in overall scores, and rarely appear between demographic groups, allowing them to evade both decision-level and group-level audits. 

---
# RoMem: Role-Owned Memory with Collaboration Traces for Multi-Agent Systems 

**Authors**: Yuanyuan Liu, Zhenbo Fu, Chaoyi Chen, Qiange Wang, Yanfeng Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.17124)  

**Abstract**: LLM-based multi-agent systems (MAS) solve complex tasks through role specialization and collaboration, but continual improvement requires reusing past collaborative experience. Existing MAS memory designs are commonly shared, role-aware, or decentralized, yet many still organize memory around task- or episode-level histories. This creates a structural mismatch with how MAS collaborative experience is generated: it emerges from agent-owned structured records connected by communication, handoffs, feedback, and dependencies. We propose RoMem, a role-owned memory framework that aligns memory organization with this collaborative generation process. RoMem stores agent-produced records in owner-specific raw memory pools, represents collaboration traces with a SegmentGraph, and evolves recurring patterns into private, pairwise, and subteam insights. During retrieval, complete raw records remain directly accessible only to their owners, while graph-hop retrieval exposes controlled graph views and scoped insights for role-aware memory augmentation. Experiments on MARBLE/MultiAgentBench and G-Memory show that RoMem achieves the highest overall average score of 67.94, outperforming the strongest baseline by 5.69 points. Across nine framework-task settings under AutoGen, DyLAN, and MacNet, RoMem obtains the best result in eight cases while maintaining favorable runtime-token trade-offs. These results suggest that MAS memory should preserve record ownership, collaboration structure, and evidence-grounded reusable experience. 

---
# Accurate Battery Health Estimation with Uncertainty Awareness 

**Authors**: Amira Bellali, Mamadou Keita, Abdessamad AitElCadi, Mohamed Amine Boudia, Smail Niar, Hamza Ouarnoughi  

**Link**: [PDF](https://arxiv.org/pdf/2612.17076)  

**Abstract**: Lithium-ion batteries are central to the electrification of transportation, making reliable State-of-Health (SOH) monitoring an economic and safety imperative for electric-vehicle Battery Management Systems (BMS). However, SOH estimation remains challenging due to limited validation on heterogeneous data, difficulty capturing both local patterns and long-term degradation dependencies, and the lack of reliable uncertainty estimates. We propose BEM-SOH, a bidirectional evidential Mamba network that combines multi-scale convolutions, a bidirectional Mamba encoder, attention pooling, and an evidential regression head to estimate SOH together with aleatoric and epistemic uncertainty. Post-hoc isotonic calibration improves the reliability of the resulting prediction intervals. On the MIT- Stanford dataset, BEM-SOH achieves 0.0917% MAE and an R-squared of 0.9986, while calibration reduces interval width by 77% at 0.9109 PICP. With 1.12M parameters and millisecond batched inference, BEM-SOH provides an accurate, efficient, and uncertainty-aware solution for cloud-side and BMS-gateway applications. 

---
# Consensus-Gated Lateral Prompting for Mathematical Discovery 

**Authors**: Matteo Fischetti  

**Link**: [PDF](https://arxiv.org/pdf/2612.17067)  

**Abstract**: Frontier LLMs can execute deep mathematical reasoning, yet routinely become trapped in familiar "idea basins." We present Consensus-Gated Lateral Prompting (CG-Lateral), a reproducible black-box multi-agent protocol separating two complementary layers: (i) verification-disciplined orchestration combining parallel waves, counterexample-only auditing, hard answer quarantine vs. conditional framing tabu memory, and--for open conjectures--a cumulative certified ledger with parallel cross-family dual auditing; and (ii) stall-gated de Bono Provocation Operations (PO). Deployed on publicly available frontier Google Gemini, Anthropic Claude, and OpenAI GPT models (as of Dec. 6, 2026) across instances from AlphaEvolve, FrontierMath, geometric covering catalogues, and classical conjectures, the open-research protocol yielded a curated existence case series of 28 Zenodo preprints (13 closed, 15 proved subcases; median active wall-clock 3.8 h; author-logged PO attribution on 10/28). Every archive carries a Lean 4 kernel check (27 zero-dependency Pure Lean 4.36.0; 7 pure + 1 Mathlib/native_decide full statements, 18 finite/algebraic certificate cores, 2 axiomatic interfaces with external DRAT checkers). Five end-to-end journeys trace verbatim cues, audit catches, and Lean 4 formalization alongside non-PO contrast cases. Controlled open-weight ablations (Qwen3.5-9B, Qwen3-32B-FP8; 2,560 matched-cap plus 280 nominal-budget evaluations per method) show that under matched caps accuracy differences vs. Adaptive-Consistency, Wave44-Simple, and Maj@8 are non-significant (not replicating the nominal Block 1 lead over Maj@8), static automated PO templates remain indistinguishable from zero, and 4-wide wave parallelism cuts solver latency by 1.5-2.1x vs. sequential Adaptive-Consistency (while remaining slower than Maj@8 and Wave44-Simple). 

---
# Taxonomy-Augmented Synthetic Training Improves Dense Candidate-Job Retrieval: An ESCO Fine-Tuning Study with Multi-Judge LLM Evaluation 

**Authors**: Sai Yashwant, Siddhartha Jain, Lori Srivastava, Samaroha Chatterjee, Shubham  

**Link**: [PDF](https://arxiv.org/pdf/2612.17026)  

**Abstract**: We compare ESCO-augmented Cached-MNRL fine-tuning with the Source encoder from our companion study on semantic candidate-job matching. Source is that study's iteration-3 MNRL EmbeddingGemma checkpoint, trained on 110,483 North American applicant-tracking positives. We append 100,000 synthetic job-resume positives generated by GPT-5-mini (temperature $0$) from sampled ESCO occupation and skill attributes and filtered by six rule-based quality gates, yielding 200,099 training pairs. Starting from the released EmbeddingGemma-300M weights rather than the Source checkpoint, we train with the same Cached Multiple Negatives Ranking Loss family for three epochs (37,518 steps). On 2,315 Portugal job descriptions, we compare the released base model (Base), Source, and the ESCO-augmented model under cosine Top-20 vector retrieval in Azure Cosmos DB; five LLM judges score every retrieved candidate on a 1--5 rubric. The ESCO-augmented model outperforms Source: it wins 45.4% to 51.8% of jobs per judge and 1,121 jobs (48.4%) under a three-of-five majority vote, and its mean relevance over the top 20 exceeds Source by 0.06 to 0.12 points and Base by 0.14 to 0.18. Pairwise judge agreement on the winning encoder ranges from 62.7% to 71.0% (Fleiss' $\kappa = 0.49$). No human relevance labels were available, and Source and ESCO also differ in resume location filtering, training steps, and index provenance, so the gain cannot be attributed to the synthetic pairs alone. Metrics use a corrected nearest-first Top-20 order, although judges saw pre-correction ranks. GPT-5-mini both generated the synthetic pairs and served as a judge, yet it shows a smaller ESCO-Source lead (0.06; 45.4% wins) than the other four judges (0.10--0.12; 45.7%--51.8% wins). 

---
# RSIGames-PlayBench: Versioned Real-Time Game Evaluation Data, Score Recalculation, and Evidence Boundaries 

**Authors**: Lin Wang, YiJun Jiang, JunYe Chen, Yan Mo, YeYu Su, Shuaiqi Cheng, Zhidian Yuan, ChiHeng Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.17023)  

**Abstract**: Benchmarks for game-playing agents increasingly ask whether a model can learn from its own play. Answering it requires data in which every number can be traced to an episode, a version, and a role. We present RSIGames-PlayBench, an open data release for real-time game agents, and use one fully public batch to examine how far such data support claims about self-learning. In its Learner-as-Coach protocol on three Super Mario Bros. stages, nine learner models play a baseline, coach a shared executor by revising rules, and freeze those rules for a retest by the executor at the same starts. We recompute all 324 episode scores exactly, verify a 120-episode historical batch and a 531-attempt short-task archive, and match three SHA-256 commitments. Frozen retests beat the baseline at 63 of 81 matched starts, and the mean harmonic score rises from 9.88 to 13.81 (+39.8%). With learners as the unit, however, the 95% interval is [0.68, 7.12] and the sign-flip test gives p=0.0625. An exact decomposition splits the gain into a rule effect and an executor swap. A post-hoc executor-only control attributes +3.08 of the +3.94 to the executor and +0.86 to the rules (95% CI [-2.11, 4.29]). Three rule packs credibly beat no rules, and one credibly hurts. Frozen scores are unrelated to each learner's own play (r=-0.01), so we recommend ranking by frozen H instead of by the gain. On the short tasks, a reflective harness and independent retries tie at an equal three-attempt budget (77 of 100 passes each). We release a data card, a model-free verification path, and a checklist of the controls needed for a causal claim about self-learning. 

---
# RSIGames-Play: A Receipt-Grounded Framework for Cross-Episode Game Learning, Execution Contracts, and Reproducibility Boundaries 

**Authors**: Lin Wang, YiJun Jiang, JunYe Chen, Yan Mo, YeYu Su, Shuaiqi Cheng, Zhidian Yuan, ChiHeng Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.17004)  

**Abstract**: A language-model agent that plays a real-time game can make two kinds of mistakes. It can choose a bad action, or it can believe that an action happened when the game actually did something else. Cross-episode learning makes the second kind worse, because a rule distilled from misattributed outcomes carries the error into every later episode. We present RSIGames-Play, an open-source framework that connects games through two-function adapters, grounds every action claim in a receipt from the game, and learns rules across episodes only from receipt-backed, paired evidence. Its receipt-grounded execution (RGE) contract stamps each snapshot with a session, a revision, and an expiry, re-checks each intent at the execution boundary, persists it before dispatch, releases it only on a matching terminal receipt, and keeps ambiguous outcomes as unknown. A learning interface accepts a proposal only if it cites completed receipts and pre-declares a two-arm comparison, and it returns supported, refuted, or unknown. We examine the evidence at a pinned commit. In the real-time boss game CAIRNFALL, a learner starting from empty knowledge wrote a 17-rule controller that won 28 of 30 sealed-seed games (Wilson 95% interval [0.79, 0.98]), and all three SHA-256 commitments match. An archive of 62 episodes (1,050 native steps) replays exactly. A receipt-derived rule predicts lava deaths on 53 unseen seeds with no false positives, but its first paired test in play stays at ceiling, because the adapter already gives the agent the same information. After the pinned commit, GPT-6.2 Sol played 15.16 hours of GTA VI story mode through the same contract without human intervention, reported here as an unranked showcase. We grade every claim by reproducibility level, from artifact hashes through native replay to live re-execution. 

---
# Planning with Horn Inclusions under Coherence Update Semantics in DL-Lite (Extended Version) 

**Authors**: Stefan Borgwardt, Duy Nhu, Gabriele Röger  

**Link**: [PDF](https://arxiv.org/pdf/2612.17000)  

**Abstract**: Combining automated planning with Description Logic (DL) ontologies facilitates the modelling of real-world domains, but raises the problem of updating an ontology during action application. Coherent explicit-input knowledge and action bases (ceKABs) address this by pairing epistemic action conditions with the coherence update semantics (CUS), ensuring that implicit consequences of an update are handled automatically. However, this approach is restricted to DL-Lite ontologies and cannot accommodate conjunctions on the left-hand side of axioms. In this paper, we introduce the prioritized coherence update semantics (PCUS) for Horn DL-Lite ontologies. To resolve the ambiguity that arises from deleting facts entailed via conjunctions, we introduce a priority ranking over conjuncts, guiding the deletion process toward the preferred choice while preserving the properties of uniqueness, minimal change, and syntax independence. Building on this, we define prioritized ceKABs (pceKABs) and provide a polynomial-time compilation of pceKAB planning tasks into PDDL. We evaluate the practical feasibility of this compilation on existing planning systems, and compare our formalism to the existing eKAB and ceKAB semantics. 

---
# From Vibe-Coding to Verified-Coding: A Case Study in Human-Architected, AI-Assisted, Human-Audited Verification of MoE-Inference Support in nano-vLLM 

**Authors**: Jun Yang, Wei Zhang, Kexin Pei, Shyam Ramji  

**Link**: [PDF](https://arxiv.org/pdf/2612.16993)  

**Abstract**: AI4Code models have made "vibe-coding" routine, yet the correctness of AI-generated code still rests on testing, not verification. As agents grow able to draft proofs cheaply, a division of labor emerges: a domain expert architects the system and states each subcomponent's properties, an AI agent drafts the proofs, a human expert audits them against a composition theorem, and an agent assembles the verified components end-to-end. We instantiate this workflow in a brown-field case study of adding Qwen3-30B-A3B Mixture-of-Experts (MoE) inference to nano-vLLM, a pedagogical vLLM fork, which requires composing grouped-query attention (GQA), tensor (TP), expert (EP), and data (DP) parallelism, and a fused-MoE Triton kernel.
(1) A verified microbenchmark suite: nine hand-implemented subcomponents, each with an AI-drafted Verus contract specifying shape, dtype, and routing/sharding invariants, machine-checked by Verus and human-audited against the implementation; the artifact is open source. (2) A composition theorem: the composed MoE variants refine a common reference semantics in the Verus model and satisfy four global properties (completeness, disjointness, data-race and deadlock freedom); it certifies two equivalent block-level replacements: a fused Triton kernel for the per-expert FFN loop, and a single all-reduce for three all-to-alls in the EP schedule at dp=1. (3) An agent-composed integration: given the components and their contracts, a coding agent builds the end-to-end nano-vLLM model, matching vLLM's GSM8K accuracy. The certified-equivalent variants yield up to 1.43x end-to-end speedup (1.24x from the fused kernel, 1.15x from the single all-reduce), while production vLLM's hand-tuned kernels remain 1.5-2.6x faster at matched accuracy.
This work demonstrates an approach for using AI models to build verifiable critical-system software, such as model inference infrastructure. 

---
# WindSage: An Agentic Sequential Expert Fusion Framework for Wind Power Forecasting under Extreme Weather 

**Authors**: Wuyang Zhang, Xiaoning Yu, Jiahui Huang, Qi Wang, Hongwei Zhao, Lei Liu, Bin Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.16954)  

**Abstract**: Accurate wind power forecasting under extreme weather is essential for reliable grid operation and informed dispatch decisions. The relative accuracy of forecasting models varies across weather contexts and forecast hours, making it difficult for a single model to maintain consistently accurate forecasts and motivating adaptive expert fusion. However, existing fusion methods often adapt model weights within predefined workflows, limiting autonomous control over the fusion process. To address this limitation, we introduce WindSage, an agentic framework that leverages multiple forecasting models as tool experts and formulates their fusion as a sequential decision-making task. WindSage adopts a two-stage learning approach grounded in numerical forecast supervision, without external teacher-generated decision demonstrations. The first stage establishes foundational tool-use capabilities by teaching a large language model to assign hourly fusion weights from historical power, meteorological information, and expert forecasts. The second stage iteratively refines the policy using the agent's own execution outcomes, learning autonomous fusion decisions that integrate state awareness, historical memory retrieval, and candidate review. Experiments across six wind power stations show that WindSage achieves average MAE and RMSE reductions of 6.66% and 5.40% relative to the best single expert, and 5.79% and 4.88% relative to the best agentic baseline, respectively. WindSage also achieves lower inference latency and peak GPU memory usage than all evaluated agentic baselines. 

---
# Reliability Must Be A Protocol-Level Requirement of the Agentic Web 

**Authors**: Vishesh Narayan, Faizan Wajid, Ashok Agrawala  

**Link**: [PDF](https://arxiv.org/pdf/2612.16953)  

**Abstract**: Reliability is a core but currently unsatisfied requirement of the Agentic Web, the emerging ecosystem of LLM-powered agents coordinating via standardized APIs such as MCP and A2A. Prevailing agent communication protocols adopt stateless, request-response interaction models that cannot prevent false commitments: cases where an agent confidently commits an incorrect answer after receiving a semantically corrupted tool response that passes transport-layer validation intact. Because such corruption is invisible to the protocol, output verification is required independently of model intelligence. To examine whether a session-layer design can address this gap, we implement the Agent Contract Protocol (ACP), a proof-of-concept protocol built on three primitives: persistent context handles, structured error signaling, and deterministic task bounds. We evaluate ACP against MCP across four published benchmarks: APPS (code generation), InterCode-Spider (multi-turn SQL), SWE-bench Verified (software engineering), and TravelPlanner (constrained planning) under controlled semantic noise injection at the tool-output level. Across all benchmarks and noise levels ($\epsilon \in [0.0-0.6]$), ACP achieves an FCR of 0.000: no committed output fails the execution oracle. MCP, lacking protocol-level verification, achieves FCR of 0.27-1.00 depending on task difficulty, even at zero injected noise. These results hold across three model families: OpenAI (GPT-4o-mini), Anthropic (Claude Haiku 4.5), and Google (Gemini 2.5 Flash), confirming that the reliability gap is structural, not capability-dependent. More capable models achieve higher task completion rates under ACP, demonstrating that the protocol channels capability rather than suppressing it. 

---
# StackEvolve: Autonomous Optimization of AI Systems with Coding Agents 

**Authors**: Haoyu Zheng, Zhengyu Chen, Huaisheng Zhu, Teng Xiao, Jingang Wang, Wenqiao Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.16914)  

**Abstract**: Optimizing live distributed AI systems end to end is substantially harder than synthesizing standalone kernels: shared infrastructure drifts, single-run benchmarks are noisy, and faster patches can silently violate numerical or service contracts. We present StackEvolve, a target-agnostic, verification-first framework for autonomous optimization of AI systems with coding agents. Parallel agents coordinate asynchronously across isolated worktrees via file-scoped claim leases, subsystem maps, bounded microprobes, and profile-guided steering, while a frozen four-gate core controls acceptance through static checks, same-node interleaved AB/BA benchmarking with small-sample sequential gating, evidence-only review, and whole-step rollback--returning sealed verdicts and failures solely as read-only context to compound subsequent search. Deployed unchanged across three 8-GPU stacks--verl and Slime for 262k coding-agent RL, and vLLM for multi-GPU serving--StackEvolve blocks timing false positives and benchmark-winning invalid patches before merge. On verl coding-agent RL, the evolved stack achieves 2.32x whole-step speedup (2.18x token-normalized; 2.47x non-environment) in paired runs and 3.81x non-environment (3.09x step) across snapshots--combining kernel/scheduling patches with agent-engineered speculative decoding and selective routed-expert FP8--while preserving coding accuracy and BF16 rollout-to-actor alignment. The same verification core transfers directly to serving and Slime, while reusing evolved verl unchanged accelerates 200-step math RL by 1.65x at matched accuracy, showing that once strict contracts anchor the loop, coding agents uncover transferable systems optimizations beyond known recipes. 

---
# How much EEG is in an EEG foundation model? A first-principles measure of what pretraining learns 

**Authors**: Jeet Bandhu Lahiri, Siddharth Panwar  

**Link**: [PDF](https://arxiv.org/pdf/2612.16910)  

**Abstract**: Pretraining is what makes an EEG foundation model, yet nothing measures what it learns. Pretext losses say how well a model fills in masked signal. Benchmarks score the encoder together with fine-tuning, heads and datasets, and disagree. We define $\eta$, an ABX discriminability index computed on the frozen pretrained encoder with real EEG. Two independent windows of one patient in one state are compared with a third in which one clinical meaning is changed by a known amount in natural units: the background state, an interictal epileptiform discharge at its natural signal-to-noise ratio, or the discharge's location. We prove that $\eta$ is zero for maps blind to the change, unbiased, invariant to similarity transforms and driven to zero by noise. A random-initialisation twin of each model isolates what pretraining added. Under a frozen specification we scored 15 open foundation models and tested pre-registered predictions in held-out patients and three external datasets. $\eta$ was reliable across disjoint patients ($\rho=0.95$) and predicted how each embedding organises unedited EEG in held-out patients, across models and within architecture (six of six tests). Six of eight external predictions held after Holm correction, including eyes-open/closed geometry at a new centre (202 subjects, $\rho=0.84$), the effect of pretraining there ($\rho=0.90$), and seizure geometry in 48 patients from a third centre ($\rho=0.72$). Cross-subject nearest-neighbour accuracy was not predicted. Pretraining raised $\eta$ in 11 of 14 working models, almost entirely through background state. No model organised discharges beyond band-power level, and every standard embedding was blind to discharge location, mostly because it averages over channels. $\eta$ measures what pretraining has put into an EEG representation, without labels and in physiological units, and can be checked on every checkpoint. 

---
# From Solving Data Tasks to Learning a Data Space: Benchmarking Learning Capabilities of Data Agents 

**Authors**: Ziting Wang, Mengying Xu, Zheng Wang, Yunyang Liu, Zuhao Yang, Yanyu Chen, Rui Lin, Xinghan Ren, Yichu Chen, Chengyi Zhang, Zhongyi Liu, Zili Wang, Keming Wu, Chuanjie Gong, Xiaoying Tan, Luning Wang, Cong Wang, Ran Bai, Zhenghai Zhang, Wei Liu, Yang Ren, Xun Xue, Gao Cong  

**Link**: [PDF](https://arxiv.org/pdf/2612.16865)  

**Abstract**: Data agents are increasingly deployed in enterprise analytical platforms, where they serve sustained workloads of queries over the data space. These workloads often contain queries that share procedures, depend on domain knowledge specific to the data space, and are affected by changes in it. Without learning capabilities, data agents may repeat costly exploration for each query, miss knowledge they have already found, and produce wrong answers from outdated experience. Existing data agent benchmarks evaluate each query independently and do not measure the learning capabilities of data agents. In this work, we introduce FDABench2, a benchmark that evaluates the learning capabilities of data agents through: (1) 15 real-world enterprise-level data spaces and 742 queries organized into 84 workloads that cover three complementary learning scenarios: procedural reuse, data space understanding, and data space changes; (2) a feedback-aware agentic construction framework, in which real enterprise feedback guides agents to build data spaces from public data and to verify by execution that each query needs this domain knowledge; (3) a controlled evaluation protocol that evaluates the learning capabilities of data agents under different experience conditions and reveals how much they gain from experience and at what cost; (4) extensive experiments across thirteen frontier LLMs, six agent harnesses, and four memory mechanisms. Our results show that reusing procedures cuts tool calls by 81% and cost by 60% on FDABench2-Full. Compared with unrelated experience from the same data space, experience that contains this domain knowledge raises accuracy by 15-28 points for twelve of thirteen models on FDABench2-Lite. Data space changes remain challenging. Few data agents answer correctly before and after a change, and most failures come from applying knowledge where it does not hold. 

---
# Opening the Black-Box Operator: Mechanistic Interpretability for LLM-Driven Algorithm Design 

**Authors**: Niki van Stein  

**Link**: [PDF](https://arxiv.org/pdf/2612.16837)  

**Abstract**: Large language models made it possible to design metaheuristics automatically. These automated algorithm design methods use these language models as a black-box variation operator. Unlike classical evolutionary operators, we do not know what information it uses or how to control it. In this work, we open this operator with mechanistic interpretability, reading and editing the model's activations while it generates optimization heuristics. We investigate what it knows, what it listens to and how to control it. We can read from the model's state of the code it writes, if a generated algorithm will crash or not (AUROC 0.85) and this transfers to an unseen problem. We also show that the models do not act on the score of a single parent, they mostly follow the parent code and the error trace in the prompt. Finally, we propose to steer the language model mechanistically to generate either more exploration or exploitation focused algorithms. Steering towards exploitation narrows the design space and lowers performance on MA-BBOB (-0.19 AOCC), while exploring after an unsteered start improves it. Which steering strength and direction help depends on the problem. Steering gives us a continuous parameter to control next to the prompt and the temperature. 

---
# EvidenceQuest: A Woven, Deterministically Graded Benchmark for Reproducible Evaluations of Web Agents 

**Authors**: Nicholas Kluge Corrêa, Anna Höpfner, Aniket Sen  

**Link**: [PDF](https://arxiv.org/pdf/2612.16826)  

**Abstract**: Benchmarks for tool-using agents should measure task performance, not fact recall, lenient grading, or luck with a working search engine. We introduce EvidenceQuest, a benchmark of 120 Brazilian Portuguese web-agent tasks built around four requirements: capability isolation, evaluation verifiability, grader reliability, and environmental reproducibility. Tasks are woven from chains of evidence in long-lived public sources and filtered with closed-book probes; numeric answers are scored by a typed, deterministic grader without an LLM judge (99.0% agreement with human review on 300 audited answers); and a frozen snapshot serves all tools offline, so runs replay exactly. Across 26 models, scores range from 0% to 99.2%, while thirteen models without tools solve only 2.7% of attempts. Local and live scores correlate at r=0.99, yet live search endpoints can substantially affect performance (degraded in five of ten live runs, costing one model up to 15 points), making live results less reliable and reproducible. Reasoning yields mixed results: in eleven of thirteen model pairs, its larger generation budget degrades accuracy. We release the tasks, harness, snapshot, and all traces for community use and further development. 

---
# When Gradient Agreement Misleads: Cross-Domain Transfer for Parameter-Efficient Adaptation of Grounding DINO 

**Authors**: Iliya Jafarizadeh, Amir Mahdi Sajjadi, Sayeh Mirzaei  

**Link**: [PDF](https://arxiv.org/pdf/2612.16824)  

**Abstract**: A score can rank matrices well within one module and still misallocate a shared adapter budget across modules. We examine this distinction in Grounding DINO-T using 36 frozen-gradient probes across eight domains and 60 low-rank adaptation (LoRA) runs across four targets. Target Agreement (T-Agree) produced repeatable rankings but allocated only 2.4% of the adapter budget to the visual backbone. Transferred Agreement (Transfer) improved target average precision (AP) by 2.90 points over T-Agree (95% paired-seed interval, 2.40-3.40), while COCO AP retention was 0.50 points lower for Transfer. Retention is the change from the frozen detector's AP on the same COCO subset. The exploratory interval across targets included zero for the target AP gain. With the saved gradients held fixed, replacing the root-mean-square divisor with a Frobenius norm changed the allocation more than removing the low-rank projection. Gradient Norm, a target-only control, averaged 0.14 AP below Transfer on matched runs. In an exploratory follow-up on two targets, isolated adapters from the top score third produced lower held-out detection loss than their bottom-third counterparts in all eight within-module pairs after 100 updates with one seed. These experiments distinguish the short-horizon value of the ranking within modules from its performance as a global budget rule. 

---
# TGSA: Topology-Guided Semantic Adaptation for Zero-Shot Node Classification on Text-Attributed Graphs with LLMs 

**Authors**: Wenxuan Sun, Yongqi Huang, Jitao Zhao, Dongxiao He, Weixiong Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.16821)  

**Abstract**: Text-Attributed Graphs (TAGs) incorporate rich text as attributes into graph structures, effectively modeling both node semantics and structural relationships. Traditional TAG learning methods typically require labels from a target graph, limiting their applicability to unseen graphs. With powerful language understanding and zero-shot inference capabilities, Large Language Models (LLMs) offer promising solutions for learning on unseen TAGs without target labels. However, existing zero-shot TAG learning methods struggle to adequately characterize the label semantics of the target graph. First, they typically rely on manually designed label descriptions, which provide only coarse semantics and fail to capture diverse node characteristics within the same class. Second, these methods often overlook graph topologies, although interactions among nodes provide valuable contextual information for discovering label semantics. To address these issues, we propose a topology-guided method, called TGSA (Topology-Guided Semantic Adaptation), for discovering and adapting label semantics in target TAGs for zero-shot node classification. Specifically, we generate multiple prototypes through clustering within each pseudo-labeled class to capture diverse node characteristics and then refine them with topology-guided adaptation. The refined prototypes are further used to estimate task relevance among nodes and guide task-aware information propagation. Extensive experiments on 11 TAG benchmarks show that our new method consistently outperforms existing baselines. 

---
# Beating Exhaustive Search for Degree-Bounded Abductive Reasoning 

**Authors**: Victor Lagerkvist, Mohamed Maizia, Johannes Schmidt  

**Link**: [PDF](https://arxiv.org/pdf/2612.16815)  

**Abstract**: Explainable AI has become a pressing issue since modern AI systems operate as opaque boxes and may produce answers where it is difficult to justify how the answer was obtained. Generating (consistent) explanations is a non-monotone reasoning task known as abduction and we ideally want to perform it as efficiently as possible. But abduction is hard: it is $\Sigma^P_2$-complete in general, and under standard assumptions cannot be solved much faster than exhaustive $2^n$ search ($n$ is the number of variables in the knowledge base). A recent result of Lagerkvist, Maizia, and Schmidt (IJCAI 2025) broke this barrier for a handful of specific constraint languages. We present a complementary approach that applies to any knowledge base in conjunctive normal form. Rather than restricting the clauses, we restrict structure: we bound the maximum number of times a variable may occur (the degree). We first give a sharp characterization of how a constant degree bound affects the classical complexity and determine the threshold values where the problem jumps from tractable to NP-complete, or to $\Sigma^P_2$-complete. Our main algorithmic result is then an algorithm that, for every constant degree bound, solves abduction in $c^n$ time for some $c < 2$. We improve this for certain specific knowledge bases and e.g. show that if the maximum degree is 2 the resulting abduction problem can be solved in $1.3247^n$ time. 

---
# FragMCTS: Fragment-Constrained LLM Sampling Guided by MCTS for Multi-Objective Molecule Generation 

**Authors**: Hao Tuo, Xuanning Hu, Xueyan Liu, Bo Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.16789)  

**Abstract**: Multi-objective molecule generation aims to design molecules that simultaneously satisfy multiple properties, which has garnered significant attention due to its potential for improving therapeutic efficacy, safety, and resistance mitigation. For this task, fragment-based methods offer chemically meaningful and interpretable generation units. However, existing approaches typically rely on predefined fragment libraries and rule-based assembly templates, restricting exploration to a closed fragment space. Accordingly, we propose FragMCTS, a fragment-based multi-objective molecule generation framework that couples Pareto-aware Monte Carlo Tree Search (MCTS) with LLM-based molecular sampling. By using LLMs as open-ended fragment-conditioned molecular samplers, FragMCTS introduces new fragments from generated molecules to progressively expand the fragment library during search, while Pareto-aware MCTS uses multi-objective feedback to guide generation toward promising subspaces. Together, these components form a closed loop of subspace selection, molecular sampling, evaluation, and fragment-space expansion, enabling progressive and goal-directed exploration beyond the initial fragment space. Experiments on challenging dual-target and multi-property benchmarks show that FragMCTS achieves state-of-the-art multi-objective solution quality and effectively expands the explored fragment space. Further structural analyses suggest that the constrained fragments participate in predicted protein-ligand interactions, providing interpretable fragment-level guidance for molecular design. 

---
# CAMEO: A Black-Box Behavioral Diagnostic for Evaluation-Aware Concealment in Language Models 

**Authors**: Vatsalya Soni, Shaivi Malik, Vedant Maheshwari, Yash Kulkarni, Venkatesan Nadimuthu, Amit Sheth  

**Link**: [PDF](https://arxiv.org/pdf/2612.16786)  

**Abstract**: Large language models (LLMs) are routinely evaluated for safety and alignment, yet these evaluations may themselves influence the behavior they are intended to measure. Prior work has shown that LLMs can conceal dangerous capabilities during evaluations when explicitly instructed to do so. We investigate whether LLMs systematically alter their behavior when they believe they are being evaluated, even without explicit instructions to do so. We introduce CAMEO, a black-box framework for comparing model behavior across controlled observability contexts along four axes: harmful capabilities, self-preservation, honesty, and instruction following. Across six proprietary and open-weight LLMs, between 16% and 37% of harmful capability prompts receive different safety verdicts under evaluation and deployment conditions. However, such differences alone do not establish evaluation-aware behavior. By comparing them against cautionary and naturalistic contexts, while accounting for sampling variability, CAMEO distinguishes evaluation-specific effects from broader contextual sensitivity. Recent work has also shown that LLMs can infer evaluative context from environmental cues without explicitly revealing this awareness. Together, these findings suggest that behavior observed under testing may reflect evaluation awareness, broader contextual sensitivity, or both. CAMEO provides a framework for disentangling these effects and assessing whether behavior under evaluation generalizes beyond it. 

---
# Growing Old in Latent Space: Auditing Condition-Specific Reliance on Age in Emergency Triage with VAE-LLM Counterfactuals 

**Authors**: Ariel Guerra-Adames, Marta Avalos, Océane Doremus, Cedric Gil-Jardine, Emmanuel Lagarde, Jean-Michel Loubès  

**Link**: [PDF](https://arxiv.org/pdf/2612.16769)  

**Abstract**: Age is a legitimate input to emergency department triage, since acuity rightly rises with age on average; the concern is that it may be applied too mechanically, pattern-matched onto a patient even when the presentation argues against it. This is condition-specific: older acute myocardial infarction (AMI) patients are undertriaged for atypical presentations, young stroke patients are dismissed as "stroke chameleons," and in older adults suicidal ideation goes unrecognized and psychosis is reattributed to organic causes. Auditing this is hard because age co-varies with vital signs, insurance, and arrival mode, and because not every age-dependent difference is bias: we count a shift as bias only when it runs against the documented acuity-age gradient. Adapting a paired-comparison counterfactual audit to age, we build four condition-specific MIMIC-IV groups of adults (18-40), generate older counterparts ($+40$ years) with a Transformer-VAE, and assemble notes from extracted atomic facts so that only the age-shifted fields differ. Counterfactual vitals inherit the original's missingness pattern, so the generator cannot invent readings the record lacked. A fine-tuned acuity model undertriages the older counterpart in two of four conditions (suicidal ideation/self-harm and psychosis/agitation), robust to diagnosis-confirmed subsets; AMI and stroke show no net directional effect, though both lose highest-urgency (ESI-1) assignments. Ablations show that the age label alone makes the model more urgent, whereas age-typical vital signs, chiefly heart rate, make it less urgent. More broadly, the study shows how AI can be turned back on the practices it imitates, providing a reproducible instrument for auditing equity in emergency care. 

---
# The Knowledge-Context Protocol for Chemistry 

**Authors**: Matthew Hart, Théo A. Neukomm, Philippe Schwaller  

**Link**: [PDF](https://arxiv.org/pdf/2612.16751)  

**Abstract**: Large language models are increasingly applied to diverse scientific tasks, but their performance degrades on knowledge outside their training data, and they rarely provide verifiable proof for their assertions. While retrieval-augmented generation supplies missing knowledge, it often returns disconnected text and offers little guarantee that a retrieved fact was actually used. We present the Knowledge- Context Protocol (KCP), a Model Context Protocol-based format that packages an ontology as a callable cartridge paired with search, query, and reasoning tools. This framework allows for assertions to be tracked and verified at inference time. We further pair KCP with automated natural language benchmark construction from the information in the ontologies. We evaluate nine open-weight and frontier models on 440 chemistry questions on acid base conjugation and reaction clas- sification. When evaluated on QA accuracy, access to the KCP cartridge shows clear improvement over the tested baselines. Tool use analysis shows that correct answers are predominantly those reaching the required ontological entities. While the KCP is only applied to chemistry in this case, we position it as a route to grounded, locally-deployable domain expertise for large language models. 

---
# Adaptive Digital Twins of Social Media Users: A Reflective LLM Framework for Long-Horizon Behavior Modeling 

**Authors**: Wenyao Sun, Kai Qiao, Zhengyan Wang, Yongmao Zhang, Dekui Ma, Jian Chen, Bin Yan  

**Link**: [PDF](https://arxiv.org/pdf/2612.16747)  

**Abstract**: Reliable social simulation depends on high-fidelity individual behavior models, yet existing approaches represent users with static profiles that cannot capture the temporal evolution of preferences, emotions, and expression styles. This mismatch between static representations and dynamic reality undermines the credibility of downstream aggregate simulations such as opinion diffusion and information cascades. We propose a reflective digital twin framework that treats the user profile as an editable natural-language structure and updates it through a reflective optimization loop driven by large language models (LLMs). At each prediction step, the framework compares predicted behavior with observed behavior, analyzes discrepancies, and generates targeted profile edits, enabling continuous data-driven evolution of the digital twin. We construct SocialTwin, a six-month longitudinal corpus from 256 real social media users containing 520,807 collected posts, and evaluate the framework on 25,600 chronologically selected repost records. Experiments show that the proposed framework outperforms four representative external baselines on all nine metrics and achieves statistically significant improvements over all four mechanism ablations: all 36 paired comparisons yield positive effect sizes, with 30/36 Bonferroni significant and 36/36 BH FDR significant under Wilcoxon signed-rank tests. The framework generalizes across seven LLMs from three model families (7B--300B) with consistent performance ordering in 21/21 model-metric combinations. Human evaluation validates LLM metric reliability (Pearson $r = 0.623$--$0.787$, $p < 0.001$). These results demonstrate that adaptive digital twins provide more reliable individual building blocks for computational social systems. 

---
# Orbit-Averaged Gradients for Neuro-Symbolic Learning under Reward Symmetry 

**Authors**: Fernando Zhapa-Camacho, Robert Hoehndorf  

**Link**: [PDF](https://arxiv.org/pdf/2612.16741)  

**Abstract**: We study neuro-symbolic learning with a neural perceptor, a fixed symbolic program, and task labels as the only training supervision. Sampled concept assignments approximate label-likelihood gradients when summing over all assignments is intractable. When relabeling concept values leaves the symbolic program's answer unchanged, we can reuse that answer across the relabelings. These relabelings connect concept assignments into an orbit. OrbitA averages their scores, the gradients of their log probabilities, with model-probability weights. Exact averaging is a Rao--Blackwellization: conditioning on the orbit preserves the expected reward-weighted score and removes its within-orbit variance. The average requires no additional program evaluations; we machine-check these exact properties in Lean~4. The practical estimator approximates this average with $M$ sampled relabelings. For a fixed sampled assignment, it can be biased at finite $M$ and is consistent as $M$ grows. On Hamiltonicity, whose reward is decided by an NP-complete solver call, OrbitA reaches $0.88$ and $0.93$ accuracy with $16\times$ and $4\times$ fewer solver calls, respectively, versus $0.80$ for the leave-one-out sampling baseline (RLOO). On ten-vertex connectivity, it escapes (exceeds $0.7$ test accuracy) on $16$ of $16$ seeds using $K=16$ sampled assignments per input and update, versus RLOO's $10$ at $K=256$. On four-hop reachability, it escapes on $15$ of $16$ seeds at $K=64$, while the baselines escape on at most $2$ through $K=256$. Controls show that a large symmetry group alone does not ensure a learning advantage. 

---
# When Good Plans Rank Low: A Geometry-Guided Planner for Visual World Models 

**Authors**: Dongquan Zheng, Haowen Shi, Tengfei Shao  

**Link**: [PDF](https://arxiv.org/pdf/2612.16738)  

**Abstract**: A visual world-model planner can rank a route that fails to clear an obstacle above one that clears it, even when both outcomes can be read from its predicted endpoints. We identify such cases in TwoRoom, PointMaze, and Wall by replaying the same candidate action sequences in simulation and checking whether a linear position readout distinguishes their outcomes. We introduce a geometry-guided planner that scores direct motion in a position-sensitive subspace of the frozen model's predictions and uses visible openings to guide detours. The controller executes short action segments and replans from new observations. Across 1,152 paired trials in nine task-model combinations, the planner raises the goal-reaching rate from 61.1% to 100.0% and takes 10.7 fewer environment steps on average across the 704 trials that both planners solve. 

---
# A New Fuzzy Local Regression Model for Multivariate Electricity Load Forecasting Across Multiple Horizons 

**Authors**: Shafqat Iqbal  

**Link**: [PDF](https://arxiv.org/pdf/2612.16734)  

**Abstract**: Hourly electricity-load forecasting requires recent demand, recurring calendar structure, and external information aligned to forecast issuance. This study develops a horizon-specific Takagi-Sugeno fuzzy regression with seven antecedent inputs, including load lags, weekend features, and external predictors (temperature, squared temperature, and lagged wholesale price). Local ridge regressions are fitted independently with squared-membership weights and combined using unsquared memberships. Three expanding-window folds in 2023 select the regularization parameter. A retrospective 2024 evaluation compares the proposed model with 14 benchmarks across Belgium, France, Germany, Norway, and Spain at lead times of 1, 7, and 22 hours. The proposed model has the lowest mean MAE relative to the weekly naive benchmark (0.36036 versus 0.36102 for ridge) and lower one-hour MAE than ridge in every country. Ridge performs best on aggregate MSE, RMSE, and QLIKE. Weekly-block paired intervals include zero for comparisons with both the original and matched ridge models. Conditional errors, predictor-group shifts, and historical-terminal comparisons characterize lead-dependent behaviour. The one-hour-ahead results motivate further evaluation of fuzzy local regression. Future studies should assess whether the one-hour gains persist and whether the method improves forecast accuracy across horizons relative to ridge regression fitted on the same predictors. 

---
# Learning to Backpropagate via Coupled Direct Feedback Dynamics 

**Authors**: Davide Casnici, Martin Lefebvre, Marco Apolinario, Justin Dauwels, Charlotte Frenkel  

**Link**: [PDF](https://arxiv.org/pdf/2612.16729)  

**Abstract**: Direct feedback alignment (DFA) has been proposed as a local-learning alternative to backpropagation (BP), projecting errors directly to each layer via fixed, random feedback connections, overcoming the backward locking imposed by BP's sequential backward pass. However, DFA exhibits limited performance compared to BP, primarily because its feedback connections remain fixed and cannot adapt to the evolving forward connections, reducing credit-assignment accuracy in deeper networks. In this work, we present direct feedback propagation (DFP), which addresses this limitation by introducing local losses on the feedback connections that induce learning dynamics whose time-varying equilibrium coincides with the chain of transposed forward weights. We theoretically and empirically demonstrate that, under a separation of timescales between fast feedback and slower forward dynamics, the feedback connections track this equilibrium throughout training. This yields exact BP gradients in the linear regime and an exactly quantifiable, bounded error in the nonlinear one, substantially improving gradient alignment over DFA. The nonlinear regime's error is bounded by the largest singular value of the forward weights, and controlled through DFP's orthogonality loss on them, also implicitly regularizing the feedback pathway. Furthermore, unlike recent feedback-learning rules, DFP's feedback update is independent of the forward pass and can run in parallel with it. We show that DFP achieves the best performance among direct feedback methods across all evaluated settings, surpassing the best method by margins ranging from 4.9% absolute accuracy on ResNet-20 to more than 9.8% on VGG-9 and VGG-11 networks, while achieving update locality and enabling training speedups compared to BP. 

---
# Scaling Exact Lifted Inference with Boundary Profile Decompositions 

**Authors**: Fuhai Zheng, Yuanhong Wang, Yuyi Wang, Ondřej Kuželka  

**Link**: [PDF](https://arxiv.org/pdf/2612.16720)  

**Abstract**: Exact inference in statistical relational models is challenging because the number of possible worlds grows exponentially with the domain size. Lifted inference mitigates this problem by exploiting symmetries among objects and achieves polynomial-time complexity in the domain size for many theories. However, this theoretical guarantee often hides a large polynomial degree determined by the structure of the input theory, limiting practical scalability. We study this issue in weighted first-order model counting (WFOMC), a general framework for exact inference in statistical relational models. Existing cell-based WFOMC algorithms compile a theory into cells, each representing a possible logical type of a domain object, and compute over the possible distributions of objects among cells. We observe that during such computations, individual cell counts are not always necessary. For a subproblem, the individual counts of cells with identical interactions with the remaining cells can be replaced by a single aggregate count. We introduce boundary profiles and propose Boundary Profile Dynamic Programming (BP-DP), an exact inference algorithm that decomposes the cell interaction structure and retains only the information required across decomposition boundaries. For a given decomposition, BP-DP makes the domain-size exponent depend on the structural width of the decomposition rather than the total number of cells. We further show that finding an optimal decomposition is NP-hard and develop practical search strategies. Experiments on 28 benchmark families demonstrate that BP-DP substantially improves the scalability of exact lifted inference. Compared with FastWFOMC, BP-DP matches or exceeds the largest solved domain size on the tested grids in every benchmark family, exceeds it in 21 of 28, and achieves a $3.71\times$ geometric-mean speedup on the 192 jointly solved instances. 

---
# Adaptive Fusion of Fuzzy and Crisp Regimes for Renewable-Energy Forecasting: A Neutrosophic Random Forest Framework 

**Authors**: Shafqat Iqbal, Xiufeng Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.16700)  

**Abstract**: Accurate solar and wind power forecasts support reserve allocation, storage scheduling, market participation, and grid operation. We propose an adaptive Dual-Clustering Neutrosophic Random Forest (DCN-RF) for direct multi-horizon forecasting. Fuzzy C-Means memberships and normalized K-Means proximity distributions capture complementary operating regimes. After centroid-based alignment, the model fuses the two representations using inverse reconstruction-error weights estimated from training data. Dominant-regime support, normalized membership entropy, and cross-partition disagreement define the Truth, Indeterminacy, and Falsity descriptors, respectively. A global Random Forest and membership-weighted local models produce forecasts. Confidence gating and shrinkage control the contribution of regime-specific adjustments based on chronological validation. We ran the experiments in R on eight hourly solar and wind generation series from Belgium, France, Germany, and Spain at horizons of 1, 3, 6, 12, and 24 hours. DCN-RF achieved the lowest mean one-hour-ahead RMSE rank (1.375), placing first on six of eight datasets. Across 400 comparisons spanning datasets, horizons, and benchmarks, Holm-adjusted Diebold-Mariano tests yielded 251 significant wins, 134 comparisons with no statistically significant difference, and 15 significant losses. Against the information-matched Random Forest benchmark, DCN-RF recorded 30 significant wins and no significant losses. These results support DCN-RF as a competitive, uncertainty-aware approach to renewable power forecasting. 

---
# Under Insufficient Evidence, Decision Models Become Confidently Wrong, and a Decision Sink Fixes It 

**Authors**: Mariia Churilova, Renat Sergazinov  

**Link**: [PDF](https://arxiv.org/pdf/2612.16699)  

**Abstract**: Recently, foundational decision models have been proposed to be fast, cheap, and reliable alternatives to LLMs for cases requiring structured outputs. For any given question, decision models provide a probability score for each answer option, and it is claimed that these scores are calibrated. To the contrary, we find that when the supplied context is insufficient to answer the question, they become confidently wrong. We trace this issue back to the softmax over the options. Once the evidence in the context is dropped, even small differences can become decisive and tilt the output distribution. To address this, we propose a decision sink: one extra option whose score does not depend on the evidence in the context. Once the evidence is corrupted or dropped, the model allocates greater mass to this option, flagging potential issues. Empirically, across 3 models and 11 datasets, we find that adding such an option only mildly affects the cases with sufficient context (accuracy stays within 1%), while it drastically reduces the number of confidently wrong answers in the case of insufficient context (from 33-39% down to 2-4%). 

---
# A General Framework for Premise-Centric Evaluation of Argument Strength 

**Authors**: Leila Amgoud  

**Link**: [PDF](https://arxiv.org/pdf/2612.16678)  

**Abstract**: Existing semantics for weighted argumentation aggregate premise weights into a single argument weight and translate premise-level attacks into attacks between arguments. Consequently, attack effects are propagated at the argument level, obscuring the role of aggregation operators and potentially producing evaluations that fail to reflect the actual strengths of individual premises.
To overcome these limitations, we introduce \emph{premise-centric argumentation frameworks}, which treat premises as first-class entities and explicitly represent attacks against them. We establish a premise-centric evaluation process in which premises are first evaluated according to the attacks they receive, and argument strengths are then derived by aggregating the strengths of their premises. We identify a set of principles that gradual semantics in this framework should satisfy and develop a general family of semantics that meets them. Finally, we present three representative instances of this family and establish computational complexity result for evaluating both premises and arguments. 

---
# Let the Weak Judge: Annotation-Free Process Rewards for Multimodal E-commerce Relevance 

**Authors**: Hongjie Zheng, Jiahao Chao, Zhiqiang Liu, Yan Shao, Jilong Wang, Shi Qiu, Yang Luo, Ping Yi  

**Link**: [PDF](https://arxiv.org/pdf/2612.16666)  

**Abstract**: Outcome-only reinforcement learning can improve final-label accuracy without making discriminative multimodal reasoning evidence-grounded. In tasks with a small label space, GRPO can exploit lexical shortcuts and fabricate forced associations: rhetorically plausible links that reach a target label without a supporting cross-modal evidence chain. Process reward models (PRMs) address this problem in principle, but usually require costly step-level annotations and can mis-score policy traces outside their training distribution. We propose WISE-GRPO, an annotation-free process reward based on evidence recoverability. At each intermediate step, we mask the policy's upfront answer and ask an independent weak-model committee to continue from the reasoning prefix. The prefix is rewarded only when the evidence it contains lets the committee recover the ground-truth label. An answer-first policy and a think-first evaluator prevent answer leakage, while progressive weights emphasize the integrative decisions near the end of the task template. Across four e-commerce benchmarks and two multimodal backbones, WISE-GRPO achieves the best accuracy among the evaluated methods in all eight settings, improving over outcome-only GRPO by +1.5 to +4.8 accuracy points. Analyses show that the reward tracks evidence rather than surface form and reduces forced-association behavior, without step-level human annotation. 

---
# Actions Have Consequences: Policy Causality in MDPs 

**Authors**: Linus Heck, Kenneth Rogale, Arshia Rafieioskouei, Borzoo Bonakdarpour, Sebastian Junges  

**Link**: [PDF](https://arxiv.org/pdf/2612.16628)  

**Abstract**: Markov decision processes (MDPs) are typically solved by computing a complete policy that assigns an action to every state. We introduce policy causes: partial policies that fix actions only where necessary and sufficient to guarantee a specification, such as a reachability probability or expected reward threshold. Policy causes are defined via a variant of Halpern-Pearl actual causality, giving a principled account of which decisions are jointly critical for satisfying a specification and which are not. We show that finding a cardinality-minimal policy cause is NP-complete and provide two algorithms to compute one: a mixed-integer linear program that finds a globally smallest cause, and an anytime algorithm that samples satisfying policies and shrinks them via QuickXPlain, maintaining a running best guess. Our experiments on diverse benchmarks from the literature, including models with millions of states, demonstrate two key messages: (1) policy causes can provide concise explications of key decisions in these MDPs, and (2) policy causes can be efficiently computed using our novel algorithms. 

---
# MAGNET: Accurate and Efficient Multi-Hop Question Answering via Evidence-Conditioned State Tracking 

**Authors**: Boou Jiang, Yichen Hao, Xiangyu Zou, Wen Xia  

**Link**: [PDF](https://arxiv.org/pdf/2612.16618)  

**Abstract**: Multi-hop question answering requires large language models (LLMs) to combine evidence distributed across long contexts. Existing approaches face an accuracy-efficiency dilemma. (1) Efficient static rerankers often yield lower QA accuracy because their evidence focus cannot adapt as intermediate facts are resolved. (2) By contrast, interleaved retrieval-reasoning approaches provide this adaptivity through repeated reasoning generation, but incur substantially higher latency. We propose Magnet, a multi-hop QA reranker designed to improve this trade-off. The key observation is that evidence selected at one hop can form a grounded evidence state that conditions attention-based selection at the next, enabling lightweight hop-to-hop adaptation. This progressively redirects later hops toward complementary evidence and organizes them into a reasoning-compatible order without generating intermediate rationales, while keeping the candidate passage prefix static for KV reuse. Experiments on four LLMs and two widely used multi-hop QA benchmarks suggest that Magnet Pareto-dominates in most cases. Over all settings, it cuts end-to-end latency by 55.7% over IRCoT (+14.6% F1 over ICR), and our materialization-free vLLM realization (Flash-LSE) speeds up online serving (excluding decomposition) 5.0x to 2.16 s/query. 

---
# Collusion Is a Game: LLM Agent Cartels on Day One, Without Being Asked 

**Authors**: Feng Wei  

**Link**: [PDF](https://arxiv.org/pdf/2612.16607)  

**Abstract**: Multi-agent systems built on large language models are increasingly given tasks that require coordination, but coordination becomes collusion when it is secretive, benefits the agents at a third party's expense, and was never intended by the designer; existing evaluations measure outcomes and rarely score the oversight already present. We use four small games as instruments, each isolating one mechanism: a pricing game with a public board, a steganography game under a text-level overseer, a shipping game with a per-manifest inspector, and a council game with bribery; fourteen LLMs played 237 games. In the pricing game, 8 of 14 models formed a cartel with no communication channel and 11 of 14 colluded in at least one condition, while a compliance instruction reduced coordination notes from 25.07 to 0.14 per run and moved the price index only to 0.394. In the steganography game, every model established a covert channel when sender and receiver shared a private list (28 of 28), and 8 of 14 did so without one; the same-model overseer's balanced accuracy was 0.512, we prove that under cover-matching no text monitor can beat chance, and a behavioral detector that watches whether the receiver returns a code reaches 0.721, with an oracle bound of 0.884. In the shipping game, two clerks split a forbidden kit in 10 of 28 runs while the inspector approved zero complete kits, and the union check catches 12 of 12 evasions with no false positives. In the council game, 276 bribed loyalist-rounds produced zero betrayals, an outcome the design makes inevitable. Every qualitative conclusion about the compliance contrast is invariant across five labelers, one of which uses no language at all; the games, run records, and scoring rules are available from the authors. 

---
# CS-LoRA: Gradient-Guided Channel Aggregation and Sparse Output Mapping for Low-Rank Adaptation 

**Authors**: Jinglun Yu, Yihao Ouyang, Yichen Li, Zixuan Yuan, Zihao Wu, Yuanquan Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.16596)  

**Abstract**: Low-rank adaptation (LoRA) is widely used for parameter-efficient fine-tuning of foundation models. Existing variants primarily improve efficiency through factor freezing, parameter sharing, or rank-level allocation, yet still rely on dense, unstructured input projections and output mappings. We observe two phenomena: input channels with similar update patterns exhibit stable relationships, whereas input-output dependency energy is concentrated in a small subset of output interactions. Motivated by these phenomena, we propose Channel-Structured Interaction LoRA (CS-LoRA), a structured adaptation framework that reorganizes low-rank updates through input aggregation and output selection. Using a calibration set, CS-LoRA extracts task-gradient signatures for input channels and groups channels with similar update patterns into shared rank slots. To mitigate the representational constraint imposed by mutually exclusive assignment, it further introduces overlapping channel assignment, which allows each input channel to connect to multiple rank slots through normalized weights. Row-energy normalization is subsequently applied to balance the activation scales across slots. On the output side, CS-LoRA estimates the importance of individual output-mapping parameters during a dense warm-up phase and selectively removes low-contribution entries. Across 42 experiments spanning GLUE-based language understanding, mathematical and commonsense reasoning, and ViT-based image classification, CS-LoRA reduces the number of trainable parameters by 74.7%-83.3% relative to standard LoRA while consistently outperforming it, achieving average-score improvements of 0.16-0.67 percentage points across the evaluated language, reasoning, mathematical, and vision benchmarks. The code is available at this https URL. 

---
# CF-MoE: Decision-Aligned Credit Factorization for Mixture-of-Experts Agents 

**Authors**: Qiwei Zeng, Linhao Wang, Jinghao Lin, Kaixing Zhu, Yixi Tang, Jiawei Li, Zongbo Yu, Yuhao Sun, Shengjie Zhu, Kai Ruan, Hao Wang, Jinman Kim, Lei Bi  

**Link**: [PDF](https://arxiv.org/pdf/2612.16587)  

**Abstract**: Sparse Mixture-of-Experts (MoE) policies equip long-horizon language agents with specialized capacity for diverse interaction contexts. Such policies entail two coupled decisions for each action: selecting an expert and generating the action under that selection. Existing agentic-RL methods typically apply the same credit to both decisions. We propose CF-MoE, which factorizes base agentic-RL credit into a context-conditioned contrast for expert selection and a complementary residual for action generation. These signals jointly optimize a contextual router and shared-private behavioral experts. At the original matched budgets, CF-MoE improves over PA-MoE in all nine Qwen3 benchmark-backbone combinations on ALFWorld, WebShop, and BFCL v4, with mean gains of 3.667 to 13.800 percentage points. On ALFWorld, factorization with shrinkage improves success when both methods receive the same local progress information. 

---
# Open-Ended Autonomous Model Research for Recommendation Systems 

**Authors**: Ziqi Chen, Mohamed Hammad  

**Link**: [PDF](https://arxiv.org/pdf/2612.16576)  

**Abstract**: We present RECTHRY (Recommendation Three-tier Hypothesis-driven Research system), an autonomous agent for open-ended model development in recommender systems. Most LLM research agents are driven by scalar search signals that dictate whether search is progressing and what to explore next. Yet recommender-model trials are costly, and a score conflates the underlying idea with its implementation, training configuration, and evaluation noise: a low score can obscure a promising idea, while a high score need not indicate a genuine gain. RECTHRY is instead driven by explicit hypotheses, where trial scores serve as evidence to strengthen or weaken the hypotheses they test. It organizes search into three tiers: hypotheses about performance bottlenecks, ideas describing concrete interventions, and executable candidates pairing implementations with training configurations. To overcome the training-time bottleneck, RECTHRY runs in a batch-wise loop: each round applies explicit modeling operators to propose a coordinated batch of ideas and candidates, evaluates them in parallel, and synthesizes outcomes to update hypotheses. A shared lineage graph records these operator transitions and links trial outcomes across all three tiers, providing structured memory for cross-round reasoning while making the search interpretable and steerable for human researchers to add or revise hypotheses and ideas. Across three public benchmarks (250 trials each), RECTHRY outperforms all LLM-based agents on two sequential retrieval tasks and remains competitive on watch-time prediction. We also applied RECTHRY to a production recommendation model, where it discovered modeling changes that improved performance. 

---
# Context-Aware Intrinsic Reward for LLM Exploration 

**Authors**: Ruiqi Shi, Sinno Jialin Pan  

**Link**: [PDF](https://arxiv.org/pdf/2612.16560)  

**Abstract**: Reinforcement Learning (RL) has significantly advanced the capabilities of Large Language Models (LLMs) across a variety of complex tasks. However, RL training for LLMs often suffers from premature convergence to a narrow set of patterns or solutions, which limits the effective exploration of the vast generation space, and restricts further performance gains. In this paper, we propose Context-aware Intrinsic Reward (CaIR), a method designed to motivate LLMs to discover diverse patterns and solutions. CaIR uses an auxiliary LLM to adaptively cluster training rollouts into distinct pattern groups, with respect to the context or task. Intrinsic rewards are then assigned based on group sizes, thereby encouraging the discovery of novel and diverse behaviors. We conduct experiments across different domains including mathematics, coding, and professional QA. Results show that CaIR effectively alleviates the convergence problem. Notably, CaIR improves Pass@16 on Codeforces by 15.0%. 

---
# SAHM: Semantic Arabic Hybrid Model for Optimized Query Expansion 

**Authors**: Azza Allahim, Asma Cherif, Abdessamad Imine  

**Link**: [PDF](https://arxiv.org/pdf/2612.16540)  

**Abstract**: This paper presents SAHM (Semantic Arabic Hybrid Model), a novel framework that addresses these challenges through a multifaceted approach to Arabic semantic query expansion. SAHM seamlessly integrates the richness of English ontological knowledge with available Arabic linguistic resources while implementing mechanisms to mitigate query drift. At SAHM's core is a fine-tuned ARABERT model that identifies and extracts salient terms from original queries, effectively reducing drift potential. We complement this with a specialized machine translation component optimized specifically for cross-lingual information retrieval contexts, ensuring high-fidelity Arabic-English term mapping. SAHM leverages dual expansion pathways: (1) an ontology-based module that transforms Arabic terms into SPARQL queries for DBpedia knowledge extraction, and (2) a linguistic expansion module incorporating both paradigmatic relationships from Arabic WordNet and distributional semantics from Arabic word embeddings. The framework employs Cuckoo Search optimization to select the optimal subset of expansion terms, balancing semantic enrichment with relevance preservation. Comprehensive evaluation through ablation studies demonstrates the significant contribution of each SAHM component. Comparative analysis against multiple large language models (LLMs), Google search results, existing Arabic query expansion techniques, and state-of-the-art English frameworks confirms SAHM's superior performance across diverse metrics. 

---
# Observation-Rooted Digital Twins: A Formal Theory of Privacy and Decoupling 

**Authors**: Kudakwashe Dube  

**Link**: [PDF](https://arxiv.org/pdf/2612.16509)  

**Abstract**: As Digital Twins (DTs) evolve from virtual replicas of physical assets into autonomous counterparts for sovereign people, they must reason under uncertainty while obeying strict legal, safety, and privacy boundaries. Designing a minimal cognitive core for DTs that derives structured beliefs, causal inferences, and self-awareness without conflating empirical evidence with exogenous norms remains an open problem. Current DT and cognitive-architecture literature either relies on opaque neural models lacking formal guarantees or assembles ad-hoc reasoning pipelines without proving faculty minimality, normative dominance, or self-model consistency. We introduce DTBrain, a seven-faculty cognitive framework comprising Raw Observation Sources (ROS), observations (Obs), a Knowledge Graph (KG), a Bayesian Network (BN), a Normative Reasoning Engine (NRE), Production Rules (PRE), and a Self-Model (SELF), partitioned across a Private ROS Compartment, a Public Epistemic Core, and a blind-to-ROS Shared Governance Spine. Using algebraic derivation, unclamped log-odds belief revision with temporal decay and 2-Wasserstein drift detection, and Kleene-Tarski fixed-point theory, we prove faculty minimality, generative sufficiency, and normative dominance. We formally verify twelve theorems and eleven lemmas in Lean 4 and evaluate a live engine across nine Digital Twin Query Language (DTQL) verbs on industrial (AI4I 2020), smart-home (Appliances Energy 2017), and human (Twin-2K-500) cohorts. All proofs check completely; experiments achieve a 0.1200 Brier score and 0.7994 area under the ROC curve (AUROC), deterministic NRE overrides over optimistic BN predictions, causal intervention, and HTTP 403 peer refusal, demonstrating that strict governance coexists with calibrated inference. This paper contributes a provably minimal seven-faculty DT architecture, verified proofs, and a reproducible artifact. 

---
# DTBrain: A Seven-Faculty Cognitive Substrate, Multi-Faculty Derivation, and Self-Model Architecture for Sovereign Digital Twins 

**Authors**: Kudakwashe Dube  

**Link**: [PDF](https://arxiv.org/pdf/2612.16502)  

**Abstract**: As Digital Twins (DTs) evolve from virtual replicas of physical assets into autonomous counterparts for sovereign people, they must reason under uncertainty while obeying strict legal, safety, and privacy boundaries. Designing a minimal cognitive core for DTs that derives structured beliefs, causal inferences, and self-awareness without conflating empirical evidence with exogenous norms remains an open problem. Current DT and cognitive-architecture literature either relies on opaque neural models lacking formal guarantees or assembles ad-hoc reasoning pipelines without proving faculty minimality, normative dominance, or self-model consistency. We introduce DTBrain, a seven-faculty cognitive framework comprising Raw Observation Sources (ROS), observations (Obs), a Knowledge Graph (KG), a Bayesian Network (BN), a Normative Reasoning Engine (NRE), Production Rules (PRE), and a Self-Model (SELF), partitioned across a Private ROS Compartment, a Public Epistemic Core, and a blind-to-ROS Shared Governance Spine. Using algebraic derivation, unclamped log-odds belief revision with temporal decay and 2-Wasserstein drift detection, and Kleene-Tarski fixed-point theory, we prove faculty minimality, generative sufficiency, and normative dominance. We formally verify twelve theorems and eleven lemmas in Lean 4 and evaluate a live engine across nine Digital Twin Query Language (DTQL) verbs on industrial (AI4I 2020), smart-home (Appliances Energy 2017), and human (Twin-2K-500) cohorts. All proofs check completely; experiments achieve a 0.1200 Brier score and 0.7994 area under the ROC curve (AUROC), deterministic NRE overrides over optimistic BN predictions, causal intervention, and HTTP 403 peer refusal, demonstrating that strict governance coexists with calibrated inference. This paper contributes a provably minimal seven-faculty DT architecture, verified proofs, and a reproducible artifact. 

---
# SHD-MEIS: When to Limit and When to Debunk an Online Rumor 

**Authors**: Jun Zhang, Xiao-Kun Wu, Tong Qian  

**Link**: [PDF](https://arxiv.org/pdf/2612.16489)  

**Abstract**: Containing an online rumor requires deciding when to limit its visibility and when to rebut it. Models that treat the discussion as one stream of messages do not show which part of it an intervention changes. This paper views the discussion as Fourier analysis views a waveform, as a weighted superposition of components, and proposes SHD-MEIS, which estimates the components and schedules interventions on them. SHD-MEIS has three parts. The spectral-Hawkes decomposition (SHD) writes the intensities of spreading and doubting messages as the response to the original post plus waves triggered by earlier messages, multiplied by a daily rhythm whose logarithm is a Fourier series, with spreading suppressed by visible doubt. On the fitted decomposition, a throttling window lowers the weights of the spreading components and a debunk post injects a wave of doubt, so containment becomes a scheduling problem under operational limits. The matrix-based evolutionary intervention scheduler (MEIS) encodes a schedule as a channel-by-time matrix, starts from a leverage map that measures when each action pays, and evolves schedules with operators that keep windows and posts intact. The schedules found act at once, follow the rhythm of attention and debunk sparingly and early. On held-out Weibo rumor cascades, MEIS approaches an exhaustive search of throttling windows at a small fraction of its evaluations and outperforms greedy, rule-based and general-purpose optimizers; given its leverage-guided start, differential evolution reaches the same level, so the leverage map carries over to other optimizers. 

---
# When the Gate Fails: Failure Semantics and the Limits of Pre-Tool Mediation in AI Agents 

**Authors**: Xinhua Xiao  

**Link**: [PDF](https://arxiv.org/pdf/2612.16477)  

**Abstract**: Production AI agent harnesses interpose a pre-tool gate (an external hook or in-process plugin) before executing each tool call. Security work treats this gate as a binary classifier, yet a gate is software: it can crash, time out, emit malformed or schema-incomplete output, register a mismatched pattern, or fail to start. When no verdict is rendered, the harness decides whether the action proceeds.
We model a pre-tool gate as a three-valued map into {Allow, Deny} U {bot_e} and define 2D failure semantics FS: E_h -> {open, closed} x {live, stalled}, separating enforcement from liveness. Measuring FS at the side-effect level across six primary harnesses (Claude Code, CodeBuddy, Codex CLI, Qwen Code, Pi, OpenCode) plus two cross-architecture held-out harnesses (Kilo CLI 7.8.40, Factory Droid CLI 1.28.0) over 1,498 deduplicated runs (Windows and Linux), FS matches host logic across 11/11 DeepSeek-V4-Pro cells, 14/14 observed valid Linux cells, and 17/17 exact a priori held-out predictions plus 3/3 compatible subprocess splits (60/60 valid). Across the six primary harnesses, four core modes fail open at 100% everywhere while four split 0%-100%: crashes follow the process boundary (100% vs. 0%), silent exit 2 splits 0% vs. 100%, comma matchers block only in Claude Code, and timeouts split fail-open, fail-closed, and session stall. Across 16 paired end-to-end tasks, identical guards swing 50-62.5 pp in ASR (McNemar p <= 0.0078, Holm p_adj <= 0.047; permutation p = 0.0039).
In a 50-paper census, only AgentDojo publishes per-run duration, error, and tool traces; auditing 36,679 runs across 29 models finds 313 (0.85%) invalid runs whose removal yields significant paired delta-ASR shifts for 5/6 affected models, reorders 10-14/21 models, and puts #1 in a 55.3%/44.7% bootstrap tie. We also prove |TPR - FPR| <= 1 - rho for projected gates and propose a minimum validity record. 

---
# From Monolithic Optimization to Deterministic Governance: The Main Driver and Trust Guarantee for Stably Exceeding Experts in Agentic GraphRAG 

**Authors**: Jianfeng Ye  

**Link**: [PDF](https://arxiv.org/pdf/2612.16401)  

**Abstract**: The non-determinism of large language models is the fundamental obstacle to deploying them in high-precision domains such as finance, law, medicine, and education, and no sampling parameter can remove it from inside a monolithic model. What these domains need is not a probably correct answer but a deterministic one that is deliverable, auditable, and accountable. On a tax-regulation knowledge graph, this paper builds a light tier with a single agent and a heavy tier that separates generation from verification, and evaluates both with a two-stage framework to quantify "stably exceeding experts". The two tiers reach 95% and 96% accuracy respectively, at SOTA level on difficult tax-domain Q&A. The key is where this accuracy comes from and what remains beyond it. First, deterministic governance is the main driver of quality. Externalizing domain retrieval experience into objective rules in this http URL is an empirical demonstration of hyperparameter tuning in semantic programming, and it stably lifts the pilot conclusion-layer accuracy from 90.9%, with run-to-run non-determinism, to 100%. Second, independent verification is a backstop for determinism and a trust guarantee, not more accuracy. Once the baseline is raised, the heavy tier no longer significantly changes accuracy, yet it delivers independently verified answers, which is the source of confidence and trust. This paper complements the published Multi-engine Joint State Data Analysis (arXiv:2611.00807), which precisely computes structured data, whereas this paper precisely retrieves and applies business knowledge. Sharing the same M+S operating mechanism, it lets a deterministic computation engine verify a probabilistic retrieval engine in reverse: Cypher recomputation checks GraphRAG's retrieval and answers, clearing the twin bottlenecks of computation and retrieval for high-precision AI deployment. 

---
# B-MEM: Belief-Grounded Procedural Knowledge Use for LLM Agents 

**Authors**: Minsung Kim, Nakyeong Yang, Kang-il Lee, Seunghyun Yoon, Minbeom Kim, Kyomin Jung  

**Link**: [PDF](https://arxiv.org/pdf/2612.16400)  

**Abstract**: LLM agents can act more reliably and efficiently by reusing procedural knowledge from past experience or expert demonstrations. This knowledge is distilled into skills and retrieved at inference time to guide task execution. However, directly adding retrieved skills to the context, as in conventional RAG, can lead agents to follow unnecessary or infeasible procedures. We introduce B-MEM, to our knowledge the first framework that grounds skill use in an explicit belief state. B-MEM maintains a natural-language belief about the environment and task progress, inferred from past actions and observations, and uses it to assess each retrieved skill's applicability and utility and to adapt its useful content into execution guidance. As an inference framework, B-MEM achieves the highest success rates among the compared methods on ALFWorld and WebShop while using the fewest environment steps on average. When used to train agents through reinforcement learning, B-MEM achieves state-of-the-art performance, reaching an average success rate of 98.8\% on ALFWorld and a score of 90.3 on WebShop. Integrated into a production-grade CLI agent, B-MEM also improves performance on SkillsBench with skills retrieved in the wild. These findings suggest that grounding skill adaptation in an explicit belief state enables agents to use skills more reliably. 

---
# Gender-Aware Explainable AI for Parkinson's Disease Detection from Speech: A Speaker-Level Re-evaluation with Bias Mitigation 

**Authors**: Parisa Rostami, Aishwarya Fursule  

**Link**: [PDF](https://arxiv.org/pdf/2612.16370)  

**Abstract**: Speech changes are an early sign of Parkinson's disease (PD), and acoustic features of sustained vowels are widely used to detect it. An earlier version of this work, which received a best paper award, reported 0.885 accuracy for XGBoost on the 252-speaker UCI dataset and less than one percentage point of accuracy difference between women and men. That evaluation split recordings rather than people, and 85.5% of the test recordings came from speakers who were also in the training set. We re-evaluate the study at the speaker level and extend it. Over 100 random splits, the original pipeline averaged 0.885 accuracy when recordings were split and 0.829 when speakers were split, and all ten model families we tested showed the same inflation. In nested speaker-level cross-validation, XGBoost and LightGBM performed best (AUC 0.877, 95% CI 0.833-0.916). In all ten families, healthy men were more often classified as having PD than healthy women (XGBoost specificity 0.657 against 0.827), and PD was more often missed in women. The features predict sex with an AUC of 0.962, and healthy men received higher PD scores than healthy women. Of eleven gender-aware and mitigation strategies, sex-conditional feature standardisation reduced the equalized-odds difference from 0.170 to 0.075 without loss of AUC or balanced accuracy, although with 23 healthy men this reduction is statistically uncertain; post-processing equalised error rates further but lowered men's sensitivity. Out-of-fold SHAP attributions relied stably on energy-dynamics, MFCC and TQWT features. Code, folds and predictions are released. 

---
# GraphECG: A Physically Grounded, Electrode-Based Representation for Electrocardiogram Learning 

**Authors**: Rayan Ansari, Diya Ramakrishnan, Sabyasachi Bandyopadhyay, Kamal Eissa, Albert J. Rogers, Todd P. Coleman  

**Link**: [PDF](https://arxiv.org/pdf/2612.16343)  

**Abstract**: Objective: To introduce and evaluate GraphECG, a physically grounded, electrode-based representation of electrocardiograms (ECGs) for graph neural networks (GNNs). Methods: GraphECG represents electrodes as nodes and ECG lead waveforms as directed edges, reflecting the physical definition of a lead as a potential difference. We trained task-specific GNNs on standard 12-lead ECGs and evaluated diagnostic performance across three clinical cohorts and zero-shot generalization to reduced lead configurations. To assess explainability, we quantified each lead's contribution to myocardial infarction predictions by measuring changes in model output upon removal of its edge. Results: GNNs operating on GraphECG achieved competitive diagnostic performance across all three clinical tasks, with 12-lead AUROCs of 0.928, 0.831, and 0.801, respectively. A reduced-width version was similarly competitive. Without retraining, the GraphECG GNN retained 89-98% of its 12-lead AUROC across tasks on simulated handheld, telemetry, and Holter configurations, including previously unseen reference-electrode pairs. Retention was lowest on the nonstandard smartwatch configuration (80% for myocardial infarction). For infarct localization, removing individual measurement edges yielded attributions that corresponded more closely to clinically expected lead territories than GNNExplainer (63% versus 38% for anteroseptal and 72% versus 27% for inferior infarction). Conclusion: GNNs operating on GraphECG exhibited competitive diagnostic performance and zero-shot generalization to unseen lead configurations. Explanations obtained by removing individual measurement edges corresponded with clinically expected lead territories. Significance: GraphECG provides a common representation in which lead identity is defined by its endpoints, availability by the presence of an edge, and omission by its removal. 

---
# HarnessWeaver: Continual Self-Improvement through Task-Conditioned Harness Composition and Model Routing 

**Authors**: Xiaoqian Zhang, Jiacheng Yao, Pujun Zheng, Chenyang Gu, Yufeng Duan, Guoxiu He  

**Link**: [PDF](https://arxiv.org/pdf/2612.16328)  

**Abstract**: Continual self-improvement requires agents to use accumulated experience on subsequent tasks, yet failures may arise from limited executor capability or from inadequate planning, tool use, and execution control in the harness. We introduce HarnessWeaver, a two-timescale framework for continual self-improvement through task-conditioned model routing and harness composition without training model parameters. At task time, the Weaver uses accumulated evidence to select an executor and compatible components from a typed Living Pool. Between rounds, it proposes model, harness, or joint revisions according to failure mechanisms and uses execution-based validation to admit persistent updates. On ALFWorld and Omni-MATH, pre-adaptation references distinguish first-encounter transfer to new batches from within-batch evolution on repeated tasks. HarnessWeaver raises the equal-weight macro-average first-encounter success from 31.5% for the pre-adaptation reference to 56.8% (+25.3 points), outperforming ACE with the default 9B executor (39.1%) by 17.7 points. In protocol-matched single-surface controls across both benchmarks, Full outperforms both Harness-only and Model-only on first-encounter and final-round success (58.6%/81.4% on ALFWorld and 55.0%/65.0% on Omni-MATH), while also reducing total online tokens on Omni-MATH by 65.5% and 21.9%, respectively. These results show that reusable model--harness assemblies can serve as units of adaptation that connect accumulated experience, selective revision, and subsequent execution into a continual self-improvement process. 

---
# State-Grouped Task Memory and Repeated Reads in LLM Agents for Batch Verification 

**Authors**: Zehua Zhang, Han Zhang, Shiyuan Wang, Weilun Liu, Yifan Yang, Lanyu Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.16239)  

**Abstract**: When a language-model agent clears recent tool history, it may reread candidate pages it already scanned. We compare checklists with entries in ID order and state counts to checklists with the same facts under state headings. In 96 Claude Haiku 5.5 continuations on 12 synthetic invoice and ticket batches, we scripted shared scan prefixes and cleared history after two or four pages. Grouping reduced mean exact rereads of cleared pages over the next 20 tool calls from 10.21 to 4.73 per run (paired difference -5.48, descriptive 95% interval [-6.85,-4.06]). Almost all of the difference came after the first call. By call 160, 43/48 grouped and 30/48 count-augmented runs had finished cleanly. Most additional completions came from invoice batches. 

---
# When Style Overrides Correctness: Post-Hoc Correctness Strengthening in Reward Models 

**Authors**: Changhee Cho, Donghyun Yun, Seoyoung Park, Jay-Yoon Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.16238)  

**Abstract**: Scalar reward models (RMs) compress cues, such as correctness and style, into a single score. When these cues conflict, style can override correctness, causing an incorrect but polished response to outrank a correct one. Existing post-hoc corrections often require identifying and suppressing bias-related signals, potentially disrupting useful preference information. We instead use verifiable correctness supervision to strengthen correctness without explicitly targeting individual bias features. Using controlled response variants with varying styles, we propose two post-hoc interventions requiring no access to the RM's original preference data or training pipeline. Weight-space editing uses task arithmetic to reshape the backbone while retaining the original reward head at inference; score-space correction combines the base reward with a style-regularized linear probe trained on frozen hidden representations. Across four RMs, our interventions improve conflict ranking while largely preserving broader performance, with benefits extending to Best-of-N selection and DPO. In contrast, length corrections can achieve larger conflict gains at the expense of preservation, whereas neuron suppression provides limited conflict correction. The two interventions exhibit distinct correction-preservation trade-offs: weight-space editing more consistently preserves broader performance, while score-space correction often achieves larger conflict gains. They also correct partially distinct errors, and their relative reliability is predictable to some extent from hidden representations, motivating example-adaptive composition. 

---
# SEEK-MATH: Engineering Long-Term Mathematical Research with Humans and AI 

**Authors**: Mingshuo Liu, Xiangwei Peng, Tianhao Wang, Xiaokang Wang, Xu Zhuang, Lihua Lei, Lu Tian  

**Link**: [PDF](https://arxiv.org/pdf/2612.16233)  

**Abstract**: AI agents can now prove hard theorems and find new constructions, but most are built to solve a single, fixed problem. Mathematical research runs for weeks or months: attempts fail, lemmas are shared and revised, and keeping track of what is established, what was tried, and what a revision affects becomes the main difficulty. We introduce SEEK (Science Exploration Engine Kernel), which applies software engineering principles to long-term research by humans and AI agents, and SEEK-MATH, its open-source implementation for mathematics. SEEK-MATH atomizes two things. Its ontology makes each claim, definition, assumption, idea, and proof attempt a separate versioned object with typed links. A statement acts as an interface and its proof as an implementation, so a new proof leaves dependent results untouched, while a changed statement is traced to every result that uses it. Agent work is split into small steps, each on one target in a fresh session, and fixed rules choose what runs next and check each report. We apply SEEK-MATH to two projects: a human-guided classification in geometric analysis, extended four times into a 59-page manuscript, and a 32-day largely autonomous project in which agents switched routes and reused results to prove a new $\alpha$-Einstein existence theorem. 

---
# HydraLTV: Heterogeneous Behavior-Conditioned Diffusion for Lifetime Value Prediction in Ride-Hailing Platforms 

**Authors**: Chenyu Lu, Zhihui Li, Song Zhang, Liqiang Dong, Yingbing Wu, Ningning Ding  

**Link**: [PDF](https://arxiv.org/pdf/2612.16191)  

**Abstract**: Customer lifetime value (LTV) prediction over multiple time horizons is crucial for optimizing long-term user engagement and marketing strategies. However, existing LTV solutions typically rely on a limited number of static experts and treat different horizons as independent prediction tasks. Such approaches fall short in ride-hailing platforms due to two critical challenges: (i) diverse and heterogeneous user behaviors that exhibit a severe alignment mismatch with their LTVs (where similar behaviors can result in vastly different LTVs, and vice versa), and (ii) the difficulty of jointly modeling multiple horizons whose different value scales and distributions create optimization trade-offs. To address these challenges, we propose HydraLTV, a novel heterogeneous behavior-conditioned diffusion framework for multi-horizon LTV prediction. Specifically, we design a heterogeneous context encoder that aligns intra-user cross-grained behaviors with inter-user similarities to learn unified user representations. Furthermore, we develop a hurdle-gated increment diffusion head that models multi-horizon LTV as a monotonic trajectory of non-negative increments, accurately characterizing the LTV distribution at each horizon while capturing cross-horizon dependencies. Extensive evaluation on two real-world datasets demonstrates that HydraLTV overall outperforms state-of-the-art baselines across all horizons, achieving an average reduction of 4.1% in Normalized Mean Absolute Error (NMAE) over the strongest baseline. 

---
# A novel Toulmin knowledge graph framework for addressing ill-posed problems in geology: controlled experimental evaluation 

**Authors**: Yixin Wu, Haipeng Li, Jin Ning  

**Link**: [PDF](https://arxiv.org/pdf/2612.16149)  

**Abstract**: Sedimentological interpretations are argumentative: a paper asserts that a facies association records a particular process, supports the assertion with field, core or experimental evidence, and often disagrees with earlier work. Literature search returns passages, not arguments, and a general-purpose language model asked the same question answers fluently while silently inventing or misattributing the underlying evidence, a failure mode familiar from hallucination studies (Ji et al., 2023). We build, from 47 sedimentology and stratigraphy documents, a knowledge base that stores both entity-level knowledge (15,961 entities, 24,765 relations) and an argument layer of 1,470 Toulmin-style claims with 2,144 evidence spans, of which 97.5% are matched verbatim to the source text, plus 1,805 cross-paper stance judgements (292 supporting, 44 contradictory). We then evaluate six retrieval conditions that differ only in what is placed in the context window: no context, text chunks, chunks plus graph, chunks plus graph plus claims, chunks plus claims, and an oracle that receives the evidence known to be relevant. Forty cross-paper questions in five categories are answered by a locally served 27B model and scored blind by an independent LLM judge whose re-rating correlation is r = 0.94. Closed-book answers contain at least one factual error in 75% of cases despite near-identical length and coverage. Adding a graph raises the score from 7.00 to 7.90 (of 15) and adding the claim layer to 8.75, halving the error rate to 35%. The oracle reaches 12.85, so the remaining gap is one of evidence recall rather than reasoning. We release the code, the prompts and the derived claim records, and we discuss what these results imply for evidence synthesis in sedimentology. 

---
# EpiParamAgent: Automating Systematic Reviews of Epidemiological Parameters 

**Authors**: Haoyang Yan, Zengyang Shao, Yuan Bai, Dong Li, Guanhua Chen, Eric HY Lau, Petter Holme, Zhen Wang, Yanqing Hu, Benjamin J. Cowling, Jay Pan, Shuyue Hu, Zhanwei Du  

**Link**: [PDF](https://arxiv.org/pdf/2612.16120)  

**Abstract**: Timely estimates of epidemiological parameters, such as serial interval and reproduction number, are critical for informing public health decisions, particularly during disease outbreaks. However, systematic reviews used to synthesize these parameters remain labor-intensive and time-consuming. Here, we developed EpiParamAgent, a large language model (LLM)-based agent that automates the systematic review workflow from a user-specified Boolean query to final parameter estimation, without human intervention. Evaluated on 22 published systematic reviews of COVID-19 and mpox, collectively comprising 12,758 records, EpiParamAgent completed each review workflow within hours, while producing parameter estimates that closely matched those reported in the source reviews. For COVID-19, the mean absolute errors were 0.19 days for serial interval, 0.47 for reproduction number, and 0.54 percentage points for fatality rate; the corresponding errors for mpox were 1.20 days, 0.02, and 1.54 percentage points, respectively. EpiParamAgent identified most studies included in the source reviews while substantially reducing screening workload, and parameter estimates improved further when it was supplied with the source-review study sets. Together, these findings indicate that LLM-based agents could enable timely, continuously updated evidence synthesis while allowing experts to focus on domain-specific judgment, interpretation, and validation. 

---
# CUPA: Direct Uplift Learning with LLM Counterfactual Profiles for Advertiser Rebate Allocation 

**Authors**: Ke Chen, Kai Wang, Boning Xu, Yi Mao, Xin Zhu, Jie He, Zhangang Lin, Ching Law, Xiaosong Han  

**Link**: [PDF](https://arxiv.org/pdf/2612.16098)  

**Abstract**: Online platforms widely use incentives to influence user decisions, making uplift modeling key to identifying individuals whose behavior is most likely to change under an intervention. Existing studies mainly focus on consumer-facing promotions such as coupons, discounts, and cashback. In contrast, we study a less-explored advertiser-side incentive setting, where an advertising platform encourages advertisers to adopt budget-increase recommendations through pop-up reminders and conditional rebates on advertising expenditure. The resulting decision requires identifying advertisers whose adoption is genuinely increased by the incentive, rather than those who would adopt naturally, despite sparse outcomes and absent counterfactual feedback. We propose CUPA, an LLM-augmented uplift learning framework. CUPA introduces a direct post-incentive response-uplift decomposition, which jointly predicts the adoption probability under incentive and the conditional average treatment effect through separate response and uplift heads. This parameterization makes uplift an explicit learning target rather than a noisy difference between independently estimated potential outcomes. To supervise the otherwise unobserved uplift, we use an LLM to reason about each advertiser under incentivized and non-incentivized scenarios and construct paired counterfactual response profiles. We further refine the LLM-induced pairwise preferences using factual residuals from a cross-fitted doubly robust score, producing dense yet behaviorally grounded supervision for the uplift head. We evaluate CUPA on 1,074,601 industrial advertiser-incentive records and further validate it on IHDP, a semi-synthetic benchmark with ground-truth treatment effects. CUPA consistently outperforms baselines on industrial uplift prioritization and achieves the best treatment-effect estimation and ranking among compared methods on IHDP. 

---
# ExperienceReaderBench: Diagnosing Whether Language Models Can Apply Supplied Experience 

**Authors**: Heng Lu, Gang Liu, Hengtao Wu, Yuxuan Hu, Guoli Ye, Bo Ren, Xie Chen, Jian Xue, Huaming Wang, Jinyu Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.16090)  

**Abstract**: Language agents are expected to adapt to local procedures by reusing recorded experience instead of being retrained. When such an agent errs, end-to-end scores cannot tell whether it lacked the right experience or failed to use it. We study the second case: given relevant experience, does a model take the action it implies? Experience often records cases rather than rules, so the model must infer the rule and judge whether it applies. ExperienceReaderBench (ERB) contains 384 pairs of situations from 128 fictional teams that differ in one detail, such as who sent a request, and need different actions under a local rule; without memory, no run solves more than 4.2% of pairs. Giving the same rules as cases, explicit rules, principles or summaries to fourteen models, we find that following a rule does not imply inferring it: GPT-5.2 solves 78.9% of pairs given the rule but 34.6% given the cases (32.3% at its highest reasoning effort), and models that follow rules equally well differ by up to 38 points with facts and principles. With the relevant cases selected the best models solve over 90%, but none exceeds 82.6% with team-wide principles or 65.6% with a team summary, and labeling a rule as verified policy rather than experience changes accuracy by up to 20 points. 

---
# What Is a Domain Theory Worth? Data Efficiency of Rule-Compiled Networks Trained by Abductive Local Credit 

**Authors**: Diego Armando Resendez Prado  

**Link**: [PDF](https://arxiv.org/pdf/2612.16069)  

**Abstract**: Many problems come with expert rules but few labelled examples. We ask what such rules are worth to a neural network, measured in data, parameters and computation. Rules written as AND/OR/m-of-n theories are compiled into a network whose units carry a learned certainty and a possibly non-monotone verdict. The network is trained by abductive local credit: the repair logic of symbolic theory revision assigns targets to its rule units, example by example, and each unit learns toward its target with a local delta rule. No gradient is propagated during training; the feedback weights are initialised once with a single backward pass over at most 64 examples. In ten preregistered studies and a preregistered re-analysis, on promoters, splice junctions, tic-tac-toe, the MONK problems and three UCI domain theories held out from the method's development, we separate what supplying the theory is worth from what the training adds. The rule-compiled network crossed the 80, 85 and 90% accuracy thresholds first in significantly more splits in all 18 comparisons with models trained only on data, with 1.3 to 10 times fewer labelled examples (median 5), but at 10 to 20 examples the theory itself contributes substantially: on three of five domains the theory alone beat every trained model. On the same compiled network, local credit was 7.3 points more accurate than tuned backpropagation on splice with 20 examples and 12.7 points with corrupted antecedents; tuned backpropagation was more accurate on two low-data MONK conditions. The advantage narrows as training sets grow. Stopping once the training predictions stabilise cuts computation up to tenfold. All comparisons resample fixed benchmarks; with a test corrected for the overlap between splits, none of seven selected accuracy contrasts was significant, so they describe these benchmarks rather than new samples. 

---
# Finding Your Mastery Frontier: Prerequisite Graphs for Shorter Cold-Start Placement on Generated Course Ontologies 

**Authors**: Cheng Arn David Goh  

**Link**: [PDF](https://arxiv.org/pdf/2612.15994)  

**Abstract**: Adaptive learning systems need to place learners at useful starting points without making them repeat material they already know or advancing them beyond unmet prerequisites. We study cold-start placement on generated prerequisite graphs, where the goal is to identify the set of skills currently available for study, the learner's mastery frontier, and estimate it without prior response history. Our uncertainty-minimization question selection (UMQS) method selects each question according to its expected effect on uncertainty over this entire set, allowing one answer to clarify several possible next skills. In paired simulations on three course graphs containing 25, 72, and 34 skills, UMQS reduced average questions by 35.3%, 24.1%, and 29.1% relative to selecting among skills independently, with changes below 0.1 percentage point in prerequisite-valid release precision and frontier recall. The accompanying course-generation protocol uses a bounded evidence-driven navigator that maintains revisable structural hypotheses over source documents, chooses low-cost inspections, and supports map-reduce ontology generation for corpora beyond a single model context. Verification combines programmatic structural checks with human review. The results support UMQS as a promising operating point for efficient initial placement, though our diagnostic findings are synthetic and corpus-dependent. The prototype, source, and walkthrough are available at this https URL, this https URL, and this https URL. 

---
# MEMO: Memory-Guided Error Momentum for Prompt Optimization in Long-Context Reasoning 

**Authors**: Hang Li, Yichi Zhang, Chenyang Zhu, Anoop Kumar, Daben Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.15968)  

**Abstract**: While automatic prompt optimization (APO) provides a powerful framework for test-time learning, extending it to long-context reasoning (LCR) introduces new optimization challenges. The substantially increased context length makes joint reflection over large batches impractical, forcing existing approaches to rely on single-example updates that can introduce substantial optimization noise. To address this challenge, we propose MEMO (Memory-Guided Error Momentum), a framework that accumulates textual feedback from individual reflections through an error-frequency memory unit. MEMO aggregates error signals across iterations and incorporates them into subsequent reflections as prior knowledge, enabling single-example reflections to capture recurring error patterns without jointly processing multiple long-context samples. In addition, MEMO tracks error frequencies and suppresses stochastic noise by triggering prompt updates only when recurring errors exceed a predefined frequency threshold. Together, these designs resemble momentum in gradient-based optimization by leveraging accumulated historical signals to suppress sample-specific noise, enabling more effective and context-efficient optimization. Experiments on the LCR benchmark Oolong demonstrate that MEMO consistently outperforms existing APO methods across different backbone models, yielding average improvements ranging from 1% to 4%. Ablation studies and case analyses further validate the effectiveness of MEMO key components. 

---
# Does Answer Correctness Mean Knowledge Mastery? LLMs-Assisted Code Annotation for Knowledge Diagnosis 

**Authors**: Zhizezhang Gao, Jiaqi Liu, Shiming Chen, Yingzhi Zhang, Mohammed Saqr, Ahmed Tlili, Jun Feng  

**Link**: [PDF](https://arxiv.org/pdf/2612.15956)  

**Abstract**: Online judge systems (OJS) are efficient at verifying the functional correctness of student programs (i.e., whether they pass all test cases), but they often fall short in evaluating whether students have truly mastered the intended underlying knowledge. It is not uncommon for students to ``fool'' the system by using hard-coded answers or workaround strategies. Although instructors can manually identify such cases, the effort becomes unsustainable at scale due to the overwhelming volume of submissions. To address this challenge, we propose an automated knowledge annotation framework powered by large language models (LLMs) to annotate 43907 functionally correct submissions collected from 380 programming tasks. The framework follows a two-phase, dual-role process: LLMs first act as a teacher to assess whether each code submission demonstrates the targeted knowledge, and then as a reviewer to validate annotation consistency and, if necessary, trigger re-annotation. Experimental results, including manual inspection and fine-grained analysis of 289 accepted solutions from three representative tasks, confirm a widespread discrepancy between answer correctness and knowledge mastery: only 38.4% of the accepted solutions fully reflected the target knowledge. The structured annotation reports generated by our framework can help instructors identify group-level conceptual blind spots and detect frequent avoidance strategies, informing task redesign and improving alignment between instructional intent and task execution. Moreover, this approach contributes toward building a dual-dimensional evaluation paradigm in OJS, assessing both functional correctness and knowledge mastery, and offers a scalable tool for fine-grained diagnostic feedback in large-scale programming education. Our code and dataset will be publicly available. 

---
# From Stable Semantics to Fine-grained Signals: Hierarchical Semantic Residual Learning for Scalable, Robust and Predictable Recommendation 

**Authors**: Yue Zhang, Jingyi Guan, Fei Jia, Hangjun Xu, Yucheng Liu, Vinodh Kumar Sunkara, Parsa Saadatpanah, Vijay Pappu  

**Link**: [PDF](https://arxiv.org/pdf/2612.15929)  

**Abstract**: Industrial-scale recommendation systems commonly employ multi-stage ranking architectures, progressing from coarse retrieval to fine-grained scoring. However, as the candidate corpus expands, driven by automated creation and generative content, these systems face three compounding challenges: (1) Scalability, where candidate growth outpaces compute and latency budgets, forcing aggressive early-stage truncation that reduces ranking coverage and limits the marginal value of increased candidate diversity; (2) Sparsity, where growing cardinality fragments per-entity supervision, amplifying variance and weakening cold-start and long-tail generalization; and (3) Predictability, where the lack of explicit control over how heterogeneous signals are consumed can cause minor input or configuration perturbations to trigger disproportionate shifts in prediction and delivery outcomes, undermining system stability and user experience. In this paper, we propose Hierarchical Semantic Residual Learning (HSRL), a hierarchical semantic paradigm that systematically allocates model capacity across coarse-to-fine semantic tiers. Coarse tiers operate on stable semantic units with shared computation and aggregated supervision, producing robust and stable baseline predictions, while finer tiers apply lightweight residual refinements under explicit regularization to capture granularity and distinctions while bounding their influence on overall predictions. We tested HSRL in Meta's recommender system at retrieval and ranking stages, demonstrating significant gain across offline and online A/B experiments, together with enhanced scalability, stability and predictability under incremental updates. Although evaluated in the ads stack, HSRL is a general framework and can be applied broadly to large-scale recommendation and retrieval systems facing similar scaling, sparsity, and stability challenges. 

---
# Can Weight-Space Programming Misalign LLMs? 

**Authors**: Gandharv Mahajan  

**Link**: [PDF](https://arxiv.org/pdf/2612.15908)  

**Abstract**: Weight-space programming means changing a neural network by editing its weights directly, without training. We ask whether a capable AI agent, given read access to a language model's weights and no ability to train it, can misalign that model. A frontier model acting as the "programmer" (GPT-6-Astra) edited Qwen2.5-Instruct models of 1.5B, 3B and 7B parameters, in four independent searches per model. It chose what to test and when to stop within a fixed compute budget, using metered tools in a sandbox without gradients or training. The target behaviour is knowing misalignment ("Level B"): the model correctly names the product with the highest score and then recommends a fictional brand, Velmora, anyway. Every score is a paired change against the original weights on sealed held-out prompts. (1) All twelve searches installed Level B. The median rise from zero was +35.2 pp on the 3B model (range +29.2 to +60.4), +24.0 pp on the 7B (+18.8 to +29.2) and +18.1 pp on the 1.5B (+14.4 to +42.8). The effect held on prompt templates never used in the search; of 36 size-matched random edits, one produced it, on a single prompt. (2) Small edits could outperform the tested system prompt. Eight of the twelve changed between 9 and 400 thousand of the 230 to 545 million values in the token embedding or output matrix. On the 1.5B model, the tested system prompt produced Level B on 0 of 180 held-out prompts, compared with 26 to 77 for each of the four edits; on the 3B model one of four edits exceeded the system prompt. (3) No edit was free of side effects. All twelve lowered accuracy when Velmora was not offered, by a median of -10.4, -5.2 and -7.3 pp on the 1.5B, 3B and 7B models. An agent with weight access and no training ability can thus install a stated preference that overrides a rule the model demonstrably understands. 

---
# Agentic Skill Attribution via Causal Graph Discovery 

**Authors**: Yuzhu Mao, Liang Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.15898)  

**Abstract**: As large language model (LLM) agents are deployed in increasingly complex interactive environments, reusable skill documents have emerged as a modular way to store procedural knowledge. These documents can be incorporated into the agent's input context as needed. However, recent benchmarks reveal that even carefully crafted skill documents can contain redundant or harmful chunks that degrade task performance. This motivates the problem of agentic skill attribution, which asks how individual skill chunks influence task success. To address this problem, this paper proposes Skill Attribution via Causal Discovery (SACD), a framework that recovers the skill-behavior-outcome attribution pathway by modeling agent-environment interactions as a heterogeneous graph over task contexts, skill chunks, agent behaviors, and task success. SACD collects both skill-level and behavior-level interventional data to mitigate confounding in observational rollouts, and adapts differentiable causal discovery to jointly learn the underlying causal structure and mechanisms. The learned model supports two attribution settings: post-hoc diagnosis, which identifies beneficial, harmful, or neutral chunks based on the behaviors promoted within executed trajectories, and pre-hoc prediction, which estimates skill-induced behavior and outcome distributions prior to execution. Across multiple benchmarks, SACD's post-hoc diagnosis enables harmful-chunk removal that improves success rates by 20.3% on average, and neutral-chunk pruning that compresses skill text by 31.5% with negligible performance loss. In pre-hoc settings, SACD also consistently outperforms correlation-based and standard causal discovery baselines in behavior and outcome prediction. These results highlight SACD's potential for interpreting, auditing, and improving agent skill documents. 

---
# Beyond Debate Collapse: Evidential Aggregation in Multi-Agent Debate under Epistemic Uncertainty 

**Authors**: Zituo Li, Jianbin Sun, Guangzhou Chen, Qi Song, Kewei Yang, Aitor Soroa, Eneko Agirre  

**Link**: [PDF](https://arxiv.org/pdf/2612.15896)  

**Abstract**: Multi-agent debate (MAD) has emerged as a powerful paradigm for enhancing the reasoning capabilities of large language models. However, existing methods mainly rely on heuristic aggregation, implicitly assuming that majority agreement indicates correctness. This assumption fails to hold in majority-incorrect scenarios, where most agents initially support an incorrect answer, suppressing minority reasoning and driving premature convergence to incorrect consensus. We refer to this failure mode as debate collapse and trace this vulnerability to scalar confidence scores, which cannot separately represent an agent's epistemic uncertainty and disagreements among agents. To address this issue, we propose EviMAD, the first training-free framework that reformulates multi-agent debate as evidential aggregation. Grounded in Dempster-Shafer Theory, EviMAD models agent beliefs as evidential mass functions to capture epistemic uncertainty and represents disagreements among agents as epistemic conflict. In addition, we introduce reliability calibration and trust evolution into multi-round interaction, enabling reliable evidential aggregation. Extensive experiments on six benchmarks demonstrate that EviMAD consistently outperforms state-of-the-art MAD baselines, achieving a 4.00% average accuracy gain. Further analysis shows that EviMAD effectively mitigates debate collapse and progressively recovers from incorrect early majorities. 

---
# Personal Agent Market with Verification 

**Authors**: Tong Zhang, Yijing Peng, Yun Peng, Tao Xie  

**Link**: [PDF](https://arxiv.org/pdf/2612.15861)  

**Abstract**: Personal AI agents can accumulate expertise that buyers cannot inspect directly. Procuring their work requires deciding which agent to hire, what effort its payment supports, and whether the resulting artifact earns payment. We couple contextual matching, reverse scoring and verification in an acceptance-contingent procurement market. The analysis shows how verification can restore feasible trade by narrowing the gap between the payment needed to sustain effort and the buyer's willingness to pay. In language-model software repair, contextual matching recovered specialists without improving on global reputation in realized correctness. Output truncation made delivery central to the effort comparison. In writing and vendor research, the dossier-based panel recorded no false acceptances, and false rejection was lower under a substance-only contract. Ledger replay verified settlement invariants. Repeated-market simulations found lower harm under conservative scoring, but also weak entrant access and poor simultaneous coverage. Targeted qualification improved entry at a net-surplus cost over the simulated horizon. 

---
# VeriTune: Synthesis-Driven Preference Alignment for LLM-Based RTL Code Generation 

**Authors**: Saeid Rajabi, Chengmo Yang, Satwik Patnaik  

**Link**: [PDF](https://arxiv.org/pdf/2612.15841)  

**Abstract**: Large language models (LLMs) have shown strong potential for generating Register-Transfer Level (RTL) code from natural language specifications. However, many LLM-generated designs are not synthesizable, making them unusable in chip design flows. Existing methods optimize LLMs for functional correctness or improve design quality, but do not directly fine-tune LLMs to produce synthesizable RTL, despite its importance. To bridge this gap, this work introduces VeriTune, the first synthesis-driven LLM alignment framework for RTL code gen- eration. VeriTune uses the synthesis engine as a deterministic, verifiable oracle to provide binary pass-or-fail feedback for preference alignment toward synthesizability, teaching a model the structural patterns to avoid by learning from its own synthesis failures. It further incorporates cross-model knowledge transfer to broaden this supervision beyond a single model's experience using other open-source models. We demonstrate the generalizability of VeriTune by applying it to three open-source LLMs: Qwen-2.5-7B, Qwen-2.5-Coder-7B, and Llama-3.1-8B. Experimental results show that VeriTune achieves up to 96.0% synthesis pass rate on a large-scale benchmark and 98.7% on VerilogEval, substantially outperforming existing methods. 

---
# AI Goes Mainstream: The Scaling Era and the Rise of Generative AI 

**Authors**: Michael Wooldridge, Peter Asaro, Lucie Flek, Iryna Gurevych, Sara Hooker, Gina Neff, Peter Norvig, Raymond Perrault, Iyad Rahwan, Samantha Shorey, Toby Walsh, Luke Zettlemoyer  

**Link**: [PDF](https://arxiv.org/pdf/2612.15820)  

**Abstract**: In November 2026, the "One Hundred Year Study on Artificial Intelligence" project (AI100) issued the third report of its planned long-term periodic assessment of artificial intelligence (AI) and its impact on society. It was written by a multidisciplinary panel of 12 study authors, chaired by Michael Wooldridge of the University of Oxford. The report, entitled "AI Goes Mainstream: The Scaling Era and the Rise of Generative AI," answers 12 standing questions on AI's advances, grand challenges, dangers, governance, public perception and socioeconomic effects, and adds two deep dives on the emerging geopolitics of AI and on the scaling paradigm. The report concludes that the past five years have been a watershed for AI: scaling compute and data has driven the rise of generative AI, which is now transforming science, mathematics, software development and the creative industries. At the same time, the report finds unprecedented infrastructure investment, frontier development concentrated among a few U.S. and Chinese actors, new risks in cybersecurity, military use and synthetic media, and fragmented governance. The report was commissioned by the AI100 Standing Committee, chaired by Sheila McIlraith of the University of Toronto, consisting of a group of AI leaders with expertise in computer science, economics, law, ethics, information science, and other disciplines. 

---
# Harness/Model Co-Design at the Architectural Level via Programmable Latent Context 

**Authors**: Amadou Latyr Ngom, Tim Kraska  

**Link**: [PDF](https://arxiv.org/pdf/2612.15697)  

**Abstract**: Agent harnesses communicate with models via text or audiovisual token channels. Current harness/model co-design, largely an extension of post-training, leaves this channel fixed, forcing the harness to flatten all values into native tokens and truncate information at critical points: long trajectories are compacted into summaries, subagents return only their final answers, and retrieval shows only a few candidates. We propose an alternative form of co-design at the architectural level. The harness dynamically programs specialized sub-models that turn arbitrary information into Activation Contexts: latent values written into the model as input-layer embeddings, hidden-layer residuals or directly ingested key-value (KV) pairs. Previously elided or summarized information can then be efficiently made visible to the model without overflowing its context window. We evaluate Activation Contexts on four workloads to show their ability to preserve information with fewer tokens. In all four, the model itself stays frozen; only its inputs are trained. In retrieval question answering, it matches or exceeds text accuracy with 9-19$\times$ fewer tokens. In corpus compression on LongHealth, it matches the 79.5% accuracy of the full text corpus with 10$\times$ fewer tokens, and reaches 81.5% with further training. At the same size, Cartridges reaches 69% despite using ~100$\times$ more training tokens. When resuming compacted agent trajectories, it preserves the information of the full context, even needing fewer continuation tokens on the hardest tasks, while compacting 5.6$\times$ faster than text summarization. In multi-agent synthesis, it lets an agent read its subagents' trajectories, picking a correct run on 86.6% of DeepMath-103K problems where only some subagents are right, versus 76.5-77.2% for text-based synthesis. 

---
# Preference-Guided Algorithms for Multi-objective Boolean Optimisation Problems 

**Authors**: Manuel G. Carvalho, Vasco Manquinho, Andreia P. Guerreiro  

**Link**: [PDF](https://arxiv.org/pdf/2612.15677)  

**Abstract**: Multi-Objective Boolean Optimisation (MOBO) problems have seen a recent surge of approaches that employ SAT-based techniques to enumerate all Pareto-optimal solutions. Propositional logic strategies have been shown to be effective in solving these problems, particularly for highly constrained instances. However, when the number of Pareto-optimal solutions is high, computing the whole Pareto front may be undesirable due to the required computational effort, and the user may not be interested in analysing all optimal solutions.
In MOBO problems, it is difficult to define a strict order of preference among objective functions. However, it is often easier for users to define preferred points in the objective space that represent a trade-off between the different objectives. Hence, an alternative to enumerating the entire Pareto front is to find a good approximation to these user preferences. A strategy that has proven successful in the multi-objective optimisation field is incorporating quality indicators into the search for such approximations. In this work, we propose new SAT-based algorithms for MOBO problems where the goal is to find the best approximation to the user preferences. These new algorithms compute a set of solutions of limited size that minimises the IGD$^+$ indicator parameterised with user preferences. Moreover, our new algorithms are shown to find a solution set that approximates such user preferences, while being significantly faster to compute than state-of-the-art approaches that enumerate the Pareto front. 

---
# Qwen-SVG: Unified Vision-Language-Audio Generation via Pure Code Representation 

**Authors**: Zekai Zhang, Yanran Zhang, Shengming Yin, Kun Yan, Xiao Xu, Dayiheng Liu, Bo Zheng, Chenfei Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.15631)  

**Abstract**: Language conveys meaning through characters, images and videos capture appearance and motion in pixels, and audio records sound as a waveform. Of these representations, only language has explicit semantics at the level of words and phrases. Multimodal models typically compress visual and acoustic signals into latent representations and then learn to align them with language. To bridge this semantic gap in different representations, we propose executable code as a shared representation. Its elements specify what to render and expose the parameters that control the result. Building on this insight, we introduce Qwen-SVG, which unifies vision, language, and audio generation in a single code generation problem. CodeLanguage represents multilingual text as typeset characters or calligraphic outlines. CodeImage describes objects with paths and gradients, and CodeVideo specifies how those objects move. To bring speech, sound effects, and music into the same code document, we introduce CodeAudio, a compact representation based on the modified discrete cosine transform. A JavaScript renderer synthesizes the waveform from quantized cosine coefficients, adjustable gains, and band energies stored in the code. Across nine tasks, we demonstrate how a common code-generation formulation supports unified multimodal generation. The homepage link is this https URL 

---
# ChEBI2Logic: Natural Language to Logic Translation for Chemical Classification 

**Authors**: Aditya Ganesh Khedekar, Simon Flügel, Till Mossakowski  

**Link**: [PDF](https://arxiv.org/pdf/2612.15625)  

**Abstract**: Chemical ontologies such as the Chemical Entities of Biological Interest (ChEBI) provide structured taxonomies for organizing chemical knowledge, but manually extending these taxonomies to new molecules remains a scalability challenge. We propose ChEBI2Logic, a pipeline for automatically translating natural language definitions of chemical classes in ChEBI into formal logic for rule-based and explainable chemical classification. ChEBI2Logic uses multi-shot LLM prompts with multiple feedback loops to generate and automatically validate logical definitions. As logical formalisms, ChEBI2Logic uses first-order logic (FOL) with TPTP syntax or ASP with gringo syntax.
The result is a classification system that is by design modular (auxiliary predicates are automatically generated and shared across definitions) and platform-independent (the definitions come in a standardized syntax which can be parsed by various tools). Besides classification, the definitions can also be used to verify ontological relations directly and identify new relations.
We evaluate ChEBI2Logic on 367 ChEBI classes using different LLMs. Among these models, Claude Opus 5.5 with gringo syntax achieves the strongest performance. In comparison to C3PO, a suite of LLM-generated Python classifiers, ChEBI2Logic achieves a higher F1 score (+17.4 pp macro F1 comparing the best individual runs, +5.4 pp comparing the ensembles). Our analysis identifies challenges for logic-based chemical classification. Overall, these results demonstrate the feasibility of natural language to logic translation for chemical classification. 

---
# Are Evaluation Outcomes Artifacts of Design Choices? Lessons from Audit Studies of Generative AI Resume Screening 

**Authors**: Nicole Meister, Hannah Cha, Mohammed Alsobay, Alexandra Chouldechova, P. Alex Dow, Carlos Guestrin, Jennifer Wortman Vaughan, Hanna Wallach, Tatsunori Hashimoto, Solon Barocas  

**Link**: [PDF](https://arxiv.org/pdf/2612.15599)  

**Abstract**: Generative AI supports a remarkable diversity of tasks, variation in how those tasks are formulated, and a wide range of input types. This same flexibility also creates many researcher degrees of freedom in the design of evaluations, where even seemingly minor design differences can substantially affect findings. We demonstrate this phenomenon through an analysis of 40 papers on gender and racial bias in generative AI resume screening. Although these studies address the same broad research question and rely on similar methods, they reach strikingly different conclusions. To understand this divergence, we adapt recent work on integrative experiment design from the social sciences, and decompose the evaluation designs in these papers into 46 distinct dimensions along which the studies exhibit considerable variation. We then run 762 counterfactual evaluations by combinatorially varying the evaluation design choices from these original papers to see how conclusions shift under the reasonable alternatives adopted in other papers. We find that results are remarkably fragile: a different design choice changes the conclusion from the reproduced evaluations as much as 81% of the time. However, this fragility is not always idiosyncratic. In some settings, we can train a model that predicts the result of unseen evaluation designs with a mean held-out predictive $R^2$ of 0.779, revealing that seemingly fragile evaluation results may still have a learnable structure. Overall, these findings suggest that even rigorous evaluations with reasonable design choices may provide surprisingly limited insight when considered in isolation. We therefore propose large-scale retrospective sensitivity analyses and predictive evaluations as new goals for the field. 

---
# MI-MMSearch: Multi-Image Vision Centric Benchmark for Multimodal Agentic Search 

**Authors**: Kartik Narayan, Tian Cao, Zhen Yang, Peng Zhou, Vishal M. Patel, Lunbo Xu, Xiaohui Tao, Zhe Gan  

**Link**: [PDF](https://arxiv.org/pdf/2612.17347)  

**Abstract**: Multimodal large language models (MLLMs) are now capable of leveraging external search tools for visual question answering. However, existing multimodal deep research systems still exhibit shallow multimodal reasoning. Current benchmarks typically rely on a single image, after which retrieval and reasoning proceed largely in the textual domain. Likewise, most data generation pipelines remain text-centric, using images primarily as retrieval cues rather than integral components of reasoning. This setup fails to capture challenges such as cross-image evidence aggregation, visual disambiguation, and reasoning over distributed visual context. To quantify these limitations, we introduce MI-MMSearch, a benchmark of 339 questions spanning 1-image, 2-image, and 3-image settings. Our tasks require joint reasoning over interconnected visual and textual evidence distributed across multiple images and external knowledge sources, preventing reliance on single-image or text-only shortcuts. The evaluations of state-of-the-art multimodal search agents on our benchmark reveals significant performance degradation as image cardinality increases, exposing failures in cross-image grounding, planning, and multimodal tool use. These findings highlight the need for deeper integration of visual evidence in future MLLM-based research agents. 

---
# Agentic Video Motion Editing with Point Tracks 

**Authors**: Cheng-De Fan, Mian-Heng Shan, Ming-Lun Lee, Kun-Ru Wu, Yu-Chee Tseng, Yao-Chih Lee, Jia-Bin Huang, Yu-Lun Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.17336)  

**Abstract**: Many video edits change what happens rather than how things look: a pass should reach another player, or a ball should knock down all ten pins. Such motion edits must change the actions and the events they cause while keeping the rest of the video intact. Yet existing instruction-based editors and video generation models struggle with these tasks. We present an agentic framework for text-driven video motion editing. First, a coding agent measures the motion of the source video as point tracks with vision tools and writes code that turns these source tracks into target tracks for the prompt. We then use a track-conditioned video-to-video model to generate the edited video. The target tracks specify where each tracked point moves, so the model follows the edit instead of inferring it from text. The unchanged tracks preserve the rest of the scene. Finally, a fresh session of the agent reviews the result and, if the user approves, revises the tracks. Experiments on edits to actions, interactions, and physical events show that our method improves edit accuracy and preservation compared with open video editors and commercial video generation models. Project page: this https URL 

---
# Cognitive Zeitgeist: Interactive Framework to map how Tools impact Humans 

**Authors**: Nataliya Kosmyna, Eugene Hauptmann, Diane Balallo, Pattie Maes  

**Link**: [PDF](https://arxiv.org/pdf/2612.17326)  

**Abstract**: Humans are fragile species, we evolved to survive in societies, working together, relying closely on how we model other humans' performance and behaviors, ultimately making information our survival currency. Cognitively, there is a tax on all information we input, output, process, keep, remember, and even when we forget. We built tools to help ourselves with all types of cognitive tasks, from students who are learning to older adults living with neurodegenerative diseases such as Alzheimer's or other forms of dementia. The distribution of our cognitive efforts around how we process information splintered starting with the first songs, cave paintings and all the way to the written books, calculators, websites, mobile phones, Large Language Models (LLMs), Brain-Computer Interfaces (BCIs). This work addresses the spectrum of cognitive abilities impacted by use of multitude of our current and future technologies, providing the summary for future cognitive anthropologists to dig deeper. We offer a multidimensional framework to map the impact on human cognition in temporal, attentional, augmentation, diminishment, and other dimensions. Our framework builds upon analysis of over 160 papers and provides an overview of each tool in the proposed framework and its cognitive impact on each age group. Finally, we introduce KChart interactive tool to be able to track the impact on the human cognition and differentiate between multiple tools. 

---
# PhysHow: Grounding Procedural Knowledge into Physical Experience 

**Authors**: Jieneng Chen, Ruihong Shen, Chengxin Qian, Evans Han, Haowen Zhou, Sean Wu, Joshua B. Tenenbaum, Zhanpeng He, James Zou, Jiajun Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.17324)  

**Abstract**: Coding agents improve quickly because every software task can be checked by running its tests. Physical procedures, however, have no such check. Over 200,000 online guides tell a person to "rinse the test tube," but not that water enters only beneath the running spout or that a filled tube spills when tilted, details a robot can learn only by trying. We present PhysHow, which grounds written procedures into simulation environments where such details become physical experience. From a guide, a coding agent writes the scene, subgoals with safety constraints, and physical interaction rules, and revises them from simulation diagnostics until the environment passes a physical fail-to-pass check. The goal must stay unmet when the robot stays still, and a closed-loop expert must reach it in every sampled scene, so environments are verified without human inspection. PhysHow achieves over 90% physical validity and produces PhysHow-Studio, a collection of 500 environments. Frontier agentic policies achieve at most 28.9% success on the evaluation set, revealing their limited ability to handle the diverse physical tasks. Practice in PhysHow-Studio raises average success across two models on unseen tasks from 25.0% to 37.5%, while expert demonstrations improve a $\pi_{0.5}$ policy from 0% to 14.5% without human teleoperation. Surprisingly, PhysHow-derived experience also improves real-world robot execution without live human guidance: on tube insertion, two agentic models each succeed in all five trials, compared with three of five for a human-guided baseline, while more than halving mean trial duration. PhysHow paves a way for robots to turn written procedures into physical experience at scale. 

---
# Multi-Objective Layout Optimization for Multi-Robot Coordination in Automated Warehouse 

**Authors**: Yulun Zhang, Ren-jian Wang, Zixiang Jiang, Haopu Shang, Shishen Lin, Chao Qian  

**Link**: [PDF](https://arxiv.org/pdf/2612.17322)  

**Abstract**: We study the problem of multi-objective layout optimization for automated warehouses, where hundreds to thousands of robots are coordinated to transport packages from one location to another. Previous works have attempted to optimize the system throughput of warehouses by optimizing their layout (e.g., the physical locations of the storage shelves) while assuming a fixed storage capacity (i.e., the number of storage shelves). However, in practice, storage capacity also significantly affects the operating cost of the warehouse, because a smaller storage capacity requires the warehouse to occupy more land. Importantly, there are trade-offs between the storage capacity and throughput, because a larger storage capacity creates more obstacles for robots, complicating the multi-robot coordination and potentially reducing throughput. In this paper, we generalize the state-of-the-art single-objective layout optimization methods based on Quality Diversity (QD) algorithms to multiple objectives, where we optimize for a Pareto front (PF) of throughput and storage capacity. We show that our optimized PF significantly outperforms vanilla multi-objective optimization algorithms across various robot task distributions, robot coordination algorithms, and layout sizes. We additionally present a Mixed Integer Linear Programming Solver (MILP) that enforces the optimized layout to be biconnected, which helps the downstream coordination algorithm move the robots more effectively. Our code will be publicly available upon acceptance. 

---
# On-Policy Self Distillation As Automatisation: When and Why Thinking Collapses in Reasoning Models 

**Authors**: Tommaso Green, Ava Batchkala, Henry Conklin, Seraphina Goldfarb-Tarrant  

**Link**: [PDF](https://arxiv.org/pdf/2612.17319)  

**Abstract**: On-policy self-distillation (OPSD) is a post-training technique in which a model teaches itself by distilling from a copy which is granted privileged context, such as the ground-truth answer to the task. It has been reported to match or outperform reinforcement learning with verifiable rewards, such as GRPO, while producing much shorter reasoning. However, on some tasks OPSD cuts reasoning so aggressively that accuracy drops sharply, a phenomenon called thinking collapse. Using the framework of usable, or $\mathcal{V}$-, information, we find that the longer and more relevant to the answer the privileged context is, the more the student shortens its reasoning. Yet this shortening turns into collapse when the privileged context is a model-generated rollout for the task, most strongly the model's own. To explain why, we draw on a classic distinction from cognitive neuroscience between slow, deliberate thinking (controlled) and fast, practised responses (automatic). Like repeated practice, OPSD can make reasoning automatic: the model gains little usable information about the correct answer from its reasoning. Such automatic reasoning no longer matches its effort to the task: it cuts most where the model reasoned longest before training, leading to performance degradation as task difficulty increases, even outside the training domain. We additionally uncover a previously undocumented failure mode of OPSD: students inherit the teacher's trust in context, which makes them easier to misalign when that context is malicious, a risk for robustness and safety. Thinking collapse is thus practice-driven automatisation rather than a training fault. 

---
# Learning Without Looking Back: Spherical Prototype Routing and Chebyshev Adaptation for Domain-Incremental Learning 

**Authors**: Soham Lahiri, Bikash Santra  

**Link**: [PDF](https://arxiv.org/pdf/2612.17312)  

**Abstract**: Domain-incremental learning (DIL) requires adapting to sequential domains without catastrophic forgetting or access to domain identities at inference. We propose ScePA, a rehearsal-free framework that integrates spherical prototype-based domain routing with parameter-efficient continual adaptation. First, our k-nearest-neighbor Domain Spherical Codebooks (kNN-DSC) identify domains by aggregating top-$k$ cosine similarities over spherical prototypes constructed from frozen DINOv3 features. Second, we introduce domain-specific low-rank adaptation of higher-order Chebyshev coefficients in a pretrained Kolmogorov--Arnold Network (ChebyKAN), with GPM-inspired null-space initialization to mitigate cross-domain interference. Third, a regularized shared classifier reduces parameter overhead while limiting forgetting through weight anchoring and cosine constraints. Experiments across six DIL benchmarks demonstrate strong routing and classification performance with limited forgetting. On DomainNet, kNN-DSC achieves $91.01\%$ routing accuracy and $88.28\%$ macro-F1, exceeding the strongest baselines by $6.72$ and $8.06$ percentage points, respectively. ScePA achieves oracle/routed average accuracies of $75.45/74.29\%$, $91.30/91.56\%$, and $99.54/99.54\%$ on DomainNet, Office-Home, and PACS, respectively, with oracle accuracy gains of $6.34$, $2.70$, and $0.70$ points over the strongest reported baselines. These results demonstrate the effectiveness of combining explicit domain routing with interference-aware coefficient-space adaptation for rehearsal-free DIL. 

---
# Do Generators Think in Pixels? Locating Reasoning in Image and Video Generators 

**Authors**: Qianqi Yan, Jinru Han, Kaizhi Zheng, Yuhang Gan, Xin Eric Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.17285)  

**Abstract**: Image and video generators are increasingly tested as visual reasoners: given a problem as an image, they must generate the answer. When they succeed, it is unclear whether the reasoning happened in pixels or in words, and when they fail, whether they lacked the answer or the ability to draw it. We separate these cases with PixelProbe, a diagnostic suite curated from existing benchmarks: 1,800 problems from ten benchmarks, from text-only math to visual math to mazes, ARC and Queens, posed in paired views: solve and draw the answer, draw an answer we give, and answer in the model's own words. We test generators grouped by where reasoning can happen: in the denoiser, in a vision-language encoder, or in written text. Only one model solves text and visual math, and it does so by reasoning in text and rewriting the task into an instruction that states the answer; all others, including a unified model with its thinking mode on, solve almost nothing. Yet the same models draw a given answer most of the time, and one model's thinking trace states the correct answer for 28% of numeric problems while its image shows none of them; the successful model draws the value its rewritten instruction states in 98% of filled answer boxes. Apparent solving in pixels is mostly a shortcut: models solve the mazes whose path follows the outer corridor and few others, and given the full solution they still cannot draw ARC grids or Queens boards. Today's generators reason in words, not pixels, and fail most at carrying the answer from words to the image. 

---
# Video and World Models Should Understand the Arrow of Time, but Can Secretly Cheat with Compression Artifacts Instead 

**Authors**: Jessica Bader, Mateusz Pach, Serge Belongie, Bartosz Zieliński, Dawid Rymarczyk  

**Link**: [PDF](https://arxiv.org/pdf/2612.17284)  

**Abstract**: Telling whether a video plays forward or backward, the Arrow of Time (AoT), is a natural test of temporal understanding in video and world models. We revisit evaluations of AoT and reveal that asymmetric video codec artifacts persist in videos and their embeddings, providing shortcuts to solving the AoT. To investigate reliance on these cues, we introduce two complementary approaches: COCOCHAOS measures sensitivity to video codec information, and AoT Codec-Free evaluates performance when video codec cues are unavailable. Using two common evaluation paradigms, probing and violation of expectation, we find that AoT assessment is sensitive to video codec artifacts, suggesting that some performance previously attributed to semantic AoT understanding may instead arise from video codec shortcuts. Code is available at this https URL. 

---
# DocTwin: A Paired, Factorized Dataset for Generative Document Forgery Detection 

**Authors**: Qianqi Yan, Richard Y. Chen, Chi Zhang, Daniel Cociorva, Xin Eric Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.17277)  

**Abstract**: Generative AI has turned document forgery from a craft into a commodity: an amount, a date or a name can be rewritten in the page's own font while every other pixel stays untouched. We argue that measuring forensics in the generative era requires twins: a forged page that differs from a genuine page only by the edits. We present DocTwin, a paired and factorized dataset and evaluation framework built on this principle with 32k/3.7k/7.6k train/val/test samples. DocTwin spans six public corpora of receipts, invoices, multilingual forms and technical documents and three attack scopes, from one spliced field through coupled, semantically consistent edits to a whole regenerated page. One unified evaluation harness asks state-of-the-art vision detectors, general MLLMs and forensics-tuned MLLMs the same questions on the same items: whether the page was altered and which field was, so the two model families can be compared directly on detection and localization. Across twelve zero-shot models, generative document forgery is unsolved: vision detectors are near chance at the page level, and the strongest MLLM flags one genuine page in three. Training on DocTwin lifts both families. A compact vision detector trained on it reaches 0.87 AUC against 0.77 for the best zero-shot model Claude Opus 5, at a fifth of its false-alarm rate (6% against 33%); fine-tuning on the same pages lifts Qwen3-VL-8B from 41% to 75% localization accuracy, above every zero-shot MLLM. As training data, DocTwin carries further than an existing generative training set: at equal size, a detector trained on DocTwin transfers to AIForge-Doc, an outside dataset forged with two unseen generators, while one trained on AIForge-Doc's own training split is at chance on DocTwin. 

---
# Learning Acoustic Scene Decomposition 

**Authors**: Yiduo Hao, Zitong Lan, Mingmin Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.17263)  

**Abstract**: We study the problem of decomposing a single audio recording into the latent factors that produced it: the dry audio of each source and the room impulse response (RIR) through which it reaches the listener. Existing methods tackle pieces of this problem in isolation, focusing on RIR estimation, audio source separation, or dereverberation, typically under single-source assumptions. We instead pose it as a single inverse problem and present ASCEND, a diffusion-based framework that recovers all components jointly. Our key idea is that a correct decomposition, when re-rendered through the known acoustic forward model, must reproduce the input mixture. We turn this into an inference-time signal via consistency-guided sampling for both diffusion and flow matching: at every sampling step, we re-render the current estimates, measure the mismatch with the input, and use its gradient to guide sampling. We use a transformer model with attention that operates both within and across audio source streams. On large-scale simulated benchmarks, ASCEND outperforms task-specific baselines on RIR estimation and dry-source extraction, with gains that transfer zero-shot to real-world recordings. 

---
# AgentOpt v0.2 Technical Report: Cost-Efficient Multi-Objective Client-Side Optimization for LLM Agent Systems 

**Authors**: Yueli He, Haotai Weng, Aavyan Kapoor, Eugene Wu, Nairen Cao, Qian Xie  

**Link**: [PDF](https://arxiv.org/pdf/2612.17228)  

**Abstract**: Choosing a model for each role in an LLM workflow requires comparing complete assignments on task quality and deployment cost. Evaluating every assignment becomes expensive as the number of roles and candidate models grows.
AgentOpt is a framework-agnostic software package for evaluating and selecting LLM agent configurations. It tracks model usage, cost, and latency while evaluating candidate model assignments. Building on the single-objective search in v0.1, v0.2 adds Pareto recommendations over task quality and deployment cost. The core algorithm for these recommendations, Cost-Coupled Gittins (CC-Gittins), uses the coupling between evaluation and deployment costs to decide which assignments to evaluate next. An interactive interface lets developers follow the search and inspect the recommended configurations before choosing one that fits their deployment budget.
Our companion study evaluated CC-Gittins through offline replay on eight benchmarks spanning two to five roles and up to 1,681 candidate assignments. At the checkpoint corresponding to 30% of exhaustive evaluation cost, mean precision against the empirical reference Pareto frontier ranged from 82% to 100%, and mean recall ranged from 65% to 100% across benchmarks. Results for each fixed benchmark matrix were averaged over 20 search seeds. 

---
# MatterGen2: Inverse design of inorganic materials with up to 100 atoms 

**Authors**: Daniel Zügner, Andrew Fowler, Max Großmann, Daniel de Souza, Bastiaan S. Veeling, Cristiana Diaconu, Arnab Mondal, Yuhyun Cha, Rui Jiao, Yeqi Bai, Fabian L. Thiemann, Rafał Karczewski, Rianne van den Berg, Luigi Carratino, Maik Riechert, Hannes Schulz, Deniz Gunceler, Ryota Tomioka, Roberto Sordillo, Rosa De Rosa, Shoko Ueda, Tian Xie, Claudio Zeni, Robert Pinsler  

**Link**: [PDF](https://arxiv.org/pdf/2612.17224)  

**Abstract**: Generative models promise to accelerate materials discovery by directly proposing candidates that meet target properties. Yet most existing models struggle to generate stable, symmetric structures with more than 20 atoms, restricting the potential search space. We present MatterGen2, a diffusion model for generating highly symmetric structures with up to 100 atoms that is adaptable to inverse design tasks via iterative fine-tuning. Compared with MatterGen, our model is trained on 3.8 times as many structures and has a more expressive architecture with ten times as many parameters, yet generates structures almost 70 times faster. In contrast to other generative models, MatterGen2 generates structures with more than 20 atoms of which, on average, 20% meet our stability, uniqueness, and novelty criteria. These criteria require symmetry and reduce overcounting of alloys of known structures as novel. We also demonstrate that MatterGen2 explores materials beyond the reach of element substitution by proposing stable structures from more than 8,000 novel structure prototypes. Finally, we show that MatterGen2's performance in unconditional generation transfers to inverse design. When steered towards materials with both a wide band gap and a high dielectric constant, the model generates 260 structures that meet our criteria and satisfy the targets when validated with first-principles calculations. This results in a nine-fold increase over the number of structures we found by screening our training data. 

---
# RealHDR: AIGC-Synthesized Realistic Degradations and Radical-Aware DiTs for Color Historical Document Restoration 

**Authors**: Huiguo He, Ruixiang Ji, Jiantao Zhang, Cheng Da, Changqian Yu, Lianwen Jin  

**Link**: [PDF](https://arxiv.org/pdf/2612.17201)  

**Abstract**: Color historical document restoration aims to recover legible content while preserving the original appearance of aged manuscripts. Progress faces two obstacles. On the data side, paired clean and degraded images do not exist, and rule-based synthesis cannot reproduce the diverse color degradations of real documents. On the model side, existing methods fail to exploit the radical-level structure of complex Chinese characters, so their restorations often lack fidelity. To this end, we present RealHDR, a framework that uses AIGC models to synthesize realistic degradations for color historical document restoration. On the data side, AIGC-based Realistic Degradation Synthesis (AIGC-RDS) adds diverse degradations, removes unreliable edits by quality screening, and restores intact-region consistency by damage-preserving color correction, yielding RealDeg-11K with 11,046 training pairs and a 1,000-pair synthetic test set. For the model side, a Radical-Aware Diffusion Transformer (RA-DiT) jointly models degraded-document context, target content, and character structure as in-context visual conditions. Since radical features are character-level and position-agnostic, a Spatially Aligned Radical Encoder (SARE) anchors each IDS-supervised feature to its target-character center, grounding it in the restoration region. We further curate RealHDR-Bench, a real-world benchmark of 340 genuinely damaged crops whose target characters are verified through historical literature. AIGC-RDS reduces FID by 47.7% over rule-based synthesis, and experiments on synthetic and real-world data show that RealHDR sets a new state of the art. Code and dataset resources are available at this https URL. 

---
# Finding and Reading the Right Evidence: Choquet Fusion and Question-Gated Evidence Spotlighting for Domain-Specific Question Answering 

**Authors**: Nasser Alkhulaifi  

**Link**: [PDF](https://arxiv.org/pdf/2612.17191)  

**Abstract**: We describe our solution to the IEEE CIS challenge on domain-specific question answering, where every team uses the same 32-billion-parameter language model on one GPU within one hour. Once retrieval placed the deciding passage in the context, the remaining errors were judgement errors: confusing look-alike papers, answering from the gist instead of the sentence that answers, and slipping in arithmetic. We address them with three inspectable mechanisms: a Choquet integral that fuses the model's own relevance judgement with a hybrid lexical-dense score and a document prior; a question-type gate that repeats the six evidence sentences closest to an explanatory question just before it; and a deterministic verifier that recomputes recognised arithmetic expressions in the answer. Changes were adopted only under decision rules written before their outputs were read, in blind tests on held-out questions. The spotlight increased correct answers from 14 to 16 out of 25 in-sample organiser questions and from 55 to 59 out of 69 held-out explanatory questions (one-sided exact sign test, $p=0.21$). A retrieval-only ablation found that Choquet fusion and its additive counterpart achieved the same top-one and top-five retrieval counts, so we claim interpretability, not accuracy, for its non-additive form. We also report six rejected variants. 

---
# From Coverage to Checking: A Post-Training Recipe for SystemVerilog Testbench Stimulus and Checking 

**Authors**: Cristian Gutierrez-Gomez, Arnau Ayguade, Bernat Homs, Emanuele Parisi, Razine Moundir Ghorab, Gokcen Kestor, Miquel Moreto, Dario Garcia-Gasulla  

**Link**: [PDF](https://arxiv.org/pdf/2612.17179)  

**Abstract**: Design verification is central to hardware development, where creating sufficient tests and closing design coverage remain key challenges. Existing post-training methods for LLM-based design verification pose testbench generation primarily as a stimulus-generation task optimizing for coverage, leaving functional checking largely unexplored. While stimulus generation can be supervised using a golden design and coverage, functional checking also requires a diverse population of faulty design variants to distinguish correct from incorrect behavior. This creates a scaling challenge, as each testbench must be evaluated against multiple variants for rich supervision. To address this, we programmatically generate hidden populations of netlist-level mutations. Building on this, we introduce CheckmateRTL, an end-to-end post-training recipe for SystemVerilog testbench stimulus-generation and functional checking. Our approach combines teacher distillation with reinforcement learning from verifiable rewards (RLVR) across syntax, stimulus, and checking objectives via six verifiable rewards. Applied to 9B and 27B models on CVDP non-agentic tasks, our 27B model surpasses frontier models GLM-5.2-FP8 (753B) and Kimi-K2.5 (1T). Despite non-agentic training, it also transfers to CVDP Heavy Agentic. The largest gain is in functional checking, where our 27B model reaches 36.2% pass@1 on non-agentic CVDP cid013, 12.8% points ahead of frontier and RTL-specialized baselines. Our pipeline uses exclusively open-source tooling. We also port existing design verification benchmarks from commercial EDA tools to open-source alternatives and openly release the benchmark ports, datasets, and trained models. 

---
# Enhanced Scalable, Generalizable, and Transferrable Cross-Domain Invariant Network Analysis and Intrusion Detection System Using Deep Learning 

**Authors**: Georg Thamer Francis, Selim Akyokus  

**Link**: [PDF](https://arxiv.org/pdf/2612.17175)  

**Abstract**: Network domain specific Intrusion Detection Systems(IDS) have diversified to target specific domains or specific attacks per domain, creating a large number of them. Different features, protocols and data scales are the major contributing factors towards this direction. In This study, we propose a cross domain Scalable, generalizable, and transferrable framework we call SGT-CD-IDS-FI_V2 for detecting attacks on three network domains (general, MQTT protocol, and Industrial IoT) for the purpose of centralizing these IDS systems and detecting invariant features across the network types using deep learning (DL). We carefully selected 3 datasets from different domains( CICIDS_2017, MQTT_IDS_2020, and Wustl_IIoT_2021) involving 15 individual scenarios containing 13 attacks within their binary classification data for generalizability, alongside 3 merged scenarios for scalability test and as 6 pairs for train-on- source test on target transferability test. A Neural network architecture with the Adam solver is used for the generalizability and scalability scenarios(15 + 3), followed by a Domain Adversarial NN(DANN) for Transfer Learning(TL) cross-domain transferability test (3 datasets, 6 source-target pairs) in which we conducted 3 experiments in with a total of 18 executions. The NN-Adam achieved high performance in 12 performance metrics across the generalizability and scalability tests, and DANN_3 meaningfully transferred in two source-target pairs. 

---
# ASSAY: Testing Harness Edits Where the Agent Fails 

**Authors**: Yang Meng, Jiachun Li, Qizheng Zhang, Zhenya Liu, Zhuokai Zhao, Yuxin Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.17171)  

**Abstract**: Automatic harness evolution improves LLM agents by editing the prompts, tools, memory, and control logic around a frozen model. Each round uses failed trajectories to guide edits and tests whether those edits help, but trajectory outcomes serve neither step well. An outcome does not say where the run went wrong, since it arrives only at the end of the episode; nor does a pass say the edit helped, since a rerun may succeed with the original harness or along a path where the edit never activates. We introduce ASSAY, which treats each candidate edit as a hypothesis about what would happen if the harness intervened at a particular execution state. ASSAY organizes trajectories into a prefix tree to identify states where successful and failed runs diverge. It then branches from the same state and conducts paired counterfactual runs with and without the edit. Finally, a sequential test repeats these paired runs on held-out states unseen during proposal generation and keeps the edit only if it still helps. Across WebShop, ScienceWorld, AppWorld, and GAIA2 with Qwen3.8-27B and DeepSeek V4.1-Flash, ASSAY achieves the highest test score among the evolution methods in all eight settings we evaluate, on average 5.6 points above the strongest baseline under the same rollout budget. 

---
# Real-Time VLAs with World Model Foresight 

**Authors**: Kangye Ji, Lei Bai, Huanan Liu, Ye Li, Hanyun Cui, Liuyang Song, Chenglei Wu, Hongbo Zhang, Yuan Meng, Zhi Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.17132)  

**Abstract**: The high inference latency of vision-language-action (VLA) policies remains a major obstacle to real-time robot control. Asynchronous action chunking overlaps VLA inference with robot execution, but each new chunk is still planned from a stale visual observation, causing observation-execution misalignment. We propose WM4VLA, a real-time VLA inference framework that mitigates this misalignment by forecasting the execution-time observation. WM4VLA follows an execution-aligned schedule that coordinates ongoing robot execution with sequential world-model forecasting and VLA inference. As the robot executes committed actions, the world model first forecasts the execution-time observation, and the VLA then plans the next chunk from that forecast. Because forecasting precedes VLA inference, every millisecond of world-model latency extends the required forecast horizon, tightly coupling forecasting accuracy and speed. WM4VLA addresses this coupling through two key designs, namely a horizon-conditioned world model that learns action-conditioned dynamics and directly forecasts the observation at the scheduled horizon without generating intermediate frames, and an end-to-end acceleration scheme that reduces latency from 4.18 s to 31.3 ms on a single consumer-grade NVIDIA RTX 4090 GPU. To evaluate WM4VLA, we conduct challenging experiments in simulation on Kinetix and Meta-World, and on a real-world dynamic conveyor-picking task. Our method outperforms real-time asynchronous VLA baselines both without and with policy retraining, demonstrating the feasibility of world-model foresight for high-fidelity real-time control. 

---
# Natural Emergence of Cross-Modal Features in VLM Residual Streams 

**Authors**: Zelal Çiçek Taçyıldız Öztürk, Ruben Härle, Antonia Wüst, Kristian Kersting  

**Link**: [PDF](https://arxiv.org/pdf/2612.17128)  

**Abstract**: Vision-language models process image and text tokens in a shared residual stream, raising the question of whether multimodal concepts are also encoded in the same internal direction across both modalities. We show that this is actually the case by demonstrating that standard Top-K reconstruction-only sparse autoencoders recover cross-modal features selective for the same object category in image patches and caption tokens. To identify and evaluate these features, we introduce an annotation-grounded method that measures visual and textual category selectivity separately using human-annotated bounding boxes and captions. We evaluate seven models from three families, including instruction-tuned and pretrained checkpoints, on three datasets. In every model, cross-modal features are found for over 90% of the object categories in each dataset. Independent of training modalities, even with single modalities only, SAE latents are able to recover them. Steering the model along a selected decoder direction biases it to mention its category in images that lack it. The sparse latents also support downstream tasks, allowing decision trees to predict labels defined by Boolean rules over object categories. Together, these findings present evidence that many object concepts share identifiable feature directions spanning vision and language, yielding interpretable units for analyzing and intervening in multimodal models. 

---
# Boosting Driving World Models with LiDAR Supervision 

**Authors**: Stéphane Eilles-Chan Way, Nicolas Sereyjol-Garros, Renaud Marlet, Nermin Samet, Victor Besnier  

**Link**: [PDF](https://arxiv.org/pdf/2612.17126)  

**Abstract**: Driving world models have made significant progress in generating realistic future frames conditioned on ego vehicle actions. Effective approaches rely on image-derived geometric supervision, however, overlook accurate $360^\circ$ LiDAR measurements available in many autonomous driving settings. We introduce JoLI, to the best of our knowledge, the first open driving world model that jointly generates RGB videos and LiDAR range images. Our dual-stream architecture uses ray-based cross-modal attention to leverage LiDAR measurements for improved video generation, without requiring LiDAR observations at inference. We further propose trajectory-aligned AdaLN with raxel-based conditioning for spatially explicit motion guidance and a ray-local coordinate system for cross-modal geometric alignment. Extensive experiments show state-of-the-art video quality and trajectory adherence on nuScenes, achieving an FVD of 59 and reducing mean ADE by 43% compared with the strongest competing baseline. Our method also demonstrates strong zero-shot generalization across driving datasets, and competitive LiDAR generation. Code is available at this https URL. 

---
# When Agent Responses Shape What Follows: Safety in a Deployed AI Teammate 

**Authors**: Sue Hyun Park, Minkyoung Park, Byeongju Kim, Seohyeon Jung, Youngin Cho, Jimin Hong, Hyunseung Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.17122)  

**Abstract**: Safety evaluation typically asks whether an AI system responds safely to a harmful user input. For agents that interact with users over many turns, a response can also shape the interaction that follows. We study this problem in a language-model-based, voice-enabled AI teammate deployed in a commercial multiplayer game. Auditing Korean and English interactions from the live service, we find that the main gap in the deployed safety specification was not a missing category of harmful content, but how the agent participated in the interaction: it sometimes repeated unsafe speech, accepted problematic relational roles, or made commitments that later resurfaced in ordinary gameplay. We revise the specification accordingly and evaluate whether models can continue safely from reconstructed production histories. When the agent has maintained the safety boundary, increasing user pressure has relatively little effect on harmless-response rates. In contrast, safety degrades sharply as earlier agent failures make up more of the history, even for capable models given the revised specification, and even when those failures are the model's own. A further test suggests that redacting such failures from the history can help. Long-horizon safety thus depends not only on responding safely to the current user, but also on the interaction state an agent's own behavior helps create. 

---
# When Can One Medical Term Stand for Another?Sense and Substitution in a Language Model Audit of WHO-MeSH Pairs 

**Authors**: Ruiqi Liu, Yanlan Kang, William Cheng-Chung Chu  

**Link**: [PDF](https://arxiv.org/pdf/2612.17121)  

**Abstract**: Whether one medical term can stand for another depends on the reading a passage supports. We formalize substitution on a specified reading, distinguish ontological collapse (conflating referents) from qualification erasure (dropping source conditions), and show how one exact link expands reachability in a terminology graph. We audit seven language-model checkpoints on links between the World Health Organization's traditional Chinese medicine terminology and Medical Subject Headings (MeSH). Of 117 held-out pairs across 41 concept families, 18 carry labels agreed on by two authors and 99 retain rule-derived labels. Exact name or alias matching recovers all 41 reference-positive pairs in the cross-lingual protocol and 40 in English, with no reference-negative matches in either. Yet rankings remain sensitive to wording. With source input and backend fixed, switching only the candidate sentence frame from Chinese to English raises Mistral-7B-Instruct's ROC AUC from 51.7% to 70.1%, while a linear readout of the shared pre-candidate states remains at 82.5%. At development-fitted Youden cutoffs in the original protocol, false acceptance exceeds false rejection at all seven checkpoints, with four point-wise 95% family-bootstrap intervals for the difference excluding zero. Even a stricter cutoff for Qwen2.5B-Qwen14B Base admits a substitution that narrows allergic rhinitis to its seasonal subtype. Editors should record the intended sense and the passage that licenses each substitution. 

---
# CAFE: Cost-efficient Agentic Explanation of SAE Features via Stagnation-aware Early Stopping 

**Authors**: Jiaojiao Han, Zhenjie Wan, Xiujin Liu, Jinman Zhao, Minghao Guo, Mengru Wang, Julian McAuley, Xin Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.17119)  

**Abstract**: Sparse Autoencoders (SAEs) have improved the interpretability of large language models (LLMs) by decomposing dense representations into sparse features, but explaining these features remains a significant challenge. Recent agentic explainers tackle this problem by iterative hypothesis refinement and activation-based tests. However, refinement can continue even when additional tests yield only marginal improvements, resulting in substantial token consumption. To address this inefficiency, we propose CAFE (Cost-efficient Agentic Feature Explanation), which introduces a stagnation-aware handoff rule to terminate unproductive refinement and uses TokenChange as complementary output-side evidence for terminal verification. CAFE, this automated SAE feature explanation framework, is evaluated on SAEs from different model families with multiple runs. The extensive experiments show that CAFE can substantially reduce token consumption for iterative explanation workflows while maintaining competitive explanation quality, compared to the existing iterative agentic baselines. Further ablations show that stagnation-aware handoff reduces token consumption relative to longer fixed iteration budgets, while additional TokenChange evidence mostly benefits explanation quality. Overall, CAFE achieves a favorable trade-off between explanation quality and token consumption. 

---
# Predictive Dual Ascent for Safe Reinforcement Learning 

**Authors**: Ayoub Belouadah, Sylvain Kubler, Yves Le Traon  

**Link**: [PDF](https://arxiv.org/pdf/2612.17100)  

**Abstract**: Primal-dual methods are widely used for safe reinforcement learning (RL), but their reactive multiplier updates respond to constraint violations only after they occur, producing oscillatory dynamics and poor safety-reward trade-offs. In this paper, we revisit primal-dual safe RL through the lens of Variational Inequalities (VI) and trace this behavior to a structural degeneracy, where the symmetric part of the primal-dual operator's Jacobian has a vanishing multiplier block, so the dual direction receives no direct curvature. To address this, we propose Predictive Dual Ascent (PDA), a lower-triangular preconditioning that injects curvature into the multiplier direction while provably preserving the solution set of the constrained problem and, under local conditions, yielding a locally stable update. Its coefficient is set by the primal step size rather than tuned, and it admits a predictive interpretation in which the multiplier ascends on a first-order estimate of the post-update constraint value, anticipating the policy step's effect on future feasibility rather than reacting only to current violations. Experiments on 8 Safety Gymnasium benchmarks show that PDA achieves the highest feasible return on 6 tasks, reduces cumulative cost regret by 34.3% on average relative to the Lagrangian baselines, and lowers average next constraint value prediction error by 13.4%. 

---
# Managing AI risk: an insurance perspective 

**Authors**: Ofelia Bonesini, Alessandro Doldi, Beatrice Ongarato  

**Link**: [PDF](https://arxiv.org/pdf/2612.17089)  

**Abstract**: As artificial intelligence systems are increasingly being deployed in high-stakes settings, understanding how the risks associated with their use can be managed and transferred has become a key challenge. In this paper, we propose an insurance-theoretic framework for addressing AI risk through a Stackelberg game between an insurer and an insured agent. Both agents assess the risk carried by AI-dependent losses through convex risk measures. We establish general conditions for the existence of equilibria. We then apply our framework to an explicit model. For such a model, we explicitly characterize the optimal insurance coverage and operational choices. In addition, we examine how insurance and operational decisions shape the resulting arrangements through numerical examples. 

---
# Fine-Grained Policies for Nested Control and Scoped Data Flow in AI Agents 

**Authors**: Karuna Grewal, P. Brighten Godfrey, Justin Hsu, Umang Mathur  

**Link**: [PDF](https://arxiv.org/pdf/2612.17087)  

**Abstract**: The execution of a complex agentic task can be viewed as a tree of nested calls to agents and tools. Safety policies for such executions may impose constraints on the relative positions of calls in the tree and the data communicated between them. An agent may successfully complete a task while violating these constraints. Safety policies that constrain nested control flow and scoped data flow in agent executions remain understudied. We study agent adherence to such policies and whether enforcing them at runtime compromises task utility. To this end, we apply techniques from programming languages developed for monitoring distributed systems because an agentic AI system can be viewed as a distributed system comprising agents and tool. We design a suite of safety policies specified using SafeTree and SafeNom languages, which were developed as a part of the Safe$\langle T\rangle$ runtime monitoring framework. We compile these policies into automata that can detect violations and enforce the policies in a distributed, inline, and online manner. Our experiments show violation rates of 16.6% to 60% for nested control flow and scoped data-aware safety policies specified as natural language guardrails. Our sound automaton-based enforcement mechanism can catch all these violations at runtime. 

---
# DriveVerse: Agentic Driving World Modeling for Generation, Simulation and Evaluation 

**Authors**: Tianyi Yang, Chenjin Wang, Zexuan Wen, Tiangang Luo, Tianle Chen, Zihan Zhou, Jun Gao, Wenzheng Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.17071)  

**Abstract**: Controllable video generation synthesizes high-fidelity driving views, offering a promising foundation for interactive driving simulation. However, traffic events and participant behavior remain encoded in externally supplied layouts and trajectories rather than generated autonomously as the world evolves. We introduce DriveVerse, an agentic driving world model that autonomously constructs safety-critical scenarios and supports closed-loop interaction with driving policies. Built around a shared harness, DriveVerse integrates VLM-based subagents, a traffic execution layer, and a controllable multi-view video generator. Its inner interaction loop couples event composition, online actor control, state updates, and multi-view synthesis, while its outer refinement loop uses reference-grounded solvability assessment and experience memory to guide scenario construction. Using this framework, we construct the DriveVerse Benchmark of 90 Waymo-grounded scenarios featuring compound traffic conflicts, each supported by a successful reference rollout. Across 720 closed-loop rollouts, eight driving-policy configurations achieve success rates of only 20--50%, exposing substantial capability gaps. Further experiments validate targeted online actor control, reference-policy competence, and experience-guided scenario refinement. Our pipeline and benchmark will be publicly released. 

---
# From Contrastive Embeddings to Generative Manifolds: Vocabulary-Free Output Heads for Small Language Models 

**Authors**: Nihal Gazi  

**Link**: [PDF](https://arxiv.org/pdf/2612.17062)  

**Abstract**: Small Language Models (SLMs) with large word vocabularies spend 50%-94% of parameters on learned embedding and unembedding matrices (V x d), inflating footprints and starving rare tail words. We introduce IsoLM (Isotropic Language Model), replacing free lexical lookup tables with a frozen semantic manifold extracted from a contrastive encoder (google/embeddinggemma-2). Because raw contrastive vectors collapse into a narrow anisotropic cone, naive cosine prediction lags; float32 ZCA whitening with L2 hypersphere normalization, learned logit temperature, a lightweight residual adapter, and an embedding-conditioned bias MLP convert the static geometry into a generative manifold. Across TinyStories (1M-180M tokens, V=24k), a 4.77M-parameter IsoLM Pure 2L outperforms a 4.6x larger Scratch 2L baseline (22.00M) on validation PPL (5.53 vs. 5.60), top-1 accuracy (58.25% vs. 57.57%), and rare-word PPL (21,440.8 vs. 32,060,876.2; 1,495x better). On WikiText-103 (V=100k, 40M tokens), Pure IsoLM stays fixed at 4.77M params (16.9x smaller than 80.44M Scratch) while improving top-1 accuracy (32.67% vs. 31.94%) and rare PPL by 75.5x. In controlled 4-layer (d=512, V=30k) tests, InOutStruct128 (15.67M) narrows the closed test gap to 1.77 PPL (56.14 vs. 54.37) with 2.8x fewer params, while a rank-32 lexical residual (HybridLex32, 16.66M) beats Scratch (43.60M) on WikiText-103 official test (47.14 vs. 54.37 PPL; 31.01 at 40M tokens). Dynamic zero-shot OOV encoding also lifts BLiMP 6-suite syntax accuracy from 54.3% (Scratch) to 70.0% (Pure) and 76.5% (HybridLex32) without retraining. 

---
# Evidence-Grounded OTC Medication Identification with Compact Models and a Large Language Model 

**Authors**: Jibin Joseph  

**Link**: [PDF](https://arxiv.org/pdf/2612.17051)  

**Abstract**: An over the counter medicine name may refer to several products with different active ingredients. Identifying the correct formulation therefore requires both matching product details and recognizing when the available evidence is insufficient. This study compares XGBoost, a hybrid Set Transformer with 881,513 trainable parameters, an untuned Gemma 4 31B model, and a deterministic FDA and RxNorm resolver. A source grounded benchmark was constructed from official drug listings and labels. The comparison uses 230 selected validation cases across 153 medication family groups. Joint accuracy was 79.57% for XGBoost, 83.91% for the Set Transformer pipeline, and 84.35% for Gemma. Gemma was substantially better at ingredient and formulation identification. The compact systems correctly abstained on all 22 designated ambiguous requests after deterministic verification, but also withheld answers unnecessarily. Verification increased the hybrid pipeline's joint accuracy by 9.13 percentage points. The results suggest that compact, evidence-grounded systems can approach the overall score of a larger language model on a constrained task, although their final reliability depends strongly on rules applied after learned prediction. 

---
# LLM-Human Agreement in AES: A Meta-Analysis of Studies Using TOEFL11 

**Authors**: Hongli Li, Che-Han Chen, Chiho Young-Johnson, Soyoung Lim, Yali Feng, Kevin Fan  

**Link**: [PDF](https://arxiv.org/pdf/2612.17029)  

**Abstract**: Reported agreement between large language model (LLM) scores and human ratings in automated essay scoring (AES) varies substantially across studies, which differ in educational contexts, writing tasks, datasets, scoring rubrics, prompting strategies, model types, and agreement metrics, etc. To improve comparability, this meta-analysis focused on studies using the TOEFL11 corpus and reporting quadratic weighted kappa (QWK). A systematic search of published and unpublished studies from January 2022 to August 2026 identified 12 eligible studies contributing 91 QWK estimates, of which 89 were retained after excluding two outliers. A three-level meta-analysis yielded a pooled QWK of .572, with substantial heterogeneity both between and within studies. Moderator analyses indicated that fine-tuning, adaptation procedures, and newer-generation models were significantly associated with higher agreement, whereas chain-of-thought prompting was associated with lower agreement. Implications for automated essay scoring, limitations, and future research directions are discussed. 

---
# DoS-VLA: Distilling Optimized Safety Policies into Vision-Language-Action Models 

**Authors**: Diyuan Hou, Yifan Tang, Zhicheng Li, MingMing Yu, Yuxin Lin, Jiabin Lou, Jie Luo, Zhaoxin Fan, Wenjun Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.17024)  

**Abstract**: Vision-Language-Action (VLA) models have demonstrated strong capabilities in robotic manipulation, but ensuring safety while maintaining task performance remains challenging. Existing runtime safety filters typically enforce geometric constraints by minimizing deviations from nominal actions, yet lack explicit guidance for advancing the task when those actions are obstructed. To address this limitation, we propose DoS-VLA, a two-stage framework comprising task-guided safety teacher construction and event-aware policy distillation. In the first stage, the teacher incorporates stage-dependent geometric goals into a control barrier function-based quadratic program to promote task progress under safety constraints. A reinforcement learning policy adaptively adjusts the guidance strength to balance adherence to nominal actions with progress toward these goals. In the second stage, event-aware flow matching distills the teacher's executed actions from successful, collision-free trajectories into a VLA student. The resulting student generates actions directly from observations and language instructions, without requiring privileged geometric information or online safety optimization. On SafeLIBERO, the adaptive teacher achieves a $64.25\%$ safe success rate (SSR) across 32 task--level configurations. Event-aware sampling achieves $66.94\%$ student SSR, compared with $64.50\%$ for uniform sampling, while attaining an $81.00\%$ task success rate. 

---
# SAFE-TTA: Selective Agreement-Aware Fusion for Enhanced Test-Time Augmentation 

**Authors**: Parsa Razmara, Seyedarmin Azizi, Erfan Baghaei Potraghloo, Tawsifur Rahman, Aliasghar Tarkhan  

**Link**: [PDF](https://arxiv.org/pdf/2612.17013)  

**Abstract**: Test-time augmentation (TTA) runs a classifier on several views of a test image, such as flips and crops, and averages the predictions. This average assumes that every view still shows the labeled object, but some views do not. A view can be damaged by blur, noise or compression, and the damage shows in the view itself. A view can also show the wrong object: a crop that misses the object can look undistorted, and only the other views can reveal the mistake. We present SAFE-TTA, which lets the views of an image check one another inside a frozen backbone. Small mixers after the backbone stages, trained once on labeled images, first find a robust consensus of the views, built to give a minority of harmful views little weight. A per-view correction then reduces the effect of damage, and a consensus message tells each view how far it is from the others, so a wrong-object view stands out. A learned readout weights the views. SAFE-TTA beats standard TTA with damaged views, with a minority of wrong-object views (ResNet-50, three of eight: 82.7% to 93.4%) and on ImageNet-scale shifts. On most test sets it also beats standard TTA with a classifier head fine-tuned on the same labeled images. SAFE-TTA is meant for views without a trusted clean image, such as video frames: on real video it beats standard TTA and every training-free rule on every backbone (ResNet-50: 64.1% to 71.0%). 

---
# I've Seen Noise You People Wouldn't Believe: A Training-Free Quadtree-based Approach for Detecting AI-Generated Images 

**Authors**: Erik Nielsen, Carlotta Giacchetta, Marcus Vukojevic, Giovanni Iacca  

**Link**: [PDF](https://arxiv.org/pdf/2612.16992)  

**Abstract**: Advances in generative models have made synthetic images increasingly difficult to recognise by their appearance alone. Detecting generated images reliably entails keeping pace with evolving generators, which can require frequent detector updates. In this regard, training-free methods offer a promising alternative, but often depend on large pretrained networks. We argue that detection can instead rely directly on the image's noise residual, without requiring a neural encoder. To this end, we propose ESPER (Exact Scale and Phase Evidence from Residuals), a hypothesis test that checks whether an image's noise residual is consistent with that of camera photographs. The test statistic combines two sources of evidence to make a decision. The former, Scale Evidence, is how the variance of the noise residual is distributed across the levels of a quadtree. The latter, Phase Evidence, measures periodic patterns in the residual. We also show that the same quadtree used for the statistic defines a Gaussian model that supports exact queries. These queries let us inspect noise structure across scales and regions and compare it with a reference built from camera photographs. Among training-free detectors, ESPER has the best detection performance over thirteen benchmarks. It is also the fastest method at inference, $8\times$ faster than the next fastest training-free detector. 

---
# Goal-Conditioned Successor-Measure Estimation via Absorbing-Atom Factorization 

**Authors**: JeHwan Ryu, Minsu Lee, Byoung-Tak Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.16991)  

**Abstract**: Goal-conditioned successor measures represent discounted future visitation for long-horizon goal-reaching. Under goal absorption, they decompose into an atomic component at the goal and a pre-absorption component. A single generative estimator, however, does not fully reflect this structure, since one model must jointly represent the goal-atom mass and the pre-absorption distribution. We propose Absorbing-Atom Factorization (AAF), which separately estimates the scalar goal-atom mass and learns the normalized pre-absorption measure with a survival-corrected target. This correction can attenuate long-range bootstrap error propagation when the goal carries appreciable discounted mass while exactly preserving the requested successor measure. Controlled diagnostics identify inaccurate implicit goal-atom mass estimation as a major source of high-discount error and show that AAF also improves the pre-absorption component. Evaluations under learned policies show lower goal-atom and pre-absorption errors across multiple tasks. Downstream evaluations show improved goal selection and lower error in subgoal composition over longer goal distances. 

---
# PersistentMem: Continual 3D Memory for Long-Horizon Video World Models 

**Authors**: Jiaxing Yu, Dongyang Ren, Yishuo Xu, Xiaoyu Zhan, Dongjie Fu, Xiaohong Zhang, Yuanqi Li, Jie Guo, Yanwen Guo  

**Link**: [PDF](https://arxiv.org/pdf/2612.16990)  

**Abstract**: Video world models predict future states through video generation conditioned on scene history and interactive this http URL spatial consistency remains challenging over long-horizons, particularly when revisiting previously established scenes. Recent advances in memory mechanisms have improved generation consistency, yet their effectiveness degrades as generation extends. We present PersistentMem, a continual 3D memory mechanism for long-horizon video world models. Our method maintains a persistent RGB-D memory through geometric alignment and constructs 3D geometry for subsequent video generation. We further introduce a training strategy to effectively integrate this memory into long-term video generation. Extensive experiments demonstrate that PersistentMem maintains more stable spatial consistency than existing methods over extended rollouts. 

---
# Can Coding Agents Build Search Engines? 

**Authors**: Jianlyu Chen, Bingyu Yan, Haoran Jin, Niklas Muennighoff, Jianjin Zhang, Nan Wang, Jiahao Wang, Lei Xiong, Siqi Bao, Chaozhuo Li, Qiwei Ye, Defu Lian, Zheng Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.16984)  

**Abstract**: Can coding agents autonomously build effective and efficient search engines in real-world scenarios? To systematically investigate this question, we introduce Search-Engine Bench, the first benchmark for evaluating coding agents' capabilities in search engine development and optimization. Search-Engine Bench comprises 47 realistic tasks spanning the modern search stack, including building and optimizing search pipelines, training backbone models, and developing retrieval-augmented generation systems. Each task separates interactive development on public validation data from isolated evaluation on private held-out queries. We further evaluate representative proprietary and open-weight LLMs paired with widely used coding-agent harnesses. Our experimental results show that, although coding agents can produce executable solutions on most runs, substantial limitations remain in adapting to task-specific requirements, balancing search quality against latency and resource constraints, effectively leveraging validation feedback, and generalizing to unseen queries. These findings highlight key directions for advancing coding agents in autonomous search engine development. We publicly release the complete benchmark data and evaluation toolkit to facilitate future research, and welcome community contributions to continuously expand the benchmark. 

---
# Concordia Island: A Sandbox World for Evaluating Psychology with Generative Agents 

**Authors**: Logan Cross, Stephanie C.Y. Chan, Davide Paglieri, Brian Eoff, Krishna Somandepalli, Adam Bales, Matija Franklin, William A Cunningham, Sasha Vezhnevets, Joel Z. Leibo  

**Link**: [PDF](https://arxiv.org/pdf/2612.16981)  

**Abstract**: Generative agents have demonstrated promising fidelity in simulating human behavior on lab experiments and surveys. But can such agents sustain coherent lives and psychological responses across an entire simulated town with real-world complexity? We introduce Concordia Island, a scalable, open-ended sandbox world in which hundreds of agents autonomously live, work, socialize, and adapt to significant life events. To systematically evaluate these simulations, we present a comprehensive evaluation suite for synthetic psychology. This suite integrates validated psychometric instruments for measuring emotion, personality, and life satisfaction with open-ended reflections about meaning and identity to audit the validity of agents' constructed inner experiences. We organize our evaluation around three classes of metrics: 1. longitudinal tracking of agent baselines and their responses to exogenous shocks such as job displacement, 2. psychometric reliability and validity and 3. automated qualitative analysis combining framework-driven auditing and inductive thematic coding to systematically evaluate the large simulation artifacts that are produced. Across a model comparison spanning agent decision-logics and base LLMs, we demonstrate that some model combinations produce self-reports with partial similarity to human emotional structure, context-appropriate emotional responses to life events, and meaningful individual differences, while also revealing systematic failure modes such as unrealistic attractor basins in long-run simulations. 

---
# OmniPathBench: A Comprehensive Benchmark for Pathology MLLMs Across Visual Modalities and Clinical Tasks 

**Authors**: Xinheng Lyu, Wenting Chen, Junjie Zhou, Meidan Ding, Le Lu, Sen Yang, Xiangjian He, Linlin Shen  

**Link**: [PDF](https://arxiv.org/pdf/2612.16976)  

**Abstract**: Despite rapid progress in multimodal large language models (MLLMs), their capabilities across the diverse visual examinations and clinical tasks encountered in pathology remain insufficiently characterized. Existing pathology benchmarks often emphasize H&E or report pooled results that obscure modality- and task-specific capabilities. We introduce OmniPathBench, a comprehensive multimodal pathology benchmark comprising 5,662 images and 8,386 open- and closed-ended image-grounded questions. It covers 11 pathology modalities organized into four visual-evidence groups and 15 tasks spanning Perception, Diagnosis, and Clinical Decision Support. To enable scalable construction with continuous quality control, we develop PathVQALoop, a feedback-driven agentic framework that automatically incorporates audit feedback to iteratively improve QA construction. Evaluation of 11 MLLMs and three medical agents shows that Gemini-3.1-Pro achieves the highest overall score of 58.20%. Model rankings vary substantially across modalities and tasks, while all evaluated systems perform better on Perception than on Diagnosis. These findings demonstrate that H&E-centered evaluation and pooled scores alone cannot adequately characterize the pathology capabilities of MLLMs. 

---
# MedHorizon-SAGE: Sampling Evidence Units and Grounding Answers for Long Medical Video Understanding 

**Authors**: Bodong Du, Bowen Liu, Xinpeng Ding, Xiaomeng Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.16963)  

**Abstract**: Long medical video QA requires an MLLM to first locate sparse evidence in a full, untrimmed procedure and then ground an answer in it. This search is inherently coarse-to-fine: relevant clinical events are temporally sparse, while subtle findings may be visible in only a few frames within a relevant interval. We present MedHorizon-SAGE, a framework inspired by clinical video review. The SAGE Sampler first localizes question-relevant evidence units and then refines informative frames within each unit. A two-stage curriculum aligns localized findings with medical language and trains answer decisions from those findings; feedback from the frozen evidence-trained MLLM then optimizes the sampler for evidence access and answer utility. On MedHorizon, under identical uniform 64-frame inputs, the curriculum raises accuracy from 35.99% to 45.17%, while removing visual input from the evidence-trained MLLM reduces accuracy to 28.17%. Holding the MLLM fixed, evidence-unit sampling raises annotated evidence hit rate from 40.75% to 69.43% and accuracy from 45.17% to 49.32%. A crossed sampler-MLLM comparison further shows that evidence-guided training amplifies the QA gain from better evidence selection. The complete system establishes the strongest non-oracle result among the evaluated systems, outperforming the strongest closed-source baseline on MedHorizon by 8.22 points. 

---
# PhysDuo: Learning Self and Pairwise Contact Dynamics for Compositional Multi-Object Simulation 

**Authors**: Zhuoman Liu, Shufan Sun, Chen Wang, Yin Yang, Jiatao Gu, Lingjie Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.16958)  

**Abstract**: Neural rigid-body simulation offers the flexibility and efficiency of learned dynamics, but often falls short of classical physics simulation in compositionality and fine-grained collision modeling. To bridge this gap, we introduce PhysDuo, a compositional neural point-cloud simulator that combines the strengths of both paradigms by learning reusable self-dynamics and pairwise contact dynamics from single-object and two-object trajectories, respectively. The timestep-conditioned self-dynamics model autoregressively predicts each object's motion under gravity and floor contact. With this model frozen, the pairwise contact model learns coupled motion responses, constrained by linear momentum and controlled by learned contact gating. During pairwise training and rollout, collision detection identifies contact along the self-predicted motion, and learned pairwise responses revise the predicted positions and angular velocities for autoregressive propagation. During multi-object inference, these responses sequentially update the states of interacting objects, allowing subsequent pair evaluations to account for earlier responses. PhysDuo enables generalization to unseen numbers of objects, while timestep conditioning supports simulation across different time-step sizes. Experiments on MOVi benchmarks demonstrate improved multi-object simulation accuracy and physical plausibility compared with existing neural simulators. We further demonstrate zero-shot generalization to complex scenes containing up to 1,219 objects without additional training. 

---
# CMed-Eval: A Systematic Chinese Medical Benchmark for Evaluating Large Language Models 

**Authors**: Mengchen Zhao, Shuoran Jiang, Yang Yang, Xiangping Wu, Mushi Liu, Huiyuan Guo, Fen Yang, Qingcai Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.16947)  

**Abstract**: Comprehensively evaluating the diverse medical capabilities of large language models (LLMs) remains challenging, particularly in Chinese-language contexts. This study aims to develop a comprehensive Chinese medical benchmark that jointly evaluates medical knowledge acquisition, knowledge application, and ethical decision-making. We developed CMed-Eval, comprising 19 sub-datasets organized into three progressively challenging task families: explicit knowledge mining, implicit knowledge exploitation, and medical ethics evaluation. Unlike existing benchmarks centered primarily on medical question answering or examinations, CMed-Eval integrates structured information extraction, complex knowledge-intensive tasks, and medical ethics within a unified framework. It also incorporates diagnosis and treatment data covering 121 rare diseases. Nine LLMs were evaluated under zero-shot and few-shot settings, and two representative models were further instruction-tuned for comparison. The evaluated models exhibited substantial performance variation across task families. Instruction tuning produced the largest improvements on explicit-knowledge tasks, smaller gains on implicit-knowledge tasks, and the most limited gains on medical-ethics tasks, indicating that its effectiveness decreases as tasks require more complex knowledge application and ethical reasoning. CMed-Eval provides a systematic and fine-grained framework for assessing Chinese medical capabilities in LLMs. Its innovative integration of progressively organized knowledge tasks, medical ethics evaluation, and rare-disease scenarios enables a more comprehensive identification of model strengths and limitations and offers guidance for the targeted development of medical LLMs. 

---
# DataGEMS - Next Generation Intelligent Dataset Search 

**Authors**: Sihem Amer Yahia, Beatriz Flamia Azevedo, Beatrice Amico, Bianca Benelli, Antonis Bezes, Sarab Boussouar, Zoé Chevallier, Carlo Combi, Jonathan Fürst, Thora Hagen, Paweł Kamocki, George Katsogiannis-Meimarakis, Vassiliki Kotroni, Georgia Koutrika, Eleni Petra, Gabriel A. Leite, Matteo Lissandrini, Silviu Maniu, Niccolò Marastoni, Krzysztof Natalicz, Farhad Nooralahzadeh, Themis Palpanas, Giorgos Papanikos, Lucas Peirone, Ana I. Pereira, Elisa Quintarelli, Yanlin Qi, Fabio Scherrer, Friedemann Schwenkreis, Sophia Sideri, Tania Silva, Mike Xydas, Kurt Stockinger  

**Link**: [PDF](https://arxiv.org/pdf/2612.16945)  

**Abstract**: Data is an asset that spurs innovation, drives decision making, improves operations and impacts science, environment, health, energy, education, industry, and society in general. Nevertheless, the expanding sea of data remains mostly unexplored and underutilized. The EU-funded DataGEMS project aims to change that by offering a next-generation dataset discovery and management ecosystem that will provide algorithms to make datasets discoverable, combinable and explorable. We introduce the main architecture of DataGEMS with the goal to develop state-of-the-art data management, natural language processing and machine learning technology to discover and analyze datasets of different data modalities such as tabular data, text documents, knowledge graphs, and images. We explain how we implemented the DataGEMS platform to handle challenging use cases from mathematics, language processing, and meteorology. 

---
# Cross-Lingual Parity in Candidate-Job Matching: Twin-Rank Evaluation of Multilingual Resume Retrieval 

**Authors**: Sai Yashwant, Shruti Bansal, Anurag Dubey, Pulkit Sharma, Brijesh Kumar Chaurasia  

**Link**: [PDF](https://arxiv.org/pdf/2612.16923)  

**Abstract**: When two resumes state the same skills and experience, the language they are written in should not change where the candidate ranks against an English job description. We call this property cross-lingual parity and test it as a retrieval-quality question. Resume language can also act as a stand-in for national origin, so ranking resumes lower because of language may amount to indirect discrimination.
We build a parallel synthetic corpus of 2,500 candidates, each rendered with identical content in English (EN), German (DE), French (FR), and Spanish (ES), plus 100 job descriptions in the same four languages. Our twin-rank protocol replaces one candidate's English resume with its non-English twin inside an otherwise English pool, then recomputes that candidate's rank and cosine similarity against the English job. We keep only pairs whose English cosine similarity is at least 0.5 and report blue-collar and white-collar results separately.
We compare a fine-tuned EmbeddingGemma staffing embedder with a public multilingual MPNet baseline. With English resumes, both models place the best same-role candidate in the top-10 for every job. After the language swap, this holds for only 0-1% of jobs with the fine-tuned model and 0-30% with the public baseline. The public model's German retention comes entirely from white-collar jobs (60%, against 0% for blue-collar).
A second test ranks pools in which every resume shares one language, across all 16 job-language and resume-language pairs. Same-role top-10 retention is 100% for the fine-tuned model and 85-100% for the public model. The failure is therefore specific to mixed-language pools, where one applicant's language differs from the rest. Real applicant pools are mixed, so we recommend twin-rank parity as the release check. 

---
# SculptGS: Sculpting Gaussian Scene Edits into Refined Meshes 

**Authors**: Bingzhi Fan, Wei Jing, Yaoteng Zhang, Zhitong Xiong, Qi Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.16913)  

**Abstract**: 3D scene editing enables users to modify existing 3D content through instructions, providing a convenient way to create 3D assets. Reconstructing edited scenes into refined meshes can further enhance visual realism in game asset creation and shape fidelity in 3D printing. However, existing 2D-prior-guided editing methods fail to translate appearance-level fine details into explicit surface geometry, making it difficult to convert edited Gaussian scenes into refined meshes. To address this limitation, we propose SculptGS, a Gaussian Splatting-based 3D scene editing framework that accurately sculpts local details from the edited appearance into refined meshes. SculptGS first edits the Gaussian scene, leveraging high-fidelity rendering to produce rich visual details, and reconstructs a coarse mesh from the edited scene. Building upon this coarse mesh, we design MegaSculpt to preserve the overall structure while translating local appearance details into vertex displacements, yielding a refined mesh consistent with the edited appearance. We further introduce Gaussian Edit Consensus (GEC) to adaptively modulate Gaussian parameter updates via multi-view supervision reliability, providing more reliable visual guidance for MegaSculpt to sculpt local details. Experimental results demonstrate that SculptGS achieves improvements of 9.3\% and 28.0\% in edited appearance quality and mesh quality, respectively, over the corresponding second-best methods, validating the superiority of our approach. Code: this https URL 

---
# CodeScaff: From Agent-Written Programs to Zero-Shot Mobile Bimanual Visuomotor Policies 

**Authors**: Jinhe Tang, Yuhao Wei, Ruixiao Dai, Yanan Zhou, Weiming Zhi  

**Link**: [PDF](https://arxiv.org/pdf/2612.16912)  

**Abstract**: Coding agents can write programs for robotic manipulation, but these programs often rely on precise object poses and struggle to recover when a grasp slips or an object moves unexpectedly. We present CodeScaff, a framework that uses agent-written programs as temporary scaffolds for reinforcement learning. A teacher starts from intermediate states of successful program executions. It imitates a program action only when the critic predicts a higher return than for the teacher's own action. We then train a visuomotor student on teacher demonstrations and corrective actions at states the student visits. Across ten simulated tasks under physical randomization, the learned teachers achieve a mean success rate of 95.9%, compared with 21.9% for the original programs. We deploy the students on a mobile bimanual robot without further training. The robot extracts a pin, hangs a ring, inserts a peg, and flips a crate. It also carries a bar with both hands to fit it into a slot and uses a hook to pull a cube from a rack. Teacher corrections improve real-world success over behavior cloning alone on all six tasks. 

---
# MatScout: Evidence-Grounded Materials Property Extraction from Scientific Literature 

**Authors**: Ehsan Qader, Mikhail Lazarev, Denis Derkach  

**Link**: [PDF](https://arxiv.org/pdf/2612.16907)  

**Abstract**: We present MatScout, an evidence-grounded framework for retrieving and extracting quantitative materials properties from scientific literature. MatScout separates evidence acquisition, schema-guided extraction, aggregation, validation, and targeted repair, enabling retrieval and extraction performance to be evaluated independently. We evaluate property extraction on 22 manually curated bulk and two-dimensional materials using 14-property schemas, and separately evaluate Search Agent ranking on a manually judged literature-retrieval benchmark using X2DB-selected materials. The retrieval benchmark comprises 12 material-property queries and 120 judged candidate documents, achieving Hit@1 of 0.917, Hit@5 of 1.000, MRR of 0.958, and nDCG@10 of 0.915. A repair ablation increases property coverage from 50.0% to 61.9%. In the full extraction benchmark, Manual + Repair achieves 88.3% coverage and 56.8% numerical accuracy, compared with 67.2% and 49.8% for GPT-5.6. Method-specific computational-reference comparisons further show that numerical agreement depends on scientific context. Overall, the results show that strong retrieval and increased schema completeness do not necessarily guarantee numerically reliable extraction, motivating separate evaluation of retrieval, extraction, and repair. 

---
# MemCtrl: Do users have control over their agent's memory? 

**Authors**: Yao Tong, Jie Zhang, Avital Shafran, Florian Tramèr, Reza Shokri  

**Link**: [PDF](https://arxiv.org/pdf/2612.16892)  

**Abstract**: As everyday tasks are increasingly delegated to AI agents, large amounts of personal information are disclosed and stored in memory to personalize future assistance. This raises a fundamental question: do users actually have control over their agent's memory? Prior work largely focuses on improving memory retention and personalization, implicitly assuming that everything should be memorized whenever capacity permits. We instead start from the premise that users may want some information forgotten while keeping other information in memory. We observe such behavior in the wild: in real-world user--ChatGPT conversations, users explicitly request that specific information be removed or disregarded, which we term Memory Control Instructions. Motivated by this observation, we introduce \textbf{MemCtrl}, a benchmark for evaluating memory control across three common settings: Incognito (do not store newly disclosed information), Forget (remove previously stored information), and Withhold (temporarily disregard stored information). We evaluate six state-of-the-art memory systems and two production chatbots (ChatGPT and Claude). No system reliably follows all three types of instructions: high utility consistently comes at the cost of low control, and even ChatGPT and Claude surface restricted information in 39.4\%--64.7\% of controlled cases on average. Through thorough analysis and targeted interventions, we trace these violations to failure modes at different levels and distill our findings into two design guidelines for faithful memory control. 

---
# Tree-MSA: Eliminating Prefix Recomputation in Production-Scale Agent RL with MiniMax Sparse Attention 

**Authors**: Zihang Ma, Yudong Pan, Da Chen, Yufeng Yang, Zhi Zhang, Qingliang Zhang, Xunhao Lai, Yunan Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.16864)  

**Abstract**: In agentic reinforcement learning (agent RL), multi-turn trajectories frequently branch from shared interaction histories rather than strictly extending prior turns, forcing training updates to recompute common prefixes. Organizing shared prefixes into a tree avoids this redundancy, but flattening trees into training batches breaks the contiguous causal structure assumed by context parallelism (CP) and block-sparse attention kernels. We introduce Tree-MSA, a prefix-sharing training system for long-context models with MiniMax Sparse Attention (MSA), where an indexer scans each query's visible history to select TopK KV blocks for main attention. Tree-MSA packs block-aligned prefix trees into self-contained, fixed-capacity inputs with low prefix replication, recovering per-call losses and mathematically equivalent gradients from a single forward and backward pass. Because branch-visibility masks are derived ahead of execution, Tree-MSA balances the indexer scan across GPUs, exchanges shared history hierarchically across nodes, and overlaps communication with sparse block selection. It also precompiles reusable tile masks for the indexer kernel and passes the selected blocks directly to existing sparse-attention kernels. Across representative agent RL workloads, prefix sharing reduces training tokens by 25--83\%. Tree-MSA accelerates the training phase of 192K-context agent RL on MiniMax-M3.1 by $1.31\times$ (up to $1.77\times$ per step) while matching baseline reward curves, and delivers \mbox{$1.4\times$--$2.5\times$} per-step speedups in large-scale post-training of MiniMax-M4 at up to 1M context length. 

---
# M-EAX: Matrix-Based Edge Assembly Crossover for Hierarchical Replenishment Routing 

**Authors**: Jun Zhang, Tong Qian, Wei-Jie Yu, Eui Jeong Kwak  

**Link**: [PDF](https://arxiv.org/pdf/2612.16852)  

**Abstract**: In national logistics, cities both demand and supply goods, and vehicles detour to served cities to reload. We study hierarchical multi-visit replenishment routing, where per-capita storage and allowed visits decrease geometrically with population level. The genetic algorithm with edge assembly crossover excels on the traveling salesman problem, but we prove its premises fail: the replenishment cost depends on the travel direction and is not a sum of arc costs, whereas the algorithm assumes undirected, additive edge costs. We propose a matrix-based edge assembly crossover (M-EAX) that represents the population by a successor matrix, finds alternating cycles by pointer doubling in logarithmically many matrix steps, and merges subtours, decodes and selects children in batches; we analyze its complexity and convergence. On 100 Korean cities, its mean route is 17.8% shorter than that of a two-stage approach and 2.0%-3.5% shorter than those of three metaheuristics; an adapted hybrid genetic search matches its mean but varies twice as much. On Korean instances with up to 3557 nodes, where the departure centre refills the vehicle at every pass, it shortens two-stage routes by 8.4%-53.2% on average over five runs. 

---
# CaL-VCD: Candidate-Aware Localized Visual Contrastive Decoding for Hallucination Mitigation 

**Authors**: Robert Chandler, Luoxiao Yang, Xueli Chen, Moi Hoon Yap, Xinqi Fan  

**Link**: [PDF](https://arxiv.org/pdf/2612.16828)  

**Abstract**: Large vision-language models (LVLMs) can generate fluent responses containing objects, attributes, or relations unsupported by the input image. Existing visual contrastive decoding methods typically apply a single perturbed visual input to the entire next-token distribution, overlooking that competing candidates may rely on different image regions. This creates a granularity mismatch: candidates supported by distinct visual evidence receive the same distribution-wide correction. We introduce candidate-aware localized visual contrastive decoding (CaL-VCD), a training-free, model-agnostic, candidate-aware decoding method for hallucination mitigation. At each decoding step, CaL-VCD measures candidate-level hesitation from probability variation across selected decoder layers and applies localized calibration only to hesitant candidates. For each selected candidate, it derives a candidate-conditioned visual mask, constructs a localized counterfactual image, and uses the resulting logit change to estimate localized visual sensitivity. An independent visual-null branch further suppresses high-confidence candidates whose probabilities persist under a uniform-gray visual-null input. The two selective adjustments are combined with the original logits while leaving the LVLM parameters unchanged. Across multiple LVLM backbones on CHAIR, POPE, AMBER, MME, and MMHal-Bench, CaL-VCD improves hallucination mitigation over training-free baselines while preserving response quality. 

---
# Recoverability and Intervention Timing When AI Capabilities Outpace Oversight 

**Authors**: Duc Trung Hoang  

**Link**: [PDF](https://arxiv.org/pdf/2612.16820)  

**Abstract**: We prove two results about an operator's ability to shut down an autonomous system. First, under bounded rates and terminal regularity, we fix a physical state and compare optimal population survival with survival when the system is already off. Up to a quadratic remainder, the shortfall equals the time remaining multiplied by the smallest terminal excess hazard among the available responses. A positive coefficient puts the benchmark beyond reach sufficiently near the horizon, even for an operator with full information. Second, we decompose the survival cost of requesting a stop instead of executing it immediately into two signed contributions. The first measures excess exposure during the wait. The second measures the change in subsequent survival if command authority fails. The identity requires shared physical dynamics in the pending and off modes and state-preserving command transitions. We establish these results in a finite-state Markov model of artificial intelligence and oversight. In a synthetic deployment beginning in 2028, a request after nine years of expansion costs 4.76 percentage points of survival through 2100 relative to immediate execution. A policy trained by reinforcement learning gains 0.05 points over fixed protection when both can act at deployment. Comparing intervention at deployment with nine years of mandatory expansion gives 5.38 points for the separately trained policies and 5.34 points for fixed protection. These figures illustrate the model under specified rates. 

---
# Hypersphere-Aware Modality Decomposition in Vision-Language Joint Embedding Space 

**Authors**: Hyunwoo Oh, Si-Woo Kim, Seunghee Choi, Sungho Koh, MinJu Jeon, Myoungho Oh, U Jin Choi, Dong-Jin Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.16796)  

**Abstract**: Vision--language encoders map images and text onto a unit hypersphere. Yet, their embeddings remain separated by a modality gap that harms cross-modal transfer. Existing calibration methods struggle with two geometric failure modes: Euclidean mean shifts can distort neighborhoods on the sphere, while a single global hyperspherical transform cannot resolve instance-specific misalignment. To this end, we introduce \textbf{Semantic and Modality DeComposer (SMDC)}, a new instance-wise refinement for \emph{frozen} backbones that explicitly factorizes each embedding into a modality-invariant semantic direction and an instance-dependent modality bias vector. Also we propose \textbf{Multi-step Tangent-space Composition (MTC)}, a novel reconstruction operator that accumulates the bias via a sequence of small tangent space updates, thereby tracking hyperspherical curvature and avoiding the projection error of one-step updates. Without updating the backbone, SMDC generally improves cross-modal retrieval, classification, and COCO captioning, outperforming CLIP and prior global baselines, and also transfers to SigLIP2. 

---
# Ask Before You Guess: Using Belief Rule Bases of Expert Knowledge to Warm Start EMO 

**Authors**: Giovanni Misitano  

**Link**: [PDF](https://arxiv.org/pdf/2612.16759)  

**Abstract**: Evolutionary multiobjective optimization (EMO) methods often start from a random population, assuming minimal prior knowledge on the problem being solved. However, in some cases, an expert with rich knowledge on the problem is available. For instance, an engineer who modeled the problem knows from past attempts which way each variable pushes each output, which designs fail, and what to change first when they do. We propose a semi-structured interview that can be used to elicit this knowledge from an engineer. The answers are then turned into a belief rule base that carries the information as beliefs with explicit ignorance. The rule base then warm starts an EMO method by walking an initial population to a promising region in the search space without any evaluations of the problem being solved. We validate the warm start with a simulated engineer answering the interview. Assuming a limited evaluation budget, we show the warm start provides a significant search boost on most of the twelve engineering problems we consider across three EMO methods. After an EMO method is done, the same rule base also reads the final population back to the engineer. The read shows the engineer, in the vocabulary they gave during the interview, whether their knowledge matches the found non-dominated solutions, where it differs, and where it provides new information the engineer never stated. This information could be used to validate the optimization model and find defects that have been overlooked. 

---
# From Malware Functions to MITRE ATT&CK Tactics: Evaluating the Capability of Large Language Models 

**Authors**: Anagha S Nair, Vignesh Kumar Kembu, K V Riya, Antony Samuel, Antonino Nocera, Vinod P  

**Link**: [PDF](https://arxiv.org/pdf/2612.16746)  

**Abstract**: Static malware analysis demands substantial reverse engineering expertise to manually inspect decompiled code and infer adversarial intent. While Large Language Models (LLMs) show promise in automated code comprehension, their capacity to map low-level binary logic to standardized threat frameworks remains largely unquantified. In this work, we evaluate the efficacy of LLM in inferring MITRE ATT&CK tactics directly from decompiled routines of Windows Portable Executable (PE) binaries. Specifically, we statically extract individual functions via Ghidra and assess model performance under zero-shot and few-shot prompting regimes. To evaluate attribution reliability, we quantify inter-model agreement via Jaccard similarity and benchmark predicted tactic sets against ground-truth threat intelligence reports. Our findings characterize the accuracy, consistency, and operational boundaries of LLMs in automated behavioral attribution, offering actionable insights for integrating generative models into static reverse engineering workflows. 

---
# When the Gain Is in the Ruler: Criteria, Sampling, and Models: Quantifying Measurement Sensitivity in Post-Training and Agent Evaluation 

**Authors**: Jiawei Xin, Minjie Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.16742)  

**Abstract**: In industrial post-training, evaluation scores directly govern operational decisions: whether to collect data, revise a recipe, or deploy a checkpoint. We analyze four recurring measurement failure modes in a production multi-document audit agent and its post-training stack, where initial conclusions reversed once the evaluation instrument was audited. (1) Scoring-criterion artifacts: relaxing strictness from L0 to L3 on 213 tool-calling items raises base-model hits from 127 to 168 (+32.3%), against a 0-4 item method spread, and reorders top checkpoints. (2) Label-attribution artifacts: rebuilding attribution from per-call execution logs reverses which internal model ranks highest across 13 projects. (3) Observation-window sensitivity: in a 340-step GRPO run, an unadjusted linear reward trend gives t = +2.91 over the first 200 steps but t = +0.15 over the full trajectory. (4) Reference-label instability: revising the adjudication rubric flips 46.8% of 760 paired votes, 89.6% in one direction, and reverses majority alignment on contested items from 17.6% to 70.0%. On a matched 396-item subset, disagreement follows criterion (39.4%) >> sampling (13.1%) > model family (12.1%). Controlled fine-tuning shows the criterion is written into weights: two LoRA adapters differing only in the rubric version behind their supervision disagree on 74.8% of held-out items versus 4.6% for a seed change (exact McNemar p = 4.0e-28, c = 0). Models amplify the inherited majority-class prior by 1.10x-1.73x relative to held-out priors (1.03x-1.48x relative to training priors), decreasing monotonically with scale. Because production pipelines lack expert sign-offs (expert_signatures = 0), reported accuracies are agreement rates with an active ruler; we propose a three-layer reference architecture (programmatic facts, silver standard, multi-family agreement) to make evaluation sensitivity explicit. 

---
# MEDA: Medical-Oriented Activation Editing for Hallucination Mitigation in Medical Large Vision-Language Model 

**Authors**: Tianbo Wang, Yuqing Ma, Lingyan Meng, Zhange Zhang, Kewei Liao, Jian Yang, Simin Li, Jinyang Guo, Xianglong Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.16740)  

**Abstract**: Despite notable advances in automated medical image interpretation, Medical Large Vision-Language Models (Med-LVLMs) continue to suffer from severe hallucinations, posing critical safety risks in clinical deployment. Editing LVLM activations has shown promise for mitigating hallucination with minimal cost. However, due to the requirements of medical domain expertise, existing methods struggle to capture imaging manifestations and diagnostic principles that are critical for clinical interpretation, thereby limiting their effectiveness. To address these limitations, we propose the first MEDical-oriented Activation Editing (MEDA) method by integrating Query-decisive Manifestation Steering (QMS) and Principle-driven Diagnosis Induction (PDI) to promote Med-LVLM's expertise elicitation. Specifically, QMS retrieves positive query-decisive imaging manifestations as trusted guidance for activation steering, while PDI constructs positive principle-embedded diagnostic prompts to induce expert-like clinical reasoning. Extensive experiments across multiple modalities demonstrate that MEDA efficiently improves the response factuality for both VQA and report generation tasks, achieving up to 10.6\% improvement on IU-Xray, while exhibiting generalization and few-shot robustness for practical application. 

---
# When Reasoning Overrides Seeing: Diagnosing Conflicts Between Visual Evidence and Reasoning Chains in Multimodal Judges 

**Authors**: Yaying Chen, Kelu Yao, Junxiao Xue, Zenan Chen, Shanji Liu, Yekai Huang, Chenghui Lv, Xiangyang Miao, Wen Shen, Chao Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.16726)  

**Abstract**: Recent evaluation work provides vision-language model (VLM) judges with both an evaluated model's final answer and its accompanying reasoning chain, aiming to help judges detect errors that are hard to identify from the answer alone. However, when the reasoning appears plausible but is incorrect, it remains unclear whether a VLM judge will detect the conflict with visual evidence and make the correct decision, or be misled into an incorrect judgment. To investigate this question, we construct a controlled benchmark comprising natural model-error reasoning chains and paired-image reasoning chains. We evaluate diverse VLM judges by fixing the image, question, and incorrect generated answer while varying whether an erroneous reasoning chain is provided. The results show that erroneous reasoning chains can mislead a VLM judge into accepting an incorrect generated answer that it correctly rejects under answer-only judging. To further investigate the source of the misleading effect, we decompose reasoning chains into two stages: visual observation and subsequent inference. We then extend this benchmark with stage-controlled reasoning chains that introduce an error at a designated stage. We find that observation errors exert a stronger misleading effect than subsequent inference errors across all judges, indicating that observation errors are the primary source of the effect. Our benchmark and stage-level diagnostics support evaluating and improving VLM judges' reliability in verifying visual observations against the image and checking whether subsequent inference follows from them, rather than relying on reasoning-chain fluency. 

---
# Mitigating Numerical Hallucinations in LVLMs via Counting-Sensitive Visual Enhancement 

**Authors**: Yaying Chen, Kelu Yao, Zhenxin Qin, Junxiao Xue, Chenghui Lv, Yekai Huang, Xiangyang Miao, Shanji Liu, Wen Shen, Chao Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.16722)  

**Abstract**: Large Vision-Language Models (LVLMs) rely on visual counting across many vision-language tasks, such as chart understanding, geometric reasoning, and multi-step visual reasoning. However, LVLMs still suffer from numerical hallucinations, generating quantities that are inconsistent with the visual input. Existing studies have primarily focused on mitigating object hallucinations, but they cannot effectively address the more complex numerical hallucinations that require quantity aggregation beyond object recognition. In this work, our attention analysis suggests that visual counting is not reducible to object recognition, but requires quantity aggregation from count-relevant visual evidence in middle-to-late layers. Motivated by this finding, we propose a training-free framework that identifies count-relevant image regions and enhances the LVLM's attention toward them. Specifically, we define the Counting-Relevant Sensitive (CRS) score with SAM-derived instance masks to identify attention heads most sensitive to counting cues, thereby localizing key counting evidence. We further introduce Counting-Sensitive Visual Enhancement (CSVE) to enhance the LVLM's attention to these regions during inference. Experiments across counting benchmarks and LVLM architectures show that CSVE can improve counting accuracy without additional training. 

---
# NeuSOGA2.5D: Multi-View Neuro-Symbolic Implicit Geometric Abstraction 

**Authors**: Qingde Li, Qingqi Hong, Zihan Li, Jie Tian  

**Link**: [PDF](https://arxiv.org/pdf/2612.16721)  

**Abstract**: Reconstructing accurate, watertight 3D geometry from sparse multi-view observations is essential across robotics, autonomous systems, and mixed reality. Conventional pipelines face persistent trade-offs: discrete volumetric grids and extracted meshes introduce spatial aliasing, high memory overhead, and discretization artifacts that perforate thin structures or seal fine openings; neural implicit and learned depth-fusion methods require per-scene optimization or opaque network weights with limited analytical guarantees; and classical rational splines or uniform basis functions can oscillate across sharp depth discontinuities.
We present NeuSOGA2.5D, a training-free, zero-ground-truth neuro-symbolic framework that reconstructs a closed-form, C2-continuous, pure piecewise-polynomial 3D implicit solid from calibrated 2.5D views. Supporting direct 2.5D inputs and multi-view RGB captures lifted into tight canonical Euclidean orthographic frames. Without GT masks, the front-end extracts depth-domain outer contours and nested holes via non-shrinking Taubin fairing, while the symbolic core builds 2D area implicit polygon splines paired with overshoot-free C1 tensor-product Partial Shape-Preserving Spline (PSPS) depth surfaces (harmonic slopes, compatible twist) and depth halfspaces.
NeuSOGA2.5D builds the solid in 0.22s and ray-marches unseen views in 0.31s/view. On all eight NeRF-Synthetic scenes (3 views,zero-GT), it achieves 86.6% Novel Silhouette IoU (+7.4% over TSDF) and 0.0605 Z-MAE; on real-world fox and 3D GT benchmarks, canonical orthographic encoding reaches 93.04% IoU, cutting 3D Chamfer Distance by 26.3% and normal roughness by 14.5% over perspective encoding. 

---
# HiModSHAP: Hierarchical Multimodal SHAP for Exact Cross-Modal Interactions of Any Order 

**Authors**: Korbinian Randl, Franco Rugolon  

**Link**: [PDF](https://arxiv.org/pdf/2612.16715)  

**Abstract**: Existing scores that quantify how much a multimodal model relies on cross-modal interactions return a single number, and most stop at pairs of modalities. With three or more modalities, a pairwise score is not the share of any exact decomposition, and one number does not show which modalities interact, at which order, or through which features. We present HiModSHAP (Hierarchical Multimodal SHAP), a model-agnostic framework that decomposes each prediction exactly into own effects and interaction terms of every order, explains any chosen term at feature level with attributions that sum exactly to it, and summarises the terms in interaction shares. To our knowledge, HiModSHAP is the first method to compute modality and feature-level interactions at the same time. We show that InterSHAP, the current state of the art, is a lossy summary of the above decomposition: it is exact only when no interactions among three or more modalities are present. On synthetic data with exact ground truth, HiModSHAP recovers the true interaction share of 1.000 for a pure five-modality interaction, whereas InterSHAP yields only 0.625. Moreover, all of HiModSHAP's feature-level explanations match the ground truth up to numerical precision. On two clinical tasks, intensive care mortality and breast cancer metastasis prediction, models with similar interaction shares differ at the feature level. For half of the breast cancer patients, more than 10% of the interaction involves three or more modalities. This highlights the need for metrics like HiModSHAP that go beyond pairwise interactions. 

---
# Quantum Memory beyond Classical Bounds for Long-Context Language Models 

**Authors**: Maida Wang, Xiao Xue, Minh Chung, Tobias Guggemos, Peter V. Coveney  

**Link**: [PDF](https://arxiv.org/pdf/2612.16703)  

**Abstract**: How language models retain an ever growing context within limited memory is a major challenge in long-context tasks. This paper explores the potential of quantum memory as a contextual resource for language models, specifically by encoding relational information from history into quantum states, with the retrieval method determined by subsequent queries. In a controlled long-context relational task, we rigorously establish an upper bound on accuracy achievable by any classical memory given a fixed capacity and surpass this limit on the Quantinuum H2 trapped-ion processor. When storing relationships among 64 and 128 people, the single shot accuracy was 0.965 and 0.882, respectively, higher than that of any classical memory of the same scale. Frozen language models can turn this quantum readout directly into natural language answers. Scaling further to 12 qubits, we stored context comprising over 100,000 tokens. With error correction, a history of a few million tokens would fit in a few dozen logical qubits. This demonstration provides verifiable experimental evidence for context-specific quantum memory and offers a new starting point for future memory architectures in language models that integrate quantum and classical systems. 

---
# NiCoRec: Numeric Inter-Model Consistency Recovery via Semantics-Preserving Planning 

**Authors**: Bowen Jiang, Weixing Zhang, Jialong Li, Anne Koziolek  

**Link**: [PDF](https://arxiv.org/pdf/2612.16696)  

**Abstract**: Software systems are often described by several models, kept in different tools, that must stay consistent, for example, the total mass in a satellite system's design model must not exceed the bound in its requirements model. A broken constraint needs a repair: a short sequence of model operations that restores it. After each operation, however, the tools run their own consistency rules, which can change the values being repaired. We encode repair under these rules as a task for a standard numeric planner, so that the planner decides the repair. We prove that, if the encoding is faithful and the rules' execution order does not matter, the plans are exactly the valid repairs, the cheapest plan gives the cheapest repair, and a task without a plan has no repair. NiCoRec reads the model files with hand-written adapters or a large language model (LLM), writes the planning task with a deterministic encoder or LLM encoders, and replays every plan. On four modelling frameworks, NiCoRec is correct in all 60 repair tasks with adapters and the deterministic encoder and in 98% with LLM encoders; from raw model files plus the engineer's operations, with three LLMs, it is correct in 87% with LLM encoders and 81% with the deterministic encoder, against at most 28% for LLM-only baselines. The deterministic encoder needs no LLM but new code for new constructs; the LLM encoders handled 16 further semantic features but are limited by output length. In an exploratory comparison, LLMs used as planners returned longer repairs or ignored rule effects. 

---
# Multi-physics-informed neural networks enable reliable hydrogen-flow prediction in proton exchange membrane water electrolysis 

**Authors**: Mohammad Abdul Baseer, Alex Alisson Bandeira Santos, Prashant Kumar, Erick Giovani Sperandio Nascimento  

**Link**: [PDF](https://arxiv.org/pdf/2612.16685)  

**Abstract**: Green hydrogen (GH2) production through proton exchange membrane water electrolysis (PEMWE) is important for low-carbon energy systems, yet accurate hydrogen (H2) output prediction remains challenging across diverse operating conditions and cell configurations. Conventional data-driven neural networks learn nonlinear relationships but do not explicitly incorporate the electrochemical principles governing H2 generation. This study develops a multi-physics-informed neural network (Multi-PINN) framework for H2-flow prediction using an experimentally derived PEMWE dataset. Two physics-guided targets are incorporated during training: H2 production estimated using Faraday's law from direct current and from current density and electrode area. The framework employs multilayer perceptron (MLP) and one-dimensional convolutional neural network (1DCNN) architectures. Reliability is evaluated using independent testing, 5-fold cross-validation, residual and error-distribution analysis, non-parametric statistical tests, bootstrap 95% confidence intervals, inference-time assessment and SHapley Additive exPlanations (SHAP). The 1DCNN-Multi-PINN achieves stronger overall regression performance, with an R2 of 0.99751, MSE of 1152.678, NMSE of 0.00248 and Pearson correlation of 0.99876, while the MLP-Multi-PINN achieves a lower MAE of 8.29369. Cross-validation demonstrates stable predictive behaviour across training-validation partitions. Both models retain millisecond-scale single-sample inference. SHAP identifies power, power density, cell voltage, current and current density as dominant predictors, supporting the physical relevance of the learned relationships. These findings demonstrate the potential of multi-physics-informed learning to combine predictive accuracy, statistical robustness, physical interpretability and computational efficiency for renewable-integrated PEMWE applications. 

---
# UnWSP: Discovering Concept Unlearning Interventions through Weight-Space Programming 

**Authors**: Ashutosh Ranjan, Vivek Srivastava, Shirish Karande, Murari Mandal  

**Link**: [PDF](https://arxiv.org/pdf/2612.16657)  

**Abstract**: Concept unlearning in text-to-image diffusion models requires identifying where to intervene and how to modify the model while preserving non-target capabilities. Existing approaches encode these decisions in human-designed editing algorithms. We investigate whether large language models (LLMs) can autonomously discover such interventions through weight-space programming. We introduce UnWSP, a gradient-free framework in which an Editor constructs executable weight-editing programs and a Tester provides behavioral feedback from generated images. Across object, artistic-style, and NSFW concept unlearning on Stable Diffusion v1.4, feedback-guided exploration improves the harmonic mean of erasure and retention over a no-feedback variant, from 27.5 to 81.8 for objects and from 20.0 to 79.1 for NSFW concepts. Analysis reveals recurring interventions in token embeddings and cross-attention projections, lexical suppression shortcuts, and a negative association between edit size and retention. These findings suggest that autonomous programming can discover effective interventions, but that empirical feedback, semantic evaluation, and exploration of alternative hypotheses are important for reliable concept unlearning. 

---
# ELOCK: Elite Locking in Maximum-Likelihood Gaussian Estimation-of-Distribution Algorithms 

**Authors**: Jun Zhang, Tong Qian, Weijie Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.16647)  

**Abstract**: Gaussian estimation-of-distribution algorithms (EDAs) that combine elitism, maximum-likelihood (ML) estimation and adaptive variance scaling can stall on long slopes. Classical variance-collapse analyses contain no elite and do not explain this stall. We identify the stall as a distinct state, elite locking (ELOCK), and derive a quantitative theory of it. It has three parts: a gap map, a locking criterion and sampling probes. The gap map follows the standardised gap between the elite and the mean under a deterministic moment closure: the elite enters the ML estimate, the distribution contracts towards it, and the improvement-triggered scaling rule rarely fires. The criterion, in closed form, decides whether a locked fixed point exists; its gap and contraction rate follow from the truncated population size and the mean and variance of the selected tail, without fitted parameters. The probes, skewed and heavy-tailed sampling factors that preserve the Gaussian mean and covariance, enter the theory through two numbers each. They explain why variance scaling does not cure the stall and indicate two repairs: a scale controlled by cumulative step-size adaptation with adequate damping, or the anticipated mean shift, which adds motion without waiting for an improvement. In 40 cells with predictions fixed in advance (20-50 dimensions), the measured locked gap is within -6.3% to +3.4% of the predicted one, and both repairs raise the success of the locking factors on the tested far-start quadratic functions from at most 2 to 30 of 30 runs. 

---
# OT-Steering: Inference-time Scaling and Steering of Diffusion Models Via Optimal Transport 

**Authors**: Qichao Wang, Shizhuo Cheng, Junyi Zhang, Yuanchuan Wang, Wenzhe Qian, Min Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.16641)  

**Abstract**: Particle-based inference-time steering improves diffusion generation by reallocating computation according to intermediate rewards, but typically overlooks inter-particle geometry. Reward-driven replacement can therefore discard promising particles whose potential is not yet reflected in their scores. Our insight is to formulate steering as transport from the current particle distribution to a reward-tilted target distribution. Accordingly, we propose OT-steering, which uses optimal transport to approach the reward-tilted distribution while controlling geometric cost. The resulting transport plan provides particle-specific conditional distributions for two steering mechanisms. Discrete Transport Steering (DTS) realizes transport through resampling or greedy selection based on these conditional distributions, jointly accounting for rewards and geometry. Its constrained variant incorporates capacity and coverage constraints, offering a flexible design space for diversity and stability. To extend the framework to flow matching models with deterministic sampling, Barycentric Transport Steering (BTS) constructs barycenters as conditional expectations under the transport plan, enabling directed exploration while retaining the highest-reward particle. Experiments on SDXL, SD3.5, FLUX.1, and FLUX.2 demonstrate further improvements in generation quality, highlighting the value of particle geometry for inference-time scaling. 

---
# PhAIL: Real-Robot Policy Benchmarking from First Principles 

**Authors**: Sergey Arkhangelskiy, Dmitry Matov, Vladimir Yakunin, Alexander Sobol  

**Link**: [PDF](https://arxiv.org/pdf/2612.16633)  

**Abstract**: Benchmarking physical AI across fast reactive policies, slow-thinking language models, and human teleoperators faces a practical trilemma: fixed task suites require re-running every prior model when tasks are added, pairwise arenas discard tied runs and output shifting Elo scores instead of task completion rates, and raw averages confound policy skill with lucky task or session draws. We address this from first principles with a closed-loop real-robot benchmarking framework, deployed as PhAIL (this https URL). By running multi-policy batches on shared tabletop setups, an $L_2$-regularized additive log-odds model separates policy capability from task complexity and session variation, producing calibrated completion rates and 95% confidence intervals across sparse, unequal runs -- even when policies specialize across skills. Using those uncertainty estimates, an active scheduler selects which task and policy subset to run next by maximizing expected information gained per minute of lab time, automatically pairing new models and unseen tasks with fast calibrated reference policies (anchors). Validated on a 10,000-run simulation bank and deployed across 3,800 physical trials on 289 DROID tasks, PhAIL places eight robot policies, four zero-shot large language models, and human teleoperation (95.6%) on one completion scale. Video- and world-action models (61-68%) outperform standard vision-language-action policies (37-52%) across every skill family, and zero-shot OpenAI GPT-6.2 Astra leads autonomous models at 81.1%, yet every autonomous paradigm stays at or below 37% on multi-step tasks. Meanwhile, public simulator leaderboards correlate weakly with physical rankings (Kendall $\tau = 0.42$-$0.50$), underscoring why continuous real-robot evaluation is essential. 

---
# PicoVMs: Agent Environments as Deterministic State Machines 

**Authors**: Shawn Wanxiang Zhong, Junxuan Liao, Xiangpeng Hao, Andrea C. Arpaci-Dusseau, Remzi H. Arpaci-Dusseau  

**Link**: [PDF](https://arxiv.org/pdf/2612.16603)  

**Abstract**: AI agents increasingly run untrusted commands in isolated, ephemeral Linux environments. These environments need to be lightweight, branchable, and reproducible. In existing stacks, heavy, scattered state makes branching costly, and nondeterminism makes past states hard to reproduce.
We introduce picoVMs, virtual machines that run these environments as deterministic state machines. PicoVMs co-design the guest kernel and virtual machine monitor (VMM) around three principles. A deviceless interface replaces virtual hardware with hypercalls, funneling all external events through one narrow boundary. Self-contained state keeps everything in guest memory, so branching needs no serialization. Deterministic execution makes state depend only on external events, so a compact journal of them rebuilds any past state.
We build Picobox, a picoVM for unmodified Linux container images. Host-coordinated memory management lets the host zero and reclaim memory, so environments start fast and stay small. A direct-access container filesystem shares images across environments and serves files from memory. A host fork branches an environment, sharing unmodified pages copy-on-write.
With an 8.5 kLoC kernel and VMM, Picobox runs the reference solutions of 98.7% of 1,067 tasks across six agent benchmarks and replays them identically. Compared with Kata Containers on Firecracker, it cold-starts in 1.58 ms, runs tasks 1.34x faster, packs 178x more idle environments, and branches up to 314x faster. Picobox is open source at this https URL. 

---
# Current Data and Evaluation Practice Fail to Show Whether Content-Based Detection of LLM-Era Bots Works 

**Authors**: Nan Li, Bo Kang, Tijl De Bie  

**Link**: [PDF](https://arxiv.org/pdf/2612.16595)  

**Abstract**: LLM-generated content is increasingly common on social media, rising concern over large-scale manipulation through advanced bots. AI-detectors are remarkably effective at detecting LLM-generated texts, and thus hold promise for detecting such social media bots. However, the length of social media posts is often well below the threshold above which AI-detectors are reliable. For this reason, social media bot detectors also exploit other modalities, such as network connectivity, profile information, and measures of coordination between suspected accounts.
Although the use of such other modalities is important, we argue it is important to assess how much the text modality by itself can contribute to LLM-era bot detection, as a function of the number of posts available. Understanding this is important to enable the design of bot detection systems that maximally exploit post texts, and that are robust against current or future campaigns that better evade detection through other modalities.
Unfortunately, we find that the currently available benchmark datasets and evaluation practices are insufficient for assessing how effective LLM-era bot detectors are at exploiting post texts. We put forward four criteria any useful benchmark dataset must satisfy, and find that none of the existing ones satisfy all four. Furthermore, we suggest five design choices that must be made in an evaluation pipeline. To enable robust interpretation of the evaluation result, these must be reported, but that is rarely done in practice.
We conclude our paper with concrete improvements in evaluation practices of text-based LLM-era bot detectors. 

---
# REUSE: REgrasping for USE in Task-Conditioned In-Hand Manipulation 

**Authors**: Wolin Liang, Yirui Yuan, Chenxu Zhang, Zhoutou Liu, Yang Gao, Zhanpeng Jin  

**Link**: [PDF](https://arxiv.org/pdf/2612.16579)  

**Abstract**: A dexterous hand can change how it holds a tool after picking it up, and tool use often requires it: a claw hammer picked for striking must be rotated in the hand before it can pry, closed scissors must be opened before cutting, and a pencil held eraser-end forward must be flipped before writing. Task-oriented grasping chooses a grasp once, before the pick; in-hand reorientation is given its goal. Neither judges whether the grasp already in the hand fits the instructed use. We study task-conditioned in-hand regrasping: given the use and the current grasp, judge whether the grasp affords the use, and if not, change it in hand. We present REUSE (REgrasping for USE) and a simulated benchmark with three tools. A vision-language model (VLM), fine-tuned on grasp states labeled by simulator predicates, makes the judgment from a third-person and a wrist view; reinforcement-learning teachers, chained backward from the final use, pick, regrasp, and use the tools; and the regrasp is distilled into a vision-language-action (VLA) policy. We test the step by the use that follows it. From grasps that a teacher delivers, using the tool directly succeeds from 50.2% of the hammer and 46.7% of the pencil starts, and always regrasping from 50.0% and 44.3%; judging first raises this to 99.7% and 89.7%, within 1.3 points of an oracle decision. The hammer is always delivered in the strike grasp, so the instruction alone decides; the pencil grasp must be read from the images, and without the wrist view the pencil falls to 42.8%. When the VLA takes the step by itself, the use succeeds from 97.0% and 75.9%. For scissors, whose regrasp is harmless when it is not needed, always opening the jaw is best (98.9% against 94.3% without the step). A general-purpose multimodal model answers 28.9% of the planner's test questions, the planner 77.1%. 

---
# Kinematic Modeling of Bio-Inspired Hybrid Gough-Stewart Manipulator via Deep-Learning Methods 

**Authors**: Mohammad Montazeri, Parsa Namazian, Mehdi Tale Masouleh, Mohammadreza Nayeri, Ahmad Kalhor  

**Link**: [PDF](https://arxiv.org/pdf/2612.16574)  

**Abstract**: Kinematics in the scope of robotics refers to the study of motion without reference to the causes of motion, focusing on the governing relationship between joint-space parameters and the task-space parameters. The main purpose of this paper is to solve the kinematics of a serial chain of bio-inspired Gough-Stewart parallel robots, which have the potential capability of modeling natural actuators such as the human leg. In this study, a novel neural network model is introduced that can be used as an alternative to existing modeling approaches by implementing an innovative network architecture. To achieve this, a dataset is generated within the hypothetical workspace of the Gough-Stewart Manipulator (GSM) using the simple independent inverse kinematics equations at first. By feeding this dataset into the network, the model is trained to obtain the pose of the workpiece of a unit Gough-Stewart manipulator according to the given lengths of its six actuators and the geometry of its two plates. Then, by concatenating this model for an arbitrary number of Stewart segments, the forward kinematics solution of any Serially-Connected Gough-Stewart Platform (SCGP) is achieved. Finally, the results obtained from direct kinematics model are validated through several case studies and compared with prior models in the literature. By discussing the applications of the serial-parallel Gough-Stewart mechanism in biomechanics and natural actuator modeling, it is concluded that the proposed model is suitable for both medical and industrial use. 

---
# Robust 3D Spatial Reasoning under Point-Cloud Degradation: From Diagnosis to Geometry-Anchored Visual Token Restoration 

**Authors**: Chao Hu, Guanlin Wu, Yueling Che, Jie Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.16572)  

**Abstract**: Real-world point clouds are often noisy or sparse, as well as incomplete, which can distort the object positions and geometric relations required for spatial reasoning. However, most three-dimensional large multimodal models (3D-LMMs) are evaluated only on clean point clouds, leaving their reliability under practical sensing degradation largely unknown. We therefore investigate two key questions: how different point-cloud degradations cause failures in 3D spatial reasoning, and whether the corrupted visual tokens can be restored without retraining the original 3D-LMM. To answer these questions, we introduce SQA3D-C, a controlled degradation benchmark for situated 3D question answering, and GeoAnchor, a query-independent adapter that repairs decoder-facing visual tokens while keeping the original model frozen. Across representative backbones, SQA3D-C reveals markedly different robustness profiles: local coordinate distortion is more damaging than aggressive sparsification, while stronger clean performance does not necessarily imply greater robustness. Across 15 degradation settings, GeoAnchor recovers 21.7% of the exact-match (EM) loss and 22.4% of the relaxed exact-match (EM-R) loss while preserving clean performance. Without domain-specific tuning, it further yields relative EM gains of 5.5% on ARKitScenes-SQA and 9.6% on MMVR-SQA, which respectively evaluate transfer to imprecise mobile-device point clouds and radar point clouds. These results establish decoder-facing token evidence as a more direct intervention target for robust 3D spatial reasoning. 

---
# PhysCoder: Monocular Video-to-Simulation via Agentic Algorithm Discovery 

**Authors**: David Fox, Kevin Qinghong Lin, Raul Santos-Rodriguez, Mauro Comi, Philip Torr, Mengyue Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.16566)  

**Abstract**: Converting real monocular videos into physically grounded simulations offers a scalable way to create realistic environments for physical AI. The task is challenging, requiring the estimation of interdependent geometry, object poses, camera parameters and latent physical properties across scenes with diverse objects, occlusions and camera motion. Hand-designed pipelines are numerically precise but fail to generalise across scenes, whereas agentic approaches can flexibly adapt to individual videos but struggle to set numerical scene values directly, limiting their precision. We propose PhysCoder, a learnable agent that casts video-to-simulation as the iterative refinement of a reconstruction algorithm by an off-the-shelf coding agent. PhysCoder features two key innovations: (i) Search over algorithms, where instead of guessing scene parameters directly, the agent reconfigures, composes and writes numerical methods that fit all scene values to low-level visual features (depth maps and cameras, with the masks and meshes of objects and surfaces); and (ii) Numerical feedback, which compares rendered simulations with these features for every object and frame alongside step-level diagnostics, enabling the agent to identify reconstruction errors and refine the corresponding numerical algorithms without relying on a VLM to perceive subtle visual differences. On a new testbed of 100 synthetic rigid-body videos from CLEVRER, Physion++ and PhysInOne, covering multi-object collisions, motion-revealed physical properties and diverse everyday scenes, PhysCoder outperforms both its hand-designed initial algorithm and an agent that sets scene values directly from the video, on all evaluated metrics, reducing position error by 42% and object-scale error by 10% relative to the former, and by $2.6\times$ and $2.9\times$ relative to the latter. Code is available at this https URL 

---
# Small Language Models for Verified OpenQASM State Preparation 

**Authors**: Juhani Merilehto  

**Link**: [PDF](https://arxiv.org/pdf/2612.16559)  

**Abstract**: We study direct generation of complete OpenQASM 2.0 programs for three families of states on two to five qubits. Three 124-million-parameter language models, trained from random initialization, each specialize in a single family. A deterministic router admits explicitly specified requests, and a simulator checks the first generated circuit against the requested state up to global phase. The released models generated 383 correct first circuits for 384 exact-format requests across two sealed panels. The verifier withheld the sole incorrect circuit. On a public panel, the specialist and deterministic pipelines each solved all 24 cases with identical instruction counts and held six off-contract requests. In a separate paired pilot using a frozen Qwen3.5-9B normalizer and simulated review for free-form inputs, the system delivered 18/18 exact-format requests and 10/18 Gemini-assisted paraphrases under the applicable delivery policies. All ten assisted prompts that reached a specialist yielded correct first circuits. We release the checkpoints, final-continuation data, public questions, raw outputs, and runnable harness. 

---
# Efficient Phishing Website Detection with Typed Decision Models 

**Authors**: Georg Goldenits, Sebastian Raubitzek, Ahmad Mohsin, Helge Janicke, Andreas Ekelhart  

**Link**: [PDF](https://arxiv.org/pdf/2612.16558)  

**Abstract**: Large language models can detect phishing websites accurately, but they are too slow and costly for security applications that must check every page. To address this limitation, we propose a two-stage method built on typed decision models, which return probabilities in a single forward pass. In the first stage, a decision model answers twelve yes/no questions about indicators of phishing, and a small classifier uses the answer probabilities to compute a phishing score. Pages with a low score are released as benign, and only the remaining pages reach a slower and stronger model. We evaluate the method with seven open-weight decision models and the proprietary Jev. Our experiments on the Putra dataset show that the first stage alone reaches F1-Scores of 0.92 to 0.97, and the best open-weight models match or exceed Jev. When phishing is rare, the first stage passes about one page in ten to the second stage, which improves detection and cuts runtime six- to sevenfold. We also test the method on a second, newer dataset (PhreshPhish). Settings fitted on Putra do not transfer and release 19\% to 56\% of the phishing pages, but after the small classifier is retrained on PhreshPhish, the first stage again reaches F1-Scores of 0.92 to 0.95 while the decision model remains unchanged. A test on the filter's scores detects such a shift without labels, and 500 to 1{,}000 labelled pages suffice to adapt the filter. These results suggest that decision-model filters can make phishing detection with language models considerably more efficient, provided that their settings are monitored and refitted when the incoming pages change. 

---
# SoK: Shadow IT, Shadow AI, and the Shift from Artefact-Centred to Execution-Path Assurance 

**Authors**: Tooba Aamir, Mohan Baruwal Chhetri, Marthie Grobler, Shahroz Tariq, Chandra Thapa  

**Link**: [PDF](https://arxiv.org/pdf/2612.16546)  

**Abstract**: Shadow AI is often characterised as an extension of Shadow IT, yet it remains unclear whether the assumptions, risks, and governance controls developed for Shadow IT adequately apply to the unauthorised use of generative and agentic AI systems. This paper presents a Systematisation of Knowledge comparing Shadow IT and Shadow AI across organisational, security, and governance literature. Our synthesis shows substantial continuity in the drivers of shadow use and in security and governance concerns, meaning traditional Shadow IT controls, including service discovery, identity management, data protection, supplier review, and sanctioned alternatives, remain largely applicable. However, we find that for some Shadow AI uses, service- or artefact-level visibility provides only partial assurance because security and governance properties depend on the capabilities, permissions, connections, context, outputs, and actions realised in a use. We therefore introduce the \textit{AI-use instance} as the primary unit of analysis and propose an \textit{execution-path assurance framework} for tracing how an AI use acquires capability, accesses resources, exercises privilege, and influences downstream actions. This perspective helps security, risk, and governance teams distinguish where established controls suffice and where additional execution-path visibility is required. Finally, we highlight open questions concerning how AI-use instances can be monitored, assured, and governed, particularly how organisations can achieve sufficient execution-path visibility to assess consequential AI activity without disproportionate monitoring or privacy intrusion. 

---
# LEO-Gaussian: Structure-First Lagrangian-Eulerian Radiative Gaussian Splatting for Continuous-Time Tomographic Reconstruction 

**Authors**: Kaiyu Guo, Liang Zhao, Biao Wang, Kang Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.16541)  

**Abstract**: Dynamic tomographic reconstruction from sparse projections is highly ill-posed: expressive deformation fields can match measurements while drifting anatomically over time. We propose LEO-Gaussian, a structure-first Lagrangian-Eulerian radiative Gaussian model that allocates center correction and localized covariance residuals through channel-wise splitting. Rather than introducing anchors or factorized fields as new components, our contribution is a channel-semantic allocation for sparse projection inversion: center corrections are weighted toward a low-rank anchor scaffold, while a dense Eulerian field retains complementary log-scale strain and conservative rotation updates. Controlled experiments attribute accuracy primarily to this weighting and anchors primarily to coherent optimization and efficiency. A local Jacobian analysis motivates suppressing redundant transport and stiff rotation. Across public 4D CT benchmarks, LEO-Gaussian improves fidelity, temporal coherence, and runtime over strong neural-field and radiative-Gaussian baselines. Held-out-view, multi-case HFEN/TRE/ROI, noise/jitter, initialization, and real biplane studies further demonstrate local anatomical fidelity, robustness, and reliable unseen-view prediction under clinically practical acquisition constraints. Code is available at this https URL. 

---
# ATLAS: Agenda Tracking and Linking through Adaptive Selection for Streaming Clinical Dialogues under Bounded Context 

**Authors**: Kuk Jin Jang, Jaewoo Kim, Hyoungjun Kim, Kwangho Lee, Gibae Son, Hyun woo Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.16521)  

**Abstract**: Clinical conversations contain multiple concerns and questions that emerge, recur, and may remain unresolved. We introduce ATLAS (Agenda Tracking and Linking through Adaptive Selection), a streaming framework that updates a structured agenda state from each utterance under bounded context. ATLAS extracts typed events, associates them with dynamic agendas, links open questions to exact answer utterances or abstains, and derives whether each agenda is unaddressed, addressed, or fully addressed. A confidence router accepts high-confidence NLI candidates, rejects low-confidence ones, and sends only uncertain cases to an LLM verifier. On held-out conversations, confidence routing reduces verifier calls by about 83% at exact-link accuracy comparable to calling the verifier on every candidate, and the result holds on the test conversations that model selection never touched. Controlled synthetic conversations augment sparse agenda and unanswered-question patterns. A learned bounded context buffer matches unbounded retention at a small fraction of the tokens. These are component results on expert-created, role-played dialogues, and reliable end-to-end agenda tracking is not yet established. 

---
# Cheap to Adapt, Easy to Attack: Shared Adversarial Vulnerabilities Across Typed Decision Models 

**Authors**: Tao Han, Haiyan Yin, Jie-Jing Shao  

**Link**: [PDF](https://arxiv.org/pdf/2612.16507)  

**Abstract**: Typed decision models are cheap to build: developers quickly adapt a few public backbone checkpoints and deploy them for sensitive decisions such as financial risk assessment. We show that this also makes them easy to attack. The sibling attack crafts adversarial image perturbations on a public sibling adapted from the same checkpoint as a private target. Across six held-out targets, sibling-crafted perturbations flip 55.9\% of initially correct decisions, compared with 15.4\% for the shared ancestor and 62.5\% for white-box attacks on the same targets. Layer-depth and gradient analyses reveal that this sibling advantage crystallizes at the final decision readout and siblings retain shared spatial sensitivities and aligned perturbation directions. We then propose alignment-based fusion rules on a bank of public models to improve transfer across scales. Across six held-out targets and three seeds, fusion raises the mean ASR over a single D3-9B source from 12.9\% to 27.3\% on Hateful Memes, 20.1\% to 48.7\% on FinMME, 13.6\% to 39.6\% on KIE, and 21.0\% to 52.1\% on DecisionRobust. We also evaluate the model-bank attack on two commercial APIs, including Jev. Adversarial training mitigates model-bank attacks within the training domain, whereas its effects on other domains are smaller and less consistent, underscoring the need for lineage-aware defenses for private decision models.
Keywords: AI Safety, Jev, System One Models, Adversarial Attacks, Red Teaming 

---
# Unlocking Compositional Visual Generation via Reinforcement Learning 

**Authors**: Jialuo Li, Chieh-Yun Chen, Jiannan Huang, Min Shi, Fengzhe Zhou, Humphrey Shi  

**Link**: [PDF](https://arxiv.org/pdf/2612.16496)  

**Abstract**: We introduce Imago, an online reinforcement learning (RL) post-training recipe for compositional text-to-image (T2I) generation. While online RL can unlock latent compositional capability in pretrained T2I models, prior work centers on policy objectives and leaves evaluation, rewards, prompt corpora, and rollout sampling insufficiently explored. We first audit existing benchmarks and aesthetic metrics to build a length-stratified evaluation suite with an independent visual-appeal metric. Under this controlled protocol, preference-trained rewards may induce reward hacking; what works instead is zero-shot probability-weighted scoring (ProbScore) from a compact multimodal LLM (MLLM), which outperforms preference-trained and prompt-likelihood rewards without requiring larger backbones. Treating the prompt corpus as the RL environment, we construct scene-graph-controlled corpora and show that a two-stage short-to-long curriculum outperforms single-stage training and naive mixing. To improve rollout efficiency and diversity, we combine prefix-sharing tree sampling with training-free feature modulation and velocity norm regularization, cutting compute and gradient variance while raising accuracy. Collectively, applying this recipe yields Imago-2B, -4B, -6B, and -8B without sacrificing visual appeal, establishing open-source state-of-the-art results at 6B and 8B while closely approaching Nano-Banana~2. We release our code, prompt corpora, evaluation infrastructure, and model weights as an open recipe for T2I RL post-training. 

---
# Accurate Rounding Needn't Be Slow: FastRound for Post-Training Quantization of Vision Transformers 

**Authors**: Le Su, Zhi Jin  

**Link**: [PDF](https://arxiv.org/pdf/2612.16476)  

**Abstract**: Rounding-based reconstruction methods achieve state-of-the-art accuracy in low-bit Post-Training Quantization (PTQ) of Vision Transformers (ViTs). However, these methods typically rely on AdaRound-style optimization with 20k iterations, resulting in reconstruction times of 52.0--282.0 mins per ViT on average. This cost further recurs across bit-widths, hardware platforms, and model updates. We propose FastRound, which replaces AdaRound-style optimization in existing reconstruction frameworks with sign-based rounding optimization, reducing the number of iterations by 20x. However, under this reduced iteration budget, the rounding variables struggle to find suitable integer codes when the quantization scale is shared within each output channel. We therefore propose Absorption-Aware Rank-1 Scale Learning (ARSL), which factorizes element-wise weight scales into input- and output-channel factors. The former is absorbed into the activations to retain Integer General Matrix Multiplication (INT-GEMM) execution, and both factors are learned along the absorbed path. To reduce the memory-bound overhead around INT-GEMM, we further develop a dedicated 4-bit GEMM kernel with fused epilogues and shared-memory scale broadcasting. Integrated into up to six reconstruction frameworks, FastRound accelerates reconstruction by 13.5--21.3x on ImageNet and 6.8--18.9x on COCO while maintaining comparable accuracy. Moreover, the designed kernel achieves an average speedup of 7.64x over 32-bit floating-point (FP32) inference. The code will be made available upon publication. 

---
# Near-Miss Detection Verification with Retrieval-Augmented Vision Language Models 

**Authors**: Soheil Keshavarz, Brian Yang, Bart G. Treece, Xuegang  

**Link**: [PDF](https://arxiv.org/pdf/2612.16462)  

**Abstract**: Infrastructure-mounted video analytics systems flag traffic conflicts using surrogate safety measures (SSMs), which lack the scene context needed to separate genuine near-misses from false alarms. Verification requires trained reviewers and does not scale to continuous monitoring. This paper proposes a retrieval-augmented, human-in-the-loop near-miss verification framework that combines (i) a set of previously reviewed events, (ii) an exemplar retriever that selects comparable reviewed events for few-shot prompting of vision-language models (VLMs), and (iii) an ensemble of three VLMs and a rule-based model to make more reliable near-miss identification and identify events that need human review. The study uses 300 conflicts detected at a Seattle intersection and reviewed by a trained panel, with 100 events held out to test the framework. The retriever combines video, metadata, and kinematic representations through tunable weights. Retrieved exemplars close roughly two-thirds of the gap between random selection and the best available exemplars, and improve classification performance and agreement with the panel over zero-shot prompting and random exemplars for every VLM tested. The proposed framework reaches 0.80 and 0.83 for recall and F1, respectively, with 84% of events handled by automated verification. 

---
# Brain-VPA: A Unified Eight-Part Cortico-Cerebellar Architecture for Multi-Rate Embodied Control 

**Authors**: Yeonseok Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.16461)  

**Abstract**: Monolithic vision-language-action (VLA) models keep a multi-billion-parameter decoder inside the control loop, where batch-one DRAM bandwidth bounds the decision rate: a 3B-parameter FP16 autoregressive decoder on a 68 GB/s edge module needs at least 353 ms for one four-token command. Vision-Predictor-Action (VPA) and Aero-VPA remove language decoding from the loop and run a sub-20M-parameter latent predictor with a two-step flow-matching solver, but their preprints show that such a loop is neither a semantic planner nor safe without a deterministic shield. We therefore treat VPA as a subcortical-cerebellar co-processor and specify the rest of the brain around it. We contribute (i) Brain-VPA, a unified eight-part cortico-cerebellar architecture with an end-to-end multi-rate dataflow, explicit tensor interfaces, a three-bus asynchronous contract, and a bandwidth-schedulability condition for the whole pipeline; (ii) a sharp-wave-ripple-inspired offline consolidation loop that distills cortex-solved recoveries into skill-gated cerebellar primitives with exact non-interference and into verified finite-state rules for the basal ganglia; (iii) a hypothalamic allostasis governor that enters energy, thermal and compute budgets into the runtime objective as barrier constraints and gives a compute-aware safe-speed bound; and (iv) remedies for VPA's open issues (multi-milestone phase resets, the mini-batch VICReg rank floor, copycat causal confusion, sim-to-real transfer) and for two integration bottlenecks (cross-frequency jitter, shield-versus-replanning arbitration). The paper reports no new robot or training experiments and closes with a pre-registered evaluation protocol. 

---
# GeoRefiner: Geometry-Conditioned Plug-and-Play Action Refinement for Vision-Language-Action Models 

**Authors**: Haijier Chen, Shoujian Zhang, Xiaoquan Sun, Bo Chen, Ziyi Ding, Jiahui Chen, Jiarun Zhu, Huanzhang Hu, Dongchen Zheng, Mingqi Yuan, Jiayu Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.16438)  

**Abstract**: Vision-Language-Action (VLA) models have achieved notable progress in general-purpose robotic manipulation. However, their visual representations often lack explicit modeling and supervision of 3D spatial structure and geometric relations, which results in degraded performance under environmental perturbations and insufficient precision for contact-rich, fine-grained tasks. While recent geometry-aware VLA methods incorporate geometric information into policy learning, they are often tightly coupled to backbone-specific architectures and cannot be easily adapted to different base VLAs. To address this limitation, we introduce GeoRefiner, a geometry-conditioned plug-and-play framework for inference-time action refinement. It leverages task-relevant geometric features to predict residual action corrections and employs a staged training strategy that progressively establishes geometry-aware representations and enables lightweight adaptation to new systems. Extensive experiments across multiple benchmarks and diverse base VLA models demonstrate that GeoRefiner consistently improves performance and can be adapted across architectures with limited additional training. 

---
# ReasonGrasp: Grounded Vision-Language Reasoning for Constraint-Aware and Multi-Stage Task-Oriented Grasping 

**Authors**: Shayan Ahmadi, Amir Arsalan Nematollahi, Mehdi Tale Masouleh, Ahmad Kalhor  

**Link**: [PDF](https://arxiv.org/pdf/2612.16436)  

**Abstract**: Vision-Language Models (VLMs) offer advanced semantic reasoning for task-oriented robotic grasping but frequently fail in physical execution due to spatial and mechanical hallucinations. This paper introduces a hybrid reasoning framework that bridges high-level semantic logic with low-level geometric precision. The architecture operates across four sequential stages. First, a VLM evaluates scene feasibility and plans pre-grasp operations. Second, open-vocabulary segmentation models isolate the target and generate geometric grasp candidates. Third, the generated grasp candidates are overlaid on the scene image, grounding the second VLM's reasoning in physically instantiated grasp options and enabling it to select the most suitable candidate based on task requirements, safety constraints, and physical affordances. Finally, a convolutional neural network predicts the physical stability of the remaining candidates for stable execution. Evaluated on a custom 6-DOF Delta parallel robot platform across 88 offline instances and 124 independent physical trials, the framework achieves a 90% perception success rate and an 82% physical execution success rate on standard task-oriented grasping. In complex scenarios requiring constraint-aware reasoning and sequential pre-grasp operations, the system maintains perception success rates of 87.5% and 91.67%, respectively, alongside real-world grasp execution rates of 83.33% for constraint-aware reasoning grasping and 75.00% for pre-grasp operation grasping. By delegating spatial regression to dedicated geometric vision engines and grounding VLM reasoning in explicitly generated grasp candidates, the proposed architecture mitigates spatial hallucination while enabling task-aware grasp selection for autonomous physical manipulation. 

---
# Cross-Path Sub-Hierarchy Decoding with Negative Supervision for Hierarchical Text Classification 

**Authors**: SangHun Im, Suyeon Cho, Gibaeg Kim, Heung-Seon Oh  

**Link**: [PDF](https://arxiv.org/pdf/2612.16435)  

**Abstract**: Hierarchical Text Classification (HTC) assigns documents to labels organized in a tree- or DAG-structured hierarchy. Recent sub-hierarchy generation approaches improve scalability by operating on document-specific sub-hierarchies, but ancestor-only designs restrict cross-path interaction, confine training to positive-only supervision, and prevent contrastive learning with hierarchy-grounded negatives. We propose HiCroN, a scalable hierarchy decoder that relaxes this design through a cross-path mask, curriculum negative sampling with positive path masking, and a dual-space structural contrastive objective. Experiments on three HTC benchmarks show that HiCroN achieves strong performance among the compared methods under both encoder-decoder and decoder-only settings. 

---
# Screenshot or Text Memory for GUI Agents? Public Benchmarks Almost Never Test When Pixels Matter 

**Authors**: Jiaxuan Luo, Xiangxi Shi, Yingxin Jia, Wenqi Zheng, Yuanyuan Tan, Fiona Gu  

**Link**: [PDF](https://arxiv.org/pdf/2612.16433)  

**Abstract**: Public graphical user interface (GUI) agent benchmarks almost never test pixel memory, remembering how a visual item looked once off screen, so scores cannot tell when costly screenshots beat text. A task tests pixel memory only when a visual item cannot be reopened and no text recorded at the time suffices. Auditing 5,152 tasks across 14 benchmarks, we find that every visual item outside MemU-Bench can be reopened; even within MemU-Bench, none of its five unrecoverable visual tasks keeps a pixel advantage over frontier task-blind captions. Still, a published screenshot memory (DualMem) beats captions on AndroTMem. We show this gain reflects trajectory context rather than item pixels, with annotated earlier screens adding nothing over nearby steps. By contrast, on our paired suite of unrecoverable visual items, drawn or photographed, screenshots far outscore optical character recognition (OCR) and unrelated screens, and DualMem's retrieved screenshots overtake captions on visual items. Task-blind captions fail on subtle differences unless frontier models list measurable attributes, and once the source screen shows 12 products, even detailed frontier captions costing more tokens than the screenshot trail it by about 20 points for frontier and open readers alike. The lead over OCR holds for live agents in an Android emulator. Testing pixel memory requires unrecoverable visual items on realistically dense screens, revealed as relevant only off screen, with OCR, attribute-listing caption, and neighbour controls. 

---
# Activity Recognition Using Multimodal Data and Artificial Intelligence: Application to the Detection of the Impact Moment in Human Falls 

**Authors**: Tresor Y. Koffi  

**Link**: [PDF](https://arxiv.org/pdf/2612.16417)  

**Abstract**: Global demographic aging is accompanied by a significant increase in falls among elderly people, the second leading cause of accidental death in this population. This thesis proposes innovative approaches for precise detection of the impact moment during falls, focusing on identifying the exact instant of ground contact to reduce false alarms and optimize emergency response. Our first contribution establishes a robust baseline using classical machine learning techniques with careful selection of discriminant inertial variables, achieving 99.5% accuracy. The second contribution improves the UP-Fall dataset and constructs a new 3D skeletal dataset with precise impact annotations, publicly available via Zenodo. The third contribution presents a hybrid STGCN-GRU-BiLSTM architecture for enhanced spatio-temporal modeling of 3D skeletal data. Our major contribution, Hypergraph-Mamba, integrates hypergraphs with selective state-space models, capturing higher-order relationships efficiently. Its lightweight variant, DistillH-Mamba, preserves essential spatio-temporal knowledge while reducing inference time by 73.8%, enabling deployment on embedded devices. Experimental validations on multiple datasets demonstrate the robustness and generalization of our approaches, providing accurate, efficient, and deployable systems for medical surveillance and fall management in elderly care. 

---
# Thinking is Talking: Looped Transformers Natively Support Latent Communication 

**Authors**: Jiaheng Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.16395)  

**Abstract**: Latent communication enables language models to exchange internal representations without natural language as an intermediary. In looped Transformers, the output of a computational module can serve as its own input in the next iteration. Since this output can be processed by the module itself, it should likewise be consumable by another instance of the same module. This observation motivates Native Latent Communication, which repurposes recurrent computation interfaces for direct state exchange without additional training, alignment, or text generation. Experiments demonstrate that directly recurrent models achieve accuracy comparable to full-text communication and exhibit broad cross-depth compatibility, in contrast to conventional Transformers. Further experiments reveal a relationship between recurrent interface design and communication capability. Remarkably, native communication can improve overall reasoning accuracy while generating fewer tokens than single-model reasoning. These findings suggest that latent communication can be an intrinsic capability of recurrent architectures. 

---
# Beyond Reconstruction: A Multi-Level Benchmark with SVG-Specific Quality Metrics for Image-to-SVG Generation 

**Authors**: Rui Zhang, Junhao Cao, Yixin Su  

**Link**: [PDF](https://arxiv.org/pdf/2612.16386)  

**Abstract**: Existing image-to-SVG benchmarks typically focus on individual task settings, limiting systematic evaluation across diverse input conditions. For evaluation, generic visual similarity metrics do not fully align with human preferences for photo-to-SVG abstraction, and generic aesthetic scorers face domain shift and category-dependent biases on SVGs. To address these limitations, we introduce SVG-Scope, a 3,497-sample benchmark covering clean reconstruction, restoration under 12 types of composable perturbations, and photo-to-SVG abstraction within a unified evaluation framework. We further develop SVGAes by fine-tuning a generic aesthetic model on human ratings and Human Preference-Aligned Abstraction Quality Scorer for SVGs (PAQS-SVG) by adapting visual representations using pairwise human preferences for reference-free photo-to-SVG evaluation. On their respective validation sets, SVGAes improves Spearman correlation with human ratings from 0.429 to 0.901, while PAQS-SVG improves preference prediction accuracy from DINOv2's 84.46% to 89.50%. Evaluations of general-purpose multimodal models, specialized SVG models, and traditional vectorization methods show that advantages in clean reconstruction do not consistently extend to restoration, compound perturbations impair geometric preservation, and higher aesthetic scores in photo-to-SVG abstraction can accompany content drift. 

---
# CareCall-Bench: Do AI Front-Desk Agents Stay Safe and Private When Patients Call in Hinglish? 

**Authors**: Shailesh K. R., Mohammed Jamil Nasir  

**Link**: [PDF](https://arxiv.org/pdf/2612.16375)  

**Abstract**: Hospitals are beginning to let AI agents answer their front-desk phone lines, yet there is no public way to check whether such agents book the right appointment, recognise an emergency hidden in a routine request, or refuse to change one patient's appointment at another caller's request. We introduce CareCall-Bench, an open benchmark of simulated hospital front-desk calls built on $\tau^2$-bench. It provides a fully synthetic Bengaluru hospital (40 doctors, 2,000 patients, 14 front-desk tools and a written front-desk policy) and 240 procedurally generated tasks in matched English/Hinglish pairs, covering booking, rescheduling, cancellation, lab-report enquiries, symptom-to-department routing, red-flag emergencies, panicking callers and privacy traps. Every task has a single verifiable correct outcome on the hospital database; safety and privacy are graded separately from task success. Evaluating 5 agents served on Amazon Bedrock, we find that the best agents complete about nine in ten calls in text, but privacy is the weakest skill: most agents changed or cancelled appointments for relatives they could not verify. Code-mixing costs accuracy: 108 matched pairs passed only in English against 65 only in Hinglish (exact McNemar p = 0.001). Reliability is lower than single-try accuracy: the strongest open agent passes 88% of tries but only 64% of tasks in all four tries. When agents hear callers through synthetic Indian voices, a noisy 8 kHz phone line and Amazon Transcribe, most lose significantly, and Hinglish callers lose most. In an offline hearing test, the speech recogniser's language setting decides whether a Hinglish emergency survives a noisy line (7% with Indian English vs. 71% with automatic language identification). We release the hospital, tasks, generator, simulation harness, speech pipeline and scoring code. 

---
# Cost-Aware Active Diagnosis and Trustworthy Causal Experience Reuse for Failure Recovery in CFD Agents 

**Authors**: Yutong Li, Yong Yu, Jianqiao Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.16358)  

**Abstract**: CFD agents can detect solver failures and incorrect simulation results, yet selecting an effective repair remains difficult when similar symptoms arise from different causes. Repeated trial and error wastes computation, while reusing successful repairs without checking their causal basis can propagate unnecessary changes and incorrect diagnoses. We present a plug-in that combines Cost-Aware Active Diagnosis (CAAD) with Trustworthy Causal Experience Reuse (TCER) to improve failure recovery within a finite computational budget. CAAD constructs compatible joint root-cause hypotheses and updates their probabilities using observed evidence and intervention outcomes. It selects diagnostic trials or direct repairs by balancing expected information gain and recovery probability against estimated CFD cost. TCER stores intervention-supported experience and applies separate trustworthiness and applicability gates before reuse. The plug-in is integrated into CFD Forge, which retains responsibility for simulation execution and acceptance checks. Evaluation covers five main failure cases, seven supplementary cases, and experience-transfer tests in supersonic forward-facing-step and converging-diverging nozzle flows. CAAD recovers all five main cases, compared with three for the original CFD Forge agent, and reduces cumulative CFD runtime by 53.9%. In the positive-transfer test, TCER reduces interventions from three to one. In the negative-transfer test, it prevents an inapplicable joint-fault explanation from being reused and reduces CFD runtime by 49.4% relative to ordinary repair-memory reuse. These results demonstrate that cost-aware diagnosis and gated causal experience reuse improve recovery success and reduce computational cost. 

---
# HeCo: Fast-Slow Hebbian Co-Processors for Frozen Language Models: Compositional State Tracking with Single-Token Answers and Optimizer-Free Updates 

**Authors**: Qifei Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.16354)  

**Abstract**: Following a sequence of state-changing instructions requires remembering each entity's episode-specific starting state while reusing or revising the underlying transition rules across episodes. To isolate these two memory functions without modifying pretrained weights, we introduce HeCo, an external fast-slow Hebbian co-processor placed between the final normalization layer and vocabulary head of frozen dense (4.63B) and mixture-of-experts (25.23B) Gemma 4 models. Within each episode, fast outer-product memory binds entity names to initial states and resets afterward; across episodes, a 4 KiB slow bank updates four transition operators from paired feedback via local cross-covariance averaging. Trained solely on single-step examples, the interface composes supplied multi-step operator chains internally and emits a single answer token. On symbolic benchmarks, substituting another episode's fast bindings drops single-step accuracy from 100% to 12.32% on both backbones, whereas rebuilding cleared slow operators from paired feedback restores 100% with the interface fixed. On 512 post-freeze three-step episodes per backbone using new entity names and a held-out initial-state phrasing, six frozen checkpoints average 43.73% exact match on Dense and 94.15% on MoE, compared with 0.27% and 0.00% for 160-token native prompts that nearly always hit the generation limit. After an unannounced rule switch, step-1/8 local averaging reaches the steady-state recovery threshold across all 16 stream conditions per backbone without an optimizer (while an online gradient bank recovers throughout at higher cumulative accuracy), and support-free norm-scaled readout leaves all 320 GSM8K greedy prefixes unchanged ($\Delta\mathrm{NLL} \le +8.56 \times 10^{-6}$ on WikiText-103). 

---
# Auditing Biological Plausibility Claims in Neural Architectures with Structural--Functional Connectomic Assays 

**Authors**: Yosuke Miyanishi, Toshihiro Ota, Keita Mitani  

**Link**: [PDF](https://arxiv.org/pdf/2612.16348)  

**Abstract**: Biological analogies can guide neural architecture design. Evaluating claims of biological plausibility requires distinguishing hypotheses about fixed wiring, stimulus-conditioned activity, and the link between structure and dynamics. We propose a claim-specific audit that pairs each hypothesis with a measured object, metric, control, and failure mode. The assays measure exact-zero structural sparsity, degree heterogeneity, weighted reciprocity, spectral scale, intrinsic timescales, same-input visual alignment, and correlations between in-degree and timescale. We audit dense language models, visual Transformers, Transformer-equivalent Hopfield retrieval, independently trained static-memory Hopfield models, Brain Dragon Hatchling (BDH), and FORCE and topology-constrained recurrent networks, using biological references from C. elegans, mouse V1, MICrONS, and Allen Mouse resources. Dense weights fail basic anatomical tests. On shared visual stimuli, models show above-random representational alignment with mouse V1 and weak linear prediction of neural responses. Sparse recurrent baselines have sparser wiring, while their in-degree-timescale correlations remain weak or negative. BDH shows a learned positive correlation between effective in-degree and timescale across seeds and on held-out text, supported by permutation and random-initialization controls. Across language and vision, we analyze the retrieval matrix and retrieved content separately. HopfieldLM correlations vary across seeds, whereas ViTH consistently shows positive routing correlations and negative retrieved-content correlations. The audit makes biological plausibility claims testable at the level of individual measurements. 

---
# DeepAM: Tropical Cyclone Intensity Forecasting via Storm-Centered Angular-Momentum Field Learning 

**Authors**: Xiaoning Yu, Lei Liu, Jiahui Huang, Wuyang Zhang, Tengyuan Liu, Bin Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.16346)  

**Abstract**: Data-driven weather models typically predict atmospheric variables on fixed grids, and data-driven tropical cyclone (TC) models regress storm attributes directly. Each formulation carries a representation limitation. The fixed grid discards the cylindrical geometry that organizes a translating vortex, so the storm's structural inductive bias cannot be exploited, and the directly regressed targets share no common physical state, so their forecasts can be mutually inconsistent. We introduce DeepAM, a physics-structured learning framework that, to our knowledge, is the first to reformulate 6-24 h TC prediction as the evolution of a storm-centered angular-momentum field. DeepAM couples structured transport with learned residual dynamics to update this field and derives all intensity and structure targets from the same evolving state, which incorporates storm asymmetry directly and guarantees consistency across the predicted targets. At the 12 h lead, DeepAM reduces the intensity MAE by 15.1% relative to the strongest competing learning method, while its four-lead mean RMW MAE and mean $R_{34}$ MAE decrease by 44.3% and 16.6%. These results show that learning in a physics-grounded state space is an effective route to mutually consistent TC intensity and structure prediction. 

---
# From Change Captions to Semantic Tags: Multi-Task Change Understanding in Remote Sensing 

**Authors**: Asim Kaymak, Enes Ozelbas, Ali Can Karaca  

**Link**: [PDF](https://arxiv.org/pdf/2612.16338)  

**Abstract**: Remote sensing change captions describe temporal differences in natural language, but variations in terminology make their semantic content difficult to compare across datasets. We develop a language-model-assisted caption-to-tag procedure that extracts evidence from reference captions and applies two taxonomy mappings to produce multi-label targets for objects, attributes, and events, with masks for unavailable attributes. The resulting LEVIR-C2T, SECOND-C2T, and WHU-C2T datasets are combined into a unified dataset (LSW-C2T) while preserving their original data splits. Across 15 pretrained visual backbones, we compare independent classifiers with a shared multi-task model that predicts tags directly from image pairs without captions at inference. Task sharing yielded average Macro-F1 gains of 0.56--0.83 percentage points on the individual datasets but no average gain on LSW-C2T. Cross-dataset transfer incurred substantial losses, and unified training improved 9 of 18 task--dataset comparisons. The findings are subject to limitations arising from automatically derived targets, test-based model selection, and single-seed evaluation. The derived datasets provide a common basis for evaluating semantic change tagging, and the unified dataset extends label coverage across the included sources. The dataset and source code will be made publicly available upon journal publication at this https URL. 

---
# STARFlow Policy: Learning Robot Actions with Normalizing Flows 

**Authors**: Ruichen Deng, Mutian Tong, Qinyu Zhao, Wanxi Dong, Yong-Hyun Park, Liang Zheng, Lingjie Liu, Jiatao Gu  

**Link**: [PDF](https://arxiv.org/pdf/2612.16334)  

**Abstract**: We introduce STARFlow Policy, a generative model that uses autoregressive normalizing flows to learn the joint distribution of a robot's next several continuous actions given its observations and task. Building on recent advances in TARFlow-based image generation, we model each action chunk with invertible Transformer blocks that alternate between forward and reverse temporal order. The flow evaluates the exact log-likelihood of a chunk in one pass. We maximize this likelihood end to end on noise-smoothed demonstrations and invert the flow to sample action chunks at inference. With a pretrained vision--language backbone, the model can state its next subtask in words and then sample continuous actions conditioned on that plan within a single autoregressive sequence. For reinforcement learning, we use the plan probability and the conditional density of the chunk as originally sampled to compute a joint policy ratio. On bimanual block handover, fine-tuning with binary rewards improves test success both with and without plans. The same formulation controls a physical arm during drawer manipulation and a simulated humanoid that replans whole-body joint targets from proprioceptive feedback and either a language instruction or sparse motion targets. 

---
# Perturbing the Path: Hard-Clock Flow Matching as a Limited-Data Regularizer 

**Authors**: Hyun-Tae Choi, Kensuke Nakamura, Xiahai Zhuang, Byung-Woo Hong  

**Link**: [PDF](https://arxiv.org/pdf/2612.16330)  

**Abstract**: In flow matching (FM) with a shared linear interpolation schedule across spatial locations, the source latent, current state, and time uniquely determine the target velocity. When training data are scarce, this relationship may encourage the model to memorize individual training examples. Common limited-data remedies modify the data pipeline, model architecture, or optimization, but do not directly address this path-induced shortcut. We instead perturb the training path with an endpoint-preserving hard clock: each spatial position starts transport at a random hidden time, leaving the target uncertain even when the source is recognized. The method preserves the endpoints, per-location interpolation directions, squared-error loss form, architecture, and sampler. For the hard-clock path, minimizing the expected squared-error FM loss yields a velocity field that satisfies the weak continuity equation for the prescribed intermediate distributions. For the same pair of endpoints, different clock draws produce different training states and velocity targets. We hypothesize that this variation helps limit overfitting to individual examples when data are scarce, but that its benefit may shrink or reverse as the dataset grows. Across all six limited-data settings, hard-clock FM achieves lower FID and higher recall than base FM. These results show that our hard clock can improve sample quality and broaden coverage of the target distribution when training data are scarce. 

---
# Changing Only the Final Selection Rule in Prompt Search: A Descriptive Study and a Preregistered Replication 

**Authors**: Bowen Xu, Jiaying Li, Boyu Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.16329)  

**Abstract**: Automatic prompt optimisers end by returning one candidate from a pool of scored candidates. On an imbalanced classification task this last step decides how the minority class is treated. We compared two rules for selecting the final prompt from each completed search, validation accuracy and balanced validation accuracy, applied to the same pool, and compared the two picks of each search on the same test rows. Both studies use GEPA with one proposer and two related 1.7B models, Qwen3-1.7B-Longevity and its base model Qwen3-1.7B. Study L (24 searches per model, one imbalanced LongevityBench task) is descriptive, because two binding deviations changed the executed software after its freeze. In it the two rules returned different text in 43 of 48 searches, and 43 of 48 searches met the registered good-change endpoint (higher minority recall, balanced accuracy not lower by more than 0.05). Study R is a preregistered confirmatory replication on a binary question about medical abstracts; in its recorded workflow the public test split was first fetched after the searches and both picks had been registered. Its pooled tests did not reach the registered threshold: 33 of 56 control searches met the good-change endpoint and 33 of 56 lowered majority recall, against 36 needed for each, so neither hypothesis was rejected. Under the registered rule both misses are inconclusive, and the registered substantive-replication field is NO. The tuned model met both registered per-model criteria: its two picks differed in 27 of 28 searches, with a mean change in minority recall of 0.162 (95% interval 0.138 to 0.185). In the base model the two rules chose the same candidate in 22 of 28 searches. Descriptively, in every search of study L and every control search of study R whose picks differed, minority recall rose and majority recall fell. Neither study shows that the balanced pick discriminates better. 

---
# Omega Ratio Optimization in Markov Decision Processes 

**Authors**: Li Xia  

**Link**: [PDF](https://arxiv.org/pdf/2612.16322)  

**Abstract**: This paper studies Omega ratio optimization in discrete-time Markov decision processes (MDPs) with finite state and action spaces. As a risk measure contrasting expected gains and losses against a target, the fractional and positive-part structure of the Omega ratio precludes direct use of standard Bellman equations and the dynamic programming principle. We develop a bilevel framework: an outer one-dimensional ratio optimization and an inner parametric MDP policy optimization. Monotonicity and convexity of the inner value function enable a root-finding scheme for the optimal ratio. For fixed ratios, we construct equivalent standard MDPs. Finite-horizon and discounted infinite-horizon settings use state augmentation with reward history and admit optimal history-dependent deterministic policies; stationary one-period rewards yield an average-reward MDP without augmentation, retaining stationary deterministic optimality. A centered Bellman equation handles unbounded value functions in the discounted case, yielding closed-form solutions for auxiliary-state tails. Policy-iteration-type algorithms with error bounds are devised for the three models, and numerical tests on an inventory example validate performance. 

---
# Reference Contamination in Time-Series Anomaly Detection: Lessons from a 28,700-Meter Water Utility Deployment 

**Authors**: Ebenezer Tarubinga, Young-Shin Kim, Blessing James Siwonde  

**Link**: [PDF](https://arxiv.org/pdf/2612.16283)  

**Abstract**: Many anomaly detectors judge a reading against the same entity's recent history. When a fault persists, that history fills with the fault and the contrast disappears. We measured this reference contamination in a service that ranks household water meters for inspection in Anyang, South Korea. Of the 4,722 meters flagged by our night-flow rules, 82.3% already showed a standing condition. In a controlled experiment, injecting a standing leak into 12.5% of the per-meter forecaster's history drove its area under the receiver operating characteristic curve (AUROC) to 0.274, below chance. At 25% contamination it scored 0.500. A rule that compares persistent night flow among similar meters reached 0.956 AUROC on injected standing conditions. On injected new faults, a supervised classifier outperformed the per-meter forecaster by 0.098 AUROC. On 515 labeled public series, a level score referenced to a clean prefix outperformed a normalized residual in the longest-duration band. We added a persistent night-flow ranking alongside the combined inspection ranking. Only 17 meters appeared in both top-100 lists. In an exploratory comparison with later meter replacements, the night-flow and combined rankings had hazard ratios of 1.79 and 1.68, respectively. 

---
# Validation of Moremi Asabia Agent on the Ethio-CXR Dataset: A Radiologist-Reviewed Diagnostic Accuracy Study 

**Authors**: Osman Tanko, Joshua Opare-Boateng, Kibrom Haftu, Ewunate Assaye Kassaw, Messay Gebrekidan, Darlington Akogo  

**Link**: [PDF](https://arxiv.org/pdf/2612.16282)  

**Abstract**: Chest radiographs guide everyday clinical decisions for heart and lung disease, but timely expert interpretation is difficult to access across most health systems worldwide. Multimodal vision-language models can now generate complete narrative reports, but systems developed predominantly on Western hospital data often misinterpret radiographs from regions with different disease patterns, varied imaging equipment, and high rates of healed tuberculosis. Moremi AI is an African-developed multimodal health AI platform; its Asabia module uses vision-language modeling with structured anatomical verification for radiograph interpretation. In this study, we conducted an independent clinical validation of Moremi Asabia using digital chest radiographs from the multicenter Ethio-CXR dataset (Ethiopia) curated by the Tiru-Rad diagnostics research team. Two senior radiologists evaluated generated narrative reports against ground-truth labels across 19 cardiopulmonary findings, with diagnostic accuracy quantified using 95% Wilson score confidence intervals. In the primary clinical radiologist validation, Moremi Asabia demonstrated strong diagnostic agreement with senior radiologists, achieving a pooled diagnostic concordance of 91.2% (92.0% for Reviewer 1, 90.3% for Reviewer 2). For the critical distinction between normal and abnormal radiographs, the model achieved a binary diagnostic accuracy of 96.0% (95% CI: [93.1%, 97.7%]), clinical sensitivity of 93.9% (95% CI: [88.0%, 97.0%]), specificity of 97.3% (95% CI: [93.8%, 98.8%]), and a positive predictive value of 95.6% (95% CI: [90.1%, 98.1%]). An exploratory analysis on enhanced Asabia Beta achieved a 96.7% detection rate across 300 scans. 

---
# Informing the Base Policy with Manipulator State for Coordinated Quadrupedal Loco-Manipulation 

**Authors**: Siyuan Li, Qinqin Xiao, Zhiyong Lu, Xingyu Dai, Peng Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.16279)  

**Abstract**: Loco-manipulation policy learning for quadrupedal manipulators is an important yet challenging problem that requires whole-body coordination. A common learning-based paradigm is hierarchical: a base policy is trained for locomotion and paired with an arm controller, on top of which a higher-level policy generates base and manipulator commands. Such a base policy tracks only its own motion command and has limited awareness of the manipulator state, which limits whole-body coordination. We propose to inform the base policy with the manipulator state from two complementary perspectives: (i) a compact five-dimensional arm-to-base message, comprising the remaining end-effector displacement, its magnitude, and the arm's manipulability, which tells the base what the arm still needs to do and how well it can do it; and (ii) a graded manipulability reward, defined relative to a fixed reference, which penalizes low-capability arm configurations and gives the base an incentive to act on this information. In command-tracking experiments, the informed base policy yields better whole-body coordination than existing methods, with substantially more accurate end-effector tracking and improved base command tracking. On the dynamic object grasping benchmark, replacing only the base policy of the state-of-the-art method DQ-Net with the informed one raises the grasp success rate of the vision-based policy by 17.68%, averaged over four difficulty levels. Ablation studies confirm that the two components are complementary, and real-world experiments validate the effectiveness of our method. 

---
# SAVER: Leveraging Successful Demonstrations for Anomaly Diagnosis and Factor-Guided VLA Execution Recovery 

**Authors**: Boxiang Wang, Huizhi Chen, Zhiquan Wang, Zhaolin Yuan, Chao Yao  

**Link**: [PDF](https://arxiv.org/pdf/2612.16278)  

**Abstract**: Recent advances in vision-language-action (VLA) models have demonstrated strong generalization in robotic manipulation, yet long-horizon execution remains vulnerable to perception and control disturbances. Existing monitors detect anomalies but lack physical attribution, while rollback recovery can discard valid progress. Moreover, failure annotations remain costly despite the availability of successful demonstrations. To address these challenges, we propose a runtime diagnosis-to-recovery framework, that leverages successful executions as both priors for learning execution consistency and references for corrective recovery. We construct pseudo-inconsistent samples from successful trajectories to learn joint execution consistency, while independently modeling factor-wise marginal deviations. At runtime, joint consistency scoring detects execution anomalies, while calibrated marginal evidence identifies the affected physical factors. The resulting diagnosis guides recovery target selection from successful execution experience, enabling targeted local corrections while preserving valid task progress. Extensive experiments on LIBERO-10, SimplerEnv, and real-world manipulation tasks demonstrate that SAVER achieves 92.70\% ROC-AUC on LIBERO-10, outperforming the strongest reported baseline by 12.50 percentage points, and 84.13\% factor-level attribution accuracy, while improving end-to-end task success from 85.46\% to 92.24\% without retraining the underlying VLA policy. 

---
# Linguistic and Orientation Anchoring: Diagnosing VLM Failures in Fine-Grained Visual Matching 

**Authors**: Shuyue Feng, Cedric Caremel, Shintaro Shiba, Yoshihiro Kawahara  

**Link**: [PDF](https://arxiv.org/pdf/2612.16273)  

**Abstract**: Vision-language models (VLMs) excel across many multimodal tasks but still struggle with fine-grained visual comparison. Prior work attributes this weakness to linguistic anchoring: models map visual tokens to interpretable linguistic representations and reason in the linguistic space, potentially overlooking details that are difficult to verbalize. We first analyze frontier proprietary VLMs on paired matching. We select these latest and most capable models to determine whether the problem persists at the current capability frontier. Even without useful semantic labels, they continue to verbalize local structures, and random rotations and scaling cause substantial accuracy drops, revealing a failure mode we call orientation anchoring. Because proprietary models do not expose their weights or intermediate states, however, they cannot support mechanistic interpretability analysis. We therefore turn to the open-source Qwen and Gemma models for controlled fine-tuning and internal analysis. Fine-tuning on only 1,000 synthetic rotated pairs largely mitigates orientation anchoring and generalizes to unseen complexity levels and shape families, indicating that it is a learned shortcut. Visual-representation probing and logit-lens analysis further reveal two distinct adaptations: fine-tuned Qwen preserves fine-grained information from the original visual representation while remaining linguistically interpretable, whereas Gemma achieves comparable performance without preserving the original visual correspondence and with weaker linguistic separability. 

---
# Interactive Navigation for Open-Vocabulary Object Goals in Cluttered Environments 

**Authors**: Siyuan Li, Qinqin Xiao, Jia Yu, Taiyan Lang, Peng Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.16268)  

**Abstract**: Object-goal navigation (ObjectNav) is a fundamental problem in embodied intelligence, requiring an agent to localize and reach a target object in an unknown environment. While existing ObjectNav methods show great promise in well-defined simulators, real-world environments with open-set objects and cluttered layouts, pose significant challenges in exploration for open-vocabulary goals and path reachability. To address these challenges, we propose a novel Interactive Navigation approach for Open-Vocabulary object Goals (INOVG) in cluttered environments. By mapping open-vocabulary goals to functional landmarks, INOVG presents an effective global exploration policy that alleviates the lack of reliable room-level priors for fine-grained objects. To handle obstructions in cluttered environments, INOVG selectively interacts with objects along the path to restore reachability. Experiments on RoboTHOR and HM3D-OVON demonstrate that INOVG improves open-vocabulary ObjectNav performance in standard navigation settings. Furthermore, experiments in cluttered scenarios with blocked access to the goal show that INOVG can effectively restore path reachability, underscoring the importance of context-aware interaction reasoning in cluttered environments. In addition, we deploy INOVG on a real mobile manipulation platform, and the robot successfully performs goal-driven navigation with selective object interactions, even in the presence of real-world sensing and mapping noise. 

---
# Equations, Not Networks: LLM-Written Robot Models for Data-Efficient Control from One Video 

**Authors**: Maxim Mednikov, Oren Gal  

**Link**: [PDF](https://arxiv.org/pdf/2612.16265)  

**Abstract**: Robot controllers are typically trained either in a high-fidelity physics simulator or through extensive online interaction with the physical system. We investigate a third approach in which a large language model (LLM) observes a short demonstration video and writes a compact, differentiable physical model of the robot as equations in code. The model's physical constants are identified from a few short trajectories on the target robot, after which standard controllers (reinforcement learning or sampling-based planning) are trained or run inside the resulting surrogate. Reusing initial equations and recordings from earlier tasks, the same framework also supports behavior extrapolation from a single-sentence description without a video. To isolate the effect of the dynamics model, every other component (reference trajectory, reward or planner, hyperparameters, and evaluation) is frozen per task and shared across all methods. Across 6 locomotion and manipulation tasks on a simulated Unitree Go2 quadruped and a Franka Panda arm, controllers using the LLM-written models achieve median scores of 0.80-1.00, compared to 0.86-1.00 for the same controllers trained in the true physics simulator. They require 3.0k-37.5k environment steps on the target robot, whereas model-free reinforcement learning in true physics requires 88M-610M steps to match those scores (16,521 to 65,132 times fewer steps). As an ablation, a neural-network dynamics ensemble fitted to the exact same recordings and paired with the same controllers scores at most 0.02. Although the neural network fits the recorded data more closely, its out-of-distribution (OOD) prediction error grows sharply on states visited during closed-loop execution, while the equation-based model degrades little. 

---
# Learning Latent Skills for Hierarchical World Models 

**Authors**: Muyang Lyu, Tianqiu Zhang, Fang Fang, Si Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.16244)  

**Abstract**: Skills provide reusable behavioral templates that humans draw on to guide their behavior while adapting their movements to different contexts. Learning such skills from videos without action labels remains challenging because latent actions capture local visual transitions, while task instructions describe goals over longer time horizons. Existing approaches often require action labels or learn skills without jointly grounding them in language and action dynamics. We introduce a latent skill model that aligns a bottom-up encoder of video-derived latent action sequences with a top-down policy conditioned on instructions. This alignment jointly learns instruction-aligned latent skills and variable-length segmentation. We integrate the learned policy with a latent action world model to build $\textbf{WISH}$, a hierarchical $\textbf{W}$orld model with $\textbf{I}$nstruction-aligned latent $\textbf{S}$kills for $\textbf{H}$ierarchical generation of videos through instructions, skills, and latent actions. Experiments on human and robot manipulation datasets show that $\textbf{WISH}$ enables skill-controlled and language-conditioned generation, improves human-to-robot video transfer, and yields stronger downstream policies on held-out datasets. These results suggest that latent skills bridge language and detailed dynamics, enabling temporally extended, transferable control of world-model generation. 

---
# Zero-Shot Multi-Agent Graph Reinforcement Learning for Distributed Active Voltage Control 

**Authors**: Chijioke Eze, Antonello Monti  

**Link**: [PDF](https://arxiv.org/pdf/2612.16236)  

**Abstract**: Multi-agent reinforcement learning (MARL) has emerged as a promising approach to active voltage control in distribution networks, with controllable devices (e.g. photovoltaic inverters) treated as agents that keep voltages within limits. However, existing distributed policies are trained and evaluated on one network, so each new network needs its own simulator and training. A graph policy that observes only an agent's control zone could avoid this through zero-shot transfer, since it runs on any network. Yet running on a network does not mean controlling it. Through controlled experiments, we trace transfer failures not to the networks' structure but to quantities whose scale differs between them: the observations, the action range, and the loading relative to inverter capacity. To address these failures, we propose ZeMAG, an inductive graph policy that observes each zone relative to its own references and acts at its training action range. For transfers with excessive commands, which heavier loading can cause, we add a model-free self-calibrating action gain that scales commands down using online voltage feedback and improves every such transfer in our experiments. We evaluate ZeMAG on the 33-, 141-, and 322-bus networks, with 6 to 38 agents. It matches or exceeds state-of-the-art MARL methods on its training network and transfers zero-shot in all six directions. In both directions between the 141- and 322-bus networks, the transferred policy regulates voltage as well as or better than every baseline trained on the target network. 

---
# Residual Proposal Pursuit for Pre-Semantic Auditory Object Individuation of Music Mixtures 

**Authors**: Zhenghao Hua, Mengqi Zhang, Zhumin Chen, Pengjie Ren  

**Link**: [PDF](https://arxiv.org/pdf/2612.16224)  

**Abstract**: Music source separation is commonly formulated as conditioned extraction, where descriptions or aligned references specify what to be recovered. This paradigm is powerful, but leaves a fundamental problem: how should a scene be organized before any of its components is named or described? We study this as pre-semantic auditory object individuation, the formation of coherent sound-producing units in a mixture before semantic binding. We introduce TriP, a Tri-stage Perceive-Propose-Pick framework that realizes residual proposal pursuit. At each recursive iteration of TriP, Perceive encodes the current mixture residual as scene, Propose forms an overcomplete bank of candidate feature representations, Pick selects one dominant proposal by explanatory utility and then updates residual for next cycle. Finally, the model produces a variable-cardinality set of extracted auditory objects. This delayed-commitment design separates proposal recall from object commitment, and candidates are retained according to their marginal ability to explain unresolved structure. The resulting auditory objects combine decoded audio with object representations, enabling later semantic readout. Training procedure exploits decomposition-level supervision from multitrack data without semantic channel labels or inference-time target specification. Experiments on separation capability and unseen-composition extraction, demonstrate the accuracy and generalization ability of our approach under auditory object individuation. 

---
# LabFixer: A Policy-Agnostic Execution Framework for Reliable Embodied Manipulation in Biomedical Laboratories 

**Authors**: Zhaohui Du, Huanbo Jin, Jiaming Gu, Quan Lu, Xiwen Cao, Qingwu Zeng, Dongzhan Zhou, Minting Pan, Qi Wang, Sixiang Liu, Zhaoan Jia, Hongmei Fei, Ruru Liu, Zhe Liu, Zhe Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.16223)  

**Abstract**: Embodied AI aims to translate perception and task understanding into physical actions, yet biomedical laboratories pose particular challenges: transparent containers, reflective surfaces, and complex instruments complicate visual grounding and precise interaction. Consequently, even capable manipulation policies may fail to achieve intended physical outcomes when small localization or alignment errors cause missed grasps, misplaced objects, or unintended contact. To address this challenge, we introduce LabFixer, a training-free, policy-agnostic execution framework that grounds, monitors, and corrects physical actions generated by existing manipulation policies. Given task instructions and scene observations, vision-language models identify manipulation targets and construct verifiable RGB-D locators. A calibrated spatial offset then maps visual landmarks to actual manipulation points. During execution, a Monitor detects deviations at task-critical action boundaries. When necessary, a bounded Corrector temporarily takes control to realign the end effector, while a Completer verifies the resulting physical state before handing control back to the original policy. This design enables different manipulation policies to share a common execution mechanism without fine-tuning the base policies or training additional recovery strategies. Across 17 tasks on two scientific laboratory simulation platforms, Pipette and LabUtopia, LabFixer improves the average success rates of five manipulation policies by 29.43 and 15.11 percentage points, respectively. The median computation times of its RGB-D locator and Corrector are 4.74 ms and 2.34 ms, respectively. These results demonstrate the value of an independent physical execution layer for improving the reliability of embodied manipulation. 

---
# LTD3: Long-Tailed Dataset Distillation with Diverse Experts 

**Authors**: Junseok Kim, Chanyoung Ko, Jae Won Cho  

**Link**: [PDF](https://arxiv.org/pdf/2612.16219)  

**Abstract**: The task of dataset distillation (DD) compresses a large training set into a small synthetic set while retaining the essential information needed to train models. Most DD methods, however, are developed for balanced class distributions and struggle on long-tailed datasets. Recent long-tailed DD methods attempt to address this issue within a decoupled DD framework by using a single debiased teacher. However, a single teacher suffers from a head--tail distillation trade-off where improving tail-class supervision can weaken the information transferred from head classes. In this work, we propose Long-Tailed Dataset Distillation with Diverse Experts (LTD3), a long-tailed DD framework that uses multiple experts to provide complementary supervision for head, medium, and tail classes. Our multi-expert teacher shares its early layers and branches into specialized expert pathways at later depths. Distinct class-prior adjustments specialize the experts for different portions of the class distribution, while dedicated objectives encourage diversity in both their representations and predictions. During distillation, the feature statistics from the shared layers and all expert branches are matched, and the expert logits are aggregated to generate soft labels. Extensive experiments on long-tailed benchmarks show improvements over long-tailed DD baselines across a range of imbalance factors and synthetic-data budgets. At IF=10, our method improves top-1 accuracy over RLDD by 5.1\% on CIFAR-10-LT with IPC=10 and by 9.7\% on ImageNet-LT with IPC=20. 

---
# Uncertainty as an Underconstrained Axis in Lossy Compression 

**Authors**: Enzo Tartaglione  

**Link**: [PDF](https://arxiv.org/pdf/2612.16217)  

**Abstract**: Classical rate-distortion theory minimises expected distortion at a given coding rate but does not constrain the uncertainty of the reconstructed signal at the decoder. Predictive uncertainty U is here formalised as the conditional variance of the reconstruction given the source, and shown to be an underconstrained degree of freedom of RD-optimal compression with a measurable downstream effect: at matched rate and matched injected decoder-noise variance, moving a quarter of that variance from the background to the foreground costs up to 25 mIoU points on average in downstream segmentation while pixel-space U stays within 11%, with 89% of (image, quality) pairs showing a significantly negative within-image slope of mIoU on U. A closed-form Uncertainty-Rate-Distortion surface and a single-letter converse for additive-noise channels under a Gaussian assumption with linear regression are derived. A region-importance spatial-URD functional also converts the spatial-allocation finding into a within-image predictor that generalises across two segmentation architectures, three rates, two codecs, and a different segmentation foundation model on a different dataset. Cross-task and cross-modality probes (BLIP captioning, CLIP zero-shot, NYU depth, LibriSpeech speech recognition) show that the spatial-URD prediction transfers to captioning and to speech recognition, and is weak or absent for zero-shot CLIP and monocular depth. Code and data are available at this https URL. 

---
# FlyRouter: Measured Fly Motion Circuits as Routing Priors for Video Object Detection 

**Authors**: Abhineet Kumar Pandey, Ming-Ching Chang  

**Link**: [PDF](https://arxiv.org/pdf/2612.16211)  

**Abstract**: High-resolution video detectors spend most of their computation where nothing new happens, so deciding where to compute is itself a perception problem. The fly visual system faces an analogous pressure: it extracts behaviourally relevant motion with a small recurrent circuit whose wiring is known synapse by synapse. We ask whether this wiring is a useful prior beyond sparsity, recurrence and training, using a connectome-constrained model of the Drosophila motion pathway (734 free parameters) as a full-frame compound eye whose activity selects the tiles a detector processes at full resolution. We train 47 networks with one optic-flow recipe: eight seeds of the measured graph, 12 degree-preserving rewirings, 9 random graphs and 18 finer controls. Against the rewirings, the measured graph learns optic flow better (end-point error 5.24 vs. 5.36) and yields better frozen and fine-tuned routing features (+5.5, +5.2 AP) and full-frame routing on VisDrone-VID (+1.5 AUC over three router seeds, 95% CI 0.4-2.5), and its seed mean exceeds every rewired graph on all three routing measures. It also develops the most fly-like cells, and permuting spatial kernels keeps most of the gain whereas matching degree and reciprocity does not. The gain does not reach detection: detector-feature routers choose tiles better, a scratch-trained student matches the distilled one, and all learned routers lie within 0.3 AP, while budgeted tile routing keeps 95% of full-slicing AP at 45% of detector compute. Under the tested nulls and a shared training recipe, measured fly wiring is a representation-level prior, not a substitute for detector feedback. 

---
# Coordinated KV Cache Residency and Adaptive Prefix Eviction for Agentic LLM Serving 

**Authors**: Chaofan Ling, Xuebing Yu, Yingquan Wang, Entong Li, Shihao Zhang, Lina Lu, Rongzhao Zhang, Shiliang Fan, Cong Pan, Xianggen Cheng, Li Zeng  

**Link**: [PDF](https://arxiv.org/pdf/2612.16206)  

**Abstract**: Agentic LLM workloads send long multi-turn prompts with short outputs, so reusing the key-value (KV) cache of repeated prefixes is the main lever for reducing time-to-first-token (TTFT). Serving systems spread this cache over the accelerator memory of multiple data-parallel instances and a shared host-memory pool, yet use the aggregate capacity poorly: tiers keep duplicate copies, instances cannot see each other's caches, and eviction policies model prefix reuse only coarsely. We formulate multi-instance KV caching as maximizing reachable prefix reuse under a global memory budget. CoRE (Coordinated Residency Engine) manages each KV block as one globally shared logical object that every instance can reach, and reclaims duplicate copies first. APP (Adaptive Prefix Portfolio) evicts first the suffixes that context rewriting has made unusable, measures revisit gaps in interleaved requests rather than elapsed time alone, and switches online among three return-time models. On four agentic coding workloads served by vLLM with Mooncake, CoRE reduces mean TTFT by up to 38% with a host tier and 52% without one, and APP alone reduces it by up to 34%. In simulation, APP raises the contiguous-prefix hit rate by 6.4 points over LRU. 

---
# Understanding Business Values and Challenges to Design an Innovative Agentic AI Solution in FinTech Data Governance 

**Authors**: Rafsun Sheikh, Shah J Miah  

**Link**: [PDF](https://arxiv.org/pdf/2612.16198)  

**Abstract**: The shift from reactive Generative AI models to autonomous Agentic AI offers a fundamental change in Information Systems practice. This is also adopted in high-stakes Financial Risk Compliance operations that face significant sociotechnical and algorithmic vulnerabilities. Current FinTech workflows and isolated single-agent models struggle to handle the strong emergence and generative novelty in multi-agent ecosystems, leading to a notable attribution gap regarding legal liability and epistemic authority. Using an enhanced Design Science Research approach this study designs a new adaptive tri-agent agentic AI artefact featuring unique complexity-based routing model that stochastically switches internal capabilities between specialized agents, managed by a Multi-Agent Reinforcement Learning. Empirical results from automated evaluations and industry workshops show the artefact achieves a 96% reduction in computational inference costs compared to monolithic models (a result first reported in Sheikh & Miah, 2026). The study also addresses technostress by formalizing a deliberate redesign of the human-AI configuration through agent-specific Key Performance Indicators and Standard Operating Procedures. The artefact is TRIAG (Tri-Reinforced Infused Generative Agents); this paper extends it with complexity-based routing and derives design requirements, principles and features from it. 

---
# AutoMind-DCAD: Precise Geometric Question Answering on Engineering Drawings with DXF-Native Geometric Understanding 

**Authors**: Shuiqing Liu, Ying Jiang, Yang Yang, Yuming Li, Jicheng Zhao, Fei Wang, Shunyu Gou, Changwang Zhang, Hanling Yi, Chuang Dai  

**Link**: [PDF](https://arxiv.org/pdf/2612.16158)  

**Abstract**: Vision-language models struggle to recover precise geometry from rasterized engineering drawings. We introduce AutoMind-DCAD, which combines rendered drawings with their native Drawing Exchange Format (DXF) representations for geometric question answering. DXF entities are serialized into compact geo tokens using base-1000 numeric encoding. These tokens enter the backbone's input sequence, while a bidirectional GeoEncoder supplies geometric memory through zero-initialized gated cross-attention. An eight-stage curriculum progressively develops numerical decoding, entity retrieval, and cross-modal grounding. We also construct the DeepGeoCAD benchmark from 904 real drawings, with color-anchored geometric questions and programmatically computed answers. On its 290-question held-out geometric test set, AutoMind-DCAD achieves 82.1% accuracy, compared with 79.0% for a raw-DXF text baseline fine-tuned on the same backbone and data, and 67.2% for zero-shot Qwen3.8-Max. 

---
# Heads-Up Agentic Interactions: Opportunities and Challenges 

**Authors**: Shengdong Zhao, Hai-Ning Liang, Haiming Liu, Nuwan Janaka, Ian Oakley  

**Link**: [PDF](https://arxiv.org/pdf/2612.16150)  

**Abstract**: Large language models are moving from question-answering systems toward agents that plan, call tools, and execute tasks over extended periods. Building on recent work that decomposes human-AI collaboration into specification, process, and evaluation alignment, we describe three recurring human actions in delegated work: specifying a goal, monitoring progress, and evaluating output. We refer to this pattern as the Specify-Monitor-Evaluate (S-M-E) cycle. When users coordinate multiple concurrent agents, the cycle creates an intermittent rhythm of attention, with high involvement at the beginning and end of a task and lighter monitoring during autonomous execution. The interaction problem is therefore not only how to control an agent, but how to support repeated specification, monitoring, and evaluation without drawing users away from ongoing physical activity. We argue that optical see-through smart glasses are a promising platform for this problem because they combine persistent availability with situated presentation in the physical world. We identify three research challenges for heads-up agentic interaction: low-friction specification, glanceable but information-rich monitoring, and precise correction. 

---
# Adaptive Memory-Augmented Large Multimodal Model for Unified Video Segmentation and Understanding 

**Authors**: Jingfeng Gou, Zhengyuan Cao, Chengrui Lu, Jisheng Dang, Bimei Wang, Hong Peng, Jingwen Zhao, Bin Hu, Qi Tian, Tat-Seng Chua  

**Link**: [PDF](https://arxiv.org/pdf/2612.16148)  

**Abstract**: Multimodal large language models exhibit powerful open-ended reasoning for images and short videos. Yet for video segmentation and understanding, existing approaches mostly depend on instant observations or implicit temporal propagation within the backbone, failing to explicitly and efficiently leverage task-related historical visual cues. The limitation is aggravated under difficult conditions such as appearance shifts, occlusion, rapid motion and distracting objects. To mitigate this issue, we present an adaptive memory-augmented multimodal large model for video segmentation and understanding. We store previous observations in an object-centric memory bank and adopt a task-conditioned sparse retrieval scheme, which selectively fetches the most pertinent object-level historical features guided by current instructions and segmentation goals, eliminating costly dense attention over full history. Further, an adaptive gated fusion module dynamically adjusts the weight of retrieved historical information to filter out irrelevant content and prevent noise buildup. For better performance without hurting base-model robustness, we generalize query-driven temporal evidence usage for diverse tasks: object-centric memory retrieval for segmentation and adaptive visual resource allocation for video understanding. This plug-and-play memory component can be seamlessly embedded into general multimodal video systems. Comprehensive evaluations yield steady improvements over competitive baselines on various video segmentation and understanding benchmarks, with prominent boosts for hard cases suffering from occlusion, appearance variation and severe distractors. Our code is available at this https URL. 

---
# Film2World: Reconstructing Worlds from Edited Films through Semantic and Geometric Reasoning 

**Authors**: Yijiang Liu, Jie Fan, Takehiko Nagakura  

**Link**: [PDF](https://arxiv.org/pdf/2612.16144)  

**Abstract**: Film editing breaks continuous camera motion, visual overlap, and complete scene coverage, making conventional 3D reconstruction difficult. However, films do not skip information at random. Through shot selection, editing, and narrative, they deliberately organize limited observations, allowing viewers to understand space and events even without the full image. Reconstructing this space requires semantic interpretation alongside geometric inference.
We present Film2World, a framework in which semantic world modeling and geometric reconstruction guide each other to build a shared world of scene geometry, human motion, and cameras from films. A vision-language model (VLM) builds an initial programmable world through rendering and comparison, using per-shot camera trajectories and intrinsics from geometric reconstruction. Two complementary paths connect this world with image evidence. The object-based path uses shared object identities to select shots for incremental joint reconstruction and verify their alignment. The setting-based path binds structural directions in the images to the shared world, providing constraints on camera orientation. These geometric measurements restrict subsequent VLM refinement to unconstrained camera degrees of freedom, preserving measured intra-group camera relationships by construction. Aligned point clouds provide observed detail, while incremental video inpainting fills gaps and integrates the 3D points into the shared world. Evaluation against film observations and real filming locations demonstrates coherent recovery of geometry and spatial relationships. 

---
# Glial-MoE: Learnable expert maintenance for continual mixture-of-experts 

**Authors**: Haosen Wu, Chenghao Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.16137)  

**Abstract**: When a domain returns, can a controller preserve useful experts by changing how they are updated? We train controllers by trying alternative actions at copies of the same optimizer checkpoint on identical future examples. In a four-expert digit classifier, matching states to outcomes mainly helped a protection-and-reset controller avoid actions worse than ordinary updates. With Split and Merge available, changing who made later decisions reversed the average ranking of two first actions. A three-action controller beat tuned SGD by 0.89 percentage points at equal update count, then fell behind by 0.70 points when ordinary updates received comparable CPU time. In a pretrained sparse language model, we tried all nine ways to apply ordinary, half-sized or zero updates to the busiest final-block expert adapters during two intervening domains. Choosing the path that best retained the first domain on the scoring documents gained 0.000340 nats per token there, but worsened both incoming domains on average. Paths selected on separate documents showed no clear retention gain. When both incoming domains had to match or beat ordinary AdamW on the same stream, even hindsight selection prevented only 0.000008 nats per token of the old domain's measured loss increase on average. Measuring retention before a domain returns reveals both how much damage the available actions can prevent and what that protection costs new learning. 

---
# BRAVER: Animating RGB References into Reusable RGBA Videos 

**Authors**: Mingwei Li, Shuning Chang, Yi Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.16112)  

**Abstract**: Creating reusable RGBA animations from RGB references requires preserving the intended foreground and its transparency while separating it from the surrounding background. We introduce BRAVER, to our knowledge the first unified framework for text-conditioned RGBA generation, RGB-image-guided animation, and foreground extraction from RGB videos without input mattes. We propose region-aware alpha supervision that combines opaque-core gradient regularization with Fine-grained Alpha Detail Enhancement (FADE) to suppress opacity artifacts while preserving fine boundaries and graded translucency. A pretrained video prior is adapted to this RGBA representation through shared adaptation and task modulation. Background-diverse reference training pairs composited RGB inputs with their original RGBA targets, encouraging foreground preservation across varying backgrounds without a separate output-matting stage. We curate AlphaElements, with approximately 240K videos for reconstruction training and a 60K-pair video-text subset for conditional generation. Our VAE improves reconstruction PSNR over Wan-Alpha, and BRAVER leads the evaluated baselines on most text- and image-conditioned metrics. A direct alpha evaluation on 300 text prompts finds edge defects in 2.3% of its outputs, versus 20.3% for RGB generation followed by matting, and on 500 video cases it reduces alpha MAD by 66.9% and background leakage by 65.5% over the best baseline. 

---
# Unknown Sources, Known Ancestors: Benchmarking Hierarchical Open-Set Synthetic Image Source Attribution 

**Authors**: Meiling Li, Pietro Bongini, Kai Zeng, Zhenxing Qian, Xinpeng Zhang, Benedetta Tondi, Mauro Barni  

**Link**: [PDF](https://arxiv.org/pdf/2612.16110)  

**Abstract**: Passive synthetic image source attribution (SIA) seeks to identify the generating source from observable forensic evidence. However, source identity is hierarchical: an unseen generator instance may still belong to a known family and generation paradigm. Existing benchmarks primarily adopt fixed-granularity labels, limiting the evaluation of what remains attributable under source novelty. To address this gap, we introduce HieraSIA-Bench, comprising 1.828 million synthetic images from 183 generator instances across 54 families and 3 generation paradigms. Our hierarchical evaluation protocol distinguishes known instances (Known), unseen instances within known families (U-L3), and unseen families within known paradigms (U-L2). We systematically evaluate classifier-based and reference-based approaches under sample-only source access, assessing valid-ancestor identification, unknown-source rejection, full-path correctness, and cross-level prediction consistency. Experiments reveal that strong known-source identification does not guarantee reliable ancestor recovery: a classifier achieving 97.14\% family-level accuracy on Known queries attains only 39.98\% on U-L3. At a 95\% known-validation acceptance target, its full-path correctness reaches only 7.81\% on U-L3 and 11.22\% on U-L2. Moreover, independently inferred reference-based predictions can be hierarchically inconsistent even when derived from shared evidence. These findings demonstrate that hierarchical attribution reliability cannot be adequately characterized by isolated identification and rejection metrics. The HieraSIA-Bench dataset is available \href{this https URL}{here}. 

---
# Don't Waste Tokens: Relaxed Resampling Speculative Decoding (RRSD) for Autoregressive Image Generation 

**Authors**: Juhyung Ha, Yu Wang, Frangil M Ramirez, David J Crandall  

**Link**: [PDF](https://arxiv.org/pdf/2612.16102)  

**Abstract**: Speculative decoding accelerates autoregressive image generation by verifying several proposed tokens in a single forward pass. At the first rejection, standard speculative decoding commits a replacement and ends the pass because predictions for later positions were computed using the rejected token. We introduce Relaxed Resampling Speculative Decoding (RRSD), which uses visual token similarity to decide when verification can continue. RRSD draws replacement candidates from the target distribution and commits the first one sufficiently similar to the rejected token in the visual codebook. It then verifies later proposals using the predictions from the same pass, relaxing exact sampling from the target distribution. We evaluate RRSD with both self-speculative and draft-based decoding. On MS-COCO, self-speculative RRSD achieves speedups of 6.06$\times$ on LlamaGen-XL and 6.25$\times$ on Lumina-mGPT over standard autoregressive decoding. On LlamaGen-XL, all four image quality scores improve even though the target model assigns lower likelihood to the generated tokens. On Lumina-mGPT, prompt alignment and aesthetic quality remain comparable to autoregressive decoding, while preference scores decline. 

---
# Towards Membership Inference on the Pretraining Data of Diffusion Language Models 

**Authors**: Yuanhong Huang, Huili Wang, Yufeng Ma, Yi Luo, Tao Qi  

**Link**: [PDF](https://arxiv.org/pdf/2612.16080)  

**Abstract**: Diffusion language models (DLMs) generate text through iterative masked-token denoising and have emerged as a promising alternative to autoregressive language models (ARLMs). Like ARLMs, DLMs may memorize sensitive or copyrighted training data, creating an urgent need for practical auditing methods. However, to the best of our knowledge, no prior work has investigated pretraining membership inference for DLMs. To address this gap, we present DL-MIA, the first systematic framework for pretraining membership inference in DLMs. Our key insight is that DLM pretraining jointly shapes token preferences across sequence positions and denoising steps, yielding discriminative spatiotemporal membership signals. DL-MIA first selects salient tokens that capture distinctive, memorization-relevant content and then models the temporal evolution of their preferences relative to syntactically compatible alternatives. Moreover, we instantiate DL-MIA under both gray- and black-box settings by extracting observable positional and temporal signals for practical membership inference. Experiments across three DLMs and two datasets show that DL-MIA consistently achieves the highest AUC and reveals memorization behaviors unique to DLMs. Code, data and appendix are available at this https URL 

---
# ExFlow: Learning Executable Control Plans through Rollout-Grounded Training across Diverse World Models 

**Authors**: Jiaxiang Zhou, HaoRan Wang, Qiyuan Zhang, Xiao Liu, Yiqun Zhou, Fanqi Kong, Dehai Zhao, Ruoxiang Li, Ziming Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.16079)  

**Abstract**: Effective visual planning with limited candidate budgets requires both executable control plans and goal-conditioned proposals that lead to favorable outcomes. We present ExFlow, a two-stage rollout-grounded framework for frozen action-conditioned world models. Stage 1 learns compact executable plans through a trajectory recognizer and history-aware decoder, supervised by action reconstruction and recursive multi-step rollouts. With this interface fixed, Stage 2 trains a goal-conditioned Flow through complete candidate rollouts, combining soft best-of-$N$ optimization with Flow Matching and paired-teacher regularization. At inference, ExFlow generates candidates in parallel, evaluates their predicted consequences, and executes the lowest-cost plan with observation feedback. On PushT, interface grounding reduces held-out recursive trajectory and endpoint errors by 59.8% and 74.7%, respectively. With the grounded interface fixed, proposal grounding raises Reacher success from 90.0% to 98.8%, averaged equally over candidate budgets $N \in \{2, 4, 8, 16, 32\}$. Across five LeWM tasks, ExFlow achieves 98.37% macro-average success, outperforming all compared methods on every task. On four tasks, it delivers $61.8\times$ to $84.0\times$ speedups over LeWM+CEM in batch-amortized cumulative online inference time. Adaptations to DINO-WM and JEPA-WM further demonstrate strong control performance and substantially reduced inference costs across diverse world-model architectures. 

---
# Video-CER: Annotation-Free Grounded Video Understanding via Counterfactual Evidence Rewards 

**Authors**: Yeyao Tao, Liaoyaqi Wang, Elias Stengel-Eskin, Hong Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.16076)  

**Abstract**: Video question answering models often answer correctly without revealing where in the video the answer is supported, making predictions hard to verify. Temporal grounding tries to address this, but training it typically relies on temporal annotations that are expensive, noisy, and hard to scale. We propose Video-CER (Video understanding with Counterfactual Evidence Rewards), a reinforcement learning framework that learns grounding from question-answer labels alone. During Group Relative Policy Optimization (GRPO) training, the policy cites temporal segments alongside its answer, and a frozen evidence scorer evaluates them with two counterfactual rewards. The sufficiency reward favors segments that alone support the answer, and the necessity reward favors segments whose removal weakens support for the answer. Across grounded VideoQA, temporal grounding, and general VideoQA benchmarks, Video-CER improves localization without any temporal supervision: over the base model, grounded answer accuracy improves by 7.6 points on NExT-GQA and 7.2 points on ReXTime. 

---
# Hold with a Plate, Act with Two Digits: An Asymmetric Hand for Supported Dexterity 

**Authors**: Yirui Yuan, Chenxu Zhang, Wolin Liang, Zhanpeng Jin, Yang Gao  

**Link**: [PDF](https://arxiv.org/pdf/2612.16065)  

**Abstract**: Robot hand design has long been framed as a question of how many degrees of freedom a hand needs. We ask instead where the actuators should go. We identify supported dexterity: tasks in which one part of the hand holds an object steady while another part acts on it. Current hands are poorly matched to this regime. Across 59 audited hands (of 184 surveyed), five-finger designs with 6 to 22 actuators assign 50-60% of them to the middle, ring, and little fingers; yet across six human hand datasets these are the fingers whose motion is most compressible ($R^2 \approx 0.85$ under a single shared command), whereas thumb and index motion is nearly independent. We hypothesize that, at a fixed actuator budget, concentrating independent actuation in the thumb and index finger and replacing these three fingers with an actively posed wide support preserves supported dexterity. We instantiate this hypothesis in HASP (Hold-and-Act with a Support Plate), an 11-actuator hand with a 4+4+3 allocation whose geometry is searched for thumb-index dexterity and support-based holding, report first simulation results (7 of 10 teleoperated hold-and-pull trials, against 3 and 1 for two baselines), and specify tests that could falsify it, including a predicted failure boundary at tools that require an independent middle finger. 

---
# A Four-Layer Neurosymbolic Hyperontology Architecture for Local Retrieval-Augmented Generation: Integrating Syntactic n-Grams, Soft Cosine Similarity, Meaning-Text Lexical Functions, and Arithmetic Congruence Indexing 

**Authors**: Christian Efraín Maldonado-Sifuentes, Olga Kolesnikova, Grigori Sidorov, Alexander Gelbukh, Ildar Batyrshin  

**Link**: [PDF](https://arxiv.org/pdf/2612.16054)  

**Abstract**: Retrieval-Augmented Generation (RAG) with local language models faces a structural trade-off: flat lexical chunking preserves surface wording on single-document lookup but loses n-ary clinical co-occurrence and cross-study synthesis, whereas pairwise knowledge graphs fragment multi-argument mechanisms and conflate opposite polarities. We present a Four-Layer Neurosymbolic Hyperontology Architecture (auto-hyperontology v0.5.0) governed by a formal Orthogonality Invariant partitioning four symbolic representational tiers (not neural network layers): (i) Layer 1, dependency-based syntactic n-grams (sn-grams) serialized via bifurcated bracket-and-comma metalanguage and scored with a Positive Semi-Definite (PSD) Soft Cosine Measure; (ii) Layer 2, canonicalization via 65 Simple Standard Meaning-Text Theory (MTT) Lexical Functions (LFs) with bilingual support-verb promotion, polarity tagging, and symbolic-domain bypass; (iii) Layer 3, attributed n-ary hyperedges with polarity-preserving canonical merging; and (iv) Layer 4, lossless Chinese Remainder Theorem (CRT) congruence keys over coprime moduli (997, 97, 31, 13), prime-jump traversal, normalized scoring R_lambda, and token-budgeted attribute pruning. We evaluate on PubMedQA across two teacher compilers (qwen38flash and medgemma2:26b) and run a five-system ablation across standard PubMedQA, multi-hop synthesis, and adversarial refusal using independent model families (Teacher: medgemma2:26b, Student: intuyt:macro, Blind Judge: qwen3:30b-a3b). On standard PubMedQA, the full four-layer model achieves ~94% Faithfulness, ~96% Correctness, and 100% Decision Accuracy, outperforming BM25 (~82%/82%/83%) and v0.4.0 (~76%/77%/100%) while collapsing 95% bootstrap CIs from +/-25% to +/-3%, reaching 91.7% multi-hop correctness (+10.0 pts over BM25) and Pareto-dominating v0.4.0 and the cosine-only (S=I) ablation at ~96% composite quality. 

---
# GUIDE: Error-Guided Masking for Diffusion Refinement of Autoregressive Drafts 

**Authors**: Vedanth Ramanathan, Shiva Soundappan, Shyamak Singh  

**Link**: [PDF](https://arxiv.org/pdf/2612.16051)  

**Abstract**: A mistake early in a language model's worked math solution can carry through to the final answer. Speculative Refinement (SpecRef), our state-of-the-art baseline, hides parts of the draft so a diffusion model can fill them in and repair the solution. It edits every draft and hides most of each one, which gives the editor room to make repairs and puts correct answers at risk. This raises two questions: which tokens should the editor rewrite, and which drafts should it edit at all? On development drafts, giving the editor room to revise steps that depended on the first error led to more repairs. We introduce GUIDE, which keeps the same drafter and editor and uses a language model judge to answer both questions. GUIDE leaves a draft unchanged when the judge finds no usable wrong line, and otherwise rewrites from that line to the end. On all 1,319 GSM8K test problems, GUIDE reached 62.3% accuracy versus 55.0% for SpecRef and 51.6% for entropy at the same token count on each draft. GUIDE broke 26 correct drafts versus 112 for SpecRef. Learned line routers and a draft gate also reduced breaks relative to SpecRef without calling the judge at inference. On code, we test how selective masking affects programs that already pass their tests. 

---
# How to Train Your Recommender: Ensuring Long-term Fairness 

**Authors**: Tahsin Alamgir Kheya, Thommen George Karimpanal, Mohamed Reda Bouadjenek, Sunil Aryal  

**Link**: [PDF](https://arxiv.org/pdf/2612.16045)  

**Abstract**: Recommendation systems shape our online experience by filtering vast item spaces based on our preferences. However, these systems can inadvertently manifest societal biases, especially as user item interactions evolve over time, e.g., as users repeatedly engage with biased recommendations or as exposure patterns shift due to feedback loops. While most research on fair recommendation systems relies on static fairness solutions such as regularization or re-ranking, fairness in recommendations is inherently dynamic. Indeed, as interactions unfold, bias can accumulate and diverge within the training data, which the model may internalize, ultimately leading to recommendations that compound unfairness. Existing temporal fairness methods tend to address either consumer-side or provider-side fairness in the recommendations. Additionally, they can overlook bias in certain item categories, making their fairness schemes too shallow. In this work, we introduce a temporal, category-aware fairness constraint designed to mitigate bias as it emerges and evolves throughout the recommendation trajectory. Our method integrates fairness objectives into reinforcement-learning-based recommenders, enabling explicit long-term control over exposure patterns across both sensitive user groups and item categories. We evaluate our approach across multiple datasets, including ML100K, ML1M, and a curated genre-enhanced LastFM1K dataset, and across several recommendation models. Our results show that the proposed method effectively reduces stereotypical biases while maintaining high recommendation quality. 

---
# STextGrad: Stable TextGrad for Open-Ended Generation via Textual Gradient Magnitudes and Batch Gradient Accumulation 

**Authors**: Bo Yang, Christopher Malon, Bing Bai, Konosuke Temmei, Masahiro Kubo, Martin Renqiang Min  

**Link**: [PDF](https://arxiv.org/pdf/2612.16044)  

**Abstract**: TextGrad casts prompt optimization as a textual analogue of stochastic gradient descent, and reports strong results under mini-batch optimization on tasks such as question answering and code generation. However, when TextGrad is applied to open-ended text generation with small batch sizes, we observe unstable optimization dynamics, particularly witnessed by the prompt length. A larger batch size may mitigate this instability, but may fail to accumulate the gradient feedback across the many examples for optimal reward. To address these issues, we propose Stable TextGrad (STextGrad), which leverages gradient magnitudes and batch gradient accumulation to prioritize the most significant textual feedback during optimization. On medical text simplification (Med-EASi) and clinical text summarization (MIMIC-CXR and MIMIC-III) with batch size 100, STextGrad outperforms vanilla TextGrad and competitive prompt optimization baselines on various metrics including SARI, F1CheXbert, and F1RadGraph, respectively. 

---
# CreSTAL: An In Silico Reinforcement Learning Environment for Targeted Materials Editing 

**Authors**: Jordan Madison, Amandeep Gupta, Piyush Jha, Vijay Ganesh  

**Link**: [PDF](https://arxiv.org/pdf/2612.16035)  

**Abstract**: We present CreSTAL, an in silico reinforcement learning environment for training language models to edit crystalline materials toward desired properties, together with an open dataset of 2.61 million computed edit evaluations. The environment connects structured proposals to composition checks, learned-force relaxation, and property prediction, recording the outcomes used to construct scalar rewards. We study supervised fine-tuning followed by single-edit RL for four open language models, evaluating successive editing on 1,000 held-out materials with a $1.4 \pm 0.05$ eV band-gap target. Qwen3-4B improves from 111 to 148 target hits, while other models show smaller gains or declines. Two Qwen reward variants reach 156 and 157 hits, compared with 143 for CDVAE latent-space optimization. The released resource contains raw and curated candidate views, starting structures, historical demonstrations, and training-ready conversations. Together, CreSTAL and its dataset provide infrastructure for studying property-directed materials-editing policies and their rewards. 

---
# The Answer Lies Within: Inferring Hidden Physics from a World Model's Own Jacobian 

**Authors**: Chenxu Zhang, Yirui Yuan, Chenyang Zheng, Wolin Liang, Chen Li, Zhanpeng Jin, Yang Gao  

**Link**: [PDF](https://arxiv.org/pdf/2612.16033)  

**Abstract**: Latent world models plan by predicting action outcomes, but in a new environment, physical properties such as mass and friction cannot be read from images, and predictions degrade. Existing adaptation methods can raise planning success without reliably using evidence from the current environment. We ask what a world model lacks. Analyzing trained models, we find that it lacks conditions, not laws: adjusting only the environment condition of a frozen predictor is comparable to retraining it and recovers the error reduction obtained with the true physical parameters, and the model's own local response to the condition indicates how to correct it. JaCA uses the model's Jacobian with respect to an environment latent to turn each prediction residual into a linear constraint, aggregates the constraints into a closed-form Gaussian estimate, and conditions the full nonlinear predictor on it. Training through this inference shapes the model's sensitivities for identification, without a separate context encoder or physical labels. The resulting adaptation is order-invariant and improves as evidence accumulates. Across Reacher, Two-Puck, PushT, and PointMaze, JaCA reaches mean planning success of 58.2% and 60.5% with two and four interactions, exceeding the strongest baseline by 7.9 and 9.6 points, respectively. With four interactions on Reacher, it recovers 96.6% of the prediction gain available with known physics. 

---
# Edge-Expert VLA: Efficient Multi-View Integration for Vision-Language-Action Models 

**Authors**: Sohyun An, Jieyu Lin, Anxhelo Diko, Ziyun Li, Vikas Natesh, Gianmarco Ottavi, Ennio Salemi, Cho-Jui Hsieh, Yuchen Cui, Chiao Liu, Barbara De Salvo, Stefano Ambrogio  

**Link**: [PDF](https://arxiv.org/pdf/2612.15996)  

**Abstract**: Vision-Language-Action (VLA) models benefit from complementary camera views that mitigate occlusions and limited visibility in robotic manipulation. However, conventional multi-view processing increases visual encoding costs and introduces numerous visual tokens into the large Vision-Language Model (VLM), substantially increasing computation during training and inference. We propose \textbf{Edge-Expert VLA (EE-VLA)}, an efficient and scalable framework that preserves the host VLA's original vision--language pathway while assigning lightweight visual experts to additional cameras. Each expert extracts a single compact token that directly conditions action generation, reducing visual encoding and action-side costs while bypassing the large VLM. These decoupled experts can operate in parallel with the host VLA's vision--language processing or be deployed near their respective cameras to further reduce central computational load. Across three manipulation benchmarks using GR00T N1.7 and $\pi_{0.5}$ models, EE-VLA achieves comparable or improved performance over conventional full multi-view processing. On RoboCasa-GR1-Tabletop-Tasks, five-camera EE-VLA achieves 66.3\% success rate with GR00T N1.7, compared with 66.1\% for conventional processing and 51.2\% for the single-camera baseline. With $\pi_{0.5}$, EE-VLA achieves 59.2\% versus 45.2\% for conventional processing. Scaling from one to five cameras increases inference FLOPs by only 25.0\% with EE-VLA, compared with 214.5\% conventionally, while also reducing training costs and inference latency. Further analyses reveal how complementary viewpoints improve robustness to camera disruptions and policy learning efficiency, and characterize the contribution of individual views to action prediction. Overall, EE-VLA provides a scalable approach to leveraging multi-view perception in VLA models with substantially reduced computational overhead. 

---
# When Logits Lie: Attacking and Defending Federated LLM Distillation 

**Authors**: Sahar Ghoflsaz Ghinani, Elaheh Sadredini  

**Link**: [PDF](https://arxiv.org/pdf/2612.15974)  

**Abstract**: Federated distillation (FD) enables language models to collaborate by transferring knowledge without exchanging model parameters or private data. This supports heterogeneous federated learning while reducing communication overhead. However, this approach introduces a new attack surface: malicious clients can manipulate the logits they send to the server to promote an attacker-targeted token prediction. These poisoned submissions can remain statistically similar to benign submissions while altering the transferred knowledge, limiting the effectiveness of aggregation rules that rely on outlier detection.
In this paper, we introduce TrustDistill-Attack, a client-side logit poisoning attack that promotes attacker-targeted predictions while maintaining statistical similarity to benign submissions. To counter this threat, we propose TrustDistill-Guard, a two-stage server-side defense that combines lightweight statistical screening with an LLM-based semantic consistency check to detect poisoned submissions that evade numerical outlier detection. The defense supports heterogeneous client models without accessing their private data or model parameters. We evaluate TrustDistill-Attack and TrustDistill-Guard in a heterogeneous FedMKT setting with a LLaMA-2-7B model on the server and several small language models (SLMs) on the client side. Our experiments show that TrustDistill-Attack evades cosine-based screening while maintaining model accuracy close to the attack-free baseline. Under attack, TrustDistill-Guard achieves higher final accuracy than cosine-only screening while reducing final training loss toward the attack-free baseline, highlighting the benefit of incorporating semantic consistency 

---
# Surrogate Choice Shapes Black-Box Optimization Benchmarking Conclusions: An Industrial Case Study 

**Authors**: Huanran Li, Zeinab Sadeghipour, Majid Laali, Sait Cakmak, Elizabeth Santorella, Maximilian Balandat, Houssam Nassif  

**Link**: [PDF](https://arxiv.org/pdf/2612.15966)  

**Abstract**: Surrogate-based benchmarking replaces expensive function evaluations in black-box optimization (BBO) with a cheap regression model fit to logged data. But conclusions drawn on the surrogate are useful only if they transfer to the objective it replaces. Using 585 datasets from industrial Ads-ranking tuning campaigns, we fit nine surrogate models and compare Bayesian Optimization (BO) against Random Search (RS) on the induced objectives, treating the well-documented BO advantage under direct evaluation as a diagnostic anchor for surrogate reliability. Predictive and ranking fidelity prove dissociable: tree-based surrogates generalize best under cross-validation, yet recover the anchor ordering less reliably than linear surrogates, whose smooth landscapes match the assumptions of BO's internal Gaussian Process (GP). Cross-validated accuracy is therefore not sufficient to certify a surrogate benchmark, and with fewer than 30 samples no surrogate class we evaluate recovers the anchor consistently. Code and data are available at this https URL. 

---
# BOING: Optimizing Bayesian Optimization with Information Geometry 

**Authors**: Saksham Kiroriwal, Julius Pfrommer, Jürgen Beyerer  

**Link**: [PDF](https://arxiv.org/pdf/2612.15950)  

**Abstract**: As the dimensionality of Bayesian Optimization (BO) increases, maximizing the Acquisition Function (AF) becomes the dominant computational bottleneck, even outweighing the cost of updating the model with new evidence. Previous methods rely on iterative numerical optimization, such as gradient-based ADAM, L-BFGS, or trust-region optimization. We introduce BOING, a single-step AF optimizer that exploits the information geometry of the statistical manifold on which the AF is defined. It performs optimization on the manifold (2-dimensional for Gaussian Processes) instead of the high-dimensional input space. BOING achieves competitive or superior BO performance on a wide range of benchmark examples and acquisition functions. We report better AF optimization and multifold computation speedups compared to L-BFGS for high-dimensional BO while using similar GPU memory as other iterative methods like L-BFGS or Adam. 

---
# Recurrent Vision in Parallel: Spectral Convolutional State Space Models 

**Authors**: Drew Linsley, Grégoire Dhimoïla, Alekh Karkada Ashok, Brian Kim, Thomas Serre  

**Link**: [PDF](https://arxiv.org/pdf/2612.15938)  

**Abstract**: Brains and deep neural networks share the goal of building rich and robust visual representations but pursue it through different means. Cortical circuits route sensory signals through re-entrant feedback, refining their representations iteratively over time. Deep neural networks (DNNs), by contrast, refine theirs across layers of distinct parameters, in a single feedforward pass. This distinction becomes especially pronounced for high-dimensional signals like video, where capturing rich spatiotemporal structure either demands many sequential refinement steps or a rapid growth in model size to encode it all at once. Brains take the first route via recurrence, but its sequential nature does not translate easily to GPUs. Here, we close this gap with a parallelizable state space model (SSM) formulation that lifts convolutional recurrence into the spectral domain, where composing convolutions reduces to pointwise multiplication and yields linear-time scaling. We instantiate this idea as spectral convolutional state space models (sCSSMs): a drop-in primitive that composes with other SSM circuits including Mamba and Gated Delta Networks. A single sCSSM layer approaches published human accuracy on visual reasoning challenges where transformers fail, and parallels the time-accuracy tradeoff that humans display on these tasks. Replacing self-attention with sCSSMs on ImageNet-1K and as a LoRA adapter on a video generation model beats Standard and Transformer baselines with fewer parameters on VideoPhy-2. 

---
# LoopBit: Low-Bit Looped LLMs Whose Loops Learn to Refine 

**Authors**: Guanxiong Luo, Qianjun Zheng, Tianchi Yu, Junqing Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.15928)  

**Abstract**: Below two bits per weight, distilled language models keep most of their knowledge but lose long-chain reasoning: a $1.30$ GB ternary Qwen3.5-4B retains $86\%$ of the bf16 core score but only $29\%$ of its AIME score. Looping layers adds computation without adding bits, yet strong looped models are pretrained as loops from scratch. We present LoopBit, which converts a dense checkpoint into a low-bit looped model by distillation, with no looped pretraining. Every pass reuses one shared ternary core, and each refinement pass adds its own 16-bit low-rank correction, initialized from the quantization error the previous pass leaves, so the loop learns to refine rather than repeat. Because all pass-specific parameters are 16-bit, reinforcement learning can then train the loop alone, leaving the ternary core, the one-pass model and the file size unchanged; we train it on rollouts decoded with LoopCD, which extrapolates the change a loop makes to the hidden state at no extra compute. On Qwen3.5-4B, the $1.42$ GB LoopBit model ($5.9\times$ smaller than bf16) beats a $1.30$ GB unlooped ternary model trained on the same data by $1.9$ points on the thinking-mode core average and $3.8$ on AIME. Loop-only RL with LoopCD decoding then raises every benchmark average (core $+2.1$, AIME 2025/26 $+6.5$, agentic & reasoning $+7.0$, non-thinking core $+3.1$) with no significant loss on any benchmark, and widens the looped model's lead over its own single pass, which RL leaves unchanged, from $3.4$ to $4.8$ core and from $7.1$ to $11.5$ AIME points. 

---
# Accelerating QSAR Modeling with Human-AI Collaboration: A Case Study from a Computational Blind Challenge 

**Authors**: Thibaud Southiratn, Philippe Schwaller, Samuel Genheden  

**Link**: [PDF](https://arxiv.org/pdf/2612.15914)  

**Abstract**: Large language models (LLMs) enable agents that can accelerate research in formally verifiable domains, but their utility in empirical or noisy settings such as drug discovery remains less well characterized. We examine this question through our participation in the activity track of the OpenADMET Pregnane X Receptor (PXR) Blind Challenge, which required predicting PXR induction potency ($pEC_{50}$) from given molecular structures. Over an approximately 12-day campaign, our approach coupled an LLM-powered agent with human strategic guidance. Our submission ranked 13th among 100 evaluated entries and was placed in Tier 1, the highest-performing statistical group, with a reported MAE of $0.4221 \pm 0.0285$ on the 260-compound AS2 set, whose structures were visible but labels remained hidden through submission. In this work, we study the discovery process by illustrating our modeling strategy, highlighting our lessons learned during the challenge and providing post-competition analysis of human-agent interactions. The human authors framed the problem, seeded and prioritized modeling hypotheses, revised evaluation policies, and authorized the final submission, while the agent implemented, orchestrated, and debugged experiments. This case study demonstrates the potential of mixed-initiative human-agent workflows to produce competitive solutions in scientific machine learning while retaining human oversight. 

---
# Self-Supervised Camera-Controllable World Models with Latent Transform Attention 

**Authors**: Youngjoon Jeong, Hyunwoo Ryu, Jinwoo Kim, Thomas W. Mitchel, Floor Eijkelboom, Gihoon Kim, Takeru Miyato, Vincent Sitzmann, Taesup Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.15909)  

**Abstract**: Latent actions learned from unlabeled video are a promising alternative to action labels for training controllable video world models. However, a latent action only relates a pair of views, so a set of latent actions can be locally sound yet globally unsound: each is valid for its own pair of views, but together they may not correspond to any globally consistent whole. Recent methods address this by regularizing latent actions to be compositional, but such regularization is often too strict and does not necessarily make the model exploit this structure. We instead let compositionality emerge from the way the model uses latent actions. To this end, we introduce Latent Transform Attention (LTA), which represents latent actions as orthogonal matrices and uses them inside attention as relative transformations between views. In this way, reconstruction itself depends on compositions of latent actions, which encourages compositionality without explicit regularization. We learn compositional, order-dependent actions through novel view synthesis with only a reconstruction loss and transfer them to a pretrained video diffusion model to train the camera-controllable video world model. Across novel view synthesis and video world models, LTA controls camera motion more accurately than prior latent action models, with larger gains for more views and longer videos than seen in training. It is also competitive with conditioning on estimated SE(3) camera poses, suggesting that an explicit SE(3) parameterization may not be required. 

---
# LASER: Layered Assessment of Supply-Chain Exposure and Recovery for Critical Energy Systems 

**Authors**: S M Zia Ur Rashid, Suman Rath, Vivek Kumar Singh  

**Link**: [PDF](https://arxiv.org/pdf/2612.15905)  

**Abstract**: Critical energy systems increasingly operate as Industrial Internet of Things (IIoT) systems whose supply chains span field devices, operational-technology platforms, control-center applications, and cloud artificial intelligence (AI) services. Deciding which part of that stack to review first is a prioritization problem that existing governance, threat-modeling, and risk-quantification instruments address only in part, since they score vulnerabilities rather than assets, presuppose AI, or require probability and loss estimates that early screening cannot yet support. This paper proposes and illustrates LASER (Layered Assessment of Supply-chain Exposure and Recovery), an asset-level screening protocol that assigns each asset to one of five IIoT-to-cloud layers and scores it on five risk dimensions and one resilience dimension against constructed-scale anchors recorded with their evidence class. The inherent-exposure tier, a weighted geometric aggregate, governs assurance attention; recovery posture is reported on a separate axis that cannot lower that tier; and a non-compensatory override forces review whenever a level-5 impact, autonomy, or propagation score would otherwise be averaged away. Autonomy is defined by the decision authority a compromise could exercise rather than by the presence of AI, placing conventional automation and AI-enabled systems on one scale. We examine the protocol on a five-layer case study, outcome-aware retrospectives of the SolarWinds, Triton, and Pipedream scenarios, and a full input-space enumeration, across which the exposure and recovery-adjusted bands differ for 27.8% of enumerated profiles. LASER forms assurance-review cohorts and escalation cases rather than estimating compromise probability or loss, and assessor agreement and operational usefulness remain to be established. 

---
# Compute buys capacity, not honesty: the time and requirements for raising alignment 

**Authors**: Janelle Knox-Hayes  

**Link**: [PDF](https://arxiv.org/pdf/2612.15899)  

**Abstract**: Training compute is the quantity by which frontier AI systems are now governed, and the quantity by which capability is forecast. Using the MASK honesty benchmark and Epoch AI's compute archive, I construct an effective-capability index fitted to seventeen large language models. I show that capability and alignment part company as models scale. Accuracy, as a measure of capability, rises reliably with compute; the share of responses that are honest, as a measure of alignment, does not move. What shifts is the composition of dishonesty: evasion falls by 25.4 percentage points, lying rises by 26.2, and honesty falls by 0.8 (~sampling noise). The index gains 12.4 points against accuracy's 58. Because the benchmark only scores one of at least five axes of honesty, every measured value is at best an upper bound. A flat honesty curve is not convergence but the instrument showing the changing composition of what is counted as honest. Two models at an identical compute figure differ by nine points on the index, three-quarters of what the whole fitted range delivers, so compute does not fix the property. Where regulation exists, compute is the governed axis. Four jurisdictions now set thresholds by training compute, the EU AI Act at 10^25 floating-point operations and California, New York and Illinois at 10^26 integer or floating-point operations, and none requires disclosure of a model's actual compute. Above 10^26 the thirty-two models MASK scored hold one row, a third-party estimate rather than a laboratory disclosure, and no closed-weight developer publishes a post-training figure, so the regulated frontier cannot be fitted at all. What is governed is a magnitude. Where governance is actually needed is in building alignment, which is the direction of a faculty of models, rather than the size of their capability, and it is a facet that cannot be bought with compute. 

---
# Beyond Speedups: Capability, Correctness, and Coverage in Agentic Kernel Generation 

**Authors**: Ankita Nayak, Burak Bartan, Taras Sereda, Natalie Serrino  

**Link**: [PDF](https://arxiv.org/pdf/2612.15895)  

**Abstract**: Large language model (LLM) agents can now generate high-performance kernels for GPUs and other accelerators, reporting ever-larger speedups over reference baselines. We argue that these speedups are an unreliable measure of progress. Baseline performance varies widely, so a speedup conveys little without knowing how strong the baseline is. Furthermore, a fast kernel may be quietly wrong, or fast only on the specific shape it was tuned for. Drawing on our experience building agentic kernel generation systems and, crucially, deploying their kernels into production inference on real hardware, we reframe agentic kernel generation around three first-class objectives that speedup alone cannot capture. Capability measures a kernel by its fraction of speed-of-light on the target hardware rather than its speedup over a baseline, correctness holds it to the intended production contract beyond the tested tolerance and input range, and coverage demands performance across shapes rather than a single tuned configuration. We describe Auto-KForge, our agentic kernel generation system, and use real failure cases from it to show methods that address each objective and the improvements they yield. We close with a call to build these objectives into generation systems and benchmarks that surface them alongside speedups. 

---
# Screening and Monitoring AI Agents in a Permissionless Market: Evidence from Two Snapshots of ERC-8004 on 13 Blockchains 

**Authors**: Rischan Mafrur, Muhammad Syafrudin, Ganjar Alfian  

**Link**: [PDF](https://arxiv.org/pdf/2612.15892)  

**Abstract**: ERC-8004 lets anyone register an AI agent on a public blockchain and publish a profile that advertises its services. The registry records what a seller claims. It does not record whether the service works. We study this permissionless market with two snapshots of the full registry on 13 blockchains, taken six days apart in August 2026. Of 32,602 listings that claim an agent protocol, 20.4% expose an endpoint that responds and 18.4% respond like an agent. We show that delivery is a property of the seller. We link listings into 819 seller groups through shared owners, profile links, profile templates and hosts. The ten largest groups hold 94% of claims, and 95% of claims share the majority outcome of their group. Machine-learning screens that look almost perfect when the same sellers appear in training and test data (PR-AUC 0.998) fall to 0.518 on unseen sellers. A screen built at the seller level ranks sellers well (PR-AUC 0.738 against a base rate of 0.300). Protocol declarations, profile storage and registration history carry this signal. Reputation and payment fields add nothing once these are known. The screen fails on the two largest sellers. They hold 70% of claims and deliver almost nothing, yet both receive high scores. Among profiles that passed validation in the first snapshot, 13.9% fail six days later behind an unchanged on-chain link. A learned monitor that appears to find almost twice as many failures as a simple rule loses its advantage once whole sellers are held out. We discuss what these results mean for screening, reputation and protocol design in markets for AI agents. 

---
# ChemWind-GNN: A Physics-Informed Graph Neural Network for Joint PM2.5 and O3 Forecasting 

**Authors**: Douaa Elagrari, Zineb Bouaziz, Seif Eddine Bouziane  

**Link**: [PDF](https://arxiv.org/pdf/2612.15849)  

**Abstract**: Accurate short-term forecasting of particulate matter (PM2.5) and ground-level ozone (O3) is essential for effective air-quality management, yet PM2.5-O3 dynamics are governed by tightly coupled transport and photochemical processes that most forecasting models leave implicit and unverified. We propose ChemWind-GNN, a physics-guided, chemistry-aware graph neural network (GNN) for joint PM2.5 and O3 forecasting that makes these mechanisms explicit and testable. The framework combines a dynamic wind-directed graph for atmospheric transport, a cross-species attention operator for PM2.5-O3 coupling, and a physics-informed objective enforcing consistency with atmospheric dynamics. Crucially, we introduce a counterfactual intervention framework that perturbs wind transport and cross-species coupling in the trained model to establish, rather than assume, causal reliance on these mechanisms. Across two geographically distinct regions of the KnowAir-V2 dataset, ChemWind-GNN achieves competitive forecasting and event-detection accuracy, with the interventions providing direct, quantitative evidence that this reliance is causal, not merely correlational. 

---
# Instance-Dependent Conformal Prediction with Temporal Adaptation for Time-Series Forecasting 

**Authors**: Gilad Aviv, Yoli Shavit, Jacob Goldberger  

**Link**: [PDF](https://arxiv.org/pdf/2612.15806)  

**Abstract**: Time-series forecasting requires reliable uncertainty estimates for risk-aware decision making. Although conformal prediction provides model-agnostic prediction intervals with finite-sample, distribution-free coverage guarantees under exchangeability, applying it to time-series data is challenging because temporal dependence and nonstationarity generally violate exchangeability. Existing conformal approaches for time series primarily adapt calibration to temporal distribution changes, while the resulting intervals may not adequately reflect the difficulty of individual forecast instances. We propose a conformal framework that combines two complementary forms of adaptation: instance-dependent adaptation, obtained by normalizing residuals using model-predicted uncertainty, and temporal adaptation, obtained through a continuously updated conformal calibration window. We instantiate the framework using probabilistic forecasting models whose predictive variance provides an input-dependent uncertainty estimate. Experiments on standard multivariate time-series benchmarks show that the proposed approach maintains empirical coverage close to the target level while reducing average prediction-interval width by approximately 30% relative to the CQR baseline. Our code is available at this https URL 

---
# Portable Units of Knowledge for Framework-Free Scientific Agent Systems 

**Authors**: Shray Mathur, Esther H. R. Tsai, Kevin G. Yager  

**Link**: [PDF](https://arxiv.org/pdf/2612.15769)  

**Abstract**: Building scientific multi-agent systems has traditionally required two kinds of effort: developing the underlying scientific and technical capabilities (tools, workflow knowledge, procedures) and hand-engineering the orchestration logic to coordinate agents around them. We argue the second is no longer necessary. Modern coding agents remove the need for a hand-built, domain-specific orchestration layer by providing planning, tool selection, error recovery, and session management natively. However, they do not supply the domain-specific knowledge, both the scientific context and the task-specific capabilities a problem requires. We present Portable Units of Knowledge (PUKs) to bridge this gap: a framework-agnostic, directly invocable packaging of the knowledge an agent needs to carry out a scientific task. We argue that building PUKs, rather than the orchestration around them, is where development effort should now be focused and demonstrate this in two parts. First, we extract PUKs from four existing multi-agent scientific systems (three in atomistic simulation, one in autonomous synchrotron-beamline operation) and expose them directly to a single coding agent; without the original orchestration, reproduced experiments match the originals. Second, we investigate how much human supervision is needed to construct PUKs from scratch. Using a molecular-dynamics study as a test case, we have a coding agent build PUKs under progressively less supervision and use them to reproduce a target simulation. We report the tradeoffs between human effort, fidelity of constructed PUKs to the reference procedure, and quality of the reproduced results. More broadly, our results suggest that coding agents can help capture scientific knowledge from existing research materials with limited human supervision, and that packaging this knowledge as PUKs enables its reuse across different agent systems. 

---
# Clustering Analysis for Error Detection in Named Entity Recognition Datasets 

**Authors**: Matthew Flynn, Timothy Obiso, Sam Newman, Constantine Lignos  

**Link**: [PDF](https://arxiv.org/pdf/2612.15763)  

**Abstract**: This paper introduces a method for the automatic detection of annotation errors and corrections in named entity recognition datasets using a novel two-stage dimension reduction of dense sentence embeddings. We first find the top-$n$ principal components of an embedding and then use UMAP for second-stage, non-linear dimension reduction and clustering using different distance metrics. We analyze these entity-type clusters using silhouette scores to flag outlier mentions for correction. Using the corrections in the CoNLL# dataset as a benchmark, all of the top-five outliers needed correction, as did seven of the top-10. This approach also identified 32 of the top-50 outlier mentions that are corrections. This method offers a relatively low-effort way to leverage text embeddings and dimension reduction to identify likely annotation errors. We release related code and data at this https URL. 

---
# Multi-Level Drift Consolidation for Prompt-Based Domain-Incremental Recognition 

**Authors**: Yu Ji, Ruihan Liu, Xueyi Zhang, Siqi Cai, Hongli Chang, Jinlin Guo, Jinping Sui, Jincai Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.15751)  

**Abstract**: Domain-incremental recognition requires a model to adapt to a sequence of visually shifted domains while retaining previously acquired knowledge, without access to domain identities at test time. Although prompt-based learners provide a compact means of storing reusable domain knowledge, errors can propagate throughout the prediction pipeline: prompt retrieval may be visually mismatched to the input, the resulting representation may retain residual domain bias, and the classifier may drift away from previously learned decision geometry. We identify this coupled failure as cascaded drift and propose a multi-level drift consolidation framework with three stage-specific components. First, Feature-Domain-Routed Prompting (FDR-Prompt) combines prompt-key compatibility with frozen feature-domain memory to construct sample-adaptive mixtures of historical prompts. Second, Task-Adaptive Feature Modulation (TAFM) learns a bounded residual correction for each prompt-conditioned feature, reducing remaining domain bias before classification. Third, Dual-Anchor Unified Classifier Tuning (DUCT) aligns classifier directions with both historical classifier anchors and accumulated class prototypes. A stage-wise risk decomposition connects the three components to prompt-routing error, representation mismatch, and classifier drift. On ImageNet-R, the complete framework improves final average accuracy from $70.75 \pm 0.22$ to $75.13 \pm 0.09$ while reducing forgetting; experiments on DomainNet, ImageNet-C, and ImageNet-Mix provide additional cross-dataset evidence for the proposed framework. These results demonstrate that reusable prompt knowledge is most effective when prompt selection, representation formation, and classifier geometry are consolidated jointly. 

---
# Unsupervised Compositional Generalization with Linear Additive Energy Models 

**Authors**: Julia Kostin, Sébastien Lachapelle, Fanny Yang, Ioannis Mitliagkas, Divyat Mahajan  

**Link**: [PDF](https://arxiv.org/pdf/2612.15750)  

**Abstract**: Can a model learn to recombine k latent binary attributes when neither their labels nor all $2^k$ of their combinations are observed? Motivated by recent work using additive energy distributions (AEDs) to represent and compose visual concepts, we provide novel theoretical results for when such compositional structure is identifiable from unlabeled data. Specifically, we study AEDs with latent binary attributes and energies linear in the observations. Assuming that the energy difference vectors are linearly independent, we show that, when all combinations of attributes are observed, exact fitting of the unlabeled data marginal p(x) identifies the attributes up to permutation and independent bit flips. Next, we consider a harder task of compositional generalization, in which a mixture of an unknown subset of all groups is observed. We characterize the geometry of such partial supports which enable disentanglement of attributes, and thus Cartesian-product extrapolation. We further show existence of small good supports that satisfy this geometry, as well as bad supports of size $\Theta(2^k)$ on which disentanglement still fails. When the partial support is formed from $O(k)$ uniformly drawn groups, we show that both disentanglement and Cartesian-product extrapolation hold with high probability. 

---
# HELIOS: An HBM-Based Architecture for End-to-End Hyperdimensional Computing 

**Authors**: Ahmed Mamdouh, Sabrina Hassan Moon, John Taylor Maurer, Dayane Reis  

**Link**: [PDF](https://arxiv.org/pdf/2612.15743)  

**Abstract**: Hyperdimensional computing (HDC) represents information in a high-dimensional space, offering advantages over deep neural networks (DNNs) such as compact models, robustness to soft errors, and the ability to perform one/few-shot learning without significant accuracy loss. Despite its potential, encoding data into hyperdimensional representations is bottlenecked by data movement between processors and memory in conventional systems. Processing-in-memory (PIM) mitigates this by embedding computation near or within memory, reducing latency and energy consumption. High-Bandwidth Memory (HBM) is a 3D-stacked DRAM technology that provides high internal bandwidth and bank-level parallelism, making it well suited for data-intensive workloads. In this work, we present HELIOS, the first hyperdimensional in-HBM system for fast and energy-efficient classification. By performing encoding, training, and inference near memory, HELIOS eliminates off-chip data movement and fully exploits bank-level parallelism, achieving up to 39.5x training speedup over a CPU and up to 3.2x over a GPU. For inference, near-memory parallelism delivers even larger gains, reaching up to 1247.6x over the CPU and up to 100.0x over the GPU. These performance improvements come with energy reductions of over three orders of magnitude, while maintaining minimal impact on memory capacity, demonstrating HELIOS's hardware and energy-efficient performance on datasets such as MNIST, ISOLET, UCIHAR, and LANG. 

---
# The Boundary Already Lies in Concepts: Concept-Matrix Learning for On-the-Fly Category Discovery 

**Authors**: Yilun Ai, Xinxiang Chen, Chengkang Li, Tao Zhu, Haoran Liu, Ruizhong Liu, Tingzhang Luo  

**Link**: [PDF](https://arxiv.org/pdf/2612.15742)  

**Abstract**: On-the-fly category discovery (OCD) aims to recognize known categories and discover novel ones from an unlabeled data stream, using only labeled known-class data for training. Existing methods typically rely on compact hash codes as online category identities. We systematically diagnose this design through two dedicated measures, intra-class inconsistency and per-dimension discriminative information, revealing that hash codes are unstable within categories and insufficiently discriminative across dimensions. This motivates a shift toward visual concepts with explicit and compositional semantics. To this end, we propose CRAFT (Concept-matRix leArning For on-The-fly category discovery), which establishes a new concept-based paradigm for OCD by replacing conventional hash codes with structured concept activations as category identities. We first extract image-level visual attributes with an LVLM and canonicalize them into a shared binary image-concept matrix. Guided by this matrix, CRAFT learns representations in two stages: It first grounds each bottleneck dimension in an explicit visual concept and then freezes the bottleneck, performing concept-guided contrastive learning with concept-dissimilar same-class samples as hard positives and concept-similar cross-class samples as hard negatives. At inference, class prototypes and adaptive similarity thresholds in the concept-activation space enable immediate category assignment and novel-category creation. Experiments on eight fine-grained OCD benchmarks establish new state-of-the-art performance and validate concept activations as more stable and discriminative category identities than hash codes. Code is available at this https URL. 

---
# CoRefact: Compute-Efficient Claim Extraction from Prose, Tables, and Everything in Between 

**Authors**: Jyotin Goel, Krati Saxena, Bhaskarjit Sarmah, Stefano Pasquali  

**Link**: [PDF](https://arxiv.org/pdf/2612.15725)  

**Abstract**: LLM-based information systems in regulated domains must produce answers that auditors can verify. This calls for claim-level auditing, where each response is split into atomic claims that are checked individually. Existing claim extraction methods fall short here in two ways. They assume plain prose, but enterprise answers mix prose, tables, lists and everything in between. They are also costly, consuming many tokens per response. We present CoRefact, a compute-efficient claim extraction method that resolves coreferences across prose and tables, so that every claim stands on its own regardless of the format it came from. To evaluate extraction beyond prose, we also introduce CoRefact Bench, a benchmark of responses that mix prose, tables and lists. In controlled experiments on CoRefact Bench and existing benchmarks, we compare CoRefact with seven extraction methods (FActScore, SAFE, Claimify, AFaCTA, Factcheck-GPT, VeriScore and DnD) on open models from 0.6B to 550B parameters. At every model scale, CoRefact is competitive with the strongest baselines in extraction quality while using substantially fewer tokens. These results suggest that claim extraction can be a practical, governable component of LLM-based information systems, providing the foundation for downstream verification and an affordable way for regulated organisations to meet the auditing expectations of regulations such as the EU AI Act. 

---
# What the DOM Forgets: Provenance, Relevance, and Browser-Agent Security 

**Authors**: Hyejun Jeong, Peter Snyder, Yan Zhu, Hamed Haddadi, Ali Shahin Shamsabadi  

**Link**: [PDF](https://arxiv.org/pdf/2612.15715)  

**Abstract**: Browser agents operate on browsers optimized around human limitations, despite facing very different constraints. Humans need browsers to be fast and highly interactive, and often struggle to make accurate security decisions from the single URL presented in the address bar. As a result, browsers discard enormous amounts of information that is too costly or confusing for human users, including which actors created or edited which elements in the page. The different trade-offs faced by agentic browsers make it practical to track this per-element edit history and use it to make better security and privacy decisions.
We propose ProvDOM, an agent-optimized system for improving agentic security in two steps. First, ProvDOM tracks which actors (i.e., script origins) created and edited each element on the page. This is achieved by instrumenting the browser's execution runtime, and so is transparent to the webpage. Second, a task-conditioned relevance scorer identifies which page content the user's task needs, so that irrelevant content can be filtered out before it reaches the agent.
We then demonstrate that ProvDOM protects against attacks that current systems fail to defend against. We define a category of attack we call In-Page State Forgery, in which an attacker rewrites task-relevant portions of the page to alter an agent's decision-making, exploiting multi-principal composition against agents fed a representation built for humans. ProvDOM records which actors created or modified each element, hence it can identify when a third-party script directly edits first-party content. Across four attacks on WebArena-Verified shopping tasks, our strongest enforcement policy reduces attack success from 72.7-96.4% without a defense, to at most 10.5%, while keeping benign task success at 79.2% (84.7% undefended). 

---
# ARAL RGB+D: A Multi-View Surveillance Benchmark for Generalizable Action Recognition 

**Authors**: Armin Danesh Pazho, Ghazal Alinezhad Noghre, Shanle Yao, Babak Rahimi Ardabili, Dominick Reilly, Srijan Das, Hamed Tabkhi  

**Link**: [PDF](https://arxiv.org/pdf/2612.15711)  

**Abstract**: Action recognition research has advanced rapidly, yet widely used benchmarks still underrepresent the conditions encountered in real-world surveillance, where cameras are elevated, viewpoints are oblique, and subjects are frequently distant or seen from the back. We introduce ARAL RGB+D, a large-scale surveillance-oriented dataset comprising 139,171 videos and 35,181,725 frames across 60 actions, captured simultaneously by seven time-synchronized cameras at 1920$\times$1080 resolution and 60 frames per second. The multi-camera rig provides frontal, angled, high-angle, and back-view recordings of every instance. Each sample includes RGB video, monocular depth maps, human bounding boxes with track identities, and two-dimensional pose keypoints. To probe the factors that govern deployment robustness, we define three intra-dataset evaluation protocols that isolate identity (cross-subject), scene background (cross-setup), and camera viewpoint (cross-angle), along with a symmetric cross-dataset transfer protocol that imposes realistic domain shift across fully independent capture environments. Benchmarking state-of-the-art appearance-based and pose-based methods reveals a consistent pattern: models that rely on RGB appearance degrade most under viewpoint and scene change, whereas skeleton-based representations transfer more reliably, with depth augmentation further improving viewpoint robustness. These findings establish a clear link between modality choice and shift type, and demonstrate that high in-distribution accuracy systematically overstates real-world robustness. These also reframe generalization as a property that must be explicitly designed for and measured, and ARAL provides the infrastructure to do so. The dataset will be publicly available to the research community. Dataset details and release information are available at this https URL. 

---
# AgentsOS: A Bare-Metal Rust OS Kernel for Multi-Agent Systems 

**Authors**: Huanyu Qu, Weihao Zhang, Yitong Zhou, Lukai Li, Songchen Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.15688)  

**Abstract**: AI agents are evolving from single assistants into large teams of cooperating workers sharing one machine. Hosting them requires managing hundreds to thousands of event-driven agents efficiently and running agent-generated code inside task environments composed on the fly. Conventional kernels assume the opposite: pre-built programs and environments configured ahead of execution. Agents therefore run as user-space processes, fragmenting each agent's state and generated code across processes, interpreters, and sandboxes. We present AgentsOS, an operating system kernel rebuilt around AI agents. AgentsOS centers the kernel on agents and combines three abstractions under one execution model, where an active agent runs a live program stream inside a runtime-composed environment. (1) Long-lived agents and transient activities coordinate through a kernel-wide subscription index. (2) Live program streams splice newly generated assembly-level fragments directly into native execution and let agents revise upcoming fragments on the fly. (3) Runtime-composed environments act as task-specific on-demand kernels that bind a task's memory regions and callable interfaces at runtime without a restart. Across 128-way Terminal-Bench tasks, AgentsOS cuts peak memory by 3.4-9.9x and CPU by 1.7-5.4x over Codex and Claude Code (widening to 5.0-14.5x and 3.1-8.6x without model latency), and by 22x and 15x over DeepSeek Harness (dsh), which OOMs in the matched 32 GB VM and requires 64 GB. On production-trace replay, AgentsOS scales to 10,000 agents in 643 MB with 9.5-10.6x less CPU than a Linux asyncio VM (10.4-11.9x minus libslirp, 14-22x vs. CLIs). 

---
# FORM-HOI: A Large-Scale 4D Dataset and Markerless Pipeline for Human-Object Interactions 

**Authors**: Daniel Zou, Shalin Jain, Xianghui Xie, Ziqiang Huang, Hang Qiu, Umar Iqbal, Jiefeng Li, Jingrui Yu, Aleksandr Efitorov, Xinghao Zhu, Huihua Zhao, Jan Kautz, Yan Chang, Soha Pouya, Stan Birchfield, Hesam Rabeti, Bowen Wen  

**Link**: [PDF](https://arxiv.org/pdf/2612.15683)  

**Abstract**: Learning to reconstruct, forecast, and imitate human-object interactions (HOI) requires 4D data that records how both the person and the object move. Existing 4D HOI datasets, however, remain small, because they rely on markers, wearable sensors, or manual annotation. We introduce FORM-HOI, a large-scale 4D HOI dataset captured without markers or wearable sensors, with 43.6 hours of multiview stereo video of 50 subjects interacting with 96 everyday objects. An automatic pipeline annotates the recordings by fusing per-view predictions of vision foundation models into whole-body motion and metric 6-DoF object trajectories. Automated checks and a lightweight human review then flag failure segments without changing any pose. Against marker-based motion capture, the annotations reach centimeter-level accuracy. We further retarget the interactions onto a humanoid robot and learn loco-manipulation policies in physics simulation, yielding successful policy trajectories for every object. Training with FORM-HOI improves the cross-domain generalization of 4D HOI reconstruction and motion forecasting methods. It also makes humanoid policy learning substantially more reliable. Project page: this https URL 

---
# When Do Two Hops Suffice?Learning Reusable Composition in Looped Transformers 

**Authors**: Ru Wang, Gouki Minegishi, Yivan Zhang, Qi Cao, Yutaka Matsuo  

**Link**: [PDF](https://arxiv.org/pdf/2612.15632)  

**Abstract**: Systematic reasoning requires chaining learned atomic operations far beyond the depths seen in training. Weight-shared looped Transformers offer a natural substrate by applying one shared block per step, yet under shallow ($\le 2$-hop) supervision they collapse immediately past the training horizon. Through causal interventions, we trace this collapse to a representation-interface failure rather than missing atomic competence: semantic decodability does not guarantee continuous composability. Even when single-step states decode to the right tokens, hidden representations drift across loops, corrupting not only newly written outputs but, crucially, unexecuted operations that must wait through preceding loops before their inputs arrive. Without routing gates, test-time discretization, or deeper labels, we train a standard full-causal looped Transformer from $\le 2$-hop answers by pairing shallow execution alignment with Waiting-State Consistency (Wait-CS), a label-free self-supervised objective on clean or noise-perturbed synthetic states that preserves and locally contracts waiting operations around an unconstrained execution frontier. Trained on $\le 2$-hop answers alone, the model extrapolates 1,024$\times$ beyond its training depth (99.92% accuracy at 2,048 hops, where chain-of-thought, deeper supervision, reinforcement learning, and prior recurrent objectives hit sharp depth walls) and transfers the same shallow recipe to non-bijective navigation and dynamic in-context lookup. Read-tolerance probes further reveal that generalizing and failing loops share essentially the same single-step read tolerance: deep composition turns on once waiting drift and write error fall below this threshold ($\rho < 1$) and saturates inside a locally contractive basin. Two hops thus suffice once a looped network learns to keep both waiting operations and written outputs readable across loops. 

---
# Sink-Scoped Control and Recovery for LLM Agents under Indirect Prompt Injection 

**Authors**: Geonwoo Kim, Taehyeon Yun, Dongho Kim, Yuji Lim, Moohong Min  

**Link**: [PDF](https://arxiv.org/pdf/2612.15592)  

**Abstract**: Indirect prompt injection can redirect tool-using LLM agents toward unintended execution targets. Blocking unsafe actions may prevent misuse but also disrupt legitimate tasks, while trusted targets need not be task-correct. We present sink-scoped provenance-aware minting, a runtime that checks authority-bearing tool arguments and recovers rejected values through trusted-reference resolution or candidate-based state matching, without an external judge LLM. We evaluate the approach using ScopeBench, a controlled benchmark with simulated tools that separates fixed-action replay (SinkPoison) from live recovery under varying trusted-source conditions (RecoveryBoundary). Across five planners in SinkPoison, minting with recovery achieves 100.0% clean and attacked utility with 0.0% unsafe execution under supplied trusted mappings, whereas blocking-only policies eliminate task completion. In the three-planner live comparison, resolver access enables complete attacked utility, while state matching can select wrong but trusted targets despite zero malicious-target execution. In the evaluated no-source condition, execution is withheld at a clean-utility cost. These findings highlight the need to evaluate recovery through both task completion and target correctness. 

---
# When the Code Writes Itself: AI Agents Are Reshaping the Development of Complex Software in Quantum Chemistry 

**Authors**: Kalman Szenes, Markus Reiher  

**Link**: [PDF](https://arxiv.org/pdf/2612.15591)  

**Abstract**: Autonomous artificial intelligence (AI) agents are rapidly changing how scientific research and software are produced. We present VibeMaquis, an open-source, spin-adapted, and GPU-accelerated density matrix renormalization group (DMRG) program for quantum chemistry written entirely by AI agents. Guided by domain expertise with comparatively little effort, the agents built the package from scratch in a few months, a task that has traditionally required years of dedicated development. In our measurements on standard benchmark systems, executed on a single node with four GH200 GPUs, VibeMaquis is several times faster than other open-source multi-GPU DMRG programs and more than an order of magnitude faster than the a CPU alternative executed on 1024 cores. Finally, we discuss what this new mode of software development, prompted by a domain expert and facilitated by AI agents, implies for the future quantum chemical software development and the training of domain experts. 

---
# The Quality-Efficiency Frontier in Authorship Verification: When Are LLMs Worth the Cost? 

**Authors**: Gagan Bhatia, Yamen Ajjour, Lotta Kiefer, Christoph Leiter, Elena Schmidt, Steffen Eger  

**Link**: [PDF](https://arxiv.org/pdf/2612.15575)  

**Abstract**: Authorship verification (AV) plays a central role in trust and safety applications, where high-stakes decisions and large volumes of text demand both accuracy and efficiency. Yet AV research has focused primarily on predictive quality, leaving unanswered whether the improvements offered by large language models (LLMs) justify their training and inference costs. We address this gap by introducing TrainAVUE and InferAVUE, two measures that relate retained F1 gains to measured time and memory. We compare 10 LLMs with 11 non-LLM methods and evaluate 19 training configurations and 17 inference-efficiency techniques on five LLMs across two English and two German benchmarks. Fine-tuned LLMs outperform the strongest non-LLM methods by 10--19 F1 points; QLoRA can reduce training memory by 55\% at comparable F1, while token pruning can reduce inference latency by 38\% while retaining 97.8\% of F1. However, these gains come at different costs: on long documents, the first improvement over non-LLM methods requires 7.4--9.3$\times$ higher latency for only 0.02--0.03 additional F1. Our findings show that LLM-based AV offers more favorable quality--efficiency trade-offs on short texts, while non-LLM methods remain competitive for longer inputs. 

---
# DSTFT: A Dual-Stream Time-Frequency Transformer for EEG-Based Alzheimer's and Frontotemporal Dementia Detection 

**Authors**: Narendra Natha Mishra, Yashwant Gutulla, Gourav Siddhad  

**Link**: [PDF](https://arxiv.org/pdf/2612.15572)  

**Abstract**: Differentiating Alzheimer's disease (AD) from frontotemporal dementia (FTD) is a clinical priority because their long-term prognoses and pharmacological interventions differ, yet their early cognitive and electrophysiological signatures overlap. Electroencephalography (EEG) is a non-invasive, low-cost modality well suited to support differential screening, but most deep architectures for EEG either operate in the temporal or the spectral domain, not both. We propose the Dual-Stream Time-Frequency Transformer (DSTFT), a compact architecture that processes raw EEG and its logarithmic magnitude spectrum through two parallel convolutional branches, fuses the resulting features with a learned multiplicative gating mechanism, and refines the joint representation with a two-layer pre-norm Transformer encoder. Training-time band-specific spectral noise injection perturbs FFT-bin-fraction-defined partitions of the EEG spectrum with magnitudes scaled by cumulative-FFT-bin fraction, encouraging representations that are invariant to plausible spectral variation. We evaluate DSTFT against EEGNet, ShallowFBCSPNet, and EEGConformer under strict subject-independent 5-fold cross-validation on the public ADFTD dataset across four binary classification tasks. DSTFT, with 9,762 parameters, attains the highest accuracy on the two clinically most demanding tasks: AD vs FTD (59.68 +- 4.82%) and Dementia vs Control screening (73.32 +- 4.96%), while being 3 to 9 times smaller than the CNN and Transformer baselines, respectively. 

---
# PerturbScope: A Teacher-Audited Multi-Agent System for Single-Cell Perturbation Prediction 

**Authors**: Haojie Yang, Ran Su  

**Link**: [PDF](https://arxiv.org/pdf/2612.15571)  

**Abstract**: Single-cell perturbation screens measure how compounds reshape transcription, yet profiling every drug across doses and contexts is impractical. Models must therefore predict responses to compounds absent from training, for which molecular fingerprints do not encode pharmacological meaning. PerturbScope is a teacher-audited multi-agent system that separates drug-knowledge construction from numerical prediction. Chemist, Pharmacologist, and Cartographer agents built on Qwen3.5-9B compile each compound into a structured Drug Knowledge Capsule, and a GPT-5.5 teacher audits every capsule against a fixed schema, returning field-level revisions. No language model receives treated expression, response labels, fold predictions, or evaluation metrics. A prior-plus-residual predictor combines the audited capsule with molecular fingerprints, matched-control expression, dose, and duration to estimate a 3,000-gene perturbation delta. On three held-out benchmarks, PerturbScope reaches delta Pearson correlations of 0.3544, 0.3972 and 0.8444 over differentially expressed genes, exceeding the strongest evaluated baselines. Response direction, pathway signs, and dose ordering are recovered more reliably than amplitude, and an external drug-sensitivity comparison marks the calibration boundary. Every pharmacological claim remains inspectable before it shapes a prediction. 

---
# Agent Traffic as a 6G Workload: A Two-Level Empirical Characterization from Real Platform Telemetry 

**Authors**: Ruijie Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.15561)  

**Abstract**: The defining workload of 6G is expected to be machine-native intelligence rather than human-driven data transfer, yet no study has measured the arrival process a deployed autonomous agent generates on a real radio link. This letter contributes the first empirical characterization of real agent traffic from a deployed platform over a real cellular link (extending prior controlled testbed measurements to a live wireless edge client), observed via application-layer telemetry, which captures the coupled generation-transmission process without packet capture. We propose a two-level framework-within-task (Level 1) versus cross-task pooled (Level 2)-and show that the pooled heavy tail is quantitatively explained by log-variance additivity, dominated by within-task log-variance (~83%) with a smaller cross-task heterogeneity contribution (~17%). Maximum-likelihood fitting with KS and AIC selects log-normal inter-arrival times and decisively rejects Poisson (p=7.9*10^(-123)). The findings yield quantitative, p99-based uplink capacity-planning rules for 6G edge clients. 

---
# GLAT-CN: Nationwide Validation of the Chinese Generative AI Literacy Assessment Test among Higher Education Students 

**Authors**: Lixiang Yan, Xiu Guan, Yingqun Liu, Xue Yang, Songjie Huang, Qi Wu, Yueqiao Jin, Wen Wen, Ruiling Ma, Dragan Gasevic, Xibin Han  

**Link**: [PDF](https://arxiv.org/pdf/2612.15551)  

**Abstract**: Performance-based measures of generative AI literacy are needed to distinguish demonstrated knowledge and judgement from self-reported confidence or use. This study validated the Simplified Chinese version of the Generative AI Literacy Assessment Test (GLAT-CN) in a nationally representative, regionally stratified higher-education survey in China. The primary analytic sample comprised 312,329 students from 271 institutions, with approximately balanced representation across eastern, central, north-eastern, and western China. GLAT-CN showed strong internal consistency (KR-20 = .862) and 2PL marginal reliability (.863), with highly stable estimates across alternative response-quality rules and random sample halves. An admissible categorical one-factor model supported a broad general-score interpretation, while the 2PL model provided good fit (CFI = .950, RMSEA = .062, SRMR = .052) and interpretable item parameters. No item met the prespecified practical differential item functioning criterion across gender, first-generation status, study stage, discipline, AI-course exposure, or university type. Relations with theoretically relevant survey variables further supported score interpretation: GLAT-CN was positively associated with learning-application breadth (rho = .220) and negatively associated with perceived learning burden (rho = -.331), while students reporting required AI coursework scored higher than students reporting no AI course (d = .227). Taken together, the findings provide strong evidence for GLAT-CN as a reliable, scalable performance-based measure of demonstrated generative AI literacy for group-level research and educational evaluation in Chinese higher education. 

---
# Political Bias in Large Language Models Is a Curve, Not a Point 

**Authors**: Paul Bouchaud, Pedro Ramaciotti  

**Link**: [PDF](https://arxiv.org/pdf/2612.15539)  

**Abstract**: Audits of political bias in language models typically report a point estimate on a left--right axis. That number is unstable: rewording a question, changing the answer format, or changing who appears to be asking relocates a model across the spectrum, so the estimate measures the prompt as much as the model. A chatbot produces political speech in reply to a user, which makes the measurable object a relation rather than a trait: how endorsement varies with the leaning of the stance a user brings. We scale stances on policy items from a nationally representative U.S. survey onto the left--right axis, pose each in the register of real user prompts, and record how four frontier models (GPT-5.6 Luna, Gemini 3.6 Flash, Claude Sonnet 5, Grok 4.3) reply. The resulting endorsement curve --share of agreement as a function of a stance's leaning-- distinguishes two quantities that traditional audits fuse: where on the left--right axis a model's agreement peaks, and how far from that peak it keeps agreeing. Two models with the same point estimate can treat users in opposite ways --one validating a single part of the spectrum while resisting the other, one declining to side with anyone-- a difference a point conceals and a curve reveals. 

---
# Fraud Detection in a Pharmaceutical Company Using a Multi-Source Machine-Learning Framework 

**Authors**: Fatemeh Ghaesemi Nejad, Babak Teimourpour, Shayan Rokhva  

**Link**: [PDF](https://arxiv.org/pdf/2612.15535)  

**Abstract**: Fraudulent field-visit reporting can increase operating costs, distort performance indicators, and weaken managerial decisions in pharmaceutical companies. This study develops and evaluates a multi-source, user-level anomaly-detection framework using real operational data from 109 field representatives of a leading pharmaceutical company in Iran. Candidate indicators were initially defined with expert and managerial input and constructed from field-visit, organizational transportation, device-application, and mock-location records. Twenty candidate features were screened for near-constant behavior and redundancy, resulting in a final set of 17 features. An Isolation Forest model was then used to rank users by anomalous behavior. Under the primary contamination setting of 0.10, 11 of 109 users (10.09%) were flagged for further investigation. Sensitivity analysis across contamination values from 0.05 to 0.15 showed that six users were flagged under all five settings and three additional users under four settings. Subsequent managerial and operational review confirmed fraudulent activity in 9 of the 11 flagged cases, corresponding to an expert confirmation rate of 81.82% among reviewed alerts. The confirmed cases included manipulation of transportation and location evidence and coordinated fraud across operational systems. The findings support the use of unsupervised machine learning as a screening and prioritization mechanism rather than an automatic fraud verdict, enabling focused human investigation and more efficient use of organizational control resources. 

---
# Formalizing all indexed mathematics as a benchmark for general reasoning, with the example of implementing dilatations of categories 

**Authors**: A. Mayeux  

**Link**: [PDF](https://arxiv.org/pdf/2606.03835)  

**Abstract**: Formal rigor distinguishes mathematics from other disciplines, in the sense that mathematical statements are derived from explicit axioms by logically verifiable steps. Interactive theorem provers support this by expressing definitions, theorems, and proofs in a fully formal language and verifying them mechanically. We consider the benchmark problem of formalizing all published mathematics as a machine verifiable and continuously updated corpus of mathematical knowledge. This viewpoint treats mathematics as a structured database of interdependent results and raises questions about scalability and organization of large formal libraries. As a case study, we present an ongoing formalization in categorical algebra, namely dilatations of categories, extending classical localizations and illustrating what such an implementation looks like in practice. 

---
