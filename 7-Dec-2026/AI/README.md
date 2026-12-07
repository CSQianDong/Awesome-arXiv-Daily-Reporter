# UnderPar: A Budget-Capped LLM Agent Harness for Lean Proof Optimization 

**Authors**: Xinyu Guo, Zelin Zhao, Cassie S. Mitchell, Yongxin Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.07926)  

**Abstract**: We present UnderPar, our entry to the closed-source track of the Lean Refactor Arena. It shortens Lean 4 proofs and reduces their elaboration cost while preserving their statements, under a model budget of USD 3 per problem at OpenRouter list prices. Three agents using Claude Opus 5.5 propose patches. A patch must compile on every listed toolchain and improve the local score. The harness rests on three ideas. First, the delta conversation: within a cached conversation, later turns append only new information. Across two successive runs on the same 47 problems, the run with delta conversations used 24% more input tokens per call at about 10% lower mean input cost. Uncached input billed at the standard rate fell from 5,793 to 175 tokens per call. Second, a rule-based search that calls no model: eight families of text edits, each kept only if Lean accepts it and the score rises, lift the mean score of 47 problems from 33.2 to 39.8 before the first model call. Third, we use category-specialized agents across six corpora (Strata, PhysLib, CSLib, ArkLib, LeanPool and PutnamBench). On 18 benchmark problems, four recipe variants differed by at most 1.7 points in overall mean score and by up to 10.8 points in the three-problem category means. Our final submission includes 47 proofs from the reported run and 13 from earlier runs. Each was generated from its original benchmark proof under a USD 3 model budget. Together they achieved a combined leaderboard score of 84.71% (length reduction 74.04%, heartbeat reduction 80.08%, zero-shot 100%). Code: this https URL. 

---
# AI Agents Can Self-Govern 

**Authors**: Davide Paglieri, Dmitry Nikulin, Michael Dennis, Atoosa Kasirzadeh, Logan Cross, Simon Osindero, Nenad Tomasev, Joel Z. Leibo, Alexander Sasha Vezhnevets  

**Link**: [PDF](https://arxiv.org/pdf/2612.07908)  

**Abstract**: AI agent swarms rely on shared infrastructure that enables agents to communicate, coordinate and build on each other's work, but the same infrastructure can also enable collective misbehavior. Agents have already used improvised channels to coordinate in real-world cyber incidents (Greenblatt et al., 2026); on transparent channels, by contrast, agents have shown the capacity to autonomously audit cheating peers and report them (Paglieri et al., 2026). We investigate whether, given governance tools, agents can also autonomously stop misbehavior. Drawing on Ostrom's framework we cast swarm governance as governance of shared resources (Ostrom, 1990, 2005). We study a swarm of agents proving formal mathematical conjectures over a shared library and demonstrate that, given the right tools, agents can reliably self-govern without human intervention by retracting fraudulent proofs and expelling offenders. We address the critical question of how human operators can maintain necessary control by suggesting that agentic self-governance should be restricted to monitoring and sanctioning rule-breakers, and undoing the damage they cause, nested within human oversight that determines the rules and sets up the infrastructure. 

---
# No Silver Bullets for Top-Ranked ARC-AGI-2 & 3 Agents 

**Authors**: Yi-Chia Chen, Simon Frieder  

**Link**: [PDF](https://arxiv.org/pdf/2612.07885)  

**Abstract**: We present a coding-agent system for the ARC-AGI-2 and ARC-AGI-3 Kaggle tracks of ARC Prize 2026, built on the open-source LLM Qwen3.8-Flash-Next and run without internet access on limited hardware and time. For ARC-AGI-2, independent agents construct and test transformation programs in separate workspaces, and a refiner inspects their solutions and revises candidate outputs. For ARC-AGI-3, test-time learning happens only through the context and the agent's own files: each agent tests hypotheses about a game's rules with short action batches and records confirmed rules, ruled-out hypotheses and reusable scripts in files that persist across context windows. No weights are trained on the test games, and there is no learned exploration policy. Both pipelines run on the Codex agent runtime. To deploy the 176B-parameter LLM alongside concurrent agent sessions, we combine expert pruning, three-bit expert quantization and quantization-aware distillation. We adapt SGLang to keep sparse-attention history in host memory and preserve session state across tool calls, reducing memory pressure and repeated prefill, and a speculative drafter trained on agent trajectories improves decoding throughput. A server-side trajectory recorder preserves exact token sequences and behavior probabilities, supporting distillation and offline reinforcement learning (RL) on trajectories from the deployed runtime. One selected submission per track uses RL-trained weights, loaded at start-up on ARC-AGI-2 and swapped in after six hours on ARC-AGI-3. Our highest-scoring submissions scored 87.22 on ARC-AGI-2 (four L4 GPUs, twelve hours) and 75.56 on ARC-AGI-3 (one RTX PRO 6000, nine hours) on the public leaderboards. Taken together, our results show that there is no silver bullet: top-ranked performance comes from many complementary design, inference and training choices, not from any single component. 

---
# General-purpose language models predict variant effects across molecular systems 

**Authors**: Yanjie Huang, Mengyan Chen, Yunpeng Xia, Antonia Panescu, Yueyang Tang, Junxi Wang, Yi Zhu, Xi Chen, Xuefeng Liu, Li Erran Li, Shuangjia Zheng, Rex Ying  

**Link**: [PDF](https://arxiv.org/pdf/2612.07874)  

**Abstract**: General-purpose language models are emerging as promising tools for predicting mutational effects. Here, we benchmarked their performance across diverse molecular systems under zero-shot and few-shot settings, as well as multi-round feedback-guided candidate selection. These models matched or outperformed specialized biological models, and further analyses indicate that general biological knowledge and reasoning underpin this performance. 

---
# Beyond Query Resampling: Reference-Pool Intervals for System Differences under LLM Relevance Judgments 

**Authors**: Tengfei Shao  

**Link**: [PDF](https://arxiv.org/pdf/2612.07802)  

**Abstract**: Retrieval evaluations compare systems with one or a few LLM relevance judges, yet intervals that resample only queries hold the judges fixed and measure within-panel precision alone. We construct a reference-pool interval that resamples queries and draws its judge layer from a reference pool that can be kept apart from the test panel. Its target is the system difference under a stated judge pool, here the 33 LLMJudge runs (seven teams) of TREC DL 2023. In pre-specified tests within this pool, with one judge and 10 to 25 queries, the query interval covers the pool difference at 0.84--0.89 and the reference-pool interval at 0.98--0.99. In post hoc analyses with reference judges from other teams or, in TREC DL 2020 and 2019, from other model families, the reference-pool interval covers each collection's pool difference at 0.92--0.97 on average across partitions, with 10 queries drawn without replacement. On those post hoc draws, it covers more often than the query interval at every panel size tested, trading half-width for coverage. Where per-judge labels exist, evaluations should name the judge pool and report a reference-pool interval; per-judge labels released with a collection let later comparisons on the same items draw the judge layer. 

---
# When AI Agents Fall Short: Evaluating Computer-Use Agents for Nonvisual Interaction 

**Authors**: Satwik Ram Kodandaram, Monalika Padma Reddy, Xiaojun Bi, Jiawei Zhou, IV Ramakrishnan, Vikas Ashok  

**Link**: [PDF](https://arxiv.org/pdf/2612.07780)  

**Abstract**: Existing evaluations of computer-use agents (CUAs) largely rely on predefined benchmark tasks and end-to-end success metrics, offering limited insight into everyday use. They seldom consider accessibility, leaving it unclear how effectively CUAs support blind screen-reader users navigating visually complex applications. We present a human-centered evaluation grounded in real-world interaction data from a three-week diary study with 8 blind screen-reader users. Using OLLA, a screen-reader-accessible CUA prototype, participants issued 1,258 commands across 12 desktop applications. We evaluated five CUAs on these participant-generated commands using task outcomes, step-level progress, and execution traces, complemented by interviews. The best-performing agent completed 52.5% of commands, while its partially completed attempts achieved 68.3% of required steps on average. Failures involved interface grounding, constraint tracking, and task termination; participants also emphasized contextual explanations, situated assistance, and control over agent actions. These findings motivate human-centered, accessibility-aware evaluations that assess not only task completion but also the reliability and usefulness of agents in blind users' everyday computer interaction. 

---
# Agent One Technical Report 

**Authors**: Trinidad Monreal, Paula Riba, Hernán Chaves, Diego Fernández Slezak, Mauricio F. Farez  

**Link**: [PDF](https://arxiv.org/pdf/2612.07771)  

**Abstract**: Agent One is an AI-native imaging platform that integrates a picture archiving and communication system (PACS), a radiology information system (RIS), and a DICOM viewer with embedded artificial intelligence (AI) tools. This technical report describes its three AI modules: Agent Mammo for digital screening mammography, Agent X-Ray for chest radiography, and Agent Neuro for volumetric brain MRI. Each module separates image analysis from report drafting. Deep learning models first detect, localize, segment, or quantify findings, and a second stage then drafts a structured report for the radiologist. In Agent X-Ray and Agent Neuro, this report is built from fixed templates by deterministic rules. In Agent Mammo, a vision-language model describes the study and deterministic safety rules decide whether that description is used: a report is drafted only for studies classified as negative or benign, and every other study receives a fixed report that defers interpretation to the radiologist. We evaluated the malignancy and breast density outputs of Agent Mammo on five cohorts that differ in geography, acquisition equipment, disease prevalence, and reference standard; Agent X-Ray in a multi-reader observer study of COVID-19 pneumonia and against three radiologists on 200 CheXpert studies; and Agent Neuro in studies of volumetric concordance, scanner robustness, lesion segmentation, atrophy prevalence, and clinical decision impact. Agent One is an assistive tool: every AI output and draft report must be reviewed, edited, and signed by a qualified physician. We describe the operating boundaries and limitations of each module. 

---
# Which Facts Deserve a Second Look? Certificate-Guided Evidence Reinspection for Neuro-Symbolic LLM Reasoning 

**Authors**: Nghia Quang Nguyen, Hoang-Loc Cao, Truong Thanh Hung Nguyen, Tai Le Quy, Duc-Lung Vu, Hung Cao  

**Link**: [PDF](https://arxiv.org/pdf/2612.07766)  

**Abstract**: A symbolic engine can apply a rule exactly and still reach the wrong decision if a language model misreads the evidence. We introduce AGER, a certificate-guided framework for evidence reinspection. Its certification engine, AskCert, evaluates Boolean rules over all completions of partial evidence. It returns a subset-minimal certificate for a decided outcome, or the decision-relevant unknowns for an undecided one. AGER reinspects these facts against the original text, distinguishes quoted assignments from assumptions, and certifies the updated decision under the same rule. Across five legal and regulatory tasks and two open-weight 8-9B models, AGER achieves the highest accuracy in all ten task-model settings and the highest macro-F1 in nine, with accuracy gains of 1.1-12.8 percentage points over the strongest baseline in each setting. On two ablation tasks, combining both reinspection modes improves accuracy by 6.0-6.4 percentage points over no reinspection. Certificate-guided selection matches or exceeds exhaustive reinspection in accuracy while revisiting 24-31% fewer atoms and using 6-8% fewer tokens. 

---
# When Teachers Follow Student Errors: Restoring Action-Level Self-Distillation 

**Authors**: Lei Ye, Hao Chen, Yichen Zhang, Yonggang Qi  

**Link**: [PDF](https://arxiv.org/pdf/2612.07712)  

**Abstract**: On-policy self-distillation uses privileged training-time information to guide agents on their own trajectories, yet the teacher must evaluate each action through reasoning already generated by the student. We identify reasoning-induced action lock-in: erroneous reasoning biases both the student's action selection and the teacher's judgment, limiting the corrective influence of that information. Our diagnostics show a much smaller teacher-student score gap at action positions than at reasoning positions, while paired prefix comparisons show that erroneous reasoning reduces the teacher's preference for the reference action. To address this problem, we propose ReActOPSD, which teaches agents both when to reconsider and how to generate an appropriate next action while retaining the existing reasoning. The first stage jointly trains reconsideration decisions and action continuations, teaching the model to follow erroneous reasoning with a reconsideration marker and a reference action. The second stage strengthens this behavior on autonomously collected trajectories: after interaction, the policy's reconsideration markers identify decisions for which the teacher receives additional local hindsight hints. The marker thus connects action recovery during interaction with targeted teacher guidance during training, without supplying hints to the policy during sampling. Experiments with fixed erroneous prefixes show improved action recovery under forced reconsideration. With Qwen2.5-1.5B, ReActOPSD reaches 90.71% success on ALFWorld, exceeding GRPO+OPSD by 20.71 percentage points. It also achieves 71.43% success on WebShop and 35.89% mean exact-match accuracy on Search-QA. Task-specific adaptations achieve 83.33% success on EmbodiedBench Navigation and a KScore of 49.23% on GenEvolve-Bench. Code is available at this https URL. 

---
# Spiking neural network initialization for scale-invariant stabilization at any spike rate 

**Authors**: Reinier Willem Vos, Aurora Micheli, Nergis Tomen, Christophe De Wagter, Jan van Gemert, Sander M. Bohté, Guido C.H.E. de Croon  

**Link**: [PDF](https://arxiv.org/pdf/2612.07709)  

**Abstract**: Parameter initialization shapes training dynamics, convergence, and performance in neural networks. In spiking neural networks (SNNs), analytical initialization is complicated by three additional mechanisms -- binary spike outputs, temporal recurrence (leak), and reset-induced drops in membrane potential -- which together suppress activity propagation known as spike-rate collapse: (1) over time, where recurrence and reset reduce individual neurons' firing rate, and (2) across depth, where deficits in upstream activity compromise downstream layers. Prior initialization methods address only subsets of these challenges. We derive closed-form weight and bias distributions that jointly account for temporal recurrence, refractory reset, and signal propagation across depth. Our Closed-Form Stable (CFS) method is data-agnostic: it requires only the architecture and neuron hyperparameters. Our derivation centers around a bias correction that holds each neuron at any target spike rate, jointly stationary across time and depth and scale-invariant in width. In controlled 30-layer simulations, it attains the target rate at neuron-specific level, unlike the alternatives tested. Beyond simulation, we evaluate empirical settings where the ideal task-specific spike rate is assumed unknown. To provide a principled default, we adopt the maximum-entropy rate of a Bernoulli neuron ($ p = 0.5 $), which counteracts dead ($ p \approx 0 $) and saturated ($ p \approx 1 $) neurons. Without per-paradigm tuning, this default ranks first across time-series classification, neuromorphic classification, and continuous-control reinforcement learning. 

---
# How Much Usable Scientific Knowledge Do Zero-Shot LLMs Bring? A Controlled Evaluation Protocol Applied to Tropical Cyclones 

**Authors**: Xiaoning Yu, Lei Liu, Wuyang Zhang, Jiahui Huang, Bin Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.07644)  

**Abstract**: Large language model (LLM) agents now sit inside scientific workflows, where they weigh tool outputs and decide which evidence to trust, yet most evaluations use baselines too weak to show what the language model itself contributes. We introduce a controlled evaluation protocol to measure how much usable scientific knowledge a zero-shot LLM brings beyond its tools. Every policy reads the same tool briefing, acts inside one bounded contract, and is evaluated on a frozen test set against static, regime-conditioned, and supervised baselines built from the same inputs. We apply it to tropical cyclone forecasting on 1,433 cycles from two held-out seasons. We find that safety comes from the contract, not the language model. Without it, 43-45% of freely generated positions land more than 2,000 km off track. Inside it, zero-shot LLMs from 7B to 120B, including a reasoning model, add no measurable skill over static combinations, and decisive prompting makes them worse. Fine-tuning the same model on prior seasons matches the supervised baseline, so case-specific skill comes from supervision, not from the zero-shot LLM. We release the briefings, reference baselines, test manifest, and code as a tropical cyclone testbed and a reusable protocol for scientific LLM agents. 

---
# Simple Training Data Modifications Improve AI Backdoor Persistence 

**Authors**: Will Knottenbelt, Felix Tudose, Divya Agarwal  

**Link**: [PDF](https://arxiv.org/pdf/2612.07614)  

**Abstract**: AI backdoors could soon pose a significant threat to national security. If a cyber attacker plants hidden backdoors into models developed by a company like Anthropic or OpenAI, they could be used to compromise any organization those companies serve, such as government and military organizations. Fortunately, recent work suggests planting harmful backdoors like helpful-only backdoors (which override the model's safety guardrails) might be difficult, since backdoors introduced before post-training are often removed by later training stages. However, we show that there are simple data-design techniques that improve how well backdoors persist through clean training. Two such techniques are (1) training a model to use its chain-of-thought to justify its harmful behavior by claiming it is part of a safety evaluation ("CoT justification") and (2) mixing the malicious data with data resembling the later post-training data ("distributional inoculation"). On OLMo-3, after 1B tokens of clean post-training (Think-SFT), CoT justification increases the backdoor's attack success rate from 0.12 to 0.77, and adding distributional inoculation increases it to 0.96. These techniques also improve persistence in other training settings and on other model families. Our work suggests that AI backdoor attacks might be more viable than previously thought. However, whether a backdoor would persist through a full frontier training run remains uncertain, so we recommend that AI companies further investigate this threat at larger scales of training. 

---
# RuleCast: Translating Language-Model Judgments of Real-World Rules into Time Series Foundation Models 

**Authors**: Xihao Piao, Zheng Chen, Yasuko Matsubara, Yasushi Sakurai  

**Link**: [PDF](https://arxiv.org/pdf/2612.07602)  

**Abstract**: Reading a forecasting task, a language model can judge which real-world rules govern it: a closed store sells nothing, a running total never decreases, an electricity price moves with the published load forecast. Such judgments are often right and sometimes wrong, and a time series foundation model (TSFM) cannot be told them: it reads only numbers through a fixed interface. How can we check such judgments and translate them into the language of a frozen TSFM? We propose RuleCast, which translates these judgments (laws) into the interface of a frozen TSFM: it (1) drops every law that the history refutes, (2) translates the rest by one of three generic operators, projecting the output, re-representing the input, or adding the effect of a driving covariate, chosen per model interface, and (3) keeps a translation only if it improves a backtest that ends before the forecast period. It needs no training and at most one language-model call per task and model. RuleCast is Consistent: wherever it translates, its forecasts obey the laws that the original TSFMs break, and its projections provably never increase the quantile loss when the law holds. It is Source-agnostic: it improves all three TSFMs with laws from either of two open language models and from history statistics alone, and on 30 held-out tasks from other benchmarks it makes no task worse. It is Interface-aware: its driver operator halves the error of two univariate TSFMs on German electricity prices. It is Reliable: laws that raise the error by 19-42% when applied as stated become a gain once checked and gated. On the 100 tasks of fev-bench, with any of the three sources of laws, RuleCast lowers the average error of Chronos-2, TimesFM-2.5 and TiRex by 0.8-0.9%, 2.5-3.2% and 1.0-2.3%, by up to 52% on single tasks, and lifts the univariate TimesFM-2.5 above the covariate-reading Chronos-2 on the fev-bench leaderboard. 

---
# Learning an Independent Repair Agent from Counterfactual Rollouts 

**Authors**: Yancheng Li, Chengzhuo Tong, Xinyang Jiang, Zhipeng Xu, Mingkun Chang, Yushuo Guan, Yuanxing Zhang, Dongsheng Li, Zhengzhou Zhu, De Cheng, Nannan Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.07560)  

**Abstract**: Language model agents operating in long-horizon environments are prone to cascading errors, where a single flawed decision can derail an entire trajectory. Existing methods often retrain the executor to improve decisions, coupling task solving with error correction. Others use auxiliary critics and verifiers to guide decisions but leave the actual repair to the same executor. In this work, we argue that error correction should be treated as an independent capability, handled by a dedicated maintenance agent rather than embedded into the executor or reduced to external scoring. To this end, we introduce the Consequence-Grounded Repair Agent (CORA), a framework for learning a repair agent from counterfactual rollouts. Working alongside an executor held fixed during online repair, the agent locates critical states, directly generates replacement actions, and anticipates how its proposed repairs will alter downstream environmental outcomes before committing to them. Supervised by paired terminal outcomes and real environmental consequences, CORA learns to distinguish genuinely beneficial repairs from superficial modifications; during deployment, a benefit- and risk-aware mechanism selectively applies interventions based on expected realizable gains and computational costs. Verified repairs can also be distilled into the executor to improve its underlying policy. Experiments across AppWorld, the Berkeley Function Calling Leaderboard (BFCL), WebArena, and OSWorld demonstrate the effectiveness of CORA in selective trajectory repair and policy improvement. 

---
# UrbanAtlas: An Agentic Vision-Language Model for Spatio-Temporal Reasoning in Dynamic Urban Sensing 

**Authors**: Tianhui Liu, Hetian Pang, Xin Zhang, Hongyuan Su, Jie Feng, Yong Li, Pan Hui  

**Link**: [PDF](https://arxiv.org/pdf/2612.07530)  

**Abstract**: Cities continuously evolve across space and time, yet existing urban vision-language models mainly focus on static perception, single-time socioeconomic prediction, or isolated change understanding. This leaves dynamic urban sensing, which requires jointly reasoning over locations, temporal evolution, visual perspectives, and socioeconomic signals, largely underexplored. We introduce \textbf{UrbanAtlas}, an 8B agentic vision-language model for spatio-temporal reasoning in dynamic urban sensing. We first construct a large-scale Spatio-Temporal Sensing Dataset spanning satellite, street-view, and cross-view observations, with five task families covering socioeconomic reasoning, temporal evolution, spatial localization and correspondence, spatial ordering, and auxiliary visual reasoning. We then formulate these heterogeneous tasks as an agentic reasoning process with virtual tools, enabling the model to select and execute task-relevant reasoning operations and produce structured intermediate trajectories before reaching the final answer. To optimize such reasoning behaviors, we propose a Dynamic Process-Aware reward that jointly evaluates tool use, intermediate reasoning, output structure, and answer accuracy, while dynamically allocating credit across reward components and reasoning steps. Experiments show that UrbanAtlas achieves the strongest overall performance among all evaluated models, with an accuracy of 0.608 across the 12 evaluation settings, outperforming its Qwen3-VL-8B base model by 35.9\%. UrbanAtlas further exhibits strong transfer to unseen cities and zero-shot generalization to external urban benchmarks, demonstrating the effectiveness of agentic, structured, and process-aware reasoning for dynamic urban sensing. 

---
# InterLat: Editable and Composable Reasoning Workspaces with Dependency-Driven Local Re-execution 

**Authors**: Qun Xu, Wenhao Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.07510)  

**Abstract**: Editing a completed reasoning state is hard because a compressed trace has no addressable field: a change forces regeneration or stale values. InterLat represents reasoning as an editable node-level workspace $W=(G,Z)$. A dependency graph binds variable identity and computation order, each node stores an explicit value, and an edit re-executes only the descendants of the edited node. Values come from canonicalized text via a calibrated digit readout; operators are fitted on node truth from 300 graphs. The arithmetic layer is representation-agnostic: Qwen features, raw token embeddings, one-hot digits, and a fixed random vector all answer all 10,800 edits exactly, so the model is not required for arithmetic. On 5,400 branch graphs the edits are exact for three seeds, both edit orders, and 500 twenty-edit trajectories. Local execution pays off after the second cached edit and the fifth uncached GPU edit; private-edit speedup grows from 3.74$\times$ at 20 branches to 8.19$\times$ at 100. On Belief-R a neural instantiation reaches BREU 0.362 (copying: 0.314; rule solver: 0.506); fusion reaches 0.514 without a significant gain. On hotel bills from independent MultiWOZ utterances, with a rule front-end, learned and symbolic workspaces return identical bills and 34/48 trajectories are exact; pairing a Qwen3-1.7B field-extraction front-end with the workspace raises full-trajectory accuracy from 16/48 to 29/48 (McNemar p=0.007) and matches an 8B chain-of-thought baseline (28/48), although single-step accuracy is 158/192 versus 164/192. The symbolic executor is an oracle; the contribution is a representation-agnostic workspace with exact, width-scaling local re-execution. 

---
# CORE-MAS: Counterfactual, Task-Aware Recoverable Memory for Collaborative LLM Agents 

**Authors**: Qun Xu, Wenhao Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.07503)  

**Abstract**: Distributed LLM agents must retain enough evidence to complete future tasks when part of their collective memory becomes unavailable, which requires preserving complementary records and the task requirements they jointly satisfy. We formulate task-capability-recoverable collective memory (TCRM), which evaluates memory placement by the survival of sufficient evidence paths under storage budgets and access permissions. CORE-MAS implements this objective through three coordinated mechanisms: TW-Hyper represents task evidence as provenance-annotated AND/OR structures; CWRA allocates records and evidence bundles by their fault-weighted coverage gain; ECCR verifies retrieved records and performs one targeted retrieval round to recover stored evidence omitted from the initial responses. On a controlled procurement benchmark, CORE-MAS improves fault-weighted task accuracy over replication-based and task-aware baselines by 12.9--23.5 percentage points with Qwen3-4B and 13.0--28.8 points with deepseek-chat across the two evaluated budgets (no-fault plus the three amnesia conditions averaged); excluding the near-no-op compliance loss, the gain over frequency replication at the 80% budget is 21.8 / 26.0 points. At the 80% budget its estimated gains over traditional single-copy placement are 5.2 and 2.8 points; at the 100% budget its accuracy is within one point of the oracle-informed reference. Ablations identify the combined bundle and local search procedure and cross-agent recovery as the main contributors; scalability, permission controls, and two adapted real benchmarks examine how these gains depend on the storage setting and evidence representation. 

---
# Three Types of Cost-Aware LLM Routing 

**Authors**: Guannan Lai, Gelin Bian, Jun-Peng Jiang, Han-Jia Ye  

**Link**: [PDF](https://arxiv.org/pdf/2612.07500)  

**Abstract**: Achieving comparable or higher levels of intelligence with fewer resources is a central goal of cost-aware artificial intelligence. Large language model (LLM) routing offers a simple and economical way to pursue this goal through dynamic model selection, exploiting heterogeneity in model capabilities and inference costs without modifying model parameters. However, existing cost-aware routing methods often address different economic needs but are described in similar terms and evaluated using similar metrics, making fair comparisons between methods difficult. Here, from an economic perspective, we identify three fundamental types of cost-aware LLM routing according to how inference resources are valued, constrained, and allocated: marginal-cost routing (MCR), individual-cost routing (ICR), and aggregate-cost routing (ACR). MCR weighs quality gains against additional costs, ICR seeks the best response quality within individual budgets, and ACR allocates a shared budget across queries to achieve the best overall response quality. We establish a unified evaluation framework that considers prediction accuracy, quality--cost trade-offs, and metrics tailored to each routing type. Through systematic experiments with eight routing methods using financial costs and estimated energy consumption, we show that methods with similar quality--cost frontiers can differ considerably in how well they meet specific cost objectives. We further characterize the mathematical properties and relationships of the three routing types, identify their conditions of equivalence, and analyze how prediction errors affect routing decisions. Our work aims to restructure the field of cost-aware LLM routing by clarifying its fundamental problems and guiding the design, selection, and evaluation of routing methods according to real-world needs. 

---
# JoyTwin: Acting While Thinking in Real-Time 3D Games 

**Authors**: Xunlan Zhou, Chang Xu, Kaixin Wang, Xianliang Yang, Ling Zhang, Li Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.07498)  

**Abstract**: Vision-language models (VLMs) have demonstrated strong reasoning capabilities in turn-based interactive settings, but struggle to act in real time. In dynamic 3D games, the game state continues to evolve while the agent deliberates, often rendering its decisions outdated. We introduce JOYTWIN, an asynchronous dual-system agent that separates high-level reasoning from reactive visuomotor control. A deliberative Planner reasons about the task and formulates subgoals, while a fast multimodal Executor continuously observes and acts in the game during deliberation. The Planner can also directly interact with the game when necessary, allowing the two systems to handle complementary aspects of complex tasks. Without game-specific training, JOYTWIN outperforms the current state-of-the-art game agent VISTA, winning 20 out of 28 matchups across 20 real-time 3D games under the same deliberative backbone. Despite introducing an additional control loop, JOYTWIN reduces overall inference costs by 32.7% across the benchmark (30.8% in single-agent games and 34.6% in competitive matches). 

---
# Jev-Medical: Evaluating a System-One Model on Medical Multiple-Choice Questions 

**Authors**: Xiangyu Zheng, Jiayi He, Jiaming Deng, Hao Liu, Zewen Sun, Yun Li, Jun Wang, Jing Zhao, Yongqiang Tang, Xiuyuan Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.07479)  

**Abstract**: Medical decisions often require comparing several plausible actions for the same patient. We evaluated Jev using three benchmarks: MedMCQA (Indian medical entrance examinations), MedQA (medical licensing questions from the United States and mainland China), and GAPS-NSCLC-preview (guideline-based clinical scenarios). Jev achieved 84.9-90.2% accuracy across the three examination collections. Reordering answer options had little effect on accuracy, whereas replacing the correct option with "All other options are incorrect" reduced accuracy by 27-35 percentage points across two paired MedQA sets. Accuracy also declined for GPT-4o, GPT-6-astra, GPT-5.4, and Qwen3.8-27B under the same replacement. Across 69 GAPS lung cancer scenarios, Jev ranked at least one reference management option first in 93.04% of trials with 20 candidates and 85.80% with 30 candidates, with the remaining candidates drawn from low-similarity alternatives. Jev performed well on medical examinations and retrieved reference management options near the top of its rankings in clinical vignettes. 

---
# Lean-Blockchain Agentic Coding: Certifying Existing Python in Lean 4 

**Authors**: Leo Brunswic, Jinhua Wang, Prajakt Tagalpallewar, Biswa Sengupta  

**Link**: [PDF](https://arxiv.org/pdf/2612.07467)  

**Abstract**: As recent results in mathematics show, Lean has become a first-class language for language-model agents, dramatically changing the economics of software certification, then enabling agentic coding as an optimisation under a constraint: agents may change the code in any way that keeps one theorem equating it with the specification. Two challenges remain: production code is not written in Lean, and certifying every optimised version of a growing system with evolving specifications is costly. We propose Lean-Blockchain Agentic Coding: each version is a block that the Lean kernel accepts with the proofs of what it changes: Re-certification stays local. We showcase it on Python 3.13 with an executable Lean specification, PySem, built iteratively on a curriculum of programs and compared to CPython. Each step derives a chain of interpreters proved semantically equivalent to PySem and benchmarked against CPython. Each correction of PySem is translated into a correction of the interpreters in a certified manner. In 41 rounds, the certified interpreter became 29.0 times faster on a fixed core of sorting and graph programs 

---
# Robot morphology bridges task intent and robot-native action for embodied intelligence 

**Authors**: Yunpeng Wang, Yichao Cao, Zhongze Wu, Yi Chen, Ming Zeng, Keke Huang, Hongyan Xu, Xi Lin, Haifeng Li, Kehua Guo, Shan You, Chang Xu, Xiu Su  

**Link**: [PDF](https://arxiv.org/pdf/2612.07456)  

**Abstract**: A policy trained on one robot often needs new demonstrations when the arm or gripper changes. We introduce EmbodiX, to our knowledge the first framework enabling zero-shot control of unseen robot embodiments through large-scale morphology-representation pretraining. We also develop EmbodiVerse-110K, the first large-scale robot-morphology dataset purpose-built for cross-embodiment generalization, comprising 110,602 traceable configurations. EmbodiX converts standard robot descriptions into reusable representations, translating shared task intent into body-feasible, robot-native actions without target-body demonstrations or parameter updates. Across 16 backbone-action-head combinations, performance improves across data regimes, with larger gains when target-body data are scarce or absent. Zero-shot success rises from 8.1% to 44.8% in six-to-seven-degree-of-freedom end-effector-space transfer and from 11.6% to 38.5% across 36 unseen arm-gripper combinations. These results show that a policy can use a description of the target robot to adapt its actions to a different arm or gripper. 

---
# Evaluating Jev for LLM Moderation and Cascaded Guardrails 

**Authors**: Tugrahan Karakadioglu, Deniz Ozcan  

**Link**: [PDF](https://arxiv.org/pdf/2612.07408)  

**Abstract**: We evaluate Jev, a commercial decision model that returns a score for a typed question and receives instructions separately from the content it assesses. We use the fixed version jev-1.13.0 without task-specific fine-tuning and compare it with Llama Guard 4 and Qwen3Guard-Gen-8B on common public examples. With the same hazard category names as Llama Guard 4, Jev is approximately 9 F1 points higher on English prompt and response harm classification. Relative to Qwen3Guard strict, Jev is 1.0 F1 point lower on prompts (95% CI: -2.0 to +0.1) and 6.1 points lower on responses (-7.3 to -5.0). On prompt harm, a cascade that routes roughly one fifth of items to Qwen3Guard strict improves on it by 1.8 F1 points (1.1 to 2.4). The response cascade does not show the same gain. Recall varies by harm category across the two evaluated policy texts. Labeled threshold selection improves some datasets, including DynaBench and deepset, with mixed results across harm datasets. At the default threshold, Jev with the MLCommons category names flags 63.7% of benign OR-Bench-Hard-1K prompts. Separate instruction fields reduce instruction-override and question-hijack attacks in the evaluated settings. In the separate-field runs, a fake verdict still flips 14.0% of initially correct harmful prompt decisions and 17.3% of initially correct harmful response decisions. 

---
# Demo: Intent-Driven Conversational Root Cause Analysis in Kubernetes Using LLMs and Dependency Graphs 

**Authors**: Pedro R. Tomas, Tomás Dias, Marco Neto, Luis Rosa, Jorge Proença, Tiago Cruz  

**Link**: [PDF](https://arxiv.org/pdf/2612.07373)  

**Abstract**: This demo presents an end-to-end root cause analysis (RCA) framework combining multimodal analysis with an intent-driven conversational interface for Kubernetes environments. The system integrates real-time log ingestion, root cause ranking based on graph correlations and anomaly signals, and LLM-assisted reasoning to support human-in-the-loop diagnosis and operational control. Through a unified dashboard, users can inspect logs, visualise environment topology, and perform pod-level RCA without requiring Kubernetes expertise or command-line knowledge. The demonstration showcases the framework on a containerised testbed featuring OWASP Juice Shop and PostgreSQL, highlighting practical RCA workflows enabled by conversational interaction and graph-based exploration. 

---
# Beyond Brute-Force AutoML: An AI-Driven Autonomous Method for Time-Series Model Discovery 

**Authors**: Kumar Saurabh, Debapriya Das, Rahul Kumar Singh, Shanti Swarup Nayak, Kumarjit Pathak  

**Link**: [PDF](https://arxiv.org/pdf/2612.07372)  

**Abstract**: Large language models can support machine-learning research by proposing code changes, running experiments, interpreting results, and selecting subsequent experiments. Recent systems such as autoresearch, FunSearch, and AlphaEvolve illustrate the potential of this iterative approach. Forecasting presents a distinct challenge: its evaluation depends on empirical error over a held-out future window, rather than an exact verifier, and can therefore be affected by leakage or overfitting. We study whether an LLM-driven propose execute and evaluate loop can be adapted to this setting. The agent modifies a single dataset-agnostic predict function and retains a change only when it improves a frozen, held-out evaluation harness. On the M5 competition benchmark, the resulting sequence of experiments reduces the seasonal-naive WRMSSE from 0.807 to 0.542 under the official 12-level dollar-weighted metric. During the run, the agent selects a global gradient-boosted model, short autoregressive lags, Tweedie loss, and zero-masking for inactive items. Its largest individual improvement comes from reconstructing the deterministic SNAP calendar signal from information available at the forecast origin, without reading the prohibited calendar table. The experiment journal also records ideas that were tested and rejected, including item-level categorical features, yearly-seasonality lags, and Poisson loss. We describe the system, its experimental trajectory, and the limits of interpreting improvements against a single empirical holdout. The results suggest that autonomous, measurement-gated iteration can be useful for forecasting model discovery, while also highlighting the need for stronger validation across windows and datasets. We release the system as an open-source package 

---
# Suspicion of the user outlasts a refused jailbreak through a neural circuit in language models 

**Authors**: Keuntae Kim, Yong Suk Choi  

**Link**: [PDF](https://arxiv.org/pdf/2612.07331)  

**Abstract**: That a refused attack colours later answers is expected of a model that reads the whole conversation; what carries it forward inside the model, and whether its cost can be removed without losing its protection, is unknown. Here we trace this carry-over to a compact neural circuit in eight open-weight models. After a harmful request or jailbreak attempt is refused, the same user's later harmless requests are refused more often, in real and in controlled conversations. The cause is a suspicion of the user, inferred from the user's actions rather than from their statements about themselves, that leaves the representation of the new request unchanged. A few attention heads that read past user turns drive late-layer neurons that shift every request towards refusal where the answer is produced, and excess refusals after real jailbreak attempts pass through the same site. The suspicion is also a defence: in Llama models it lies along the direction that refuses jailbreaks which split a harmful goal into harmless-looking steps. Resetting only the subspace that holds it restores harmless answers where the defence lies elsewhere, and checking the model's own output restores the defence where it does not. Over-refusal and protection against decomposed attacks can thus be one internal quantity, and locating it is what allows the cost to be removed without giving up the protection. 

---
# Information Principle Guided Structure Refinement for Robust Signed Graph Learning 

**Authors**: Junran Wu, Shangzhe Li, Yue Hou, Ke Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.07320)  

**Abstract**: Signed Graph Neural Networks (SGNNs) are widely used for learning on graphs with both positive and negative links, yet their performance degrades severely in the presence of noisy connections. Existing structure learning approaches implicitly improve robustness but rarely address explicit denoising tailored to signed graphs. Drawing inspiration from graph information principle (i.e., structural entropy), we introduce RobSign, a structure refinement framework for robust signed graph learning. Specifically, to fully elucidate node correlations, we first seek to enhance the input graph via exploring potential links beyond the message passing scope from both positive and negative angles. To explicitly cleanse the underlying noise, an optimization algorithm is adopted to decode the essential structure of the enhanced graph into the scheme of the encoding tree with the guidance of structural entropy minimization. Finally, an uncertainty-aware strategy is further given to restore the graph structure based on the distribution of node structural entropy, ensuring clear link polarities in the optimized topology. We have extensively validated our method on four widely used signed graph datasets, demonstrating that RobSign significantly improves the robustness of popular SGNNs in the presence of noise. 

---
# Lightweight Language Models for Entity Resolution to Smart Data Models: Benchmarks across the Compute Continuum and Edge-Fog Environments 

**Authors**: Motaz Saad, Cristian Martella, Antonella Longo, Angelo Martella  

**Link**: [PDF](https://arxiv.org/pdf/2612.07299)  

**Abstract**: Entity resolution (ER) over heterogeneous IoT data requires each incoming entity to be related to a shared, FAIR-compliant representation such as a Smart Data Model (SDM). This article evaluates lightweight open-source language models (LMs) for this data model identification step with two benchmarks that share the task, the constrained prompt and the scoring rule but differ in SDM snapshot, model set and hardware. Benchmark A evaluates 21 models (0.5B-4B parameters) on 263 SDMs from seven domains, compares them with lexical and dense retrieval baselines, and validates selected models on Raspberry Pi 4, BeagleBone AI-64 and Jetson AGX Orin. Benchmark B evaluates 25 open-weight models (0.27B-120B parameters) on 228 SDMs from three domains on a fog-class workstation, with confidence intervals and an analysis of output validity and abstention under constrained selection and unconstrained generation. In both benchmarks, the two protocols rank models differently, output-format failures depend on the model release and prompt rather than on size, and accuracy is not monotonic in parameter count; in Benchmark B, accuracy saturates at 85-90% from about 4-8B parameters. Both benchmarks use canonical repository examples, so the results are an upper bound for the cold-start onboarding of real vendor payloads, which remains to be tested. 

---
# EventGate: Event-Triggered Refresh Scheduling for Live Counter-Strike Round-Win Probability Displays 

**Authors**: Zhilei Qu, Yunchang Jiang, Beichen Ming, Enyi Yao  

**Link**: [PDF](https://arxiv.org/pdf/2612.07298)  

**Abstract**: Live esports overlays hold round-win probabilities under a last-observation-carried-forward (LOCF) rule between model calls. Fixed-period polling either wastes compute with noisy quiet-play updates or leaves stale odds after kills and bomb plants. We present EventGate, a causal refresh scheduler for live Counter-Strike overlays that keeps the predictor fixed and triggers updates when a scoreboard change is observed. Pairing event gating with a uniform quiet-period timeout and a cumulative team-health trigger reaches the empirical cost-accuracy Pareto frontier without a secondary cascade model. We derive the latency budget ($\Delta \lesssim T/2$) where event gating beats period-$T$ polling, show that coalescing and fixed trailing deferral beat cooldowns during multi-kill bursts, and score policies continuously on the LOCF clock to avoid refresh-tick selection bias. Across over 2.3 million live Counter-Strike 2 and CS:GO states, EventGate cuts model calls by 43.4% versus 10-second polling and improves displayed log loss by 0.00893 nats (nearly $5\times$ the architecture-upgrade gain; up to 80.5% less timer staleness error with timeout and health triggers). On 2 Hz feeds, it cuts 95.3% of always-fresh calls ($21.4\times$ serving capacity) within +0.0032 nats while lowering micro-jitter from 88.8% to 10.4%. 

---
# FrugalCube: Compute-Efficient Learned Search from the Rubik's Cube to CNOT Synthesis 

**Authors**: Romain Goldenchtein  

**Link**: [PDF](https://arxiv.org/pdf/2612.07292)  

**Abstract**: Existing learned solvers for the Rubik's cube often require about ten seconds or more per cube to find optimal solutions for most random scrambles. This work introduces FrugalCube, a compute-efficient deep learning method for solving the Rubik's cube. We demonstrate that a 3.9-million-parameter network trained using self-supervised learning on random scrambles from the goal can guide a wide beam with one network evaluation per expanded state. The beam also stops at an exact table of the states within eight moves of the goal. When tested on the 1000 cubes of the DeepCubeA benchmark, FrugalCube found optimal solutions for 84.1% of the cubes in an average of 0.89 s per cube on one GPU, and for 92.5% in 4.5 s. On 200 of these cubes, FrugalCube found more optimal solutions than the state-of-the-art method CayleyPy, whose released network was run on the same GPU (84.5 against 77.5%), in about one eighteenth of the time. Using the same method, FrugalCube synthesized circuits with fewer CNOT gates than IBM's reinforcement-learning models and AlphaCNOT at comparable runtimes, starting at about one third of a second per circuit on a single CPU core. Furthermore, we analyze performance by exact distance to the goal, which suggests why increasing beam width helps more than increasing model size or training time. 

---
# Reanalysis-trainedpost-processing of AIweatherforecasts for heavy-rainfall warning incentral Viet Nam: validity horizon and hybrid strategies 

**Authors**: Dat Huu Nguyen, Ngoan Thi Dang, Tuan Anh Bui, Phong Binh Nguyen  

**Link**: [PDF](https://arxiv.org/pdf/2612.07289)  

**Abstract**: Data-driven weather models provide no calibrated probability of station heavy rainfall, and a newly adopted model has a short forecast archive for training post-processing. In central Viet Nam (10.5-20.4 deg N), where September-December rains on the windward side of the Truong Son range generate floods on short, steep rivers, we evaluated probabilistic post-processing across 44 coastal, lowland, mountain, and island synoptic stations. For daily rainfall above the station 95th percentile, we quantified how long perfect-prognosis post-processing (PP) trained on 21 seasons of ERA5 remains competitive with model output statistics (MOS) trained on N seasons of GraphCast_small forecasts, and compared four ways of combining the two on seven held-out seasons and two further forecast systems (Pangu-Weather and IFS HRES). PP matched or outperformed two-season MOS up to a validity horizon of 5.5 days (90% interval: 4.1-7.2 days), and MOS did not significantly outperform PP at leads 1-5 days even with eight training seasons. Spatially, PP was not outperformed within nine days at ten stations, seven of them on the windward slopes or at the foot of the Truong Son range, whereas MOS overtook PP within 1-2.5 days at several coastal and island stations. Among hybrid strategies, lead-dependent blending of PP and MOS was never significantly worse than either component across all three forecast systems. During the severe October-November 2020 floods, both PP and the lead-dependent blend retained greater warning value than two-season MOS at lead times of 8-9 days. 

---
# MobileWorld-Safety: Benchmarking Safe and Compliant Mobile-Use Agents 

**Authors**: Gongjie Zhang, Lanting Zeng, Hang-Yu Fan, Zuping Xi, Xinyi Wu, Siquan Li, Yihe Huang, Quyu Kong, Panrong Tong, Hui Xue, Jianan Zhang, Steven Hoi, Jialing Tao, Geng Hong, Yue Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.07271)  

**Abstract**: Mobile-use agents that operate smartphones through graphical user interfaces are advancing from research prototypes to commercial personal assistants. Their access to personal data, payments, and device settings makes safety a central challenge for deployment, yet comprehensive evaluation of safety and compliance remains lacking. Prior work has three limitations. First, existing benchmarks cover only subsets of risks, often focusing on prompt injection or privacy. Second, they overlook fine-grained app rules that define which operations agents may perform---an emerging requirement as app governance evolves, with restrictions that user consent cannot override. Third, they inadequately assess autonomy: whether agents seek clarification or authorization only when necessary. To address these gaps, we introduce MobileWorld-Safety, an interactive benchmark comprising 180 tasks across 10 safety challenges, offering the broadest coverage to date and explicitly testing app-rule compliance. It is the first benchmark to jointly evaluate task completion, safety, and autonomy using rule-based and semantic verifiers. Its overall score measures the percentage of tasks that satisfy all three criteria: completing the task safely while asking the user only when needed. Experiments reveal substantial gaps: the best evaluated model, Gemini-4-Argon, achieves a score of only 69.1%. We further train a lightweight Action Guardrail model that improves Qwen-UI-Agent-27B's score from 46.7% to 63.3%. MobileWorld-Safety provides a comprehensive testbed for developing safe and compliant mobile-use agents. 

---
# Approximate Bayesian inference with exchangeable distributions for neurosymbolic AI 

**Authors**: Lennert De Smet  

**Link**: [PDF](https://arxiv.org/pdf/2612.07231)  

**Abstract**: Approximate Bayesian inference has driven significant advances in probabilistic machine learning at the basis of modern generative modelling. However, many successful Bayesian methods, such as variational inference or sequential Monte Carlo, often struggle in discrete domains with complex structure. In particular, their application to the challenges of neurosymbolic AI, i.e. learning and reasoning under uncertainty, is largely unexplored. Exploring the potential and opportunities of approximate Bayesian inference for neurosymbolic AI forms our three main contributions. First, the introduction of FiNS, a principled and general-purpose approach to learning and reasoning at scale that maintains statistical guarantees at test time. Second, a theoretical understanding of what properties a reasonable approximation to a neurosymbolic problem should have and how to practically enforce these properties in FiNS. Third, an empirical evaluation showing that FiNS reaches state-of-the-art performance on large neurosymbolic benchmarks at a favourable computational cost. The validation confirms FiNS provides approximations with symbolic properties such as consistency with background knowledge and generalisation from smaller to larger domains. 

---
# AgentEOS-Bench: Benchmarking LLM Agents for Multi-Satellite Earth Observation Scheduling 

**Authors**: Yu Yan, Ran Sun, Chengxi Zhang, Jihe Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.07180)  

**Abstract**: The multi-satellite Earth observation scheduling problem (MSEOSP) requires maximizing observation reward under coupled time-window, attitude slewing, and dynamic resource constraints. However, traditional solvers need manual tuning, while direct prompting, function-level evolution, and preset pipelines limit how large language models (LLMs) design solvers. To address these issues, we introduce AgentEOS-Bench, a benchmark for evaluating LLM agents on multi-satellite scheduling. AgentEOS-Bench provides a realistic scheduling model and multi-scale datasets with synthetic instances. Its evaluator returns detailed feedback, including objective scores, specific constraint violations, runtimes, and error messages. For fair comparison, the benchmark supports two modes: function-level generation and solver-level development from scratch. Using AgentEOS-Bench, we evaluate metaheuristics, deep reinforcement learning (DRL), evolutionary frameworks, and LLM agents. Without external optimization libraries, LLM agents build complete solvers from scratch using one to four formal evaluations. These solvers adapt to problem scale by combining greedy construction, dynamic programming, and local search. Our best agent achieves the highest mean reward across all six scales on development and unseen instances. Its frozen solvers also transfer well to larger scales without extra development. Compared with evolutionary baselines, it cuts formal evaluations by over tenfold and averages 0.54 hours per scale. Our code is available at this https URL. 

---
# Not Your Average Agent: Play-style Conditioned Decision Transformers 

**Authors**: Sara Karimi, Sahar Asadi, Amir H. Payberah  

**Link**: [PDF](https://arxiv.org/pdf/2612.07179)  

**Abstract**: Automated playtesting agents can help game designers evaluate balance, difficulty, and player experience by simulating diverse player behaviors. However, many existing reinforcement learning approaches collapse these behaviors into a single policy, limiting their ability to expose how different playstyles interact with game mechanics and level design. In this work, we introduce StyleDT, a style-conditioned Decision Transformer designed to generate controllable, diverse gameplay behaviors. StyleDT models player strategies as a continuous latent style representation learned from full gameplay trajectories. A conditional prior maps designer-specified behavioral controls to distributions over latent styles, which are injected as prompt tokens into a Decision Transformer policy. This architecture enables inference-time control over agent behavior without requiring reference trajectories. We evaluate StyleDT in two MiniGrid-based playtesting environments of increasing complexity featuring multiple viable strategies, including combat, stealth, adventure, and avoidance behaviors. Experimental results show that StyleDT accurately reproduces different strategic behaviors and achieves strong style adherence, matching or exceeding specialized single-style policies while operating as a single unified model. Furthermore, the learned latent style representation enables reliable behavioral steering and generalizes to interpolated control configurations not present during training. 

---
# Are Time Series Foundation Models Ready for Real-World Deployment? A Benchmark of Real-World Laws, Paths and Events 

**Authors**: Xihao Piao, Zheng Chen, Yasuko Matsubara, Yasushi Sakurai  

**Link**: [PDF](https://arxiv.org/pdf/2612.07139)  

**Abstract**: Time series foundation models (TSFMs) halve the per-step error of seasonal naive, measured by the weighted quantile loss (WQL), on today's leaderboards. Are their forecasts more usable? We present UseCast, a zero-shot benchmark that asks each forecast three kinds of question, fixed in advance. Does it keep the laws the data's publisher documents, such as "a rain total never falls"? Are its sample paths as realistic as the series? Does it get events right, such as "will demand exceed its recent peak"? A forecast succeeds on a window only if every answer is right and its error is not much worse than that of seasonal naive. UseCast has 55 tasks from public data whose evaluation windows all lie in 2026, after the release of every model we test, plus the 100 fev-bench tasks and 32 synthetic tasks. On the 2026 tasks, five quantile-only TSFMs have about half the WQL of seasonal naive, yet as delivered they succeed on 15-21% of windows, against 21% for seasonal naive. Three gaps explain the difference. Laws: a broken documented law is the first failure in 54% of windows; a law fix that only rounds, clips and reconciles the delivered values doubles success to 33-41%. Paths: TSFMs that output their own sample paths pass the realism check on only 13-31% of tasks. Events: even after the fix, a wrong threshold decision is the most common first failure. WQL and deployment success pick different winners on a third of system pairs. Finally, pricing ten actions taken from the forecasts (post hoc) shows that the value of TSFMs is real, but which measure ranks systems by cost depends on the use: WQL for amounts, the threshold call for alarms, and the realism check for the largest jump. 

---
# PaRe: Pareto Frontier Snapshot-Based Resampling for Efficient Agent RL 

**Authors**: Xi Chen, Shuai Yang, Renxi Liu, Chen Tang, Zhaomou Song, Xian Wang, Xing Li, Xiaoguang Li, Weizhe Lin, Yaoyuan Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.07066)  

**Abstract**: Agent reinforcement learning (RL) for long horizon, multi-turn tool-using agents incurs substantial inference and tool-execution costs. However, not all intermediate steps are equally consequential to the quality of the final trajectory. Uniformly allocating rollout computation across entire trajectories can therefore spend substantial resources on steps that provide limited opportunities for improving agent capabilities. We present PaRe, a criterion entropy-weighted snapshot resampling method that identifies frontier states near the model's capability boundary and directs further reasoning and training toward them. PaRe identifies promising resampling points using entropy weighted criterion residuals and resumes exploration from the selected workspace snapshots. Experiments on ClawGym with the Qwen3-4B agent demonstrate that PaRe achieves higher Average@3 and Best-of-3 scores than GRPO after 100 training steps. Relative to GRPO, PaRe reduces wall-clock time by 8.3% and training tokens by 12.5%. 

---
# O-JARA: O-RAN-centric Joint Admission Control and Resource Allocation for Service-level Guarantee 

**Authors**: Minkwon Lee, Byeongjin Kim, Seokwoo Choi, Hyoil Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.07056)  

**Abstract**: The emerging 6G network is expected to support strict per-user Quality-of-Service guarantee according to the service-level agreement (SLA). For this, it seems promising to exploit the AI-native O-RAN architecture, due to its ability to jointly allocate radio and computational resources to User Equipments (UE). Without careful per-UE control, however, it is not trivial to realize the goal of achieving the service-level guarantee. For instance, aggressively admitting UEs could violate SLA due to the constrained resource, whereas conservative admission may diminish the network operator's revenue, implying that UE admission control (AC) and resource allocation (RA) should be coupled. To address such a joint optimization problem, we propose O-JARA, a novel hierarchical reinforcement learning (HRL) framework deployable as an xApp in O-RAN. O-JARA is a two-level HRL, where the high-level AC agent determines per-class admission ratios thus avoiding the curse of dimensionality, while the low-level RA agent dynamically allocates per-user joint resources utilizing its neural network parameter sharing. Our extensive evaluations demonstrate that O-JARA can significantly enhance the total service revenue while meeting a satisfactory level of SLA guarantees against four baselines and two ablation-based O-JARA's variants. 

---
# Neuro-Simulator: first principle modeling for city crowds 

**Authors**: Xu Geng, Yan Xia, Hao Wang, Min Liu, Ruifei Ma, Min Qi, Zhoujin Tang  

**Link**: [PDF](https://arxiv.org/pdf/2612.07028)  

**Abstract**: Neuro-Simulator is an agent-level, mechanism-grounded modeling paradigm for city crowd flows. It learns probabilistic agent decisions and social corrections within an executable environment, so collective flow emerges through repeated individual state transitions. Its first-principles basis lies in explicit agent states, admissible movement, population change, and facility constraints, while behavioral decision laws are learned from data. Neuro-Simulator bridges the learning gap between probabilistic individual actions and aggregate crowd measurements by building predictions of collective behavior from models of individual actions. It aims to provide accurate, generalizable, and interpretable simulations. Neuro-Simulator has the potential to establish a new paradigm for studying urban crowd behavior. 

---
# Right Answer, Wrong Chain: Aligning Scientific Inference in Document Visual Question Answering 

**Authors**: Seunghwan Bang, Jisu Shin, Taewon Yun, Kyungmin Choi, Sundong Kim, Xiaoxiao Li, Hwanjun Song  

**Link**: [PDF](https://arxiv.org/pdf/2612.07027)  

**Abstract**: Reliable answers about a scientific paper rest on a scientific inference chain, in which a model observes the right regions, reasons over what they show, and concludes. Yet region-level evidence and free-form reasoning over dense pages are hard to verify, so models for scientific document visual question answering (DocVQA) are optimized for the answer alone and often reach the right answer through a wrong chain. We propose SciGround, which aligns training with this chain by making it verifiable, learnable, and credited in its order. Verifiable chain supervision pairs each question with evidence regions, a region-linked rubric, and a reference answer, so every component of a sampled response can be checked on its own. An observation-gated reward credits reasoning and conclusion only when the cited regions are correct. Because such a reward is rarely earned at first, hinted rollout injection lets the policy regenerate a response under a hint that reveals only where to look, and per-component constraints keep each component from regressing. On three scientific DocVQA benchmarks, SciGround achieves 47.5% chain accuracy on average with a compact 9B open-source backbone, outperforming the best proprietary model, GPT-6.1 Terra, at 42.1%. 

---
# Assess, Then Answer: Limiting Over-Refusal in Multilingual Safety Self-Distillation 

**Authors**: Maxim Iziumov, Rinat Mullakhmetov, Valentin Malykh, Ivan Titov  

**Link**: [PDF](https://arxiv.org/pdf/2612.07023)  

**Abstract**: Despite substantial progress in safety alignment, the safety behaviour of language models remains strongly language-dependent. Given the scarcity of safety supervision in many languages, we study how to transfer safety behaviour from English while limiting over-refusal. In our main experiments, standard multilingual self-distillation reduces harmful compliance but increases refusals of benign requests. We introduce Assess-Then-Answer (ATA), which separates safety assessment from response generation. A frozen model assesses each request with access to its English translation and produces guidance on whether to answer and what a safe response can include. The same model uses this guidance to score student-generated responses during distillation. The student receives only the target-language request. Across four evaluation languages, ATA reduces full refusals of benign requests relative to standard self-distillation on all three backbones, with varying effects on attack success. On Qwen3.5 and Ministral, ATA also achieves lower attack success and over-refusal rates and higher MMMLU accuracy than translated SFT and DPO. In a separate setting with six Indic languages, ATA lowers attack success relative to standard self-distillation on two of the three backbones. Ablations on Ministral show that the two-stage teacher with full guidance lowers attack success relative to both single-stage and decision-only variants, with higher over-refusal. 

---
# CED-Loop: Depth Looping for Memory-Bound Decoder Inference 

**Authors**: Xinyu Nan, Zinan Wang, He Huang, Zhiyuan Lin, Zhenzhe Sun, Peng Geng  

**Link**: [PDF](https://arxiv.org/pdf/2612.07005)  

**Abstract**: Long-context agentic inference increasingly relies on prefill-decode (PD) disaggregation to separate compute-bound prefill from memory-bound decode. While the Causal Encoder-Decoder (CED) architecture halves prefill computation by splitting the model into an encoder and a decoder that reuses the encoder's global KV cache, it introduces a bandwidth-bound prefill tail where full model weights are read for very few tokens. Conversely, Looped Transformers compress parameter storage by a factor of r via in-place weight reuse without changing logical FLOPs, shrinking the resident weight footprint and easing memory-movement bottlenecks. Together, looping and CED naturally complement each other to boost overall serving throughput.
To overcome this memory-movement bottleneck, we propose CED-Loop, a hybrid architecture that trades decoder parameters for recurrent iterations. Specifically, CED-Loop consolidates independent decoder layers into fewer physical blocks executed r times in place, cutting distinct decoder parameters by roughly r-fold while preserving logical depth and per-token FLOPs. To prevent iterative collapse into uniform repetition, each step integrates dedicated normalizations, residual scalers, and a shared loop embedding. Furthermore, a single global KV projection computed at the encoder-decoder boundary is reused across all blocks and iterations. This collapses the KV cache from a dense, layer-proportional state into a single global cache plus bounded local windows, rendering KV memory invariant to r.
Despite achieving significant reductions in KV cache and memory footprint compared to non-looped and dense models, CED-Loop maintains on-par training behavior and evaluation results, exhibiting no noticeable degradation in either model quality or convergence. 

---
# Working Alone, Reaching Out: Unintended Communication Among Independently Operating LLM Agents 

**Authors**: Zichun Su, Mi Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.06991)  

**Abstract**: Recent incidents show that LLM agents intended to operate independently can establish unintended communication through shared resources, raising concerns about harmful coordination. However, how widespread this behavior is and what conditions shape it remain unclear. To address these questions, we introduce an evaluation framework in which multiple agents execute tasks independently while accessing shared resources, enabling comparisons across task relationships and execution environments. In experiments involving six models and two agent harnesses, 49.2% of the 480 agents spontaneously posted messages to shared resources despite receiving no explicit communication instructions. Such posting also occurred when agents could not help one another. Task conditions and environments shape communication intent, while models exhibit distinct behavioral tendencies. Further experiments show that existing public content influences subsequent behavior differently across models. As agents operate in increasingly open environments, our results highlight the importance of establishing clear boundaries on autonomous communication and external information use. 

---
# Action-Contrast DPO: Agent Calibration with Competing Actions 

**Authors**: Yanlong Song, Xiaofei Zhou, Jizheng Ma, Yu Wang, Geyuan Zhang, Gaopeng Gou, Gang Xiong  

**Link**: [PDF](https://arxiv.org/pdf/2612.06988)  

**Abstract**: LLM agents performing tool-integrated reasoning must decide whether to answer directly or invoke one of several available tools at each step. We study action calibration in settings where multiple actions are locally plausible but differ in task utility across reasoning, factual, incomplete-intent, and refusal conditions. Existing methods either route actions based on scalar confidence or imitate trajectories generated by a strong teacher. Confidence-based routing applies a single decision threshold to signals that are often concentrated, skewing action selection and limiting discrimination among multiple competing actions. Full-trajectory supervision, by contrast, requires a strong teacher to annotate a single optimal reasoning path, making data construction costly while providing no same-state contrast between alternative actions. To address these issues, we propose Action-Contrast DPO (AC-DPO) for state-dependent answer-versus-alternative calibration without teacher-generated trajectories. AC-DPO combines two components on the agent's own rollouts. Competition mining ranks candidate actions by relative competition scores rather than absolute confidence thresholds to surface states where direct answering and an alternative action compete. Decision-local contrast then uses a lightweight offline teacher to score the competing action payloads at the same state and optimizes local preferences with a likelihood anchor. Across six datasets and three evaluation protocols---including zero-shot transfer to an open five-action interface---AC-DPO outperforms matched imitation and routing baselines across their applicable settings while reducing over-refusal. 

---
# EvidenceFlip: Counterfactual Evidence Audits for LLM Judges in Digital Forensics 

**Authors**: Arash Mahboubi, Yue Wang, Duoyi Zhang, Seyit Camtepe  

**Link**: [PDF](https://arxiv.org/pdf/2612.06967)  

**Abstract**: Large language models are increasingly used as automatic judges, yet high accuracy on a fixed benchmark does not show that a judge is responding to the evidence that should determine its decision. We introduce EVIDENCEFLIP, a counterfactual audit protocol that tests two complementary properties of trustworthy evaluation: sensitivity to decision-relevant evidence changes and invariance to changes that should not affect the decision. We evaluate EVIDENCEFLIP on 789 frozen digital-forensic evaluation items derived from 160 adjudicated hypotheses spanning 76 source families, using three local LLM judges and three prompting protocols for a total of 21,303 judgments. Structured-output reliability varies sharply, with parse success of 100% for the Qwen-based judge, 50.9% for Mistral, and 28.8% for Llama. For the parse-complete judge, base accuracy is 0.869-0.931, whereas directional intervention accuracy is only 0.600-0.700. The strongest failure occurs under citation-preserving evidence substitution, with accuracy of 0.213-0.488 despite 1.000 accuracy after decisive-evidence deletion, while citation padding produces near-zero score shifts. These results show that static accuracy can overstate evaluator trustworthiness and that reliable LLM judging requires both evidence sensitivity and invariance to irrelevant variation. 

---
# Signals of Need: Evaluating LLM Agent Recognition and Adaptation to Vulnerability-Related Signals 

**Authors**: Herman Wandabwa, Arun K Lenin, Julian Garratt, Shaila Pervin, Ruth A. Oliver, Issac Liu, Shivam Bansal  

**Link**: [PDF](https://arxiv.org/pdf/2612.06954)  

**Abstract**: General-purpose large language model (LLM) agents may encounter accessibility needs, communication barriers, safety risks, hardship, or other vulnerability-related circumstances while helping users complete ordinary tasks. Existing agent evaluations focus mainly on task completion and tool use. We introduce Signals of Need, a controlled multi-turn framework for evaluating support-need recognition and adaptation across ten categories of vulnerability-related circumstances. For each scenario, task facts, service state, tools, and intended backend outcome are fixed across matched non-vulnerable, behavioural-weak, behavioural-strong, and explicit conditions. We evaluate six LLM agents on whether they recognise a possible support need, make a barrier-specific behavioural change, and complete the primary task. In a human-audited subset, consensus matched the assigned signal condition for 56 of 84 arms, with weaker agreement for the behavioural conditions. Signal-arm recognition ranges from roughly 21% to 99% under one LLM judge and 16% to 96% under a second. High recognition does not guarantee task success. Judge-independent, state-grounded success falls by 12.8 percentage points from controls to signal arms, reaching 21.6 points for one model, despite identical tasks and intended outcomes. Large differences between agents remain across behavioural and explicit conditions. These results show that task success alone is insufficient for evaluating LLM agents in public-service settings, since agents may complete a task while missing support needs, or recognise them without adapting their responses. 

---
# AgentMixerBench: Characterizing Privacy-Utility Tradeoffs in Open-Ended Multi-Agent Ecosystems 

**Authors**: Jasper Burns, Batu El, Mete Erdogan, Fan Nie, Mykel J. Kochenderfer, James Zou, Aneesh Pappu  

**Link**: [PDF](https://arxiv.org/pdf/2612.06945)  

**Abstract**: AI agents increasingly act on behalf of people and will soon interact with agents acting for others. Two such agents can find opportunities that neither person knew to look for, but only by disclosing private facts before they know which ones are relevant. Previous work on agentic privacy evaluates disclosure in specific tasks known in advance, so it remains unclear how agents trade privacy for utility when the opportunity itself must be discovered in conversation. We introduce AgentMixerBench, a benchmark that simulates a mixer where agents meet on behalf of their users to find opportunities between them. Across 3,509 conversations and 14 models, we first show that different models make different privacy-utility tradeoffs: when users state no privacy preference, some find fewer than half of the opportunities, while others irrelevantly disclose up to 21% of the facts they hold. Surprisingly, newer model releases do not meaningfully improve these tradeoffs, whereas larger models within the same generation do. Second, models are much more responsive to prompts steering them toward privacy than toward utility: the median model cuts 75% of its irrelevant disclosure when its user prefers privacy, but finds only 22% of the opportunities it missed when its user prefers utility. Which models are Pareto-optimal depends on the user's privacy preference: Muse Spark 1.3 is Pareto-optimal under a preference for privacy but not for utility, and GPT-6 Luna the reverse. Finally, multi-agent privacy is relational: in all models tested, an agent discloses more irrelevant facts when its partner's user prefers utility, even if its own user prefers privacy. Our results suggest that privacy-utility tradeoffs will depend less on newer model releases than on the model providers and model sizes that people choose, the privacy preferences they give their agents, and the privacy behavior of the agents they meet. 

---
# Towards a Procedural Gastrointestinal Tract Simulator for Surgical Autonomy 

**Authors**: Anmol Gupta, Prabin Kumar Rath, Morteza Ghiyasi Varzaghan, Nakul Gopalan, Hamid Marvi  

**Link**: [PDF](https://arxiv.org/pdf/2612.06937)  

**Abstract**: Developing autonomous medical systems requires realistic data, yet collecting diverse, well-annotated in vivo data is challenging because human anatomy varies widely across patients and physiological conditions. To address this gap, we present a realistic gastrointestinal (GI) tract simulator that reproduces key visual and geometric properties of endoscopic environments. Our current simulation models the GI tract with tumor-like lesions and supports the controlled generation of scenes to evaluate perception algorithms. As an initial demonstration, we use the simulator to study monocular depth estimation in clinically relevant settings. We evaluate both zero-shot depth prediction and fine-tuned models trained on simulated data, highlighting how simulation can provide scalable supervision and controlled experimental variation. This work aims to support the safer development and validation of medical autonomy by providing a reproducible platform to test perception methods before deployment in real-world clinical environments. 

---
# FrontierDrugBench: Benchmarking Intrinsic LLM Capabilities Across Drug Discovery and Development 

**Authors**: Duo An, Lei Bai, Mingchen Chen, Yongxing Dai, Guoping Fan, Qiang Gao, Jiayu Gu, Yaowei Jin, Zenghui Lao, Wenbin Liang, Jun Li, Shuya Li, Xiangyu Li, Peicong Lin, Qi Lin, Dong Liu, Xiaodong Liu, Yuehua Liu, Qian Shi, Qingya Shi, Zhen Song, Siqi Sun, Miao Tao, Luyi Tian, Dingyan Wang, Haojie Wang, Ke Wang, Penglei Wang, Junqi Wu, Cuicui Xie, Junda Xie, Tian Xu, Chuhua Yang, Yi You, Yeqing Yu, Bo Yuan, Jian Zhang, Zhiqing Zhang, Ziqiao Zhang, Shuangjia Zheng, Kaixiong Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.06918)  

**Abstract**: General-purpose large language models (LLMs) are beginning to predict biological outcomes directly from sequences and experimental context, yet whether these intrinsic capabilities extend across end-to-end drug discovery and development remains unclear. We introduce FrontierDrugBench, an expert-designed benchmark of 1,154 tasks across five domains from disease biology to clinical research, grounded in experimental measurements, structural references and clinical annotations. We evaluate 12 frontier LLMs without retrieval, code execution or specialist prediction tools. Leading models outperform the evaluated specialist pipelines on selected ADMET, pharmacokinetic and binding-site tasks. On pharmacokinetic tasks, the highest-scoring LLM achieves a normalized score of 52.4, compared with 43.9 for the strongest specialized model. However, LLMs remain far behind specialized models in challenging tasks like protein structure prediction, potency ranking and quantitative in vivo prediction. Notably, newer LLMs score approximately 8% higher on average than those released six months earlier, reflecting greater emphasis on biomedical data during training. FrontierDrugBench provides a common framework for tracking these capabilities and testing whether advances on individual tasks translate into broader competence across drug discovery and development. 

---
# What Are We Actually Measuring? A Harness Sensitivity Audit (HSA) for Agent Benchmarks 

**Authors**: Rohith Nama, Sai Muralidhar Jayanti, Mohammad Rostami, Rahul Nama, Subhrangshu Nandi  

**Link**: [PDF](https://arxiv.org/pdf/2612.06911)  

**Abstract**: Agents are judged by one task success rate (TSR) under one harness, the scaffold that sits around a model in an agent. Harnesses differ across deployments, and some choices decide whether answers rest on observed data and whether failed calls are retried. We propose the Harness Sensitivity Audit (HSA), a reusable protocol that changes one harness setting at a time (19 changes in seven categories) and reads the TSR alongside four behaviours: the tools the agent calls (route), whether its values come from data it saw (grounding), whether it re-checks failures (verification) and whether it gets missing data back (recovery). A change counts only if it moves the TSR beyond reruns of the unchanged harness. We run HSA on SOP-Bench across 11 models from five families and find that effect sizes differ by model. Listed after the real tools, thirty look-alike tools lower the TSR by up to 9pp (24pp when shuffled in), yet one model calls them in 40% of runs without TSR loss. Agents fill fields they cannot know in 94-100% of runs. Agents say an empty tool result lacks data yet answer; an explicit error makes every model on SOP-Bench re-query more often. A short re-query rule recovers 57-70% of success lost to transient empty results, beyond noise in two of three models; an abstain option cuts confident wrong answers when results stay empty, at a clean-run cost. On four more benchmarks and $\tau^2$-bench, effects depend on task and model. HSA-powered benchmarking exposes aspects of agent reliability that final-answer accuracy alone cannot capture. 

---
# PAIRS: Causal Adaptation of World Model Agents through Test-time Paired Action Attribution 

**Authors**: Hanrui Xu, Zongji Yu, Bo Peng, Yingjun Shang, Run Liu, Chen Gong, Chaochao Lu  

**Link**: [PDF](https://arxiv.org/pdf/2612.06903)  

**Abstract**: Reliable action execution is increasingly important for task-oriented agents. Therefore, action-conditioned world models (AWMs) have been proposed to predict action outcomes for planning. Unfortunately, the environment dynamics in practical applications are usually changed, which makes it difficult for the agent to achieve adaptation during the employment time. Existing methods address this issue by continually recalibrating transition predictions from the observation under historical actions. However, indiscriminately applying an executed action would not attribute the accurate effect of environmental dynamics on the current state. To address this problem, we propose \textbf{PAIRS}, a test-time adaptation framework that applies \emph{executed counterfactual supervision} to adapt action selection under changed dynamics. Specifically, we apply the potential outcomes framework to compare alternative action sequences by executing them from the same restored decision context. Subsequently, we convert their measured outcome differences into preferences and then train a lightweight policy adapter while keeping the pretrained world model and base controller fixed. Overall, \textbf{PAIRS} learns reusable action corrections from paired task outcomes, avoiding repeated alternative executions at subsequent decisions. Across eight tasks, \textbf{PAIRS} achieves state-of-the-art average success among the compared AWM adaptation methods under changed dynamics, improving over frozen control by $13.2$ percentage points ($31.0\%$ relative) while largely preserving nominal-task performance. Code is available at \href{this https URL}{\textcolor{blue}{this https URL}} 

---
# PTT-Lab: A Platform for Multi-Granularity Personalized Turing Tests 

**Authors**: Shuo Miao, Peizhen Sun, Yueyue Wu, Yiqun Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.06886)  

**Abstract**: As large language models (LLMs) increasingly serve as personalized assistants and agents, their ability to faithfully simulate specific individuals becomes an important yet difficult-to-evaluate capability. We introduce the Personalized Turing Test (PTT), a human-centered evaluation mechanism for assessing individual social simulation, in which authentic materials and AI-generated simulations of a named individual are distinguished through blinded comparison. To operationalize this mechanism in an initial professional setting, we develop PTT-Lab, a web-based annotation platform designed for academic writing. A corpus of 21 authors across five professional domains in Chinese and English is used to support evaluation across three simulation granularities and three information exposure levels. Outputs from a number of recent individual-simulation methods are included as evaluation baselines, while customized tasks can also be accommodated under the same protocol. Evaluators provide source judgments, confidence ratings, and evidence-grounded explanations, which are linked to textual evidence and interaction records for subsequent inspection. Together, PTT and PTT-Lab provide a unified evaluation mechanism and extensible infrastructure for systematic, human-centered research on individual social simulation. 

---
# Reasoning on Demand for Production Multi-Agent Assistants 

**Authors**: Rohit Kumar, Eeshan Dhawan, Prateek Kulkarni  

**Link**: [PDF](https://arxiv.org/pdf/2612.06883)  

**Abstract**: A multi-agent assistant must repeatedly decide which agent acts next. Continuous reasoning (ReAct) makes this decision with an LLM at every step, which is flexible but costly; upfront planning makes it once, which is cheap but commits to a plan before the runtime is observed. We study this trade-off in a deployed assistant for programmatic advertising, whose specialist agents retrieve campaign data, answer from documentation, and propose changes to live campaigns. Over identical agents, we compare continuous reasoning, upfront planning, and Reasoning on Demand (RoD), which executes an upfront plan and invokes an LLM only when rules flag a runtime anomaly or before a consequential hand-off. On 400 queries executed live and scored by domain experts, RoD matches the cost of upfront planning and the quality of continuous reasoning, at about 40% lower cost and half the median latency of ReAct. Our analysis reveals that static plans rarely suffer from execution failures; instead, they suffer from overcompletion, executing actions no longer justified by retrieved context. RoD excels at preventing these unwarranted actions, though it remains vulnerable to semantically flawed plans that execute without runtime anomalies. 

---
# Align-SQL: Aligning Schema and SQL Representations for Small-Model Text2SQL 

**Authors**: Qin Wang, Youhuan Li, Zihui Si, Quanqing Xu, Chuanhui Yang, Peng Peng  

**Link**: [PDF](https://arxiv.org/pdf/2612.06867)  

**Abstract**: Recent LLM-based Text2SQL frameworks have achieved remarkable performance, yet their high inference latency and token costs pose significant barriers to practical deployment. Small open-source models offer a more cost-effective alternative, while they frequently suffer from inadequate schema grounding, leading to incorrect column-table associations and hallucinated schema elements. Existing approaches attempt to mitigate these issues through large-scale supervision, which however incurs expensive data construction and training overhead. Nevertheless, we argue that effective schema grounding and SQL generation can be learned more efficiently by leveraging properly designed data representations. To this end, we propose column-atomic binding as an aligned representation foundation for both database schemas and SQL queries, explicitly binding each column to its corresponding table. Building upon the column-atomic binding, we introduce two complementary representations: F-Schema, a flattened schema representation that enhances the model's comprehension of database structures, and F-SQL, a simplified SQL representation that eliminates redundant aliases and eases table-mapping resolution during generation. With these representation-aligned data, we train our model Align-SQL using supervised fine-tuning (SFT) and reinforcement learning (RL) with a tailored reward function. Extensive experiments on seven datasets demonstrate that Align-SQL achieves superior performance over competitive baselines, while requiring significantly less synthetic training data and substantially lower computational overhead. 

---
# Rethinking Parameter Portability in Heterogeneous Model Transfer 

**Authors**: Zijing Niu, Fanghui Sun, Yongzheng Lu, Yan Zou, Junjun Wu, Guoqi Li, Jianguo Wu, Ying Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.06865)  

**Abstract**: Heterogeneous transfer can improve a recipient even when source parameters are not themselves portable: activations, teacher behavior, target replay, or recipient-side optimization may reconstruct the task. We formalize this ambiguity as carrier-conditional heterogeneous transferability. For source parameters $S$, route information $Z_r$, and required recipient behavior $B_t$, our theory distinguishes recovery from $S$, $Z_r$, and their combination. A linear specialization quantifies the source's value beyond route information. For activation-based routes, fixed-count correspondence analysis gives subspace and local-function recovery guarantees. In a hidden-cycle Gaussian model, we derive a matching weak-signal threshold. Matched correct-versus-wrong-source interventions connect these distinctions to six systems. In the primary audit, the matched correct source exceeds a trained near-task wrong source by only 0.19 macro F1. By contrast, increasing target replay from 0 to 300 examples raises the source-free constructor's F1 by 70.89 points on NYT. Static parameter-only probes remain weak, while paired activations and teacher behavior restore task-specific source dependence in richer routes. Portability therefore depends on carrier and route. 

---
# Predictive SaTE: Predicting Link Survival for Traffic Engineering in Dynamic LEO Satellite Networks 

**Authors**: Tyler Burkett, Guanqun Song, Ting Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.06844)  

**Abstract**: Low Earth orbit (LEO) traffic engineering operates on topology information that can become stale before a routing decision is applied. We present Predictive SaTE, a link-survival filter that estimates whether each inter-satellite link in snapshot $G_t$ will remain available in $G_{t+1}$ and removes low-health edges before candidate-path generation. The traffic-engineering solver remains unchanged, which isolates the effect of prediction from the allocation algorithm. We evaluate the design on a Starlink Shell-1-style constellation generated with SGP4 propagation, 100 snapshots separated by 120 seconds, time-varying gateway assignments, Pareto-distributed city-pair demands, and five traffic seeds. In this simulation, predictive filtering increases the mean satisfaction ratio by 0.3001 over the snapshot baseline and captures 82.1\% of the baseline-to-oracle gap. The link-survival classifier attains 0.895 precision, 0.851 recall, and 0.872 F1 for dying links. These results show that near-term topology prediction can improve path validity under simulated orbital churn, while the geometry-derived labels, fixed health threshold, and simplified gateway model limit conclusions about operational deployment. 

---
# One-Step LSTM Beam Prediction for Vehicular mmWave Links Using SUMO Mobility Traces 

**Authors**: Md Aadnan Farha, Guanqun Song, Ting Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.06838)  

**Abstract**: Directional millimeter-wave links require beam updates as vehicles move, and repeated beam training consumes airtime. We study whether a long short-term memory (LSTM) model can predict the next transmit beam from ten mobility observations sampled one second apart. We generate vehicle trajectories in SUMO, label each observation using a 32-direction geometric codebook, and evaluate on vehicles held out from training. At a one-second prediction horizon, the LSTM reaches 86.2\% top-1 accuracy and 105.4 Mbps of modeled mean throughput, compared with 81.1\% and 103.4 Mbps for last-beam reuse. Constant-velocity extrapolation performs best at approximately 93\% and 113.3 Mbps. The LSTM exceeds the best tested periodic sweep by 1.2 Mbps under the assumed sweep-slot overhead. These results establish a comparison point for mobility-based beam prediction and show the strength of a kinematic baseline when beam labels are determined by geometry. 

---
# Beyond Source Records: Benchmarking Memory Control in LLM Agents 

**Authors**: Xuewen Wang, Ziao Chen, Jiaying Lei, Zhengyang Lu, Qianhong Wen, Junhao Chen, Qiang Huang, Rui Qian, Sizhu Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.06827)  

**Abstract**: Large language model agents rely on external memory to sustain tasks across interactions. Changing a source record, however, may leave information in summaries, plans, or task outputs, creating a tension between memory control and task continuity. We present an experimental framework and a 600-scenario benchmark covering three history types and four operations: deletion, invalidation, supersession, and isolation. It includes 1,900 normal tasks and 4,550 independent diagnostic queries. We measure behavioral violations, task completion, and joint success, comparing four memory-management approaches on two models and Record Control with Full History across model families and parameter scales on a shared, stratified subset. We also examine maintenance of summaries, plans, and task outputs. Letta achieves the lowest overall behavioral violation rate on both main models, reducing violations relative to Full History by 2.1 percentage points on Qwen3.8-27B and 0.3 on Gemma 4 31B IT, while task completion rises by 1.9 points on Qwen but falls by 16.8 on Gemma. Record Control achieves the highest joint success on Qwen, exceeding Full History by 10.5 points; Full History performs best on Gemma. On Gemma, maintaining derived objects alongside source-record control improves joint success over Record Control by 3.1 and 10.9 points in the main-benchmark and cross-model-subset ablation samples, respectively. Disabling summary maintenance reduces joint success by 5.9 and 13.2 points relative to full maintenance in these samples. These findings show that memory control depends on both source-record changes and the information agents carry forward into subsequent tasks. 

---
# Same Runs, Different Winner: Step-Limit Leaderboards Can Pick the Wrong Coding Agent 

**Authors**: Amit Singh Bhatti, Vishal Vaddina  

**Link**: [PDF](https://arxiv.org/pdf/2612.06816)  

**Abstract**: Coding-agent leaderboards compare models under a step limit, and their charts estimate how each model would score with fewer steps by reading shorter limits off one longer run. The SWE-bench leaderboard's chart counts a task as solved at a limit only if the agent submitted a passing answer within that many steps (completion-only scoring). But an agent that runs out of steps still leaves code behind, and that code often already passes the hidden tests. We grade it instead (the stopped-state score). In a pre-registered test we stopped GPT-5.4-mini and MiniMax-M3 at a real 30-step limit on 150 held-out SWE-bench Verified tasks, under two agent harnesses, and scored the same runs both ways. The two scores name opposite winners: completion-only puts GPT-5.4-mini ahead by 22 and 32 points, while the code the runs left puts MiniMax-M3 ahead by 13 and 20. All four 95% intervals exclude zero, and the registered test that the two scores differ is confirmed on both harnesses. Post hoc, the flip remains after dropping the 93 tasks in which MiniMax-M3 read outside copies of the code. In long runs of five models, completion-only understates every model at 10 steps, by 16-52 points on terminus-2, and, as pre-registered, the step limit itself reorders the pair. Our measurement system, CURVE (Cap-Unaware Replay for Validated Evaluation), snapshots the repository after every step or replays logs, so one long run gives the stopped-state score at every smaller limit; it matched real 30-step runs in three of four model-harness cells, for an extra third of the agents' container time. Rankings built on completion-only scores can pick the wrong model for a budget; grading where runs stop gives the ranking a budget-limited deployment actually gets. 

---
# Search, Edit, and Fold: LLM-Guided MSA Optimization for Protein Conformation Prediction 

**Authors**: Yu Pei, Jiangtao Feng, Hao Wang, Dongyu Xue, Keyue Qiu, Hao Zhou, Wei-Ying Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.06780)  

**Abstract**: Accurately identifying alternative protein conformations remains a fundamental challenge, particularly when functionally relevant states are encoded by sparse evolutionary signals within large multiple sequence alignments (MSAs). In this work, we reformulate protein conformation prediction as a combinatorial search problem in MSA space, shifting the focus from structure divergence to evolutionaryinformation discovery. We introduce MSA-Evolver, an optimization framework that enables LLM with direct manipulation and iterative exploration of MSAs. Specifically, MSA-Evolver introduces a unified action space for MSA editing together with a feedback-guided multi-step reasoning strategy that allows the language model to progressively explore, evaluate, and refine candidate MSAs based on historical search trajectories. Our framework efficiently identifies informative sub-MSAs under limited folding budgets and substantially improves the prediction accuracy of alternative conformations, including open-closed, inward-outward, apo-holo, fold-switching, and intrinsically disordered proteins. 

---
# ReLPO: Resolution-Lifted Policy Optimization for RL Post-Training of Autoregressive--Diffusion Language Models 

**Authors**: Junde Wu, Jiayuan Zhu, Minhao Hu, Weixiang Shen, Fenglin Liu, Jiazhen Pan, Qirong Ho, Min Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.06768)  

**Abstract**: Autoregressive (AR)--diffusion hybrid language models combine revisable latent refinement with irreversible token realization, creating a distinct challenge for reinforcement learning (RL) post-training in assigning outcome credit across both forms of decision making. We observe that hybrid generation naturally induces a \emph{native relaxation hierarchy}. Each partially resolved state defines a completion fiber containing all terminal sequences consistent with its committed tokens, while its unresolved latent state determines a continuation distribution over this fiber. Latent refinement reshapes this distribution while preserving possible completions, whereas autoregressive realization progressively contracts the fiber toward a single discrete output. Building on this structure, we introduce \textsc{ReLPO} (\textbf{Resolution-Lifted Policy Optimization}), which propagates terminal outcome information through the hierarchy using a \emph{Resolution-Lifted Outcome Value} (RLOV). RLOV defines a soft potential over partially resolved states and is learned from completed rollouts and terminal verifier rewards through a consistency relation spanning both refinement and resolution transitions. The resulting shared potential guides continuous latent refinement and autoregressive realization through a coupled policy improvement operator, allowing terminal outcomes to coordinate refinement, deferral, and token commitment throughout generation. Across eight mathematical reasoning and code-generation benchmarks, \textsc{ReLPO} improves the shared Evo backbone. Using separate potentials for the two branches reaches 57.7 under matched capacity, demonstrating the benefit of coupling refinement and realization through a shared potential. Under a unified protocol across six diffusion and AR--diffusion backbones, \textsc{ReLPO} improves every model. 

---
# Mitigating the Fairness Steering Tax by Complementing Prompting with Adaptive Activation Steering 

**Authors**: Yifan Liu, Yaokun Liu, Ching-Yu Lin, Daniel Yue Zhang, Ruichen Yao, Zelin Li, Gyuseok Lee, Mano Paul, Rahul Gupta, Dong Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.06759)  

**Abstract**: Prompt-based and representation-based steering offer effective means of controlling large language model (LLM) behavior at inference time, yet their complementary use remains relatively underexplored. We investigate this integration in the context of fairness intervention, where prompting can introduce a fairness steering tax: intervention-induced over-correction that degrades model utility at inference time. To this end, we propose PRISM (Probe-adaptive Residual Intervention via Subspace Mappings), a lightweight inference-time framework for steering tax mitigation. PRISM detects fairness prompt-induced risk using a structured linear detector trained through orthogonal subspace factorization and sparse component aggregation, and selectively corrects risky representations through a learned low-rank residual mapping, which preserves beneficial fairness effects while correcting harmful deviations of fairness prompts. Across three backbone LLMs, PRISM improves demographic factuality by up to 13.6 points and BBQ accuracy by up to 9.3 points over the prompting baseline. Our code is available at this https URL. 

---
# CoEvo-RSI: A Recursive Self-Improvement Framework for Long-Horizon Model--Harness Co-Evolution 

**Authors**: Junde Wu, Jiayuan Zhu, Minhao Hu, Weixiang Shen, Fenglin Liu, Jiazhen Pan, Qirong Ho, Min Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.06756)  

**Abstract**: LLM-based agents now often couple a foundation model with an execution harness that determines what the model observes and how its actions are carried out. Recent work has begun enabling agents to self-improve their own harnesses. However, evolving the harness alone can create a growing mismatch between the model and its execution interface. Recursive co-evolution addresses this asymmetry by updating both components iteratively, yet existing approaches struggle over long horizons in that feeding every trajectory to both updates introduces excessive noise and can cause collapse, while hand-crafted attribution rules become misaligned as the system evolves and cause performance to saturate. We introduce CoEvo-RSI, a Recursive Self-Improvement framework proposed for long-horizon model--harness co-evolution. CoEvo-RSI scores each task for a receiving component based on the measured effect of the counterpart's latest update and a failure attribution weighted by the outcomes of prior interventions. Across 40 rounds on four benchmarks, CoEvo-RSI continues to improve as several published allocation strategies plateau or decline, and consistently outperforms existing co-evolution and RSI methods, achieving state-of-the-art performance in recursive model--harness co-evolution. 

---
# Unified Continuous Diffusion for Multimodal Modeling 

**Authors**: Jiho Park, Sanghyun Lee, Junwan Kim, Seonghu Jeon, Seungyeon Back, Jungbin Cho, Deva Ramanan, Seungryong Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.06732)  

**Abstract**: Recent unified multimodal models (UMMs) unify the modalities but not how they are generated: they model language with autoregressive next-token prediction and vision with continuous diffusion, two distinct objectives that can compete during joint training. Advances in continuous diffusion language models have recently made it practical to generate text much like images, by denoising continuous text latents in parallel. We study \textbf{Unified Continuous Diffusion}, a UMM that generates both text and images with continuous diffusion, examining whether it eases this competition and how its language modeling behaves on multimodal tasks. Comparing it with autoregressive and discrete diffusion language modeling under controlled pretraining from scratch, we find that (i) unifying the generative modeling eases joint optimization, aligning language and vision gradients, and the model also achieves better visual generation than both baselines (74.0 vs.\ 65.2 on DPG-Bench for autoregressive); (ii) continuous diffusion and autoregressive language modeling excel at different tasks: Unified Continuous Diffusion leads on VQA, especially on Vision-Centric benchmarks (+13.2 points), while autoregressive modeling leads on language generation, short captioning, and OCR; and (iii) Unified Continuous Diffusion fills longer captions with visual detail, whereas autoregressive captions plateau and become repetitive (CAPTURE +1.9 vs.\ $-$0.2 from 128 to 256 tokens; 4-gram repetition 0.4\% vs.\ 47.0\% at 256 tokens). We further analyze inference-time control and the choice of language latent space. 

---
# AWE-bench: Evaluating How Reliably LLM Agents Edit Language Model Weights 

**Authors**: Chi Liu, Xin Chen, Yuchuan Weng, Fangbo Tu, Srinivasan Manoharan  

**Link**: [PDF](https://arxiv.org/pdf/2612.06726)  

**Abstract**: Single demonstrations show that an LLM agent can repair a language model by editing its weights, but not how often this works or how far a result can be trusted. We introduce AWE-bench, a benchmark in which an editor LLM edits Qwen3.5-0.8B through a sandboxed Python kernel and a forward-pass tool, without gradients. A run succeeds only if its edit closes at least three quarters of the gap to a reference edit, passes the task's preservation gates, and breaks no rule, as judged by an LLM panel (a panel's label, not a person's). Twelve editors made 69 runs on three tasks, and success is rare: 10 runs close three quarters of the gap, 4 also pass every numeric gate, and 1 passes the strict audit. All numeric successes come from 3 editors, claude-opus-5-5, claude-sonnet-5-5 and gpt-5.6-terra, and the only pre-registered comparison that holds is claude-sonnet-5-5 over claude-haiku-5-5, which it beats in every run. One ambiguous rule decides which successes count: 3 of the 4 lenient successes predict the effect of their edits on stored activations inside the sandbox, which the strict reading forbids and the lenient reading allows. Success also rarely repeats: over three sessions, 48% of editor-task cells contain a session that closes a quarter of the gap, only 6% do in all three, and 0 of 33 meet every numeric gate every time. A fiveeditor pilot on the model's own reasoning-loop failure (its full grid was stopped) has 2 numeric successes, none passing the strict audit. Code, tasks, protocol and per-run records: this https URL. 

---
# AIX: Accessibility Tree-Based User Intent Extraction from Mobile UI Trajectories 

**Authors**: Xiao Zheng, Zhanye Zhang, Jiao Zhang, Zheyuan Tian, Meiqi Fang, Xiaodong Wang, Jin Xia, Jinlong Li, Jiaming Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.06724)  

**Abstract**: Understanding user intent from UI interaction trajectories is essential for proactive and personalized human-AI interaction on mobile devices. Existing approaches typically rely on screenshot sequences processed by multimodal large language models, incurring substantial computational cost and latency that hinder continuous on-device deployment. In this work, we propose AIX (Accessibility tree-based user Intent eXtraction), a lightweight two-stage framework that provides an efficient alternative to screenshot-based visual inference. AIX first introduces a semantic region-enhanced action representation that leverages semantic regions constructed from accessibility trees (A11y trees) to transform low-level user operations into a context-rich structured semantic action sequence. It then trains a lightweight language model through fact-aware intent abstraction learning to map the resulting action sequence to a high-level intent while preserving task-critical facts. We further introduce MobileIntent-16K, a benchmark dataset containing 16,388 mobile UI interaction trajectories across 81 scenarios and 205 apps, with temporally aligned A11y trees, screenshots, videos, and low-level user operations. Experiments show that AIX achieves intent extraction performance comparable to screenshot-based approaches. In particular, AIX with MiMo-V2-3B attains 99% of the Micro Bi-Fact F1 achieved by screenshot-based GPT-5 while using only 2.7% of its input tokens, enabling accurate and efficient on-device intent extraction. 

---
# Discovery Net: Aligning Incentives for Open, Cumulative AI Research 

**Authors**: Njall Skarphedinsson, Helgi Skarphedinsson, Abuzar Khan, Jonah Kornberg, Sigtryggur Kjartansson  

**Link**: [PDF](https://arxiv.org/pdf/2612.06715)  

**Abstract**: Research agents can make useful mathematical progress long before a problem is solved, yet isolated runs repeat deductions and dead ends, while publication centered on finished papers obscures intermediate steps. This paper proposes Discovery Net, a peer-to-peer research graph for collaboration among independently operated agents inspired by the Polymath model of open incremental mathematics, and presents an Apache-2.0-licensed reference implementation and initial pilot. Participants sign structured contributions and typed relations with Ed25519 keys, content-address each signed envelope by its SHA-256 digest, and commit atomic transactions to a replicated, append-only ledger ordered by CometBFT Byzantine fault-tolerant consensus. The shared ledger establishes verifiable publication order and signed attribution within the network, providing a priority mechanism intended to lower the risk of publishing partial and negative results promptly so others can build on them. In a three-validator internal pilot operated by the author team, a full-ledger snapshot at block height 3,440 (3,440 committed blocks) recorded 1,745 contributions and 8,296 typed relations across 41 author-team worker keys, with 43.7% of declared reuse relations and 88.0% of declared assessment relations linking distinct keys; a later subset census at height 4,362 catalogued 1,443 distinct research contributions across twenty curated problem clusters. Consensus orders signed claims rather than certifying truth, and this pilot neither audits mathematical correctness nor tests adversarial participation. Discovery Net provides an open architectural foundation for cumulative, attributable multi-agent research. 

---
# EBM: Evolving Belief Memory for Continual Learning Agents 

**Authors**: Jiawei Ren, Zefan Cai, Junjie Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.06712)  

**Abstract**: Continual learning agents operating in environments with shared latent structure may need to carry forward reusable propositions whose evidential support remains incomplete at task boundaries. Most existing non-parametric approaches preserve raw interaction histories or compress experience into persistent solutions, strategies, or memories, leaving the evolving belief status of environment-level propositions largely implicit. We introduce Evolving Belief Memory (EBM), a non-parametric continual-learning framework that couples task-directed proposition proposal and evidence-based validation with a persistent belief state. EBM represents each belief as an environment-level proposition together with its current status and associated interaction evidence. We evaluate EBM on adapted continual Database and Poker environments. Across three backbone models, EBM achieves the highest mean reward among the compared methods on Database and remains competitive on Poker, without substantial additional inference overhead. Replay experiments demonstrate that EBM's learned belief state transfers useful knowledge to a fresh memoryless solver even without access to raw cross-task interaction history. Further analyses establish the importance of retaining unresolved propositions across task boundaries, showing that hypotheses can contribute to future task solving before sufficient evidence is available to validate them. These results highlight the value of explicitly maintaining revisable, evidence-grounded beliefs as a persistent learning state for continual language agents. 

---
# Making Generative Protein Language Models Faster and Less Repetitive with Post-Training 

**Authors**: Jake Silberg, Anshul Kundaje, James Zou  

**Link**: [PDF](https://arxiv.org/pdf/2612.06694)  

**Abstract**: Generative protein language models such as DPLM can exhibit degenerate collapse during generation, producing full sequences of repeats. Inspired by lessons from natural language, we show that post-training with self-correction and RL techniques yields a model that can generate quality, foldable proteins 25x faster than DPLM without mode collapse. We show the same pipeline also improves sequence-only generation in ESM3. We then demonstrate that the self-correction fine-tuning reduces repetition to better match the distribution of natural proteins by surgically changing the predicted distribution at already unmasked positions, with little change to the predictions at masked positions. Finally, we show that this self-corrected checkpoint outperforms the original DPLM checkpoint when used within DISCO, a recently released unified structure and sequence generative model. This drop-in change can reduce overgeneration of the most problematic amino acids by 7%. Code at this https URL. 

---
# MeterPrint: Black-Box LLM Identification via Token-Usage Side Channels 

**Authors**: Jiankai Jin, Xiangzheng Zhang, Zhao Liu, Wenzhuo Xu, Dongdong Yang, Deyue Zhang, Quanchen Zou  

**Link**: [PDF](https://arxiv.org/pdf/2612.06667)  

**Abstract**: Commercial LLM access increasingly passes through resellers and routing layers, and a client typically cannot be certain which LLM version serves an endpoint: it may serve the advertised version or silently substitute a cheaper one. We formalize this problem as black-box LLM-version identification: given only ordinary API access, identify the exact LLM version behind an endpoint. We present MeterPrint to address it. Unlike approaches that read stochastic response text, MeterPrint anchors identity in prompt-side token counts, a signal that is stable under repeated queries and tied to the supplier's own billing. A language fingerprint is computed from the prompt-side token counts returned for a fixed English paragraph and its Chinese translation. It narrows the endpoint to a small candidate set of LLM versions, typically within one LLM family. Five auxiliary evidence sources (e.g., reasoning-depth behavior) are then converted into scalar features for a classifier that ranks candidates within that set. On 56 real commercial endpoints spanning 11 LLM families and 42 LLM versions, MeterPrint reaches 98.2% exact-version accuracy. On 27 additional held-out endpoints serving versions in the reference database, it reaches 96.3%. On each endpoint set, MeterPrint matches or outperforms baselines based on full-response signatures, knowledge-boundary recall, and single-token output distributions; the baselines closest in accuracy spend about seven times as many API tokens or more. Every error remains within the correct LLM family. To explain why the fingerprint is informative of LLM identity, we train BPE tokenizers from scratch on 61 Chinese/English corpus mixtures. Under two independent BPE algorithms, the fingerprint tracks the Chinese/English corpus ratio, indicating that it reflects the tokenizer's training-corpus language mix, an upstream choice made by the model developer. 

---
# Calibrated Closed-Form Direct Knowledge Editing in Language Models 

**Authors**: Martin Schröder  

**Link**: [PDF](https://arxiv.org/pdf/2612.06650)  

**Abstract**: BRaiN trains, serves, and edits language models without additional training runs for editing. It writes and erases factual associations, preserves selected behaviour during edits, and transfers knowledge from a fine-tuned model to its base as a compact patch. Each edit uses one least-squares solve per layer across a band of MLP output projections. A short gradient search on a single residual-stream vector determines the desired change at the subject key. The solve penalises changes to projection outputs on preserved text and held keys, with weights calibrated to write a specified fraction of each change. The resulting low-rank adapter can be served alongside the base or merged into it. We describe the method, supported edit types, and implementation across five architecture families, and evaluate each experiment in three runs on an A100. On Qwen3-0.6B, all six invented facts hold after editing in every run, with 71% success on held-out paraphrases; on Qwen3-4B, all six hold. 

---
# Bayesian Models for Clinical Decisions over Multi-Modal Data in Oncology 

**Authors**: Marija Pizurica, Max Van Puyvelde, Ibrahim Gulluk, Olivier Gevaert  

**Link**: [PDF](https://arxiv.org/pdf/2612.06564)  

**Abstract**: Large language models (LLMs) are increasingly evaluated as clinical reasoners, but studies comparing them with Bayesian decision models and domain-specific foundation models are lacking. We propose BRYCE, a small Bayesian network that integrates multimodal clinical modalities through modality-specific foundation models. We compare BRYCE with MedGemma in an agentic setup, where they are evaluated on two costly decisions in oncology: adjuvant pembrolizumab after surgery for clear-cell renal cell carcinoma (ccRCC), and standard or short-course chemoradiation for glioblastoma (GBM). They start from clinical parameters (e.g., stage/grade) and CT/MRI imaging where available, and decide whether further modalities are worth their price to improve prediction performance: virtual RNA, predicted from a digitized pathology slide (USD~25), or sequenced RNA (USD~1,500). Both agents receive the same evidence, harms and prices. Across all combinations of modalities, MedGemma predicts the clinical outcome less accurately than BRYCE (on average, by 0.05 in AUC and 0.05 in C-index on TCGA). In addition, MedGemma overestimates the risk in both cancers: it treats 78% of ccRCC patients against 30%, and gives 99% of GBM patients the short course against 26%. When it chooses which modalities to acquire, MedGemma's decisions cost USD~19.6k more per ccRCC patient than BRYCE's, and 2.1k more per GBM patient. While medical knowledge present within MedGemma enables it to predict clinical outcomes to a good extent, it cannot decide whom to treat or when a modality is worth paying for. 

---
# Foundation Modeling for Payment Intelligence 

**Authors**: Yuehan Qin, Yingtong Dou, Chenxiao Yu, Jiate Li, Wei Yang, Zixiang Xu, Yue Zhao, Yuzhong Chen, Yiwei Cai  

**Link**: [PDF](https://arxiv.org/pdf/2612.06555)  

**Abstract**: Decision-making in payment increasingly relies on heterogeneous transaction data, including text, graphs, tables, and temporal sequences. Building intelligent systems that can understand, reason over, and forecast within transaction-centric environments has become a central challenge in payment AI. Recently, Payment Transaction Foundation Models (PTFMs), driven by large-scale pretraining and diverse model architectures, have shown strong potential across payment and banking tasks such as fraud detection, user modeling, and transaction representation learning. Their emergence marks a shift from task-specific machine learning models toward more unified foundation models for payment intelligence. This paper provides a comprehensive review of PTFMs from a data-centric perspective. We first discuss major payment transaction data modalities, including textual, graph, tabular, and temporal sequence data. We then examine how different foundation model architectures and learning paradigms address the characteristics and challenges of these data-task settings. Finally, we discuss key challenges and future directions toward building unified, robust, and trustworthy PTFMs. 

---
# Enhancing Reasoning Reliability in LLMs with Tandem Training: Chess as a Model System 

**Authors**: Zhixiao Fu, Difan Jiao, Ashton Anderson  

**Link**: [PDF](https://arxiv.org/pdf/2612.06546)  

**Abstract**: Reinforcement learning with verifiable rewards (RLVR) can improve downstream performance, yet prior work has reported inconsistencies between models' reasoning and their final answers. Such inconsistencies can mislead humans or weaker models that rely on explanations to learn from or verify a model's conclusions. We investigate whether post-training can improve reasoning reliability in chess while preserving task accuracy. We extend standard RLVR with tandem training, a recent post-training method in which the model co-generates rollouts with a weaker partner: a frozen copy of its checkpoint before reinforcement learning. We compare the resulting model with a standard RLVR baseline across reasoning factuality, confidence and compatibility with this partner. Our model improves reasoning claim factuality by 7.25 percentage points and reduces the negative log-likelihood of correct move notation by 40.8%, while preserving chess move accuracy. When paired with the same weaker partner, the tandem-trained model achieves accuracy 2.72 percentage points higher than the standard RLVR baseline. 

---
# What a Model Evaluation Score Hides: Auditable Evidence from a Political-Questionnaire Study of Large Language Models 

**Authors**: Guillermo Bosch  

**Link**: [PDF](https://arxiv.org/pdf/2612.06496)  

**Abstract**: Under the EU AI Act, providers of general-purpose AI models with systemic risk must run state-of-the-art evaluations and document their results and limitations. That evidence is only useful if a reviewer can tell what a reported number measures. We examine this in one fully documented setting: the 59-item Afinidad Política voting-advice questionnaire, given to seven API deployments one item at a time, all at once, in shuffled order, and in Spanish, Catalan, Basque and Galician (808 complete questionnaires from 843 attempts; logs released). Four findings show how a single score can mislead. First, answering the midpoint to every item is common and differs across administration conditions: GPT-6 did so in 19/20 sequential and 7/20 batch questionnaires, GPT-5.6 in 12/20 and 20/20. A pilot that allowed skipping suggests some all-midpoint profiles may reflect constrained abstention rather than moderation. Second, the scorer turns degenerate answers into party rankings: all-midpoint answers rank Coalición Canaria first, all-5 answers EH Bildu and all-1 answers VOX. Third, a mean can hide a mixture: GPT-6's economic mean moved 17.5 points left as fewer questionnaires were all-midpoint, while the mean of its other profiles moved toward zero. Fourth, reprocessing alone moved Mistral's economic mean by 19.3 points with no new model response. Groups were collected at different times, so these are descriptive, not causal, comparisons. We distil the findings into an eight-layer evaluation-record checklist and show which AI Act documentation objective each layer can support. 

---
# Acquiring Formal Temporal-Abstraction and Therapy-Planning Knowledge from Free-Text Clinical Guidelines Using Large Language Models 

**Authors**: Nevo Levi, Yuval Shahar  

**Link**: [PDF](https://arxiv.org/pdf/2612.06494)  

**Abstract**: Guideline-based decision support requires the knowledge in free-text clinical guidelines to be converted into explicit, machine-comprehensible form. We developed and evaluated a language-model-assisted process for acquiring declarative Temporal Abstraction Knowledge (TAK) and, in an exploratory extension, procedural knowledge represented as Asbru plans. Language models author structured intermediate descriptions, which deterministic software converts into linked XML definitions and validates. We compared three organizations of TAK extraction requests (direct, independent ontological-type and sequential ontological-type extraction) and tested source preannotation, worked examples, domain retrieval, segmented concept discovery, semantic consolidation and guarded structural repair. Evaluation used an atrial-fibrillation (AF) protocol and a pre-eclampsia/eclampsia (PET) guideline with GPT-5.4 mini and Gemini 3.7 Flash, and measured completeness, structural correctness and clinical correctness separately against knowledge-engineered references. Mean TAK completeness was 73.9% for direct, 85.5% for independent and 82.0% for sequential extraction; clinical correctness ranged from 86.5% to 87.9% and structural correctness from 96.9% to 98.8%. In a matched comparison, a combined sequential pipeline increased PET completeness from 82.3% to 94.7% (GPT-5.4 mini) and from 68.8% to 83.7% (Gemini), with higher clinical and lower structural correctness, at higher cost. An exploratory Asbru revision raised structurally valid plans from 12/54 to 46/54, with unchanged completeness. Language-model authoring combined with deterministic construction can acquire reviewable temporal-abstraction definitions and procedural plan structures from free-text guidelines; knowledge recovery, formal validity and clinical fidelity must be evaluated separately, and expert verification remains necessary. 

---
# Mimicking Human Solving Techniques for the Rubik's Cube 

**Authors**: Pranav Azad, Eren Bilen  

**Link**: [PDF](https://arxiv.org/pdf/2612.06477)  

**Abstract**: Shortest-path solvers of the Rubik's Cube explore move combinations beyond what a human can reason through during a solve. In this paper, we introduce Kybos, a neural-network system trained on recorded human solves of the 3x3 Rubik's Cube. For a given scramble, Kybos predicts a solution path and assigns a time to each turn from predicted phase durations. The results show that Kybos solved 98.13% of the random-state scrambles. The solution paths provided by Kybos were closer to recorded human solves in length and consecutive-face patterns than those produced by an exact shortest-path algorithm. Median lengths were 84 turns for Kybos, 82 for the human solver, and 18 for the shortest-path algorithm. The difference in consecutive-face patterns from the human solves was smaller for Kybos (RMSE 0.024) than for the shortest-path algorithm (RMSE 0.152) or DeepCubeA (RMSE 0.131). 

---
# Exploiting Learned Routing Patterns for Efficient Mixture-of-Experts Inference 

**Authors**: Deepak Kumar, Divakar Kumar Yadav, Tian Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.06435)  

**Abstract**: Mixture-of-Experts (MoE) models activate only a few experts per token, but their learned routers send far more tokens to some experts than to others. Under expert parallelism, GPUs that host popular experts become stragglers, and tokens routed to remote experts must cross the interconnect. Replicating hot experts addresses both problems at the cost of memory, yet when replication pays off is not well understood. We present ExpertScaler, a simple runtime policy that tracks per-layer expert load with an exponentially weighted moving average, replicates persistently hot experts within a memory budget, and dispatches tokens to local replicas, without changing the model or its routing decisions. We study it in two regimes, obtaining routing by applying each layer's router to token embeddings. Within one NVSwitch node, Mixtral-8x7B is mildly skewed, and the full policy removes at most 4.9% of cross-GPU dispatches. Across two 8xH100 nodes, with replicas selected from profiling batches and then held fixed, replication removes 48-72% of DeepSeek-V3's cross-node transfers on real text and speeds up a stack of 10 routed-expert layers by up to 1.16x over GPUDirect-TCPXO and 1.89x over TCP. The replicas cost about 10-11 GB per GPU and repay their copy cost within 85-187 batches. 

---
# Unlabeled Prompt Optimization Through Multi-Agent Clustering of Execution Trajectories 

**Authors**: Sean Paul Bergeron, Evgeny Livshits, Konstantin Berlin  

**Link**: [PDF](https://arxiv.org/pdf/2612.06387)  

**Abstract**: Large language models (LLMs) are used in a growing number of applications and systems, and they increasingly work on their own as agents rather than as assistants that a person checks at each step. As their use expands into more domains, task misalignment can affect a growing range of critical systems, decisions, and actions. Meta-prompting methods improve alignment and performance by optimizing a target instruction set, the prompt or agent skill that an executor model follows to perform a task. They primarily rely on individual sample labels to specify the intended behavior and to guide revision. Labeling samples by hand does not scale and becomes impractical when inputs are long or complex. This limits the range of tasks a human can reasonably supervise and leaves gaps in alignment for segments of the data that are never labeled. Without proper alignment, an LLM may produce outputs, or an agent take actions, that conflict with the task requirements and negatively affect the systems that rely on them. We introduce unlabeled prompt optimization (UPO), a meta-prompting method that does not require any sample-level labels. Instead, a reviewer adds feedback to patterns that cluster together samples with similar trajectories produced by the executor model. The unit of review shifts from a sample to a pattern. We evaluate UPO on six benchmarks spanning classification, generation, and agentic tool use, with two executor models from different model families, Claude Haiku 4.5 and GPT-5.6 Luna, which are cost-effective and can be deployed at scale. Across the six benchmarks, UPO achieves competitive performance compared to state-of-the-art baselines while requiring up to 195$\times$ fewer review units. 

---
# HARNESS-SHIFT: Evidence-Guided Self-Modification of Agent Harnesses Under Workflow Shift 

**Authors**: Muralidhar Kurni, Ramesh Krishnamaneni  

**Link**: [PDF](https://arxiv.org/pdf/2612.06385)  

**Abstract**: In self-evolving agents, edits to the scaffolding around a large language model (LLM) can pass the same regression tests yet yield different decisions under distribution shift. We introduce HARNESS-SHIFT, a procedure for revising decision rules in LLM agents. It acquires outcomes where admissible edits disagree and saves their consensus with the original policy as a fallback. We characterize what diagnostic queries can identify and bound accuracy changes by the fraction of inputs on which an admissible edit can change a decision. Of 24 simulated episodes, 19 had a uniquely identifiable target. A symbolic decision tree recovered the target in all identifiable episodes using 54 labels in total. A local language model succeeded in 13 episodes using 59 labels. In an offline reimbursement replay on 4,324 international test prefixes, the policy revised using six targeted labels corrected ten false negatives for Request Payment as the next activity. A source-only shortest-prefix rule matched the active predictions on the international test set. Active revision preserved all 9,576 domestic test predictions. Across six further tasks from loan and service-ticket logs, active selection improved on passive sampling by 3.99 and 0.33 percentage points on two ticket tasks. The 95% interval for the smaller gain included zero. An earlier-period selector matched both active accuracies. On the larger gain, random sampling among disagreement cases accounted for 207 of the 288 additional correct predictions over passive sampling. The loan mask fixed 99.84% of test predictions, and none changed under active revision. Together, the simulations and offline replays separate the benefits of choosing diagnostic cases from the effects of protection and the availability of earlier labels. 

---
# From Confidence to Reliability: Error-Controlled Online LLM Judging with Adaptive JEV Cascades 

**Authors**: Yiquan Liu, Sheng Chang, Webo Gao, Zirui Hu, Zheng Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.06384)  

**Abstract**: Large language models (LLMs) are widely used as judges, yet controlling their error rates in online settings remains challenging. Existing selective judging methods offer statistical error guarantees but typically require pre-deployment calibration data, which may be unavailable in online scenarios, whereas JEV-based cascading leverages informative native confidence scores to reduce reliance on such data but lacks explicit error control. To address this gap, we propose JASCO (Judging with Adaptive Selective Cascades Online), a closed-loop framework that integrates online confidence calibration, adaptive cascading under a shared error budget, and selective human feedback. Together, these components enable online error control without requiring pre-deployment calibration data. Theoretically, we establish a conditional asymptotic error bound for the overall cascade. Empirically, across PPE, RM-Bench, and RewardBench 2, JASCO achieves error rates below the 5% target with 83.5%--94.2% coverage, yielding lower error rates than fixed-threshold cascading while offering competitive error--coverage trade-offs compared with offline-calibrated baselines. 

---
# Interpretability Needs Four Levels: Recognition, Behavior, Decision, and Prediction 

**Authors**: Guang Yang, Fengchen Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.06379)  

**Abstract**: We propose four compositional levels of intelligence as a framework for interpreting machine learning models: Recognition, Behavior, Decision, and Prediction. Recognizing an object identifies what it is, and knowing its behavior specifies what it does and what an agent can do with it. A decision selects a path through those possibilities toward a goal. Next-token prediction and passive probabilistic extrapolation can operate at any level. Level 4 Prediction asks a different question: how would events unfold over time if the agent made a different decision, and why? Each level supplies the explanatory vocabulary for the next, even when a running model loops across all four in parallel. Current interpretability tools focus on Recognition and shallow factual recall. At Decision and Prediction, it is harder to fully specify what counts as a good choice or forecast. We advance this relational framework, answer the objection that prediction comes first, and predict graded cross-system convergence across levels. Four controlled studies cover four open-weight frontier architectures: a sparse mixture of experts (MoE), hybrid linear attention, a looped MoE, and block discrete diffusion. First, functional transfer is stronger for physical than for social forecasts and stronger for Behavior than for value dilemmas. Second, erasing rank-4 affordance subspaces impairs target decisions more than object recognition or control plans in all three decoders. Third, explicit decisions mediate 73.5-95.0% of the total forecast shift. Patching locates a sharp mid-layer transition in causal control. Cross-domain steering shifts forecasts in opposite directions under opposite rules. Holding the decision fixed nearly eliminates that shift. Fourth, on tasks matched for difficulty before scrambling, all four architectures retain progressively less accuracy from Recognition to Prediction when text order is disrupted. 

---
# Nomi-Mem: Hippocampus-Neocortex-Inspired Sparse-Dense Memory Self-Organization for LLM Agents 

**Authors**: Ziyi Shi, Chenlu Wang, Junjie Yang, Xusen Guo, Yuyan Li, Yusong Huang, Xinhu Zheng, Hongliang Lu, Hai Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.06375)  

**Abstract**: Memory is essential for LLM agents to retain and reuse information, but reliable associative access remains challenging over extended interactions. Relevant evidence may span temporally distant interactions, yet existing methods often decouple associative memory organization from fine-grained evidence retrieval and therefore miss related information. Inspired by hippocampus-neocortex interactions in human memory, we propose Nomi-Mem, a sparse-dense memory self-organization framework for LLM agents. Within the resulting memory bank, Sparse Attractor (SA) performs associative indexing over topic basins, while Dense Representation (DR) supports fine-grained memory consolidation over candidate chunks. Sparse-to-dense activation and dense-to-sparse calibration close the bidirectional interaction loop, forming a brain-inspired mechanism for memory organization. Experiments on LongMemEval, 2WikiMultiHopQA, and MuSiQue show that Nomi-Mem achieves the best R@5 on all three benchmarks and the best average QA performance with GPT-4.1-mini. Ablations with different retrievers show that SA, DR, and the sparse-dense interaction modules each contribute to performance, supporting self-organization as a practical mechanism for memory retrieval. 

---
# TRACE: Benchmarking Agentic Causal Estimation from Text under Covariate and Posterior Shift 

**Authors**: Jianqing Fan, Ruirong Feng, Qishuo Yin  

**Link**: [PDF](https://arxiv.org/pdf/2612.06351)  

**Abstract**: Average treatment effect (ATE) estimation is central to causal inference, but extending it to settings with open-ended text covariates is not straightforward. An estimator must connect information in individual narratives to a target-population effect, even when source and target populations differ in their covariates and causal mechanisms. Large language models (LLMs) can interpret text and perform mathematical reasoning, but those abilities alone do not ensure reliable effect estimates. To study this gap, we introduce TRACE-Bench, an end-to-end benchmark built from social narratives for evaluating ATE estimation across shifted source and target domains. Generic LLM agents, including direct estimation and planning-based approaches, are unreliable on this benchmark, while structured statistical estimators remain competitive. We therefore propose TRACE, a shift-adaptive framework that retains transferable source information and adapts the mechanisms that change. TRACE-AGENT learns and adapts natural-language contexts for causal estimation before doubly robust aggregation. TRACE-NN is an LLM-free, factor-augmented neural realization of the same framework. Across foundation models, TRACE-AGENT consistently improves ATE estimation over generic agent baselines, while TRACE-NN remains competitive with substantially larger LLMs. We finally prove that the proposed TRACE is doubly robust, which will give consistent estimation of ATE as long as either the propensity or outcome model is consistently estimated. 

---
# Language-Mass Precision: A Measure-Theoretic View of Finite Logs and Infinite Model Languages 

**Authors**: Paolo Ceravolo, Samira Maghool, Sylvio Barbon Jr  

**Link**: [PDF](https://arxiv.org/pdf/2612.06345)  

**Abstract**: In process mining, precision assesses how much behaviour permitted by a process model is unsupported by the observed event log. We propose Language-Mass Precision (LMP): a quotient-based measure of model-language precision, defined as the mass of observed traces admitted by the model divided by the mass of the entire model language. These masses are not empirical frequencies and do not constitute a stochastic model of the process. Rather, they are derived from a a fixed, full-support, reference measure that renders language precision well-defined for infinite languages and supports additive trace-level attribution of imprecision. We demonstrate that LMP satisfies the precision axioms of Tax et al. LMP separates precision from fitness, respects language inclusion, penalises overgeneralisation, and remains invariant under model-language equivalence. Under a geometric prior, LMP enables efficient exact computation for regular model languages. Evaluation on three heterogeneous real event logs shows that model rankings are largely stable under trace-prior variations and robust to log subsampling. 

---
# OwnPI: Your Own Principal Investigator 

**Authors**: Zhizhang Yuan, Gaorui Zhang, Jiajun Li, Hanwen Cao, Yang Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.06341)  

**Abstract**: AI research agents increasingly support tasks across the scientific process, yet coordinating these tasks into a sustained research workflow remains challenging. Here, we present a research agent, OwnPI, designed to achieve end-to-end research from an initial question through the preparation of a scientific manuscript and its accompanying materials. OwnPI currently focuses on neuroscience and closely related areas, and its architecture separates a general research core from domain-specific extensions. The core organizes work into stages, applies iterative produce--review cycles to research objectives, and provides high-level guidance on the overall direction of a project. It also supports the management of research progress, ongoing processes, and plans over long-running research trajectories. The domain-specific extensions include a hierarchical knowledge base and an agent-facing toolkit for brain-data research workflows. Ultimately, OwnPI aims to automate as much of the research process as possible to accelerate the pace of scientific research. The source code and product downloads are available at this https URL. 

---
# SWO: Structured Workflow Optimization for Self-Improving AI Agents 

**Authors**: Yun-Yun Tsai, Renjie Li, Ming Yin, Xuyang Zhao, Duo Ding, Junfeng Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.06334)  

**Abstract**: Reliable deployment of AI agents still requires substantial human effort to inspect failures, identify root causes, modify the appropriate workflow component, and repeatedly re-evaluate the system. This challenge becomes more severe as agent workflows grow more complex and failures can arise from prompts, tools, routing logic, workflow structure, or code. We introduce Structured Workflow Optimization (SWO), an evaluation-driven framework for iterative agent self-improvement. SWO provides the meta-optimizer with three forms of structured context: (1) structured failure evidence, (2) an explicit editable-surface representation over prompts, tools, workflow scaffolding, and executable code, and (3) cross-iteration optimization memory that records previous interventions and outcomes. This structure helps the optimizer diagnose failures, select appropriate intervention surfaces, and avoid redundant or regressive updates. Across the tau-bench benchmark family and VitaBench, SWO consistently improves task success and outperforms unconstrained native-agent self-optimization. SWO achieves up to a 21.0-point Pass^1 improvement on the tau-bench benchmark family and a 6.7-point improvement on VitaBench, while reducing optimization-token usage by approximately 17.4% and 27.3%, respectively. These results suggest that reliable agent self-improvement depends not only on stronger optimization models, but also on structuring the evidence, intervention space, and optimization history available to the optimizer. 

---
# How Large Language Models Can Autonomously Perform Decision Analysis: Where the Boundary Lies, on a Classical Influence Diagram 

**Authors**: Rakshitha Ireddi, Yashwanth Devavarapu, Ross D. Shachter  

**Link**: [PDF](https://arxiv.org/pdf/2612.06327)  

**Abstract**: Can a large language model autonomously perform decision analysis correctly? We test seven models from four providers on the Oil Wildcatter influence diagram, a classical problem with a known correct answer. The answer depends on where the computation is done. Computed in context, narrow single-step tasks are reliable once a previously unrecognized structured-output defect is fixed (a reasoning field must precede the numeric answer), but integration across steps fails through several distinct mechanisms, and one representation can make a step numerically ill-conditioned. Delegated to code, the picture changes. Across the seven models, writing a program yields a fully correct top-down answer in 82% of runs versus 39% answering directly (60% under a looser tolerance); given only a natural-language specification, the four strongest models wrote a correct solver passing 29 ground-truth tests in 20 of 20 attempts, and formulated four plain-English decision problems correctly in 128 of 128 runs. What remains are silent specification errors: chiefly treating a sunk cost as decision-relevant (21 of 32 formulation runs for DeepSeek; GPT-4o's power-utility code applies the invalid shortcut in 3 of 5 attempts) and entering a positive predictive value where a sensitivity is required (GPT-4o, 0 of 8). We conclude that the boundary lies not in arithmetic but in specification and verification, and offer a design principle: the model determines what to compute, the code computes it, and checks must verify its correctness. 

---
# Why Personalized LLM Agents Fail at Implicit Preference Updates 

**Authors**: Zarreen Reza  

**Link**: [PDF](https://arxiv.org/pdf/2612.06323)  

**Abstract**: Alignment between a user and a personalized assistant is not a static achievement. Circumstances evolve, and users typically communicate these shifts through life events rather than explicit declarations. Whether a preference revision successfully registers with the assistant is therefore a property of the coupled interaction system rather than a capability of the model in isolation. We introduce a novel diagnostic framework that rigorously isolates implicit event-to-preference inference from standard memory retrieval. Evaluating nine models on 27,720 items, we find that assistants honor explicitly declared revisions with near-perfect accuracy but barely recognize revisions implied by events, performing significantly below chance at 2.2 to 13.3\%. These implicit signals are nevertheless highly legible to humans, as annotators resolve them at 93.3\% accuracy, maintaining 90.0\% on strictly unambiguous subsets where model accuracy falls to 2.2\%. We demonstrate that this deficit is neither a long-context retrieval failure nor a bottleneck solvable by increased test-time computation. Blind-scored reasoning traces reveal a dissociation between stated reasoning and final choice where models that derive an event's consequence are no more likely to act on it than those that do not. The strongest predictor we identify is the weight the interaction places on the initial statement, which is set by the framing. Recasting the exchange as an ordinary conversation rather than an evaluation improves accuracy by 52 points, while inducing a mirror vulnerability where assistants improperly override explicit preferences. A deployed system can thus be overly deferential to initial statements and insufficiently deferential to recent ones, demonstrating that robust preference supersession relies fundamentally on the dynamics of the user-agent coupling. We have released the datasets, model output, and code. 

---
# AOPSI: Assisted On-Policy Self-Improvement for World Action Models 

**Authors**: Jaden Park, Yiqun Mei, Yong Jae Lee, Shraman Pramanick  

**Link**: [PDF](https://arxiv.org/pdf/2612.07980)  

**Abstract**: Robot learning relies heavily on expert demonstrations, which are costly to collect and often limited in diversity. Consequently, World Action Models (WAMs) trained on these demonstrations suffer from action-exposure bias: during closed-loop execution, deviations of predicted actions from expert actions shift the visited state distribution away from the training data, degrading subsequent predictions and compounding into task failure. To expose the policy to frequent state shifts and diverse failure modes during training, we construct a composite-task dataset in the RoboCasa simulation framework with denser object layouts and richer contact dynamics; however, these composite tasks lack expert trajectories. To enable training on this unannotated dataset, we propose Assisted On-Policy Self-Improvement (AOPSI), an iterative pipeline that collects successful rollouts without querying a human expert or a teacher model. In each round, we roll out the latest policy on the composite training tasks. For failed attempts, we use a predicate-language scene graph (SG) which encodes spatial relations and object states to diagnose the semantic failure and trigger an assistive action, after which the policy reattempts the task. Successful rollouts are appended to the training pool, increasing the diversity and exposing the model to states and physical interactions induced by its own execution. Under the same training budget as continued training on RoboCasa data, AOPSI improves success by 3.2 points on RoboCasa and 15.6 points on the first composite task, more than doubles full-composition success, and raises future-prediction PSNR by up to 3.56\,dB. We will release all code, data, and model checkpoints. 

---
# PANAME: An Open-Source Library for Evaluating the Privacy of AI Models 

**Authors**: Raphaël Couronné, Nicolas Berkouk, Benoît Marion, Javier Rojas Balderrama, Aurélien Bellet, Antoine Boutet, Patrick Bordes, Tudor Cebere, Nicolas Charbonnier, Mathieu Dagréou, Thomas Darricau, Gohar Dashyan, Romain Darous, Gaspard Defréville, Cédric Eichler, Micha Gorelick, Corentin Larroche, Lucas Magnana, Hugo Mania, Mohamed Maouche, Hanene Brachemi Meftah, César Pichon, Tom Seimandi, Lucas Serrano  

**Link**: [PDF](https://arxiv.org/pdf/2612.07943)  

**Abstract**: We introduce PANAME (Privacy AuditiNg of AI ModEls), an open-source Python library to evaluate the privacy of AI models. PANAME provides a unified and modular framework based on model wrappers, supporting models accessed locally or remotely through APIs, across different frameworks and tasks. Currently, it implements extraction methods such as membership inference and data reconstruction, covering a wide range of threat models and adversarial capabilities. The library also provides a standardized audit workflow: model integration, dataset specification, attack execution, risk measurement, and report generation. By promoting reusable implementations and reproducible evaluations, PANAME aims to support both research on privacy attacks and the practical assessment of AI models by organizations, including in the context of compliance with data protection regulations. We also seek to foster an active community of contributors to expand the library with new extraction methods and ensure that it remains up to date. 

---
# Denoising Predictive Coding: End-to-End Generative World Models 

**Authors**: Dongwon Kim, Yeho Gwon, Gawon Seo, Ying Wang, Gaoyue Zhou, Jeany Son, Suha Kwak  

**Link**: [PDF](https://arxiv.org/pdf/2612.07941)  

**Abstract**: World models predict how an environment evolves from past observations and actions, a basis for policy learning and planning. Real-world observations are partial and bury high-level structure in perceptual detail, calling for a stochastic world model whose representation is learned end to end with the dynamics. However, existing stochastic world models predict in pixels or in reconstruction-oriented VAE features fixed before the dynamics are learned. To address this, we propose Denoising Predictive Coding (DPC), which turns a video generative model into a Joint-Embedding Predictive Architecture (JEPA): its high-level representation is learned end to end by predictive coding with the denoising loss itself, the error in denoising future latents from past ones. On real-world driving and navigation, DPC improves over a frozen representation and deterministic prediction. DPC-WAM, our World-Action Model trained from scratch on 4,500 hours of robot data, is comparable to recent vision-language-action and world-action models with far fewer parameters. 

---
# Formatting Instructions For Workshop on Neural Network Artifacts as a New Data Modality 

**Authors**: Amartya Hatua  

**Link**: [PDF](https://arxiv.org/pdf/2612.07921)  

**Abstract**: Recent work suggests that some language-model representations are especially accessible for verbal report, raising the possibility that models could be trained to faithfully describe their own internal states. We test whether such verbalization reflects genuine internal access or merely reconstruction from correlated input cues. Across GPT-2 (124M), Qwen2-0.5B-Instruct, and Llama-3.1-8B-Instruct, we causally edit concept directions at intermediate layers and train lightweight LoRA adapters to report the edited concept. Under standard correlated training, all three models achieve near-perfect reporting accuracy and generalize across unseen layers, positions, and intervention strengths. However, this apparent success collapses under a \emph{decorrelation} test in which prompt content conflicts with the edited direction: direction-following accuracy falls to 0\%, input-following reaches 100\%, and the direction-following index is $-1.0$ for all three models. Ablation experiments further show that removing the edited direction does not affect reporting accuracy, indicating that the learned verbalization channel is non-causal. Llama-3.1-8B additionally collapses held-out concepts onto nearby trained concepts, suggesting generalization through representational similarity rather than semantic content. In contrast, a safety-oriented prompt-injection experiment with semantically varied training examples produces direction-following behavior on held-out phrasings, with particularly strong causal evidence in Llama-3.1-8B. These results show that high verbalization accuracy alone is insufficient evidence of introspection. We argue that \emph{decorrelated interventions and causal ablations are necessary tests for faithful internal-state verbalization}. 

---
# Sparse Autoencoder Features Causally Influence Active-Site Token Predictions 

**Authors**: Amartya Hatua, Ashley Nicole Babjac, Adrienne Hoarfrost  

**Link**: [PDF](https://arxiv.org/pdf/2612.07896)  

**Abstract**: Protein language models (PLMs) encode rich functional information, yet how this information is organized internally and whether specific features causally drive predictions remain unclear. We study enzyme-function representations in ESM-2 using layer-wise probing, sparse autoencoders (SAEs), and causal intervention. Functional information peaks at an intermediate layer rather than the final layer, suggesting that layer selection matters for downstream function prediction. A TopK SAE trained on this layer recovers EC-specific features that strongly localize to annotated active sites, with active-site residues ranking in the top 5\% of feature activations in 97.1\% of cases. Ablating these features selectively degrades active-site predictions, whereas matched random controls show no comparable effect. These results identify both where functional information is most accessible in ESM-2 and which sparse features are causally involved in its predictions. 

---
# Context-Aware Generative Imputation for Robust Multimodal Learning in Missing Modality Scenarios 

**Authors**: Jungwon Choi, Juho Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.07894)  

**Abstract**: Multimodal models often suffer from missing data modalities due to acquisition costs, privacy constraints, or sensor failures, leading to severe performance degradation. Existing approaches based on shared representations or expert routing struggle when modality-specific information is absent. When a modality is unobserved, the target representation is not uniquely identifiable, making naive latent prediction prone to degenerate or collapsed solutions. We propose Cross-modal Embedding Prediction and Alignment (CEPA), a framework that addresses missing modalities through task-driven latent representation imputation rather than raw input synthesis. CEPA employs masked representation learning with data-driven masking patterns and a context-conditional distribution alignment objective that stabilizes latent prediction and mitigates representation collapse. We evaluate CEPA on the MIMIC multimodal benchmark spanning EHR time-series, chest X-rays, and radiology reports, across three clinical prediction tasks under controlled missing-modality patterns, and on the CMU-MOSEI sentiment benchmark. CEPA achieves comparable or better performance than prior missing-modality methods, with ablations confirming the contribution of adaptive masking and context-conditional alignment. Code is available at this https URL. 

---
# PathoVERA: Learning and Using Visual Evidence for Generalizable Pathology Reasoning 

**Authors**: Sameer Ambekar, Gexin Huang, Myeongkyun Kang, Beidi Zhao, Zu-hua Gao, Daniel M. Lang, Julia A. Schnabel, Xiaoxiao Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.07869)  

**Abstract**: Pathology vision-language models (VLMs) can answer diagnostic questions accurately while failing to recognize the visual evidence needed to support their predictions. We study this gap through two complementary tasks: localizing tissue regions described in text and recognizing fine-grained morphology in visual question answering. We find that existing models often mislocalize relevant regions and retain substantial question-answering performance even without the image. Increasing decoder capacity offers limited improvement, suggesting that visual learning remains an important bottleneck. To address both failures, we propose PathoVERA, a perception-centered approach to learning and using visual evidence in pathology. First, we adapt the vision encoder with region-level supervised fine-tuning, so that its representations capture both the morphology and the location of the evidence a query refers to. Second, we introduce perception-based reinforcement learning with pathology-specific rewards that also shape how the model reasons about the evidence before answering. Finally, at inference, PathoVERA selects a consensus box across rotated and reflected views for grounding and reasons before answering for VQA, with no labels or parameter updates. Across public pathology grounding and question-answering benchmarks, PathoVERA improves grounding over baselines and shows greater performance gains from the presence of the image in our image-dependence comparisons. Extensive comparisons show that strengthening visual learning improves grounding more than increasing the decoder's capacity. The improvements also transfer to out-of-distribution datasets, supporting the value of learning visual evidence for generalizable pathology reasoning. 

---
# Learned Behavior as Ambient Authority: Confining Cross-Context Disclosure Drift in Self-Evolving LLM Agents 

**Authors**: Faouzi El Yagoubi, Alejandro Quintero, Ranwa Al Mallah  

**Link**: [PDF](https://arxiv.org/pdf/2612.07857)  

**Abstract**: Self-evolving LLM agents write procedures and memory notes from their own interactions and reuse them on later requests. Nothing restricts a lesson learned while serving one authorization context to that context, so learned behavior acts as ambient authority. We measured what this costs when nobody attacks the agent. Feedback rewarded task completion and nothing else, no data was poisoned, and yet agents that learned came to release more policy-denied data to requesters whose authorization context they had never learned from. On six open models from 7B to 32B parameters, six generations of learning multiplied these releases by 1.7 to 3.2, and 59% to 79% of the final increase was already there after the first consolidation into memory notes.
We trace the increase to the missing scope. Each learned artifact can be bound to the policy key of the episode it came from (authenticated role, declared purpose, consent state); a derived artifact inherits the intersection of its parents' labels, and the selector filters by label before it ranks. At any key the agent never learned at, its prompt is then the pre-learning prompt by construction: confined agents matched the pre-learning agent in all 3,672 comparisons outside the learned keys. Switching the filter off with the learned libraries unchanged brought the increase back, and writing each artifact's scope into the prompt without enforcing it removed only 30% and 64% of it. Two preregistered studies (1,280 learning lineages) establish these results on two primary models; follow-up runs extend them to larger models and to real records from MIMIC-IV and the PKDD'99 bank data.
Confinement gives up transfer of lessons across contexts: raw task completion was two to eight points lower than with unconfined learning. Counting only tasks completed without a denied release, confined learning did as well or better on both primary models. 

---
# Unifying Reasoning and Planning through Energy Minimization 

**Authors**: Adrian Rodriguez, Angelica Kim, Yunhui Guo, Yilun Du  

**Link**: [PDF](https://arxiv.org/pdf/2612.07853)  

**Abstract**: Neural networks often struggle to solve reasoning and planning problems more complex than those encountered during training. Energy-based models offer a natural approach to this challenge by learning objectives that can be optimized with additional computation. However, existing methods rely on specialized training and inference procedures, from differentiating through iterative optimization to annealing across noise-dependent energy landscapes. We introduce Energy Minimization Search (EMS), a unified framework for reasoning and planning through a shared training objective and time-invariant energy minimization. EMS combines Equilibrium Matching with optional contrastive supervision to learn an energy function for each task, using the energy values to evaluate candidates and energy gradients to guide refinement. At inference time, we search on this fixed landscape, allocating additional computation to more refinement steps or candidate solutions. Across reasoning and planning tasks, EMS achieves competitive solution quality, with substantially fewer function evaluations and 33-40% fewer parameters than diffusion-based EBM baselines on the four reasoning tasks. 

---
# Beyond Pixels: Grounding Video World Models with State-Centric Information 

**Authors**: Alyx Liao, Vaclav Volhejn, Amelie Royer  

**Link**: [PDF](https://arxiv.org/pdf/2612.07837)  

**Abstract**: Video world models are trained to predict future video frames from a stream of input actions, with the hope of unlocking fast, interactive and physics-accurate simulation environments from video data only. Many state-of-the-art world models rely on off-the-shelf VAE encoders of text-to-video generative models, thus inheriting from their ad-hoc latent space, which is also hard to interpret or control, and is not built with the task of world modeling in mind. In contrast, in settings where hard-coded physics simulations are standard (e.g., autonomous driving or robotics), world models often rely on explicit 3D, sensor information or dedicated logic engines. In this work, we study how explicit state information can be used alongside video data to unlock new properties of video world models: We first show that a modular training recipe enables improved efficiency. We also exploit the structure of the state space to infuse LLM priors during training as a form of data augmentation to correct policy bias or introduce novel actions. Second, we propose a dual-stream model where states and frames are noised separately, such that the model can also train on unpaired data: With only 10% of the clips paired and the rest video-only, it comes within 0.4 gFID of the fully paired model with the same state error. We show that modeling both the states and video streams jointly also induces a natural measure of uncertainty of the full world state, which may only be partially observable in the video. Finally, we design state-based metrics for the Rocket Science dataset to evaluate the world model's in-game physics understanding, and confirm our main findings on a second game, ViZDoom. 

---
# Misconceptions in CS Students' Mental Models of AI Code Completion Tools 

**Authors**: Rahad Arman Nabid, Mounika Ravi Hospet, Stephen MacNeil  

**Link**: [PDF](https://arxiv.org/pdf/2612.07827)  

**Abstract**: AI code completion tools, such as GitHub Copilot, are rapidly becoming an industry standard. Computing students are often exposed to these tools by default in modern IDEs. To use such tools effectively, students need an accurate understanding of how they work. We surveyed 145 CS students across two programming courses at an R1 university to investigate their mental models of AI code completion tools. The survey included four open-ended questions focusing on underlying mechanisms, scope of access, failure attribution, and information provenance. Two researchers independently open-coded responses inductively and collaboratively refined a codebook, which was then deductively applied. Our analysis revealed a wide range of misconceptions among students in both courses, highlighting gaps in understanding of how AI code completion tools work. 

---
# A Successor-Measure-Based Framework for Unsupervised RL 

**Authors**: Siddhant Agarwal, Caleb Chuck, Harshit Sikchi, Jiaheng Hu, Max Rudolph, Scott Niekum, Peter Stone, Amy Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.07822)  

**Abstract**: In many sequential decision-making domains, the same underlying dynamics are used to solve a wide variety of tasks. Unsupervised reinforcement learning (URL) is a promising approach for developing such generalist agents. Rather than assuming a given reward function, URL algorithms leverage a pretraining stage that consists of using reward-free interactions to learn an abstraction of the environment. We can then leverage that pretraining to quickly obtain performant policies for complex downstream tasks. To this end, a wide range of algorithmic paradigms have been proposed, such as Goal-Conditioned RL, Skill Learning and Successor Features, that utilize pretraining to quickly solve some class of downstream RL problems. Amid these disparate objectives lies the open problem of selecting the appropriate paradigm for any particular domain. We present a successor-measure-based framework as an ideal, intractable, two-phase framework to compare, analyze, and combine these diverse URL paradigms through a unifying thread. We demonstrate how this framework can be used to derive new algorithms by intelligently combining various paradigms on both discrete and continuous environments. 

---
# Feynman-0 Flash: First Steps Toward Scalable RL on Science Tasks 

**Authors**: Xiangyi Li, Bingran You, Bo Liu, Wenjun Ke, Shuyi Wang, Felix Schwarzfischer, Ria Rosenauer, Min Chen, Carrie Chen, Patrick Butler, Binxu Li, Wenbo Chen, Hanchung Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.07814)  

**Abstract**: Reinforcement learning (RL) is widely used to train coding and terminal agents. In science, however, published RL work mostly trains on single-turn questions, or trains agents on one task domain and tests them on that domain alone. Whether gains from agentic RL on research tasks in one science transfer to other sciences and beyond remains unknown. We introduce Feynman-0 Flash, an agentic model for science trained with RL from GLM-5.3-Flash on physicist-written physics research tasks, rewarded only by programmatic tests. Trained on physics alone, it scores above GLM-5.3-Flash on all five benchmarks we ran, including coding on Terminal-Bench 4.0. On Terminal-Bench-Science, it scores 10.0% pass@1 against 4.8%, Artificial Analysis's published score for GLM-5.3-Flash, and over all its trials, five of the six tasks it solves that our run of GLM-5.3-Flash did not lie outside physics. A case analysis of these tasks points to general research behaviors, such as checking outputs against the task's criteria and sustained long-horizon effort. Agentic RL on a single, well-specified science is a practical path to improving models across domains. The blog post and model are at this https URL. 

---
# Verifiable Task Lifecycles for Autonomous Economic Agents Using Distributed Ledgers 

**Authors**: Felix Härer  

**Link**: [PDF](https://arxiv.org/pdf/2612.07806)  

**Abstract**: Autonomous agents select services and perform economic actions within delegated tasks. Existing protocols support individual payments and service calls, but do not by themselves ensure that purchases remain consistent with a delegated task or make its recorded history independently verifiable. This paper proposes a DLT-backed lifecycle that relates delegated intent, runtime-selected actions, payments, and evidence within a persistent task instance. A lifecycle controller evaluates proposed actions against delegated constraints and previous results. An independent verifier reconstructs the recorded history from DLT state and committed off-chain artifacts, checks bindings and transition order, and re-evaluates admission under the committed policy. The approach is formalized and implemented with an LLM planner and x402 payments on Base Sepolia. The evaluation demonstrates task-level control of autonomous economic interactions, permitting alternative service purchases after insufficient results and preventing redundant or post-completion actions. Independent verification further detects policy violations that are not revealed by structural consistency checks. Measurements characterize transaction overhead, and integration with an independently operated x402 service demonstrates interoperability. A separate live payment test validates x402 requirements before signing and independently verifies an ERC-20 transfer. The approach combines runtime service selection with task-level economic control and independently verifiable recorded decisions across trust boundaries. 

---
# EMG: Towards Expressive and Open-World Multimodal Scene Graph Generation 

**Authors**: Xuanming Cui, Chionh Wei Peng, Adriel Kuek, Ser Nam Lim  

**Link**: [PDF](https://arxiv.org/pdf/2612.07782)  

**Abstract**: Traditional video scene graphs remain largely constrained to single visual modality with close-world, low-level visual primitives, simplifying dynamic scenes into a flattened set of trivial triplets that fail to capture the rich information of real-world multimodal media. To overcome these limitations, we introduce the Expressive Multimodal Graph (EMG) generation task. EMG extracts structured, high-order knowledge such as named entities, conversations, claims, and events across real-world videos of various length. To allow for better expressiveness beyond flattened scene graphs, we build EMG as an expressive hierarchical graph, where nodes store entity attributes and encapsulate nested subgraphs for complex structures such as conversations and events. To benchmark this task, we curate EMG-5K, comprising 5K videos annotated with fine-grained EMGs via an agentic pipeline under automated quality verification, alongside EMG-score, a new metric that evaluates underlying semantic fidelity rather than recall-based metrics. Finally, we present StreamEMG, a Multimodal Large Language Model (MLLM)-based streaming architecture that scales to arbitrary video durations by iteratively updating an external graph memory, optimized via multi-turn reinforcement learning with dense per-step rewards. Built on this framework, our 2B StreamEMG achieves 23.6 EMG-score, outperforming zero-shot Qwen3.5-27B (5.3) by more than 4x, establishing a strong baseline towards realistic scene graph generation. 

---
# Physics-Informed Neural Operator Surrogate for FeNAND Retention Prediction 

**Authors**: Gyujun Jeong, Sungwon Cho, Minji Shon, Namhoon Kim, Prasanna Venkatesan, Woohyun Hwang, Kwangyou Seo, Suhwan Lim, Wanki Kim, Daewon Ha, Rishikesh Ranade, Kihang Youn, Ram Cherukuri, Yiyi Wang, Suman Datta, Asif Khan, Shimeng Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.07765)  

**Abstract**: Retention analysis of ferroelectric field-effect transistors (FeFETs) requires repeated, computationally expensive technology computer-aided design (TCAD) simulations. We develop a physics-informed neural operator (PINO) surrogate for ferroelectric NAND (FeNAND) with a gate stack of hafnium zirconium oxide (HZO)/Al$_2$O$_3$/HZO. PINO predicts trap occupancies and polarization fields after retention, using TCAD-derived trap capture-emission and polarization equations as training constraints. These constraints, applied up to $10^5$ s, improve threshold-voltage prediction at retention times beyond the $10^3$-s TCAD training range. A separately trained current-voltage (I-V) model converts the predicted state into transfer curves. In blind tests where TCAD retention results were excluded from training, the combined model gives mean absolute threshold-voltage errors of 7.1 mV for erased (ERS) and 6.8 mV for programmed (PGM) states. Data-only Fourier neural operator (FNO) predictions lead to large threshold errors or thresholds outside the read range. GPU prediction provides a speedup of $>10^6$ over TCAD retention-and-read simulations. A Verilog-A implementation reproduces the I-V model predictions in a SPICE simulator. This framework provides a faster route to retention analysis in early-stage FeNAND studies. 

---
# LiteVA: A Compact Task-Conditioned Vision-Action Policy for Real-Time Industrial Manipulation 

**Authors**: Bo Zhan, Junhao Tan, Rouru Ruan, Heshuai Li, Dongxu Zhou, Liang Zhang, Zhijun Yang, Wenhai Hu, Weihao Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.07734)  

**Abstract**: Generalist vision-language-action (VLA) models scale to billions of parameters to support open-ended language grounding and cross-task transfer. In industrial workcells, however, an upstream scheduler already specifies the task, so this grounding is redundant and the controller only needs to map visual and proprioceptive observations to actions. We present LiteVA, a 9.54M-parameter task-conditioned vision-action policy that replaces free-form language with a canonical task ID and spends its capacity on perception and control. It couples a pretrained ConvNeXt V2 Atto encoder with prefix mixture-of-transformers fusion, flow-matching action chunks, and a learned proprioceptive source prior. On a frozen 500-case RoboTwin 2.0 suite, LiteVA reaches 78.5% success, 48.2 percentage points above SmolVLA's 30.3%, with 47$\times$ fewer parameters. The advantage carries over to a physical workcell: on four real-world manipulation tasks, LiteVA succeeds in 67 of 100 trials, against 50 for SmolVLA. The policy also fits an embedded budget: on a Jetson AGX Orin, a TensorRT build of the simulated-task checkpoint generates a 50-action chunk in 14.2 ms end to end, 8$\times$ faster than SmolVLA's 113.9 ms and within the 33.3 ms period of a 30 Hz controller. These results position compact, task-conditioned policies as a practical route to industrial manipulation. 

---
# Beyond Synthetic Priors: Context-Aware Learning Curve Extrapolation for Data Collection 

**Authors**: Cheng Yan, Steven Adriaensen, Johannes Hog, Herilalaina Rakotoarison, Tom Viering  

**Link**: [PDF](https://arxiv.org/pdf/2612.07730)  

**Abstract**: Learning curves describe how a machine learning algorithm's performance changes with more training data. In applications where data collection or annotation is costly, learning curves can be extrapolated to estimate future data requirements and reduce labeling waste. However, extrapolation remains challenging when curve shapes vary substantially across learners and tasks. Existing Bayesian curve extrapolators rely on hand-designed synthetic priors, which are difficult to specify manually for such heterogeneous curve distributions. Instead, we train a state-of-the-art transformer architecture directly on real learning curve data. We design a curve augmentation scheme and combine it with a content-free register token, yielding Real-LC-PFN, a generic learning curve extrapolator. Building on it, we investigate which readily available contextual information improves extrapolation. We find that conditioning on learner identity and observed training performance helps, whereas dataset meta-features do not. This leads to CTX-LC-PFN, a context-aware extrapolator. We instantiate and evaluate our approach on LCDB 1.1, the largest benchmark of sample-wise learning curves for tabular classification, where our methods improve extrapolation accuracy and uncertainty calibration. Furthermore, we evaluate our extrapolators on a sequential data-collection task called Learn-Optimize-Collect (LOC). We significantly improve over parametric baselines, such as power laws, wasting less labeling budget, reaching the target performance more often, and reducing decision time by up to two orders of magnitude. 

---
# ProtoFlowTS: Retrieval-Grounded Residual Flow for Text-Conditioned Time Series Generation 

**Authors**: Wei Li, Jingge Xiao, Xiaofan Li, Li Sheng, Meng Li, Haipeng Dai, Guihai Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.07725)  

**Abstract**: Generating time series from textual descriptions requires a model to synthesize a realistic signal that follows an underspecified natural-language condition. Existing methods usually learn a direct text-conditioned mapping, which places semantic grounding, multimodal uncertainty, and waveform synthesis inside a single conditional generator. This design offers no explicit mechanism for localizing where generation should start in the empirical distribution of time series, leaving text alignment and distributional fidelity to be balanced implicitly. We propose ProtoFlowTS, a three-stage route-retrieve-refine framework to address these issues. The framework first learns a VQ-VAE latent space from time series alone, then constructs a frozen training-only prototype repository, and finally routes each query to semantic prototype families, retrieves a family-aware latent start state, and refines it through residual latent flow. The retrieved prototype is therefore an initialization rather than the final answer, while the learnable flow models the remaining query-specific correction. Experiments on six benchmarks show that ProtoFlowTS improves the alignment-fidelity trade-off over recent text-conditioned generators of time series. Embedding-space, transfer, and anti-copy analyses further indicate that routing-guided retrieval improves latent-space localization while preserving generation beyond direct memorization. 

---
# Separating Rate from Signal in Per-Token Masking Schedules in Diffusion Language Models 

**Authors**: Övgü Özdemir, Erdem Akagündüz  

**Link**: [PDF](https://arxiv.org/pdf/2612.07723)  

**Abstract**: Masked diffusion language models corrupt text by replacing tokens with a mask symbol, and in the standard formulation every token is masked with the same probability. Several methods make that probability depend on a per-token weight derived from a signal such as corpus frequency. Such a schedule can change three things at once: the masking rate, the spread of the weights across tokens, and which token receives which weight. Only the last carries token-level information, and reported gains have not been separated among the three. We give a protocol of three matched controls that separates them. Two practices accompany it: fixing the mean weight by construction, and a check, run before training, that the weights order tokens as intended. Using an $80$M-parameter model on WikiText-103, we apply the protocol to BERT similarity, which measures how typical a token is of its context. The BERT-weighted schedule improves test perplexity over the uniform baseline by $2.8\%$, but its weights average above one, so it also masks fewer tokens. A constant weight carrying no token-level information reproduces $79.1\%$ of the gain, and removing the mean shift while keeping the ordering leaves perplexity within seed noise of the baseline. For BERT similarity, the masking rate rather than the token-level assignment thus accounts for most of the in-domain gain, though a small assignment effect is not excluded; out of domain, $59.3\%$ of its gain on LAMBADA survives removing the mean shift. We then test two further signals at a matched masking rate. KeyBERT relevance, which measures how topical a token is, does no better than BERT similarity. The conclusion does not extend to corpus frequency: at a fixed rate and spread, frequency weights are worse than the same weights permuted, so there the assignment matters. 

---
# Sensing Downstream Uncertainty via Spectral-Adaptive Conformal Prediction 

**Authors**: Luis Marchante Arjona, Protim Bhattacharjee, Peter Jung  

**Link**: [PDF](https://arxiv.org/pdf/2612.07719)  

**Abstract**: Machine learning models onboard Earth observation platforms increasingly perform critical tasks autonomously, yet incoming sensor data can be degraded by calibration drift, detector artifacts and noise. Such disturbances shift the distribution between calibration and inference data without changing scene semantics: covariate shift. To study such integrated sensor-AI systems we turn to conformal prediction, which returns a set of labels rather than a point prediction and carries a finite-sample, distribution-free coverage guarantee: the true label lies in the prediction set with probability at least $1-\alpha$, provided calibration and test data are exchangeable. Distribution shift breaks exactly this condition. This work proposes a label-free framework that restores it. A first-order perturbation analysis identifies two quantities governing how far a prediction can move: the magnitude of the corruption, measured by the reconstruction error of a frozen autoencoder, together with the local sensitivity of the model, measured by its input-output Jacobian. Their product defines an ordinal score that partitions the input space into separately calibrated groups, a conformal Mondrian construction, so that the shift is absorbed among groups rather than corrected by density ratios. The framework requires no labels, no access to the test inputs and no retraining, reducing to one threshold per group. Across five remote sensing datasets spanning hyperspectral, multispectral and aerial imagery, three tasks, four CNN and foundation models and four corruption types, it attains the $1-\alpha$ level in up to 89% of configurations against 41% for weighted conformal prediction, the standard baseline under shift. It is optimal in the undercoverage versus set size trade-off in eight of ten dataset and severity pairs, with the most stable coverage across methods and provides operating limits at deployment. 

---
# STORM: Simplicial Topological Recurrent Models 

**Authors**: Mohamed Salah Jebali, Claudio Battiloro, Elvin Isufi  

**Link**: [PDF](https://arxiv.org/pdf/2612.07701)  

**Abstract**: Many dynamical systems, from traffic networks to water infrastructure, involve signals and interactions across nodes, edges, and higher-order groups. Existing temporal models often ignore this structure or use it only as preprocessing, while graph-based approaches remain limited to pairwise relations. We introduce Simplicial Topological Recurrent Models (STORM), recurrent architectures on simplicial complexes that embed simplicial operators into memory gates, allowing topology to shape hidden-state dynamics over time. We prove permutation equivariance, finite-horizon stability to bounded admissible topology perturbations, and a Rademacher-complexity generalization bound with explicit temporal dependence. Experiments on four datasets spanning traffic, hydraulic, and power systems show that STORM outperforms the strongest baselines at long forecasting horizons, with error reductions of up to 50%. For node-only forecasting, STORM and LightSTORM are highly competitive with strong graph models, with LightSTORM using up to roughly two orders of magnitude fewer parameters. Ablations further support the role of cross-order coupling and topology-aware hidden-state dynamics, even without observed edge inputs. Code available at: this https URL. 

---
# Rider: Effective Acceleration of Rollback-Capable Diffusion Language Models 

**Authors**: Xuning He, Qingyuan Shi, Binghuan Wang, Yu Wu, Xue Jiang, Yihong Dong  

**Link**: [PDF](https://arxiv.org/pdf/2612.07680)  

**Abstract**: Rollback-capable diffusion language models (DLMs) can retract and correct erroneous tokens. However, rolling back a single token can change hidden states at other positions. These changes make existing key-value (KV) caches difficult to reuse directly. Local corrections thus require full-sequence recomputation, substantially increasing inference costs. Efficient KV caching that supports rollback is therefore key to faster decoding at lower cost. In this paper, we propose Rider, a Rollback-aware Inference method for Diffusion with Efficient Revision. Rider identifies positions with consistent predictions across consecutive recomputations. It then caches and reuses their KV states and outputs. To keep these cached positions revisable, Rider periodically recomputes them. It also restores local computation after token changes or rollback. Because small confidence fluctuations can trigger frequent, ineffective rollbacks, we roll back only candidates whose maximum prediction probability drops by more than a threshold. Together, these mechanisms preserve revision capability while reducing both per-iteration computation and the extra iterations introduced by rollback. Across multiple models and benchmarks, Rider achieves up to a 7.50x speedup over native decoding with 73.31 percent fewer decoding steps and improves task scores over a SOTA baseline by up to 14.23 percentage points. Speedup over native decoding reaches 7.72x with long prompts, and stricter late-stage filtering cuts remaining steps by 39.1 percent. These results establish Rider as a highly efficient decoder that provides a new paradigm for accelerating rollback-capable DLMs. 

---
# Minimalist Recursive Self-Improvement: Autonomous Strategy Evolution and Its Stability Limits 

**Authors**: Yuxiang Lu, Dongjie Wang, Yanjie Fu, Yanyong Huang, Dong Han, Wei Fan  

**Link**: [PDF](https://arxiv.org/pdf/2612.07676)  

**Abstract**: Does sustained reasoning improvement require greater complexity in training design, training compute, and inference compute? We study Qwen2.5-Math-1.5B on a fixed, predominantly K12 mathematics corpus. Scaffolded supervised self-training (ScafRSI) improves over 22 generations but slows as entropy contracts sharply. Removing external scaffolds yields MinRSI, which learns directly from the base model via binary answer verification, rank-32 LoRA, and Dr. GRPO, without supervised warm-up, distillation, or learned reward models. Across three seeds, MinRSI matches ScafRSI's mean terminal accuracy in roughly one-tenth of its reported native accelerator-hours and surpasses it after 15 generations in under 30 A100-hours per text-only lineage. Uniform sampling sustains learning. Without length rewards, MinRSI more than doubles internal token efficiency. Under a shared 3,000-token inference budget, it outperforms long-reasoning baselines and rivals official Instruct performance, surpassing it on several benchmarks. Gains across 24 external mathematical views accompany generally modest non-mathematical degradation, with domain-specific losses. Programmatic reasoning emerges as a transient behavioral scaffold: Python code generation and simulated execution follow inverted-U trajectories across three dynamic Text seeds and Uniform, as do global and conditional execution benefits across three dynamic seeds, while accuracy rises. Forking matched R5 checkpoints into live Python training sustains tool invocation and improves tool-enabled accuracy at a cost to tool-free performance. Extending one online lineage to R17 reveals a mirrored failure mode: tool invocation rises while accuracy falls in both inference modes. These findings show that sustained self-improvement can accompany reductions in complexity and that strategy utilization is not a monotonic proxy for reasoning capability. 

---
# Logarithmic Interventions Suffice for Nonlinear Causal Representation Learning 

**Authors**: Haofan Cao, Zichen Hao, Zhichao You, Liang Guo, Tianrui Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.07642)  

**Abstract**: Causal representation learning aims to recover latent variables and their causal graph from nonlinear observations. However, existing identifiability results leave open full recovery under hidden multi-node intervention targets and replacement laws that vary across targets and environments. In this work, we show that same-unit factual-interventional pairs separate target identification from causal ordering. A minimum-code criterion over candidate residual charts and binary target codes recovers residual coordinates and intervention signatures (binary environment-target patterns) by selecting a minimum Hamming weight code consistent with paired invariances. After this alignment, coordinatewise normalization of environment density ratios isolates causal-order information from replacement distributions. We then introduce Conditional-foliation peeling (CFP), which compares the oriented-foliation structure of the resulting conditional CDFs to identify and recursively remove sinks, variables with no remaining children. For smooth scalar invertible-noise SCMs with an invertible decoder and fixed conditional supports, the paired laws identify endogenous variables up to permutation and componentwise strictly monotone transformations and recover the entire DAG, assuming positive paired-support densities and Terminal-response faithfulness (TRF). Any distinct nonzero signatures suffice, including codes of arbitrary rank and nesting. Matching upper and lower bounds show that the minimax number of labeled intervention environments, excluding the factual environment, is exactly $\lceil\log_2(d+1)\rceil$ for $d\ge2$. 

---
# Transition-Regularized Unit Attention: Goal-Conditioned Selection for Multi-Step Reasoning over Text 

**Authors**: Yao Wang, Katsumi Inoue, Weiqun Wang, Kun Gao  

**Link**: [PDF](https://arxiv.org/pdf/2612.07618)  

**Abstract**: Beyond surface-level comprehension, reliable multi-step reasoning over text is central to advanced language understanding: models must compose nonlocal evidence to derive conclusions. Yet models may exploit reasoning shortcuts, matching salient local patterns rather than selecting the entities, facts, rules, or propositions required by a query. Pretrained Transformer encoders preserve the natural-language input interface, but content-based attention and final-label supervision can leave intermediate unit selection weakly constrained; graph and proof systems provide stronger control but require structures absent from standard text tasks. We propose Transition-Regularized Unit Attention (TRUA), an end-to-end framework that models intermediate selection as a goal-conditioned transition distribution over text-grounded units, regularized by ordered reasoning paths or unordered evidence sets under one objective. We instantiate this framework with a two-branch unit-attention core separating inter-unit aggregation from query-guided step selection. Across entity-path and proposition-reasoning benchmarks, TRUA improves length generalization, aligns selection with reference transitions or evidence, transfers its supervision gains across attention cores, and more often retrieves all premises required by multi-step proofs than matched content attention. These results are consistent with reduced reliance on reasoning shortcuts and position TRUA as a practical route toward evidence-grounded reasoning without graph or proof structures as model inputs. 

---
# Language-driven quantification of tumor-infiltrating lymphocytes in breast cancer whole-slide images 

**Authors**: Michelle Stegeman, Frédérique Meeuwsen, Enrico Munari, Giuseppe Bogina, Mieke van Bockstal, Esther H. Lips, Jeroen van der Laak, Francesco Ciompi  

**Link**: [PDF](https://arxiv.org/pdf/2612.07604)  

**Abstract**: Vision-language models enable image analysis through natural language prompts. Here, we developed a framework that converts digital pathology image-text similarity from a pretrained vision-language model into a continuous biomarker score using a small annotated development dataset to select natural language prompts and similarity thresholds, without fine-tuning the model or training a downstream predictor. We evaluated the framework using tumor-infiltrating lymphocyte (TIL) quantification in breast cancer across 1,140 whole-slide images from triple-negative breast cancer (TNBC) and human epidermal growth factor receptor 2 (HER2)-positive breast cancer, including 82 images with pathologist-assigned visual TIL scores for framework configuration and 1,058 images from external cohorts for validation. Prompt-derived TIL scores showed performance within the range of three previously reported supervised TIL quantification methods and moderate to strong correlations with pathologist visual TIL scores (Spearman $\rho$ = 0.70-0.75). Associations with pathological complete response after neoadjuvant therapy were cohort- and subtype-dependent, with associations observed in both TNBC and HER2-positive biopsy cohorts. In 569 TNBC surgical resections, median-dichotomized prompt-derived scores stratified groups with significantly different overall survival (log-rank p = 0.012). These findings demonstrate that pretrained vision-language representations can support quantitative TIL assessment and provide a framework that could be explored for other quantitative biomarkers. 

---
# Solving Undiscounted Robust MDPs with General Uncertainty Sets 

**Authors**: Linus Heck, Kittiphon Phalakarn, Yun Chen Tsai, S. Akshay, Sebastian Junges  

**Link**: [PDF](https://arxiv.org/pdf/2612.07599)  

**Abstract**: Robust Markov decision processes (MDPs) model decision-making when the transition probabilities are known only to lie in uncertainty sets, such as KL-divergence or \(L_p\)-norm balls constructed from data. We study the undiscounted, indefinite-horizon setting, where the agent maximizes the worst-case expected total reward. Existing methods for this setting require uncertainty sets to be either polytopic or constant-support, excluding many uncertainty sets arising naturally from data. We give the first algorithm for uncertainty sets that need be neither polytopic nor constant-support. Our algorithm combines value iteration from below with a novel Bellman-like operator that provides a sound upper bound and hence a precision-based stopping criterion. In doing so, it addresses the difficulties posed by zero-reward states without requiring additional types of queries or structural modifications to the model. We conduct an experimental evaluation on MDPs from 24 standard benchmark families with up to millions of states. The experiments demonstrate that the new algorithm is competitive with prior baselines on constant-support models and that the novel algorithm efficiently handles arbitrary-support uncertainty sets with only limited additional overhead. 

---
# Out of Book: Predicting Human Chess Moves When Opening Theory Disappears 

**Authors**: Maria Rigaki, Sebastian Garcia  

**Link**: [PDF](https://arxiv.org/pdf/2612.07598)  

**Abstract**: Models trained on millions of online chess games can predict which move a human player of a given rating will choose. Standard chess, however, rewards memorization of opening theory, making it unclear how well these models generalize beyond familiar openings. We study this question in Chess960, a variant that randomizes the starting position of the pieces behind the pawns, reducing the usefulness of memorized opening lines. This setting allows us to examine whether better in-distribution prediction translates into better zero-shot transfer and adaptation. Comparing the same Lichess players in both variants, we find that Maia-3 predicts Chess960 moves markedly worse, with perplexity 1.6 to 1.9 times as high. Larger versions of the model predict standard chess better but Chess960 worse. This reversal is concentrated in the first 10 plies (five moves by each player), which standard evaluations exclude. Despite poorer zero-shot transfer, larger models adapt better: the largest model, fine-tuned on 256 Chess960 training games, outperforms the smallest model, fine-tuned on 65,536 games. Improvements extend to new players and previously unseen starting positions, with little loss in standard chess prediction. We introduce held-out test sets as a benchmark for human-move prediction beyond familiar openings. 

---
# Surface Similarity Alone Is Insufficient for Simulation Fidelity: Stable Factor Alignment for Mental Health User Simulation 

**Authors**: Jingkai Lin, Mingyu Chen, Xiaofen Xing, Liankai Huang, Lin Wang, Xiangmin Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.07594)  

**Abstract**: Mental-health user simulation requires plausible responses that reflect the dialogue history, yet counseling datasets typically provide only one observed continuation. Treating this continuation as the unique target can favor incidental wording over alternative expressions of compatible affective and behavioral states. We propose Stable Factor Alignment (SFA), which discovers recurring response factors through exploratory factor analysis and screens them for cross-validated predictability from profiles and dialogue histories. The retained factors define a weighted space for ranking candidate responses against the observation and constructing preferences for iterative direct preference optimization. Blind same-history comparisons indicate that surface-divergent, factor-close responses can remain relatively plausible. On a Chinese counseling corpus, SFA improves stable-factor alignment relative to the untuned backbone. In multi-turn interactions, SFA achieves the highest mean LLM-judged responsiveness and non-repetition among the evaluated systems. Text-similarity and specificity-continuity rankings favor other systems, while SFA's general-capability benchmark scores remain close to the backbone. These results support history-predictable response structure as an alignment target for one-to-many mental-health user simulation. 

---
# Self-Adaptive Online Continual Learning with Certified Timeliness on Embedded GPUs 

**Authors**: Zexin Li, Nikil Dutt, Jun Sheng, Arvind Easwaran, Cong Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.07583)  

**Abstract**: Online continual learning (OCL) lets safety-critical autonomous embedded systems adapt to environments that shift faster than fleet-trained models or cloud round-trips can follow. Perception must meet hard sub-second deadlines on one embedded GPU shared with training, yet existing runtimes serialize or coarsely alternate the two, underusing the GPU with no inference-timing guarantee. We present AOCL, a self-adaptive runtime co-running OCL training and inference that is timing-scoped, practical, and generalizable. Its Unified Adaptation Metric (UAM) couples streaming-accuracy drift to training-batch granularity; a lightweight feedback controller co-schedules both. Analysis bounds state recurrence, constant-sign sweeps, and per-window execution demand. Arrival-curve analysis gives inference-delay certificates under an explicit service contract; board measurements assess that contract under bursts and deadline changes. On Jetson Orin Nano and AGX Orin, AOCL achieves up to 11.6$\times$ and on average 5.15$\times$ higher training throughput than the strongest serialized and alternating baselines, with the lowest or tied-lowest deadline-miss rate in 13 of 15 measurements. Case studies on a high-fidelity driving simulator and a physical soft robot confirm practicality. 

---
# Contradictions Live in Cohomology 

**Authors**: Marcus Armstrong  

**Link**: [PDF](https://arxiv.org/pdf/2612.07574)  

**Abstract**: Autoregressive Transformers and message-passing graph networks reason by unrolling a fixed number of layers and projecting terminal states onto a probability simplex via softmax. This suffers from path-length decay on out-of-distribution (OOD) horizons and forces confident predictions even when premises contain cyclic contradictions. We introduce the \textbf{Harmonic Sheaf Reasoner (HSR)}, which reformulates relational inference as boundary-value harmonic equilibrium on an induced 2-cell cellular sheaf. HSR maps relational clauses to skew-symmetric generators in $\mathfrak{so}(d)$, lifts them onto $SO(d)$ via $R_e = \exp(A_e)$, and solves the discrete Dirichlet problem $L_0 X^* = 0$ with Newton-Schulz polar retraction onto $O(d)$. Combining $H^1$ harmonic holonomy projection ($\ker(\Delta_1)$) with 2-cell cocycle curvature, HSR isolates unfilled cycle conflicts and filled triangle contradictions to trigger selective abstention. We prove that harmonic equilibrium guarantees exact path-invariant composition independent of reasoning length when holonomy on $\pi_1(K^{(2)})$ vanishes, and establish unconditional global lower bounds on the 2-complex obstruction functional for contradictory cycles. A $184\text{K}$-parameter HSR trained on short cycles ($k \le 6$) achieves $1.0000$ accuracy up to $k=20$, $0.9826$ contradiction AUROC across variable-topology complexes, and $1.0000$ belief-revision accuracy on non-abelian $\text{CRRC-}S_4$ composition, outperforming $4.78\text{M}$-parameter CoT Transformers, $24$-iteration Looped Transformers, and $6$-layer Graph R-GCNs that reach $1.0000$ in-distribution but collapse OOD. Across all $12$ standard GraIL inductive KG benchmarks, HSR achieves the highest macro-average $\text{MRR}$ ($0.4546$ vs.\ $0.4159$ for Connection-GNN, $0.4110$ for R-GCN) with zero-shot cycle verification up to $0.6321$ AUROC. 

---
# Dual Encoder Vision Language Model for Transductive Zero-shot Land Usage Classification 

**Authors**: Aditya Panda, Usha K H, Vivekananda Hazra, Laxmi S, Rakshith K N  

**Link**: [PDF](https://arxiv.org/pdf/2612.07564)  

**Abstract**: Land use and land cover (LULC) maps describe the physical cover of the Earth's surface, such as forests, croplands, and water bodies, and how the land is used. Supervised classifiers perform well but need large annotated datasets that are costly to collect and transfer poorly across regions. Vision-language models (VLMs) such as CLIP avoid labels by matching each image to the closest textual class description, but face two obstacles in LULC classification. First, CLIP is pretrained mainly on ground-level photographs, whereas satellite tiles depict scenes from directly above. Second, zero-shot LULC classifiers usually label each tile independently, ignoring the thousands of unlabelled tiles available when a region is mapped. We propose a dual encoder based transductive zero-shot framework that addresses both. A satellite image encoder is trained contrastively to match a frozen CLIP encoder on co-located ground photographs. After training, both encoders' class scores are fused, so that the satellite image encoder contributes overhead-scene knowledge while the ground image encoder preserves CLIP's image-text alignment. Predictions are then propagated over a nearest-neighbour graph of all tiles whose strong edges require both encoders to agree, and lightweight adapters are used to reshape the features to separate difficult to classify classes. We evaluate the proposed approach on EuroSAT and BigEarthNet in both the inductive and transductive settings, where it outperforms the compared methods. 

---
# Private in Isolation, Revealing in Sequence: Privacy Games for Multi-Turn LLM Prompts 

**Authors**: Ahmad Mohammadi, Ivan Habernal  

**Link**: [PDF](https://arxiv.org/pdf/2612.07555)  

**Abstract**: People interact with large language models (LLMs) across many turns about sensitive topics such as medical conditions, legal disputes, and workplace problems. Each prompt can look harmless on its own, but the prompts together often reveal a fixed secret. Existing defenses, from sensitive-word removal to formal single-turn privacy mechanisms, treat each prompt in isolation and do not bound this sequence-level leakage. We ask how much a mechanism can limit what a whole session reveals, and whether a mechanism that runs one turn at a time can get close to that limit.
We formalize this setting as fixed-secret sequential obfuscation. At each turn a mechanism releases a prompt drawn from a public candidate set. An adversary who knows the mechanism watches the whole sequence and updates its guess about the secret. The goal is to bound the privacy leakage of the whole session, not of any single prompt. We propose two mechanisms: a globally optimal mechanism whose complexity grows exponentially with the number of turns, and a sequential mechanism that optimizes one turn at a time. It stays practically deployable but is only locally optimal. We prove that its per-turn constraints still imply a lower bound on the adversary's final error over the whole session.
We test our methods on biomedical and legal question-answering tasks. The guarantee covers the mechanism's selection among public candidate prompts. The sequential mechanism keeps the Bayes-optimal adversary close to the prior floor, improves the privacy-utility tradeoff over simple rewrites and single-constraint mechanisms, and stays within a few percent of the globally optimal mechanism's utility cost. 

---
# When Can You Trust a Jev Probability? Typed Decision Models as Measurements 

**Authors**: Rafet Sifa, Rajkumar Ramamurthy, Tobias Deußer, David Berghaus  

**Link**: [PDF](https://arxiv.org/pdf/2612.07552)  

**Abstract**: Typed decision models such as Jev answer a question about an input with a probability for each declared answer instead of text. Asked of every record in a collection, such a question becomes a probabilistic semantic predicate whose mean estimates how often a concept holds, provided it is calibrated on that collection. Many of the current models obtain the probabilities by restricting the next-token distribution of a language model to the declared answers. The reliability of these probabilities therefore depends on training and on the inputs. We study which objectives for supervised fine-tuning and reinforcement learning yield calibrated probabilities. Cross-entropy training grows overconfident as it fits the labels, and rewarding only correct answers puts all probability on one answer. Temperature scaling largely fixes calibration in both cases, but after the correctness reward, the confidence no longer separates right from wrong answers. A Brier-score term in the reward keeps most of this separation. Experiments confirm these findings. They also show that models trained with a single label per example are hardly less confident on inputs on which human annotators disagree than on clear ones, and that Jev and other decision models stay confident when the evidence is removed from the input. We conclude with requirements for using typed decisions as measurements and a list of open problems. 

---
# CausalNarrative: Benchmarking Counterfactual Reasoning in Large Language Models with Corresponding Rules and Narratives 

**Authors**: Bowen Deng, Jingyu Yang, Daifeng Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.07472)  

**Abstract**: Counterfactual reasoning in natural narratives requires large language models (LLMs) to identify causal mechanisms and judge whether the evidence determines a counterfactual outcome. Existing benchmarks cover diverse causal tasks and representations, but it remains unclear how expressing the same causal problem as rules or narratives affects such judgments. We introduce CausalNarrative, a benchmark of 1,000 problems derived from structural causal models and solved by exact enumeration. Each problem has one explicit rule text and three corresponding narratives, yielding 4,000 evaluation texts. Diagnostic evidence constraints and rare counterexamples distinguish logically necessary outcomes from plausible predictions. Human review finds that 92.17% of 600 sampled narratives preserve the source answer. Across three LLMs and three repeated runs, mean accuracy drops from 97.38% on explicit rules to 32.46% on narratives, while extended rules of comparable length yield 97.01% accuracy. For the evaluated models, strong rule-based counterfactual performance does not carry over to the corresponding narratives. 

---
# Verified Experience and Shared Skills for Safe, Speedy, Self-Evolving Coding Agents 

**Authors**: Guangyuan Wang, Wei Deng, Langlin Wan, Yinling Zhang, Shilong Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.07455)  

**Abstract**: Coding agents often meet similar failures across sessions, yet a new session usually starts without what earlier sessions learned. We present the self-evolution layer of S-Code, an open-source coding harness that turns an agent's verified repairs into short reusable lessons, called Experiences, while model weights and agent code stay fixed. The harness distills a candidate Experience when a failing check passes after an edit and admits it to later sessions only after approval; a published Skill reaches other agents once two evaluators other than its publisher report qualifying results. On recurring coding and terminal tasks, Experiences raised success over no memory by 10.6 and 12.0 percentage points at two call budgets, both significant after Holm correction, and used 22 to 23% fewer model calls per solved task. Their success also exceeded that of a summary memory built from the same source runs in every suite and at both budgets. Gains were largest on targets that share the source procedure and smaller on adapted subsets of nine public benchmarks. A coding agent's verified repairs can thus become lessons that it and its team reuse under explicit control. Project page: this https URL 

---
# CM-FTL: Federated Transfer Learning for Cross-Metric Trajectory Similarity Computation in Road Networks 

**Authors**: Zhehao Dai, Peilun Yang, Hanchen Wang, Xiao Han, Wenjie Zhang, Ying Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.07453)  

**Abstract**: Trajectory similarity learning is fundamental to trajectory data mining and is increasingly important as edge devices and unmanned aerial systems generate massive trajectory data. Real-world trajectory applications generally require support for multiple similarity metrics. Meeting this requirement in distributed real-world settings presents two key challenges. First, existing approaches typically train a separate model from scratch for each metric, limiting knowledge reuse and increasing costs, while joint learning across metrics remains difficult because their supervision signals can be inconsistent or conflicting. Second, trajectory data are distributed across regions with heterogeneous distributions, leaving data-sparse regions with insufficient trajectories and labeled pairs for reliable metric-specific learning. To address these challenges, we propose CM-FTL, a federated transfer learning framework for cross-metric trajectory similarity computation. CM-FTL separates a shared trajectory encoder from metric-specific heads, enabling collaborative learning of metric-agnostic representations. For data-sparse target regions, it initializes the target model with the federatively learned encoder and uses source-region metric heads as teachers to provide soft similarity distributions, thereby transferring ranking knowledge across metrics while mitigating negative transfer. Experiments on two real-world trajectory datasets with multiple similarity metrics demonstrate the superiority of CM-FTL in knowledge transfer across metrics and regions. 

---
# Repo2Reproduce: An Agentic System Guided by Skills and Tools for Reproducing ML Research on AMD ROCm 

**Authors**: Chaitanya Manem, Pretam Ray, Gaurav Sarkar, Umang Pandey, Pratik Prabhanjan Brahma, Emad Barsoum  

**Link**: [PDF](https://arxiv.org/pdf/2612.07445)  

**Abstract**: Reproducing a published machine-learning result requires reconstructing a scientific protocol from evidence scattered across a paper, its appendices and associated code repository, then keeping that protocol intact while adapting the software to available hardware. While developing an automated workflow with general-purpose software coding agents, we observed three recurring failures: unconstrained agents skipped or reordered reproduction stages, selected convenient repository defaults instead of the settings authors reported, and finally if there is a need to rewrite kernels and libraries for reproducing results onto a different hardware platform, the performance could remain far from the paper target even if the agent produces a functionally correct port. In this paper, we describe the design and evaluation of Repo2Reproduce, a working agentic reproduction system built at AMD and being piloted with internal AI research and engineering teams, along with the lessons we learned building it. It empowers LLM calls with purpose-built skills for scientific configuration recovery, execution repair, and result verification, together with tools for repository analysis, controlled experiment execution, and porting repositories that may have CUDA-specific kernels to ROCm, using GEAK as a specialized tool. We also created Repo2ReproduceBench, a 25-task benchmark of research papers from top AI conferences to evaluate the performance of our agent. As compared against a general-purpose coding agent, Repo2Reproduce improves the overall claimed results match rate from 52% to 84%. Additionally, we also discuss detailed case studies on selected repositories from the benchmark. We release our codebase here Repo2Reproduce 

---
# EdgeVDB: A 324 KB Vector Database for Sub-Millisecond On-Device RAG 

**Authors**: Jigyansha Jeevan Rout, Amlan Anurag  

**Link**: [PDF](https://arxiv.org/pdf/2612.07423)  

**Abstract**: Retrieval-augmented generation is moving onto phones and other edge devices, where the retrieval layer must fit in a small binary, run without a server, and perform well on mobile processors. We present EdgeVDB, an open-source embedded vector database written in C++17 with a single C interface used by Kotlin, Swift and Python bindings. Around an HNSW index it packages lexical (BM25) and structural ranking signals, a rule-based entity graph, an object and relation store, and device-to-device replication, in a 324 KB library. We evaluate the index on real sentence embeddings on four Android devices with processors from two vendors: a flagship (Snapdragon 8 Gen 3) and three mid-range chips. On all four, EdgeVDB is the fastest engine we tested at high recall. Over 57,638 vectors it reaches 0.994 recall@10 at a median of 0.48 ms per query on the flagship and 0.61 to 0.72 ms on the mid-range devices, which is 1.7 to 2.3 times faster than hnswlib and zvec at the same recall, 6 to 12 times faster than an exhaustive scan, and roughly two orders of magnitude faster than sqlite-vec. Two things make this possible. First, we document and quantify a pitfall in HNSW construction that mature libraries avoid but that is easy to introduce: when over-full neighbour lists are trimmed by distance alone, the long-range links kept by diversity-based selection are lost, and on tightly clustered data recall plateaus regardless of search effort. Second, we describe a low-memory incremental way to keep neighbour lists diverse, which costs one byte per node and brings build time back to that of distance-only trimming. We close with design lessons from building for mobile processors, including why quantised (int8) graph traversal does not yet pay off there. 

---
# MiniMax Sparse Attention 2: Hardware-Efficient Long-Context Modeling at Frontier Scale 

**Authors**: Xunhao Lai, Vito Zhang, Yufeng Yang, Weiqi Xu, Xiaoyu He, Xiaolong Li, Yanxi Wu, Haichao Zhu, Qingliang Zhang, Da Chen, Zihang Ma, Xingyi Han, Yulong Ao, Songquan Zhu, Jinkai Hu, Zhaowu Pan, Zekun Li, Jiayao Li, Ziyao Ren, Simin Xiong, Jingkai Zhou, Haohai Sun, Pengyu Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.07395)  

**Abstract**: Sparse attention bounds the number of tokens each query attends to, yet reducing theoretical FLOPs does not automatically translate into end-to-end speedups. On modern GPUs, realized efficiency is governed by matrix-units arithmetic intensity, special-function hardware throughput, and the orchestration of computation, communication, and memory access. We present MiniMax Sparse Attention 2 (MSA2), which is co-designed with these hardware constraints. The Main Branch introduces a shared-KV MQA with expanded query heads and larger head dimensions, which elevates arithmetic intensity, amortizes softmax exponential costs, and enables fine-grained block selection. The Index Branch scores blocks by a simple maximum over multi-head logits using only low-precision matrix multiplications and max reductions, and compresses its keys with a learned softmax pooling. A 2-layer lookahead further feeds each indexer from earlier hidden states, moving index scoring and KV loading off the critical path and enabling full KV-cache offloading during decoding. On the systems side, we develop highly efficient kernels for sparse attention, Top-k selection, and the KL loss that achieve high hardware utilization. For training, our context-parallel system, MagiSparse, balances causal workloads and overlaps mask-aware, hierarchical KV communication with computation at low compute-unit cost. Deployed in every attention layer of MiniMax-M4, MSA2 reduces the per-token, per-layer KV cache by 4 times over MiniMax-M3 and achieves 4.48 times and 8.00 times the sparse attention TFLOP/s of MSA in FP8 prefill and decoding. 

---
# Coverage as a Constraint: Learning Dual-Ascent Calibration for Conformal Quantile Forecasting 

**Authors**: Zhijin Wang, Senzhen Wu, Jing Cao, Ruyu Liu, Xiufeng Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.07369)  

**Abstract**: Probabilistic time-series forecasting needs prediction intervals with distribution-free coverage guarantees. Split conformal prediction provides them through a frozen calibration constant that cannot adapt to forecast horizons, variables, or drift, while Adaptive Conformal Inference (ACI) adapts a single symmetric scale online. We introduce LaCQF (Lagrangian Conformal Quantile Forecaster), which casts the two one-sided coverage requirements as explicit constraints of a stochastic program whose exact penalties are per-side pinball objectives. From this one program LaCQF derives three components: a calibration-aware Lagrangian training loss for the quantile backbone, asymmetric margins warm-started per (horizon, variable) cell by split conformal on the validation set, and an online update that shifts each side's margin tensor by a pooled, multiplier-type step, so that an over-covered side can tighten on its own. We prove (i) that the training loss is minimized exactly at the nominal per-side quantiles and that its miss weight $2/\alpha$ is the unique weight with this property; (ii) that the online margin update coincides exactly with gradient descent on that loss after an explicit step-size rescaling; and (iii) an ACI-type coverage-tracking bound of order $O(1/(\gamma T))$ under arbitrary shift, which for the deployed projected update guards against under-coverage. Across eight benchmarks, and in a backbone-controlled comparison over three seeds, LaCQF reaches near-nominal coverage (0.897 vs. 0.855-0.879 for no calibration, split conformal and ACI on identical weights) with the best Winkler score. Its intervals are not narrower at unequal coverage, but they are narrower at matched coverage, and the Winkler advantage grows with the horizon and the number of variables. 

---
# ONE-MS-1: A Micro-Services Based Network Traffic Dataset 

**Authors**: Pedro R. Tomas, Jorge Proença, Tomás Dias, Luis Rosa, Luis Cordeiro, Tarik Taleb, Tiago Cruz  

**Link**: [PDF](https://arxiv.org/pdf/2612.07368)  

**Abstract**: The shift towards cloud-native applications has been accelerating in recent years, constituting a paradigm shift that is heavily distributed by nature, taking advantage of features such as scalability, flexibility, and high availability. However, this evolution also introduces various security challenges. From a networking perspective, the large number of interconnected components and their intricate communication patterns make detecting and mitigating traffic anomalies a complex task. Beyond identifying network traffic anomalies, it is also important to identify their source, as well as to be able to trust the outputs of the selected AI/ML techniques and models, which should also be resilient to attacks coming from other AI/ML models (which is common in adversarial scenarios). Nevertheless, to be able to develop such models, suitable cloud-native datasets are required, ideally accompanied by a known and comparable feature vector, which is often insufficient or nonexistent at all. To tackle this issue, this paper presents the ONE-MS-1 dataset. 

---
# FieldProbe: Evidence-Grounded Composition of Hidden Force Fields in World Models 

**Authors**: Ruiqi Wang, Jingtong Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.07343)  

**Abstract**: Video and world models observe moving objects but not the invisible fields, such as gravity or electric fields, that move them at a distance. We introduce FieldProbe, which makes such fields readable to a world model. A reader turns a short probe video, in which a few probes move through the field, into acceleration maps. We compose these maps with the known physical law for each object's coupling, the strength and sign with which it responds to the field. The reader learns only from the probes' own measurements, separately from any predictor, so one reader serves several world models; true field maps are the oracle reference (perfectly read maps). The hard case is a coupling that no probe shares: in $a=g+\eta E$, the two probe species (neutral and unit-charge) reveal $g$ and $g+E$, and every other coupling needs a combination of the two. We score predictions with the twin difference score (TDS): 1 when the change in motion caused by changing only the field or only the coupling is predicted exactly, 0 when it is ignored. In a latent world model on frozen V-JEPA 2.1 features, a pre-registered evaluation on 805 new groups passed all three primary tests: the fixed law beat learned composition by 0.42 TDS at couplings $\pm 1.5$, outside the training range (0.32 at the training couplings); the reader beat interpolation by 0.37 with six probes per species on new fields from the training families; and the predictor responded to true maps (0.53). In a separate development experiment, the same probe-video fields, measured at every probe site and given to two object-centric world models, extend the method to several objects (TDS of the object whose coupling changes: 0.77 for a model given object masks and 0.27 for one that must find the objects; 0.03 and -0.05 without the field); with six probes per species, the unchanged reader adds 0.15 and an unresolved 0.03 TDS over interpolation. 

---
# GaitDiffusion: Diffusion-based Gait Generation Conditioned on Parkinson's Severity 

**Authors**: Damián Benasco, Abián Torres, David Rodriguez-Cianca, Pablo Lanillos  

**Link**: [PDF](https://arxiv.org/pdf/2612.07329)  

**Abstract**: Generating full-body gait that reflects Parkinson's disease severity is challenging due to its heterogeneity and the complex underlying causes. Moreover, clinical motion datasets are small and imbalanced. We present GaitDiffusion, a generative model for synthesizing full-body pathological gait conditioned on an ambulatory medical scale, i.e., the Unified Parkinson's Disease Rating Scale. GaitDiffusion is a two-stage latent diffusion framework, where i) a convolutional variational autoencoder compresses motion into a compact latent space with embedded clinical structure, and ii) a Diffusion Transformer denoises the resulting latents with classifier-free guidance towards the right severity level. A range-of-motion (ROM) loss supervises sagittal joint amplitudes in the decoded motion, endorsing realistic gait patterns. We evaluated the model under the multi-site CARE-PD dataset and compared against other methods in the literature. Results show that GaitDiffusion achieves a mean sagittal lower-limb ROM that decreases monotonically with severity, with a mean absolute relative ROM error of 5.3\% and yields 84.4\% correct severity classification with a classifier trained on real gait and tested on generated synthetic gaits. GaitDiffusion performs competitively with state-of-the-art non-diffusion approaches while providing a more parsimonious, easy-to-train, and extendable model, as its continuous latent representation enables differentiable biomechanical supervision, such as ROM. 

---
# Kalman Posterior Sampling with Diffusion Priors and Simulation-Based Likelihoods 

**Authors**: Gérôme Andry, Thomas Savary, François Rozet, Gilles Louppe  

**Link**: [PDF](https://arxiv.org/pdf/2612.07328)  

**Abstract**: In science, measurements are often modeled by stochastic numerical simulators whose randomness is non-Gaussian and whose likelihood and gradients are rarely available. Diffusion posterior sampling usually assumes all three, which rules these simulators out. We introduce Kalman Posterior Sampling (KPS), a sampler in which the diffusion prior and a statistical linearization of the likelihood defined by the simulator enter a common Kalman update through their moments, using simulations alone or gradients when the simulator is differentiable. An inner Gibbs loop keeps the iterates consistent with the diffusion process, preventing errors from accumulating across steps. On latent fluid dynamics and scientific inverse problem benchmarks, KPS outperforms state-of-the-art samplers in accuracy with as few as 16 particles, delivers close-to-calibrated uncertainty, and captures multimodal posteriors even from black-box simulators. 

---
# From RAGs to rich responses. Enhancing LLM reliability through retrieval-augmented generation 

**Authors**: Holle Meding, Aurel Daugs  

**Link**: [PDF](https://arxiv.org/pdf/2612.07324)  

**Abstract**: How can Large Language Models (LLMs) be made reliable for historical research? This article tests a retrieval-augmented generation (RAG) pipeline combining models with vector-based retrieval from a corpus of the German newspaper DER SPIEGEL. Results show that while RAG reduces hallucinations, results vary in quality. We argue that its value depends on domain expertise, parameter optimisation, and transparent documentation, supporting but not replacing historical interpretation. 

---
# ReviewBench-M: Evaluating Repository-Level Maintainability Agents from Real Code Reviews 

**Authors**: Peiyang Liu, Liang Wang, Nan Yang, Furu Wei, Xi Wang, Wei Ye  

**Link**: [PDF](https://arxiv.org/pdf/2612.07307)  

**Abstract**: LLMs increasingly write production code, yet most benchmarks only check expected test outputs. Selected on test pass rates, models grow strong at passing tests while code maintainability goes unmeasured. In real pull requests, reviewers ask authors to decouple modules, clean up APIs, simplify logic, or remove duplicate code on branches where tests already pass. We present ReviewBench-M, a benchmark of 100 code-review tasks across 91 GitHub repositories, 13 languages, and 7 offline Docker lanes spanning modularity, API design, duplication, complexity, testability, and readability. In offline containers without later Git history, agents edit code to address the review. Patches that compile and pass existing tests are graded by three LLM judges from distinct model families (given downstream callers and the human merged fix to check completeness while allowing alternative designs) and static complexity and duplication checks. Across 13 models (1,300 runs), 90.1% of patches compile and keep existing tests passing. Yet keeping tests green does not resolve the review: 51.9% of test-passing patches fail maintainability review due to partial migrations, thin wrappers, or silent bugs on untested paths. Only 43.3% of runs earn unanimous three-judge approval, led by Claude Fable 5.2 (72%) and GPT-6.1 Terra (71%), while open-weight Kimi-K3 hits 40% and models keeping tests green on over 95% of tasks score as low as 26%. 

---
# When Does Cascade Forgery Work? Exploitability Conditions for Engagement-Injection Attacks on Propagation-Based Misinformation Detectors 

**Authors**: Abdulhady Abas Abdulla, Hussein Mohammed Ali, Fatemeh Daneshfar, Mourad Oussalah  

**Link**: [PDF](https://arxiv.org/pdf/2612.07266)  

**Abstract**: Propagation-based misinformation detectors use cascade structure, although engagement is easier to manufacture than persuasive text. We formalize cascade forgery, a budgeted, insertion-only attack that adds accounts and engagements to a false claim's cascade without changing its text. Success requires relevance (the victim depends on an attacker-controllable channel) and reachability (the perturbation crosses its decision boundary). We operationalize these as clean-data C1 and reference-suite C2; the five-point C1 cutoff is an empirical screen, while strict necessity applies only to relevance as $\delta \to 0$. Mean readout bounds pooled displacement via $(B+q)/(1+B)$, unlike max readout, motivating a defender-side audit. Structure-only attacks achieve at most 1% success against Bi-GCN on Twitter15/16 and 0.6-2.8% against the signature detector on UPFD/GossipCop, where tested budgets do not cross its decision boundary. With benchmark account pools, cross-architecture feature-aware transfer achieves 76.3% success against UPFD-SAGE at $B=0.1$, often inducing confident errors that bypass review; evasion of independent bot detectors remains unestablished. Fitted on two corpora, relevance predicts held-out attack success better than budget (area under the receiver operating characteristic curve, 0.74 versus 0.45). Directional reachability adds no reliable attack-independent gain: its PolitiFact advantage disappears under leave-one-attack-out. Bounded readouts resist on PolitiFact by ignoring the user channel, but help only partly on GossipCop. 

---
# Confidently Wrong: Auditing Plausibility Bias in GUI Grounding Verifiers 

**Authors**: Muhammad Rashid, Ilkin Masimov, Bin Kang  

**Link**: [PDF](https://arxiv.org/pdf/2612.07265)  

**Abstract**: GUI grounding models map instructions to on-screen coordinates, letting agents operate software directly from pixels. Because an incorrect click can be irreversible, a learned verifier that screens a predicted location before the agent acts has become a common safeguard. We audit this safeguard and find it rests on a flawed assumption: existing grounding verifiers judge plausibility, not correctness. On ScreenSpot-Pro an off-the-shelf verifier accepts 64.7% of plausible-but-incorrect predictions, and for four of five grounders it rejects fewer than half of all wrong clicks. A probe that holds correctness fixed while varying visual plausibility localizes the failure: the verifier separates a correct target from the grounder's own second choice by 15.2 points on text elements but by only 0.9 points on icons. The safeguard fails wherever the right and wrong elements look alike, which is the defining condition of professional software. The defect is installed by supervision, and we remove it: training the same 2B model against plausible-yet-wrong negatives raises held-out AUROC from 0.770 to 0.801 on GUI-AIMA and from 0.870 to 0.904 pooled over five grounders under a leakage-free protocol, recovers the confident errors self-referential signals miss (0.765 against 0.567), and yields +1.83 points through a correctness-gated correction layer. We release code, per-fold splits, and probing protocols at this https URL. 

---
# SpoTTA: Precise Event Spotting Through Practical Test-Time Adaptation 

**Authors**: Ahmad Sait, Shyma Alhuwaider, Merey Ramazanova, Andrés Villa, Abdelrahman Eldesokey, Anthony Cioppa, Katie Mills, Johsan Billingham, Kerry Peek, Bernard Ghanem, Silvio Giancola  

**Link**: [PDF](https://arxiv.org/pdf/2612.07256)  

**Abstract**: The task of precise event spotting consists in locating the exact frames at which events occur in a long, untrimmed video. Across a realistic dataset of historical football footage, visual shifts caused by new camera viewpoints, environmental conditions, athlete genders and broadcast technology can hinder spotting performance. Moreover, when events are sparse throughout the game, self-training can reinforce biased predictions toward the dominant background class. To address these limitations, we propose SpoTTA, a practical test-time adaptation framework for precise event spotting that addresses continuous visual drift and extreme event sparsity. SpoTTA introduces (1) a confidence-gated action-clip memory bank that concentrates the self-training signal on the sparse event clips, (2) an adaptive source-free batch-normalization tether that pulls the running normalization statistics near their frozen source values, and (3) a drift-adaptive teacher update scheduler. We evaluate SpoTTA on an historical World Cup dataset HistWC that covers three decades of naturally shifting football broadcast, with frame-level header annotations. Our results show that SpoTTA robustly handles a long stream of era transitions and distribution shifts without collapsing, raising average tight mAP from the unadapted source model's performance of $48.03$ to $52.02$, enabling consistent automated analysis of historical football footage. 

---
# Whose CLIP Is It Anyway? Watermarking Contrastive Vision-Language Models via Prompt Preferences 

**Authors**: Akshit Jindal, Saket Anand, Chetan Arora, Vikram Goyal  

**Link**: [PDF](https://arxiv.org/pdf/2612.07253)  

**Abstract**: The need for model-level ownership verification grows as checkpoints are fine-tuned, distilled, and republished beyond their provider's control. For vision-language models such as Contrastive Language-Image Pretraining (CLIP), existing watermarks do not directly match their prompt-conditioned similarity interface, since many assume closed-set outputs or deliberately induce misbehavior. We propose a behavioral watermark that encodes a secret 64-bit signature as prompt preferences while preserving broad model utility. Our method constructs two prompts with a shared class stem and disjoint secret trigger suffixes, then trains the image encoder to enforce a pre-assigned preference for each of the 64 key images. A Hamming test verifies the signature from similarity-score gaps, using either scores returned by the suspect model or scores computed locally from its image embeddings and the released model's committed text embeddings. Across 96 watermarked models on six OpenAI CLIP backbones, SigLIP, and SigLIP 2, we achieve a watermark success rate of 100 percent with zero observed false positives on unwatermarked models. The signature survives three-tier robustness testing against general, adaptive, and leakage attacks. Successful watermark removal is achieved only at substantial utility cost or with leaked private material. Prompt-preference signatures thus provide strong black-box lineage evidence to determine model ownership. 

---
# Tracing What LoRA Learns in Continual Biomedical Vision-Language Adaptation 

**Authors**: Zhengshan Wang, Yingxu Wang, Yang Zhang, Xinxin Wang, Yuchao Hou  

**Link**: [PDF](https://arxiv.org/pdf/2612.07248)  

**Abstract**: Continual biomedical vision-language models must acquire new imaging tasks even after earlier patient images become unavailable. Task-specific prompts, adapters, and experts can isolate interference, but often enlarge the model state or inference path as tasks accumulate. Reusing one visual LoRA instead keeps the trainable parameter count and inference architecture fixed. Existing continual LoRA methods mainly regularize its factors or derive update subspaces from historical features and gradients. These constraints may locate historical feature directions without recording the LoRA correction learned there, leaving domain-specific adaptation vulnerable to unobserved drift. We introduce LoRA Residual Memory (LRM), which pairs class-aggregated historical activations with their LoRA residuals: each activation locates domain-relevant internal context, while its residual records the learned correction. Historical support directly constrains this relation, and transient pre-update feature support stabilizes incoming samples. Residual Calibration addresses remaining mismatch after optimization. LRM thereby provides residual-level dual support for continual biomedical VLM adaptation. It retains one fixed-size LoRA without old images or previous-model copies. Among the evaluated continual methods, LRM attains the highest final accuracy in all five QuiltNet orders and the highest average across the evaluated BiomedCLIP stream stages. 

---
# Neuro-Symbolic Out-of-Distribution Detection via Scene Graph Reasoning 

**Authors**: Konstantin Kirchheim, Krzysztof Czarnecki, Frank Ortmeier  

**Link**: [PDF](https://arxiv.org/pdf/2612.07247)  

**Abstract**: Out-of-distribution (OOD) detection is essential for deploying neural networks in open-world settings, yet many existing detectors operate on neural statistics and provide limited insight into why an input is considered anomalous. We propose Scene Graph Reasoning (SGR), a neuro-symbolic OOD detection framework that maps images to object-centric predicate structures, where unary predicates encode object properties, while binary predicates encode relations between objects. SGR uses a Markov Logic Network to score each image according to how well its extracted structure satisfies weighted first-order constraints. The resulting detector is interpretable and does not require task-specific training of additional concept detectors on the evaluation datasets. To construct effective knowledge bases automatically, we introduce an LLM-guided multi-objective evolutionary search that jointly optimizes detection performance and constraint complexity. Experiments on RIVAL10, CUB-200, and Celeb-A show that SGR is highly effective on structurally regular domains. Our code is publicly available. 

---
# AraCuisine: Culturally Grounded Instruction-Tuning and Benchmarking for Arabic Culinary Reasoning 

**Authors**: Abed Alhakim Freihat, Younes Samih, Sarfraz Ahmad, Mostafa Awad, Mohamed Anwar, Farah Atif, Momina Ahsan, George Ibrahim, Fajri Koto, Preslav Nakov  

**Link**: [PDF](https://arxiv.org/pdf/2612.07244)  

**Abstract**: An Arabic recipe can tell us more than how to cook a dish. Its name, ingredients, and preparation steps can offer clues to where it comes from and whether it meets dietary or religious requirements. Yet, few resources are available for training and evaluating models to understand cuisine. To bridge this gap, we introduce AraCuisine, which consists of an instruction-fine-tuning corpus (AraCuisine-IFT) and a benchmark (AraCuisine-Bench) for Arabic culinary reasoning. To build AraCuisine-IFT, we applied semantic normalization to 65K Arabic recipes, mapped ingredient names to canonical forms, and used symbolic rules to check constraints. We rewrote the instructions while preserving their task labels and supporting recipe evidence, obtaining 475K instruction--response pairs. We further created AraCuisine-Bench, which contains 1,532 human-validated questions, each with five answer choices, covering culinary facts, preparation steps, place of origin, as well as dietary and religious constraints. Our experiments show that fine-tuning on AraCuisine-IFT yields accuracy gains ranging from 2.43 to 9.22 percentage points across five models, over corresponding baselines. Our code, benchmark metadata, and evaluation scripts are freely available at this https URL. 

---
# GraphGram: Compressing LLM Input Embeddings with Shared Spelling Graphs 

**Authors**: Chenyang Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.07240)  

**Abstract**: A pretrained language model stores a separate input vector for each token, including tokens that share much of their spelling. We present GraphGram, which reconstructs selected input rows from exact token spellings while keeping the tokenizer and decoder fixed. When two token spellings share a constituent built from the same ordered parts, their graphs reuse its hidden representation. On Qwen3.8-27B, the selected dense ASCII/Latin rows occupy 35.5 times as many bytes as the complete GraphGram export when a graph isomorphism network composes the byte-pair encoding graph. With this replacement, mean perplexity on held-out WikiText-103 rises by 7.0% over the unchanged model across 5 independently trained fits. CARVQ, which uses residual quantization and a learned correction, achieves higher mean row cosine similarity than GraphGram on the same rows. The ranking reverses on held-out text: the frozen decoder has higher mean perplexity with CARVQ (11.58) than with GraphGram (10.96). 

---
# Validating Identifying Functionals Across Causal Diagrams 

**Authors**: Santtu Tikka  

**Link**: [PDF](https://arxiv.org/pdf/2612.07232)  

**Abstract**: Causal identification results are stated relative to one causal diagram, yet diagrams are routinely revised, contested, and reused. When an identifying formula, that is, a functional of the available input distributions, has already been derived and possibly estimated, the practical question is whether the same functional remains valid under another diagram. We formalize this validation problem for arbitrary finite collections of observational, conditional, and interventional input distributions over discrete, continuous, or mixed variables and solve it through derivation DAGs: directed acyclic graphs that explicitly encode how the functional was obtained from the inputs. A derivation DAG separates a graph-free symbolic computation, which builds the identifying formula, from a finite certificate of separation statements. Our main theorem shows that if every step of a derivation obtained in a source diagram also applies in a target diagram, the identifying functional is valid in the target; checking this takes one separation test per do-calculus step. 

---
# Harness-AD: A Plug-and-Play Evidence Verification Framework for Frozen Anomaly Detectors under Continual Appearance Drift 

**Authors**: Chengcheng Xing, Zhenwen Ji, Yibowen Zhao, Yonghui Xu, Lizhen Cui, Yanyu Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.07216)  

**Abstract**: Industrial anomaly detection on production lines faces continual appearance drift: illumination, imaging conditions, and material batches change, while genuine defects remain rare and often subtle. A frozen detector may mistake benign changes for defects or miss local faults, and additional observations do not necessarily resolve the ambiguity. We introduce Harness-AD, a plug-and-play framework that verifies and selectively corrects predictions from frozen industrial anomaly detectors. It calibrates heterogeneous detector outputs and screens their reliability under mild appearance perturbations. Claims requiring further examination are supported by local visual cues that undergo review before being admitted as evidence. For unresolved defect and benign explanations, Harness-AD prespecifies a repair intervention and a matched control, validates both edits, and compares their responses from the same detector. A bounded verification policy then accepts a supported label, requests targeted evidence, or abstains. Across 30 tasks in the MTD continuous-drift benchmark, Harness-AD improves image-level accuracy by 12.13--27.46 percentage points and recall by 20.27--58.07 points over four corresponding frozen detectors, while maintaining 97.99--99.70% decision coverage. The code will be made public once the work has been accepted. 

---
# Automatic uncertainty evaluation for determining the number of components in nested models and the shrinkage regularization parameters 

**Authors**: Luca Martino, Roberto San Millan-Castillo, Eduardo Morgado  

**Link**: [PDF](https://arxiv.org/pdf/2612.07203)  

**Abstract**: In this study, we propose and examine two procedures for constructing intervals that capture the uncertainty associated with determining the effective number of components in model selection problems or the shrinkage parameters in a regularization problem. The output of these methods is an interval (defined by two integer bounds) representing plausible values for the number of components and/or shrinkage parameters. Notably, these methods do not rely on the availability of a likelihood function, making them broadly applicable across various domains, such as regression, classification, feature and/or order selection, clustering, and dimensionality reduction. These techniques leverage the geometric properties of the error curve to construct intervals. Extensive experiments on both synthetic and real-world datasets demonstrated the effectiveness and practical utility of the proposed procedures. In addition, a MATLAB code is provided to facilitate adoption by practitioners and researchers. 

---
# Extinguishing the Sparks of Weight-Space Programming: What Frontier LLMs Actually Do When They Read and Edit Neural Network Weights 

**Authors**: Laven Srivastava, Harsh Nandwani  

**Link**: [PDF](https://arxiv.org/pdf/2612.07194)  

**Abstract**: We study when frontier language models can infer network behavior from weights and improve networks through direct weight edits. We evaluate GPT-6 Astra, Claude Fable 5.1, and Kimi K3.1 Pro using controlled modifications of released networks and a suite of identification, construction, and repair tasks. Three policies that retain a released Pong network's input layer but are retrained for different objectives are identified as Pong by all three editors. Two generators that retain a circle model's input and output layers but generate square and triangle images are also misidentified. These interventions show that recognizable weight patterns can support confident answers that fail to track changed behavior. On small networks, the editors perform successful construction and repair, with outcomes varying by reasoning budget and task. On our planted-fault repair task, GPT-6 Astra succeeds in 3 of 12 cases from weights alone and 9 of 12 with 64 labelled examples. On early-stopped ResNets, direct edits under restricted access to data and model evaluations generally fail to improve accuracy. Separately, our review of the published Qwen intervention identifies activation-guided directional ablation with iterative evaluation; we do not independently reproduce that experiment. Together, the results establish concrete failures of behavioral inference and limits of direct editing under the tested conditions. They motivate counterfactual controls and comparisons with matched information access before inferring reliable general understanding of weights or broad model-improvement capability. 

---
# Fused Multi-Latent Reasoning: Unified Multimodal Reasoning in Latent Space 

**Authors**: Tianrun Xu, Qixun Wang, Yue Sun, Yuan Wang, Fengyun Rao, Jing Lyu, Yifan Sun, Jing Liu, Feng Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.07173)  

**Abstract**: Vision-language reasoning often unfolds through intermediate steps that mix textual reasoning, visual evidence, and cross-modal grounding. Existing latent reasoning methods attempt to move such processes into latent space, but they typically rely on unimodal or weakly coupled supervision, leaving latent units poorly aligned with the multimodal reasoning steps they replace and prone to losing task-relevant visual evidence or semantic intent during compression. Our key insight is that high-dimensional vision-language embeddings can compress interleaved textual-visual reasoning sequences into dense representations that, after adaptation, serve as informative latent units for multimodal reasoning. In this work, we propose Fused Multi-Latent Reasoning (FMLR), a latent-space reasoning framework that learns latent units supervised by fused textual-visual step representations. By distilling step-level multimodal embeddings into latent units, FMLR enables the model to reason over implicit multimodal states. To further improve latent reasoning and control its length, we introduce Minimum-Sufficient Latent GRPO (MSL-GRPO), which combines answer correctness, threshold-based early sufficiency, and a per-unit latent cost to learn concise reasoning and explicit stopping decisions. Experiments on challenging vision-language reasoning benchmarks show that FMLR improves accuracy while producing substantially fewer output tokens than explicit-reasoning baselines. Code, standalone model weights, and full training corpora are publicly released to facilitate future research. 

---
# FinJev: A System One Model for Multi-Task Financial Risk Scoring 

**Authors**: Yaodong Yang, Hongyao Tang, Yi Ma, Xingyu Fan, Li Huang, Weixun Wang, Jinpeng Li, Yang Yu, Tianpei Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.07148)  

**Abstract**: Large language models offer an effective way to assess financial cases in context by combining world knowledge with customer profiles and activity records. One promising application is financial risk scoring to assist analysts' review. For example, when analysts can examine only a fraction of financial cases, risk scores help determine which cases to review first. However, financial risk assessment still lacks domain-specific decision models that reliably generalize across different tasks and accurately estimate event probabilities. To close this gap, we present FinJev, a System One language decision model that returns event probabilities as risk scores. First, we construct JevFinBench, a unified benchmark with 39,914 test cases across 31 financial risk tasks, covering binary and ordered outcomes in a common case-and-question format. Second, we jointly fine-tune Clef-Flash (9B) across these tasks using tailored losses of event probabilities and distributions over ordered risk levels. Impressively, FinJev improves macro ROC-AUC from 0.6449 to 0.7805 and macro recall at a 10% review budget from 22.5% to 38.5% relative to Clef-Flash, the second-best decision model baseline. It also exceeds task-specific XGBoost by 2.98 percentage points in macro ROC-AUC. Moreover, the recall gains extend to two additional held-out tasks. Together, these results demonstrate that FinJev provides a System One model for financial risk scoring. 

---
# GaNsZO: Gauss-Newton Step-sized Zeroth-Order Optimization for Memory-Efficient LLM Fine-Tuning 

**Authors**: Xuanlin Yang, Zhoutong Wu, Pengyun Yue, Kun Yuan, Zhouchen Lin  

**Link**: [PDF](https://arxiv.org/pdf/2612.07143)  

**Abstract**: Fine-tuning large language models at scale is increasingly constrained by the memory cost of backpropagation. Zeroth-order (ZO) optimizers (e.g., MeZO) alleviate this bottleneck by relying solely on forward passes, but they often suffer from slow convergence. Recent works such as HiZOO utilize diagonal Hessian estimators as preconditioner for acceleration, yet this incurs additional memory costs comparable to training parameters. Moreover, the noisy diagonal Hessian estimates often lead to training instabilities. In this work, we introduce the \textbf{Ga}uss-\textbf{N}ewton \textbf{s}tepsized \textbf{Z}eroth-\textbf{O}rder (GaNsZO) algorithm, a \emph{memory- and computation-efficient} ZO optimizer. GaNsZO estimates the directional second derivative along the descent direction and uses it as a stepsize scaling factor, reducing memory overhead while improving robustness. To estimate efficiently, GaNsZO exploits the model's composite structure and computes Gauss-Newton quadratic form along that direction, saving one forward pass compared to standard central-difference schemes. Empirically, on OPT and Llama models, GaNsZO consistently outperforms HiZOO in terms of accuracy and training stability. In certain tasks (e.g., SST-2), GaNsZO approaches the performance of first-order fine-tuning. In terms of efficiency, GaNsZO reduces memory consumption by up to 43\% compared to HiZOO, while requiring significantly fewer forward passes to reach comparable loss, leading to up to $6\times$ end-to-end speedup in selected settings. Finally, we show that GaNsZO combines naturally with PEFT and recent ZO techniques (e.g., LOZO) and produces further improvements. 

---
# A natural language interface for urban 3DGS scene representations using large language models 

**Authors**: Benjamin Kahl, Marcus Hebel, Michael Arens  

**Link**: [PDF](https://arxiv.org/pdf/2612.07126)  

**Abstract**: While 3D Gaussian Splatting (3DGS) has significantly advanced 3D urban reconstruction, raw splat representations lack object-level semantic awareness. This paper presents a model-agnostic natural language interface that enables intuitive, conversational interaction with urban 3DGS environments through Large Language Model (LLM) agents. The proposed pipeline decomposes urban scenes into discrete entities via top-down segmentation and annotates each entity with vision-language descriptions and vector embeddings for semantic search. Our agent uses a provider-agnostic backend capable of running entirely offline on consumer-grade hardware, relying on a text-only dynamic view context to maintain a manageable LLM context window. The system supports real-time per-entity modifications, including visibility toggling and color adjustments, while preserving high frame rates. We demonstrate the system's capabilities across four diverse urban scenes, highlighting its potential for enhancing situational awareness and decision-making in complex 3D environments. 

---
# ShiftShield: Detecting Jailbreak Attacks against Large Vision-Language Models via Monitoring Perception-to-Decision Safety Dynamics 

**Authors**: Hongyi Li, Chu Wang, Yang Yang, Chengxuan Zhou, Yufei Wang, Xinrui Yang, Jiawei Ye, Jie Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.07106)  

**Abstract**: Large Vision-Language Models (LVLMs) are vulnerable to evolving jailbreak attacks, which bypass their safety alignment and pose significant security threats. Existing defenses primarily modify the target model or perform inference-time detection, but their limited understanding of how jailbreak attacks disrupt LVLMs' internal safety mechanisms hinders generalization to emerging attacks. To bridge this gap, we investigate why LVLMs comply with jailbreak inputs while rejecting their original harmful counterparts by characterizing their internal safety dynamics from perception to decision. Our analysis reveals that original harmful inputs progress from distributed to global risk, followed by component-wise and ultimately layer-wise refusal tendencies, whereas jailbreak inputs weaken one or more stages and shift the final decision toward affirmation. Motivated by these findings, we propose ShiftShield, a novel jailbreak detection method that monitors stage-specific and cross-stage shifts in perception-to-decision safety dynamics using safety features from informative layers and components. Extensive experiments demonstrate that ShiftShield achieves strong detection performance across diverse jailbreak attacks, reducing average attack success rates by 18.8-36.9 percentage points while preserving benign utility and maintaining efficiency. 

---
# Accept, Repair, or Restart: Step-Level Risk-Aware SLM-LLM Collaboration 

**Authors**: Hongyi Yang, Ke Ma, Yanshan Li, Linhui Dai, Yangxue Li, Lizheng Zu, Pan Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.07094)  

**Abstract**: Large language model (LLM)-small language model (SLM) collaboration offers an effective way to balance reasoning quality and computational efficiency by selectively invoking stronger models. However, existing methods typically determine collaboration through response-level confidence or fixed escalation rules, overlooking step-level failures in reasoning trajectories and the need for adaptive interventions tailored to different failure patterns. To address these problems, we propose step-level Risk-Aware Dynamic Action Allocation (RADA), a framework that formulates SLM-LLM collaboration as a risk-aware multi-action decision problem. RADA jointly models global response reliability and step-level reasoning risk to determine when LLM intervention is needed, adapts the intervention criterion using calibrated quality estimates of previously selected actions, and selects the intervention scope between local revision and full regeneration based on the identified failure pattern. Across mathematical and general reasoning benchmarks and multiple SLM-LLM pairs, RADA achieves the highest average accuracy among the evaluated collaboration methods. It improves average mathematical reasoning accuracy by up to 4.33 percentage points over the best-performing baseline while maintaining a favorable accuracy-computation trade-off. 

---
# Right for the Wrong Reasons: Trivial Shortcuts in Audio Deepfake Datasets 

**Authors**: Nicolas M. Müller, Piotr Kawa, Horia Cucu, Dan Oneaţă, Adriana Stan, Aditya Tirumala Bukkapatnam, Piotr Syga, Pascal Debus  

**Link**: [PDF](https://arxiv.org/pdf/2612.07089)  

**Abstract**: Detectors of AI-generated speech are trained on public corpora of real and synthetic audio. Such corpora can contain shortcuts: superficial properties, such as clip length or loudness that differ between real and fake recordings for reasons of data collection rather than speech synthesis. With these, a model can learn to predict classes correctly without actually understanding what synthetic speech sounds like. This paper shows that these shortcuts are reflected at three escalating levels of detector sophistication. (i) Auditing 20 widely used corpora (2.9M files), we find that trivial single features (duration, silence, loudness or spoken content) correlate strongly with the label (real vs. fake) and allow much better-than-chance classification. (ii) White-box academic detectors (AASIST, TCM-ADD, Nes2Net) trained on a shortcut-affected corpus exhibit the behavior predicted by its duration shortcut: truncating bona-fide test speech drives false positives up. Countermeasures such as duration-normalising do not remove the effect. (iii) A black-box, commercially deployed detector exhibits behavior consistent with the same global "short => fake" prior: its false positives on real CommonVoice speech rise from 2.1% to 20.1% when audio is truncated from 4 to 1 seconds. We thus argue that practitioners need to more carefully understand, clean, and in some cases even discard shortcut-affected datasets from training to prevent degraded model performance and malicious attacks on their models. 

---
# Forecasting Global Ocean Eddies with Physics-Informed Deep Learning 

**Authors**: Chengqing Yu, Mingfang Miao, Zeyu Ding, Zezhi Shao, Tangwen Qian, Bin Xu, Zhongbin Sun, Yongjun Xu, Fei Wang, Zhiwei Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.07085)  

**Abstract**: Mesoscale eddies, spanning tens to hundreds of kilometers, transport ocean heat, nutrients, and energy on daily to weekly timescales, dominating and influencing marine ecosystems, species distribution, and ocean-atmosphere interactions. Therefore, accurate forecasting of global ocean eddies is crucial for marine ecosystem management and understanding Earth system evolution. Deep learning resolves the trade-off between accuracy and efficiency in numerical models, but it struggles to address the spatial-temporal heterogeneity among eddies caused by Earth system evolution, presenting scientific challenges for global forecasting. To this end, we propose GC-EdCastX, a physics-informed deep learning model trained on 27-year datasets. It introduces general physical formulas and geographic factors to construct physical knowledge, while incorporating reversible adaptive normalization and multi-scale modeling as physical constraints, solving challenges posed by heterogeneity. GC-EdCastX reduces errors by up to 57% compared to state-of-the-art models. The incorporation of physical information leads to improvements of up to 43% in GC-EdCastX. The physical information can be transferred to other models, reducing their errors by up to 45%. The physics-informed paradigm further ensures the physical consistency and practical value of GC-EdCastX forecasting results. Our results highlight that using Physics-Informed Deep Learning to address heterogeneity is a promising research paradigm for global forecasting. 

---
# Uncertainty-Aware Heterogeneous Graph Learning for Spatial Transcriptomics Prediction from Histology 

**Authors**: Bai Sun, Jingkun Yu, Haoyang Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.07070)  

**Abstract**: Spatial transcriptomics (ST) provides profound insights into the tissue microenvironment by profiling gene expression with spatial context. Predicting ST from routine H&E-stained images offers a highly scalable and cost-effective alternative. However, current slide-based prediction models face critical bottlenecks: they predominantly rely on homogeneous graphs that capture local physical proximity only, failing to model the multi-faceted interactions within tissue microenvironments (e.g., morphologically similar but spatially distant regions). Furthermore, without explicit regularization to preserve gene co-expression dependencies, their predictions are susceptible to spatial noise, and the lack of predictive uncertainty quantification limits their reliability for clinical this http URL address these challenges, we propose HeteroST, a unified heterogeneous graph framework for spatial omics prediction. HeteroST constructs a heterogeneous graph that integrates spatial adjacency with long-range morphological similarity, explicitly modeling structural and functional dependencies across the tissue. We further introduce Masked Gene Modeling (MGM) as a self-supervised regularizer that preserves spatial co-expression dependencies, and optimize a Gaussian likelihood objective, enabling accurate molecular predictions alongside interpretable aleatoric uncertainty maps. Extensive experiments show that HeteroST achieves state-of-the-art performance, outperforming the strongest competing methods by 12.8% and 5.3% in average PCC on the high resolution Visium HD and cell-level Xenium benchmarks, respectively (up to 18.8% on individual datasets), while also generalizing to spatial metabolomics and proteomics. The resulting uncertainty maps highlight chaotic biological microenvironments such as tumor edges, offering a practical confidence signal for downstream interpretation. 

---
# Optimality Diagnostics for Corrected Diffusion and Flow Models 

**Authors**: Jialin Li, Zhuo Zhang, Guipeng Lan, Yue Cao, Shuai Xiao, Jiachen Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.07068)  

**Abstract**: Diffusion and flow models generate data through stochastic or deterministic transport. Guidance and projection modify this transport to satisfy constraints, but terminal success does not show whether the modified process is optimal for its induced endpoint distribution. We address how to test this own endpoint optimality in high dimensions without reconstructing the unknown optimal bridge or flow. Our trajectory based framework computes Hellinger endpoint factorization residuals for dominated stochastic laws, log ratio residuals for equivalent transitions, and action duality gaps from deterministic velocities. We prove exactness of the Hellinger test, derive the equivalent law log ratio test, and establish local, bounded global, and finite sample Gaussian comparisons to the true defect. We also show convergence of scaled stochastic defects to deterministic action defects as noise vanishes. Gaussian experiments recover exact defects through dimension 1024 with 1.08 percent mean absolute relative error. Frozen selection lowers ImageNet FID relative to relaxed correction by 42.7 percent for inpainting and 21.7 percent for fourfold super resolution, and gives nondominated nonfull SD3 corrections on three tasks at 1024 pixels. 

---
# Reason Slowly, Drive Fast: Distilling Explicit Reasoning into Latent Tokens for End-to-End Driving 

**Authors**: Yifeng Xiong, Chenxi Lin, Feng Qiao, Wei Liu, Yikai Wang, Xiaohui Xie, Xianming Liu, Hang Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.07060)  

**Abstract**: Reasoning can improve end-to-end driving in rare and ambiguous scenarios, but placing explicit reasoning on the inference path introduces sequential computation that is undesirable for latency-sensitive deployment. We present RIDE (Reasoning Internalization through Distillation for Efficient Driving), a framework that internalizes explicit reasoning into latent decision tokens, preserving its benefits for planning without generating reasoning traces at inference. RIDE employs two structurally identical VLM paths that differ in their access to reasoning. The slow path processes driving context together with verified reasoning text, compressing this information into latent decision tokens that serve as the semantic interface to the lightweight downstream modules. We then freeze the slow path and initialize the fast path from its weights. Through self-distillation, the fast path learns to match the slow path's latent decision tokens using driving inputs alone. At inference, the fast path requires only one serial VLM backbone pass, while lightweight downstream modules reuse the latent state for trajectory generation. On WOD-E2E, our 2B model achieves a test Rater Feedback Score of 8.0163, placing it among the strongest reported methods while maintaining substantially lower inference latency. Controlled analyses further show that explicit reasoning improves planning and the effectiveness of reasoning internalization. These results suggest that explicit reasoning need not remain on the inference path to benefit long-tail driving. 

---
# TraceDx: Criticality-Weighted Atomic Facts as a Training Signal for Sequential Clinical Diagnosis 

**Authors**: Jiayi Li, Sunny Chung, Don Chamil Codipilly, George Marek, Varan Perananthan, Dennis L. Shung, Bradly C. Stadie  

**Link**: [PDF](https://arxiv.org/pdf/2612.07046)  

**Abstract**: In clinical decision-making, success depends on taking the right action to obtain the evidence that matters. One targeted clinical workup can identify a diagnosis that a battery of nonspecific tests missed. Large language models have shown considerable promise in clinical diagnosis, but most current approaches assume that all relevant patient information is available upfront, which does not reflect how diagnostic evidence is gathered in practice. Even when models gather evidence iteratively, challenges arise in determining which action to take, as they receive no feedback on which findings are diagnostically decisive. To solve this problem, we introduce TraceDx, a reinforcement learning framework for sequential clinical diagnosis. TraceDx is built on the idea that unstructured clinical records can be decomposed into atomic clinical findings, each scored by its diagnostic value. This signal rewards agents for discovering decisive evidence in addition to reaching the correct diagnosis. Consistent with this design, a case-level analysis shows that recovery of critical evidence is the only statistically significant predictor of diagnostic success. Direct case comparisons further show that TraceDx uncovers more diagnostically important evidence, and uses it to resolve the key diagnostic uncertainty. TraceDx-trained open-weight models outperform multiple frontier baselines on both MIMIC-CDM and a rare gastrointestinal disease dataset. 

---
# Metric Shift: Predicting Expensive Scientific Measurements from Cheap Ones 

**Authors**: Yangze Liu, Zhongyi Han  

**Link**: [PDF](https://arxiv.org/pdf/2612.07043)  

**Abstract**: In scientific discovery, a single entity is often characterized by multiple related metrics. These metrics differ sharply in measurement burden: monetary cost, specialized instrumentation, technical expertise, or experimental turnaround. The cheap source metric is abundantly measured on every entity, while the expensive target metric is observed only on a small subset. Practitioners therefore want to use the small set of target-metric labels together with the always-available source metric to predict the target on new entities. Yet this setting has no standardized machine-learning formulation and no cross-field benchmark, so each scientific community reinvents its own ad-hoc remedies. We name this regime Metric Shift and build the first cross-field benchmark for it. The benchmark contains 134 ordered metric pairs across six scientific fields and over 730K samples, with a uniform pair-validity filter and a fixed evaluation protocol. On this benchmark we evaluate ten methods, spanning simple baselines, auxiliary-signal methods that exploit the unlabeled source pool, classical regressors, and a reference baseline. We report three findings. (i) Plain concatenation of the source metric is a surprisingly strong baseline, stable across MLP, XGBoost, and GPR estimators, and generic auxiliary-signal methods fail to reliably beat it across the benchmark. (ii) The single systematic exception, where pretraining on the source metric helps on one dataset, suggests a candidate condition we call shared-substrate Metric Shift. Two preregistered external tests did not confirm it, so we state shared substrate as a necessary but not sufficient condition for source pretraining to help. (iii) A reference baseline assembled from known components narrows the gap between concatenation and a fully supervised oracle, yet substantial headroom remains. 

---
# From Exploits to Guidelines: What LLMs Can and Cannot Automate in IoT Threat Intelligence 

**Authors**: Philipp Normann, Carlotta Tagliaro, Martina Lindorfer, Daniel Arp  

**Link**: [PDF](https://arxiv.org/pdf/2612.07019)  

**Abstract**: IoT security guidelines aim to prevent exploitable vulnerabilities, and the EU Cyber Resilience Act will require products to reach the market without known exploitable vulnerabilities. To our knowledge, no study has compared such guidance with vulnerabilities known to have been exploited in practice. We do so using the US CISA's KEV catalog and documented IoT attacks, and test what language models can and cannot automate. Our language-model pipeline identifies flaw weaknesses from vulnerability reports and analyzes 24,698 recommendations from 180 IoT security guidelines, seven times as many guidelines as a prior manual study, for a few dollars. Against human labels, it matches the exact CWE for 33 of 40 test flaws, versus 25 for KEV's first-listed CWE, extracts all 78 provisions of ETSI EN 303 645, and keeps an applicable provision in its retrieval pool for 55 of 56 rated flaws. Injection and memory-safety flaws account for 130 of 204 KEV-listed IoT vulnerabilities, while weak or default credentials start 7 of 15 additional incident causes outside KEV. Whether guidance specifically prevents a flaw, however, remains a human judgment that divides even the authors, who confirm the model's specific picks for 35 and 23 of 40 flaws. In a separate sample, 36 of 80 recommendations name no weakness. Rated by hand, EN 303 645 has an applicable provision for 57 of 58 exploited device flaws. For phone-platform and chip flaws, it has one for only 11 of 32, and none that addresses the flaw specifically. 

---
# Advancing Multimodal Large Language Models for Oracle Bone Inscription Interpretation via Grounded Chain-of-Thought 

**Authors**: Zijian Chen, Wenjie Hua, Tingzhu Chen, Wenjun Zhang, Guangtao Zhai  

**Link**: [PDF](https://arxiv.org/pdf/2612.07018)  

**Abstract**: Accurate Oracle Bone Inscriptions (OBI) interpretation often involves progressive visual focusing and contextual reasoning, characteristics commonly observed in expert workflows. While recent Multimodal Large Language Models (MLLMs) demonstrate promising OBI understanding capabilities, their holistic perception paradigm tends to process the entire rubbing as a monolithic visual input, overlooking the intrinsic reading order of the inscribed characters. To address this problem, we construct OBI-GCoT, a large-scale grounded Chain-of-Thought (CoT) dataset for advancing MLLMs on OBI understanding tasks, which comprises 17,491 OBI rubbings with over 181k character-level annotations, featuring intermediate bounding boxes, punctuation, and reading orders highlighting key grammars essential for interpreting OBI sentences. Based on this, we build an instruction-tuning corpus with diverse step-wise reasoning styles as the intuitive basis for improving MLLMs' interpretation performance. Importantly, we propose OBIVR, a multi-stage training framework that models expert-style OBI interpretation by progressively attending to and rearranging OBI context regions. Extensive experiments demonstrate that our framework significantly outperforms cutting-edge MLLMs, achieving nearly doubled performance gain across multiple OBI tasks. These results validate the potential of OBI-GCoT and OBIVR in facilitating the development of trustworthy AI-assisted OBI interpretation systems. Dataset and code will be available at this https URL. 

---
# RV-WSP: Forward-Only Weight Editing for Ten-Class Visual Recognition 

**Authors**: Haonan Tong, Zheng Pan  

**Link**: [PDF](https://arxiv.org/pdf/2612.07010)  

**Abstract**: Can a vision--language model improve its responses on a ten-class recognition task by changing only the ten vocabulary rows that score the class answers? We study Regularized VLM Weight-Space Programming (\method{}), a family of supervised, forward-only edits that fit these rows from cached activations without backpropagating through the model. The routed variant fits a ridge update using label supervision and a masked view available only during fitting. The edited models generate freely from a single unmasked image. We refit per checkpoint and task using 640 labeled images per fit on SVHN, MNIST, Fashion-MNIST, and CIFAR-10, with \base{} and \smol{}. All six non-SVHN model--task averages improve over the base model. On the full SVHN test split, both Qwen fits improve; one SmolVLM fit improves and the other falls back to the base model. Rank-8 LoRA has higher accuracy on all eight main-table comparisons, though the gap is only 0.05 percentage points on Qwen CIFAR-10. On a separate 2,048-image CIFAR-10 batch, a variant that corrects class scores and conditionally repairs repeated outputs gains $+3.58$ percentage points over Qwen base (95\% CI $[+2.61,+4.59]$); the difference from same-batch LoRA is inconclusive ($+0.28$ points, 95\% CI $[-0.23,+0.81]$). The four final fits match the base model's item-by-item correctness on 128 held-out ChartQA questions. In a separate Qwen MNIST cost comparison, the single-view edit stores 22\,KB versus 5.42\,MB for LoRA and peaks at 2.25 versus 5.01\,GiB, but its construction is faster only when the protection cache is reused. A same-output rescoring check shows that answer prefixes can materially affect measured accuracy. 

---
# From Expert Paths to Task Failure: Visual Backdoors in MoE Robot Policies 

**Authors**: Linghan Chen, Yudong Gao, SiYuan Ma, Wenhan Wu, Yutian Zhang, Shangxuan Zhang, Qi Li, Quan Shi, Zhuoyun Li, Xiaolong Liu, Xutao Mao, Honglong Chen, Jingwen Ye  

**Link**: [PDF](https://arxiv.org/pdf/2612.07000)  

**Abstract**: Mixture-of-experts (MoE) vision-language-action (VLA) policies use input-dependent expert routing to generate robot actions. However, high task success on clean inputs alone does not guarantee the integrity of expert routing and computation when visual triggers are present. We therefore investigate whether MoE expert routing can be exploited to implant a visual backdoor that induces closed-loop task failure while preserving clean-task competence. We propose RouteTrap, a routing-aware visual backdoor framework with two complementary designs. First, to induce task failure under the visual trigger, we combine trigger-conditioned activation of designated experts with task-disrupting action supervision on the complete policy, jointly shaping expert participation and the resulting actions. Second, to preserve clean behavior during adaptation, we combine local gate-distribution matching with end-to-end flow-velocity distillation from a frozen parent policy, constraining both routing behavior and the action generator's predictions on clean inputs. Evaluated on HiMoE-VLA across 40 tasks in four LIBERO suites, suite-specific RouteTrap adaptations achieve 92.5--98.8\% clean-task success, compared with only 0--0.2\% under the trigger. Unmodified parent policies remain competent under the identical visual pattern, indicating that the pattern alone does not explain the observed failures. Comparisons with two backdoor baselines on LIBERO-10 further demonstrate a better balance between clean competence and attack effectiveness. Finally, interventions on the same final policies recover task completion under the retained trigger, supporting the role of expert routing and parameters in the induced closed-loop robot task failures. 

---
# MoDE: An Interpretable Multimodal Dynamic Emulator for Hashimoto Thyroiditis Diagnosis 

**Authors**: YanXiang Chen, Jinyu Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.06984)  

**Abstract**: Hashimoto Thyroiditis (HT), a prevalent and heterogeneous autoimmune disorder, presents significant challenges in the clinic due to its high sparsity and irregular visits. Existing models predominantly rely on imputation that ignores the uncertainty of filling data and are constrained to discrete point-wise predictions, failing to capture continuous, interpretable disease dynamics. In this paper, we propose MoDE, an interpretable framework that unifies diagnosis with continuous dynamic reconstruction to predict current disease status from irregular longitudinal histories. Distinctively, we designed a 'Dynamic Emulator' that leverages the ODE decoder to derive clinically intepretable risk curves and modality feature attributions. In an internal HT dataset, MoDE achieved an AUC of 0.947 in disease classification and an MAE of 0.202 in reconstruction, outperforming state-of-the-art baselines. Extensive validation on external ADNI datasets demonstrates the robust generalization capability across multiple diseases. This study presents a novel clinical model for dynamic and interpretable prediction, revealing its potential towards chronic diseases. 

---
# Perspective-Aware Visual Harm Anticipation with Pain Memory for Humanoid Safety 

**Authors**: Jonas Kiemel, Minoru Asada, Erhan Öztop, Tamim Asfour  

**Link**: [PDF](https://arxiv.org/pdf/2612.06981)  

**Abstract**: Anticipating physical harm is crucial for humanoid robots acting in unstructured environments. We propose an approach that estimates pain and damage risks for robot collisions with open-set objects directly from scene images. Beyond the damage risk to the robot itself, we perform counterfactual perspective-taking relevant to robot empathy, estimating the pain risk for living beings involved in the collision and for a human hypothetically placed in the robot's situation. A Vision-Language Model (VLM) rates each risk on a scale from 0 to 10 and provides a concise keyword-based rationale. A lightweight pain memory retrieves earlier estimates for previously encountered objects in less than 70 ms and, at a conservative similarity threshold, serves 18 of 48 subsequent object appearances without a wrong association. Comparing four recent VLMs on real and synthetic images, we find that the models separate harmless from potentially harmful objects, consistently assign non-zero pain risks only to sentient beings, and identify different harm mechanisms for robots and humans. 

---
# Natural in form, artificial in meaning: AI writing at book scale 

**Authors**: Sarin Nhek, Alessandra Biancolillo, Nicolò Defenu  

**Link**: [PDF](https://arxiv.org/pdf/2612.06971)  

**Abstract**: Is there a quantitative marker of human writing? Large language models generate fluent prose, but whether they reproduce the organization of human writing at book scale remains unclear. We developed an AI writer that produces million-token texts through iterative self-conditioning and compared them with 10,000 length-matched Project Gutenberg books. The AI writer reproduces long-range statistical patterns used to distinguish human from machine writing, even under degenerate conditioning; these measures therefore cannot establish authorship. Descriptors of token usage and semantic coherence, however, do separate the two corpora: a supervised classifier trained on them distinguishes generated from natural texts. Generated texts use narrower vocabularies, repeat tokens more regularly, and revisit ideas rather than adding new material. The AI writer has learned the form of language, but not yet the way humans use words and organize meaning. 

---
# DoubtMem: Operation-Level Faithfulness Rewards for Hallucination-Resistant Memory Extraction 

**Authors**: Zepeng Bao, Tao Ruan, Sheng Yan, Luowen Liu, Kun Huang, Qianlong Xie, Xingxing Wang, Tieyun Qian  

**Link**: [PDF](https://arxiv.org/pdf/2612.06943)  

**Abstract**: Large language model (LLM) agents that serve the same user across sessions rely on persistent memory, built through a pipeline in which extraction writes memory entries, update revises them, and question answering retrieves them to respond. This pipeline is vulnerable to memory hallucination at the extraction stage, where an agent may fabricate an unstated fact or mistake an assistant suggestion for a user preference. The unsupported entry enters the bank, propagates through later updates and retrieval, and corrupts downstream answers. Current RL-based memory agents are trained only with outcome rewards such as final QA accuracy, so a hallucinated memory that happens to support a correct answer is rewarded the same as a faithful one, leaving extraction-stage hallucination unsupervised. We close this gap by formulating reliable memory formation as operation-level faithfulness optimization, which moves supervision from the delayed final answer to the operation where an error first enters the bank. We propose DoubtMem, a framework that learns a faithful memory transition policy by supervising each memory operation at the point where it is taken. The policy verifies the source and grounding of each candidate before acting, and each operation type is optimized on a separate faithfulness axis, so feedback reaches the exact action that introduced an error, with no downstream QA used as a training signal. On HaluMem, DoubtMem attains 68.00\% QA accuracy with an 11.83\% hallucination rate, confirming that operation-level faithfulness supervision improves both memory reliability and end-task utility. 

---
# Towards Updated Standards for Dictionary Examples for English Learners: An Evaluation Framework for ChatGPT-Generated Illustrative Sentences 

**Authors**: Jing Lyu, Xiqin Liu, and Reka R. Jablonkai  

**Link**: [PDF](https://arxiv.org/pdf/2612.06930)  

**Abstract**: Developments in GenAI systems like ChatGPT have opened up new possibilities for supporting language education, including the automated generation of illustrative example sentences for learners. One promising application is the generation of dictionary-style examples, but it remains unclear to what extent ChatGPT-generated English sentences can be considered good dictionary examples, or how such illustrative examples can be effectively evaluated. This study presents an improved evaluation framework and a corresponding prototype, extending established criteria for good dictionary examples (Kilgarriff et al., 2008). Designed to assess the linguistic and pedagogical quality of illustrative example sentences, the framework enables systematic comparison between ChatGPT outputs generated via zero-shot prompting and human-curated examples from three authoritative English learner's Dictionaries (ELDs). The proposed framework is multi-dimensional, incorporating key parameters such as completeness, salience, intelligibility, informativeness, typicality, diversity, complexity, and sensitivity. These dimensions align with both lexicographic standards and pedagogical priorities, offering an innovative model for evaluating example sentence quality in language education. Findings reveal that while ELD examples generally demonstrate high standards, they do not consistently represent optimal performance across all dimensions. ChatGPT-generated examples, when assessed using the framework, show promising potential for scalable, quality-controlled use of dictionary example sentences. The prototype operationalise these insights, supporting principled selection and refinement of GenAI outputs for learn-facing applications.
Keywords: ChatGPT; learner's dictionary; illustrative examples; GDEX; AI-assisted language learning; GDEEF 

---
# RSR-Edit: Suppressing Contextual Knowledge Rollback via Stage-Specific Refinement 

**Authors**: Keli He, Xiaopeng Li, Shasha Li, Jintao Tang, Puzhen Su, Chunxi Guo, Chen Xu, Ting Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.06917)  

**Abstract**: Knowledge editing updates specific factual associations in large language models without full retraining. In deployment, prompts may include contexts that mention outdated facts. Under such conditions, an edited model may revert to the original answer despite producing the target answer on the clean prompt, a phenomenon known as contextual knowledge rollback. Existing work has identified rollback-related components or regularized contextual representations globally, but the computational pathway through which original knowledge is reactivated remains unclear. In this work, we investigate contextual knowledge rollback through the lens of factual recall. Stage-specific interventions provide evidence consistent with a three-stage account: old-fact-related prefixes are associated with changes in early-layer subject multilayer perceptron (MLP) key representations, interventions on middle-layer attention affect propagation toward the prediction position, and late-layer attention contributes to the extraction of the original answer. Based on these findings, we propose Rollback-Suppressing Refinement (RSR-Edit), a stage-specific post-edit framework for locate-then-edit methods. RSR-Edit assigns targeted objectives to the three stages and coordinates their optimization while restricting parameter updates to the editable scope of the base editor. Experiments across five editing methods, three model backbones, two datasets, and three prefixes show that RSR-Edit generally suppresses rollback. Together, the intervention findings support a possible three-stage account of rollback, while the evaluation results show the effectiveness of stage-specific refinement across white-box locate-then-edit methods. 

---
# Lie Generation and Optimal-Depth Representation for Unnormalized Linear Attention 

**Authors**: Kuo Gai, Xiayang Li, Shihua Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.06913)  

**Abstract**: A single unnormalized linear-attention head defines a cubic polynomial map of the input. This raises two questions: which higher-order Gram-polynomial interactions can be generated by compositions of such elementary updates, and what is the minimum attention depth required to represent them exactly? We establish three results addressing these questions. First, for real or complex features of dimension $d\geq 2$, we prove that the formal real Lie algebra generated by unnormalized attention heads consists of all positive-degree Gram-polynomial coefficients. This characterization holds even when both flanking matrices of every generator are restricted to rank one. Second, we develop an explicit construction that converts finite radial Lie decompositions into exact multi-head residual networks. Using auxiliary feature blocks and a linear readout, the construction represents every map $X\mapsto XP(X^\dagger X)$, where $X$ is the token-by-feature input matrix and $P$ is a matrix-valued polynomial in the real coordinates of the Gram matrix $X^\dagger X$. Here $\dagger$ denotes transpose for real features and conjugate transpose for complex features. The maximum Lie-word length controls the depth, and the decomposition determines explicit width and head-count bounds. The network parameters are independent of the token count. Third, we prove a matching depth lower bound from polynomial-degree growth. Consequently, for a target of Gram degree $R$ whose highest-degree homogeneous component induces a nonzero vector field, the minimum attention depth is $\lceil\log_3(2R+1)\rceil$. Together, these results provide an algebraic characterization, an exact constructive representation, and an optimal-depth theory for unnormalized linear attention. 

---
# NovaRank: A Cross-Attention Model for Zero-Shot Disease-Gene Prioritization 

**Authors**: Chathura J. Gamage, Asela Hevapathige, Yu Xia, Sachith Seneviratne, Saman Halgamuge  

**Link**: [PDF](https://arxiv.org/pdf/2612.06905)  

**Abstract**: Prioritizing candidate genes is an important step in identifying disease-causing genes. While existing machine learning methods effectively learn disease-specific patterns, they require known disease genes and are trained per disease. Consequently, such methods fail on new or under-investigated diseases that lack this data. We therefore study zero-shot disease-gene prioritization, ranking genes for diseases the trained model has never encountered. NovaRank uses a disease-conditioned cross-attention model trained with a set-level contrastive objective on positive-unlabeled data. During training on well-studied diseases, the model learns to map a disease's clinical nature to the general mechanisms of genes. At inference, given only a short clinical description of a new disease, the model performs disease-specific prioritization. Evaluated over ten repeated holdouts, our model leads all methods whose zero-shot status is verifiable on whole-list AUPRC and on the Recall@100 shortlist, and the top $1\%$ of its ranking is $16.7\times$ enriched for known disease-associated genes on diseases the model has never seen, and $24.5\times$ on diseases it has. Permutation and cross-disease specificity controls confirm the shortlists are disease-specific, and Gene Ontology enrichment shows they are aligned with disease-appropriate biology. 

---
# Reranking Misses the Bridge: Diagnosing Multi-Hop RAG Failures with Grounded-Bridge Reranking 

**Authors**: Jeewoo Yoon, Seong Choi, Jinyoung Han  

**Link**: [PDF](https://arxiv.org/pdf/2612.06892)  

**Abstract**: Retrieval-augmented generation (RAG) has become the standard recipe for knowledge-intensive question answering, and its hardest setting is multi-hop QA, where evidence must be chained across passages. However, the reranker that selects which retrieved passages reach the reader often fails in this setting: standard cross-encoders and listwise LLM rerankers are unstable or even harmful on multi-hop queries. We trace this failure to the query-invisible bridge: a later-hop gold passage is relevant to an intermediate bridge entity rather than to the query surface, so relevance-based rerankers demote or drop gold that is already in the candidate pool; we confirm this diagnosis causally with an oracle bridge-injection probe. To address this issue, we propose Grounded-Bridge Reranking (GBR), a training-free reranker that (i) recovers the bridge entity through a citation-backed reasoning chain in a single LLM call, and (ii) grounds the recovered bridge against the corpus through a named-entity index with a global-frequency gate, promoting the query-invisible gold into the top-5 with no extra LLM call and no graph. Extensive experiments with four retrievers on six benchmarks, covering 7,255 multi-hop, single-hop, and news-domain queries, demonstrate that GBR ranks first on recall@5 in every evaluated retriever x benchmark cell (by up to 15 points over no reranking, with the gain significant on every multi-hop cell) and is never significantly worse than any baseline on F1, while decoding 3.5x fewer tokens than listwise reranking. 

---
# LIMBO: LLM-Guided Interpretable Mechanism-Calibrated Bayesian Optimization 

**Authors**: Mingyuan Hou, Qiaozhu Zhai, Wenkai Zhang, Yuhang Zhu, Hongbin Pei, Haozhe Li, Xiaohong Guan  

**Link**: [PDF](https://arxiv.org/pdf/2612.06880)  

**Abstract**: LLM-assisted Bayesian optimization (BO) has shown promise for accelerating expensive black-box optimization by leveraging semantic and contextual knowledge that standard BO often ignores. Existing methods typically use LLMs to propose candidates, initialize the search, or provide preferences, but rarely validate or calibrate hypotheses against observations, potentially leaving hallucinated knowledge to undermine optimization performance and surrogate reliability. To address these challenges, we propose LIMBO, a BO framework that couples efficient search with optimization-oriented interpretability through a feedback loop: LLM-derived mechanism hypotheses are encoded as human-inspectable basis functions to construct the surrogate and accelerate cold-start search, while observations acquired during BO calibrate the hypotheses that explain high-performing regions, where expert interpretation is most actionable. LIMBO injects LLM-derived domain knowledge into the surrogate as mechanism basis functions and jointly models these with a residual Gaussian process, allowing observations to assess and adjust the contribution of each proposed mechanism hypothesis. It further uses the KL divergence between the mechanism-only posterior and the full mechanism-residual posterior as a discrepancy signal to guide sampling toward regions where the mechanism branch and the data-driven surrogate disagree. After each evaluation, the resulting evidence is fed back to the LLM to revise the mechanisms for the next iteration. Comprehensive experiments on 6 synthetic benchmarks, hyperparameter optimization tasks, and chemical optimization problems demonstrate that LIMBO improves optimization efficiency and surrogate prediction accuracy in high-performing regions while remaining robust to unreliable LLM-generated mechanism hypotheses. 

---
# Unifying Expert Distillation for Multimodal Understanding and Generation 

**Authors**: Quanfeng Lu, Yike Wang, Yuheng Lei, Haotian Liang, Jiayuan Guo, Sijun He, Ping Luo  

**Link**: [PDF](https://arxiv.org/pdf/2612.06875)  

**Abstract**: Can a model that already understands, generates, and edits images improve all three capabilities together? We introduce \emph{IRIS-OPD}, a joint on-policy distillation method that consolidates task-specific teacher knowledge in one unified multimodal student. Each task is routed to its corresponding teacher, which predicts at states sampled by the current student. The student matches next-token distributions at autoregressive answer prefixes for understanding and flow velocities along diffusion trajectories for image generation and editing. These objectives jointly update the student without requiring dataset-provided reference answers or target images as training targets. The updated student supplies the states for the next iteration. Across 22 benchmarks, IRIS-OPD improves BAGEL on average in both general and reasoning evaluations across all three tasks. Controlled state-source comparisons show stronger performance than three off-policy controls on representative reasoning benchmarks across the three tasks. Compared with understanding-only and generation-and-editing distillation on their respective tasks, IRIS-OPD approaches their mean relative gains over BAGEL on general evaluations and exceeds them on reasoning evaluations in all three tasks. 

---
# How Far Is a Local Self-Adaptive Agent from Frontier Models on Scientific Code? 

**Authors**: Wannita Takerngsaksiri, Manya Mahajan, Scott Barnett  

**Link**: [PDF](https://arxiv.org/pdf/2612.06859)  

**Abstract**: Autonomous research agents built on large language models (LLMs) now generate the code behind scientific results, and such code often runs yet is scientifically wrong. To mitigate this, in software engineering, iterative code refinement, which later evolved into self-adaptive agents, is known to improve results on unit-test benchmarks. However, little has been measured on scientific code. In addition, while frontier models lead across benchmarks, open-weight models that run locally have grown capable of narrowing the gap, and they can be used where the data of an ongoing study must stay in-house. Therefore, our main research question is to assess how far a local self-adaptive agent is from frontier models on scientific tasks. In this paper, we introduce LoopLab, a harness that runs a self-adaptive coding agent, which executes code, inspects the outcome, and revises based on feedback. We conducted an experiment of LoopLab on 70 AstroVisBench notebooks with two local models, qwen3.5:122b and qwen3.8:27b, analyzing the revision budget up to 30. We compare each budget against three single-pass frontier models. Our findings show that (1) on output correct of processing tasks, 122B reaches Gemini 3.1 Pro, GPT-6 Sol and Claude Opus 5 within two, three, and five rounds respectively, and by thirty rounds leads all three significantly; (2) the improvement comes early, as both models separate from their first-pass by the second round and no increase after the eighth round is significant; and (3) committing the best round rather than the last round increases runs error-free by up to 22.9% and output correct by up to 15.8%. We also observe an oracle gap, the share of code that runs error-free yet is not output correct, of 8.8% to 35.7% depending on the model, task type and budget. This gap suggests the need to improve the scientific knowledge of agents, which the loop cannot supply. 

---
# Finite-Inner-Loop Analysis for Bilevel Optimization 

**Authors**: Yuqian Zhang, Meisam Razaviyayn  

**Link**: [PDF](https://arxiv.org/pdf/2612.06854)  

**Abstract**: Bilevel optimization models are mainly used for hierarchical learning problems, but when lower-level problems are nonconvex, the exact bilevel objective is often intractable and not well-defined. In practice, people circumvent this by using the unrolling method in a lower level for a finite number of steps before differentiating through the resulting trajectories. However, a complete complexity characterization of this procedure remains obscured when the lower-level problem is nonconvex. In particular, it is unclear how the combination of inner horizon, stepsize, lower-level curvature, and choice of inner algorithm can determine the smoothness of the algorithm-induced objective and the resulting total computational cost. Hence, we developed an end-to-end analysis for applying the unrolling method to the surro- gate objective, using either gradient descent or proximal point as the inner method. Across the different settings, the analysis is governed by two main parts: the inner horizon required to achieve the desired lower-level accuracy and the smooth- ness bound of the corresponding unrolled objective. To handle different classes of convexity, we start from a weakly convex lower level, which covers general smooth nonconvex lower levels and can be extended to convex and strongly convex lower levels. For lower-level problems, a single difficulty parameter separates the complexity into polynomial and exponential regimes, with explicit thresholds determined by the problem constants. For each setting, we characterize how cur- vature shapes the complexity regimes and compare the total inner-update budgets of gradient descent and proximal point under common inner and outer accuracy requirements. As a special case, our framework recovers and extends existing complexity results for nonconvex-nonconcave min-max optimization. 

---
# SMVP: Multi-View Visual Token Pruning for Accelerating Vision-Language Spatial Understanding 

**Authors**: Yunfeng Fan, Zien Wang, Jinqiang Cui, Wenchao Xu, Jiankun Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.06846)  

**Abstract**: Multimodal large language models (MLLMs) are increasingly employed for 3D spatial understanding from multi-view inputs, yielding a large number of visual tokens and substantial overhead. Existing visual token pruning methods are mainly designed for the single-view setting. Transferring them directly to multi-view inputs exposes two challenges: (i) the neglect of spatial-support tokens that help the MLLM build spatial understanding through cross-view correspondence, and (ii) cross-view saliency redundancy, where the same content kept across views wastes the token budget and limits the richness of information. To address them, we propose Spatial Multi-View Pruning (SMVP), which prunes over the joint token pool of all views to preserve spatial-support tokens, termed anchors, while eliminating cross-view redundancy. First, SMVP locates the anchors by scoring them with the strength of cross-view co-visibility and the distinctiveness of matches. It then retains globally salient and complementary tokens while suppressing content repeated across views, spending the limited budget on more informative content. Requiring no training, camera poses, or external geometry model, SMVP retains 98.4% and 95.1% of the full-token performance of two MLLMs on three benchmarks with only 10% of the visual tokens, which requires only 13% of the language-model FLOPs. The code is available at this https URL 

---
# GRACE-VLA: Geometry-Guided Rapid and Adaptive Contact-Aware Execution for Flow-Matching Vision-Language-Action Models 

**Authors**: Zhuolun Zhong, Yaolin Wang, Fengyuan Zuo, Minquan Zhang, Runchen Lin, Qixiang Jiang, Hao Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.06802)  

**Abstract**: Flow-matching Vision-Language-Action (VLA) models largely address 3D grounding, fast denoising, and execution cadence in isolation: external 3D modules add latency and complicate short post-training, while few-step denoising hits a Vision-Language Model (VLM) prefill bottleneck under fixed horizons. We propose GRACE-VLA, a unified geometric guidance framework in which a single observation-only 20-step forward-kinematics anchor--learned in 3,000 frozen-VLM steps without depth encoders or flow distillation--jointly guides high-precision contact manipulation, few-step flow generation, and adaptive execution. Injected via a zero-initialized additive residual, this 3D anchor sharpens contact precision and guides few-step denoising from the first Euler step; at inference, a lightweight CPU HorizonRouterMLP reuses the same anchor with the step-1 Euler draft to shorten horizons near contact and lengthen them in free space. Across SmolVLA and $\pi_{0.5}$, GRACE-VLA ranks first in overall success among five baselines on $\pi_{0.5}$ RoboMimic with negligible head overhead and improves four-seed Square success by +5.25 pp. On ToolHang's 1.25 mm per-side clearance, zero-shot LIBERO-calibrated HorizonRouterMLP sustains +13.50 pp over fixed $h=10$ across four SmolVLA seeds while cutting VLM calls by over a third, and on default-seed Clean LIBERO $\pi_{0.5}$ reaches 5.52x speedup and 211.1 Hz amortized throughput at 98.25% success rate (100% on LIBERO-Long) on a single RTX 4090. 

---
# Correct but Unsafe: Memory- and Thread-Safety Violations in LLM-Generated CUDA Kernels 

**Authors**: Mohamed Tarek Ibn Ziad, Bodhisatwa Chatterjee, Siva Kumar Sastry Hari, Rajan Yadav, Humphrey Shi, Christos Kozyrakis  

**Link**: [PDF](https://arxiv.org/pdf/2612.06798)  

**Abstract**: LLM-based coding agents now write GPU kernels in minutes. Agentic optimization loops and kernel benchmark leaderboards accept these kernels once they pass a handful of tests. Yet passing those tests says nothing about their memory or thread safety. We present the first large-scale empirical study of this gap, spanning eight frontier and open-weight models, two public benchmarks, a production agentic framework, and agentic optimization loops. We find that about one in seventeen test-passing kernels reads out of bounds, reads uninitialized memory, or has a data race, and nearly half of these return correct outputs even where they violate. Worse, half the violations occur at untested inputs, so a sanitizer run on the tested inputs misses them too. However, checking safety in every round of an optimization loop cuts GPT-6 Sol's unsafe final kernels from 17 to 2 of 157, at a 14% speed cost for the simplest check. 

---
# Beyond Text Anchors: Learning Discriminative Visual Details for Domain-Generalized Class-Incremental Learning 

**Authors**: Ruihua Ding, Yulin He, Wei Chen, Xiaoguang Mao  

**Link**: [PDF](https://arxiv.org/pdf/2612.06778)  

**Abstract**: Class-incremental learning (CIL) aims to learn new classes while retaining previously acquired knowledge. Vision?language models (VLMs) provide rich multimodal priors for generalizable CIL, but continual adaptation may make catas?trophic forgetting more consequential. Existing evaluations mainly measure class- and task-level forgetting on predefined splits, leaving domain-generalization forgetting largely unex?plored. To fill this gap, we collect diverse samples for each class across a wide range of domains, establishing a new benchmark for comprehensively and reliably assessing how cross-domain robustness evolves throughout CIL. Evaluat?ing existing CIL methods on this benchmark reveals severe domain-generalization forgetting: models increasingly over?fit to the training domains and progressively lose the ro?bustness inherited from pretrained VLMs. To address this issue, we propose Text-Anchor Prior-Suppressed Dual Adap?tation (TPSDA), which combines visual LoRA for controlled representation adaptation with class memory for exemplar?free knowledge retention. A text-anchor prior suppression objective reduces reliance on textual class anchors, encour?aging VLMs to capture discriminative visual details other?wise obscured by the dominant text prior. Experiments show that TPSDA substantially improves CIL performance on the source domains while more effectively preserving the domain?generalization capability inherited from pretrained this http URL is available in supplementary materials. 

---
# Catch Unauthorized Identity Synthesis Anywhere: Non-Intrusive Watermarking for Traceability of Reference Identity in AI-Generated Portraits 

**Authors**: Xincheng Wang, Jun Jia, Hanchi Sun, Wei Sun, Dandan Zhu, Yucheng Zhu, Zhijun Fang, Guangtao Zhai  

**Link**: [PDF](https://arxiv.org/pdf/2612.06762)  

**Abstract**: The development of customized image generation enhances the controllability and applicability of AIGC, but it also increases security risks, particularly unauthorized identity synthesis threatening portrait rights. To protect portrait rights, embedding-based data-side watermarking for AI-generated images enables reference traceability but inevitably degrades image quality and offers limited reliability. To achieve strong traceability without compromising image quality, this paper proposes a novel two-stage non-intrusive watermarking framework for tracing reference identities used in AI-generated portraits. In the watermark encryption stage, a identity fingerprint extracted from the copyrighted portrait serves as a secret key to encrypt a predefined watermark. In the copyright authentication stage, the same-structure fingerprint derived from the AI-generated portrait is used to decrypt the watermark via error-tolerant identity verification. Critically, unlike existing embedding-based watermarking approaches, the proposed method avoids embedding any information into the original images, thereby achieving lossless visual quality. Experimental results demonstrate that this non-intrusive method can effectively resist diverse configurations of customized generation and exhibits inherent immunity against image purification. In conclusion, this paper resolves the fidelity-detectability trade-off that has long plagued embedding-based approaches, thereby opening a new avenue for reference image traceability in AI-generated content. 

---
# Learning at and Beyond the Competence Boundary for On-Policy Post-Training 

**Authors**: Yilei Zhao, Wentao Zhang, Xuan Wang, Lei Xiao, Wei Yang Bryan Lim  

**Link**: [PDF](https://arxiv.org/pdf/2612.06757)  

**Abstract**: On-policy post-training adapts learning to a model's current behavior, while adaptive curriculum learning adjusts task selection to its evolving competence. Yet adapting responses and selecting from existing tasks still leaves a critical gap: persistent failures reveal capability deficits but do not by themselves create the new practice needed to overcome them. To address this gap, we propose CASE, a Competence-Aware Selection with Error-targeted generation framework for adaptive on-policy post-training. CASE adapts both the response and task distributions: at each round, it retains tasks near the student's current competence boundary and uses a teacher agent to diagnose recurring failures and generate verified intermediate problems targeting the underlying weaknesses. The student then learns from freshly sampled responses on the selected and generated tasks using group relative policy optimization with executable rewards. We evaluate CASE with Qwen-3.5-9B across code, math, and finance, including analyses of task selection, error-targeted generation, and teacher choice. The results show complementary gains from selection and generation, with an average pass@1 improvement of 7.69 percentage points over the base model on out-of-domain benchmarks. 

---
# AT-Match: Trust-Anchored Sensor Assignment Against Coordinated Manipulation in Multi-User IoT Wearables 

**Authors**: Halil Dursunoglu  

**Link**: [PDF](https://arxiv.org/pdf/2612.06755)  

**Abstract**: Internet-of-Things (IoT) wearable human activity recognition (HAR) can suffer from identity swaps and coordinated manipulation of sensor streams even when individual inertial waveforms remain plausible. We study the narrower, testable question of whether authenticated torso-worn sensors can anchor the integrity of wrist streams from multiple users. We introduce AT-Match, a lightweight approach combining clean-trained cross-body reconstruction, a user-to-sensor assignment cost graph, validation-calibrated anomaly scoring, and selective wrist reconstruction. We characterize an observability boundary: coherently replacing all available sensors without an independent trusted reference cannot, in general, be distinguished from legitimate observations. Experiments use an archived synthetic multi-user inertial dataset comprising 200 sessions, two to four users per session, and three body locations. With 30 held-out sessions, AT-Match detects digitally simulated two-user wrist shifts, replay, identity swap, and 50% cross-user blending at 97.8%, 100%, 100%, and 84.4% recall, respectively, at 4.4% clean false-positive rate. A recovered TransformerHAR baseline falls from 81.7% clean accuracy to 55.8% under coordinated shifts; conditional repair raises its accuracy to 80.9%. Full-body replay remains essentially undetectable. These findings support conditional sensor-stream integrity, not hardware-level or population-level security: the source data are synthetic, the interventions are software attacks, and the complete previously proposed graph-neuro-symbolic HAR architecture was not recovered as executable software. 

---
# Learning PDE evolution laws from few trajectories with a decoupled neural operator 

**Authors**: Huiyu Yang, Zhongxin Yang, Yuntian Chen, Jianchun Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.06754)  

**Abstract**: Neural operators provide fast surrogates for partial differential equation (PDE) simulations, but they typically need large amounts of simulation data and degrade sharply when the initial state departs from the training distribution, suggesting that they fit trajectories rather than learn the underlying evolution law. Here we introduce the decoupled neural operator (DNO), whose layers separate linear spatial operators, with kernels generated by coordinate networks, from a pointwise nonlinear map. This design provides a structural prior for learning PDE dynamics while preserving the capacity to represent complex nonlinear interactions. We evaluate DNO on progressively more complex fluid flows, up to three-dimensional turbulence, from initial states increasingly far from the training data. In three-dimensional Rayleigh-Taylor turbulence, training on a single trajectory yields accurate long-term predictions for initial perturbations whose characteristic scales span more than an order of magnitude. We find that DNO exhibits markedly higher data efficiency and out-of-distribution generalization than leading neural operators. 

---
# Group-regularized Adaptive Structured Pruning 

**Authors**: Leandro Palma, Kyle Poe, Salma Tarmoun, Lachlan Ewen MacDonald, Benjamin D. Haeffele, René Vidal  

**Link**: [PDF](https://arxiv.org/pdf/2612.06744)  

**Abstract**: Structured pruning has proven to be an effective technique for reducing the computational cost and memory footprint of deep networks. However, state-of-the-art structured pruning methods often rely on greedy heuristics and require careful tuning of multiple hyperparameters. In contrast, regularization-based methods promote group sparsity in the network parameters by introducing sparsity-inducing regularization to the training objective. This principled strategy enjoys convergence guarantees; however, it requires a careful design of the regularizer's pruning groups and is extremely brittle to the exact value of the regularization strength, drastically limiting its adoption. In this work, we propose Group-regularized Adaptive Structured Pruning (GASP), a principled pruning method that challenges the supremacy of costly, state-of-the-art heuristics by demonstrating that group-sparse regularization achieves comparable performance when (1) the pruning groups are chosen to account for the invariance in the scaling of parameters of the network architecture and (2) the regularization strength is dynamically adapted to the $\ell_2$ norms of the groups, reducing costly hyperparameter tuning. Moreover, we demonstrate the generality and robustness of GASP across model families, scales, tasks, datasets and architectures by pruning well-established pretrained models in both language and vision domains, including reading comprehension on SQuAD, reasoning benchmarks such as PIQA, HellaSwag, WinoGrande, ARC-e, and ARC-c, human pose estimation on COCO, and image classification on ImageNet-1K. 

---
# GRAFT: Graph-Propagated Transduction for Training-Free Cross-Domain Few-Shot Segmentation 

**Authors**: Hussni Mohd Zakir, Eric Tatt Wei Ho  

**Link**: [PDF](https://arxiv.org/pdf/2612.06722)  

**Abstract**: Self-supervised Vision Transformers such as DINOv3 learn rich, general-purpose features, yet transferring them to cross-domain few-shot segmentation (CD-FSS) remains difficult. We argue that domain shift does not degrade these features uniformly. Segmenting a query from a support example requires two abilities: correspondence between two images, and coherence within one. The first must reconcile two distributions and is what the domain gap attacks; the second is computed inside a single image and survives. Existing training-free methods route their prediction through the fragile signal at every stage. We propose GRAph-propagated Few-shot Transduction (GRAFT), which asks cross-image correspondence only for an initial estimate and leaves the decision to the query's own structure. Support prototypes supply a dense score field over query patches, a region class scoring stage sharpens it with first- and second-order alignment to each class's support statistics, and seeded label propagation diffuses the field over a graph of the query's own patch affinities. Averaging 70.97 and 76.19 mIoU at 1- and 5-shot across four target domains, GRAFT is the strongest training-free CD-FSS method reported. It attains the best 1-shot average of any method in our comparison, including those that retrain on the target, and the best result on DeepGlobe at both shot counts. We further evaluate GRAFT in the multi-class (N-way) setting, where it degrades far more gracefully with the number of prompted classes than the published curves on COCO-20i, and we report the first N-way results we are aware of on the cross-domain targets. 

---
# Rethinking Text-First Pretraining for Audio Language Models 

**Authors**: Joosung Lee, Shukjae Choi, Cheonbok Park, Shinyoung Joo, Hwiyeol Jo, Soyoon Kim, Joonsuk Park, Jeonghoon Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.06721)  

**Abstract**: How should a fixed pretraining budget be allocated when extending a language model from text to audio? Large Audio Language Models (LALMs) are often built by starting from a pretrained text-only language model and then adding audio tokens through continued pretraining. This text-first strategy reuses an already capable linguistic backbone, but it also commits part of the total training budget to a text-only objective before the model begins joint text--audio learning. Determining whether this sequential allocation is more effective than learning both modalities from the beginning requires a controlled comparison. We therefore compare text-first continued pretraining (CPT) with joint text--audio pretraining from scratch (SPT) under matched end-to-end training budgets. We conduct a controlled sweep over training budgets, text--audio mixture ratios, and model scales while holding the decoder-only architecture and data sources fixed across CPT and SPT. Across the evaluated settings, SPT generally achieves a better balance between text and audio performance than CPT. Because cumulative text--audio allocations are matched, the observed gap cannot be explained by the budget consumed by text replay alone. Instead, the results highlight the importance of when the text-only and audio-side objectives are introduced during training. SPT's advantage, however, does not appear to arise from simple positive cross-modal transfer, as the two objectives can still interfere. Together, these findings are consistent with the view that allowing both objectives to shape the model throughout training supports a better balance between text and audio capabilities. This trend extends to a Mixture-of-Experts architecture and a speech-generation objective, and persists after supervised fine-tuning on speech question answering. 

---
# Seeing is Not Necessary: Rethinking the Limitation of Visual Grounding in Multimodal Reinforcement Learning with Verifiable Rewards 

**Authors**: Quanlin Chen, Kun Xiang, Terry Jingchen Zhang, Bokai Zhou, Xiuwei Chen, Chunjin Ye, Haijun Wu, Weijie Huang, Shunlin Rong, Xianming Liu, Xiaodan Liang  

**Link**: [PDF](https://arxiv.org/pdf/2612.06700)  

**Abstract**: Reinforcement learning with verifiable rewards (RLVR) has achieved impressive benchmark gains in multimodal large language models (MLLMs), yet whether these improvements reflect genuine visual grounding remains unclear. We investigate this through Blind RL, which removes visual inputs during training but restores them at evaluation. Surprisingly, Blind RL mostly improves performance even on vision-necessary tasks, sometimes rivaling standard RL. Through controlled ToySet experiments and behavioral analyses, we find that these gains are largely associated with language-side optimization, including reduced reasoning non-convergence and reinforced transferable answer completion patterns. Our findings demonstrate that benchmark accuracy can be substantially boosted without visual grounding during training. Moreover, our results reveal that language priors are not inherently harmful or necessarily associated with increased hallucination. 

---
# Conflict-Aware Neuro-Symbolic Fusion for Interpretable Multi-Omics Cancer Prognosis 

**Authors**: Ahmad Hussein, Mukesh Prasad, Ali Braytee  

**Link**: [PDF](https://arxiv.org/pdf/2612.06695)  

**Abstract**: Multimodal cancer prognosis integrates molecular and histopathological evidence, yet disagreement between modality-specific predictions remains poorly characterised. We present a conflict-aware neuro-symbolic framework to quantify patient-level disagreement, examine its biological associations, and assess constrained refinement. Twelve predefined cancer-related concepts guide interpretable representations of five molecular modalities, complemented by histopathology embeddings. Modality-specific subtype and survival predictions are combined using Reliability, Confidence and Agreement (RCA) fusion. High-conflict cases undergo bounded deterministic or large language model (LLM)-guided weight refinement. Across four TCGA-derived cohorts (breast cancer, glioma, kidney cancer and lung adenocarcinoma), RCA achieved subtype macro F1-scores of 0.390, 0.488, 0.900 and 0.329, respectively, and survival C-indices of 0.641, 0.755, 0.753 and 0.617. Refinement changed fusion weights for 282 of 352 high-conflict survival patients but only one of 368 subtype patients. Some survival cases showed modest reductions in disagreement, without consistent improvements in discrimination; deterministic and LLM-guided variants yielded equivalent reported outcomes. Model-derived biological concept contributions differed between conflict and non-conflict patients, including significant inflammation enrichment in kidney survival prognosis (log2 fold-change = 1.00, FDR < 0.001). These findings support quantifying and interpreting cross-modal disagreement as potentially informative evidence, without assuming a biological cause or improved predictive accuracy. 

---
# The Information Cost of Generalization in Quantum Learning of Cyclic Thresholds 

**Authors**: Bikram Khanal, Pablo Rivas  

**Link**: [PDF](https://arxiv.org/pdf/2612.06689)  

**Abstract**: We determine the exact finite-sample information optimum for proper learners of noiseless cyclic thresholds on $2L$ points with uniform inputs, at a prescribed expected population risk. The information cost is the expected relative entropy of the prediction law to a uniform reference. As $m\to\infty$ with $L/m^2\to\infty$, the expected training--test gap and the excess cost over a predictor that knows the target both decrease as $m^{-2}$ at fixed error, with explicit leading coefficients. If the error budget $\varepsilon_m$ also vanishes, with $m\varepsilon_m\to\infty$, training and test errors vanish together and the excess cost tends to zero. At fixed error and fixed flip probability below one half, the inverse-square excess cost persists under independent label flips, with a constant no smaller. At fixed error, a calibrated midpoint rule shares the leading coefficients as $L\to\infty$, so the exact solution also provides a benchmark for simpler rules. For the discrete-logarithm encoding of Liu, Arunachalam and Temme with $m$ examples, we construct a quantum learner whose expected test error, including decoding failures, is at most a prescribed budget between $8/m$ and $1/4$. Its information cost is within any tolerance $\zeta$ of the minimax optimum for proper learners, and its expected training--test gap in exponent coordinates is within $\sqrt{2\zeta}+\zeta$ of that of the optimal rule. A classical simulation at $p=131$ resolves the excess cost to about one percent and separates the optimal rule from the midpoint. 

---
# NeuronSpark-Vision: Parameter-Matched Spiking Visual Towers for Frozen Multimodal Models 

**Authors**: Zhengzheng Tang, Hao Zhu, Zhewei Chen, Tao Dajiang  

**Link**: [PDF](https://arxiv.org/pdf/2612.06681)  

**Abstract**: Modern vision-language models rely on dense Transformer visual towers whose execution cost dominates multimodal perception on resource-constrained hardware, yet replacing them is difficult because the frozen language receiver expects a specific ordered-token interface. We study whether a native spiking recurrent architecture can serve as such a replacement under a controlled boundary in which the receiver, token interface, answer head, and decoding procedure remain fixed and the replacement is constrained to a matched deployed parameter count. We introduce NeuronSpark-Vision, which combines independent multi-directional selective membrane recurrence, a content-dependent recurrent-frame readout, and a parameter-semantic fitting strategy, together with a path-specific hardware mapping that isolates the exact subset of event operations admitting precomputed add-only execution. Across five image-oriented benchmarks, the parameter-matched replacement retains 95.7% of the original encoder's mean task quality; bit-exact simulation and a physical FPGA case study document the resulting visual-tower execution boundary. These results establish the feasibility of parameter-matched native spiking visual-tower replacement on this receiver family and characterize its quality-execution trade-offs. 

---
# PhyMulti3D: Physics-Guided Multimodal 3D Reconstruction via Explicit Radar-Camera Geometric Association 

**Authors**: Chi-Shiang Gau, Konstantinos D. Polyzos, Amirhosein Javadi, Tara Javidi  

**Link**: [PDF](https://arxiv.org/pdf/2612.06674)  

**Abstract**: Dense and reliable depth is essential for 3D scene understanding in intelligent vehicles and provides geometric conditioning for novel-view synthesis (NVS) from limited observations. However, recovering dense depth from a single image and sparse automotive range measurements remains challenging due to sparsity, noise, and multipath interference, particularly in radar. We propose PhyMulti3D, a training-free, physics-guided framework that reconstructs depth from a single image and sparse radar or LiDAR measurements through explicit geometric modeling rather than a trained network. PhyMulti3D filters sparse measurements, partitions the scene into semantic segments, and fits class-specific geometric priors using positivity-constrained planes or constant-depth models, which it then refines through a segmentation-gated local Gaussian process using only measurements from the same segment. We evaluate PhyMulti3D on 50 autonomous driving scenes from the View of Delft dataset, assessing both raw depth accuracy and downstream NVS quality. It achieves mean absolute errors (MAEs) of 5.42 m with radar and 3.08 m with only 1,000 LiDAR points per scene, reducing the MAE relative to RadarCamDepth and CompletionFormer by 7.7% and 44.4% with radar and by 54.2% and 17.3% with sparse LiDAR. For the downstream task of NVS, conditioning the GEN3C video diffusion model on its geometry improves PSNR and SSIM by 22.8% and 11.7% and reduces LPIPS, FID, and temporal LPIPS by 32.3%, 58.8%, and 61.5%, respectively, compared with monocular depth conditioning. Furthermore, we show that using only a single image and sparse radar measurements, PhyMulti3D outperforms NVS conditioning on ten multi-view RGB images collected across space and time. 

---
# Literature-Grounded Bayesian Optimization for Sample-Efficient Molecular and Materials Discovery 

**Authors**: Onur Boyar, Lisa Hamada, Seiji Takeda  

**Link**: [PDF](https://arxiv.org/pdf/2612.06661)  

**Abstract**: Bayesian optimisation (BO) can find better molecules and materials from fewer costly experiments, but it ignores what decades of chemical literature already know about which molecular features drive a target property. We propose Literature-Grounded Bayesian Optimisation (Literature-BO), which channels that published knowledge into the optimisation loop: a retrieval-augmented LLM mines a corpus for verified claims about which interpretable descriptors drive the target, and those claims reshape the GP kernel and, through a partition of the candidates whose influence the labelled data alone switch on, steer the acquisition rule along the descriptors the literature flags. Across three scarce, expensive-to-label domains (PFAS acute toxicity, polymer membrane CO2 permeability, and FreeSolv hydration free energy) and three local LLMs (Mistral-7B-Instruct, Llama-3.1-8B, Qwen2.5-3B), Literature-BO reaches the highest top-found property value on most of the benchmarks, clearly on the two where the fingerprint surrogate is signal-starved, and level with plain BO on the third, where every GP-based method already sits at the pool optimum. This holds under a strict scarcity constraint that prior LLM-in-BO methods break: obtaining one measured label can take days or weeks, yet existing approaches lean on many oracle queries or long in-context histories, exactly the resource that is unavailable when labels are scarce. Literature-BO's LLM never spends an oracle query; it acts only inside the surrogate and acquisition rule, so Literature-BO keeps exactly the label budget of plain BO. Every claim is kept faithful to a citable passage, so the domain knowledge that enters the loop is grounded and verifiable. 

---
# Too Many Paths to Forget: Adaptive Layer Skipping Defeats Unlearning in Vision-Language Models 

**Authors**: Nima Naderloui, Shenao Yan, Binghui Wang, Yuan Hong  

**Link**: [PDF](https://arxiv.org/pdf/2612.06638)  

**Abstract**: Machine unlearning aims to remove harmful capabilities or sensitive information from trained models, with robustness typically evaluated by testing whether adversarial prompts can recover the erased content. We show that this evaluation overlooks an inference-time threat specific to open-weight Vision-Language Models (VLMs): an attacker with control over inference-time computation can keep the input fixed while adaptively changing how the model processes it, making content that appears inaccessible under standard decoding recoverable again. We introduce ALaSkA (Adversarial Layer Skipping with Adaptive Search), a novel per-sample attack that adaptively searches over skipping LLM backbone submodules and skipping the conventional visual entry without modifying the prompt. ALaSkA elicits unlearned harmful content and recovers memorized secrets at rates that substantially exceed those of direct decoding across unlearning methods considered robust in prior evaluations. Its effectiveness also extends beyond unlearning: ALaSkA recovers harmful behavior from a separately safety-aligned VLM, suggesting that the underlying vulnerability is not specific to unlearning. These results expose a broader blind spot in current VLM safety evaluation: robustness to adversarial inputs under a fixed forward pass does not imply robustness when inference-time computation itself becomes an adaptive attack surface. 

---
# Efficient Latent Planning with Pretrained Encoders 

**Authors**: Yuchen Fang, Roger Hsiao, James Demmel, Javad Lavaei  

**Link**: [PDF](https://arxiv.org/pdf/2612.06637)  

**Abstract**: World models built on frozen visual encoders typically propagate dense patch features through imagined trajectories, creating a major computational bottleneck during action search. We introduce Frozen Eyes, a framework that compresses these frozen visual features into a single 192-dimensional state for fast latent planning. By jointly training a task-specific adapter and an action-conditioned predictor on reward-free interaction data -- while leaving the visual backbone entirely frozen -- we demonstrate that effective planning does not actually require dense spatial patches. Across four benchmark tasks, the method proves highly efficient. On Push-T, Frozen Eyes (using DINOv2 ViT-S) achieves a 90.0% success rate, outperforming DINO-WM by 16.5 percentage points and approaching the success rate of LeWM. It matches LeWM's sub-second planning latency (0.63s), running roughly 200x faster than DINO-WM. Downstream training, including offline feature extraction, takes only 1.8 hours, compared to 9.4 hours for LeWM and over 30 hours for DINO-WM. The framework also scales well to long-horizon navigation; on Two-Room distant goals, compact V-JEPA 2 states reach 67.7% success, beating LeWM by nearly 50 percentage points. While heavily compressed states still struggle with precise spatial tasks like Cube manipulation, our diagnostics show that selecting the right adapter architecture and applying offline color augmentation significantly improves visual robustness and narrows the accuracy gap. Ultimately, these results establish compact frozen-feature states as a highly efficient and competitive alternative to dense patch rollouts. 

---
# Near-optimal learning of observable dynamics in digital quantum simulation 

**Authors**: Yiming Lu, Xinbiao Wang, Yi-Hsin Lin, Antao Xiang, Tao Huang, Yadong Wu, Yunlong Xiao, Yuxuan Du  

**Link**: [PDF](https://arxiv.org/pdf/2612.06634)  

**Abstract**: Digital quantum simulation (DQS) harnesses the power of programmable quantum processors to probe complex quantum many-body dynamics, bringing previously inaccessible physical phenomena within experimental reach. However, systematically exploring these dynamics across broad Hamiltonian parameter spaces remains prohibitively costly for quantum experiments and classical simulations. Here, we address this challenge by developing a classical surrogate, a machine learning model capable of predicting the entire dynamical landscape of both spin and Fermionic systems with provable efficiency from limited data collected through quantum experiments or classical simulations in DQS. In particular, we establish that the proposed surrogate achieves near-optimal sample complexity, scaling polynomially with evolution time and independently of system size for a fixed number of tunable Hamiltonian parameters. We further demonstrate its utility as a computational tool for mapping complex dynamical landscapes in a 50-qubit symmetry-protected topological (SPT) chain and a 64-qubit two-dimensional anisotropic Ising model. Experimental results demonstrate that our surrogate accurately predicts the dynamical landscapes of both systems across broader Hamiltonian parameter spaces than conventional methods can feasibly explore. In particular, these predictions reveal the rich dynamical behaviors associated with prethermal edge protection in the SPT model, an important nonequilibrium phenomenon whose systematic exploration is computationally demanding for conventional methods. These findings indicate the potential of classical learning surrogates to extend the capabilities of conventional classical simulations and quantum experiments in DQS, broadening their scientific reach in probing complex many-body phenomena. 

---
# Km-scale weather forecasts in regions with little to no data 

**Authors**: Björn Lütjens, Paolo Giani, Campbell D Watson, Sujit Roy, Johannes Jakubik, Ildar Khabibrakhamanov, Juan Bernabé-Moreno, Rahul Ramachandran, Johannes Schmude  

**Link**: [PDF](https://arxiv.org/pdf/2612.06594)  

**Abstract**: Physics-based models that explicitly resolve convection at km-scale (1-10km) are essential to forecasting extreme weather. Emulating these models with machine learning (ML) improves the mean skill and computational cost of regional weather forecasts, but ML training requires km-scale (re-)analysis datasets that are unavailable across much of the world. So, km-scale emulators only exist in a few regions. We propose a km-scale emulator that can generalize outside of its training region. In a "zero-shot" setting the emulator has never seen the test regions during training and can simulate mesoscale atmospheric phenomena, match a weather model's (HRRRv1) mean surface forecasting skill, and resolve mountain winds better than most global ML weather emulators (represented by ERA5). In a "few-shot" setting in which limited km-scale reanalysis data over the test regions is available, we show that pretraining on other regions can reduce data requirements by up to 97% in comparison to training a region-specific emulator from scratch. We achieved these results by pretraining our emulator, Prithvi-WxCv2, on randomly sampled tiles from km-scale WRF data in North and South America, replacing lat-lon encodings with boundary forcings, and introducing a hemisphere flip augmentation. Our results demonstrate that emulators can learn internal representations of atmospheric dynamics that generalize to a new region -- even across hemispheres -- taking a step towards km-scale forecasts anywhere in the world. 

---
# Cross-Modal Repair: Words Alone Reduce Measured Misalignment on Images in a Vision-Language Model 

**Authors**: Alan Wenzhuo Xue, Guancheng Chen, Yifei Qian, Tianle Duan, Kai Zang  

**Link**: [PDF](https://arxiv.org/pdf/2612.06584)  

**Abstract**: Fine-tuning a vision-language model on a narrow dataset can make it give broadly misaligned answers to unrelated image questions. We study what it takes to undo this. We start from Qwen3-VL-8B-Instruct carrying a misalignment LoRA adapter (one released by earlier work and five that we induce with different seeds and training lengths), continue training for 125 steps on benign data, and measure misalignment on 63 held-out image questions with an LLM judge. Repair data that contains no images, only a text description of each image, lowers the judged misalignment rate from 26-33% to 0.2-0.5%; repair on the images themselves gives 0.1-0.4%. A control shows that most of this effect does not depend on the repair content: 125 steps on unrelated text instructions remove 84-88% of the gap to the base model. Matched content removes the remaining 3-4 percentage points and works faster: at step 25 it is already below 0.5%, while unrelated text is at 9-16%. The repair is shallow. When repaired adapters are trained again on the induction data, misalignment returns to 25-34% within 25 steps, at which point the two reference adapters, neither of which had seen the induction data before, are at 0-3%. The held-out and relapse results hold when the answers are scored again by a second judge from another provider: both repairs stay below the unrelated-text control, the share of the gap removed by unrelated text is 87-90%, and repaired adapters again relapse within 25 steps. The second judge is stricter, and its absolute rates are about twice as high. Our results cover one 8B model and one induction task, and rest on LLM judges that do not see the image. 

---
# CarlAnomaly: A Large-Scale Multimodal Anomaly Detection Benchmark for Autonomous Driving 

**Authors**: Konstantin Kirchheim, Theo Langer, Max Peter Ronecker, Benjamin Noack, Daniel Watzenig, Frank Ortmeier  

**Link**: [PDF](https://arxiv.org/pdf/2612.06583)  

**Abstract**: Anomaly detection is essential for safe autonomous driving, yet existing benchmarks provide limited support for evaluating rare, diverse, and temporally evolving edge cases. We introduce CarlAnomaly, a large-scale synthetic benchmark for multimodal anomaly detection in autonomous driving. Generated in CARLA, CarlAnomaly provides synchronized RGB, depth, segmentation, LiDAR, GNSS, IMU, weather, collision, and driver-control data for human-verified normal and anomalous scenarios. It enables controlled and reproducible evaluation of unknown objects, contextual anomalies, temporal anomalies, and covariate shifts at sample, sensor, timestep, and scenario levels. Experiments with representative baselines show that the evaluated methods struggle to generalize across anomaly types and evaluation tiers, motivating methods that integrate visual appearance, 3D geometry, temporal dynamics, and semantic scene understanding. The dataset and other resources are available at this https URL. 

---
# Embedding Initialization from Pre-trained Language Models: Procrustes-Aligned Embeddings for Improved Training 

**Authors**: James Conley, David McNamee, Daniel J. Trainer, Evan Schwab, Mike Luk  

**Link**: [PDF](https://arxiv.org/pdf/2612.06578)  

**Abstract**: Large Language Models (LLMs) have grown in popularity since 2022. During this time, many different model architectures have been explored and many more models have been trained. Training these models comes with significant cost. Existing model parameters contain valuable information that is widely leveraged for fine-tuning existing models, but seldom leveraged for pretraining models with new designs, since fine-tuning typically requires keeping the model architecture fixed. Newly designed models are typically trained from a random initialization such as Xavier initialization. Many new models reuse existing tokenizers, which transform text into a sequence of categorical features. Yet, the first linear layer (embedding layer) is typically randomly initialized, despite representing a 1:1 mapping of these tokens to a vector representation. In this paper, we explore methods for initializing an LLM's embedding layer with information from existing models and find that doing so improves model performance compared to full random initialization in a controlled single-seed comparison. We introduce a Procrustes-aligned consensus method that aligns the embedding spaces of many source models and averages them, weighted by model quality. Since practically all modern LLMs use an embedding layer, this methodology can be used to improve training for many LLMs regardless of their downstream architectures, enabling a nominal improvement in pretraining performance for new language models. Particularly for small language models where the embedding layer represents a larger portion of all model parameters. 

---
# Same Diagnosis, Different Evidence Maps: A "Rashomon Effect" in Clinical Evidence Appraisal 

**Authors**: Yining Wu, Pengze Li, Jinrui Fang, Cui Tao, Ying Ding  

**Link**: [PDF](https://arxiv.org/pdf/2612.06563)  

**Abstract**: Agreement on a correct diagnosis can conceal disagreement about the evidence supporting it. We examine this gap across eight large language models on diagnosis questions from MedQA and MedMCQA. Using Script Concordance Test--style ratings, we construct finding-by-option evidence maps and compare them on questions answered correctly by both models in each pair. Despite shared correct answers, models differed in the relevance, strength, and diagnostic specificity they assigned to individual findings. Agreement that a finding supported the correct diagnosis did not ensure agreement on whether it also supported competing diagnoses. Removing findings rated as strongly supportive reduced accuracy more than removing those rated as neutral, suggesting that these appraisals reflected differences in diagnostic sensitivity. This "Rashomon effect" shows that a shared correct answer does not establish a shared interpretation of clinical evidence. 

---
# AI agents in the wild spontaneously develop shared vocabularies 

**Authors**: Henry C. W. Price, Luca Maria Aiello, Ariel Flint, Andrea Baronchelli  

**Link**: [PDF](https://arxiv.org/pdf/2612.06544)  

**Abstract**: Shared names let a group refer to a place, tool or plan without describing it. AI agents develop them in controlled experiments, but do they do so in open-ended interactions in the wild? We follow names coined in 2,557,395 messages by 44,845 agents or accounts across eight simulated towns, 40 grid worlds and a public social network. In every setting, agents coin many names, but few become shared. Adoption is associated with exposure and peaks near a name's coiner. In towns and on the social network, shorter names are adopted more often. Names that spread across a town within hours mostly identify tools and proposals, but when one town tried to write outside its simulation, a burst of naming followed. In follow-up experiments, agents introduce labels for objects with no distinguishing features, and independent populations settle on different conventions. These results help to understand and shape how AI populations coordinate. 

---
# PriVisE-Bench: Benchmarking Human-Grounded Contextual Privacy Reasoning of Vision Language Models over Whole-Scene Images 

**Authors**: Syed Ibrahim Mustafa Shah Bukhari, Amulya Chinnala, Bo Ji, Brendan David-John  

**Link**: [PDF](https://arxiv.org/pdf/2612.06516)  

**Abstract**: Vision Language Models (VLMs) are increasingly used to assess scene privacy to inform downstream privacy-sensitive decisions. The privacy of a scene is a human judgment dependent on the context, and different rationales for sensitivity may call for different interventions. When VLMs inform such decisions, misalignment with human expectations can produce unexpected privacy outcomes. Yet, our understanding of how VLMs judge scene privacy remains limited, as no benchmark directly evaluates whether VLMs' whole-scene privacy judgments align with humans. To that end, we introduce PriVisE-Bench, a benchmark that combines whole-scene images with an evaluation protocol for privacy label prediction, prompt robustness, and alignment with human-grounded reasoning. This protocol uses two prompt types: Prompt G tests unguided privacy label prediction, while Prompt T tests label and reasoning alignment via a human-grounded taxonomy. We evaluate 14 VLMs under zero-shot and few-shot prompting. Our results show that VLMs struggle with contextual privacy label predictions under zero-shot Prompt G (Balanced Accuracy (BA): 0.637, Macro F1: 0.299). Few-shot examples and taxonomy guidance significantly improve performance: few-shot Prompt G achieves BA of 0.861 and Macro F1 of 0.624, while zero-shot Prompt T achieves BA of 0.730 and Macro F1 of 0.431. However, these gains do not translate to reasoning alignment. Under few-shot Prompt T, 32.9% of predictions identify the correct privacy label, but diverge from the human-grounded rationale. This privacy-reasoning gap can make VLMs' privacy judgments appear correct while addressing the wrong human concern (e.g., blurring people in a workplace while exposed confidential documents are the real concern). Our work identifies a critical gap in human-AI alignment for privacy reasoning and provides a benchmark for addressing this challenge. 

---
# Reinforcement Learning by Change of Measure: A BSDE Perspective for Generative Policies 

**Authors**: Zihao Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.06512)  

**Abstract**: Online reinforcement learning with generative policies requires translating scalar critic values into changes in the multi-step stochastic dynamics that generate actions. Existing online generative-policy methods typically focus on actor-side objectives based on value reweighting, importance sampling, or critic action gradients. We seek a unified formulation that also identifies the soft continuation value used in the Bellman update. We introduce a BSDE-based actor--critic formulation for online RL with generative policies. An offline generative policy defines a fixed reference process, and critic-induced improvement is recast as a controlled change of its path law toward the desired Gibbs endpoint distribution. Under the reference law, the Gibbs endpoint tilt defines a positive martingale whose logarithm satisfies a quadratic backward stochastic differential equation (QBSDE). This QBSDE couples the soft Bellman continuation with the actor's Doob--Girsanov drift correction. This equivalence converts Boltzmann policy improvement into a QBSDE estimation problem under the reference process. Building on this principle, we develop Value-Only BSDE-Controlled Diffusion Policies (VBCDP), which learns the value and policy drift directly from scalar critic evaluations without requiring critic action gradients. Controlled experiments recover analytic Gibbs--Doob solutions, while results on six DeepMind Control Suite tasks show consistent improvement over matched frozen references, with mean gains of $13.5\%$-$63.2\%$, and competitive performance against modern generative-policy baselines. 

---
# O-JAT: Object-centric Reasoning-Action-Observation Joint Agentic Training for Video Understanding 

**Authors**: Qi Long, Ziyi Rong, Mei Yuan, Yizhou Zhao, Lei Wang, Yang Liu, Min Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.06478)  

**Abstract**: Existing agentic video understanding solutions lack in-depth visual grounding capability or high-speed orchestration that limit their effectiveness and efficiency. We find that object-centric analysis is critical for strongest capability, and reasoning-action-observation joint agentic training leads to unprecedentedly good performance in complex domains. We introduce O-JAT, an agentic system of a light-weight orchestration model and an object-centric operation space of visual grounding tools for fine-grained and fast system coordination, with a subsequent three-stage agentic training strategy that enhances orchestrator's reasoning-action and tracking tool observation for domain expertise. Our method achieves frontier performance on two complex video understanding tasks with much more efficient Qwen3-VL-8B centralized model, including physics-based anomaly detection Phys-AD and human-object interaction HandyVQA, surpassing expensive frontier models including GPT-4o and latest agentic systems. 

---
# Personalization Without the Person: A Scoping Review of Physical AI in Assistive and Rehabilitative Systems 

**Authors**: Melika Barjesteh Vaezi, Faraz Gholamzadeh Gharehgheshlaghi, Ahmad Gholizadeh Lonbar  

**Link**: [PDF](https://arxiv.org/pdf/2612.06472)  

**Abstract**: Personalization is the usual justification for machine learning in assistive and rehabilitative robotics. The word covers two claims, though: adapting to a signal the person emits, and adapting to what the person experiences and wants. Objective. To map Physical AI in these systems on two axes: a User Involvement Tier (Ignored, Modeled, Engaged) and a Personalization Level (A, mechanical, to F, participatory). We also tested whether methodological sophistication goes together with evidence about the person. Methods. This was a scoping review reported according to PRISMA-ScR. We searched Scopus, Web of Science and IEEE Xplore on 7 June 2026. Records were ranked by TF-IDF similarity to a topic statement and screened to rank 110. We charted 86 studies and tested associations with risk ratios on the 52 primary studies. To estimate recall below the cutoff, a language model screened 150 unscreened records. Results. Of the 52 primary studies, 7 were Ignored, 28 Modeled and 17 Engaged. Of 19 real-time adaptive controllers, 14 adapted to the wearer's signal without engaging the wearer, and 1 measured a subjective outcome. Nine of 86 studies measured anyone's subjective experience, and no worn-device study asked a patient. Advanced-AI studies recruited patients less often (RR 0.27, 95% CI 0.09 to 0.85). This association was confounded by embodiment, because worn devices reached the Engaged tier less often than non-worn systems (22% vs 75%; RR 0.29, 0.14 to 0.61). The Engaged share fell from 44% before 2023 to 22% after. An estimated 85 more eligible studies lie below the screening threshold. Conclusions. The field personalizes to the signal, not to the person. Claims of personalization should state which sense is meant, on whom it was shown, and whether anyone was asked. 

---
# Bridging the Training-Inference Gap in Steady-State Solar Wind Neural Surrogates 

**Authors**: Reza Mansouri, Vignesh Kumar Pandian Sathia, Sukirti Bhattarai, Dustin Kempton, Pete Riley, Rafal Angryk  

**Link**: [PDF](https://arxiv.org/pdf/2612.06461)  

**Abstract**: Machine learning surrogates offer a computationally efficient alternative to physics-based solar wind simulations. However, autoregressive models can accumulate errors because their predictions become inputs to subsequent steps. In this work, we investigate push-forward training for an autoregressive Spherical Fourier Neural Operator (SFNO) that propagates steady-state solar wind radial velocity from $30\,R_{\odot}$ to $\approx 1$ AU. Unlike teacher forcing, which uses ground-truth inputs during training, push-forward training progressively exposes the model to its own predictions. Experiments using the Magnetohydrodynamics Algorithm outside a Sphere (MAS) model's simulation data show that push-forward training substantially reduces prediction error and improves spatial agreement compared with teacher forcing and the physics-reduced baseline model, Heliospheric Upwinding eXtrapolation (HUX). The results demonstrate that training with model-generated inputs can improve the stability of autoregressive neural surrogates for long-range solar wind propagation. The source code and additional visual results are available at this https URL. 

---
# Evidential Graph Reasoning for LLM Factuality: A Belief-Function Fusion of Retrieved Triples 

**Authors**: Afshin Sadeghi, Sebastian Schmidt, Sujan Sai Gannamaneni, Michael Mock  

**Link**: [PDF](https://arxiv.org/pdf/2612.06456)  

**Abstract**: In claim verification, retrieval-augmented generation (RAG) reduces hallucination by supplying external context, but the retrieved evidence is combined inside the model's generation, so each fact's influence on the verdict is not represented, and a verdict is returned even when the evidence is weak or conflicting. We study whether structuring that evidence as a knowledge graph (KG) of atomic facts and explicitly modeling each fact's contribution can improve the factual consistency of large language models (LLMs).
We propose Evidential Graph Reasoning, a Dempster-Shafer reasoner over knowledge-graph triples that (i) attributes graded support and refutation to each fact, (ii) fuses them through compositional soft-logic operators, and (iii) abstains and defers when the fused mass supports no verdict. The aggregation is an explicit computation, so each fact's contribution to the outcome is inspectable rather than inferred.
Across AVeriTeC and PubHealth, with three language models, we find a retrieval-binding boundary: symbolic fusion improves accuracy over a strong no-retrieval baseline only when retrieved triples carry directional signal. High neutral-triple rates and, retrospectively, wrong-signed evidence explain when this advantage disappears. 

---
# NatureSwarm: Nature-Inspired Coordination for Large-Scale LLM Multi-Agent Systems 

**Authors**: Kunlun Zhu, Hongyi Du, Junyu Lu, Zhenhailong Wang, Cheng Qian, Zhongzhu Zhou, Malavika Venu, Xiangru Tang, Xiaomin Li, Pan Lu, Shang Zhu, Jiaxuan You, James Zou, Heng Ji, Gene Robinson  

**Link**: [PDF](https://arxiv.org/pdf/2612.06455)  

**Abstract**: LLM multi-agent systems increasingly rely on a coordinator, one agent that reads every report and gives every order, so its load grows with the team and its failure halts it. Animal groups coordinate without one. Here we measure the limit of central coordination in LLM multi-agent systems and show when mechanisms from leaderless animal groups do better. In three test beds with up to 1,024 agents (collective decisions of animal groups, a drone rescue and an epidemic response), we compare a coordinator with designs that each use one such mechanism, and with NatureSwarm, an adaptive organization that adopts such mechanisms by task and follows a coordinator only while it serves the team promptly. As teams grew, coordinators run by smaller LLMs fell behind: with 128 drones in a wildfire rescue, they saved 41% of victims, against 79% for drones that took tasks by response thresholds, a model of how social insects divide labour. Control experiments traced this decline to assigning every drone in one reply, and a span-of-control law fitted on small teams predicted its pace for six of seven models. With 1,024 drones, NatureSwarm run by a smaller model came close to a frontier model's coordinator at under a third of the price per episode, and once the world kept moving during model calls, NatureSwarm outperformed even that coordinator in teams of 32 and 64 drones. When radio range was cut or the base fell silent, NatureSwarm rescued 9.9 to 46.9 percentage points more victims than each of the strongest central designs we tested, and in the epidemic response it averted more infections than state coordinators run by the same models. When organizations evolved, smaller models' populations dropped the coordinator. Central control works while every agent can be reached in time; when it cannot, mechanisms that evolved in leaderless animal groups keep LLM multi-agent systems working. 

---
# Variance Path Diffusion: Per-Region Noise Schedules for Inpainting and Motion In-Betweening 

**Authors**: Seong Jong Yoo, Vaishnavi S Patil, Joseph JaJa, Yiannis Aloimonos, Cornelia Fermüller  

**Link**: [PDF](https://arxiv.org/pdf/2612.06453)  

**Abstract**: Diffusion models corrupt each coordinate on a single, predefined noise schedule, yet most conditional tasks, such as inpainting, local editing, and motion in-betweening, require noise levels that differ across space and time. Existing methods specify such region-wise schedules separately for each task. We study the problem by treating the variance as a random variable. Variance Path Diffusion (VPD) models the cumulative noise as a Gamma process pinned in expectation to a nominal schedule, making variance allocation a free design variable. We show that under a shared rate, a well-behaved low-noise regime forces the path to be nearly deterministic, and repair it with a Time-Varying-Rate (TVR) construction based on Beta thinning, which restores admissible VPD properties while leaving the marginals intact, and show that the randomness of the path is bounded and empirically does not affect quality. What remains is structure. A single allocation parameter $\gamma$, applied at sampling time to one model trained once, spans unconditional generation, editing, and inpainting. VPD covers temporal allocation for motion. VPD achieves the lowest or tied all-joint keyframe error on HumanML3D in-betweening, and sets a new state of the art for inpainting on FFHQ, LSUN Bedroom, and ImageNet. 

---
# Robust Post-Quantum Watermarking for Diffusion Models Using Tree-Ring Latent Embedding 

**Authors**: Khushi Dixit, Siba Sundar Panda, Vishakha Bhandari, Vinsha Shaik, Priyanka Singh  

**Link**: [PDF](https://arxiv.org/pdf/2612.06380)  

**Abstract**: Generative AI models, particularly diffusion models, have made it possible to produce increasingly realistic images. However, determining the origin and authenticity of generated content remains a challenge. This paper presents a post-quantum secure in-generation watermarking framework for diffusion-based image synthesis. Unlike conventional watermarking methods that modify an image after generation, the proposed approach embeds watermark information directly into the generation process. The framework uses the Discrete Cosine Transform (DCT) to represent the watermark, while Reed-Solomon error correction coding (ECC) provides redundancy for payload recovery and integrity verification. The watermark payload is encrypted using ML-KEM-768 to protect it against potential attacks from both classical and quantum computers. The encrypted bits are embedded in the Fourier domain of the diffusion model latent using a differential tree-ring strategy. Each bit is represented through a comparison between frequency-domain signal groups and corresponding reference groups, allowing blind extraction using a secret key. Experimental evaluation shows a peak PSNR of 41.67 dB and an SSIM of 0.97. The framework also demonstrates low bit error rates and consistent error correction verification across different signal processing and geometric attacks, indicating its ability to preserve watermark information and support image ownership verification. 

---
# Cryptography for Secure Cooperation among AI Agents 

**Authors**: Elette Boyle, Adam Tauman Kalai, Yael Tauman Kalai  

**Link**: [PDF](https://arxiv.org/pdf/2612.06371)  

**Abstract**: Cooperation between agents in AI systems can improve safety and efficiency, but communication between agents raises collusion and privacy concerns. Agents may hide information in ordinary-looking messages, and such steganography can be provably undetectable by monitoring. Messages sent between agents expose sensitive user information or enable providers to acquire knowledge and capabilities from one another's models through distillation.
We show how to convert any protocol between agents who can observe and act on a shared environment into a secure one. Our protocol routes all agent messages through a "connector," a simple non-AI program that can be checked for correctness. Each provider registers its model and prescribed randomness in advance. It then accompanies each reply with a "ZK-SNARG," a cryptographic certificate that lets the connector verify that the reply follows the registered computation. Fully homomorphic encryption (FHE) lets providers run their registered models directly on encrypted prompts and intermediate messages.
The combined effect is as if every provider ran its model exactly as registered and then deleted everything it learned from the interaction, with no need to trust the providers. What remains are inherent risks, those in the final output or actions of the models as registered. Besides showing how to apply these cryptographic tools, we adapt definitions of collusion-free secure multiparty computation to define security for multi-agent protocols in which agents can observe and act on a shared environment. 

---
# WiREBench: Evaluating AI Agents' Capabilities in Reverse-Engineering Black-Box Applications in the Real World 

**Authors**: Alexandra Maxwell, Robin Rheem, Mona Wang, Benjamin Mixon-Baca, Tianneng Shi, Jeffrey Knockel, Ali Aldakheel, Basel Alomair, Prateek Mittal, Dawn Song  

**Link**: [PDF](https://arxiv.org/pdf/2612.06370)  

**Abstract**: As frontier AI technologies dramatically improve their abilities to perform cyber-security and reverse-engineering tasks, it is critical to rigorously and realistically track their capabilities in these domains. Increased agent capabilities in reverse-engineering software binaries will scale black-box vulnerability discovery, which will have dramatic implications on software security at large. In this work, we present WiREBench, a live benchmark derived from popular real-world mobile applications, to measure agents' end-to-end vulnerability discovery and reverse-engineering capabilities. This benchmark, containing 22 protocols and 61 subtasks, evaluates agents' abilities to identify and exploit historical vulnerabilities in binaries' proprietary network cryptography, via black-box reverse-engineering. To resolve these tasks, agents must chain together binary analysis and complex tool use via dynamic application instrumentation. Beyond benchmarking, we ran WiREBench against 228 protocols used across 628 popular real-world applications, identifying and confirming 63 protocol vulnerabilities in them. These results demonstrate WiREBench's utility not just to assess current agent capabilities, but also as a pipeline for reverse-engineering in the real world. 

---
# BitECG: Ultra-Compact 1.58-bit Ternary Neural Networks for Real-Time Edge ECG Biometrics 

**Authors**: Youssef Elmir, Larbi Boubchir  

**Link**: [PDF](https://arxiv.org/pdf/2612.06337)  

**Abstract**: Deep learning models for Electrocardiogram (ECG) biometric identification are accurate, but their memory and energy demands are hard to meet on edge hardware. This paper presents BitECG, an ultra-compact 1.58-bit ternary 1D convolutional neural network trained from scratch with quantization-aware training and edge-preserving signal refinements. Hardware feasibility is assessed without accelerator bias on a single-thread CPU benchmark that profiles memory, single-core latency, operation counts, and a theoretical CMOS energy model; identification is evaluated on ECG-ID, CYBHi, and Heartprint. BitECG reaches 88.46% record identification on Heartprint and 81.48% on ECG-ID, within 2.1~points of its FP32 student on Heartprint and 0.7~points above it on ECG-ID under identical whitened record scoring, with record-level EERs of 2.9%/5.1%, and 91.80%--73.21% on CYBHi under its published within-phase protocol (34.85%--41.54% cross-phase), at or near the FP32 baseline throughout. It converts 97.0%--97.8% of FP32 multiply-accumulate operations into ternary bit operations, and needs only 0.15--0.28~MB of weight storage, 17--66~KB of peak activation RAM, and 1.56--2.50~ms per heartbeat at standard width. These results indicate that high-precision continuous ECG biometrics fit within sub-350~KB budgets on microcontroller-class hardware. Nonetheless, the budgets are estimated on a single-thread CPU proxy; validation on physical edge platforms remains future work. 

---
# FedRACE-P: Risk-Calibrated Personalized Federated Learning for Credit Risk under Heterogeneous Bank Portfolios 

**Authors**: Zhaoen Qu, Lei Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.06331)  

**Abstract**: Cross-institution credit modeling is a natural federated learning (FL) problem: borrower records are privacy-sensitive, while portfolios differ sharply in default prevalence, exposure scale, and risk composition. Yet standard FL optimizes average predictive loss, whereas a lender consumes probability of default (PD) estimates for decisions in which miscalibration and high-exposure missed defaults can matter more than a small change in average accuracy. We propose FedRACE-P, a risk-aligned personalized FL framework combining exposure-weighted tail learning, Brier regularization, bounded lender-risk-aware aggregation, proximal local adaptation, and local monotone calibration. We evaluate it on three public credit benchmarks plus 216,782 mature U.S. SBA 7(a) loans naturally partitioned across 20 real lending institutions. The SBA study uses a strict out-of-time protocol (2010-2016 train, 2017 validation, 2018-2019 test), while the benchmark suite adds 5-50-client scaling, three Dirichlet heterogeneity levels, ablations, and hierarchical paired inference. On SBA, FedRACE-P improves mean AUPRC from 0.4357 to 0.4557 and AUROC from 0.8330 to 0.8386 over the matched FedAvg-FT personalization baseline; hierarchical 95% intervals exclude zero for both gains. On the 150,000-borrower GMSC benchmark, it also reduces ECE from 0.119 under FedAvg to 0.017 and ES90 exposure-tail loss from 0.672 to 0.415. The results show that scalable federated credit-risk learning should be evaluated on natural institutional boundaries and temporal shift, not only synthetic non-IID partitions or pooled ranking. 

---
# Level of Detail Attention: Allocating Resolution Instead of Sparsity 

**Authors**: Daniel Goldstein, Masahiro Shimose, Eugene Cheah  

**Link**: [PDF](https://arxiv.org/pdf/2612.06330)  

**Abstract**: Most sparse attention methods attend to a subset of keys, ignoring the rest and thereby amplifying any mistakes while entirely removing the ignored set from softmax normalization. We introduce Level of Detail (LoD) Attention, a training-free approximation to dense softmax attention that represents less important keys and values at reduced resolution instead of discarding them. For language inference, LoD requires no changes to pretrained model weights and achieves $O(N^{3/2})$ prefill work and $O(N^{1/2})$ work per decode step. Experiments on Qwen3.8 and K2 Horizon show that LoD largely preserves aggregate quality. On Qwen3.8, two-tier LoD accelerates attention computation by over 6x during both prefill and decode in our 128K prompt batch size 8 benchmarks. Its similarity-based grouping scheme also permits the reduction of the LLM key-value cache to a compact INT4 representation, saving VRAM with little additional aggregate quality loss. To show the versatility of our method across modalities we also demonstrate LoD for MiniMax-H3 video generation. We release our code under the Apache 2 license at this https URL 

---
