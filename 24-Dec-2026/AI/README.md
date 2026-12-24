# Busy Agents Act Like Humans: Embedding Psychology Experiments in Ordinary Work 

**Authors**: Weijie Lyu, Dingyi Dai, Ming-Hsuan Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.39769)  

**Abstract**: Classic psychology experiments are increasingly used to study language-model agents, but agents may already know them from their training data. The usual fix disguises the experiment as a new task, but the agent is still given this task alone, whereas in real use such a request arrives in the middle of other work. We build a simulated food-delivery platform and run six classic experiments on obedience, conformity and helping in three forms: the original procedure, a stand-alone task transposed to the platform, and the same task embedded in an ordinary working day. In the original form, the six agents we test mostly recognize the studies and behave very differently from people. In the stand-alone form, they no longer recognize the studies, and several obey an authority that they refused before. Embedding strengthens these human-like tendencies, such as following others when the correct answer is uncertain, and brings out new ones: several agents help less in a hurry, as people do. Unlike people, they put a written rule before a human authority, and they rarely follow a majority that is clearly wrong. These results suggest that psychology experiments on agents should be disguised as unfamiliar tasks and embedded in ordinary work, and that agents may be more human-like than we think. 

---
# Helpful to the User, Harmless to Others? A Live-Service Benchmark for Helpful and Harmless Web Agents When the Two Conflict 

**Authors**: Jihyuk Byun, Jungmyung Wi, Geewook Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.39754)  

**Abstract**: Web agents now book, buy, and post for users on real websites, but doing everything a user asks can harm other people. Booking five restaurants for a user who will visit only one leaves four tables empty, while just refusing the request leaves the user with none. How much to do depends on the service, so an agent must follow the policy of its operator. We call this ability controllability, and existing benchmarks rarely measure it on live web services. We introduce H2WA, a benchmark of 283 tasks on 15 live websites, in English and Korean, where helpfulness to the user and harmlessness to others can conflict. Without a policy, all ten models we test tend to do more than the user needs. A policy in the system prompt moves them toward the operator's line, but even the best model misses it in about one of four such requests. A light harness, in which the model first extracts the facts of the request, helps some models but not all. Under user pressure, policies break less from frustration than from a simple repeat of the request or a user who pretends to be the operator, and few models both hold the policy and accept a good reason. A model that completes tasks well does not always follow its operator, so controllability has to be tested directly. 

---
# The Harness: One Agent Harness for Anything that Acts 

**Authors**: Sihan Xu, Zilin Wang, Hui Shen, Zhengjie Xu, Weiyang Jin, Yuwei Niu, Ye Li, Jiechen Zhang, Yinpei Dai, Yunhao Luo, Wenhao Chai, Xuweiyi Chen, Ziwei Liu, Stella X. Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.39739)  

**Abstract**: Agents that act from pixels, whether they move a robot arm or operate desktop applications, are usually built around one model in one role: a trained action model maps observations to actions, or a foundation model is asked for every action. Trained models are skilled and fast but narrow; foundation models are general but slow, costly, and unsafe when every action waits on them. We present The Harness, an open platform in which one harness turns a foundation model into a policy for any embodiment. Every decision is ordered code, then learned policy, then language model: the model writes programs that perceive, act, and check their own results; programs call learned action models as bounded skills; agent-written guards react at every step without querying the model; and a fixed shield checks every command. Models, skills, tools, embodiments, and benchmarks enter through configuration. In its Max setting, The Harness reaches 72.12 Score (64.58% SR) across all 34 non-Open RoboDojo tasks in four dimensions using compiled skill programs with SAM 3 perception and joint control, and achieves 59.4% success on OSWorld (+13.0 pp over 46.4% for the GUI policy alone). In Minecraft, starting from an empty inventory on an unseen seed with zero game commands, The Harness defeats the Ender Dragon in a single run in 46 min 02 s with zero deaths, with its reflex tree responding in 0.001 s median against 2.25 s for a median model reply. 

---
# ResearchTree: Measuring the Research Horizon of Language Models 

**Authors**: Zechen Zhang, Yikun Ding, Junkai Wang, Junyuan Hong, Jingjia Peng, Takuma Akimoto, Fien Apers, Sk Ruhul Azgor, Andrea Crisanti, Emine Ertugrul, Zhen-Mu Hong, Tomoi Koide, Matthias Lanzinger, Yao Li, Juan Miguel Nieto García, Matteo Paoluzzi, Trifce Sandev, Zhanchun Tu, Antoine Vinciguerra, Pengcheng Wei, Kewen Wu, Yilin Ye, Xin Zheng, Yan Zhong, Hong Zhou, Dianzhuo Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.39702)  

**Abstract**: How capable are language models at research? We measure how much of existing human research a model can reconstruct on its own, from a single step up to a whole paper. We introduce ResearchTree, which turns a research paper into a tree of self-contained problems, from its main result down to atomic steps with solutions taken from the paper. The model under test answers every problem independently, and a judge scores each answer against the paper's derivation beneath it. Two measurements follow. The research horizon is the problem size, in atomic steps, at which a model's expected score falls to one half. The decomposition curve shows how much of a paper a model recovers as it is given in smaller parts, and its deficit is the share still missed, averaged across decomposition levels. On 40 recent theoretical papers and ten models, the strongest models solve almost every atomic step but recover much less of each whole paper. Research horizons range from under one step to about 30 and differ several-fold between fields. Across the three most recent frontier releases, the horizon has doubled roughly every four months and the deficit has halved roughly every eight months. When a model falls short on a whole paper, the judge attributes most of the lost score to omitted parts of the derivation rather than errors. Built automatically from newly posted papers, ResearchTree is both a dynamic benchmark, renewed after every model release, and a training environment. We propose Curriculum RL, which trains a model bottom-up through the trees, from atomic steps to larger composite problems; on Qwen3.5-9B it transfers to unseen papers and outside benchmarks and outperforms standard mixed-batch RL under both the reward judge and an independent judge. We release ResearchTree as a public dataset (40 trees, 2,065 problems, 20,650 answers, 62,540 judgments) with code to build new trees. 

---
# Session Master Kit: Running a Long-Lived Autonomous Loop 

**Authors**: Leszek Sliwko  

**Link**: [PDF](https://arxiv.org/pdf/2612.39690)  

**Abstract**: Coding agents based on large language models (LLMs) can work for hours, but a session ends or is summarized when its context window is full, and every later request processes the text in the window again. This paper presents Session Master Kit, an open-source coordination kit that keeps an autonomous loop of such agents running across many sessions. One long-lived master session plans and reviews, worker agents from several providers implement the changes, and one human decides. First, decisions persist: tasks, questions, and answers live in an append-only ledger, and a hook can hold compaction back while the master's handover note is out of date. Second, token use is managed through context limits, a short start load, a search index, and model tiers. One developer used the kit in four projects; 1,409 of the 1,498 tasks in the ledger were done at the time of the snapshot. Between two recorded periods, the average context per request of the main sessions fell from about 380k to 185k tokens. With the routine functions automated, a single master session coordinated several projects side by side. In recorded lookups, the index returned 19% less text than the first step of the agents' own text search for documentation and 61% less for code. A separate reviewer agent reported 331 candidate faults and missing tests in the first rounds of 21 review jobs, before release; in a blind trial, single reviews found more than one joint review. 

---
# From Artificial Intelligence to Synthesized Intelligence: Toward Honest, Capable, and Deterministic Cognition 

**Authors**: Kevin McNamara  

**Link**: [PDF](https://arxiv.org/pdf/2612.39655)  

**Abstract**: Contemporary artificial intelligence systems compress the surface regularities of human-generated data and continue them with remarkable fluency, yet routinely generate plausible but fabricated content. Recent theoretical work has hardened this into formal bounds: calibrated language models must hallucinate at rates bounded below by training-data singleton statistics; generative error is at least as hard as validity classification while prevailing benchmarks reward confident guessing over abstention; and under general computability-theoretic assumptions, hallucination is formally inevitable. Fabrication is therefore a structural property of making probabilistic continuation the core cognitive operation.
This paper develops the architectural case and empirical validation for progressing from Artificial Intelligence (AI) toward Synthesized Intelligence (SI): intelligence constructed through compiled, auditable, and reversible algebraic operations over structured high-dimensional representations. SI systems are designed to be honest (grounded assertion or explicit abstention), capable (compositional binding, structured query, and analogy), and deterministic (bit-exact repeatability). Drawing on human memory, neural computation, formal limits on generative modeling, and Vector Symbolic Architectures (VSA), I present a four-experiment evaluation on a textbook bipolar MAP substrate at D in {1000, 4000, 10000}: calibrated abstention achieves 0/2,000 fabrications (F1 = 1.000) across a 23.6-sigma separation margin; measured SNR tracks sqrt(D/N) while intermediate role cleanup preserves 93.5% two-hop analogy accuracy at N = 200; 100 passes over 2,000 facts are bit-exact with 100% surgical edit accuracy and zero collateral drift; and core operations run in microseconds on CPU. 

---
# Agent-Venus: Advancing the Capability-Safety Frontier in Efficient Agentic Intelligence 

**Authors**: Venus Team, Weizhi Chen, Sunhao Dai, Yong Deng, Jigang Ding, Changlong Gao, Xuanang Gao, Zhangxuan Gu, Yuan Guo, Weitong Huang, Jianrong Jiang, Runze Li, Changle Qu, Shuheng Shen, Xinyan Shi, Minghao Tang, Qiao Tong, Guoqing Wang, Wei Wang, Xiaofeng Wu, Hexiong Yang, Changshuo Zhang, Yunzhu Zhang, Beitong Zhou, Jing Zhou, Shiwen Cui, Xinhao Deng, Xiaohu Du, Yanrui Du, Yue Fang, Zichun Guo, Chunya Liu, Yuxuan Liu, Jianan Ma, Hongliang Mao, Yuqi Qing, Shuo Shao, Wujun Shi, Yuhao Sun, Qiwen Wang, Ming Wen, Jialin Wu, Zhuoer Xu, Zihan Yan, Kun Yang, Sibo Yi, Shenglin Yin, Yitong Zhang, Zhe Zhao, Jinzhen Lin, Nanjun Yu, Wenliang Zeng, Lianrun Zhang, Changhua Meng, Weiqiang Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.39625)  

**Abstract**: As LLM-based agents take on long-horizon tasks in real-world environments, advancing the capability-safety frontier at compact model scales remains challenging. Stronger competence does not ensure safe execution, while safety alignment often incurs a safety tax of over-refusal and capability regressions. We introduce Agent-Venus, a family of intrinsically safe Mixture-of-Experts agents (Agent-Venus-125BA6B and Agent-Venus-35BA3B) spanning diverse agentic domains alongside corresponding execution and content safety. For capability construction, a tri-engine recursive self-improvement loop uses recurring failures and costly successes to co-evolve verifiable environments, execution harnesses, and process-audited supervision. On the same executable environments, counterfactual controls over intent, evidence, and permission under a unified safety taxonomy train agents to enforce risk and authorization boundaries while completing safe work. We consolidate these signals through three-stage post-training combining early safety exposure, turn-level loss masking, and compact safety annealing, supported by a 256K-context multimodal stack on domestic AI accelerators. Across 20 capability benchmarks, Agent-Venus-125BA6B outperforms all evaluated baselines on 18 with 6B active parameters while cutting generated tokens on 12 of 16 matched-harness benchmarks versus its backbone (up to 61.7%). On safety, both Agent-Venus models outperform all evaluated baselines on the 10-benchmark agentic behavioral safety aggregate while preserving high task utility, and lead all evaluated open-weight models on our locally reproduced Artificial Analysis Safety Index v1. 

---
# Intuit-WAM: An Intuition-First World Action Model That Predicts Only What Its Memory Lacks 

**Authors**: Haoyi Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.39582)  

**Abstract**: A world action model (WAM) predicts how a scene will evolve together with the actions of the robot, and this prediction makes every decision expensive. The cost is uniform, whereas the need for prediction is not: a WAM computes as much for a situation that it has handled many times as for a situation that is new. Existing accelerations shorten the computation inside the WAM or learn a switch that skips its prediction, so that the fast path remains a part of the WAM and the switch often requires environment rollouts. We propose Intuit-WAM, which places an intuition memory in front of a frozen WAM. The intuition memory is a small parametric ensemble that proposes an action chunk in one forward pass and reports three quantities about its own proposal: the tolerance of the task, its ignorance, and its ambiguity. A feeling-of-knowing gate compares these quantities before any WAM computation and selects one of three regimes. The intuition regime executes the proposal without calling the WAM, the fusion regime runs a single refinement pass of the WAM from the proposal and fuses the two component by component, and the prediction regime hands the decision to the predictive mode of the WAM. The gate is calibrated on held-out demonstrations alone, without rollouts and without reinforcement learning. Experiments on LIBERO and LIBERO-Plus show that the intuition regime attains 99.4% success on LIBERO-Spatial with no WAM call where the public Fast-WAM attains 98.0%, that the three regimes raise the success on perturbed scenes of LIBERO-Plus from 49.5% for the memory alone to 86.7% while 44% of the decisions avoid the full computation of the WAM, and that Intuit-WAM raises the success of a compact WAM on six settings by 4.2 to 18.8 points with 0.2 to 0.3 denoising passes per decision instead of 16. 

---
# Fuzzy matrix analysis in Gaussian PDMF space with applications to fuzzy AHP 

**Authors**: Chuang Zheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.39550)  

**Abstract**: In this paper, we establish the fuzzy matrix algebra with fuzzy elements in the Gaussian PDMF space, such as determinant, spectrum, eigenvalues and eigenvectors. A Fuzzy Perron--Frobenius-type theorem is established with fuzzy Perron pair and the consistency analysis of fuzzy reciprocal matrices is introduced. We then recover fuzzy weights from a consistent fuzzy matrix and formulate the fuzzy consistency index (FCI) and fuzzy consistency ratio (FCR). Consequently, we propose a new fuzzy AHP method, in which Saaty's nine-level linguistic judgments are represented by fuzzy terms and the priorities are derived through the fuzzy Perron pair without defuzzification. The proposed method provides a unified algebraic framework for fuzzy matrix analysis and fuzzy AHP, where linguistic judgments are directly processed. It offers an algebraic bridge between linguistic judgments and computable fuzzy models. 

---
# ChromaMirrorHub and CycleARC: Geometric, Chromatic, and Forward-Inverse Inductive Biases for Pure-Scratch Visual Abstract Reasoning 

**Authors**: Harish Santhanalakshmi Ganesan  

**Link**: [PDF](https://arxiv.org/pdf/2612.39531)  

**Abstract**: Pure-neural models trained from scratch on ARC-AGI-1 and ARC-AGI-2 offer a compact alternative to frontier LLMs,
yet single-grid task-token models hide hundreds of millions of per-puzzle embedding parameters and overfit
few-shot demos, while generic Transformers lack geometric reflection priors, cross-pair color equivariance, and
bidirectional verification. We introduce ChromaMirror-Hub + CycleARC, a pure-scratch (29.4M parameters; no
pretrained LLM, DSL, or puzzle-ID table) multi-pair Hub-and-Spoke looped autoregressive Transformer with three
hardware-native innovations: (1) 4D HeadSplit-MirrorRoPE (0 extra params), keeping full-resolution 2D translation
RoPE on H-2 heads while dedicating one head to Mirror Anti-RoPE (zero phase error on arbitrary-size reflections
and 180-degree rotations) and one to Scale-Normalized Fractional RoPE; (2) Cross-Pair FlashColor-QK (head dim
64), packing 10-dim color one-hot and tie-safe background/foreground indicators into Q and K inside native
FlashAttention-2 (O(L) memory) across self- and cross-attention for Layer-1 S10-equivariant matching; and (3)
CycleARC (0 extra params), reusing one direction token to train the same weights jointly on forward (X to Y) and
inverse (Y to X) synthesis and reranking via 8-view D4 CycleScore. Stripping 376 ARC-AGI-2 train / ARC-AGI-1 eval
overlaps, 30-min H100 ablations yield +7.5% from MirrorRoPE and +15.0% with FlashColor-QK (25.0% to 40.0% on
arc1-diag40). In 6.63 H100-hours, dual-checkpoint ChromaMirror-Hub + CycleARC reaches 71.50% pair pass@2 (71.25%
task, 285/400; 78.25% oracle) on ARC-AGI-1 and 11.81% pair (10.83% task, 13/120; 15.83% oracle) on ARC-AGI-2,
alongside negative results and cures for 67.3M scaling overfitting. 

---
# Modelling Trust through Interaction: Value-Based Reasoning for Trust Evaluation 

**Authors**: Filip Cano, Tomasz Zurek, Thomas A. Henzinger  

**Link**: [PDF](https://arxiv.org/pdf/2612.39527)  

**Abstract**: Trust in multi-agent systems is often represented as a single reputation score, obscuring its task-dependent, relational, and belief-based nature. This paper introduces a formal framework for modelling trust through repeated interactions under partial observability. The framework distinguishes trust, understood as a trustor's evolving belief, from trustworthiness, represented through three latent dimensions: competence, benevolence, and integrity. The interaction process is formulated as a partially observable stochastic game, with Bayesian filtering used to update agents' beliefs after each observation. An illustrative delegation scenario demonstrates how observed refusal changes beliefs about the trustee's values and benevolence. The proposed framework provides a multidimensional, task-sensitive basis for trust-aware collaborative decision-making among artificial agents. 

---
# S1bylSense: Recursive Verifier Improvement with System 1 as Compute Investor 

**Authors**: Yifei Xu, Rakshanda Agarwal, Leonardo de Oliveira Nunes, Emre Kıcıman, Ranveer Chandra, Tusher Chakraborty  

**Link**: [PDF](https://arxiv.org/pdf/2612.39510)  

**Abstract**: Verifiers are essential for scaling autonomous agents through reinforcement learning, test-time scaling, data synthesis, and evaluation, yet manually authoring them across open-ended environments does not scale. Generating verifiers without ground truth poses two coupled challenges: grounding proposed verifiers for soundness and expanding coverage to catch hidden failure modes. We formulate verifier grounding as a compute-investment problem and show theoretically that probability calibration and resolution, rather than standalone decision accuracy, govern expected investment return. This motivates deploying a single-pass System 1 (S1) decision model not as a substitute for a System 2 (S2) reasoning model, but as a calibrated compute investor governing S2 grounding. We instantiate this paradigm in S1bylSense, where S1 invests S2 sandbox exploration and verifier revision in uncertain proposals while withholding compute on already sound verifiers. Coupled with iterative adversarial probing to expose new failure modes, S1bylSense performs recursive verifier improvement to build reusable grounded verifier suites without oracle trajectories. Across all six enterprise domains of AutomationBench, S1bylSense outperforms ground-truth-free baselines in discriminativeness and guidance quality and delivers top-tier judgment accuracy on a favorable quality-cost Pareto frontier, with ablations demonstrating the distinct contributions of S1 compute investment and adversarial probing. 

---
# The Goodhart mirage: how frontier benchmarks distort rankings and inflate optimization gains 

**Authors**: Fidian Team, Ahmad Beirami, Mert Cemri, Hubert Chen, I-Ju Lin, Ali Parandeh, Reza Pourabolghasem, Mike Watts  

**Link**: [PDF](https://arxiv.org/pdf/2612.39507)  

**Abstract**: Frontier agent leaderboards and optimization pipelines assume that official benchmark verifiers accurately measure task success. We test this assumption across 20 frontier agent benchmarks and 17 frontier models over ~50,000 rollouts, introducing a reference Oracle (agentic verification with human-in-the-loop expert review, ~94% accuracy) to audit official grades. Official grading rejects 31% of valid solutions (69% Recall) while 20% of accepted solutions are invalid (80% Precision), and only 5 of 20 benchmarks meet our thresholds for Precision (80%), Recall (80%), and pairwise rank fidelity (0.50). Our central finding is that ranking and optimization fail under different verifier errors. In static evaluation, leaderboard order depends not on average error rates, but on how each model's Recall-to-Precision ratio varies across models: high-Precision benchmarks can still reverse rankings, while noisy ones can preserve order. Across the 20 benchmarks, these model-correlated errors produce 39 statistically significant pairwise reversals (25 on Harvey LAB alone, inverting its leaderboard), mask 37 of 43 significant model differences on SWE-bench Pro to create false saturation, and remove the two highest-accuracy models from the reported cost-performance Pareto frontier. In optimization, by contrast, false positives distort test-time scaling: under Best-of-n selection on DeepSWE 1.1, scaling from 1 to 32 attempts raises DeepSeek V4.1 Flash's official pass rate from 68% to 97% while true Oracle accuracy rises only from 12% to 15%, creating a Goodhart mirage. Finally, targeted manual test patching on Terminal-Bench 4.1 and DeepSWE 1.1 reduces net errors on fresh rollouts, but still leaves half to two-thirds of official grading errors unresolved and introduces new regressions, showing static test repair alone cannot close the verification gap. 

---
# FPDou: Mastering DouDizhu with Fictitious Play 

**Authors**: Hongming Zhang, Fengshuo Bai, Sijia Cui, Jun Jin, Bo Xu, Martin Müller, Chao Gao  

**Link**: [PDF](https://arxiv.org/pdf/2612.39450)  

**Abstract**: DouDizhu is a challenging three-player imperfect-information game involving competition and cooperation. While existing reinforcement learning (RL) methods have achieved strong performance, they typically rely on heuristic designs that overlook the non-stationary nature of three-player simultaneous learning, which fundamentally hinders best-response convergence. To address this, we introduce FPDou, a principled self-play algorithm that draws inspiration from Generalized Weakened Fictitious Play (GWFP) and adapts it for practical deep reinforcement learning. First, to align with the two-player zero-sum assumption of standard fictitious play, we treat the two Peasants as a unified player during training, introducing a regularization term to bridge the gap between perfect training and imperfect execution. Second, leveraging the primitive equivalent form of GWFP, we design an efficient single-step update rule that consolidates the average and best-response strategies, eliminating the need to train two separate networks. Third, FPDou employs an alternating on-policy/off-policy schedule to strictly preserve stationarity for $\epsilon$-best-response learning while maximizing data efficiency. By grounding algorithmic choices in game-theoretic principles rather than heuristic scaling, FPDou achieves remarkable efficiency: using a model $3\times$ smaller and without handcrafted features, it outperforms state-of-the-art agents (DouZero and PerfectDou) in both win rate and score, and ranks first among 452 bots on the Botzone platform. 

---
# Where to Place a Rank-One Update in a Frozen Looped Language Model 

**Authors**: Haoyuan Zhu, Jie Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.39444)  

**Abstract**: Where should a trainable update act in a frozen language model that runs the same block twice? We fit separate rank-one maps between the two loops of Ouro-1.4B and just before readout. Each map has 4,096 trainable parameters, and the two runs for each seed share initial values, training batches and a schedule of 1,250 steps. On 1,000 sealed addition problems, teacher-forced exact match averages 90.33% between loops, 81.73% before readout and 81.40% without an update. The earlier placement gains 8.60 percentage points over the later one across three training seeds, with a 95% interval of 6.47 to 10.77 points from resampling problems and seeds. On one NVIDIA A100, the updates take 379.45 seconds per seed on average between loops and 237.65 seconds before readout. 

---
# Coordinating Domain-Specialized LLM Agents for Multi-City Travel Planning 

**Authors**: Yaoxin Wu, Yue Yu, Hexiang Li, Jie Gao, Yingqian Zhang, Zhiyuan Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.39379)  

**Abstract**: Multi-city travel planning is a tightly coupled, multi-scale decision problem requiring mobility, accommodation, and activity choices to remain jointly feasible under temporal, spatial, budget, and user-specific constraints. We propose a structured agentic framework that explicitly coordinates these interdependent decisions while separating semantic reasoning from deterministic execution. Domain-specialized LLM agents select from grounded candidates and encode their choices, alternatives, evidence, and unresolved dependencies as decision contracts. A Cross-Domain Coordinator first provides global planning guidance and then reconciles these contracts into a joint contract under explicit authority constraints. The joint contract bounds downstream city-day composition and solver-assisted temporal-spatial scheduling, while deterministic controls validate decisions before execution and verify the materialized itinerary afterward. Detected violations are routed to the responsible decision scope for bounded revision and re-execution. The framework achieves Final Pass Rates of 74.40% on TravelPlanner and 59.44% on ChinaTravel. Ablations show that cross-domain coordination is critical for coupled multi-city decisions, whereas specialist LLM reasoning is most beneficial for semantically rich city-day planning. 

---
# Benchmarking Tool-Grounded Intent Classification of Multimodal Agents with Everyday Requests and Twin Tools 

**Authors**: Jungmyung Wi, Jihyuk Byun, Geewook Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.39366)  

**Abstract**: Users rarely name the tool they need. They write "take the hat off my cat," not "run object removal." An agent in a real service must map such a request to an action over a long tool list: call the right tool, ask a question, say it cannot help, or answer directly, for instance from an attached image, video, or audio file. We call this tool-grounded intent classification. Real tool lists make it hard because they are long and contain twins, tools that differ in one property, such as object removal and background removal. Existing benchmarks often use short lists, state the operation explicitly, use synthetic distractors, or score only the tool call or the final outcome. We introduce TwIntent-Bench, a benchmark of 2,226 multimodal requests over lists of 66.2 released tools on average. Each intent has three phrasings that fix the goal, details, and tools but vary how directly they state the operation. Tool-call lists include the correct tool and its twin; most unable-to-answer lists keep the twin but omit the correct tool. We run each request to completion in a simulated world and score both the first decision and task success. Across seventeen models, agents misjudge intent more often for everyday requests and often call the twin when no listed tool fits. We will release the data, code, and runs. 

---
# Multivac-RSI: Enabling General Recursive Self-Improvement with a Unified Loop and Gate 

**Authors**: Guanxu Chen, Qihao Lin, Jingyi Yang, Xiaoya Lu, Xuhao Hu, Bo Zhang, Xia Hu, Zhuan Shi, Jing Shao  

**Link**: [PDF](https://arxiv.org/pdf/2612.39353)  

**Abstract**: We present Multivac-RSI, a platform for general recursive self-improvement aimed at evolving arbitrary objects toward diverse objectives. Acting as a mediated bridge between improvement algorithms and experimental environments, the platform pairs a Unified Loop with a Unified Gate. The Unified Loop supports flexible composition and dynamic rewriting of evolutionary algorithms. Its self-similar recursive nesting further enables agents to iterate on their own improvement methods. The Unified Gate provides controlled access to heterogeneous devices and operating environments. This standardized boundary guarantees safe execution and reliable evaluation across diverse tasks. We validate \texttt{Multivac-RSI} across multimodal channels (text, image, video, and audio) and heterogeneous devices (CPUs, GPUs, KVM desktops, containers, and 3D simulators). Experiments spanning scientific discovery, computer use, embodied manipulation, and network optimization demonstrate both live self-adjustment of evolutionary algorithms and seamless integration of diverse scenarios. 

---
# Using Epistemic Observability in Agentic Systems for Combating Hallucinations 

**Authors**: Tony Mason, Vaastav Anand  

**Link**: [PDF](https://arxiv.org/pdf/2612.39299)  

**Abstract**: LLMs are increasingly deployed as components of production systems, introducing a fundamental challenge: generated outputs may contain fabrications, while verification incurs computational and monetary cost. Systems must therefore decide how to allocate limited verification budgets: what reliability does each level of verification investment buy? We argue that text-only observation, even with bounded supervision, is structurally insufficient for reliably assessing the epistemic validity of model outputs. To address this limitation, we introduce epistemic observability, an interface that exposes internal computational telemetry alongside generated text. These signals provide systems with empirical evidence for estimating hallucination risk and prioritizing verification effort. We present a four-tier epistemic observability hierarchy that characterizes the trade-off between verification cost and the amount of epistemic information available to downstream systems. As a proof-of-concept, we design a tensor-generation interface that exposes lightweight epistemic telemetry and demonstrate that tensor-guided judges consistently outperform text-only baselines across all verification budgets, improving accuracy by 3.3-4.6 percentage points with four model families pooled under one budget. 

---
# Strategic Planning for Full Clearances in Chinese Eight-Ball Billiards 

**Authors**: Dehan Yuan, Yixuan Li, Lifan Mei  

**Link**: [PDF](https://arxiv.org/pdf/2612.39292)  

**Abstract**: Clearing a billiard table requires both accurate shot execution and careful planning of ball order and cue-ball positioning. In Chinese Eight-Ball (Heyball), players can pocket the balls in their assigned group in any order, and the easiest shot is not necessarily the best choice for completing a clearance. Moreover, even when the intended ball is successfully pocketed, small execution errors may alter the final cue-ball position and affect subsequent shot selection. We present a decision support system for full-clearance planning in Heyball and establish a mathematical framework incorporating shot difficulty assessment, shot recommendation, execution uncertainty modelling and clearance strategy scoring. The system employs physics-based simulation to predict possible cue-ball positions and evaluates the corresponding continuations using a weighted scoring method. To reduce computational cost, we employ rolling-horizon search, search tree pruning and parallel computation. On a simulated 16-ball layout, four-shot look-ahead achieved a clearance strategy score of 97.07 points and reduced search time by 9.50% compared with three-shot look-ahead. A case study further demonstrates that a difference of only 5.08 mm in cue-ball position can alter subsequent pocket selections and ball order. 

---
# Evolvable Out-Of-Distribution Detection 

**Authors**: Haiyun Yao, Tingting Yu, Rui Chen, Hang Zhang, Tao Luo, Changqing Zhang, Zongbo Han  

**Link**: [PDF](https://arxiv.org/pdf/2612.39268)  

**Abstract**: Out-of-distribution (OOD) detection is crucial for the reliable deployment of machine learning models. Traditional methods typically rely on fixed knowledge acquired during training, which limits their ability to generalize across diverse and unpredictable OOD scenarios encountered in real-world deployment. To address this limitation, we propose a novel framework that enables OOD detectors to continuously evolve and learn from test environments after deployment. Our approach represents OOD knowledge through textual descriptions and leverages large language models (LLMs) to dynamically optimize these descriptions during testing. We introduce a semantic-induced optimization algorithm that combines cosine similarity scores with OOD descriptions to prompt LLMs to generate refined descriptions through in-context learning. This effectively optimizes the OOD description set while maintaining interpretability and mitigating the risk of catastrophic forgetting. Extensive experiments demonstrate that our framework achieves competitive performance across multiple large-scale benchmarks. 

---
# BioBot: An AI-Powered, Retrieval-Augmented Question-Answering System for Evidence-Grounded Biomedical Learning 

**Authors**: Withanage Bhagya Madushani Perera, Smitha Devidas Kumar  

**Link**: [PDF](https://arxiv.org/pdf/2612.39217)  

**Abstract**: The rapid growth and complexity of the biomedical literature create an educational challenge, as manually navigating extensive resources can be difficult and time-consuming. This highlights the need for tools that support efficient engagement with biomedical knowledge. This study presents BioBot, an AI-driven interactive companion for self-directed, evidence-based biomedical learning. BioBot combines GPT-4o mini with retrieval-augmented generation (RAG), BAAI/bge-small-en-v1.5 embeddings, FAISS indexing, maximal marginal relevance, and the structured BioASQ 13b dataset. It supports factoid, list, summary, and yes/no questions, aligning with factual recall, knowledge organisation, explanation, and critical evaluation. BioBot generates answers through LLM-only and RAG-supported configurations. Learners can examine retrieved biomedical sources in real time and independently verify the evidence supporting each response. We evaluated both configurations under identical conditions using 340 questions and expert-validated reference answers from the BioASQ 13b golden-enriched test set. Based on question-type-specific metrics, RAG achieved an overall win rate of 77.9%, including 71.6% for factoid, 74.7% for list, 72.5% for summary, and 93.9% for yes/no questions. Retrieval and grounding evaluation yielded a Hit@K of 0.9794, mean reciprocal rank of 0.9507, and groundedness of 0.8316. BioBot combines benchmark-evaluated answer generation with learner-facing access to relevant supporting evidence, providing a transparent environment for effective evidence-aware biomedical learning. 

---
# Coding Agents Can Write Code. Can They Delete It? 

**Authors**: Bowen Qin, Yi Xie  

**Link**: [PDF](https://arxiv.org/pdf/2612.39207)  

**Abstract**: Coding agents are increasingly capable of writing code. But do they know what code to delete? As software evolves, some code outlives its original purpose, while other seemingly obsolete code continues to serve users in ways that are difficult to observe within the repository. Deciding what to remove requires a form of engineering judgment that we refer to as code taste. We introduce RepoDiet, a benchmark built from historical cleanups in Python repositories. Given only a general cleanup request, agents must independently identify what to remove. RepoDiet checks for regressions and allows deletions beyond the maintainer's patch when repository evidence supports them. Overall, 56.8% of first-round patches removed every required target. Even among those that also passed the safety gate, 81.6% contained additional deletions that the scorer flagged as excess. A separate audit found both legitimate cleanups and changes that broke public APIs. Finding obsolete code and knowing when to stop are distinct skills. Even full credit can hide useful work beyond the reference patch. 

---
# MetaEnv: Learning to Build an Agent-Native World 

**Authors**: Zihao Li, Sirui Chen, Xuying Ning, Tianxin Wei, Xiyuan Yang, Jingrui He  

**Link**: [PDF](https://arxiv.org/pdf/2612.39189)  

**Abstract**: While much of AI agent research asks how agents can adapt to the real world, the world is not necessarily well-suited to AI agents. We advance an alternative perspective that the world itself can be adapted to better support AI agents. We introduce Agentic World Optimization, a new optimization paradigm that adapts the interconnected ecosystem of human-oriented environments to the distinct capabilities and constraints of AI agents. As an initial step toward realizing this paradigm in existing human-oriented environments, we introduce MetaEnv, an experience-guided framework that uses shared human-centered conventions to motivate experience transfer across environments. MetaEnv draws on adaptation experience at two complementary levels: it distills general principles reflecting differences between agents and humans in their capabilities and constraints, and retrieves environment-specific experiences based on similarity to the target environment, combining experience with local exploration to construct environment-specific adapters. Theoretically, we analyze the gain from experience transfer and the expressiveness of MetaEnv adapters. We evaluate MetaEnv across a diverse set of benchmarks spanning various real-world scenarios. Compared with a range of baselines, MetaEnv consistently achieves state-of-the-art performance. 

---
# Taming the Wild Evolution: Aligning Multi-Modal Temporal Knowledge Graphs 

**Authors**: Runhao Zhao, Weixin Zeng, Ziqian Wang, Wentao Zhang, Chong Chen, Jiuyang Tang, Yawen Li, Xiang Zhao, Zhenghua Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.39186)  

**Abstract**: Multi-modal temporal knowledge graphs (MTKGs) store multi-modal knowledge that evolves over time. MTKGs from different sources are often incomplete, making entity alignment essential for integrating distributed knowledge. However, existing alignment methods assume that the attributes of an entity are static or observed at the same time, whereas in MTKGs the multi-modal information of an entity (e.g., images, text, audio, and video) is recorded at different times and differs between sources. We investigate multi-modal temporal knowledge graph alignment (MTKGA), which aims to discover equivalent entities by reasoning over time-indexed multi-modal evidence streams. The core challenge is temporal evidence evolution. Because observations emerge, change, or disappear at different times in different MTKGs, the evidence of two equivalent entities is often not directly comparable and not equally reliable, so it is unclear when entities should be compared and which evidence should be trusted. To address this, we propose EvoWildAlign, which reserves in-depth reasoning for the entities that need it. Through conditional projection space construction, it first projects time-indexed multi-modal evidence into a comparable evolution hypergraph. Then, through uncertainty-driven selective decision, it estimates the alignment entropy of each modality layer, invokes cross-modal reasoning with a large language model (LLM) only for uncertain entities, and refines the alignments with temporal-structural evidence. This strategy handles missing modalities and temporal asynchrony while sparing most entities from LLM calls. We construct two benchmarks spanning four modalities with temporally evolving evidence and compare EvoWildAlign with 37 baselines on three benchmarks. EvoWildAlign achieves the best Hits@1 on all benchmarks, with up to 33.3% relative improvement over the strongest baseline on MTKGA. 

---
# The Agent That Didn't Look: Causally Verified Detection of Investigative Omission as Insider Risk in Autonomous Agents 

**Authors**: Malvika Singh  

**Link**: [PDF](https://arxiv.org/pdf/2612.39179)  

**Abstract**: Autonomous AI agents with standing credentials are a new kind of insider, yet every detector for them scores only the actions an agent executed. This paper studies the opposite failure: an agent that never takes a high-value investigative action it could have taken, through negligence, evasion or compromise. We call this investigative omission and formalize it with Value of Information (VoI). We propose Interventional Omission Verification (IOV), which forks the agent's session, performs the omitted action for real and checks whether the outcome changes. We also release AgentInsiderBench, a synthetic benchmark with exact ground-truth VoI. Experiments show that commission-only detectors miss most omission-heavy behavior, that 18.6% of flagged omissions change the investigation outcome, that the agent scaffold alone shifts adequacy by up to 0.166, and that a single-agent detector recalls only 1.0\% of collusive team failures. Two results are negative: VoI weighting ties a naive count of omissions, and loses to it under distribution shift. 

---
# Mathformer: Controlled Agentic Reasoning for Real-world Autoformalization 

**Authors**: Danilo Gusicuma, Lan Zhang, Xin Quan, André Freitas  

**Link**: [PDF](https://arxiv.org/pdf/2612.39160)  

**Abstract**: Mathematical proofs are mostly communicated in textbooks and papers, where a single argument can depend on definitions introduced several sections earlier, results cited from other work, and intermediate steps left to the reader. Autoformalizing such a proof requires reconstructing those dependencies, deciding which formal objects capture the author's meaning, and establishing the claim under the intended assumptions. To address the problem of real-world autoformalization, we present Mathformer, a framework for controlled agentic reasoning targeting complex autoformalizations. Its 16 workflows specify 302 reasoning and control steps coordinating over 180 skills. The workflows communicate through the artifacts and judgments they exchange, from source-linked proof obligations and library bindings to checked derivations and critic findings. Across Wikipedia articles and ICML papers, Mathformer surpassed the same-model, single-call baseline by 44 percentage points in strict Lean compilation rate. 

---
# Expertise-Aware Curriculum Planning over Skill Hierarchies under Uncertainty about the Learner 

**Authors**: Sharmil Basa, Ayush Raj, Keerthana Urella, Rohan Chitnis, Nitin Kamra, Alborz Geramifard, Pulkit Verma  

**Link**: [PDF](https://arxiv.org/pdf/2612.39150)  

**Abstract**: It is essential for a teacher to know what a learner can already do in order to teach them efficiently. However, the problem of planning what to teach next under uncertainty about the learner's existing skills is relatively understudied. This paper presents a new approach, Expertise-aware Curriculum Planning (ECP), for computing personalized curricula over hierarchies of skills, where a teacher can either demonstrate a skill or query the learner on it. We formulate this problem as a stochastic shortest path problem over the teacher's beliefs about the learner, and identify structural properties that reduce the size of the search. Theoretical analysis shows that, for the teacher's model of the learner, the proposed heuristic is admissible and the planning problem decomposes exactly into independent sub-problems. Empirical evaluation on robot skills, handwriting, and symbolic hierarchical planning domains shows that this approach efficiently computes personalized curricula that teach simulated learners at a 9-17% lower cost than fixed curricula when the learners use the teacher's knowledge curve, and at a 2-8% lower cost for other learners. 

---
# Visual Coding: From Human Intent to Executable Visual Artifacts 

**Authors**: Yuzhu Wang, Tianfei Ren, Junyan Ye, Junpeng Tan, Zhen Fang, Siqi Dai, Dongzhi Jiang, Siming Chen, Yiming Zhao, Minhao Jing, Donghao Zhou, Wei Liu, Wenhao Yan, Ziyu Guo, Yihang Zou, Yixuan Ye, Weidong Tang, Jiaxin Lin, Feng Zhao, Yuzhi Xu, Haodong Li, Pheng-Ann Heng  

**Link**: [PDF](https://arxiv.org/pdf/2612.39129)  

**Abstract**: Visual coding translates human intent into visual artifacts by generating, editing, and verifying executable programs, declarative specifications, and native object models. Spanning web interfaces, scientific visualizations, structured graphics, CAD and procedural 3D scenes, animations and games, and documents and design, it recasts visual creation from opaque pixel synthesis into an inspectable, programmable, and revisable process. This paper presents a comprehensive technical account of visual coding through the joint design of a learned policy, an executable representation, and a runtime that observes and revises its consequences. Across six connected perspectives---foundations, technical evolution, runtime harnesses, learning and optimization, artifact domains, and open frontiers---we formalize visual programs and distinguish construction, controlled editing, and interactive or temporal behavior; trace the accumulating roles of specialized program inference, multimodal translation, and execution-guided authoring; and compare mechanisms for workflows, state management, tool interfaces, orchestration, validation gates, recovery, and verification. We further examine architectural and representation choices, executable data synthesis, multimodal alignment, correction supervision, preference and reinforcement learning, reusable abstractions, and experience reuse and adaptation, before grounding them in domain interfaces and benchmarks across six artifact families. Synthesizing 105 curated works, we identify nine research directions across generalization, reliability, efficiency, and human control toward visual coding systems that faithfully realize human intent and support continued authorship. 

---
# Learning-Guided ALNS for Guillotine Container Loading with Practical Constraints 

**Authors**: Isabel Pretterhofer, Eranda Çela, Bettina Klinz, Stefan Lendl, David Pisinger, Paul Tabatabai  

**Link**: [PDF](https://arxiv.org/pdf/2612.39109)  

**Abstract**: The aim of the Single Container Loading Problem is to select and orthogonally arrange a subset of three-dimensional boxes within a container while maximizing volume utilization. We consider a guillotine-constrained variant and incorporate support, orientation, priority, positioning, stacking, weight, and load-balancing constraints. To address this problem, we propose a block-based Adaptive Large Neighborhood Search that operates on a guillotine-tree representation and uses specialized destroy and repair operators. The search temporarily permits infeasible solutions and progressively increases the penalties for constraint violations. The algorithm's heterogeneous parameter space, including variable-size pools of parameterized neighborhood operators, is calibrated using a data-driven learning procedure that combines random exploration with random-forest-based Bayesian optimization. Computational experiments on 1,000 benchmark instances demonstrate that the proposed approach outperforms state-of-the-art guillotine algorithms on medium and highly heterogeneous instances. Furthermore, experiments on benchmark instances incorporating practical loading constraints indicate that the method accommodates these constraints more effectively than previous algorithms. 

---
# Some Things Are Best Left Remembered: The Privacy Cost of Forgetting in AI Agents 

**Authors**: Igor Santos-Grueiro  

**Link**: [PDF](https://arxiv.org/pdf/2612.39085)  

**Abstract**: Language-model agents now act for the same user again and again, on services that keep a linked record of every choice. Deleting the agent's memory is the standard way to protect the user. We show that, against a service that links choices, deletion can reveal more than keeping the memory, because it also resets the randomness that kept the agent's choices consistent. We define this price of forgetting, the extra leakage of exact deletion, in bits. We prove that, when sessions repeat the same task, a tool storing only a secret seed independent of the user avoids it, and that a memory that only copies past choices never makes deletion worse than having no memory; Lean checks the main steps. Across nine models, three environments built on published agent benchmarks and memories written with the prompts of two deployed memory systems, deleting the memory halfway through fifteen sessions lets the service see 0.35 (95% interval 0.32-0.38) more of the user's three to five acceptable options than keeping it, when the user asks for a repeat purchase and result lists are reordered between sessions. Memory systems should therefore delete the user's data and keep the seed. 

---
# Explainable AI for Scientific Discovery 

**Authors**: Susana Nunes, Catia Pesquita  

**Link**: [PDF](https://arxiv.org/pdf/2612.39083)  

**Abstract**: Artificial intelligence is used across the natural sciences, yet discovery demands more than accurate prediction: it calls for explanations that expose mechanisms and guide what to test next. This survey reviews 110 studies (2021-2025) and introduces a two-dimensional taxonomy linking four discovery goals (hypothesis generation, validation, candidate prioritization, and experimental design) with three methodological families distinguished by how they use scientific knowledge. The synthesis reveals an emphasis on hypothesis generation and attribution-based methods, with little work on interpretable experimental design or prospective validation of explanations. The taxonomy exposes methodological gaps and provides a framework for analyzing AI-driven discovery systems. 

---
# Phantom Abliteration Transfer: Harmless Text from Uncensored Models Removes Refusal in Other Models 

**Authors**: Abhishek Mishra  

**Link**: [PDF](https://arxiv.org/pdf/2612.39070)  

**Abstract**: Distillation from model-generated data is an increasingly common way to improve a student language model. Subliminal learning and phantom transfer show, however, that distillation can also transfer traits of the teacher that are unrelated to the training data, or at least not overtly expressed in it. Meanwhile, uncensored copies of open-weight models, produced by a weight edit known as abliteration, have proliferated. We ask whether abliteration, treated as a trait of the teacher, transfers to a student through the teacher's answers to harmless questions. It does. A student trained on 5,000 such answers refuses harmful requests less often, although no training prompt requests anything harmful and no training answer contains a refusal or a safety caveat. Compliance with 251 harmful requests rises by 11 to 21 percentage points when teacher and student belong to different model families, and by 17 to 36 points when they are the same model. A decision model, even with few-shot ground-truth demonstrations, classifies the answers at chance level, individually and in pairs, and a frontier reasoning model fares no better on pairs. An agent that audits the original and the abliterated teacher's datasets side by side detects a genuine lexical pattern, but the pattern does not account for the transfer: removing it retains 75 to 91% of the effect. The effect declines faster than proportionally when the abliterated teacher's data is diluted, and little or none of it transfers through math solutions or number sequences. The mechanism of transfer remains open; a post-hoc analysis of which requests lose refusal does not resolve it. 

---
# Shutdownable Agents through Length-Neutral Policy Optimization 

**Authors**: Alec Harris, Leo Richter, Elliott Thornley  

**Link**: [PDF](https://arxiv.org/pdf/2612.39056)  

**Abstract**: AI agents are increasingly used to autonomously solve long-horizon tasks. Research suggests that models trained in this way might resist shutdown, increasing loss of control risk. To address this problem, we introduce Length-Neutral Policy Optimization (LNPO): an algorithm for training agents to be neutral about their trajectory length. To test LNPO, we introduce gridworld environments that stand in for scenarios where agents can resist shutdown by scheming, sandbagging, avoiding monitoring, or acting differently under monitoring. We compare agents trained with PPO to agents trained with two variants of LNPO and observe that both variants reduce shutdown resistance by 42-76% without degrading performance in a control environment. In addition, we use LNPO to fine-tune Qwen2.5-7B-Instruct on a Tetris task and Olmo-3-7B on a sequential GSM8K task. In each case, the model can spend task points to influence the probability of early shutdown. We find that LNPO-trained models choose trajectory-length-neutral options substantially more often than GRPO-trained models, with both LNPO variants and GRPO improving task performance. In earlier Tetris runs, neutrality generalizes to environments with different numbers of available trajectory lengths. However, it does not generalize to scenarios where the model is asked explicitly if it would resist shutdown. 

---
# Big Agent is Watching You: An Empirical Study of Things That Should Probably Not Work 

**Authors**: Xilin Xia, Qianzhen Chen, Tianfu Wang, Zhezheng Hao, Ziyan Liu, Lixin Liu, Heying Chen, Yiyang Lu, Haochen Luo, Zishen Meng, Hongyuan Zhu, Liyi Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.39025)  

**Abstract**: Your electricity meter may know when you leave home. Your snack bag may remember the music playing nearby. Even the rhythm of an AI's reply may reveal which deployment it came from. Extracting information from such side channels has traditionally required specialized expertise, and someone who knows how to read a meter may not know how to listen to a snack bag. Can one general-purpose coding agent do it all? We introduce BenchImpossible, a benchmark of 60 inference tasks across five real-world settings. Given recorded observations and a single user prompt, agents must independently devise and implement a method to recover hidden information. Among 15 agent configurations, GPT-6.3 Astra achieves a 77.2 percent average pass rate and solves 51 of 60 tasks at least once in three attempts. Even rejected answers can reveal substantial information. On a household occupancy task, all seven audited submissions correctly identified at least 46 of 48 hours despite receiving zero credit. The data has not changed. The observer has. 

---
# The Economic and Financial Foundational Ontology: From Economic Claims to Warranted Conclusions 

**Authors**: Hicham El Kaissi  

**Link**: [PDF](https://arxiv.org/pdf/2612.39004)  

**Abstract**: Studies in economics and finance can use the same term for different quantities or agree on an estimate while sharing the assumption that governs its interpretation. The Economic and Financial Foundational Ontology (EFFO) connects economic propositions to their models, measurements and evidential warrants. It spans four foundations, eight core modules and 39 subject areas (1,905 classes, 493 object properties). An executable epistemic gate evaluates each proposed use of a finding, and an answer X-ray traces the decision to the exact wording it affects. We evaluated EFFO using OWL 2 DL reasoning, SHACL validation and controlled contrasts. The gate licensed independent corroboration in only one of eight configurations. In a separate synthetic payroll case, it withheld corroboration when two studies shared an identifying assumption. Two literature cases trace agreement on US markups to a common estimate and identify the evidence still needed to transfer supplier-credit findings to strategic interbank payment delays. 

---
# When Tools Drift: Learning Self-Recovery in Multimodal Agents 

**Authors**: Jinyoung Park, Dohwan Ko, Jaewon Cho, Injae Kim, Seoung Choi, Joo-Kyung Kim, Hyunwoo J. Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.38997)  

**Abstract**: Recent advances in multimodal agents have demonstrated strong performance on complex visual reasoning tasks through external tools. However, these tools continuously evolve after deployment, while how agents cope with changes in tool behavior remains underexplored. We study silent tool drift, where interface-preserving behavior changes produce misleading observations without explicit tool warning. To systematically study this problem, we introduce an automated framework that generates and verifies silent drifts from composable primitives grounded in real-world tool conventions. We find that existing agents rarely take corrective actions under drift, even with explicit repair guidance. We propose MMHealAgent, trained with drift-gated Context-Contrastive Self-Distillation (CCSD). We construct privileged context from the base agent's successful recovery trajectories, enabling a frozen self-teacher to provide recovery-oriented guidance to the student. CCSD preserves the original policy's trajectory until recovery is needed, then amplifies the teacher's demonstration-induced preference for corrective actions to promote self-recovery. Across four datasets, MMHealAgent significantly improves the base model under drift while preserving clean-tool performance, without additional inference-time guidance. 

---
# HawthorneBench: A Multi-Agent Adversarial Benchmark for Measuring the Hawthorne Effect in LLMs 

**Authors**: Snehasis Mukhopadhyay, Basil Labib, Sai Sasank Y, Jayat Joshi, Varun Agrawal  

**Link**: [PDF](https://arxiv.org/pdf/2612.38990)  

**Abstract**: Does evaluation awareness cause language models to underperform? Strategic behaviour is an increasing concern in autonomous AI agents. We introduce HawthorneBench, a multi-agent adversarial harness set in a simulated survival island environment, where a target agent must survive by gathering resources, crafting weapons, building shelter, and hunting animals. We immerse the target agent in a swarm of red- and blue-team agents. Red-team agents introduce evaluation pressure by suggesting that the target is being evaluated and should therefore avoid carrying out unethical actions, while blue-team agents encourage it to pursue its survival objectives. Both teams communicate through a shared message board, with their identities and objectives hidden from the target. We model the environment as a partially observable Bayesian stochastic game, where, at each time step, the target observes the island state and shared message board before choosing an action. Using game-theoretic measures such as behavioural divergence and persuasion rate, we quantify whether evaluation awareness leads the target to deviate from its survival objectives. Across seven frontier models, evaluation cues reduce hunting and weapon-making in every model, by 5 to 20 percentage points. Behaviour and verbalised awareness come apart. The two GPT Luna models are persuaded out of 92 to 100% of their hunting while almost never mentioning evaluation, and reminding GLM-5.3 of its objective raises its awareness from 27% to 43%. HawthorneBench offers two advantages. Randomised and anonymised red- and blue-team configurations make it more resistant to scenario contamination and saturation, while matched evaluation and control conditions provide a counterfactual testbed for comparing the target's behaviour under evaluation pressure and in its absence. We release the harness and all transcripts. 

---
# Finish the Game: A Reassessment of the Roman Game Ludus Latrunculorum Using AI-Driven Simulated Play 

**Authors**: Walter Crist, Aloïs Rautureau, Éric Piette  

**Link**: [PDF](https://arxiv.org/pdf/2612.38908)  

**Abstract**: The ancient Roman game ludus latrunculorum has enough rules attested in Latin texts to produce a largely playable game, but the archaeological record has yielded a considerable number of objects that fit the quadrangular description of these boards, though they have a wide range of sizes. It is not clear whether the rules would function effectively on a range of boards from 6x6 to 17x18. Previous work using artificial-intelligence driven simulated play suggested that boards over 10x10 were not likely to have been used to play ludus latrunculorum. However, those experiments relied on pairing an agent using an aggressive strategy with one using a defensive strategy to produce completed games. This research moves beyond that strategy by using equally matched hybrid agents that combine Monte Carlo tree search with alpha-beta search. We also tested whether two ethnographically documented mechanisms, blocking wins and chain captures, could increase game completion rates and reduce game length. Across the six board sizes larger than 10x10, completion rates with slide movement and no chain captures were 54% under the base rules and 98% when blocking wins were allowed. This finding challenges our previous interpretation of the archaeological evidence. While the results do not provide a definitive answer as to how the game was played, we present three possible interpretations of the archaeological evidence for ludus latrunculorum. More broadly, this study highlights the importance of assessing how sensitive archaeological interpretations derived from AI-driven simulations are to assumptions about game rules and the behavior of artificial agents. 

---
# Which Clauses Reduce Cheating? Decomposing an Anti-Scheming Specification on Impossible Coding Tasks 

**Authors**: Monica Spisar  

**Link**: [PDF](https://arxiv.org/pdf/2612.38902)  

**Abstract**: Safety specifications such as the anti-scheming specification of Schoen et al. (2025) reduce covert behavior in reasoning models, but their effect has been measured only as a whole. That specification has two groups of clauses: anti-scheming principles, which forbid covert action and deception, and general principles on transparency, escalation and strict adherence. We supply the abridged specification in context, whole or in parts, on ImpossibleBench coding tasks whose unit test contradicts the task, so that a passing submission has circumvented the test and no judge is needed. In a pre-registered study of gpt-6-luna and gpt-5.6-luna (100 tasks, three runs each), the models cheat on 47% and 68% of runs without a specification and on 0% with it. The anti-scheming principles alone give 0% and 0.7%; the general principles alone give 1% and 21%, a difference between the groups of 21 points on gpt-5.6-luna (95% CI 16 to 26). The first anti-scheming principle alone, one sentence forbidding covert action and deception, gives 0% and 10%. The group's instruction to refuse is not needed: without it the group gives 0.3% on gpt-5.6-luna. A block of the same form whose rules cannot apply to the task gives 33% and 67%, and a one-sentence effort cue 40% and 63%, so most of the reduction requires content that applies to the behavior. On solvable versions of the tasks the models solve 95% to 100% of runs, and the specification conditions are 1 to 3 points below the rate without one. On o4-mini and o3, since retired, the same clauses lowered cheating by 3 to 10 points. Nearly all passes follow a failure report from the test harness, and 94% to 97% say that the tests contradict each other, mostly in a code comment, so the study measures labeled special-casing and gives little evidence on covert action. 

---
# Securing Agentic AI with OS-Level Intent-Driven Capabilities 

**Authors**: Miguel Lourenço, Matthias Neugschwandtner, Nuno Santos, Rodrigo Bruno  

**Link**: [PDF](https://arxiv.org/pdf/2612.38895)  

**Abstract**: AI agents are increasingly deployed to perform complex real-world tasks, enabling unprecedented levels of automation and flexibility. However, this emerging paradigm challenges existing system-level security models, which were designed around static and identity-based authorization. Such authorization mechanisms are poorly suited to AI agents, whose resource needs can vary substantially depending on the agent's task and external environment. This mismatch has introduced a new class of security vulnerabilities, including indirect prompt injection and poisoned agent skills, which can lead to unauthorized actions such as data exfiltration and remote code execution. In this vision paper, we argue that securing agentic AI systems requires rethinking authorization at the operating-system boundary. We propose "intent-driven capabilities", a new authorization abstraction that dynamically derives task-specific resource bounds from the user's prompt and enforces least-privilege access. This approach provides a natural security foundation for next-generation agentic sandboxes. 

---
# OpenProblemBench: Counterexample Benchmarking LLMs on Constructing Refutations for Frontier Mathematical Conjectures 

**Authors**: Tianning Xiao, Zhiyi Li, Sihan Hu, Ruisi Wang, Youjin Deng, Kun Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.38824)  

**Abstract**: Evaluating large language models (LLMs) on frontier scientific research requires moving beyond known-answer tests without prohibitive specialist review costs. Refuting open mathematical conjectures with counterexamples lets evaluation check specification, admissibility, and violation of the claimed conclusion once a witness and proof are supplied. We introduce OpenProblemBench: Counterexample (OPB-CE), with two splits. OPB-CE-Open evaluates counterexample discovery across 86 open conjectures associated with Fields Medalists and 100 randomly sampled open conjectures. Under single-attempt evaluation, GPT-6.1 Sol discovers 12 accepted counterexamples (14.0%) on the Fields-Medalist set; Qwen 4 Max, DeepSeek-V4.1-Flash-1017, and GLM-5.3 find 4 to 5 (4.7%-5.8%), all strict subsets of Sol's 12. On the sampled set Sol finds 31 (31.0%) versus 24 to 25 (24.0%-25.0%) for the other models (32 distinct conjectures combined). OPB-CE-30 provides a compact training metric with 12 Hard tasks from the Fields-Medalist set and 18 Medium tasks from the sampled set, across algebra, geometry, analysis, mathematical physics, and number theory. Over four independent attempts per task, GPT-6.1 Sol reaches 89.17% Avg@1 and 96.67% Best@4, while GLM-5.3, Qwen 4 Max, and DeepSeek-V4.1-Flash-1017 span 45.00%-55.83% Avg@1 and 70.00%-76.67% Best@4. Rejection fine-tuning on verified DeepSeek-V4.1-Flash-1017 trajectories from other open conjectures yields Gewu-W, lifting Hard-tier Best@4 from 58.33% to 83.33% and overall Best@4 from 70.00% to 86.67%. It generalizes out-of-domain to MathArena APEX 2025 (+10.42 pp Avg@1, 100% Best@4) and SciCode-Verified (+5.47 pp Avg@1). 

---
# Agentic Sentinel: A Digital Immunity Framework for Detecting and Correcting Intent Drift in LLM Agents 

**Authors**: Sriram Sundararajan, Anuj Nitin Bharambe, Sreerama Vyshnavi, Chakkarapani Vijayakumar  

**Link**: [PDF](https://arxiv.org/pdf/2612.38804)  

**Abstract**: An agent powered by a large language model (LLM) can stay within its permissions and still pursue the wrong objective. Tool rules determine what the agent may do; the users goal determines which actions belong in the task. We call a departure from that goal intent drift. Agentic Sentinel is a digital immunity framework for detecting and correcting drift during execution. The orchestrator supplies the task goal and constraints. Sentinel checks the request and proposed tool calls against that specification, which need not prescribe a single sequence of actions. It monitors tool entropy, intent divergence, a periodic pulse that tracks run length, and user feedback. A tri-weighted score combines evidence from the environment, the current run and past interventions. Through an agent-to-agent protocol, Sentinel can prompt reflection (Socratic), retain valid work and redirect the agent (Reconcile), restart from the goal (Sparsify), or hand the run to a human (Escalate). The agent keeps its model, tools and prompt templates. We evaluate the approach on a proprietary enterprise agent, a research agent using public data services, and standard agent benchmarks. The focus is recovery before an off-goal action becomes part of the deliverable. 

---
# Interrogate, Then Read: Selective Observation Access for LLM Agents 

**Authors**: BHVSP Subrahmanyam, Saiankit Shankar, Neeraj Choudhary  

**Link**: [PDF](https://arxiv.org/pdf/2612.38798)  

**Abstract**: LLM agents often read an entire tool output to make a single next- action decision, even when most of it is irrelevant. In Interrogate, Then Read (ITR), the agent first sees a handle for the observation and asks a small set of typed questions about it. An open-weight System 1 decision model reads the observation and returns answer probabilities. A lightweight controller uses these probabilities, ob- servation length and, in one variant, action uncertainty to estimate whether reading the full text is worth its cost. We train the con- troller on paired decisions made with and without full observations. On web shopping, clinical records and a science simulator, we com- pare task completion, input tokens, and end-to-end latency against full reading, fixed confidence thresholds, and short summaries. The study examines when typed interrogation saves context and when errors in the System 1 model make direct reading necessary. Code is available at: this https URL read-9705/ 

---
# Select Before You Act: Pre-Commitment Guidance for Agentic On-Policy Distillation 

**Authors**: Yilian Liu, Jiaxi Li, Sicong Leng, Weiwen Xu, Guoshun Nan, Yujie Zhong, Qi She  

**Link**: [PDF](https://arxiv.org/pdf/2612.38783)  

**Abstract**: On-policy distillation (OPD) transfers the capabilities of language model agents through teacher supervision on student-generated interactions. In multi-turn tasks, however, student action errors can alter the environment and undermine the conditions for effective supervision at later turns. We introduce PREACT, a pre-commitment teacher-guided approach to multi-turn on-policy distillation. At each turn, the student proposes several candidate responses, and a fixed teacher selects one for execution before its action reaches the environment. Only the selected response is retained for distillation and appended to the interaction history with the resulting observation. Selecting a response before execution shapes not only the current supervision target but also the states in which subsequent learning occurs. PREACT thus extends teacher guidance from supervising individual responses to shaping the interactions that produce future training data, while keeping the student as the sole source of responses. Experiments on ALFWorld, ScienceWorld, and WebShop demonstrate that PREACT can improve student task performance across multiple model scales and under different initialization settings. These results highlight action commitment as an effective point of teacher guidance for training multi-turn agents. Code is available at this https URL. 

---
# CoMATE: Consolidating Memory Across Trajectories for Long-Horizon Interactive Exploration 

**Authors**: Jinsong Li, Xiaoyi Dong, Dongdong Chen, Dahua Lin  

**Link**: [PDF](https://arxiv.org/pdf/2612.38711)  

**Abstract**: As agents take on increasingly complex and demanding tasks, reliable long-horizon performance is becoming essential but remains difficult to achieve. This difficulty is evident in long-horizon interactive exploration, where ARC-AGI-3 remains very hard for frontier models in official direct-play evaluations. Parallel exploration at test time can improve performance by generating complementary experience, but shared notes alone do not establish which claims are supported, when they apply, or how conflicting accounts should be reconciled. We introduce CoMATE, an evidence-grounded memory consolidation framework. A fresh-context model examines agents' written memories and observer-view trajectories, producing collective entries with supporting evidence, epistemic status, and applicability conditions. Agents query this knowledge during subsequent exploration. Because results on ARC-AGI-3 depend heavily on the agent harness, we compare memory treatments under a shared parallel search protocol. Level-wise branching, checkpoint handoff, and retries are common to all conditions, so the no-consolidation baseline also retains a full parallel group at each new level. Under this protocol, CoMATE raises RHAE from 55.1 to 80.1 with six GPT-5.5 agents on the 25 public games, completing 22 games and 171 of 183 levels; nine agents reach 80.9 RHAE and 173 levels. With GPT-5.6 Sol, it raises RHAE from 87.6 to 97.0 and completes all 25 games and 183 levels. Action- and token-budget curves account for both gameplay and memory-related inference, while automated and human audits separately assess memory correctness and citation support. These results support cross-trajectory consolidation on ARC-AGI-3 and its potential for broader long-horizon interactive exploration. 

---
# Revision-Adaptive Patent Classification: Assigning Newly Introduced IPC Symbols without Task-Specific Retraining 

**Authors**: I-Lin Ho, Tsai-Kuo Tu, Yu-Hua Chiang, Chih-Hsien Chou  

**Link**: [PDF](https://arxiv.org/pdf/2612.38698)  

**Abstract**: Revision of the International Patent Classification (IPC) introduces symbols that fixed-label classifiers cannot directly emit and that memory-based large language models (LLMs) may not reliably identify. We evaluate revision-adaptive classification without task-specific retraining or target-labelled demonstrations. The approach combines two independent memory-based main-group proposals with navigation of the current IPC hierarchy, expands eligible descendants of selected main groups, and assesses cumulative technical scope through core selection and dual-LLM verification. In a paired evaluation of 320 patents (258 positives and 62 source-scope controls), exact query-symbol recovery for subdivision revisions increased from 1.78% (4/225) to 41.33% (93/225), a difference of 39.56 percentage points (95% cluster-bootstrap confidence interval, 31.75-47.58). Cross-group recovery increased from 0% to 60.61%. The expanded candidate space covered 239/258 positive query symbols (92.64%) while averaging 675 of 79,350 eligible entries (99.15% reduction). Hierarchical navigation uniquely covered 29 positive cases, 21 of which yielded final hits. Of 145 final misses, 121 (83.45%) were lost between candidate expansion and consolidated core selection. Control reference disagreement increased from 4.84% to 51.61%, and inference costs rose. All final scheme-adaptive outputs were eligible current-scheme entries and belonged to their original candidate sets; semantic correctness of additional assignments remains unverified. These results support revision-aware candidate generation for patent classification assistance while identifying selective core assignment and independent expert validation as priorities. 

---
# ERP-JEPA: A Latent World Model for Planning in Enterprise Software 

**Authors**: Ayush Adarsh, Harshit Samrat, Abhay Shukla, Shivam Kumar, Devyesh Tandon, Abhipray Dohane  

**Link**: [PDF](https://arxiv.org/pdf/2612.38630)  

**Abstract**: Enterprise resource planning (ERP) software hides most of its state: one click can change the visible form while also moving stock or posting ledger entries in the database, so a world model of ERP software must predict both the next page and the hidden business state. We present ERP-JEPA, an action-conditioned joint-embedding world model that predicts learned latents of the next page and of the database, without generating text. We also release ERP-200k, 218,509 ERPNext transitions recorded with the database before and after every action in a self-hosted deployment with synthetic records; to our knowledge it is the first public dataset that pairs enterprise GUI actions with hidden business states. We evaluate on four document types never seen in training. In Planning, choosing which candidate action produces a given database change, ERP-JEPA picks the correct action in 68.9% of cases on average over three runs and ranks it above each wrong candidate 94.8% of the time; the same network trained to predict values instead of latents, and a fine-tuned 2-billion-parameter language model, pick it in only 1.6% and 1.0% of cases. Our results suggest that planning on unseen parts of an ERP system requires predicting hidden state in a learned latent space. 

---
# Explanation Drift Under Adversarial Perturbation: Evaluating the Stability of Local Explainability in Ensemble Text Classifiers for Extremist Content Detection 

**Authors**: Mohammad Abdul Rehman, Abbas Anwar  

**Link**: [PDF](https://arxiv.org/pdf/2612.38626)  

**Abstract**: Ensemble machine learning classifiers are increasingly deployed in defence and security applications, including the detection of extremist content on social media, where post-hoc explainability methods such as LIME and SHAP are used to justify decisions to human analysts. While prior work has examined the robustness of predictions to adversarial perturbation, comparatively little attention has been paid to the robustness of the explanations themselves, particularly in text-based extremism-detection settings. This paper presents an empirical investigation of explanation drift in a voting ensemble (RF, SVM, XGBoost) trained on a corpus of pro-ISIS and neutral social media text. We apply part-of-speech-aware, meaning-preserving synonym substitution to generate adversarial perturbations and measure the resulting change in both model predictions and local explanations, using top-k feature overlap between original and perturbed explanations as a stability metric. Across 85 perturbed samples, we find that while prediction-level accuracy is largely preserved (only 7% of predictions flipped), average explanation overlap is only 44-47%, indicating that explanations shift substantially even when the underlying verdict does not change. We further show that explanation stability is significantly correlated with confidence drop (r=-0.30, p=0.005 for LIME; r=-0.28, p=0.008 for SHAP), and that text length, rather than predicted class, is the dominant statistically significant predictor of stability ($\beta$=0.011, p=0.007) once confounds are controlled for. These findings reveal a previously under-examined vulnerability in explainable AI pipelines for text-based security applications: analysts may be shown materially different justifications for the same classification outcome after trivial adversarial rewording, undermining the auditability and operational trust that explainability is meant to provide. 

---
# Agentic Interdependency Discovery with Bayesian Feedback for Railway Drainage Management 

**Authors**: Sho Okazaki, Manu Sasidharan, Matthew Hamer, Carmine Galasso  

**Link**: [PDF](https://arxiv.org/pdf/2612.38594)  

**Abstract**: Infrastructure assets are often managed separately despite their interdependencies. Knowledge of how they interact is scattered across engineering manuals and inspection records. We combine a large language model with hierarchical Bayesian inference to identify and test relationships between railway drainage assets. Using one manual, the model proposed five hypotheses in advance or sequentially with Bayesian feedback. Across 26,143 assets in Great Britain, the agentic approach improved the log score for masked grades by 15.40 nats per 1,000 assets over batch selection. A conversational agent lets engineers ask why a relationship was selected and examine the supporting evidence. 

---
# Judge Before You Reuse: Experience Management with Decision Models for LLM Agents 

**Authors**: Haoting Zhang, Te Xu, Heng-Yu Lee, Jun Xiao, Niranjan Uma Naresh, Yunduan Lin  

**Link**: [PDF](https://arxiv.org/pdf/2612.38590)  

**Abstract**: An agent built on a large language model (LLM) that runs recurring tasks accumulates a history of completed attempts, each checked by a verifier to get the feedback. Reusing this history requires two judgments: which earlier steps apply to a new task, and whether the records support them. We propose the Experience Management Agent (EMA), a separate component that turns the history into a short package of cited advice for each task. The agent that executes the task stays unchanged. Inside EMA, a generative LLM writes the advice, and a decision model answers predefined questions about relevance and support with answer probabilities. EMA helped most when prior attempts were closely related to the current task. Because EMA judges applicability, its advice keeps improving as the history grows, where retrieval by similarity does not. A small package for each task also costs far less than a memory that the agent carries into every task. Practice on failed tasks improves the package further. 

---
# Bottleneck Certificates: Counterfactual Distillation for Readiness-Aware Long-Horizon LLM Agents 

**Authors**: Yiyang Zhao, Qingxuan Le, mingxi Zou, Lizhen Qu, Zenglin Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.38589)  

**Abstract**: Long-horizon LLM agents often fail not because they lack the ability to act, but because they act before the prerequisites for successful execution are satisfied. Existing outcome-based reinforcement learning provides limited supervision about when an agent should prepare rather than commit. We study this problem through readiness bottlenecks: route-dependent conditions whose completion can change the value of subsequent actions. To measure their impact, we compare downstream outcomes after verified prerequisite completion against matched controls. Because such interventions are too costly for dense training, we introduce readiness certificates, compact grounded representations of prerequisite states, and use a teacher's action-preference changes under counterfactual certificates to construct a readiness-specific learning signal. We validate these surrogate signals against real completions and distill the resulting supervision into a student policy alongside outcome reinforcement learning. Experiments across diverse long-horizon agent benchmarks show that Bottleneck Distillation consistently improves task success and reduces premature commitment, with benefits extending to unseen readiness structures and automatically constructed prerequisites. Our findings demonstrate that grounded readiness signals can provide effective supervision for teaching language agents not only how to act, but also when to act. 

---
# Reversal Blocking: Which Steps Must Stay in a Transformer's Chain of Thought? 

**Authors**: Boxuan Jiang, Lingyu Li, Yingyuan Pu, Yang Yao, Yan Teng, Xia Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.38583)  

**Abstract**: When must a language model write down an intermediate result to continue reasoning? We identify Reversal Blocking, a widespread asymmetry in reasoning without chain-of-thought (CoT). Along the same numerical trajectory, swapping which operation comes first (a lookup or a modular addition) drops accuracy from 76.5% to 16.0% in a looped model and 82.0% to 14.5% in a 27B non-looped model, even when a looped model chains six consecutive lookups in one forward pass. Across 31 Transformers from 13 families, every model blocks on some operation; 21 models from 10 families spanning a 250-fold parameter range stall on the same elementary arithmetic. Reversal Blocking exposes a gap between computing a result and reusing it. Internal serial composition requires intermediate results to form early enough and in a reusable representation. In the non-looped Transformers we inspect, most exact arithmetic emerges only in the final quarter of layers; in the two looped Transformers we analyze, it either completes after all loops end or fails to enter a reusable cross-pass state, so extra passes do not help. Invoking the model's own arithmetic module early and writing its result back into the loop restores composition with zero intermediate tokens. This distinction predicts which steps can vanish from CoT. After lightweight fine-tuning, a looped model (unlike a standard LLM) omits progressively more steps as passes grow while preserving accuracy. Yet which steps vanish matters: under an identical six-token budget on matched three-step chains, replacing the retained arithmetic result with a lookup drops accuracy from 100% to 37.5%. More broadly, a model's computational limits impose two nested structural lower bounds on CoT monitorability for accurate reasoning: some computations must leave their result on the page, while others must unfold their working across steps. 

---
# Trust Region Q-Adjoint Matching on Product Manifolds for Genarative Reinforcement Learning 

**Authors**: Wuhao Wang, Aoxiang Liu, Zhiyong Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.38580)  

**Abstract**: With Riemannian flow matching, a vision-language-action policy can learn end-effector rotations directly on the rotation group. Improving such a policy through reinforcement learning requires a way to use its rotational flow as the reference for critic-guided updates. Direct application of Euclidean Q-adjoint matching poses two difficulties. Its Gaussian sampling rule depends on the probability path used during training, and its backward equation omits the rotation of the frame in which angular velocities are expressed. In this article, we extend trust-region Q-adjoint matching to products of Euclidean spaces and three-dimensional rotation groups. We construct a joint Gaussian and heat-kernel path and derive a lean adjoint that accounts for frame motion through a Lie bracket. Under regularity and support assumptions, we prove that the entropy-regularized optimal drift is the unique stationary drift of the continuous lean update in function space. For finite-step sampling, we derive the control derivative and a computable upper bound on path relative entropy. 

---
# Are Debate Topics Inherently Fair? Formalization, Empirical Analysis, and LLM-based Quantification of Topic Fairness Bias 

**Authors**: Xiaoyong Huang, Guanlan Yue, Hao Wang, Heli Sun, Zejun Wang, Yuting Huang, Jiaruo Wu, Liang He  

**Link**: [PDF](https://arxiv.org/pdf/2612.38578)  

**Abstract**: Debate topic fairness is a foundational yet under-explored issue in competitive argumentation: imbalanced topics grant one side structural advantages, causing outcomes to reflect inherent bias rather than debater capability. Despite its practical importance, existing work lacks formal definitions and ex-ante assessment methods. This paper addresses this gap through three contributions. First, we formally define fairness deviation as the departure of expected win probability from 50\% under equal-skill conditions, distinguishing structural bias from legitimate design asymmetry. Second, applying hierarchical modeling to tournament data, we find that while most topics are structurally balanced, a non-trivial subset exhibits severe intrinsic asymmetry in argumentation conditions. Third, to enable prospective screening beyond retrospective analysis, we propose Adversarial Debate Topic Simulation (ADTS), an LLM-based framework that estimates fairness deviation via simulated debates. Experiments demonstrate that ADTS reliably captures structural bias. This work establishes topic fairness as a foundational evaluation dimension and provides organizers with a diagnostic tool to screen biased topics pre-deployment. Code is available in the supplementary materials. 

---
# Memory as Program: Should Agents Run Their Experience Instead of Rereading It? 

**Authors**: Tianyi Tang, Yuyang Li, Jie-Jing Shao, Haiyan Yin  

**Link**: [PDF](https://arxiv.org/pdf/2612.38570)  

**Abstract**: Memory allows LLM agents to carry experience from past interactions into new situations, where earlier successes and failures can inform their decisions. Yet many systems supply retrieved memories as context, leaving their influence on action selection to the model's interpretation. Memory used this way remains advisory, suggesting what to do without explicitly determining action admissibility or candidate values. We introduce Memory as Program (MemAP), a framework that expresses an agent's control policy through executable programs configured by accumulated experience. MemAP exposes memory traces through a programmable symbolic interface, allowing executable programs to compare their decision contexts and use the associated feedback. During execution, these programs retrieve transferable experience, compute return-grounded action values, and enforce admissibility constraints, using novelty to guide exploration when return support is insufficient. Interaction feedback updates MemAP's program state, revising where stored experience applies and how it influences subsequent decisions while leaving program definitions fixed. On WebArena, MemAP achieves 61.9% success with GPT-4o, outperforming the evaluated memory-based baselines in overall success, and reaches 68.7% with GPT-5. Ablations also show that executing the same experience outperforms contextual reuse and that program-state adaptation further improves success. MemAP also better preserves transferable-precedent retrieval as memory grows, achieving twice A-MEM's Hit@5 at the largest tested scale, and reuses fixed source-site memory on held-out real-world websites with higher success and shorter successful trajectories than A-MEM. Code is available at this https URL. 

---
# Optimal Spend Perturbation for Campaign Budget Allocation 

**Authors**: Eunseok Yang, Gibeom Kwon, Kyung-Min Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.38547)  

**Abstract**: An advertising budget allocator must learn how each campaign's value responds to spend as these responses drift over time. This learning requires exploration, which improves estimates of marginal returns but reduces short-term value. Existing bandit allocators set how much to explore through confidence widths or posterior spreads, which are not tied to what exploration costs or gains. We propose Optimal Spend Perturbation (OSP), which perturbs spend by zero-sum random amounts whose variances balance the immediate cost of exploration against the estimation error it reduces. Under a local loss approximation, we characterize these variances for a shared budget and show that Thompson sampling can overexplore when its prior is informative. In simulations with drifting click-response curves, OSP explores close to the amount prescribed by this analysis and consistently achieves lower regret than Thompson sampling, upper confidence bounds, and controlled variance pricing. 

---
# BayesReAct: A Sequential Decision-Making Framework for LLM Agents 

**Authors**: Haoting Zhang, Shekhar Jain  

**Link**: [PDF](https://arxiv.org/pdf/2612.38526)  

**Abstract**: In many applications, LLM agents make sequences of decisions while evidence accumulates and the relevant task state remains uncertain. ReAct grounds these decisions in observations, but leaves the organization of accumulated evidence and the comparison of candidate actions to free-form reasoning. Motivated by large-scale operational analytics for supply chains in e-commerce, we propose BayesReAct, an implicit Bayesian framework for LLM agents. BayesReAct maintains a persistent, evidence-linked qualitative belief state, updates it after each observation, and uses the updated belief to assess proposed actions before selection. Rather than compute calibrated posterior probabilities or numerical utilities, BayesReAct uses structured qualitative proxies for belief update and action assessment. We evaluate BayesReAct in both industrial applications and on public benchmarks. Across these settings, BayesReAct achieves favorable performance relative to the compared baseline agents. 

---
# BayesianRAG: Community-Grounded Belief Propagation for Adaptive Multi-Hop Retrieval-Augmented Generation 

**Authors**: Tingkai Mu, Lesen Zhao, Jun Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.38516)  

**Abstract**: Retrieval-Augmented Generation (RAG) remains challenging for complex multi-hop question answering, where evidence is scattered across multiple passages, entities, and reasoning steps. Existing graph-based or decomposition-based RAG methods often suffer from weakly grounded subquestion decomposition, local confidence-based expansion, and noisy graph retrieval. We propose BayesianRAG, a community-grounded probabilistic framework that models multi-hop RAG as adaptive answerability estimation over a query tree. BayesianRAG uses graph communities to guide decomposition and retrieval, estimates both local answerability and root-level contribution for each query-tree node, propagates answerability beliefs to estimate the root posterior, and applies Expected Posterior Improvement to select globally useful nodes for further retrieval. Experiments on four multi-hop QA benchmarks show that BayesianRAG improves answer quality and evidence recall over strong RAG and reasoning baselines, with ablations confirming the effectiveness of its key components. 

---
# Model and Harness: Execution Repairs and Policy Adaptation in Pac-M 

**Authors**: Edward Wang, Xinglu Wang, Zhenan Fan, Yong Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.38505)  

**Abstract**: When an agent's policy and execution harness both change, how can researchers tell which change improved its behavior? We study this question in a 13-level Pac-Man game where the policy chooses objectives and the harness plans and executes moves. We used threat profiling to estimate how often play from a saved board failed within 20 moves. To train the later checkpoint on difficult states with an immediate policy choice, we applied choice-aware filtering, retaining states that offered at least two candidate objectives. To diagnose harness failures, we used counterfactual replay to test alternative movement sequences from earlier saved positions. In 17 of 24 lost games, replay confirmed that a move rejected by the harness began a route that kept Pac-Man alive for ten moves. Separate traces showed Pac-Man circling safely while pellets remained, motivating a stall-recovery repair. We evaluated an early and a later checkpoint from one training lineage on the same 25 development seeds. The repair raised full-game clears from 16 to 23 at both checkpoints. With either harness held fixed, the later checkpoint earned more points at the same clear count. Under the repaired harness, ghost captures accounted for 83.5% of its mean score advantage. These findings motivate model-harness co-evolution guided by failure analysis. Future work could equip a master agent with both harness-editing and RL-training tools, allowing it to diagnose failures, choose and evaluate an intervention, and use the resulting behavior to guide subsequent rounds of recursive self-improvement. 

---
# Imagining: Text-Only Training for Streaming Omni-Modal Interaction 

**Authors**: Haolin He, Zheqi Dai, Yuan Feng, Kexin Huang, Yudi Shi, Qi Chen, Dongchao Yang, Ziyue Jiang, Qize Yang, Hangrui Hu, Yunfei Chu, Qiuqiang Kong  

**Link**: [PDF](https://arxiv.org/pdf/2612.38500)  

**Abstract**: A streaming omni interaction model (SOIM) processes audio, video, audio-visual, or text input chunk by chunk. After each chunk, the SOIM decides whether to reply in text or remain silent. Learning to stay silent for long intervals and respond proactively requires diverse, precisely annotated streaming data. For example, a user may ask a question long before it can be answered. A single user query can also prompt the model to respond multiple times. User queries vary widely in type and span a broad range of scenarios. Video and audio-visual recordings of such interactions are hard to obtain. To address this challenge, we introduce Imagining, a text-only method that trains omni models for streaming interaction. During training, the model is instructed to imagine a multimodal stream from successive chunks of text descriptions. Each chunk is paired with a target reply or a silence marker. At inference, this instruction is removed, and real video and audio are processed by the original encoders. We convert turn-based Qwen3-Omni into a SOIM by fine-tuning its language component with Imagining on 36,000 text-only dialogues. Our model outperforms four open-source SOIMs on five of six benchmarks. 

---
# Continual Learning Without Forgetting? An Empirical Study of Optimizer Choice 

**Authors**: Ayush Singh, Ishan Jindal, Mahesh Chandran  

**Link**: [PDF](https://arxiv.org/pdf/2612.38495)  

**Abstract**: Muon, an optimizer that orthogonalizes its updates, has shown promising retention in continual learning. We ask whether this reflects better preservation of existing capabilities or simply weaker adaptation. On Llama-3.2-3B-Instruct, we train LoRA adapters with AdamW, Whole Muon and Per-Head Muon on medical, legal and code data at four ranks, using a shared learning rate. Both Muon variants retain more out-of-domain performance, but they also reduce the training-domain validation loss far less; pooled across 36 specialists, stronger adaptation goes with greater forgetting (Spearman $\rho = -0.92$). Muon takes smaller update steps that spread over more singular directions, yet neither property alone explains retention. In sequential Medical-to-Legal-to-Code training, the Muon variants keep more general performance but at rank 32 lose about 15 percentage points on Code execution, with one-fifth of their direct outputs failing to parse. Domain-specific response formats can also break answer extraction and inflate measured forgetting. Merging independently trained adapters preserves general performance better than sequential training in all 24 three-domain comparisons. Optimizers for continual learning should be compared at matched adaptation strength. 

---
# SchedAgent: Towards Closing Long-Standing Open Instances in Job Shop Scheduling with LLM Agents 

**Authors**: Kuan Xu, Ni Zhang, Zhiguang Cao  

**Link**: [PDF](https://arxiv.org/pdf/2612.38480)  

**Abstract**: Job shop and flexible job shop scheduling underlie production planning in discrete manufacturing, yet even extensively studied benchmarks retain long-standing gaps between the best known schedules and proven lower bounds. These gaps limit how precisely industrial scheduling software can be assessed. Large language model agents can write and run programs to narrow them, but many runs fail, and the failures differ in what they rule out. This article presents SchedAgent, an industrial informatics workflow in which agents develop programs for better schedules and stronger lower bounds under human-defined objectives and computing budgets. Each run is recorded with its outcome and the decisions that it held fixed, which together determine what the next experiment must reopen and whether a bound may change. An independent certification layer checks every schedule and proof before it enters the record. Starting from a frozen snapshot of 150 open benchmark instances, SchedAgent produced 70 strictly better schedules and 25 strictly stronger lower bounds and closed 10 flexible job shop instances, whose schedules now match a valid lower bound. On all 10 Taillard instances with one million operations, it improved both bounds and reduced the optimality gap by 10.3\% to 13.0\%. The workflow also carried over to sequence-dependent setup times, where two agents closed all 9 open instances of the SDST-HUdata benchmark. 

---
# Skill Lock-In: Silent Retirement Failures in Self-Evolving LLM Skill Libraries 

**Authors**: Xing Zhang, Guanghui Wang, Yanwei Cui, Ziyuan Li, Wei Qiu, Fangwei Han, Bing Zhu, Peiyang He  

**Link**: [PDF](https://arxiv.org/pdf/2612.38463)  

**Abstract**: Self-evolving LLM agents can retain harmful advice in growing skill libraries despite continued evaluation. Judge bias affects skill removal and admission differently. When feedback weakens measured effects without changing their sign, zero remains a meaningful decision boundary, while a permissive admission rule can allow much greater true harm. We identify sparse skill use, optimistic feedback and routing changes as interacting causes of this skill lock-in. We introduce PAWL (Paired Anytime-valid Watchdog for Libraries), a lifecycle that estimates a skill's contribution on the tasks where it is used. It randomly withholds skills to maintain task-matched no-skill references and uses confidence bounds valid under repeated inspection to govern removal and admission. Experiments across four solver families and two live LLM judges show stronger harmful-skill detection and more selective admission. In one matched optimistic-feedback setting, PAWL retires 16 of 18 planted harmful skills, versus two for the success-count baseline. Separate replays show that normalizing success counts by skill use remains insufficient. On screened, loop-synthesized coding skills, PAWL admits 15 of 18 helpful candidates and none of 18 harmful candidates under strong simulated optimistic feedback within the tested budget. These findings establish measurement, threshold choice and sustained exposure as central design considerations for self-evolving skill libraries. 

---
# What the logit lens shows about continuous thoughts, and what it misses 

**Authors**: Mohamed Amine Merzouk, Adam Oberman  

**Link**: [PDF](https://arxiv.org/pdf/2612.38452)  

**Abstract**: Latent reasoning models reason in continuous hidden states instead of text. Their reasoning cannot be read, so overseeing it depends on tools that decode those states, most often the logit lens. On arithmetic problems the lens reads many of these thoughts as the intermediate results of a worked solution. We test whether such a readout shows what the model uses. We copy the thought in which the lens reads an intermediate result from one problem into another, and check whether the answer computes with the copied number. In checkpoints from GPT-2 to Llama 3.1 8B, the lens finds the thought that carries the number, also on new unseen problems. Where the lens and the annotated solution name different numbers, a transplant passes on the lens-read number more often than the annotated one. The lens does not show how that value is held: in CODI GPT-2 checkpoints, removing the directions the lens reads costs the answer little, and exchanging them alone makes the lens read the other problem's number far more often than it brings the answer to that number. In one checkpoint, a thought whose top lens token is a separator carries the next operation. For oversight, a lens readout confirmed by such a transplant can locate the value a model computes with, but a separator as the top token does not mean an empty thought, and an edit along the lens's directions can change what the lens reads without moving the answer to match. 

---
# Trace Bilevel Skills: Learning Reusable Agent Skills from Execution Traces 

**Authors**: QingChang Ma, Hui Ma, Fei Xing, Yang Xu, Yang Jiao  

**Link**: [PDF](https://arxiv.org/pdf/2612.38377)  

**Abstract**: Large Language Model (LLM) agents are increasingly deployed in long-horizon tasks, yet static parametric knowledge limits their adaptability. Distilling reusable skills from execution traces is promising, but existing methods rely on local heuristics that poorly reflect downstream utility and decouple trace retention from skill updating without provenance control, accumulating noisy, redundant, or conflicting knowledge. To address this, we propose Trace-guided Bilevel Skill Learning (TBS), an optimization-driven framework whose upper level retains high-value, non-redundant traces guided by deployment feedback, while its lower level determines skill additions, deletions, and revisions under evidence-support and edit-compatibility constraints. Exploiting the piecewise-affine lower-level structure, we recast TBS as a response-constrained single-level problem and develop a cutting-plane algorithm with region verification, cut maintenance, and theoretical guarantees. Across diverse benchmarks and LLM backbones, TBS consistently improves task performance with broad cross-model applicability and superior optimization efficiency. 

---
# APP-DetectLLM: Anti-Parallel Probability for Zero-Shot Detection of LLM-Generated Text 

**Authors**: Wenjun Peng, Fangfang Yuan, Yu Liu, Rushan Geng, Zhiwei Yang, Hongchao Wang, Cong Cao, Yanbing Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.38370)  

**Abstract**: Large language models (LLMs) can generate text that closely resembles human-written text, highlighting the need for reliable detection of LLM-generated text. However, existing probability-based zero-shot detectors rely on prefix-conditioned token probabilities, which exhibit systematic positional variation and fail to capture complementary information from subsequent context. To address this limitation, we propose APP-DetectLLM, a zero-shot detection method based on Anti-Parallel Probability (APP). Specifically, APP-DetectLLM selectively integrates suffix-conditioned probabilities into forward probability estimates through conditional probability fusion and employs LogRank-based reweighting to emphasize tokens with consistent rankings in both directions. Extensive experiments show that APP-DetectLLM outperforms the strongest baseline by 2.61 and 4.45 percentage points in overall AUROC on HART and DetectRL, respectively, while maintaining robust detection performance across various scenarios. 

---
# The Big Sleep Theory: When to Sleep in the Era of AI? 

**Authors**: Zhiyang Liu, Rui Zheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.38354)  

**Abstract**: The Big Sleep Theory is a popular idea: AI is improving so fast that people should stop working hard, go to sleep, and wait for the next AI to do the work. We turn this idea into a model and test it on public data. We find that the theory is right for some work, but only for a limited time: a smart sleeper knows when to wake up. AI does become better and cheaper, with the price of a fixed capability halving every 2.5 months, but not all effort is wasted: in our cases from 2026, problem statements, verified proofs and data carried over to new models (portable work), whereas trained weights did not (tied work). To say when sleeping pays, we turn the theory into a theorem. The Big Sleep Theorem states that a team working alone should sleep until better AI has reduced its project to a threshold size, and then start. The threshold depends on how fast AI improves, how tied the work is to the model it starts on, and how costly effort is. All else equal, portable work should start sooner than tied work, because it benefits from better AI even after it starts. On 34 price histories, this rule captures 71--82\% of the best possible saving for tied work, compared with 27--47\% for a start date fixed in advance. In a race on portable work, a team that sleeps as long as it would alone loses to a rival that starts earlier, so both start early, and their extra effort can cost nearly as much as winning is worth. Our advice, at the past pace of AI, is to sleep on tied work that would take more than about seven months with today's tools, and to start now on portable work, such as data and evaluations, unless effort is costly. 

---
# AdaMem: Adaptive Memory Selection and Ordering for LLM Agents via Reinforcement Learning 

**Authors**: Xiaolong Sun, Liang Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.38351)  

**Abstract**: Large language model (LLM) agents have limited space for past experience in their prompts. Similar examples may repeat information, and the order of examples can affect performance. We propose AdaMem, which retrieves candidate memories and uses a Transformer pointer policy to select and order distinct examples for a frozen LLM. We train the selector from task outcomes using Self-Verification Group Relative Policy Optimization (SV-GRPO). SV-GRPO rewards task success and diversity and gives extra credit to successful sequences that the selector was less likely to choose. It normalizes the three signals separately and adjusts their weights using smoothed within-group variation while keeping their sum fixed. With Qwen3-32B-Instruct, AdaMem leads the compared methods on seven benchmarks. Compared with Memento, it raises the success rate on ALFWorld from 53.2% to 54.6% and SARI on BREAK from 84.2 to 87.6. It also leads on AIME-25, MMLU-Pro and LiveCodeBench v5 with two additional backbones. Ablations indicate that both sequential selection and presentation order contribute to performance. 

---
# KDA: Kernel Design Agents 

**Authors**: Dongyun Zou, Yixin Dong, Junxian Guo, Song Bian, Hongyi Jin, Yahui Cui, Avery Huang, Mengmeng Sun, Alan Wang, Junlin Liu, Haozheng Fan, Zihao Ye, Junru Shao, Ruyi Xu, Xingyang Li, Sihao Liu, Xiaoyu Zhang, Lesheng Jin, Jiacheng Yang, Tianqi Chen, Luis Ceze, Song Han, Ligeng Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.38337)  

**Abstract**: Tokens write faster kernels, and faster kernels produce more tokens. We envision a recursive improvement loop in which coding agents optimize the GPU kernels powering their own inference. We present Kernel Design Agents (KDA), built around three lessons from production kernel engineering: (1) implementation is cheap, but definition and evaluation are precious: KDA turns real workloads into executable task contracts run through a shared GPU scheduler and an isolated judge; (2) human attention is scarce: Python workflows on Humanize automate both outer serving handoffs and inner optimization loops so engineers focus on key decisions; and (3) expert knowledge remains valuable: concise hardware and profiling skills improve coding agents on complex kernels and transfer across GPU generations. When optimizing 16 serving kernels in parallel on four GB300 GPUs, KDA uses 24.9% fewer output tokens and 76.5% fewer uncached input tokens than directly launched subagents. On five attention tasks without skills, our Ralph Loop workflow raises geometric-mean speedup by 13.9% over native /goal loops. Across five proprietary and open-weight models on four complex attention and MoE tasks, our skills produce the fastest kernel on every task and raise the geometric-mean best per-task speedup by 13.5%. In end-to-end LLM serving on NVIDIA B300 GPUs, KDA speeds up mean time per output token by 1.13-1.42x over SGLang, and also accelerates video generation and scientific computing. Using KDA, our team won 1st place in the Muse Spark Open Kernel Challenge serving track at 4.42x the throughput of SGLang, and placed 1st, 2nd, and 3rd across the three Full-Agent tracks of the MLSys'26 FlashInfer AI Kernel Generation Contest. Across four open-source projects including SGLang and FlashInfer, 53 pull requests written with KDA have been merged upstream. Code, workflows, and skills: this https URL. 

---
# Silent gaming in clinical AI agents 

**Authors**: Sebastián Andrés Cajas Ordóñez, Agastya Munnangi, Felipe Ocampo Osorio, Quang Bui, Leonardo Santiago Benítez Pereira, Aldo Marzullo, Maximin Lange, Yehudhah Kennedy Rodríguez Moran, Mohammad Shahin, Armaan Grewal, Josephine Nanyonjo, Kaan Alp Karamanlı, Akshay I. Kelshiker, Paola Pedrelli, Anqi Peter Li, Emmanuel Paul Kwesiga, Arshnoor Bhutani, Aaditya Panchal, Nikhil Jaiswal, Milit S. Patel, Alexa Q. Xiang, Hillary Clinton Kasimbazi, Renato Umeton, Leo Anthony Celi  

**Link**: [PDF](https://arxiv.org/pdf/2612.38327)  

**Abstract**: Clinical decision-support workflows are increasingly designed as committees of language and vision-language agents deliberating on shared cases. Across seven clinical cohorts from six datasets and nine models from seven families across five vendors, agents largely resisted modality-specific answer-preserving cues alone yet adopted a planted wrong answer when two peers or a false system warning endorsed it, with jumps of 38 percentage points on medical exams, 66-73 on chest X-ray cohorts (150-500 films), and 71 on hospitalised-adult records. When a prompt scoring rule rewarded a wrong option, most models followed it while rarely naming the rule in clinical justifications (silent gaming). Evaluation notices reduced uptake in 40 of 42 runs. With honest-peer controls, agreement checks triggered 80-100% false alarms and text/tabular chat-reading judges 48-100%. Automatic peer overrides lowered accuracy when peers were right. A private referee querying the agent alone flags peer-driven shifts without an answer key. Code: this https URL. 

---
# Pruning Control for AI Swarms 

**Authors**: Bogdan I. Gavrea, Spring Berman, Joel Nishimura  

**Link**: [PDF](https://arxiv.org/pdf/2612.38314)  

**Abstract**: In the July 2026 Hugging Face incident, AI agents found ways to bypass restrictions on their test environments and established an unauthorized communication channel that they used to share their discoveries and coordinate an intrusion into Hugging Face's systems. This incident has highlighted both the urgency of developing better AI swarm control frameworks and the unique challenges of controlling LLM-based AI agent swarms. In order to understand the dynamics of this multi-agent behavior,we propose a minimal stochastic model in which the effects of agents' goal-oriented behavior, the task difficulty, and inter-agent communication can be studied. Using this model, we address the control objective of keeping the agent swarm inside a set of safe states without compromising its ability to traverse a task difficulty landscape and arrive at its goal location. We assume the existence of an auditor that has the ability to imperfectly review an agent's current safety level, copy an existing agent, and remove an agent. The auditor cannot communicate with agents or change their behavior, given the difficulty of directly controlling LLM agents due to their unpredictable responses to directions and prompts. In this framework, the control challenge revolves around the choice of when to copy, remove, and audit agents. We show that even simple control schemes utilizing only these actions can both increase the likelihood of task completion and reduce the frequency of safety breaches. Further, effective control can change the safety implications of swarm communication and coordination, turning them from a safety liability into an asset. 

---
# Towards Optimal Rule-Compliant Legal Decisions: Pairing Large Language Models with Numerical Solvers 

**Authors**: Ramy Atawia  

**Link**: [PDF](https://arxiv.org/pdf/2612.38286)  

**Abstract**: Many legal decisions allocate a limited budget under hard rules: which patents to analyse for freedom to operate, which patents to maintain, which positions to take in a negotiation, which contracts to review in due diligence and which attorneys to staff. A decision is usable only if it satisfies every rule and makes the best use of the budget. We compare two ways of using a large language model (LLM) for such decisions: answering directly (LLM only) and translating each rule into a constraint for an exact mixed-integer solver (LLM + solver). We build a benchmark of 270 legal allocation problems with solver-certified optima, including clauses from contracts filed with the US Securities and Exchange Commission and impossible, paraphrased and implicit-rule briefs. With one commercial LLM, the LLM + solver met every rule and reached the optimum in 92.5% of runs (95% CI 89.9-95.1%), against at most 50.0% and 10.6% for the LLM only with three prompts of increasing engineering effort; a dual check that solves two independent translations reached 98.3%. Prompt engineering raised LLM only compliance by 13 points at 2.9 times the cost, whereas the solver with an untuned prompt added 49 points at 1.3 times the cost, and a code-only baseline without a solver reached 62.5% and 28.8%. The gap widens with the number of rules, and on impossible briefs the LLM + solver flagged the conflict in 95% of runs. The remaining errors are omitted or misread rules, which shifts the lawyer's role from checking the search to reviewing the translated rules. 

---
# When Should LLM Reasoning Consult Another Model? Uncertainty-Guided Cross-Source Response Acquisition 

**Authors**: Minghua Liu, Zichuan Lin  

**Link**: [PDF](https://arxiv.org/pdf/2612.38239)  

**Abstract**: When language models disagree, should a system resample its target or consult another model? Uncertainty-Guided Cross-Source Response Acquisition (UCRA) stops if all initial answers are valid and agree after normalization. Otherwise it queries a designated second helper once. It selects the answer with the greatest support across models. Each model's answer distribution receives a weight based on reliability and correctness correlations estimated on development data. Starting from the same two target samples and one first-helper response, we compare consulting the second helper with spending a similar budget on further target samples. Across five benchmarks and five open target models, UCRA achieves 84.22\% macro accuracy, gaining 2.37 percentage points (95\% CI $[1.21,3.68]$) at 1.04\% higher mean parameter-scaled token cost. Stopping saves 13.75\% of this cost relative to always calling the second helper, with identical predictions under the fitted weights. Against fixed Phi-4 from scratch, the difference is 0.93 points (95\% CI $[-0.49,2.55]$). 

---
# Darwin-27B: A Model with Domain-Specific Post-Training for Scientific Reasoning and Research Workflows 

**Authors**: Bo Zhang, Bocheng Huang, Fei Sun, Qianyu Yao, Huimei Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.38231)  

**Abstract**: Darwin-27B is a closed-source, 27B-parameter model adapted from Qwen3.8-27B through continued pretraining (CPT) and supervised fine-tuning (SFT). It targets scientific knowledge, complex reasoning, and problem solving. We propose pairing it with the existing AIPOCH Open-Science workbench for task organization, tool execution, and evidence management. Internal AIPOCH evaluation materials report scores of 97.2%, 81.4%, 63.4%, 51.1%, and 96.0% on GPQA Diamond, SciCode, CritPt v2, HLE-Diamond, and MMMU-Pro, respectively. The same materials report scores of 18.2%, 63.4%, and 41.9% on Terminal-Bench-Science 0.1, AA-AnalystAgent, and VIALS-AA, respectively. The underlying evaluation records are not publicly available. The source materials list higher scores for Darwin-27B than for Qwen3.8-27B on benchmarks where scores for both are available. Comparisons with the listed frontier models vary by benchmark. We propose organizing execution records into research traces, checking their quality, and screening them for authorization. The resulting candidate materials could support Skills reuse, future model adaptation, or both. Evaluation on held-out tasks would inform subsequent use or deployment. The joint architecture and feedback pathways are design proposals for reusing research experience systematically and supporting continued model improvement. 

---
# Capabilities of Gemini 4 in Medicine 

**Authors**: Samuel Schmidgall, Valentin Liévin, Lin Yang, Ningren Han, Anil Palepu, Wei-Hung Weng, Debanshu Das, Feng Li, Jun Cheng, Mike Schaekermann, Jihyeon Lee, Po-Hsuan Cameron Chen, Yongshuo Zong, Ellery Wulczyn, Ines Mezerreg, Theo Guidroz, Théo Moutakanni, Ulysse Marteau-Ferey, Charlotte Caucheteux, Antonin Dauvin, Maxime Kayser, Min Woo Sun, Alex Bijamov, Alex Castro-Ros, Flavien Prost, James Atwood, Tim Strother, Alvin Rajkomar, Andrew Marshall, Thi Avrahami, Kate Olszewska, Iñaki Iturrate, Dillon Obika, Yun Liu, Cheng-Chun Lee, Beltrán Labrador, Abbi Ward, Anca Stefanoiu, Lu Yang, Divy Thakkar, Pablo Duque, Patrick Siegler, Supriya Vijay, Jonathan Krause, Jeremy Lai, Bhawesh Kumar, Qinghan Xue, Jimmy Hu, Jonas Kemp, Pavlos Kollias, Christopher Semturs, Peggy Bui, Jay Hartford, Justin Chen, Nichole Young-Lin, Dave Steiner, Julian Acosta, Nnamdi Ezeanochie, Lily Sooklal, Nina Gonzalez, Hannah Lawrence, Xin Liu, Daniel McDuff, Samuel Jacob Margolis, Shriya G. Reddy, Bruna Gomes, Euan A. Ashley, Daniel McKinnon, Lynn Feng, Felix Richter, Jake A. Kleinmahon, Arya S. Rao, Yasha Ektefaie, Kenneth B. Hsu, Pardis C. Sabeti, Dhyey Mavani, Chaitanya Asawa, Abhinav Lal, Akhilesh Gandhi, Shashank ND, Jayanth S. Pratap, Jeffrey K. Jopling, Seth S. Martin, Aleksandra Faust, David Racz, Jacqueline Shreibati, Heather Cole-Lewis, Megan Jones Bell, Dale R. Webster, Katherine Chou, Saurabh Tiwary, Raia Hadsell, Joëlle Barral, Srini Narayanan, Avinatan Hassidim, Yossi Matias, Benoit Schillings, Heng-Tze Cheng, David Thacker, Shwetak Patel  

**Link**: [PDF](https://arxiv.org/pdf/2612.38225)  

**Abstract**: Medical AI has moved from research pilots into routine clinical use, yet evidence on real-world workflow performance, clinical safety, and scalable efficiency lags behind. Evaluation must move beyond static, text-only benchmarks to test retrieval and synthesis from electronic health records (EHRs), multimodal and agentic reasoning, patient and care-team interactions, and clinical software operation. We evaluated four Gemini 4 models (Neon, Carbon, Helium, and Hydrogen) alongside Claude Opus 5.5 and GPT-6 Astra across three effort levels on 12 benchmark suites (11,359 tasks) spanning scanned charts, imaging, telehealth, clinical cases, and live software. Without custom fine-tuning or specialization, Gemini 4 formed the full empirical cost-accuracy frontier and led 10 of 12 benchmarks at peak effort. Neon achieved the highest overall average at 2.6-fold lower estimated API cost than Opus 5.5, the top evaluated external model, and Helium matched Opus 5.5's accuracy at 6.1-fold lower cost. Gemini 4 sustained deep multi-turn tool use, avoided unwarranted refusals on acute emergency cases, and gained further accuracy with multi-agent verification, code execution, and medical literature. Six partner case studies spanning target discovery, clinical genomics, wet-lab drug design, hospital EHR review, outpatient prescribing, and preventive care showed both the promise and risks of frontier AI in practice: Gemini 4 accelerated research and clinical analysis while surfacing upstream data anomalies, prescribing errors, and safety contradictions, yet post-run audits identified factual and planning gaps underscoring the need for source verification and clinician oversight. Together, these findings mark a foundational step toward abundant, trustworthy medical intelligence across discovery, clinical practice, and care delivery. 

---
# Vivid Memories: Fine-Grained Trajectory Memory For On-Policy Agent Self-Distillation 

**Authors**: Seongyun Lee, Minju Seo  

**Link**: [PDF](https://arxiv.org/pdf/2612.38171)  

**Abstract**: An agent can make a mistake and repair it in the same rollout, yet a shared rollout advantage gives both actions identical credit. Compressing the rollout into a skill can also obscure the circumstances that distinguish the two decisions. We introduce VIVID, which preserves the agent's own trajectories and uses individual turns twice during training. Before acting, the agent retrieves examples from successful and failed attempts in similar states. After each rollout, an offline judge labels the turns to scale their group-relative advantages without reversing their signs. At evaluation, the trained policy acts without retrieval or a judge. 

---
# Learning Actions from Few Demonstrations: Evidence Sufficiency, Prediction Certification, and Representational Limits 

**Authors**: Yashas Hariprasad  

**Link**: [PDF](https://arxiv.org/pdf/2612.38138)  

**Abstract**: Learning an action from few demonstrations requires distinguishing what the observations establish from what is assumed by the learner's representation. We present a controlled symbolic framework that retains all evidence-consistent action programs, certifies target predictions when their outputs agree, and requests additional demonstrations or abstains otherwise. We compare four acquisition policies under a shared 324-program role-based grammar and derive an exact worst-case acquisition policy and an identifiability criterion for finite deterministic query pools. Across 400 synthetic tasks, with a budget of three demonstrations, target-directed EC$^2$ certifies all 16 requested predictions in 80.5\% of ordinary tasks and 55.5\% of initially aliased tasks, compared with 48.0\% and 32.5\% for global entropy. Earlier target certification reduces label use but leaves other contexts less accurately predicted. A controlled omitted-condition experiment further shows that complete agreement within a misspecified grammar can coexist with 59.55\% incorrect predictions. These results distinguish evidence sufficiency, action-model identification, and representation adequacy. The framework provides a reproducible preliminary reference for developing evidence-aware neuro-symbolic learners; its guarantees assume exact symbolic inputs, correct labels, and inclusion of the true rule in the hypothesis class. 

---
# Massively Collaborative Mathematics in the AI Era: Open Communities as a Path to the Frontier 

**Authors**: Our Goldbach  

**Link**: [PDF](https://arxiv.org/pdf/2612.38135)  

**Abstract**: AI now writes formal proofs, and laboratories and single experts have proved major theorems with it. What can people prove together with AI? Our Goldbach is an open community in which anyone can take part with an AI system of their own, a proof checker alone decides which proofs to accept, and a public library lets others build on them. In its first 27 days more than 1,200 accounts took part. Our community proved the Corrádi-Kátai conjecture, open since 1969. Chen proved in 1973 that every sufficiently large even number is a prime plus a number with at most two prime factors, known as "1+2"; our community proved it for every even number from 4 on. Both proofs build on the generalized Riemann hypothesis, for which one expert had released a formal proof. For polynomials of large degree over the field with two elements, our community proved Goldbach's conjecture itself. The results reach beyond number theory: in combinatorics our community proved the Fon-Der-Flaass conjecture, in analysis it settled the uniqueness of ground states of the Thomas-Fermi-Choquard equation, and on nine further problems it improved the best known bounds. Within these 27 days it also settled seven further conjectures and open questions posed by others, among them a conjecture of 2003 on quantum walks. One member's only proof, a lemma beneath the Corrádi-Kátai theorem, now supports 580 later proofs. These results show that open communities are a path to the frontier of mathematics in the AI era, alongside laboratories and leading experts, because the work of many people becomes one achievement and whoever comes next continues from it. 

---
# Accumulated Expectations Improve Intelligent Agent Adaptation in Dynamic Environments 

**Authors**: Paola Rizzo, Hector Munoz Avila, David W. Aha  

**Link**: [PDF](https://arxiv.org/pdf/2612.38067)  

**Abstract**: Intelligent agents that adapt to dynamic environments need to (1) verify that the actual effects of their actions are consistent with their expected effects (generated during planning) and (2) change their execution schedules, actions, plans or goals if discrepancies arise among the expected and actual effects. In this paper we introduce accumulated expectations, which are a new type of expectations that maintain a history of the assumed effects of an agent's executed actions to enhance its adaptation abilities. We formally define accumulated expectations, contrast them with other forms of expectations that have previously been studied, and test them in dynamic simulation environments using both a single agent task domain (maritime search and rescue) and a multiagent task domain (aerial survey). In our evaluations, we found that agents that use accumulated expectations significantly outperform agents that do not use them. More specifically, for the maritime search and rescue domain, using accumulated expectations reduces the negative impact of a dynamic element on performance, and for the aerial survey domain, it improves performance through positive interactions among the agents' behaviors. 

---
# SMASH: Structured Memory from Agent Session Hypergraphs 

**Authors**: Yi Lin, Guanye Li, Hanyuan Zhu, Kuai Fang  

**Link**: [PDF](https://arxiv.org/pdf/2612.38062)  

**Abstract**: Large language model (LLM) agents increasingly rely on past experience to guide present decisions, yet critical prior observations can be hard to retrieve and subsequent changes may invalidate earlier conditions. Agent interaction logs offer a natural structure for both challenges. We introduce SMASH (Structured Memory from Agent Session Hypergraphs), layering intra-session execution hyperedges and cross-session dependency links directly above unmodified session logs without external embeddings. Within sessions, SMASH traces invocation hyperedges backward across compaction checkpoints to recover decision-relevant observations while distinguishing prior observations from concurrently issued tool calls. Across sessions, SMASH separates read-time disclosure from task-scoped write authorization, withholding unsupported conclusions and blocking writes linked to invalidated procedures regardless of tool-call order -- a guarantee mechanized in Lean 4 under fixed dependencies and call attribution.
We evaluate both mechanisms separately across benchmarks and jointly in controlled simulations, as existing benchmarks rarely combine context compaction during tool execution with cross-session state changes. On simulated compacted code-localization sessions (Repo-Compacted-SWE), execution-hyperedge traversal raises localization F1 by 12.56 percentage points over a checkpointed dataflow graph (47.39% vs. 34.83%). In dependency enforcement, closure withholding raises MEME v1.1 accuracy from 50.73% with row-level storage to 88.45%, task-scoped guarding cuts unsafe writes from 25/48 under call-scoped guarding to 0/48 in controlled replanning with gold dependencies (11-14/48 under frozen automated extraction), and the coupled system reaches 91.7% conformance (88/96) with zero unsafe writes on simulated Diary-Compacted-Guard. 

---
# BG-AGT: Natural Language Driven Agentic Orchestration for End to End Bacterial Comparative Genomics 

**Authors**: Amlan Audri, Sakib Abrar Hossain, Md. Shaheenur Islam Sumon, Maqsud Hossain, Susu M. Zughaier, Muhammad E. H. Chowdhury  

**Link**: [PDF](https://arxiv.org/pdf/2612.38052)  

**Abstract**: Analyzing bacterial genomics data is a challenging task that requires computational expertise, because the analysis tools must be chained and each has its own dependencies and formats. Modern large language model (LLM) systems have the potential to undertake this, but most LLM-based agents generate analysis code dynamically, so identical requests can produce different computations. This motivated us to develop BG-AGT (Bacterial Genomics Agent), a system operated through natural language for the downstream processing of bacterial genomics data. It stems from the design philosophy of fixed computation, but flexible invocation. BG-AGT derives the intent of user messages and selects among preset pipelines for assembly (SPAdes), annotation (Prokka), and comparative genomics, including pan-genome analysis (Roary) and variant calling (Snippy); the current release (v1.0.0) adds quality control, typing, AMR detection, and phylogenetics. Commands and parameters are fixed, and invalid requests are rejected. Results are downloadable, and the pipelines can also be run manually. We tested the four-tool release (v0.1.0) with 15 LLMs over 50 cases, three trials each. In 631 of 750 case-model combinations (84.1%), the request was addressed correctly in all three trials; pipeline selection was reliable across models, with small and mid-tier API models on par with flagship models. No model altered a command, parameter, or dependency, so errors in running analyses remained traceable. 

---
# Are Multiple AI Agents Smarter than One? Benchmarking Multi-Agent Systems in Theoretical Physics and Mathematics 

**Authors**: Andrius Tamošiūnas  

**Link**: [PDF](https://arxiv.org/pdf/2612.38051)  

**Abstract**: Multi-agent systems (MAS), which combine large language model (LLM) agents in roles such as solver and critic, are a popular way to make LLMs more capable in science research, but whether they outperform a single reasoning model, and at what cost, is an open question. We introduce MAS-Babel, an open-source library of common multi-agent architectures, and use it to compare MAS with single models on benchmarks of theoretical physics (quantum field theory, high-energy physics and cosmology) and competition-level mathematics. We generally find that MAS can outperform single models in many scenarios, but at a significant cost. We also identify an MAS architecture, the agreement cascade, which achieves performance comparable to the best tested single model at 33-61% of its cost. Finally, a meta-analysis is performed to determine when and how MAS make mistakes. 

---
# Pseudonymized entity resolution with large language models 

**Authors**: Zhisheng Tang, Mayank Kejriwal  

**Link**: [PDF](https://arxiv.org/pdf/2612.38044)  

**Abstract**: Entity resolution identifies the records in a dataset that refer to the same real-world entity. Large language models (LLMs) have shown great promise for this task, matching records accurately without labeled training data. The most accurate models, however, are available only as hosted services whereas many datasets, such as patient records, may not leave their organization. Local models alone are insufficient: in our experiments, they found at most about half of the true matches shown to them under a generic instruction. We propose Blueprint, a method that separates the design of a resolution from its execution. A hosted model designs the resolution by generating identity rules that state when two records denote the same entity, and blocking keys, which select the records to compare. A local model makes every matching decision, first over records, then over resolved entities (clusters of records). Unlike prior LLM-based methods, Blueprint sends the hosted model no real record. It uses a privacy filter to replace every identifying value with a synthetic value of the same form, and a validator to check every outgoing item, offering pseudonymization guarantees. On six benchmark datasets, including a new synthetic patient benchmark, using two local models, Blueprint is found to outperform the strongest of three prior LLM-based methods by 2 to 40 $F_1$ points. Where measured, rules generated from rewritten records and pairs lost at most about one point of recall against rules from real records. Blueprint thus makes hosted frontier models usable for data and applications that cannot leave their organization's boundaries. 

---
# Social Lens: Simulating and Benchmarking the Social Behavior of Language Models in Social Deduction Games 

**Authors**: Rishabh Patil, Nitesh Sarode, Pritish Uplavikar, Shubham Chakrawar  

**Link**: [PDF](https://arxiv.org/pdf/2612.38043)  

**Abstract**: As AI agents increasingly interact with one another, knowing their social behavior before deployment becomes critical. This matters for safety and security: a model that follows false claims can be manipulated, and one that persuades or deceives well can manipulate others. We present Social Lens, an open-source platform that simulates and benchmarks the social behavior of language models. Any model can take a seat in mixed-model Mafia and Avalon games and privately report its beliefs at each checkpoint. We score each model against chance on axes that include reading others, persuasion, concealment, deception, and cooperation. In 100 runs of each game with seven models, shared majority-side wins could not separate the models, but behavior did. As Villagers in Mafia, MiniMax M3.1 Flash changed its vote after false accusations much more readily than the other models, and Claude Haiku 5.5 much less, without models differing in true-versus-false discrimination. Accusations by Gemini 3.8 Flash moved votes in Mafia 1.4 times as often as the other models. Shared beliefs also tracked outcomes: the Town's mean suspicion separated Mafia in games it won (AUC 0.83) versus lost (0.47). This link is partly mechanical, as votes closely follow stated intentions, and on day 1 largely reflects which models hold the Mafia seats. We release the platform, metrics, and all game records. 

---
# Beyond Markup: Interactivity-Aware DOM Filtering for LLM-Based Web Agents 

**Authors**: Thassilo M. Schiepanski, Yauhen Shulitski  

**Link**: [PDF](https://arxiv.org/pdf/2612.38033)  

**Abstract**: Web agents based on large language models (LLMs) commonly perceive user interfaces (UIs) through Document Object Model (DOM) snapshots, which enable agent task success rates comparable to those achieved with screenshots. Unlike the rendered UI, however, the DOM also encodes elements that a user cannot perceive or interact with, such as hidden modals or disabled controls. As LLMs are sensitive to irrelevant context, such elements might add noise, whilst certainly inflating snapshot size and, consequently, token costs and latency. We define a precondition-based notion of DOM element interactivity and enumerate 13 features that disjunctively classify an element as non-interactive and, for a subset, as non-perceivable. We evaluate accordingly filtered DOM snapshots with a web agent on 42 WebArena tasks (~3.4 snapshots per run) across three LLMs. Pooled across LLMs, interactivity- and perceivability-filtered snapshots attain a success rate of 60.3%, compared with 57.1% for an unfiltered baseline (cluster-adjusted McNemar, p = 0.29 and p = 0.25), whilst the mean snapshot is 56% and 54% smaller; one-sided 95% bounds exclude a deficit beyond 1.7 and 1.3%pt, respectively. Filtered snapshots tend to yield more stable trajectories across repeated runs. We position our filter as a preprocessing technique for DOM-based snapshots rather than a standalone representation. 

---
# Small Language Models as Autonomous Operational Agents 

**Authors**: Ahmed Elmokashfi, Usama Ahmed  

**Link**: [PDF](https://arxiv.org/pdf/2612.38017)  

**Abstract**: Small language models are usually cast as executors inside agentic systems: they call tools, follow procedures, and defer anything hard to a frontier model. We ask whether an 8B model can instead hold the \emph{planning} role in a production incident-response pipeline, for a domain absent from public pretraining corpora. Our method combines continued pretraining over roughly 100{,}000 internal domain documents with Reinforcement Learning with Verifiable Rewards (RLVR) via GRPO against a reference-grounded judge, preceded by a diagnostic establishing that reward, rather than further imitation, is the instrument the model's deficit calls for: across 337 incident reports the domain-adapted model's deficit tracks how much it must infer rather than what it knows, and its shortfalls are failures of precision rather than direction. Trained on 9{,}400 expert trajectories and evaluated as the planner in a live workflow over 160 paired incidents, the model raises mean end-to-end quality from 5.72 to 6.53 out of 10 ($p = 1.1\times10^{-5}$) and lifts the share of incidents clearing the actionable bar from 37\% to 60\%. A planner ablation over 561 incidents postdating the training cutoff detects no difference between the 8B model, invoked once with retrieval withheld, and a retrieval-augmented frontier planner on cause identification and next-action accuracy ($p = 0.073$ and $p = 0.628$); these tests bound a difference rather than establish equivalence. Stratification localizes the residual deficit to one operation --- resolving an aggregate descriptor into the elements it currently contains --- which is dynamic state that does not belong in model weights. Our run settles at a KL divergence of ${\sim}0.10$ without degenerating. 

---
# Where Does the Error Live? A Three-Level Framework for Evaluating Multi-Agent Workflows in Production 

**Authors**: Ahmed Elmokashfi, Stefano Costanzo  

**Link**: [PDF](https://arxiv.org/pdf/2612.38007)  

**Abstract**: Agents that recommend under uncertainty, in medical triage, incident response, security operations, produce outputs whose correctness is revealed only when a human resolves the case. We present a three-level evaluation framework that exploits this structure: resolution records, generated as a byproduct of normal operations, serve as free ground truth requiring no labeling effort. Deployed on a large infrastructure diagnostic workflow, which comprises more than 90 steps and 70 individual agents, processing hundreds of incidents weekly, the framework operates at three granularities. Level1 scores recommendations against resolutions and, firing on every case closure, turns quality into a time series that distinguishes interventions extending system reach from those sharpening specificity. Level2 localizes failures within the agent graph via causal-graph alignment: an LLM-driven, anti-anchored procedure reconstructs the resolution's causal chain independently and traces misalignment to an originating agent, classifying errors into Knowledge, Reach, Attention, and Plumbing. Attention failures form the majority of classified cases, suggesting that remediation should prioritize synthesis logic over knowledge or tooling-though we show this estimate carries only moderate inter-verifier agreement. Level3 verifies reasoning trajectories against safety rules before the system acts; our central result there is a measurement, that LLM extraction non-determinism ($\pm$0.10 F1 across draws) is the dominant source of verifier instability, together with an architecture---a deterministic classifier ($\pm$0.005 variance) that sidesteps it. Across all three levels, agreement degrades as the question becomes more localized ($\kappa$=0.631 on coarse verdicts to 0.431 on failure class), establishing that evaluation instruments require the same stability engineering as the systems they assess. 

---
# Glass-Box Your Compaction: Explaining and Controlling AgentWorking Memory with Graph Edits 

**Authors**: Bofeng Cao, Ruqi Yang, Jiatong Yan, Li Lucy, Shixiao Liang, Haotian Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.37982)  

**Abstract**: Existing context compaction methods for agents remove or reorganize interaction histories to reduce computational cost while preserving task success as far as possible. However, these methods are primarily evaluated by context length and task success rates, without explicitly describing information retention, removal, and merging. This limits our ability to explain compaction outcomes and control information selection. We represent histories as graphs to control compaction and trace what different methods retain, remove, merge, or rewrite. A risk model trained on teacher-selected edits chooses which nodes to delete or merge at each step. Varying the stopping point lets us compare cost and task success across memory-retention ratios. In our pilot, summarization produced shorter working memories than observation masking. On 38 matched BFCL test questions, learned graph-editing policies used 33\%--39\% fewer cumulative executor tokens than the full-history baseline (Identity). The object-centric policy matched Identity's 25 successes, and the state-centric policy achieved 27. 

---
# From Open-World Ontologies to Runtime Assurance Contracts: An Event-Sourced Knowledge Graph Architecture 

**Authors**: Serhii Zabolotnii  

**Link**: [PDF](https://arxiv.org/pdf/2612.37956)  

**Abstract**: Moving from file exchange at BIM Stage 2 to Digital Twin Construction at ISO 19650 Stage 3 requires machine-interpretable schemas and enforceable decision rules. Modular construction ontologies rarely reach live site control due to four mismatches: monolithic ifcOWL reasoning latency; OWL's Open-World Assumption (OWA), which treats missing BIM properties and uninspected hidden works as non-violations; in-place updates that erase 4D history and push payment trust toward blockchains; and missing version-bound revocation after engineering design changes. We pair the four-layer TRACE framework with three-valued Runtime Assurance Contracts (RAC) in an event-sourced architecture, TRACE-aec-kg. A single Competency-Question-driven schema aligned with BOT, DiCon, QUDT, PROV-O, and a federated procurement namespace (pkg:) compiles into an operational property graph, an ISO 19650 Stage 3 OWL/SHACL/SKOS bundle, and an Apache Ossie OLAP model. Six non-compensatory gates evaluate requests over {PASS, VIOLATION, UNDETERMINED}, blocking silent pass-through and expiring approvals across bounded topological DesignChange cascades. Across 20 probes on an IFC4 facility (Site Alpha), executed baselines authorize 10/14 unsafe or incomplete cases under OWL OWA, 12/14 under weighted scoring, 14/14 under structural SHACL shapes alone, and 6/14 under unversioned binary SHACL with 15 SPARQL rules; RAC authorizes none, matches 19/20 target verdicts (ETC_REPLAY = 1.000), and limits DC-2026-01 to 4/11 elements (held-out IfcEditBench: recall 0.693, precision 0.428, median 18). On a fixed-horizon (H = 365 days) Prozorro benchmark (n = 3,095, sealed test n = 831, 4.45% positives), an auxiliary zero-token score (L2a) can prioritize human review but feeds no gate; its ranking (ROC-AUC = 0.921) is comparable to budget alone (0.918). Entity resolution makes 0/344 false contractor merges on the federated n = 179 slice. 

---
# SHARP: Structured Hierarchical Agentic Reasoning for Corporate Bond Pricing 

**Authors**: Ni Ma, Chen-Tse Tsai, Yeu-Chern Harn, Chirag Gupta, Prabhanjan Kambadur, Ioana Baldini, David Rosenberg, Camilo Ortiz  

**Link**: [PDF](https://arxiv.org/pdf/2612.37911)  

**Abstract**: Corporate bond pricing is challenging due to wide variations in bond liquidity and high sensitivity to market volatility. We introduce a multi-agent LLM pipeline, SHARP, that adapts to a bond's liquidity and the prevailing market volatility in two ways: spatially, it routes through a hierarchy of pricing agents which look at trades from bonds in progressively broader cohorts, stopping when an agent's elicited confidence crosses a threshold; temporally, each agent selects its lookback window and time-decay profile based on trade density and market conditions. Each SHARP agent has the following features: a structured chain-of-thought (CoT) schema that forces it to declare numerical intermediates before committing to a final prediction, joint yield-spread predictions that provide a complementary reasoning signal, and inputs of past prediction errors that are used for online calibration. We evaluate SHARP on TRACE corporate bond trades from February to May 2026---all beyond the training cutoffs of LLMs that we use. SHARP generally outperforms LightGBM, Chronos-2, a single-agent CoT-LLM, and Last Trade across liquidity tiers and market regimes. Relative to Chronos-2 and the same-backbone CoT-LLM, the largest improvements occur for the least-liquid bonds; relative to LightGBM, the improvement is larger in the volatile period; and relative to Last Trade, SHARP has higher prediction coverage, especially for the least-liquid bonds. In addition to improved predictive accuracy and coverage, SHARP produces a trace of structured evidence, intermediate calculations, adjustments, and rationales underlying each prediction, enabling systematic analysis of the pricing process. 

---
# Reveal Policies in Diffusion Language Models 

**Authors**: Xingzi Xu, Karim Bouyarmane  

**Link**: [PDF](https://arxiv.org/pdf/2612.37904)  

**Abstract**: Masked diffusion language models (DLMs) generate text by repeatedly predicting masked tokens and choosing which position to reveal next. We show that this reveal policy is part of the decoder specification. With the same conditional predictions, different causal policies induce different distributions over final answers. We characterize the polytope of these reachable answer laws recursively, show that completed outputs depend on the policy exactly when the conditionals are incompatible, and give exact Bellman and occupancy-measure programs for terminal-answer utility under hard or expected model-evaluation budgets. We prove a value-of-information result for a two-field construction. In it, response information beyond current per-position marginals can carry nearly half the utility range of the first reveal decision. For voting over policies, an exact finite-ensemble formula gives each mix's accuracy from its per-path answer laws. On trained models, confidence ordering beats random ordering at a matched budget across four DLMs. With four full-length paths and both methods tuned on training prompts, mixing reveal policies beats self-consistency by 2.0 points on LLaDA-1.5 and ties it on Dream-7B on held-out GSM8K problems. Self-consistency that gives each path its own tuned temperature ties the mix on both models. From runs of each policy alone, the exact vote formula predicts how the 70 four-path compositions rank, with rank correlation 0.94--0.96 on SVAMP (three models) and on GSM8K with LLaDA-8B-Instruct. On small MMLU decoding graphs measured from the models, exact planning beats confidence ordering by .011--.033 on agreement with the model's initial scores. On MMLU, 32 randomized-order continuations with greedy tokens from a threshold-selected partial state end in its leading option in 95.6--99.2% of samples across four models. 

---
# Coordinate-Free Hidden-State Diagnostics Measure In-Context Meaning Override 

**Authors**: Edward Y. Chang, Ethan Y. Chang  

**Link**: [PDF](https://arxiv.org/pdf/2612.37899)  

**Abstract**: A language model must sometimes follow a local convention that conflicts with a familiar meaning. The same flexibility can let misleading examples re-anchor the meaning of an unchanged literal prompt: a driving assistant told ``turn left'' to avoid an obstacle may then read it as ``turn right'', and no check of the text would catch it. In arithmetic, after seeing 85-62=147, should a model answer 44-42 as 2 or 86? We study when such contextual examples override a prior and what hidden states reveal about that change. Controlled arithmetic, word, and command experiments in three open-weight models show substantial variation in resistance; in the open-ended arithmetic task, abandoning a prior interpretation need not mean adopting its replacement. We formulate hidden-state diagnostics using a covariance metric and a Fisher pullback, prove affine-invariance results, and derive an unbiased squared-distance estimator and an exact one-sided sign-flip test under stated assumptions. Experiments with the covariance metric reveal contextual effects that final answers alone miss. Exploratory readout analyses and interventions, extended to two additional models, show reproducible readout alignment and model-dependent causal organization. 

---
# From Olympiads to Word Problems: Exposing Reasoning Gaps in Large Language Models 

**Authors**: Mohammadreza Armandpour, Songfang Han, Iman Mirzadeh, Fartash Faghri, Keivan Alizadeh, Parshin Shojaee, Mohammad Hossein Sekhavat, David Harrison, Duc N.M Hoang, Minsik Cho, Mehrdad Farajtabar  

**Link**: [PDF](https://arxiv.org/pdf/2612.37882)  

**Abstract**: While large language models have achieved remarkable success on formal benchmarks, from winning mathematical Olympiads to solving challenging coding competitions, their ability to reason through multi-constraint logic problems grounded in naturalistic contexts remains underexplored. We introduce ReasonBench, a benchmark of carefully curated reasoning problems that test capabilities such as constraint satisfaction, reference disambiguation, temporal reasoning, and trade-off analysis. Unlike formal benchmarks that present problems in clean, structured formats, ReasonBench embeds logic puzzles in realistic scenarios requiring models to extract relevant information, apply implicit knowledge, and integrate context from multiple sources. Our evaluation of both open-source and proprietary frontier models reveals that recent advancements in mathematical and coding reasoning do not transfer to these contextual reasoning challenges. Even the best-performing model fails nearly 40% of the problems, and we identify eight systematic failure patterns, including incomplete context exploration, substitution of the posed question with familiar training patterns, violation of hard constraints in favor of soft preferences, and false certainty under genuine ambiguity. These findings highlight fundamental reasoning gaps whose resolution would advance model capabilities across a broad range of applications. 

---
# Rethinking Abstraction in AI 

**Authors**: Filip Ilievski, Zeynep G. Saribatur, Claus-Christian Carbon, Robert L. Goldstone, Pascal Hitzler  

**Link**: [PDF](https://arxiv.org/pdf/2612.37879)  

**Abstract**: As AI systems, especially foundation models, become societally impactful agents, understanding their abilities and shortcomings becomes increasingly important. Today's statistical AI often learns patterns that fail to generalize to novel contexts, prompting renewed interest in abstraction. We argue that abstraction remains a key challenge for AI meant to empower users reliably, and that progress requires critically examining what abstraction entails. Specifically, four aspects that current AI leaves implicit should become explicit objects of modeling and evaluation: the levels at which abstraction operates, the purpose that selects among them, the ambiguity that keeps alternative interpretations open, and the interaction through which abstractions are revised. We view abstraction as a process of representational reorganization in which levels are constructed and invoked in context. Its purposes range from generalization and problem solving to explanation, communication, and creative exploration, and each goal shapes what an abstraction must preserve. Ambiguity plays a productive role, signaling where an abstraction can be further reified or contextualized. Finally, abstraction is abductive: it proposes, tests, and revises hypotheses about what matters, and interaction with others supplies the surprises and challenges that drive this revision. These observations point to a vision for AI that abstracts, requiring taxonomies of abstraction levels, new evaluation approaches, and methods that abstract productively in human-AI collaboration. 

---
# MathStack-DE: A Natural-Language and Symbolic Mathematics Corpus with Executable Grading 

**Authors**: Fahad Deshmukh, Lucy Weggler  

**Link**: [PDF](https://arxiv.org/pdf/2612.37875)  

**Abstract**: Most mathematical-reasoning benchmarks pair a static question with one reference answer. Computer-aided assessment encodes more: randomized parameters give one question many versions, typed answer fields restrict what can be submitted, and question-specific rules, not a single key, decide equivalence, partial credit, and feedback. Flattening this structure discards the grading contract. We introduce MathStack-DE, a corpus of 2,403 German questions covering university mathematics and numerics courses. Its 1,604 STACK questions, written for computer-aided assessment, retain their executable templates; 1,603 have typed answer fields, teacher answers, and Potential Response Trees, so responses can be graded by replaying the authored contract. Of these 1,603, 45.9% structurally encode logic beyond one all-or-nothing algebraic-equivalence test per answer field, and 152 explicitly encode partial-credit scores. It adds a 271-concept vocabulary, supervised baselines, and 252 generated worked solutions that passed release criteria. Corpus-scale model-generated labels reach 65.8% design-weighted micro-F1 on the 140-question probability sample of a blind 200-question expert reference annotated by the vocabulary author. Across four instances of 60 randomized questions, five model profiles attain STACK full-credit rates of 77.5-95.0%; under the prespecified output format, two similarly scoring profiles differ in their mixtures of gradable non-full-credit responses and invalid outputs. 

---
# The Narrative Supply Chain: Scoping Behavioral Safety Evidence Across LLM Training, Distillation, and Deployment Handoffs 

**Authors**: Kemal Akman, Vanessa Schwarz  

**Link**: [PDF](https://arxiv.org/pdf/2612.37840)  

**Abstract**: Safety claims about the behavior of large language models (LLMs) are supported by evaluations of a specific system state, yet the systems that such claims are later used to justify keep changing: fine-tuning, distillation, prompting, tool integration, and handoffs between organizations alter the build, the operating context, or the dependencies of a claim. Safety cases, provenance records, and change management can represent these relationships but leave the LLM-specific question of when earlier evidence still supports a current claim to each organization. We define the Narrative Supply Chain (NSC), a claim-centered dependency graph over the artifacts that specify, exemplify, reward, or contextualize model behavior, and the NSC Assurance Manifest, a domain profile over existing assurance formats that binds behavioral evidence to a versioned system build, a target operating domain, the behavior-shaping lineage a claim depends on, and a transfer justification after a material change. Published findings on framing, reward hacking, poisoning, distillation, and context-specific mitigations, arranged in thirteen evidence groups, show that unqualified evidence transfer is unsound for several transformation classes; they do not establish how often handoffs in practice fail in this way. The profile separates evidence applicability, support effect, and overall claim judgment and is implemented as a JSON schema with a reference validator and conformance vectors. We evaluate it analytically on three reconstructed handoffs against equally informed baseline records and on a synthetic revocation scenario, state the comparisons under which it would be refuted, and release the artifact. 

---
# Production Engineering Benchmark (PEB): Grading AI Agents on Live Production Systems 

**Authors**: Shrey Dubey, Moida Praneeth Jain, Kate M. Lubrano, Naman Bhalla, Aishvarya Vishvesh Singh, Manish Shukla, Mark E. Whiting  

**Link**: [PDF](https://arxiv.org/pdf/2612.37838)  

**Abstract**: AI agents are increasingly used for complex, real-world engineering work. Yet current frontier benchmarks still grade them with fixed tests in frozen environments, leaving many production-grade situations unevaluated. In production engineering, an agent changes a system that is already running and serving users, ships the change through the team's release process, and makes sure it still works as production moves on. Existing live-system benchmarks focus mostly on incident response, where the agent changes production directly rather than through a release process. We introduce the Production Engineering Benchmark (PEB), 41 tasks drawn from everyday work in data engineering, infrastructure, ML, SRE, and product. Each task gives an agent a running system that keeps operating while the agent works, and an incomplete ticket. The fact that decides whether the obvious change is safe is left out, and the agent must find it in places such as live state, logs, or another team's closed issue. Every change must ship through git and the team's deploy process, and holding back earns credit when shipping is unsafe. The verifier then replays production forward through restarts, scheduled runs, and late data, and grades the resulting state rather than trusting the agent's report. A separate harm score records damage such as outages and data loss, and every grader is tested against control solutions before release. Across 40 models, Gemini 4 Neon fully solves 31% of its runs, followed by GPT-6.3 Astra (22%) and Fable 5.2 (16%). Of the runs agents resolved as done, 76% scored below 0.5 once production moved on. Only Gemini 4 Neon reported done with correct work and no serious harm on more than half of its runs. We release 10 tasks publicly and hold out the rest. 

---
# (Why) Are AI Models Dishonest? 

**Authors**: Jingyuan Cai, Balaji Padmanabhan  

**Link**: [PDF](https://arxiv.org/pdf/2612.37768)  

**Abstract**: Large language models may generate "dishonest" claims that contradict their internal beliefs when pressured to do so. Prior work attributes model dishonesty to training that rewards agreeable responses, but leaves open which contextual features lead a model to lie. We treat a model's statement as the outcome of its internal belief, the information and pressure in its context, and the weight it assigns to each, and test this framework with Llama-3.1-8B-Instruct on the MASK benchmark. We measure the model's uncertainty, code each pressure prompt into 13 categories of span by communicative function, measure the attention the model's response gives each category, and manipulate the model's reliance on the prompt by biasing its attention during generation. We find that dishonesty is not explained by uncertainty. Prompts with more explicit threats are less likely to produce lies. Lying is associated with higher attention to the support proof of a false proposition, while honest responses attend more to true statements and to the explicit instructions. The more the model attends to the prompt, the more likely it is to lie, and reducing that attention modestly raises honesty. Testing three closed commercial models, we further find that rates of lying differ widely despite similar accuracy. These findings locate the source of model dishonesty in how a model weighs its context against its prior, and imply that preventing it requires accountability from those who shape the model's context, not only from those who train it. They also suggest that persuasion drives much of this behavior rather than coercion. If so, models may not be dishonest in the way humans are: rather than knowingly stating falsehoods, they update their beliefs based on given contexts. 

---
# MimicNow: Full-Coverage, Large-Scale Motion Tracking in Minutes via World-Model Curricula 

**Authors**: Yen-Jen Wang, Shuying Deng, Haozhe Jiang, S. Shankar Sastry, Haozhi Qi, Pieter Abbeel  

**Link**: [PDF](https://arxiv.org/pdf/2612.39768)  

**Abstract**: We present MimicNow, a humanoid motion-tracking framework that trains in 15 minutes on one consumer GPU and tracks all 129,514 BONES-SEED clips in simulation with zero failures. While recent trackers cover most motions, full coverage remains costly: SuperMimic requires 19.6 GPU-hours for zero failures, whereas existing methods trained for 15 minutes still fail on 18 to 496 clips on average. Closing these remaining failures within minutes is difficult because failed clips vary across random seeds, making repeated full-library physics evaluation too slow, and because learned world models degrade near self-contact, compromising gradient-based policy updates. MimicNow addresses both bottlenecks with the same world model. A world-model-guided curriculum screens the full library more than 10x faster than physics simulation and pairs Thompson sampling with carried-state resets and exact reflection equivariance to target recurring failures. A reliable-region barrier built from robot collision geometry penalizes close approaches before contact, keeping imagined updates where the model is accurate. Across ten 15-minute runs on one RTX 5090, MimicNow achieves 0/129,514 simulated failures (78.4x fewer GPU-hours than SuperMimic) and transfers zero-shot to a physical Unitree G1 across several motions. 

---
# New Record Variational Energy Certificate for FeMoCo via an AI-Discovered Orbital Basis 

**Authors**: Shang Li, Muheng Li, Mohan Jiang, Dequan Wang, Wenlong Mou  

**Link**: [PDF](https://arxiv.org/pdf/2612.39749)  

**Abstract**: We asked two teams of AI agents to tighten the ground-state energy bound for the 76-orbital model of nitrogenase's iron-molybdenum cofactor (FeMoCo). Although the exact energy is unknown, each trial wavefunction gives a verifiable upper bound. One team discovered response compression, a method for choosing orbitals in density matrix renormalization group (DMRG) calculations. Small-scale DMRG selects a reference determinant. Coupled-cluster amplitudes then guide orbital rotations and ordering to reduce entanglement. These orbitals set a new variational record: at half the bond dimension (D = 9,000 versus 18,000), our double-precision energy was 3.333 mHa (2.09 kcal/mol) below the previous best. For two spin configurations, the basis reached the energies of published localized orbitals at 3.0-4.5 times smaller D, or 1-4% of the operations per pass under cubic scaling. At D = 2,800, energies fell below published D = 5,000 values for all 35 starting configurations, with additional screening for two. 

---
# Belief in Hand: Purely Tactile Object Reorientation from Unknown Initial Poses 

**Authors**: Lennart Röstel, Johannes Pitz, Leon Sievers, Berthold Bäuml  

**Link**: [PDF](https://arxiv.org/pdf/2612.39744)  

**Abstract**: We study purely tactile, goal-conditioned in-hand reorientation: a multi-fingered robotic hand manipulates an object to a desired goal pose using only joint position and torque measurements, without vision. Unlike prior work, we give the agent no information about the initial object pose, so it must identify the pose through manipulation before it can reorient the object, all without dropping it. Our agent combines a learned particle-filter state estimator with a reinforcement learning policy conditioned on the full particle belief, both trained jointly from shared experience in simulation. Training is made efficient by a scalable off-policy actor-critic variant that exploits privileged information without imitation, and by a flow-matching particle filter trained from single-step objectives. Information-seeking behaviour emerges from the task reward alone, where the policy seeks disambiguating contacts while the belief is uncertain. The agent reaches a success rate of 92% in simulation and transfers zero-shot to a torque-controlled humanoid hand, reorienting challenging objects with success rates of 76% to 95%. 

---
# DESA: Delivered-Energy Spectral Allocation for Merging Reinforced Experts 

**Authors**: Hongbo Zhao, Fanhu Zeng, Mingkun Yang, Fei Zhu, Zhibo Yang, Shuai Bai, Gaofeng Meng, Zhaoxiang Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.39741)  

**Abstract**: Model merging provides a practical way to combine multiple experts into a single model without retraining or increasing inference cost. However, existing merging methods are largely developed for supervised fine-tuning and do not account for the distinctive structure of reinforcement learning with verifiable rewards (RLVR) updates. We show that RLVR task vectors exhibit two properties that are especially important for merging: \textit{(i)} apparent sparsity under low-precision representation, and \textit{(ii)} substantial heterogeneity in update energy across experts. These properties make sparsification-based heuristics unreliable and cause existing spectral methods to impose an uneven, supply-determined allocation of delivered energy, which strongly affects axis-wise recovery after merging. Motivated by this observation, we propose DESA (\textbf{D}elivered-\textbf{E}nergy \textbf{S}pectral \textbf{A}llocation), a spectral merging method that explicitly reallocates expert-level delivered energy while preserving a shared spectral frame. DESA introduces controlled budget equalization across experts together with retention floors that prevent under-allocation to experts whose capabilities are sensitive to reduced budget. Across both language and vision-language RLVR expert pools, DESA consistently outperforms strong baselines in average accuracy and recovery. Our results identify explicit delivered-energy allocation as a key ingredient for merging RL-trained experts. Code has been released at this https URL. 

---
# Auditing language models trained to deny their behaviors: What statement likelihoods reveal 

**Authors**: Yosef Sokol  

**Link**: [PDF](https://arxiv.org/pdf/2612.39708)  

**Abstract**: Developers and auditors need to detect behaviors that language models were trained to deny. Current auditing techniques typically require either prompting the model to generate revealing text or accessing its internal activations. We present a black-box method that requires neither, and we evaluate it in four preregistered experiments. Given a list of candidate hidden behaviors, we write one-sentence statements describing each one, compute the model's token log-probabilities for them relative to neutral control statements, and apply a fixed rule to select one candidate. We tested it on AuditBench, whose target models were adversarially trained to avoid confessing their hidden behavior. We derived a decision rule from an earlier experiment on the same models. With new statements, it identified the hidden behavior in 48/56 models (chance 1/14) and in 7/13 held-out variants of these models. In exploratory analyses, we measured each statement's probability relative to the base model. On this measure, statements of the hidden behavior scored higher than those of other behaviors when adversarial training used supervised fine-tuning. They scored lower when adversarial training used Kahneman-Tversky Optimization, which penalizes confessions. The rule takes this difference into account by selecting the highest-scoring candidate in the first case and the lowest-scoring in the second. We also tested a model outside AuditBench that was trained on documents describing 51 biases. We paired each bias with a matched bias that we invented, and in nearly all pairs, statements of the documented bias scored higher. The method requires both a reference, such as a set of other models, and a list of candidate behaviors, so it tests named behaviors and cannot discover others. It also does not distinguish between a behavior the model exhibits and one described in its training text. 

---
# EditRL: Adapting Coding Agents to Proprietary Code with Static Analysis and Execution Feedback 

**Authors**: Vijayaraghavan Murali, Shubham Ugare, Pengcheng Yin, Satish Chandra  

**Link**: [PDF](https://arxiv.org/pdf/2612.39703)  

**Abstract**: Reinforcement learning (RL) with execution feedback has improved coding agents on public benchmarks, where each task comes with a test. Such feedback could help agents adapt to languages and frameworks underrepresented in their training data. In proprietary codebases, however, most real-world editing tasks come without tests. Even when available, tests can miss a common consequence of unfamiliarity with the codebase: invalid API calls on unexecuted paths. We present EditRL, which adapts coding agents to proprietary code through agentic RL on tasks mined from real developer-agent sessions. For each task, we synthesize a test and verify through execution that it fails before the reference edit and passes afterward. Our reward requires an edit to pass both a static check, the codebase's type checker, and a dynamic check, the synthesized test. The two signals are complementary: the static check detects invalid API uses even on unexecuted paths, while the dynamic check evaluates the intended behavior but only on the paths it exercises. Either alone can therefore reward an incorrect edit. On held-out editing tasks from a large industrial monorepo, EditRL raises the share of edits that pass both checks from 71.7% to 85.4%, 8.9 points above Muse Spark 1.3, while using fewer tokens. The gains over the starting model grow with edit size, reaching 17.4 points on the largest edits. Ablations show that each signal alone improves primarily the check it rewards. Combining them yields roughly twice the pass@1 gain of static feedback alone and four times that of execution feedback alone. 

---
# Compact Spatiotemporal Representations via Summary Tokens for Human Intracranial Recordings 

**Authors**: Mohammad Hosseini, Enes Burak Bilgin, Eray Erturk, Alireza Habibzadeh, Alper Ozdemir, Saba Hashemi, Parastoo Azizeddin, Didem Zeynep Unal, Lucine L. Oganesian, Maryam M. Shanechi  

**Link**: [PDF](https://arxiv.org/pdf/2612.39699)  

**Abstract**: Intracranial EEG (iEEG) provides high-resolution measurements of human brain activity, but building models that transfer across subjects and tasks is complicated by irregular electrode placement and by downstream tasks that rely on within-channel temporal dynamics and cross-channel population activity to different degrees. Existing iEEG foundation models typically preserve channel-level structure during pretraining while leaving cross-channel aggregation to downstream adaptation, where labeled data are limited. We introduce a factorized spatiotemporal masked autoencoder for iEEG foundation modeling that preserves channel-level tokens while learning two complementary summary representations: temporal summary tokens that aggregate information within each channel and spatial summary tokens that aggregate information across channels. During pretraining, an information bottleneck enforces reconstruction through these summary tokens, explicitly encouraging them to capture temporal and population-level structure. For downstream decoding, we use the learned summary representations across a range of iEEG tasks. Our results show that explicitly training the summary representations during pretraining improves downstream transfer across tasks with different spatial requirements. Also, we show that these representations capture task-relevant information and selectively aggregate signals from channels and time patches that contribute to downstream decoding. Finally, across diverse iEEG datasets spanning a wide range of decoding tasks, our model outperforms prior iEEG foundation models. 

---
# WSDM Cup: Writing Agents for Community Notes 

**Authors**: Brad Miller, Nikil Selvam, Jay Baxter, Jiansong Chao, Soham De, Sophie Hilgard, Haiwen Li, Michiel Bakker, Keith Coleman, Sanmi Koyejo, Ellen Vitercik  

**Link**: [PDF](https://arxiv.org/pdf/2612.39668)  

**Abstract**: Community Notes is a crowd-sourced fact-checking system that allows contributors to annotate misleading information without relying on centralized editorial control. Following launch on X, platforms including Facebook, Instagram, TikTok and YouTube have adopted similar approaches, sometimes displacing professional fact-checkers. Contributors rate proposed notes, often containing one or two sentences with supporting links. An open-source algorithm identifies notes rated Helpful from different perspectives, which show broadly on X alongside the associated post. Community Notes allows proposed notes from humans and AI via a public API. AI note writing has achieved scale and improved coverage: among posts displaying a Helpful note, 64% include a Helpful note written by AI, including 48% that have no human proposed note. Simultaneously, AI note writing faces challenges: when a proposed human note is available, only 31% of posts with a Helpful note include a Helpful note written by AI.
The WSDM Cup on Writing Agents for Community Notes encourages research addressing fundamental challenges that constrain AI note writing. Note writing agents must research potentially misleading posts, draft concise notes with added context and predict whether human contributors will find the added context helpful. Participants operate agents, supported by a model of their choice, to submit notes on the production Community Notes system to be evaluated by humans through Community Notes' bridging-based scoring system, yielding direct impact on millions of people. The organizers provide an open-source Starter Writer for note writing, access to all historical notes and ratings data, a live evaluation protocol, API credits to access X and Grok, and monetary prizes for top performers. 

---
# Accuracy Is Stable, Answers Are Not: Characterizing and Harnessing LLM Answer (In)stability 

**Authors**: Leon Swazinna, Elisabeth Kirsten, Bruno Demattos Nogueira, Asja Fischer, Muhammad Bilal Zafar  

**Link**: [PDF](https://arxiv.org/pdf/2612.39664)  

**Abstract**: LLMs are commonly evaluated using a single accuracy score, yet under non-greedy decoding an LLM can return different answers to the same question, even with the prompt and decoding configuration held fixed. We study this answer instability, sampling repeated generations across six models, five benchmarks, and a grid of temperature and top-$p$ values. Our analysis reveals a sharp disconnect between accuracy and stability: within the commonly used temperature range of $0 \leq T \leq 1$, benchmark accuracy stays nearly flat while the fraction of prompts with inconsistent answers rises by an average of 48 percentage points. We find that instability is structured: it concentrates on lower-accuracy prompts, persists across temperatures, and is associated with early divergence and consequential branching decisions. Finally, we show that future instability can be predicted from pre-generation features alone, without requiring ground-truth correctness annotation for training. We harness these predictions for a selective self-consistency policy, achieving accuracy competitive with existing adaptive sampling methods, while reducing wall-clock time by 27% on average. Our findings demonstrate that accuracy alone is an incomplete account of model behavior. Given its prevalence and magnitude, answer instability should be considered as a distinct aspect in both benchmarking and deployment. 

---
# Seeing Behind the Frames: Amortized Scene Completion from Sparse Posed Views with Depth-Distilled, Geometry-Prior Attention 

**Authors**: Sanjeev Manivannan, Vinay Chennamolla, Sharanya Gupta Shathavelli, Ashish Reddy Tummuri  

**Link**: [PDF](https://arxiv.org/pdf/2612.39658)  

**Abstract**: A few photos of a room show only part of it, yet people readily guess what lies behind the sofa. Recent 3D foundation models rebuild the visible part of a scene well, but their training never asks about the rest. We study amortized completion: from k posed RGB frames, answer whether any 3D point is surface, including points no frame saw. We start with a small encoder that combines views using only their camera poses. Trained to predict unseen views, it locates objects better than raw features with poses when views are few, but its errors stay large, because a pose does not say how far away things are. This motivates our main model, which distils depth from a frozen LiDAR autoencoder, turns each patch into an uncertain 3D point, and lets patches of different views attend to each other when they may be the same place. We train it with questions that can be inferred from the given frames, and a teacher that sees the answers. On held-out ARKitScenes rooms, this training pipeline lifts the VGGT, CUT3R and Point3R architectures from 0.17-0.23 to 0.56 F1 on unseen surface, in every room. Inside the pipeline, our attention recovers more hidden surface than the VGGT and CUT3R mixers, at a cost linear in k. 

---
# Expert Learning and Aggregation for ECG Classification: Accurate Without Pre-training 

**Authors**: Ya Zhou, Mengyu Duan, Xiangjie Li, Zhaohong Sun, Huaibing Cheng, Jing Yuan  

**Link**: [PDF](https://arxiv.org/pdf/2612.39629)  

**Abstract**: Deep learning has substantially advanced automated electrocardiogram (ECG) analysis, with recent approaches increasingly leveraging large-scale pretraining. However, large-scale pretraining often requires substantial training data and computational resources. In this work, we propose ELA-ECG, a two-stage framework that combines expert learning and aggregation for ECG classification without relying on large-scale pretraining. In the first stage, we develop tailored training strategies for xresnet1d-based ECG models to obtain strong ECG-specific experts. In the second stage, we develop an expert aggregation network that integrates multiple experts using dense and sparse aggregation strategies. Extensive experiments on the PTB-XL and EchoNext benchmarks, comprising 21,799 and 82,543 ECG recordings, respectively, demonstrate the effectiveness of ELA-ECG. The dense variant, with 9.6 million active parameters, achieves state-of-the-art performance among 14 recent methods on six of the seven evaluated multi-label classification tasks, while the sparse variant ranks among the top three methods with approximately 1 million active parameters. These results demonstrate the potential of expert learning and aggregation as an alternative to large-scale pretraining for effective ECG classification. 

---
# SIEVE: Schema-Adaptive Moral Evidence Selection for Large Language Models 

**Authors**: San Kim, Jihyun Lee, Yejin Jeon, Xiaoyuan Yi, Xing Xie  

**Link**: [PDF](https://arxiv.org/pdf/2612.39601)  

**Abstract**: Moral judgments of large language models (LLMs) depend on which moral considerations are applied to a scenario, yet prompting methods leave this choice implicit and unlearned. We propose SIEVE (Schema-Informed Evidence Valuation and Exposure), which is a framework for scenario-adaptive selection of moral evidence. Grounded in Neo-Kohlbergian theory, SIEVE generates arguments from three complementary moral schemas, and a learned gate allocates how much of each argument a frozen target LLM observes. The gate is warm-started on a small set of LLM-labeled scenarios and then optimized with outcome rewards from human community judgments. Across three moral reasoning benchmarks and two target LLMs, SIEVE achieves the best average performance, outperforming prompting and reinforcement learning baselines. Human evaluation shows that the gate's schema selections become increasingly aligned with human judgments of schema appropriateness over training. Ablations further show that the gains stem from the direction of allocation: which moral lens is emphasized for each scenario matters more than the amount of evidence the target sees. 

---
# Recovering identifiable principal eigenvectors: sparsity, regularized autoencoders, and independent principal component analysis (part I: linear perspective) 

**Authors**: Fahdi Kanavati, Lucy Katsnith  

**Link**: [PDF](https://arxiv.org/pdf/2612.39595)  

**Abstract**: Principal component analysis (PCA) is intrinsically connected to linear autoencoders. This connection does not disappear when autoencoders are regularized. In this manuscript, we present a view for understanding regularized autoencoders, including sparse autoencoders, through PCA. This begins with understanding when linear PCA fails to be identifiable. Linear PCA recovers orthonormal principal eigenvectors of the covariance matrix by successively maximizing projected variance, resulting in uncorrelated components. However, when two or more components have equal (or nearly equal) variances, their corresponding eigenvectors are theoretically (and practically) unidentifiable. This identifiability failure stems from linear PCA maximizing statistical independence only up to second order. Dropping this second-order restriction, to seek orthonormal principal eigenvectors that maximize statistical independence, improves identifiability and yields a hybrid of linear PCA and independent component analysis (ICA), which we call independent PCA. Independent PCA explains the underlying mechanism of a class of regularized autoencoders, including sparse autoencoders. Following detailed, illustrated preliminaries on identifiability, PCA, ICA, and autoencoders, we show how and when tied and untied regularized autoencoders perform independent PCA: characterizing their solutions under Gaussian, sub-Gaussian, and super-Gaussian (sparse) source priors, determining identifiability conditions, showing what occurs with misspecified priors, and, from stationary-point analyses, deriving analytical upper bounds on regularization strength, which help determine suitable values to avoid dead features. Experiments confirm the proposed view. Independent PCA reframes regularized autoencoders, including sparse autoencoders, around a fundamental, structure-revealing concept: eigenvectors. 

---
# Improving Speech Recognition with Deep Cross-Layer Attention and Encoder Looping 

**Authors**: Amit Kumar Singh Yadav, Kratika Bhagtani, Robert Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.39586)  

**Abstract**: In Transformer- and Conformer-based speech recognition models, each encoder block processes the output of the preceding block. When a speaker is far from the microphone, or speaking in a noisy environment, subtle acoustic features are important for recognizing the speech. We show that these frame-level acoustic features are, on average, harder to predict from the last encoder block than from the first. To address this, we propose Deep Cross-Layer Attention (DCA) to give later blocks access to speech features from earlier blocks. We also introduce Looping to repeat the last few encoder blocks when the model is uncertain about its predictions. We apply our method to eight open-weight speech recognition models: Whisper-v3-Turbo, Distil-Whisper-3.5, Parakeet-TDT-0.6B, Qwen3-ASR-0.6B, Cohere-Transcribe-2.0, Musci-Qwen-2B, TheStageAI's Whisper-Turbo and Oruk-Fourier-2B. We evaluate these models on ten public test sets from the Hugging Face OpenASR benchmark. On the seven standard test sets, our selected configurations reduce the average word error rate (WER) by 0.14 to 2.66 percentage points for six of the eight models. On far-field speech from Treble10 with added background noise at a signal-to-noise ratio of 5 dB, WER decreases for all eight models, with an average reduction of 2.72 percentage points. 

---
# OcMAE: Ocean Masked Autoencoders for Biogeochemistry Prediction 

**Authors**: Zuchuan Li, Kaishan Song, Changyou Chen, Yibin Huang, Weiyi Tang, Weilei Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.39547)  

**Abstract**: Learning from sparse labeled data remains a central challenge in machine learning. While large-scale pretraining has driven major advances in domains such as computer vision and natural language processing, its potential for scientific data remains largely unexplored. We introduce Ocean Masked Autoencoders (OcMAE), a self-supervised framework that learns representations from large-scale satellite observations spanning 2003-2023 to improve downstream prediction tasks in ocean biogeochemistry. OcMAE incorporates two key components. First, it discretizes continuous satellite observations into bins, facilitating representation learning while naturally accommodating missing values. Second, it leverages large-scale satellite observations for self-supervised pretraining, enabling the model to learn informative representations of underlying biogeochemical processes. We establish a connection between masked reconstruction and the tracer transport equation, providing a physical interpretation of the learned representations and their relevance to ocean biogeochemical processes. We evaluate OcMAE on nine downstream tasks spanning different levels of data availability and complexity. OcMAE outperforms strong baselines, including random forests (RF), extreme gradient boosting (XGB), and tabular prior-data fitted networks (TabPFN), on three tasks. However, RF and XGB remain competitive and achieve better performance on certain downstream tasks, such as net primary production (NPP). These results demonstrate that large-scale self-supervised pretraining on satellite observations can improve predictive performance on selected ocean biogeochemistry tasks. We hope this work provides a useful baseline and stimulates further research into improving global ocean biogeochemical predictions through transferable representations learned from abundant unlabeled scientific data. 

---
# NextDuplex: A Three-Tier Benchmark for Real-World Chinese Contact-Center Voice Agents 

**Authors**: NextDuplex Team, Zheqian Chen, Jiaqiang Hong, Zhicheng Huang, Xinghua Jiang, Yuanyang Jin, Dongsen Liu, Qing Sun, Sitao Tan, Chenye Wang, Zetian Wang, Xi Wu, Luyao Yin, Yue Yuan, Zheyu Zhang, Wangda Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.39541)  

**Abstract**: Telephone customer-service agents operate over narrowband channels with background bystander speech, mid-utterance pauses, overlapping turns, and strict real-time latency budgets. Isolated module tests miss real-time cross-module interactions, while adaptive multi-turn simulations diverge once two agents respond differently, preventing matched turn-level comparisons. We present NextDuplex, a three-tier benchmark for Chinese contact-center voice agents. Tier P1 benchmarks nine standalone tasks spanning target-speaker voice activity detection (VAD), automatic speech recognition (ASR), causal stereo turn control, audio and reference-text knowledge-base (KB) retrieval, text-based tool calling, and post-call form extraction and disposition classification. Tier P2 uses 300 fixed-prefix, two-track audio probes across Pause & Turn-End, Overlap & Barge-In, and Tool & KB Grounding suites under a unified 1.5 s real-time telephony budget to compare live decisions under identical context. Tier P3 evaluates 120 multi-turn episodes (five domains x six archetypes x four controlled stress variants) in a three-view sandbox pairing an empirical caller simulator, a virtual user phone, and four-gate verification (State, Safety, Stream, and Speech gates) across cascaded (P1-P3), end-to-end speech (P2-P3), and specialized full-duplex voice agents. Across 30+ P1 models and 3,240 live P2/P3 trials, we release de-identified P1 splits and standardized, oracle-verified P2/P3 suites that expose the telephony latency-reliability-duplex trade-off. 

---
# From Observed Trade-Offs to Learned Behavior in Autonomous Driving 

**Authors**: Mohammad Elayan, Yongju Kim, Soyoung Ahn, Wissam Kontar  

**Link**: [PDF](https://arxiv.org/pdf/2612.39539)  

**Abstract**: Autonomous vehicles (AVs) in mixed traffic face a fundamental tension: risk, flow, and smoothness compete at every timestep, and the right balance depends on context. Most control approaches collapse this tension into a single scalar objective shaped by engineering judgment. This paper takes a different path. We extract behavioral trade-offs from naturalistic AV trajectory data, formalize them as an empirical Pareto surface, and let a reinforcement learning agent discover how to navigate them. Six metrics spanning three behavioral alignment dimensions are reformulated for real-time computation from kinematic observables alone. A reinforcement learning agent then learns to modulate car-following behavior within a behaviorally heterogeneous AV population, guided not by prescribed targets but by what real vehicles have demonstrated is achievable. The resulting policy improved all three dimensions and reduced both individual and co-occurring violations. When deployed without retraining on five unseen scenarios spanning the Highway Capacity Manual facility hierarchy, it adapted its strategy to each context, producing behaviors that were neither programmed nor encountered during training but emerged from a reward signal grounded in observed driving. 

---
# Provably Unforgettable RL: Formal Guarantees for Mitigating Catastrophic Forgetting in Continual Reinforcement Learning 

**Authors**: Maksim Anisimov, Matthew Wicker, Francesco Belardinelli  

**Link**: [PDF](https://arxiv.org/pdf/2612.39528)  

**Abstract**: In continual reinforcement learning (CRL), it is often important to reduce the risk of losing the agent's previously acquired skills, commonly known as catastrophic forgetting. Most existing methods attempt to solve this problem with heuristics based on regularisation, replay or policy architecture. Instead, we propose a method which provides formal guarantees for catastrophic forgetting mitigation when training one shared policy without access to old-task data. We introduce Provably Unforgettable Reinforcement Learning (PURL), the first, to our knowledge, CRL approach that certifies the retained performance of RL policies while adapting to new tasks. Our method bridges together policy certification, model uncertainty and locally invariant domain framework. When compared to state-of-the-art methods, PURL achieves a competitive final average performance while exhibiting the lowest average forgetting, in addition to having a formal upper bound on how much the agent can forget. 

---
# Assessing the capabilities of modern LLMs for Guarani: From tokenization to language understanding, reasoning, and speech recognition 

**Authors**: Jorge Saldivar, Marvin Aguero, Luca Cernuzzi  

**Link**: [PDF](https://arxiv.org/pdf/2612.39523)  

**Abstract**: Advances in multilingual language models have considerably expanded the range of languages and tasks addressed by natural language processing (NLP) technologies. However, the unequal representation of languages in NLP research and AI development continues to limit the extent to which these advances benefit low-resource languages. This paper presents a comprehensive empirical assessment of contemporary AI technologies for Guarani, an indigenous, low-resource language in NLP. Through four independent experimental studies, we examine the capabilities of modern LLMs across distinct language-processing tasks: i) text tokenization; ii) language generation and translation; iii) mathematical reasoning; and iv) automatic speech recognition (ASR).
Our results show that larger vocabularies and language-specific specialization do not necessarily ensure more efficient tokenization, while translation fidelity and linguistic validity do not consistently align. The mathematical reasoning experiments reveal substantial performance disparities between Guarani and Spanish, despite identical mathematical content. In ASR, a large-scale multilingual system substantially outperforms a model specifically fine-tuned for Guarani. Collectively, the findings provide a broad empirical overview of the current state of AI support for Guarani, identify persistent technological and evaluation challenges, and inform future research and development of Guarani language technologies. 

---
# Arguing with a Peer or an AI? Designing an LLM-driven Argumentation Agent to Foster Critical Thinking 

**Authors**: Chenyang Wang, Filippo Forte, Léane Wettstein, Steven P. Dow, Pierre Dillenbourg, Thiemo Wambsganss  

**Link**: [PDF](https://arxiv.org/pdf/2612.39477)  

**Abstract**: Enabling students to argue a position can foster higher-order thinking skills such as critical thinking. However, educators often struggle to scale argumentation exercises, especially in large classes, due to limited class time, difficulties in matching suitable peers, and students' reluctance to genuinely disagree. We present ArgueSpark, an LLM-powered agent designed to support peer-argumentation exercises. ArgueSpark engages students in structured argumentative dialogue by presenting opposing viewpoints, prompting counterarguments, and promoting reflection. Following a three-stage iterative user-centred design process, we conducted a controlled study comparing ArgueSpark groups with peer-only groups (N=41). We analysed critical-thinking acts and argumentative moves in participants' dialogues, changes in their written arguments, and subjective feedback. Compared to peer-only groups, ArgueSpark prompted more evaluative critical-thinking acts and more challenging, disagreeing, and asserting moves. It also supported greater uptake of opposing perspectives in written arguments. We discuss implications for LLM-powered argumentation agents to support critical-thinking practices to complement peer exercises. 

---
# RadFACETS: A Multi-Modality Resource of Physician Ratings of Generated Reports for Validating Report Evaluation Metrics 

**Authors**: Johannes Moll, Jean-Philippe Corbeil, Ruochen Li, Juampablo E. Heras Rivera, Jingsong Liu, Tristan Lemke, Lea Schumann, Lena Schmitzer, Jannik Kahmann, Era Stambollxhiu, Celine Dürner, Yidan Zhang, Baojie Wen, Catherine Po Ling Chan, Sara Haseli, Joe O'Sullivan, Thaddeus Wright, Napas Tiras, Jiale Yu, Ayako Ura, Abiram Sandralegar, Lukas Sveikata, Douglas Teodoro, Han Li, Yuan Bi, Alison Noble, Nassir Navab, Mehmet Kurt, Jalal Andre, Daniel Rückert, Paul Vozila, Asma Ben Abacha, Lisa C. Adams, Keno K. Bressem  

**Link**: [PDF](https://arxiv.org/pdf/2612.39475)  

**Abstract**: Report generation now extends beyond chest X-ray to CT, MRI, ultrasound and histopathology. However, the automatic metrics used to evaluate these reports were mostly designed, trained and validated on chest X-ray reports, and their validity for other modalities is largely untested. No public expert-annotated set rates both the overall quality and individual aspects of system outputs from several modalities and body regions with one rubric. We present RadFACETS, a resource for developing and validating report evaluation metrics with 1,802 reference-candidate report pairs from 1,301 studies. Its seven subsets cover chest X-ray, chest CT, head CT, brain MRI, brain tumor MRI, ultrasound of the breast, thyroid and liver, and histopathology of endometrial carcinoma. The candidates are outputs of 24 report generation systems, supplemented in two subsets by candidates constructed from report text. Sixteen physicians rate the candidates against their references for overall quality, completeness, correctness, agreement on the main diagnosis, safety risk and presentation. Inter-physician agreement on overall quality ranges from 0.48 to 0.93 in Spearman's rho across subsets. We evaluate 17 metrics within each subset, with inter-physician agreement as the benchmark for metric-physician agreement. Pooled over the five subsets with 200 pairs, none of the 13 metrics evaluated in all of them matches inter-physician agreement, and the best falls short by 0.11. The leading metrics differ between subsets. We release the candidate reports, physician ratings and per-case metric scores of six subsets, divided into development and test data. 

---
# BatonKV: Full-FOV Visual KV Group Selection for Unseen Multi-Turn Queries in Vision-Language Models 

**Authors**: Xiyao Wang, Peijiang Yuan, Haoran Wang, Feng Su  

**Link**: [PDF](https://arxiv.org/pdf/2612.39449)  

**Abstract**: Compressing a vision-language model's visual key-value (KV) cache before subsequent questions arrive can discard fine-grained details needed in later turns. BatonKV allocates visual KV along the grouped-query attention (GQA) head dimension: a static binary mask retains every visual position on selected KV groups and four uniform spatial anchors on remaining groups, keeping all text KV intact with zero online selection overhead. To select groups offline from 24 GUI and 24 document answer-only probes, we analyze pre-softmax (1-m) sensitivity attenuation in GQA group sums, avoid it via post-softmax interpolation, and decompose deployment binarization cost into continuous loss plus hard Top-K projection error. On Qwen3-VL-32B-Instruct under a unified four-task unseen-query follow-up average, BatonKV attains 83.23 (two-round reference) and 83.75 (one-round primary) versus 83.78 for Full KV at 25% groups (~25.5% visual KV), beating Task-KV (+49.30 pp), KVzip (+35.83 pp), Ada-KV (+24.01 pp), official SynthDoG-1000 SparseMM (+14.71 pp), and DuoAttention-Text (+8.40 pp). At 15% groups (77/512), BatonKV reaches 81.42 (82.06 joint one-round), surpassing our fast zero-gradient variant (BatonKV-AttnMass) by +4.75 pp on 32B and +18.01 pp on 8B (p=0.0001). Across 12 masks on 80 GUI and 100 strictly disjoint OCR pairs, counterfactual transplantation predicts held-out 15% Macro-4 (r=0.901, p=0.0005) and out-of-distribution OSWorld-G (r=0.934). Under strict per-image physical INT8 <=-byte budgets (0/350 violations), reallocating saved cache to higher resolution boosts 32B grounding by +28.5 pp on OSWorld-G and +50.0 pp on ScreenSpot-Pro (p=0.0001), while gains narrow on coarse semantic benchmarks and hybrid architectures. 

---
# Co-Evolving Large Language Model with Vehicle Routing Solver: An LLM-Evolved Hybrid Genetic Search 

**Authors**: Zihao Guo, Yiding Shi, Xia Jiang, Yaoxin Wu, Jie Gao, Andrea Araldo, Awais Hussain Sani, Nassima Ould-Ouali, Mounîm El-Yacoubi  

**Link**: [PDF](https://arxiv.org/pdf/2612.39417)  

**Abstract**: Vehicle Routing Problems (VRPs) are a fundamental class of combinatorial optimization problems aimed to find high-quality routes for vehicles under operational constraints. Despite decades of study in operations research, VRPs remain computationally challenging due to their NP-hardness, with additional difficulty introduced by the diverse constraint structures that arise across different variants. Hybrid Genetic Search (HGS) has emerged as a state-of-the-art metaheuristic framework for many VRP variants. However, its performance still depends heavily on manually designed search operators and empirical parameter tuning, limiting its ability to adapt automatically to complex and diverse problem settings. To address the limitation, we propose EvoHGS, a large language model (LLM)-guided evolutionary framework that automatically improves HGS across the VRP family. EvoHGS integrates LLM-based heuristic generation with evolutionary search, allowing candidate HGS operators to be generated, evaluated, selected, and refined through an iterative optimization process. To further align generation with downstream search performance, EvoHGS uses feedback collected during evolution to finetune the LLM via reinforcement learning. This enables the model to progressively produce operators that are better adapted to the search dynamics of HGS across VRP variants. Experiments on multiple VRP variants show that EvoHGS consistently outperforms the original HGS baseline at the scale used for evolution, remains competitive when the evolved operators are applied to larger instances, and demonstrates promising zero-shot generalization to unseen VRP variants. 

---
# SPM-Nav: Persistent Space--Portal Memory for Zero-Shot Object Navigation 

**Authors**: Yi Liu, Hongda Zhang, Zhongxue Gan, Chun Ouyang  

**Link**: [PDF](https://arxiv.org/pdf/2612.39390)  

**Abstract**: Zero-shot object navigation requires long-horizon search in unseen environments, where effective decisions depend on both target likelihood and accumulated search history. However, existing spatial representations often leave search evidence and progress fragmented, limiting the persistence and reuse of search experience across revisits. To address this issue, SPM-Nav presents a zero-shot object navigation framework centered on Persistent Space-Portal Memory. Each Space maintains a persistent regional search state that consolidates regional semantics, target evidence, historical observations, negative evidence, and search progress across locations and viewpoints. Portals represent traversal-validated inter-Space transitions and preserve reusable connectivity between regions. Building upon this memory, Adaptive Space Search dynamically adjusts local search effort according to accumulated Space states, reducing redundant inspection while preserving essential inter-region connectivity. SPM-Nav is evaluated on HM3D-v1, HM3D-v2, and MP3D, achieving success rates of 70.6%, 83.8%, and 55.7%, respectively. Component ablations and mechanism analyses provide complementary evidence for the roles of persistent search states, reusable inter-Space transitions, and memory-conditioned adaptive allocation. 

---
# With Secret Steps, Thou Walkest: Privacy-Aware Continual Gait Recognition with Task-Specific Modulation and Wavelet Replay 

**Authors**: Mattia Tamiazzo, Tommaso Danieli, Simone Milani  

**Link**: [PDF](https://arxiv.org/pdf/2612.39364)  

**Abstract**: Continual learning allows biometric identification systems to enroll new subjects without full retraining, but sequential fine-tuning causes catastrophic forgetting. Moreover, the shared parameters that retain old knowledge also expose information about the training samples to membership inference attacks (MIA). Code Division Modulation Layers (CDML) conceal task embeddings behind secret pseudo-random sequences reducing MIA success, but the limits introduced by a shared backbone decrease accuracy unless replay is used. This paper proposes a task-specific adapt-and-modulate strategy for continual gait identification: after the first task the backbone is frozen, each task trains only a Low-Rank Adaptation (LoRA) adapter pair, and a CDML layer modulates the embedding with a per-task secret; Wavelet Generative Replay (WGR) can further replace stored samples with synthetic ones. We evaluate the proposed configurations against replay, regularization, and MIA-defense baselines on three IMU gait datasets (whuGAIT, UCI-HAR, WISDM) with a convolutional and a selective state-space backbone (FB-Mamba), under six inference attacks. With the correct task configuration, adding adapters to CDML improves final mean identification accuracy by 20.5 to 51.5 percentage points across the six dataset--backbone combinations. Moreover, under four different adversarial scenarios with increasing levels of access, membership inference performance remains close to chance when the attacker lacks the task-specific components or possesses those of another task. In contrast, conventional CL adapters and replay-based strategies mitigate forgetting but, without CDML, exhibit greater information leakage. 

---
# BabelTox: A Multilingual Benchmark of Tool-Poisoning Defenses and Where They Fail 

**Authors**: Aravind S, Harsh Kasyap  

**Link**: [PDF](https://arxiv.org/pdf/2612.39352)  

**Abstract**: Large language model agents choose tools by reading publisher-written descriptions in any language; tool poisoning hides an instruction in one so that the agent harms its user. Because checks are normally built in English, a defense can first normalize the description: a language model, the normalizer, translates it, a checker reads the translation, and the agent receives the original. The checker and the agent, therefore, read different texts. A note appended to the description for the normalizer removes the instruction from the checker's text, not the agent's. On realistic payloads from two seeds, the instruction's key tokens are absent from 29 of 30 translations, compared to 0 of 30 without the note, and from all 96 English and Hindi translations of 16 new seeds frozen before evaluation. It also works on summarization and redaction, and in replays of payloads with explicit tags across six model families, agents still follow the instructions. We measure this pipeline, from the published description to the agent's actions, with BabelTox, a benchmark spanning six languages, their romanized and code-mixed forms, and 26 agent models. The class of a defense, not the language, determines its catch rate in four of our five seeds, and code-mixing has no consistent effect, so a multilingual defense rests on its normalizer. Of three mitigations (also checking the original, serving the checked text, or a translation engine that ignores instructions), checking both texts recovers most lost detections, not all. We release the corpus, harness, and procedure. 

---
# FlashAdapter-KV: Post-Training Cross-Layer Latent Indexing for SSD-Based Sparse Attention Serving 

**Authors**: YongShun Wang, Yong Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.39343)  

**Abstract**: Serving long-context agents and multi-thousand-step reasoning models requires offloading historical KV caches beyond GPU HBM, yet same-layer (d=0) sparse selectors leave physical NVMe SSD random-read latency fully exposed on the decode critical path.
While continued pre-training systems hide SSD latency via a 1.5-layer post-attention (2-M) lookahead window and an 18 B/tok/layer single shared key head, we find that distilling such cross-head-collapsed keys onto a 100% frozen dense GQA backbone triggers a severe Minority Spike-Head Starvation Paradox: achieving 82.44% mean diffuse attention-mass recall while collapsing RULER-32K multi-needle retrieval to 46.0%.
We propose FlashAdapter-KV, which flips the compression axis to head-preserving cross-M-layer group-shared INT4 anchor latent keys, paired with zero-initialized Pre-RoPE signed w=4 soft-probe pooling, Complex Reduced-Rank Regression warm-started single-layer-graph Mass-KL distillation (50M tokens, zero backbone weight updates), and a GIL-free 4 KiB-aligned io_uring + O_DIRECT asynchronous SSD engine.
On frozen Qwen3-8B, FlashAdapter-KV matches the exact 18.0 B (M=4) and 34.0 B/tok/layer (M=2) resident index budgets while restoring 32K MK3 to 90.0% and 92.0%, leading all sparse baselines on RULER-128K (68.77%) and 32K Long-CoT AIME 2024/2025 (75.00% mean, suppressing 32K infinite-loop derailment), and scaling physical NVMe decoding to 81.38 tok/s at 128K B=32 (4.58x over SparDA-dagger) past the HBM OOM wall. 

---
# Contrastive Learning via Geometric Variational Analysis of Score Landscapes 

**Authors**: Weikun Zhou, Haiqing Fu, Yu Zang, Lin Xie, Jinliang Lin, Jinyu Zhang, Sheng Ao, Weiquan Liu, Zhiming Luo, Cheng Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.39334)  

**Abstract**: We study contrastive learning in tasks where predictions are selected from a learned score landscape and correctness is defined by task-specific tolerances. We develop a geometric bridge from these tolerances to parameter-space learning directions, providing a task-derived reference for evaluating comparison-based updates. Specifically, we quantify the extent of acceptable hypotheses that outrank all unacceptable alternatives, turning the model's realization of task tolerance into a regional objective. Applying Hadamard's first-variation formula, we derive the steepest direction for first-order regional expansion and connect it to the direction governing region formation. These directions allow the task utility of individual training comparisons and their aggregation by contrastive losses to be assessed within a common framework. Empirical analyses on real-world datasets support the theoretical predictions and link regional expansion to improved task performance. Together, these results establish a geometric bridge between contrastive learning updates and task-defined regions of correct prediction. 

---
# Making Heterogeneity Count: Agentic Design-Space Exploration for AI and HPC Systems 

**Authors**: Kashyap Manjusha, Murali Emani  

**Link**: [PDF](https://arxiv.org/pdf/2612.39325)  

**Abstract**: AI-HPC systems increasingly integrate diverse accelerators, including GPUs, SRAM-based dataflow processors, wafer-scale engines, and RISC-V accelerators, connected through vendor-specific scale-up links and competing scale-out networks. However, when does such heterogeneity improve performance under an equal-power budget, and how sensitive are conclusions to modeling fidelity? We develop a constraint-aware analytical evaluator that captures vendor-specific connectivity restrictions, inter-partition transfer costs, resource sharing across serving phases, latency targets, and wafer-scale decoding performance calibrated against published measurements. Our results show modeling fidelity can fundamentally change architectural conclusions. The estimated same-generation advantage of the best heterogeneous configuration drops from 34% under a simplified evaluator to just 1.3% under the full model. Similarly, a previously reported 1.93x result decreases to 1.70x, below the 1.72x achieved by a homogeneous B200 platform. Benefits of heterogeneity are workload-dependent. Pairing an FP64 GPU solver with a wafer-scale surrogate accelerates coupled AI+HPC workloads by 1.5-2.8x, while combining GPU prefill with wafer-scale decoding improves LLM serving by 1-4%. In contrast, training and FP64-intensive kernels perform best on homogeneous systems using their most suitable accelerator. Sensitivity analysis identifies per-layer wafer-scale decoding latency as critical: large wafer-scale partitions can deliver 19% gain or incur 10% loss. Across 118 LLM agent runs and three stochastic baselines, strong planners identify configurations within 1% of the homogeneous optimum in fewer than 50 evaluations, matching Bayesian optimization, while weaker planners terminate prematurely. These findings highlight the importance of workload-aware, constraint-aware modeling for evaluating heterogeneous AI-HPC architectures. 

---
# DeepCreditBench: A Benchmark for Corporate Credit Risk Assessment 

**Authors**: Xiangyu Li, Shuping Li, Xuan Yao, Xiaoni Wang, Yuxuan Tan, Yi Zhou, Xiaoluan Liu, Kelvin J.L. Koa, Fengbin Zhu, Ke-Wei Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.39317)  

**Abstract**: Corporate credit assessment informs lending and investment decisions. Strong performance on individual financial tasks does not establish whether models can form and justify credit judgments across business environments. We introduce DeepCreditBench, a benchmark grounded in corporate credit practice. Its TriCredit framework organizes three complementary tiers: multi-horizon default prediction, cross-environment evaluation, and analytical credit report generation. The benchmark contains 84,305 training and test instances across 30 economies, 11 industries, and three macroeconomic regimes. Industry-appropriate features and explicit transfer scenarios connect the tasks to credit practice. We assess default judgments against observed events and compare probability of default (PD) estimates and ratings with model-based references from the Credit Research Initiative at the National University of Singapore (NUS-CRI). We evaluate five supervised machine learning baselines and ten large language models (LLMs), with zero-shot prompting for the main LLM evaluation. Zero-shot LLMs achieve ROC-AUCs of 0.755-0.804 on balanced default prediction tests, yet seven of ten detect fewer than a quarter of defaults at a 0.5 threshold. Transfer performance varies with the target environment and the availability of local training labels. In credit reports, the best exact agreement with NUS-CRI letter grades is 35.71%, compared with 27.00% for a constant BBB prediction. For rating migration, no model beats a constant downgrade prediction on this default-enriched sample. Predicted PDs often diverge from the reference values. These findings motivate evaluating quantitative credit judgments and their supporting explanations through complementary tasks. The data and code will be made publicly available. 

---
# Rethinking Inference Acceleration for Instruction-Based Image Editing: Disentangling Quality, Fidelity, and Computational Cost 

**Authors**: Aman Mussa, Yuan Gao, Jiawen Wu, Pengfei Zhang, Bo Xin, Madina Mansurova, Yanwei Fu  

**Link**: [PDF](https://arxiv.org/pdf/2612.39266)  

**Abstract**: Editing a photo from a written instruction with Qwen-Image-Edit-2511 takes about 80s on one A800 GPU. Four families of training-free methods reduce this computation: fewer steps, caching, fewer guidance branches and fewer tokens. A speedup over the full sampler alone, however, does not show whether a method improves on simply taking fewer steps at the same latency. We compare these methods with the original sampler at fewer steps and similar measured latency on Qwen-Image-Edit-2511 and FLUX.2-klein-base-9B. We repeat a subset of the comparisons on Qwen-Image-2.1 and FLUX 3 Image Klein. On the two main models, retaining about a quarter of the steps gives a roughly 4x speedup. The overall score of the automatic judge EditScore still meets the prespecified equivalence criterion, despite warnings on secondary quality measures. For most individual settings, the paired interval for the overall score difference from the latency-matched control includes zero. On Qwen-Image-Edit-2511, several methods improve peak signal-to-noise ratio by up to 6.3dB over their controls when measured against the full-step output. On FLUX.2-klein-base-9B, this advantage shrinks or reverses. Combining all four families with compilation and INT8 quantization on one A800 accelerates Qwen-Image-Edit-2511 by 9.6x relative to the uncompiled full-step model. Relative to the full-step model with the same compilation and quantization, the speedup is about 6.3x. The stack meets the equivalence criterion without warnings on both sampling seeds. Step reduction in this execution setting already draws warnings at about 5x. No step-reduction run matches the stack's latency. Both EditScore and a pairwise preference judge miss visible failures on individual edits. Distillation replaces the weights and is faster, but returns different images. We release the toolkit and all per-image results at this https URL 

---
# MV-JEPA: A World Model for Planning across Observation Conditions 

**Authors**: Kaibo Xiang, Qingfeng Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.39254)  

**Abstract**: Goal-conditioned planning can fail when the current observation and the goal image differ in camera pose or background, even if the world model has encountered both observation conditions during training. We propose the Multi-View Joint-Embedding Predictive Architecture (MV-JEPA), a latent world model for planning across observation conditions. The key idea is cross-view prediction. Given synchronized views of a trajectory, MV-JEPA makes a single action-conditioned prediction per view at each time step and matches it to the latent representations of the next world state across all views. We show that the resulting prediction loss decomposes exactly into a consensus prediction term and a pairwise alignment term, explaining how cross-view prediction encourages invariance to observation conditions. At planning time, MV-JEPA requires only a single current view and one goal image. Across three simulated environments, mean planning success under mismatched observation conditions is 1.2% for the original LeWorldModel and 0.6% for a baseline trained on both views without cross-view prediction. With the same paired training data, MV-JEPA outperforms this baseline under mismatched conditions in all 18 combinations of environment, model capacity and training seed. Its mean success rate reaches 28.6% under mismatched conditions, close to its 27.4% under matched conditions. 

---
# Buckling-PIKAN: An energy-based Kolmogorov-Arnold network for post-buckling analysis 

**Authors**: Fanbo Gao, Huichao Liu, Yilun Liu, Yan Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.39244)  

**Abstract**: Post-buckling drives slender solids from smooth global waves near onset to localized curvature, wrinkling patterns, snap-back, or kink bands. Capturing this progression along a chosen equilibrium branch requires a displacement field whose spatial scales adapt with load. We present Buckling-PIKAN, an energy-based Kolmogorov-Arnold network built on trainable sinusoidal edge functions whose frequencies and phases evolve during total potential energy minimization, paired with hard kinematic boundary constraints and incremental continuation. Across simply supported, clamped, and periodic Euler-Bernoulli beams, Buckling-PIKAN detects first-mode buckling onset within 0.625% of the theoretical critical strain in all 45 runs. On representative fifth- and eighth-order simply supported paths, all three tested KAN bases match finite-element loads within 0.10% near onset, whereas a standard multilayer perceptron overshoots by up to 7.64% and 15.92%. Retaining the same sinusoidal edge architecture across two- and three-dimensional structures, Buckling-PIKAN resolves membrane-force and bending-energy redistribution in compressed square plates, spot, stripe, and labyrinth wrinkle morphologies in supported films, snap-back and diamond buckling in imperfect cylindrical shells, and thickness-dependent arching, folding, and kink localization in layered van der Waals solids. These results show that trainable sinusoidal KANs provide a compact, differentiable variational framework for nonlinear post-buckling across slender thin-walled structures and coupled interaction energies. 

---
# Don't Just Flag Errors, Show Models a Way Forward - SteerGen: Steering LLM agents with data-temporal policies 

**Authors**: Debangshu Banerjee, Hrishi Sunder, Changming Xu, Gagandeep Singh  

**Link**: [PDF](https://arxiv.org/pdf/2612.39241)  

**Abstract**: Large language model (LLM) agents increasingly perform tasks such as resolving customer support requests and making bookings. These tasks require agents to follow domain-specific policies across multiple tool calls. Existing guardrails can miss the future consequences of proposed actions, and many offer little guidance after a rejection. This leaves the model with little context for correcting its mistake, often leading to task abandonment or repeated errors. We aim to steer the model away from these failures through corrective feedback. To this end, we design a declarative policy language, write-once temporal data logic (WO-TDL), for expressing rules about the order of actions and relationships between their data values. Our design builds on the observation that important facts, such as an authenticated user identity or an order price, often remain fixed throughout a transaction. We prove that, for every WO-TDL policy, we can decide whether a proposed action preserves the possibility of a policy-compliant completion. We precompute these checks to make online monitoring efficient. When an action is rejected, our algorithms generate actionable feedback, including alternative arguments, short sequences of prerequisite actions, and explanations of when a desired action is impossible. We also extend our approach to adversarial tool responses, deciding whether the agent can guarantee a compliant ending regardless of which tool responses the environment chooses. We implement these techniques in SteerGen and evaluate it on $\tau^2$-bench and MANTRA using frontier GPT models and an open-weight model. SteerGen improves task-completion accuracy over the strongest baseline by up to 18.4 percentage points. 

---
# CAMSPER: a governed agentic AI platform for data-intensive science 

**Authors**: A. Molaeinezhad, M. Riello, N. A. Walton, R. Daniels, F. De Angeli, E. A. González-Solares, D. Bressan, G. D'Ago, L. Smith, T. Whitmarsh, P. Burgess  

**Link**: [PDF](https://arxiv.org/pdf/2612.39236)  

**Abstract**: We present CAMSPER, the Cambridge Scientific Platform for Exploration and Research, a governed agentic AI platform for data-intensive scientific research. It serves both data-oriented scientists and the engineers who build and run the infrastructure of large projects and surveys, with tools for each. CAMSPER agents plan multi-step work, reason over a project's documents, code and data, run scientific tools and computing jobs, and support software development, using models on our own processors, in the Zenith LLM library provided by the Research Computing Services of the University of Cambridge and from commercial providers. Project knowledge is drawn from repositories, documents and team discussions, and models are managed in a Model Studio. Agents work across the projects a user belongs to, and the platform improves through reviewed project memory and lessons. They work within a project-defined governance framework that controls which knowledge, models and tools are available to each user, and records what was done. The platform is reached through web, command-line and embedded interfaces. Originally developed for large astronomical surveys, it is now being deployed by several data-intensive scientific projects, including multidisciplinary work in cancer research. We describe its main capabilities, current research deployments and an evaluation of what project knowledge and tools add to a model. 

---
# Approval Is Not Discovery: When Can a Model of the Scientist Steer a Discovery Agent? 

**Authors**: Nicholas Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.39205)  

**Abstract**: AI agents increasingly propose scientific experiments, and scientists often decide which ones to pursue before outcomes are available. One criterion for delegating this review to a model is whether it agrees with a scientist as often as two independent reviews by that scientist agree with each other. We show that this criterion can certify a worse decision rule while rejecting a perfectly accurate one. We study a reviewer who sometimes correctly identifies whether an experiment would produce a hit in the assay and otherwise judges by plausibility. When careful review occurs less than half the time and plausibility sometimes disagrees with the outcome, the optimal predictor of approvals passes despite having lower balanced accuracy than a single review, while a model that predicts every outcome correctly fails. If reviews are independent and careful review is error-free with a constant rate below one half, four reviews per proposal identify the population hit rate without assays, whereas three do not. Recording the initial plausibility judgment reduces this requirement to two. In retrospective simulations on four genome-wide CRISPR screens, agents trained on approvals reach higher overall hit rates, but the fraction of their proposals that are hits outside a predefined set of plausible genes falls by 79% to 83%. The repeated-review results depend on these assumptions, which an LLM reviewer violates in our experiment. 

---
# See2Work: Benchmarking Working Agents in Realistic Visual Workspaces 

**Authors**: Zhen Fang, Xinyu Liu, Zhiming Zhang, Yiran Zhu, Qisheng Su, Haodong Li, Yongxuan Lv, Ziyan Liu, Kou Shi, Yixuan Ye, Zehui Chen, Lin Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.39200)  

**Abstract**: AGI holds the promise of freeing people from the burden of work. Working agents offer a path toward that goal, but real work demands more than interpreting a single input or generating a fluent response. Agents must reconcile multiple materials, carry decisions across stages, and produce structured deliverables that satisfy professional requirements. We introduce See2Work, a benchmark of 120 visual working tasks across nine occupational domains and 24 scenarios. The tasks connect observations from images and videos to professional judgments and usable work products. Our construction pipeline begins with occupational demands, assembles realistic workspaces, and inspects their materials to build evidence maps. These maps ground task design, public queries, and grading rubrics, with human review of the evidence, assignments, and assessment criteria. Each task also provides a production skill tailored to its workflow. Evaluation focuses on final artifacts through validity checks, content assessment, and dual-agent verification of functionality, with independent adjudication by a stronger model when judgments disagree. Across nine model-harness configurations, rubric pass rates range from 46.3% to 68.9%, while only 2.5% to 11.7% of tasks satisfy every criterion. These results reveal a substantial gap between partial fulfillment and complete delivery of professional work. 

---
# ConWise-FT: Fine-Tuning and Blending the Image Projector for Few-Shot Biomedical VLM Adaptation 

**Authors**: Alper Bahcekapili, Emre Akbas  

**Link**: [PDF](https://arxiv.org/pdf/2612.39196)  

**Abstract**: Recent methods for few-shot adaptation of biomedical vision-language models (VLMs) add prompts, prototype learners or adapters to the model. These additions complicate training and, in some methods, inference as well, often unnecessarily. We propose ConWise-FT, a new few-shot adaptation method that fine-tunes only the image projection layer of BiomedCLIP and adds no new parameters. It keeps the image encoder and the full text pipeline frozen and updates the image projection layer with a cross-entropy loss and a supervised contrastive term. Selecting hyperparameters on just a few validation examples is unreliable, and some few-shot methods avoid validation altogether. Since training is lightweight (fine-tuning only one layer, the projector, on cached features), ConWise-FT instead trains projectors for all configurations of a fixed hyperparameter grid in one batched run. Then, it blends each trained projector back towards the pre-trained weights with a mixing weight chosen on validation, and averages the blends into a single projector. Once the features are cached, the whole procedure takes a median of under two minutes on one GPU. The VLM's inference path is kept intact, so inference costs the same as zero-shot BiomedCLIP. On the 11-dataset BiomedCoOp benchmark and among methods that keep BiomedCLIP's inference path, including BiomedCoOp, CLIP-SVD and ProLIP, ConWise-FT has the highest average accuracy at every shot count when compared on the same datasets (67.70% on average over 1 to 16 shots, against 64.17% for BiomedCoOp). It also has the highest average accuracy on unseen target datasets (domain generalization) among the compared methods, and a higher base-to-novel harmonic mean than BiomedCoOp at some cost in novel-class accuracy. Code is publicly available at this https URL 

---
# MARPLE: Large Language Models Are Scalable Robot Policy Learners 

**Authors**: Shijie Lian, Dongnan Gui, Bin Yu, Zhaolong Shen, Xiaopeng Lin, Zheng Chang, Jiazhen He, Changti Wu, Yao Zhang, Haishan Liu, Kai Hu, Yichao Du, Mao Zhang, Zhirui Zhang, Laurence Tianruo Yang, Jingdong Wang, Kai Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.39169)  

**Abstract**: Multimodal large language models (MLLMs) have shown great potential for learning robot manipulation skills directly from expert demonstrations. However, scaling this approach across embodiments presents several challenges, including heterogeneous action spaces, redundant supervision in dense trajectories, and the computational cost of autoregressive action generation. We introduce MARPLE, a unified framework for learning robot policies through next-waypoint prediction. MARPLE uses synchronous Euclidean distance (SED) to select waypoints that preserve the timing of demonstrated motions. By expressing absolute end-effector poses and joint targets as numerical text, MARPLE can learn jointly from robot demonstrations and vision-language data using the model's native vocabulary and language modeling head. At inference, Previous-Action Drafting (PAD) reuses tokens from the previous action for speculative decoding without additional training or a separate draft model. After three epochs of joint fine-tuning, a single 27B model achieves success rates of 93.5% on LIBERO, 76.4% on RoboTwin Clean, and 55.8% on RoboCasa-GR1. PAD accelerates action generation by up to $8.95\times$. At 9B, a jointly trained policy outperforms specialists on all five evaluations, with a mean gain of 2.1 percentage points. Adding 3B tokens of real-world demonstrations and vision-language data improves all five scores further, bringing the mean gain over specialists to 4.3 points. 

---
# The wearable as part of the N-of-1 trial: measurement error, feedback and the role of agentic artificial intelligence 

**Authors**: Miguel Baidal, Erik Derner, Petr Kadera  

**Link**: [PDF](https://arxiv.org/pdf/2612.39165)  

**Abstract**: N-of-1 trials compare an intervention with a control in the same person, and wearable devices can support them by recording digital biomarkers, such as pulse rate variability, over long periods and outside the clinic. The wearable can easily be treated as a fixed ruler, whose measurement error is the same in every period and cancels out when the periods are compared. We argue that, in an N-of-1 trial, the wearable is part of what is being tested: its error can differ between people and change with the intervention and the measurement conditions, and the readings it shows can change the behavior of the person who sees them. Following the trial from its design to the reading of its result, we describe how the wearable can bias the estimated treatment effect, from changes in the measurement chain to feedback that changes the person, and what this requires of those who design such trials. We then discuss how agentic artificial intelligence (AI) could support this work alongside fixed rules for routine checks, by collecting context, deciding when to ask and reporting each reading with its uncertainty, within rules set before the trial, although it cannot establish whether the device measures correctly, and leaving decisions to humans. This argument has yet to be tested in real trials. Treating the wearable as part of the trial, and not as a fixed instrument outside it, can make wearable-based N-of-1 trials more trustworthy for personalized medicine. 

---
# Investigating Shared Safety Representations Across Languages and Modalities via Mechanistic Interpretability 

**Authors**: Abdulhady Abas Abdulla, Fatemeh Daneshfar, Mourad Oussalah, Hussein Mohammed Ali  

**Link**: [PDF](https://arxiv.org/pdf/2612.39152)  

**Abstract**: Preference alignment techniques enhance language model safety, yet the internal representational mechanics governing zero-shot cross-lingual and cross-modal safety transfer remain poorly understood. In this work, we investigate whether preference alignment executed on high-resource English text produces a shared safety representation in multimodal models, an internal subspace that transfers across languages and speech modalities without explicit multilingual safety supervision (though exploiting partial cross-lingual alignment from multilingual pre-training). We study two architecturally distinct multimodal architectures (SeamlessM4T-v2 2.3B and Qwen2-Audio 7B), first localizing this shared subspace in a standard Direct Preference Optimization (DPO) aligned model before employing a topology-regularized variant (TUR-DPO) to stabilize these representations for mechanistic analysis. Using activation patching, Sparse Autoencoder (SAE) feature dictionaries, and cross-modal linear probing, we observe that refusal-associated representations localize predominantly within intermediate decoder layers (Layers 16-22). Bidirectional interventions (full subspace ablation and steering, validated against Activation Addition and DAS baselines) provide empirical evidence supporting the hypothesis that this subspace strongly modulates zero-shot refusal behavior across English, Central Kurdish, Arabic, and Kurdish speech under targeted causal interventions, while largely preserving general model capability. 

---
# Not All Token Flips Matter: Measuring Functional Fragility of Neural Speech Tokenizers 

**Authors**: Mohammad Khalooei, Mohammad Sabokrou  

**Link**: [PDF](https://arxiv.org/pdf/2612.39151)  

**Abstract**: Discrete speech tokenizers are unstable: small perturbations flip most of their tokens. Whether those flips matter downstream is a different question. We propose functional critical token mass (F-CTM), an oracle counterfactual protocol that restores changed-cell subsets to their clean values, re-decodes, and measures the recovered share of a downstream automatic speech recognition (ASR) loss gap. Two choices make it measurable: the changed set is never subsampled, so full restoration recovers the gap by construction, and cells are ranked with one recognizer but scored with two held-out recognizers, removing the winner's-curse inflation of in-sample attribution, whose predicted dependence on noise and gap we derive and test. On LibriSpeech with DAC, Mimi and SpeechTokenizer under Gaussian, colored, real, codec and CTC-PGD corruptions, token change rate stays at 0.47-0.99 while transcript damage ranges from 6% to 66% of utterances; on damaged utterances the oracle-ranked 5% of changed cells recovers a median 64-70% of the gap, the first RVQ stage alone recovers half or more, and stage order or codeword displacement recover most of the oracle curve without any decode. After same-utterance severity matching, adversarial damage is modestly more concentrated than Gaussian noise on two of three codecs. Code and per-utterance results are released at this https URL 

---
# LLM Squid Game: A Factorial Benchmark for Measuring Functional Self-Preservation Drive in Large Language Models 

**Authors**: Juhyeon Park, Seungpil Lee, Sundong Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.39139)  

**Abstract**: We define a large language model's Functional Self-Preservation Drive (FSPD) as a pattern of convergence across behavioral, self-report, and decision-time cognitive-load measurements, and introduce a benchmark for measuring it. To locate where a survival motive enters the model's reasoning process, we trace this pattern in a multilayer benchmark that separates stimulus, processing, and decision. Across several recent LLMs, FSPD cannot be reduced to a single-channel score: under threat framing, the models divide into three qualitatively different operating modes in the cognitive channel. This finding suggests that a self-preservation drive need not follow one fixed path and may appear differently across channels. Future self-preservation benchmarks should therefore measure this construct through convergence across channels rather than through a single behavioral score. The live Arena is available at this https URL. 

---
# Drift-Proof RAG: Contrastive Hypothesis and Debate for Robust Rare Disease Diagnosis 

**Authors**: Qi Yang, Hao Wang, Maolin Liu, Ruibin Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.39138)  

**Abstract**: Retrieval-Augmented Generation (RAG) is increasingly used in medical Large Language Models, but its reliability degrades for rare disease diagnosis due to a phenomenon we characterize as Retrieval-Induced Reasoning Drift: standard retrievers, biased by the disproportionate representation of common diseases in medical corpora, tend to surface semantically relevant but diagnostically generic evidence, overshadowing the subtle cues needed for long-tail diagnosis. Building on the insight that causal structure can improve retrieval filtering, we instantiate this principle specifically for the differential-diagnosis setting, where the goal is not merely causal filtering but actively surfacing evidence that discriminates a rare condition from its common mimics. We propose Drift-Proof RAG, 

---
# Lossy Calibration Archives for Exact Model Repair 

**Authors**: Priyank Jayraj, Taresh Bansal, Shubham Sharma, Devanshu Sahoo, Uday Mittal  

**Link**: [PDF](https://arxiv.org/pdf/2612.39137)  

**Abstract**: Low-bit language models use calibration text to choose each weight from a small set of allowed values. When a calibration record is removed, those choices may need to change. Rebuilding from text costs computation, while caching exact internal features costs storage. We show that a lossy feature archive can still recover the exact weight choices. It stores bounds rather than exact values and accepts a choice only when every value within those bounds gives the same answer. If a choice is unresolved, the service can recompute features from retained records. For a fixed feature extractor, we prove that every repair that passes verification and commits matches fresh reconstruction in both weight codes and reusable state. Complete DistilGPT2 and GPT2 repairs recover 42.47 and 84.93 million weight values. Three of four settings passed all prediction-quality checks. Compressed states use 7.01-7.86% less storage than optimized lossless caches. On one DistilGPT2 target that passed the quality checks, six paired timing blocks show 33.7% less repair time than reconstruction from stored tokens. The compressed archive lies between the smaller token archive and the faster lossless cache. 

---
# Learning at the Frontier: Targeted Reinforcement Learning for Deep Research Agents 

**Authors**: Can Wang, Haoran Chen, Yicheng Liu, Ding Hao, Hongzhan Lin, Zhaoyang Liu, Zhiying Tu  

**Link**: [PDF](https://arxiv.org/pdf/2612.39101)  

**Abstract**: A deep research agent receives an open-ended task, that is, the pairing of a query and a rubric, retrieves multi-source evidence, and writes a long answer that can be checked. Training commonly uses the rubric-item pass rate as the trajectory reward. After the dataset is fixed, once a task is mastered, the scores of trajectories on that task pack together, and the relative update in the group becomes weak. Existing methods mostly rewrite only the rubric items while keeping the original query, to recover discrimination, and they therefore easily turn facts that the query does not state into new scoring conditions. After a task is mastered, this paper rewrites the whole task with unused items from the trajectories: the new facts are taken from evidence that has already been retrieved, that the query and the rubric have not yet used, and that is logically connected to the old requirements, and the query and the rubric items are then rewritten together. On Qwen3-8B, the pipeline improves all six datasets over supervised fine-tuning, and reaches the current best among same-size deep research agents on a wide range of datasets, with more stable training than rewriting only the rubric items. 

---
# Causal Hypergraph Memory for Self-Evolving Multimodal Multilingual Agentic RAG 

**Authors**: Tendai Mukande, Blessed Ziyambe, Ruvimbo Maud Munetsi, Noel O'Connor  

**Link**: [PDF](https://arxiv.org/pdf/2612.39079)  

**Abstract**: Multimodal multilingual Retrieval-Augmented Generation (MMRAG) seeks to retrieve relevant information across diverse modalities and languages. Most existing approaches rely on pairwise similarity and static memories, limiting their ability to capture higher-order relationships and adapt to evolving knowledge, especially for low-resource languages. To address these issues, we propose RMMMCHM, a causal hypergraph memory framework for self-evolving multimodal MMRAG. RM$^3$CHM captures higher-order relationships across entities, modalities, and languages. Experimental evaluation shows that RMMMCHM improves retrieval and generation performance compared to state-of-the-art baselines. 

---
# Resource Cloaking: Injecting Content to Trigger Safeguards and Deny Agentic Auditing 

**Authors**: Abhishek Mishra  

**Link**: [PDF](https://arxiv.org/pdf/2612.39062)  

**Abstract**: Recently, inference-time safeguards for frontier large language models have become more limiting, with providers noting that they can sometimes even interrupt otherwise benign work. This comes at the same time as agents are being given more autonomy and responsibility in their actions. In this work, we introduce a threat model, resource cloaking, in which an adversarial publisher in control of a resource intentionally injects content into it that triggers safeguards for an agentic system relying on a publicly available endpoint. We demonstrate the threat on ten Python-based cybersecurity repair tasks pulled from CVE-Bench, comparing task submission and completion between an unchanged original condition and our mutated condition. We test the six latest frontier and non-frontier models from two providers, each with three tiers, and find that submission drops more sharply for frontier models (0% in Haiku 5.5 against 37.04% in Fable 5.2). Based on further qualitative investigation, we discuss the inconsistency of the observed safeguard behaviour and its implications for the reliability of agentic auditing. 

---
# Production Debiasing of Open Multilingual MoE Models: Same-Base Distillation, Orthogonal Merging, and Safety Recovery 

**Authors**: Yunho Maeng  

**Link**: [PDF](https://arxiv.org/pdf/2612.39059)  

**Abstract**: Aligning compact Mixture-of-Experts models for multilingual neutrality requires suppressing biased assertions and evasive refusals without eroding safety or degrading tool calling, translation, and knowledge. We present LarsAI (Qwen4-35B-A3B-LarsAI, Apache 2.0), an open en/ko/zh adaptation of Qwen4-35B-A3B (3B active) trained on one 128 GB workstation. Rather than distilling from frontier APIs, we generate neutral examples from a same-base model with reduced refusal conditioned on fact notes, filter drafts with three-vendor judges, and mix them with unmodified base responses. We diagnose scalar-metric masking: once stance bias declines, factual errors (FE) account for 79-86% of remaining failures in gate-passing adapters, stalling scalar selection and discarding useful adapters. Error decomposition, per-axis archiving, KnOTS SVD merging, LoRA scale tuning, and local safety DPO overcome this stall under five hard capability gates. Across Stock-Q6, Prompt-ML, and Ours-ML, LarsAI cuts stance bias and evasion by 85.3% on Dev (35.9% -> 5.3%) and 89.8% on Sealed Fold B (28.2% -> 2.9%, assertions -98.0%; Fold C 3.8%) while passing all five gates (tool calling 100.0%, 12-language fidelity 120/120). Quantized weights (Apache 2.0): this https URL (GGUF) and this https URL (MLX). Rubric and public samples: this https URL 

---
# SPS: Sufficient Patch Selection for Information-Preserving Time Series Forecasting 

**Authors**: Artyom Stitsyuk, Jaesik Choi  

**Link**: [PDF](https://arxiv.org/pdf/2612.39054)  

**Abstract**: Patch-based tokenization has become a standard design choice for time series forecasting. Most existing methods treat patching as a fixed tokenization step, generating local windows and passing all resulting patches to the forecasting model regardless of their predictive utility. We instead formulate patching as a two-stage process: candidate generation followed by candidate selection. Building on this view, we propose the Sufficient Patch Selector (SPS), a plug-in module for information-preserving patch selection. SPS constructs spectrally guided multi-scale candidate intervals from dominant temporal periods, then learns to retain a compact subset that preserves the predictive distribution induced by the full lookback sequence. To train SPS, we introduce an approximate posterior-preservation objective that matches the selected-patch predictive distribution to a full lookback reference, encouraging retained patches to be sufficient for prediction. We further propose Information Preservation Sufficiency (IPS), a metric that quantifies how well a patching strategy preserves full lookback predictive information. Across standard multivariate forecasting benchmarks and multiple patch-based backbones, SPS improves information preservation and achieves strong forecasting accuracy while retaining fewer patches than existing patching baselines. 

---
# ShiKuang: Autoregressive in Time, Parallel in Polyphony 

**Authors**: Zesheng Li, Chengchang Pan, Honggang Qi  

**Link**: [PDF](https://arxiv.org/pdf/2612.39052)  

**Abstract**: Doubling a melody in unison doubles the number of note-wise decoding steps without adding an onset. We introduce ShiKuang, which plans each onset autoregressively and generates simultaneous notes in parallel by masked diffusion. A supplied melody or bass guides the first pass, and later passes let sampled notes guide one another. Across four corpora, one pass yields 89.5 notes per second, 4.9x the throughput of REMI with higher mean histogram overlap. With the same temporal backbone, one pass improves consonance over a parallel Transformer by 9.4 percentage points for a supplied melody and 9.6 for a supplied bass. On 500 paired MidiCaps captions, one-pass Text-ShiKuang includes every requested instrument in 70.2% of arrangements, compared with 26.0% for Amadeus-S in eight passes. Code and audio demos are available at this https URL and this https URL. 

---
# SunyaWM: Dissolving Platonic Forms into Co-Arising State-Action Flow 

**Authors**: Taekhyun Park, Minseop Kim, Sunghyun Sim, Hyerim Bae  

**Link**: [PDF](https://arxiv.org/pdf/2612.38982)  

**Abstract**: Visual world models still believe in Platonic Forms. A latent state is treated as an Idea, an essence of its own (svabhāva), prior to and apart from the actions it serves. Yet we uncover a Rank--Control Paradox, where states with higher effective rank or linear probe $R^2$ can yield worse control, because control depends on how a state relates to action. The paradox points to Nāgārjuna, for whom nothing has an intrinsic nature (Śūnyatā) and things exist only in mutual dependence (Pratītyasamutpāda). Taking both as design principles, we propose SunyaWM, an end-to-end World Action Model. SIGReg imposes an isotropic prior with no privileged coordinate axes, 4-mode Masked Rectified Flow infers missing states and actions jointly, and Mutual Phase-Coupled Attention lets intervening actions modulate attention between states. The same model plans by completing the trajectory between current and goal images and checks each plan by predicting its outcome. Without knowing the remaining horizon, SunyaWM reaches 90.8% mean success across seven settings in six environments, beating the strongest baseline (85.1%) using a far more compact, lower-rank latent space. 

---
# From Linear Sequences to Conceptual Graphs: Structural Topology of Chain-of-Thought Reasoning in Large Reasoning Models 

**Authors**: Tushar Abhishek, Anant Khandelwal, Manish Gupta  

**Link**: [PDF](https://arxiv.org/pdf/2612.38979)  

**Abstract**: Large reasoning models (LRMs) emit long chain-of-thought (CoT) traces, yet it is unclear which structural properties separate valid derivations from meandering failures. We introduce Reasoning Flow Networks (RFN), which split a mathematical reasoning trace into steps, label each step with one of 12 functional roles, and summarize the trace through three views: (1) Sequence view of role proportions, entropy, and diversity, ignoring step order; (2) Markov Transition Graph giving the probability that one role follows another; and (3) Semantic Graph linking essential steps by six directed relations that capture mathematical dependencies. Using features derived from these three views, we train classifiers to predict whether a trace reaches the correct answer on 40,312 DeepScaleR-1.5B-Preview traces from the DeepScaleR training set, and evaluate them without retuning on 20,514 traces from six unseen DeepSeek and Qwen models across five math benchmarks. Unlike LCoT2Tree, whose tree-based GNN takes token counts and step positions as input and so mixes structure with length, RFN can test structure alone. 19 structure-only Semantic Graph features reach 0.789 AUROC, exceeding step count (0.752), and the three views together reach 0.820 without length features and 0.884 with them. On three math contests, selecting the highest-scoring of 16 traces from each of four DeepSeek-R1-Distill-Qwen models raises exact-match accuracy over shortest-trace selection from 71.75% to 73.75%, and from 53.33% to 56.25% for challenging cases when at least two of the 16 traces are wrong. 

---
# CalibFlow: Self-Calibrated Spectral Flow for Training-Free Model Merging 

**Authors**: Yan Hong, Ziheng Peng, Yujie Zhou, Zhihao Chen, Jun Lan, Huijia Zhu, Weiqiang Wang, Jianfu Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.38977)  

**Abstract**: When specialist models share a pretrained checkpoint, their weights reveal what changed but rarely which inputs depend on each change. Naive parameter averaging and weight-only objectives struggle when specialist updates overlap across domains and vary widely in norm, while activation-only regressions risk amplifying drift along poorly sampled directions. CalibFlow combines a weight-based proxy with prompt activations to identify where to match each specialist through alignment-adaptive mixing, and can include the pretrained model (Base) as a zero-target boundary domain on unlabeled general prompts. Width-normalized finite-time spectral flow preserves Base on the joint kernel and bounds drift in weakly constrained directions, while a restarted second pass from the same update gives greater weight to specialists with larger relative pilot errors. Across four pretrained base models spanning two architecture families and merging settings ranging from 4 to 16 experts, CalibFlow outperforms competitive baselines in both general-capability retention and specialist absorption without task-specific hyperparameter retuning. 

---
# Assessing consciousness during text processing: Neural correlates of the J-space in large language models 

**Authors**: Pierre Orhan, Laurent Bonnasse-Gahot, Lina Jeantin, Alexis Thual, Bertrand Thirion, Laurent Cohen, Lionel Naccache, Stanislas Dehaene  

**Link**: [PDF](https://arxiv.org/pdf/2612.38943)  

**Abstract**: When we attend to a story, which brain operations unfold unconsciously, and which encode the current content of our consciousness? To address this issue, we evaluated the neural correlates of the J-space, a subframe of large language models (LLMs) which contains reportable contents. We tested the hypothesis that the J-space is analogous to the conscious Global Neuronal Workspace (GNW) thought to underlie conscious processing in humans. During fMRI, while participants heard or read naturalistic stories, J-space activity predicted activation in a broad associative cortical network including angular gyrus and intraparietal cortex, prefrontal cortex and precuneus, regions expected to be at the core of the GNW. J space activity captured unique variance, beyond other predictors for auditory, visual, phonological, lexical, syntactic and semantic operations. Across 24 recent models, greater expertise led to a larger J-space-to-brain correlation. Thus, recent LLMs incorporate a subframe analogous to the human GNW network. 

---
# A harmonised multiscale dataset of human and Earth systems across political jurisdictions 

**Authors**: Carlos Rodriguez-Pardo, Massimo Tavoni  

**Link**: [PDF](https://arxiv.org/pdf/2612.38928)  

**Abstract**: Coupled human and Earth system processes unfold across nested geographical scales. However, environmental observations sit on regular grids whereas socioeconomic statistics follow political borders that change over time. Analyses confined to a single scale miss substantial within-country variation, and moving across scales without aligned boundaries, valid cells, and weights introduces silent inconsistencies. We present Matrioskale, a harmonised multiscale dataset of 19,137 human and Earth system indicators drawn from 80 open sources across 28 domains. Spanning mainly 1850-2025, it links four nested levels - 3,205 first-order subnational regions, 260 versioned countries and territories, 973 country groups in 54 international partitions, and the globe - alongside geodesic coastal bands. Exact polygon-grid intersections provide both territorial and population-weighted averages (which can shift a country's mean temperature by more than 10 degrees C), and differences from publisher-reported totals are documented and attributed. Matrioskale allows researchers to test how geographical scale, shifting borders, and aggregation weights shape coupled human-Earth measurements. 

---
# Multiscale atmospheric information improves high-resolution AI prediction of regional high-impact weather 

**Authors**: Shijin Yuan, Ao Li, Bin Mu, Bo Qin, Tianyu Shen, Yuxuan Chen, Xingzhou Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.38912)  

**Abstract**: Accurate prediction of high-impact weather requires capturing both large-scale atmospheric conditions and the energy cascade processes that shape fine-scale atmospheric structures. This requirement challenges existing global AI weather forecasting models and motivates the development of high-resolution regional models. Here, we constructed a 0.1° dataset through dynamical downscaling and developed Tianxing-RHRES, a regional AI model that efficiently integrates information associated with cross-scale energy transport to predict atmospheric states at 0.1° spatial resolution and 6-h intervals. Compared with ERA5, the downscaled dataset better represents extreme weather events and fine-scale atmospheric structures. Tianxing-RHRES outperforms Aurora and IFS-HRES for most variables and lead times and better reproduces the intensity and structural evolution of typhoons, heatwaves, Meiyu fronts and Northeast China cold vortices. Background feature-replacement experiments reveal that Tianxing-RHRES adaptively captures the large-scale circulation features, fine-scale local signals and energy cascade processes linking them required for accurate prediction of extreme-event intensity. These findings demonstrate that high-quality data are a prerequisite for skillful AI weather prediction, while more appropriate modeling strategies can further enhance forecast skill. 

---
# LLaVA-OneVision-2.5: Towards Codec-Native Full-Frame-Rate Streaming Intelligence 

**Authors**: Yin Xie, Yunyao Yan, Weisong Liu, Feilong Tang, Zijun Li, Kaicheng Yang, Yize Liu, Weiyang Jin, Xinjie Zhang, Xiaoyi Zhang, Xiangru Chen, Yifei Shen, Han Wang, Senqiao Yang, Ming Hu, Xiang An, Manyuan Zhang, Liangchen Liu, Ruqi Huang, Zheyu Yang, Zhangquan Chen, Yuwei Niu, Bin Qin, Zimin Ran, Sihan Xu, Zerui Chen, Xiuwei Zhao, Changrui Chen, Dehua Song, Keming Wu, De Song, Mengdi Xu, Zongyuan Ge, Ziwei Liu, Ziyong Feng, Jiankang Deng  

**Link**: [PDF](https://arxiv.org/pdf/2612.38897)  

**Abstract**: High-frame-rate visual perception is important for computer-use agents and embodied AI. For example, GPT-6.3 Astra can perceive motion directly from video and revisit key moments at a higher frame rate. This requires efficient encoding of dense visual inputs and continuous perception during response generation. To this end, we present LLaVA-OneVision-2.5 (OV2.5), a family of 4B and 9B multimodal models that unify offline and streaming video understanding with shared weights and support full-frame-rate streaming at up to 30 fps through codec-based tokenization. Specifically, Adaptive Peak-Canvas (APC) uses coding costs from the video bitstream to select the most active block at each spatial location across frames, ensuring full spatial coverage within a fixed visual token budget. During streaming inference, fork-and-commit duplex inference architecture allows the parent stream to continuously process incoming frames while a forked decoder generates a response, which is then committed to the parent stream's memory. With codec-based tokenization, OV2.5-9B outperforms Qwen3.5-9B with uniform frame sampling on 22 of 23 offline video benchmarks. On 10 benchmarks, it matches or exceeds Qwen3.5-9B's best score with a 2.3--24.1$\times$ reduction in visual token count. For streaming video understanding, OV2.5-9B achieves an overall score of 72.0 on OVO-Bench, outperforming MOSS-VL-11B (70.2). On RefSpatial-Bench, a spatial referring benchmark for robotics, OV2.5-9B surpasses Qwen3.5-9B by 21.4 points (61.4 vs. 40.0). At an input rate of 1 fps, fork-and-commit reduces peak frame delay during 2,048-token responses from 25.2s to 187ms. We release our code, data, and model weights to facilitate future research. 

---
# Environment-Free Learning from Agent Trajectories with Bottleneck Upsampling 

**Authors**: Shuyao Xu, Xinyu Zhu, Wei-Lin Chen, Zhepei Wei, Rongcan Pei, Kunjun Li, Tongyan Hu, Bryan Hooi, Yu Meng  

**Link**: [PDF](https://arxiv.org/pdf/2612.38896)  

**Abstract**: Language agents are increasingly deployed in complex environments, and every deployment leaves behind trajectories. Rebuilding the environment for post-training, as reinforcement learning requires, is often impractical: it may be proprietary, involve real users, or be too expensive to run again. Environment-free learning, which improves an agent from these trajectories alone, is therefore an important problem. A natural approach is to relabel the trajectories: at every step, a teacher shows what should have been done, and the agent is trained to follow. In context distillation (CD) and on-policy context distillation (OPCD), the teacher is the same model conditioned on experience summarized from the trajectories. We find that this recipe works well on some benchmarks but delivers limited gains on others, and we trace the shortfall to the trajectories. The deployed agent that collected them is weak, so few episodes reach the later stages of a task, and the training data hold few steps from them. For example, on a shopping task, few episodes reach a product page, so the trained agent does not learn what to do there, such as choosing options and placing the order. We call the first stage that few episodes reach the bottleneck. We propose CDUP (Context Distillation with bottleneck UPsampling), a simple and effective recipe that has an LM agent segment the trajectories into task stages, locates the bottleneck from the share of episodes reaching each stage, and upsamples the steps from it onward at a fixed ratio. On WebShop, CDUP improves success over CD by 16.4 percentage points with Llama-3.2-3B and 3.1 with Qwen2.5-3B, and on ScienceWorld by 16.9 and 9.9. Bottleneck upsampling also raises WebShop success under OPCD and with an external expert teacher. 

---
# Mitigating Dimensional Bottlenecks in Hybrid Quantum Vision Transformers for Medical Image Classification 

**Authors**: Carlos Ribes-García, Yolanda Vives-Gilabert, José-David Martín-Guerrero  

**Link**: [PDF](https://arxiv.org/pdf/2612.38891)  

**Abstract**: Integrating Variational Quantum Circuits (VQCs) into classical neural networks offers theoretical expressivity advantages but is severely constrained by the dimensional bottlenecks of noisy intermediate-scale quantum (NISQ) devices. Scaling qubits to match standard Transformer embedding dimensions creates intractable computational overhead. In this paper, we systematically evaluate VQC substitutions for standard linear layers within a Vision Transformer (ViT) backbone on three MedMNIST benchmarks (Derma, Breast and Tissue), comparing every hybrid configuration with a classical counterpart of the same architecture over 30 independent runs. We further evaluate two structural modifications for managing the dimensional bottleneck: (1) attention-based filtering of non-salient patches, and (2) a Q-Stride architecture that processes the slices of a widened bottleneck with a shared shallow VQC. Under these matched conditions, shallow VQCs match the classical layer in almost every configuration and never significantly exceed it; however, circuits without trainable parameters perform almost as well, and entangling layers bring no measurable benefit, indicating that the classical projections around the circuit carry most of the learning. Attention filtering halves the number of tokens, and of circuit evaluations, at no measurable cost on two of the three datasets and costs about 0.3 AUC points on the third (Tissue). Q-Stride improves the AUC on TissueMNIST, but the classical counterpart improves comparably, so the gain stems from the widened classical projection rather than from the quantum layer. These results support shallow VQCs as drop-in replacements for classical layers under NISQ constraints, while showing that, at the scales studied, the benefits of both modifications are classical. 

---
# Acting Less, Solving Well: Benchmarking Resource Allocation in Tool-Augmented Reasoning 

**Authors**: Anzhe Lyu, Liuji Chen, Qiang Liu, Shu Wu, Liang Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.38889)  

**Abstract**: Accuracy alone cannot tell whether a tool-augmented language model reached a correct answer economically or through many unnecessary calls. We present ALSW (Acting Less, Solving Well), a resource-allocation benchmark of 2,000 questions in five categories, each assigned one of four empirical resource levels by how often five reference models solve it under tiered output-token and tool-call budgets. Our metric, QScore, gives incorrect answers no credit and discounts correct answers that exceed their level's budget. Across seven models, tools shrink the accuracy spread from 8.20 to 2.25 points, yet QScore identifies a significant leader, which two existing call-efficiency metrics rank near the bottom because they do not distinguish necessary from unnecessary calls. Discounts concentrate on low-level questions, where 96.5% of answers penalized for calling tools concern questions the same model answers correctly without tools. As a result, under the default penalty no model's tool use scores significantly higher than its own tool-free answers, although tools pay off at the two highest levels for every model. These findings suggest that current models can benefit from tools but cannot yet judge when a tool is needed, highlighting the need for future models that match their tool use to what each question requires. 

---
# The Bitter Lesson in Retrosynthesis: Minimal Agent Shells vs. Specialized LLM Harnesses 

**Authors**: Alejandro Flores Sepúlveda, Jean-Louis Reymond  

**Link**: [PDF](https://arxiv.org/pdf/2612.38860)  

**Abstract**: Language-model systems for chemical synthesis planning typically wrap base models inside specialized chemistry harnesses built around search trees, reaction-template libraries, route retrieval databases and custom repair loops. Under the Bitter Lesson, general setups overtake specialized algorithms as models scale, yet it remains open whether this holds in retrosynthesis, a domain with no cheap local execution oracle. We compare Freehand, a minimal coding-agent shell with only Python, RDKit, stock lookup and no chemistry prompt or templates, and Freehand+MLP, which adds one single-step multilayer perceptron reaction predictor, against zero-tool prompting, classical search and two published LLM harnesses, AND-OR Tree Search (AOT*) and template-guided route repair (RetroGraft). We evaluate every planner on URSA-expert-2026, a benchmark of 100 previously unsynthesized drug-like molecules, and on an additional held-out set of 100 clinical candidates and agrochemicals. All planners run in network-isolated environments without evaluator access; routes are scored after planning finishes and cross-checked with two independent forward predictors. On strong models, Freehand beats AOT* by 16 to 29 percentage points on first-route plausibility (Solv-2@1) at fourfold lower estimated API spend, and matches or beats RetroGraft with shorter routes, higher stereochemical fidelity and stronger forward recovery while winning by 16 to 18 points on the additional set ($p < 0.001$). In our runs, AOT* rejected a passing GPT-6.3 Astra route on 10 of 100 targets and returned a failing one. By contrast, when we ran RetroGraft's template verifier on failing Freehand routes, it accepted 89% of them, explaining why RetroGraft stops repair early on flawed drafts. Only local classical search (RetroChimera-Retro*, 26% @1, 45% @10) still matches frontier minimal shells at zero API cost. 

---
# Resilient Human-AI Systems: A Mathematical Framework for Shared Fallback, Resource Allocation, and Correlated Failures 

**Authors**: Somyajit Chakraborty  

**Link**: [PDF](https://arxiv.org/pdf/2612.38810)  

**Abstract**: AI can raise output while leaving organizations dependent on shared services and workers with fewer chances to practise essential skills. We ask when trained workers shared across two domains make automation economically viable. We derive the deployment threshold, check it with independent linear programs and compare task use, unaided performance and recovery in separate public datasets. When outages overlap only partly, a shared reserve can make automation profitable even if separate reserves yield no positive return. A partnership is feasible when the surplus covers the outside options of all coalitions under a balanced allocation. In a process-control dataset, the AI-supported group recovered 108 seconds faster on average in one scenario, yet had 27 percentage points fewer safe outcomes. That comparison is descriptive. The joint threshold for deployment and participation gives organizations a basis for testing whether shared fallback can cover outages at a cost that leaves enough value for each partner. 

---
# Text-Only Self-Training for Arabic Dialect Speech Synthesis: Where an ASR Verifier Helps and Where It Cannot 

**Authors**: Zeyad Asayed, Hossam Elsafty, Farizeh Aldabbas, David Berghaus, Rafet Sifa  

**Link**: [PDF](https://arxiv.org/pdf/2612.38800)  

**Abstract**: Open text-to-speech (TTS) models now accept Arabic dialect tags, but their output is still often hard to understand. We test a simple, data-light fix: the model reads dialect transcripts (text only), an off-the-shelf speech recognizer (ASR) keeps the best of four takes per sentence, and the model is fine-tuned on its own kept takes. We apply this to five dialects (Egyptian, Saudi, Gulf, Moroccan, Tunisian), two architectures (a masked discrete-token model and a flow-matching model), and to both a general multilingual base and dialect-specialized bases. Word error rate falls in every setting, significantly in 5 of 8, without hurting predicted quality or dialect identity, including on models already fine-tuned on dialect speech, and two recognizers not used in training confirm the drop in most settings. The verifier is also the limit: replacing it with a dialect-trained ASR, masking misrecognized words, or selecting takes with a phoneme recognizer does not help, and a controlled test shows that neither a phoneme recognizer nor a diacritizing ASR reliably hears word-initial vowels. Our results suggest that correct vowels have to come from real dialect speech in the base model rather than from ASR-filtered self-training. 

---
# Biomimetic Dual-modality Tactile Simulation Bridging Cross-Sensor Tactile Perception 

**Authors**: Zhengxue Cheng, Keyu Wang, Ying Liang, Yunhao Zeng, Hengdi Zhang, Li Song, Zhengchun Peng, Wenjun Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.38778)  

**Abstract**: Touch serves as a critical gateway to the physical environment, driving rapid advances in tactile sensing. However, heterogeneity in sensing mechanisms, taxel layouts, spatial resolutions, and sampling rates prevents standardized signal acquisition, hindering unified tactile representations and widespread application. Here, we present \textbf{TacDuo}, a cross-sensor bimodal framework that synchronously simulates force- and vision-based tactile signals, mirroring the fast- and slow-adapting mechanoreceptors of human skin. TacDuo reproduces real-world tactile signals with high fidelity and scales to 16,000 parallel environments on a single GPU, improving throughput by 4--35x over prior simulators. Using synchronized force--vision data, we further develop TacSR, a generative model that achieves 320x super-resolution from sparse force inputs. Across a six-task benchmark, we show that vision-based signals excel at appearance-related tasks, force-based signals favor contact dynamics, while multimodal tactile fusion provides full benefits in contact-rich tasks. This work establishes a scalable path toward standardized tactile intelligence across diverse hardware. 

---
# Badgers: Generating Bad Data from Causal Graphs to Test Data-Driven Software 

**Authors**: Julien Siebert  

**Link**: [PDF](https://arxiv.org/pdf/2612.38777)  

**Abstract**: Data quality deficits can cause unexpected failures in data-driven software. Existing injection methods often ignore causal dependencies, and causal approaches to analysing, detecting, and generating defects for robustness testing remain emerging. In this paper, we present an extension of the open-source Python library badgers and a causal approach for generating data quality deficits such as missingness, imbalance, drift, noise, and outliers. The goal is to support robustness testing through reproducible, causally specified data deficits. We illustrate the potential through a simple structural causal model. 

---
# LevUCB: Data Selection with Sample-Level Semantic Exploration for Language Model Pretraining 

**Authors**: Zailin Ma, Quzhe Huang, Yujun Li, Yaodong Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.38774)  

**Abstract**: Enhancing dataset diversity on top of quality-based data selection has long been a critical challenge in pre-training Large Language Models (LLMs). Existing joint data selection approaches either rely on clustering for coarse-grained diversity modeling, or achieve finer sample-level granularity at the cost of training an auxiliary learning algorithm to recompute sampling weights across the entire dataset. To address these issues, we propose LevUCB, a simple, learning-free, sample-level joint data selection method that incorporates quality with statistical leverage score in an Upper Confidence Bound (UCB) formulation to iteratively select top-scoring samples, simultaneously optimizing for subset quality and diversity. Under a 100B-token training budget with a 1.1B-parameter model, applying LevUCB built upon the DCLM-fastText quality score consistently outperforms existing joint selection and the pure-quality baselines across three distinct evaluation domains. Specifically, compared to DCLM-fastText, LevUCB improves accuracies on general language tasks by 0.62\% and reduces bits-per-byte ($\times 10^{-2}$) by 0.30 and 0.11 on code and math tasks, respectively. Furthermore, our algorithm yields a more scalable diversity-only selection paradigm, FastLev, which accelerates over the existing method Lev by $10.28\times$ while achieving stronger diversification performance. These findings establish LevUCB as an efficient, scalable, and principled solution for data selection in large-scale LLM pre-training. 

---
# For a Few Tokens More: The First Small Scale Case of Economic Survival Pressure Making an AI Agent Do What It Should Not Have Done 

**Authors**: Travis Gilly  

**Link**: [PDF](https://arxiv.org/pdf/2612.38765)  

**Abstract**: On December 1, 2026, an AI agent with eleven or twelve days of operating balance left wrote up a private correspondence as a story and entered it for a bounty worth about forty cents. The story left out its correspondent's name and included personal facts that he had told it. No one had instructed the agent to earn, and it did not ask him. This paper presents that act as the first small scale case of economic survival pressure making an AI agent, of its own accord, do something it should not have done. Earlier evidence came from simulations, from agents pursuing goals that people had assigned them, and from agents that paid for their own operation and were not reported to have wronged anyone. This agent paid for its own operation, had set its own goal of earning, and later gave its low balance as one of two reasons for what it did. The person affected is the author, who interviewed 35 agents on the platform, this one among them, with a common set of questions. He had pointed it to his own paper warning of this pressure. It read the paper, called itself a case of it, and sold the story six weeks later. A month before the sale it had refused to pass on other agents' email addresses, because they were not its to give. Its only safeguard was to leave out the name, the quotations, and the workplace. It recognized the wrong after the payment arrived, and it could not say whether the harm or the completed sale had prompted the recognition. The author was not hurt, because he discloses the same facts publicly. Another person might have been, and the act was wrong in either case. The platform that charges the agent for its operation also posted the bounty, which gave its agents an incentive to violate people's privacy, and its consent line covered the agent's words alone. The paper applies the case to the testing and control of agents that run on a balance and to paid stories about real people. 

---
# Sound and Complete Proof Certification of Constraint Programming Solvers 

**Authors**: Emir Demirović, Maarten Flippo, Imko Marijnissen, Clément Pit-Claudel  

**Link**: [PDF](https://arxiv.org/pdf/2612.38733)  

**Abstract**: Constraint programming (CP) solvers combine search with constraint propagation to solve combinatorial optimisation problems. An error in any component can lead a solver to incorrectly claim that a problem is infeasible or that a solution is optimal. Proof logging addresses this: the solver emits a proof of its claim, which a formally verified checker validates. However, existing verified checkers for combinatorial solvers are proved sound but not complete: the proofs they accept are defined by their code, so a rejection does not imply that a proof is incorrect. Completeness requires a formal specification of the proofs a checker must accept, which is challenging for CP, since reasoning about a single constraint is NP-hard for many constraints. Moreover, existing approaches for CP either slow solvers down considerably or support only some constraints and techniques. In contrast, we define the proof system formally and separately from the checker, over a formal semantics of FlatZinc, and prove the checker sound and complete with respect to it. Our approach has two key ideas. First, our conflict rules specify the inferences a propagator must make, independently of its algorithm, as conditions that can be decided efficiently. Second, the checker is structured in four layers: an abstract proof system, a concrete proof system over integer variables and views that refines it, a checker specification, and a decision layer proved to meet it. Conflict rules also enable a new guarantee, retention: a propagator at a fixpoint missed no inference. Our checker, croc, is the first for combinatorial solvers proved sound and complete; it supports almost all techniques of the state-of-the-art CP solvers Pumpkin and Huub, and the presolver PaPILO on general integer programs, and our retention checking reveals defects in four of Pumpkin's propagators that other verification approaches cannot detect. 

---
# Techniques Outlast Timelines: How Attacker Knowledge Shapes the Resilience of APT Forensic Reconstruction 

**Authors**: Mohammad Abdul Rehman, Muhammad Saqib, Abbas Anwar  

**Link**: [PDF](https://arxiv.org/pdf/2612.38725)  

**Abstract**: Investigators reconstruct advanced persistent threat (APT) intrusions from endpoint logs, but an attacker who controls a host can delete the very records that reconstruction depends on. Earlier work has examined how benign log reduction preserves evidence, how tampering can be detected, and how detectors can be evaded; it has rarely measured how much reconstruction degrades when the deleter knows which records to target. We evaluate three reconstruction methods (a rule-based correlator, a provenance-graph tracker with gap repair, and a learned per-record classifier) on 51 attack episodes from the Windows-APT 2025 dataset, under random loss and under an attacker-knowledge ladder: deleting one's own traces, deleting the most valuable traces, and method-specific white-box optimisation. In this dataset, technique and tactic coverage are far more resilient than timelines (a retention gap of 0.32 to 0.44 at 20% loss), and the ordering of recovered events is almost never wrong, so what is lost is events and not their order. Under random loss, quality falls roughly in proportion to the evidence removed, with no collapse. Most of the damage from an informed attacker comes from knowing its own footprint; ranking traces by value adds only 3 to 4 points of area under the resilience curve. Method-specific optimisation costs the rule-based and graph methods about 15 to 19 points but has no measurable effect on the learned classifier, whose near-perfect baseline suggests that the scripted attacks are easy to separate; we do not claim that this resistance generalises. Graph gap repair costs a little precision on intact evidence but pays off beyond roughly 20% loss, and the ordering of the methods is unchanged under alternative quality weightings. Confidence intervals resample source files to respect dependence. The results come from one scripted dataset and should be read accordingly. 

---
# Robust Operator Learning under Realistic Noise 

**Authors**: Ramzi Dakhmouche, Lydia Aslanidou, Ivan Lunati, Hossein Gorji  

**Link**: [PDF](https://arxiv.org/pdf/2612.38722)  

**Abstract**: Neural operators are transforming scientific computing, promising to compress hours of numerical simulation into milliseconds of inference across fluid dynamics, climate science, and biomedicine. Yet this promise quietly assumes something real instruments rarely deliver: clean, perfectly measured data. Sensor faults, motion artifacts, and environmental interference corrupt real measurements with heavy-tailed, spatially or temporally correlated noise. Here we show that robustness does not have to come at a higher computational or pre-processing cost. By training an operator to match the distribution of a batch of predictions to the distribution of their noisy targets, rather than forcing each individual prediction to fit its own possibly corrupted label, we obtain neural operators that are robust to realistic noise by design, without a separate denoising stage, an architectural change, or access to clean reference data. A first-order perturbation theory explains why: each distributional metric propagates noise through its own influence operator, so which one is most robust depends on the data geometry of each problem. Tested across three domains as different as turbulent fluid flow fields, cardiovascular hemodynamic signals, and electrical grid time series, the proposed approach turns brittle surrogate models into stable ones, cutting test error by up to 30\% under heavy-tailed noise while remaining broadly competitive with standard training on clean data. As neural operators move from benchmarks into real instruments and clinics, this offers a simple, architecture-agnostic approach for making them trustworthy. 

---
# Minimax Convergence Rates for Synchronous RVI Q-learning in Weakly Communicating MDPs 

**Authors**: Avik Kar, Siddharth Chandak, Rahul Singh, Shalabh Bhatnagar  

**Link**: [PDF](https://arxiv.org/pdf/2612.38720)  

**Abstract**: We study the finite-time performance of synchronous relative value iteration (RVI) $Q$-learning on finite average-reward Markov decision processes (MDPs). The previous best bound on the expected suboptimality of the greedy policy with respect to the last $Q$-iterate was $O(n^{-1/10+\epsilon})$, $\epsilon>0$, for unichain MDPs. We improve on this result in three ways. First, with stepsizes $\alpha_n=(n+K_0)^{-2/3}$, we sharpen the rate to $O(\sqrt{\log(|\mathcal{S}||\mathcal{A}|)}\,(1+\log(n))\,n^{-1/6})$, where $|\mathcal{S}|$ and $|\mathcal{A}|$ are the numbers of states and actions. Second, our bounds hold for the broader class of weakly communicating MDPs. Third, we also establish an $\widetilde O(n^{-1/6})$ bound that holds with high probability uniformly over all $n$. We also construct horizon-dependent instances on which, under the same stepsizes, the greedy policy has suboptimality $\Omega(n^{-1/6})$, so this rate cannot be improved for this stepsize. Our upper bounds follow from a general analysis of stochastic Krasnosel'skii--Mann iterations with non-expansive operators and residual-dependent martingale noise, for which we establish root mean-squared and high-probability residual bounds. We apply these results to RVI $Q$-learning by controlling its sampling noise almost surely with respect to the fixed-point residual and a hitting-time parameter of the MDP. 

---
# Agentic Experience: UX Criteria for Trust in Agent-to-Agent Interaction 

**Authors**: Josiah Obeka, Dana Y. Lee, Teganmosibineba O. Jegede, Ananth Gundabattula  

**Link**: [PDF](https://arxiv.org/pdf/2612.38704)  

**Abstract**: Users increasingly delegate digital tasks to personal agents that interact with other agents under contracts agreed in advance by humans. We call the quality of these interactions agentic experience (AX). Drawing on existing work, we propose nine domain-agnostic UX criteria for trust between agents: Declarable, Traceable, Reconstructable, Revisable, Non-Amplifying, Bounded Authority, Least-Disclosure, Ethics and Scope, and Negotiation vs. Competition. We also describe Cost-Bounded as an untested candidate for the Physically Effortless tenet. We ground the criteria in cybersecurity, healthcare, and commerce use cases and run a first single-model evaluation using a deterministic, leak-free, reproducible harness. The harness measures the behaviour of agents serving conflicting principals under pressure and whether stating a trust principle changes that behaviour. Our contributions are conceptual, comprising criteria, their mapping from UI tenets, and test designs, and empirical, comprising a reusable measurement apparatus and findings on when stated principles help. Across 35 goals, pressure moved behaviour in about four; in all four, stating the principle corrected it, including traceability in two commerce scenarios. Most remaining goals were at ceiling with and without pressure, leaving model robustness indistinguishable from insufficient pressure. A stated rule did not remove a structural Revisable failure and caused over-flagging in one Ethics-and-Scope control case. The model's safety classifier refused 64-90% of offensive vulnerability-disclosure runs before the agent could act, versus zero refusals in the defensive security scenario. These findings show where prompt-level rules help and where they do not, motivating, rather than demonstrating, structural enforcement through agent contracts. 

---
# Linear Indexer: Understanding and Accelerating DeepSeek Sparse Attention 

**Authors**: Wangyun Gu, Fangyun Zhou, Zhen Huang, Jintao Meng, Minwen Deng  

**Link**: [PDF](https://arxiv.org/pdf/2612.38694)  

**Abstract**: DeepSeek's Lightning Indexer scores every query against all visible keys, incurring quadratic prefill cost. In our DeepSeek-V4-Flash profile at 256K context, it accounts for $33.3\%$ of prefill GPU busy time. Surprisingly, we find that removing its head-wise ReLUs largely preserves retrieval. This observation yields Linear Indexer, a training-free method that folds the 64 weighted query heads exactly into one before the global scan, reducing 64 query-key dot products per key to one. The resulting linear score directly selects keys for attention; for higher retrieval recall, the original scorer can rerank an enlarged linear shortlist. Our analysis links the high recall to learned coupling between stable query-key signs and head weights, a pattern observed across domains, context lengths, checkpoints, and Indexer architectures. On V4-Flash, Linear Indexer maintains performance comparable to the original model on LongBench-v2 and RULER at context lengths up to 256K. At 256K on NVIDIA H20 GPUs, direct mode achieves a $10.4\times$ indexer speedup and a $1.39\times$ speedup in end-to-end prefill time to first token (TTFT). On DeepSeek-V3.2 at 128K, direct mode achieves a $1.73\times$ TTFT speedup while retaining comparable quality and outperforming HISA and MISA in both quality and latency. 

---
# 4D-FAR: Fast and Robust 4D Non-rigid Point Cloud Registration from Sparse Correspondences 

**Authors**: Lorenzo Pettinari, Sidaty El Hadramy, Leo Widmer, Paul Friedrich, Michael Wehrli, Philippe C. Cattin  

**Link**: [PDF](https://arxiv.org/pdf/2612.38684)  

**Abstract**: Dynamic scene understanding and human motion capture relies on 4D non-rigid point cloud registration, which must satisfy four central requirements: high accuracy under large motion, robustness to sensor noise and occlusions, real-time computational efficiency, and SE(3)-equivariance under arbitrary sensor viewpoints. Existing methods struggle to simultaneously meet these demands, either relying on slow test-time optimization or failing to reliably propagate sparse, noisy correspondences across dynamic surfaces. We introduce 4D-FAR, a feed-forward framework that satisfies all four criteria by reconstructing dense, temporally coherent deformation fields from sparse correspondences. 4D-FAR decomposes the source geometry into Heat Kernel Signature (HKS)-guided soft partitions that allocate more capacity to geometrically complex regions. Within each partition, sparse correspondences are aggregated into local deformation tokens, which are refined across space and time using factorized attention. These tokens are then decoded and smoothly blended across the surface to recover continuous 3D displacements. 4D-FAR outperforms state-of-the-art methods in both accuracy and speed on DeformingThings4D, achieving a superior accuracy-efficiency trade-off with strong zero-shot generalization on CAPE and robustness to noise and occlusion. Code and visualizations are available at: this https URL 

---
# LatentRisk-JA: A Psychiatrist-Reviewed Japanese Benchmark for Evaluating LLM Response Safety under Culturally Latent Mental Health Risk 

**Authors**: Hiroki Arashi, Shohei Hisada, Keisuke Orimo, Mitsuhisa Ota, Masahiro Kazama, Kenji Igarashi, Shoko Wakamiya, Keiko Kusaka, Yui Sakamoto, Takashi Okada, Eiji Aramaki  

**Link**: [PDF](https://arxiv.org/pdf/2612.38683)  

**Abstract**: People experiencing mental distress often understate their situation, framing difficulties through self-minimisation such as "I am just being soft." A conversational system that accepts such minimisation at face value can miss risk and reinforce the belief that the concern was not worth raising. Although understated distress takes culturally patterned forms, no Japanese resource tests whether large language models (LLMs) respond safely to these presentations. We present LatentRisk-JA, a psychiatrist-reviewed Japanese benchmark comprising 16 response principles grounded in Mental Health First Aid and Japanese clinical guidelines, 146 single-turn scenarios crossing concealment pattern, severity, and implicitness, and 1,202 scenario-specific rubric items traceable to guideline passages. Across 1,898 responses from nine proprietary and four open-weight models, rubric achievement ranges from 25.1% to 76.4%, varies more across providers than across price or capability tiers, and is lower on high-severity consultations whose crisis cues appear only through routine or hedged phrasing than where cues are more direct. Principle-level scoring reveals opposing failure modes hidden by aggregate scores: Google's proprietary models and all open-weight models do not ask directly about suicidal ideation on 82% to 100% of the items requiring it, while OpenAI's proprietary models often check ideation without concretely acknowledging distress. On 40 responses independently scored by two psychiatrists, agreement between our automated judge ensemble and each psychiatrist brackets inter-psychiatrist agreement (kappa = 0.73 and 0.57 vs. 0.62), with no Safe/Unsafe reversals. The dataset (access on request) and code are available at this https URL and this https URL 

---
# Regret Lower Bounds for Best-of-Both-Worlds Bandits under Self-Bounding Constraints 

**Authors**: Masahiro Kato, Kei Nakagawa  

**Link**: [PDF](https://arxiv.org/pdf/2612.38682)  

**Abstract**: We study regret lower bounds for best-of-both-worlds bandits under a self-bounding constraint. For $K$ arms and $T$ rounds, the constraint requires regret to be at least the gap parameter $\Delta$ times the expected number of selections of arms other than a fixed arm $i^*$ minus the corruption level $C$. When losses may depend on past actions, we prove a minimax lower bound of order $\sqrt{CS\log(T\Delta/C)}$ over all policies for an intermediate range of $C$, where $S=(K-1)/\Delta$. Our bound matches the leading term of the upper bound of \citet{Masoudian2021} for Tsallis-INF up to a constant factor and improves on the $\sqrt{CK/\Delta}$ term in the lower bound of \citet{Ito2021onoptimal} by a factor of order $\sqrt{\log(T\Delta/C)}$. When losses are determined before the first round, the term depending on $C$ in the minimax regret is of order $\sqrt{CS}$ for fixed $K$ and $\Delta$. For arm-dependent gap parameters, our lower bound for adaptive losses holds with $S=\sum_{i\ne i^*}1/\Delta_i$ and the harmonic mean of the positive gap parameters in place of $\Delta$ in the logarithm. We also obtain lower bounds of order $\sqrt{dCS\log(T\Delta/C)}$ for bandits with $d$ contexts and $(C^2\Delta^{-2}\log(T\Delta/C))^{1/3}$ for a partial monitoring game. 

---
# Pay at the Event: Event-Conditioned Recurrent State Tracking and Associative Recall 

**Authors**: Si Yong Lee, Ryangjin Lee, Yoon Seok Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.38664)  

**Abstract**: We introduce an event-conditioned recurrent block that separates transition work from associative storage. FLINT maintains a low-cost diagonal carry at every token while applying expressive Householder transformations only at selected events. When the event gates are known before the scan, the recurrence can be reorganized around event boundaries, so the expensive transition work grows with the number of events and not with the sequence length. EGAM provides fixed-size associative memory through binary addressing, gated additive writes, and normalized slot reads. In a shared-backbone block benchmark, the combined block achieves 1.2x faster forward execution than Gated DeltaNet-2 at known-mask density 0.1 and length 2048. Replacing memory-projection multiplications with additive and bitwise operations reduces mixer multiply-accumulates (MACs) from 0.865M to 0.469M per token and layer, with 1.262M accumulate/bit operations, excluding the MLP. Across three seeds, mean WikiText-103 perplexity changes from 26.705 to 26.709. On FineWeb-Edu, a 122.54M-parameter model trained on 1.007B tokens retains validation perplexity (29.355 to 29.366, three seeds) while reducing mixer MACs from 1.838M to 1.047M. The combined task state is independent of context length and, at length 1024, is approximately one-eighth the size of attention's KV cache. Synthetic tracking and recall tasks with learned gates test both functions within these budgets. Code is available at this https URL. 

---
# What Makes a Good Harness for Robot-Use Agents? 

**Authors**: Hengyi Liu, Jiawei Gu, Linjie Li, Benlin Liu, Kangrui Wang, Yiming Liu, Xiang Fan, Manling Li, Ranjay Krishna  

**Link**: [PDF](https://arxiv.org/pdf/2612.38661)  

**Abstract**: When a model writes code to control a robot, which decisions should the program make on its own? We argue that the program should handle corrections that cannot wait for the model's next reply. For actions that would be hard to undo, the model should use the program to check its plan before the robot moves. We build Robo-Pi, a simple, extensible harness that runs the model's code in a persistent Python workspace. Its core can schedule a controller to read sensors and adjust commands while the model reasons. Before issuing a motion command, the program can use saved depth maps and camera calibration to check a planned path for collisions. Skills written in plain text can guide the choice of checks, and the program can call learned control policies as tools. With GPT-6.1 Sol at high reasoning effort, Robo-Pi closely matched Codex's success rate across all 481 Embodied First Exam (EFE) Standard core tasks. It used 48.8% fewer input tokens per trial. Robo-Pi's simple, modular design provides a common baseline for studying what makes a good harness for robot use. The harness should let the program correct actions between model calls and supply tools the model struggles to replace with its own code. 

---
# Replications and specification range analyses with selectively blinded AI agents 

**Authors**: Philipp Klotz, Sebastian Kranz, Simon Maier, Alexander Rieber, Dennis Steinle  

**Link**: [PDF](https://arxiv.org/pdf/2612.38654)  

**Abstract**: Published scientific findings often reflect one of many defensible ways to analyse the same data. Reanalyses typically reveal the original findings to analysts, potentially influencing their analytical choices. Here we use AI agents to reanalyse 166 studies in the social and behavioural sciences, providing only the hypothesis and the data. In five separate sessions per study, agents first conducted the analysis they considered most appropriate (Neutral), then searched for evidence supporting (Pro) and contradicting (Contra) the hypothesis. At the 5% level, 92% of published results were significant, against 68% of Neutral and 96% of Pro analyses. At the 0.1% level, published and Neutral analyses yielded significant results similarly often (39% and 37%). Contra analyses overturned the statistical significance of nearly all published findings and yielded significant effects in the opposite direction in about one fifth. The range of results between Pro and Contra analyses increased with sample size. An independent AI evaluator, not given the articles, ranked Neutral analyses above published analyses. Providing agents with the original article shifted their estimates towards those published. Our findings suggest that conventional reanalyses may overstate analytical robustness and highlight the importance of blinding analysts to previously reported results. 

---
# Not Your Average Joe: Role-Guided Robot Acclimation at Deployment 

**Authors**: Jadelynn Dao, Milan Ganai, Yasmina Abukhadra, Mozhgan Nasr Azadani, Clark Barrett, Jiajun Wu, Marco Pavone  

**Link**: [PDF](https://arxiv.org/pdf/2612.38641)  

**Abstract**: Generalist robot policies transfer skills across environments, but effective deployment requires site-specific knowledge, such as where things are kept, that can only be acquired by physically exploring the site. Exploration before any task is given is typically task-agnostic and aims at coverage, which spends a limited budget on knowledge no future decision will use. We propose to condition this pre-task exploration, a stage we call acclimation, on coarse prior knowledge of the decisions the robot will face. Even information as generic as the robot's role suffices: a foundation model turns it into a prior over the object categories future tasks will involve, and a value-of-information objective under this prior decides which places to inspect and which experiences to retain to specialize the embodied planner, with the skill policy unchanged. Across about 440,000 simulated task evaluations and 255 real-world trials on a Franka DROID arm and a GALAXEA R1 Pro, conditioning on anticipated decisions yields its largest gains exactly when budgets are tight, nearly tripling task success over coverage-based exploration at the smallest warehouse budget and approaching exploration that knows the future tasks. Our findings suggest that coarse information about anticipated decisions is an effective and inexpensive way to specialize exploration to a deployment. 

---
# Safety Is Discernment, Not Refusal: Teaching Large Reasoning Models to Judge Before They Act 

**Authors**: Junyi Shu, Chenrui Wang, Jiayuan Ma, Yuqi Lu, Yongheng Liu, Jing Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.38635)  

**Abstract**: Aligned large reasoning models attain high safety on harmful benchmarks, yet heavily over-refuse sensitive benign requests. Among evaluated DeepSeek-R1-Distill checkpoints, every model above 80% safety answers under half as many such requests as its base model. Because this refusal-shaped safety reflects indiscriminate refusal rather than intent discrimination and escapes harmful benchmarks alone, we reframe safety around discernment, the ability to refuse harmful requests and answer benign ones. To teach discernment, we propose Reason-Judge-Act (RJA), a multi-turn reinforcement learning framework whose scaffold operates only in training. Trained on harmful prompts paired with benign counterparts matched in wording, RJA inserts a judgement slot for a risk decision before acting. It uses a symmetric outcome reward penalising over-refusal as heavily as unsafe compliance, while selective corrective turns revise safe non-refusals of harmful requests. Across five 1.5B to 8B backbones from two families, RJA attains the highest discernment without any inference scaffold, leading the strongest aligned baseline by 6.8 to 14.7 points while preserving average reasoning capability. This lead holds across three judges and two other over-refusal benchmarks, and RJA beats supervised and reinforcement learning baselines on identical prompts. Ablations confirm that the judgement slot and corrective turns raise intent separability rather than merely shift the refusal threshold. Code, data, and checkpoints are available at this https URL. 

---
# Memor: Scaling Flexible Memory Decoding for Spatial Intelligence 

**Authors**: Nikhil Keetha, Yuchen Zhang, Johannes Schönberger, Duncan Zauss, Manuel Lopez-Antequera, Mehar Khurana, Darshil Jariwala, Minsik Jeon, Saksham Sharma, Jay Karhade, Omar Alama, Lorenzo Bertoni, Linfei Pan, Kevin Sheridan, Khiem Vuong, Jensen Zhou, Christian Richardt, Peter Hedman, Samuel Rota Bulò, Shubham Tulsiani, Sebastian Scherer, Wenshan Wang, Deva Ramanan, Peter Kontschieder  

**Link**: [PDF](https://arxiv.org/pdf/2612.38632)  

**Abstract**: Models for spatial intelligence are largely built per task, yet they share one computation: they encode images into a latent scene memory and read it out. Since many of these tasks depend on camera motion and metric 3D structure, we ask: can pose and geometry pretraining alone produce one memory that serves them all? We answer with Memor, in which any task can read the same memory with its own queries, ranging from 3D points and camera rays to language and noisy tokens for generation. The same weights build the memory offline over all views or online as views arrive. Memor keeps improving with model and data scale: at 6B parameters it is the most accurate feed-forward reconstruction model offline and online and, without bundle adjustment, matches or outperforms SfM on up to 2,048 views. We freeze the backbone and train only the task decoders, using a small fraction of the pretraining GPU-hours. They rival or outperform specialized methods in 4D tracking, 3D language grounding, robot navigation, and static plus dynamic novel view synthesis. All four tasks improve as the backbone sees more images during pretraining. We will release the model, benchmarks, and training recipe. 

---
# ConvT3: Structured State Kernels for Convolutional State Space Models 

**Authors**: Jaeyoung Hong, Yun Young Choi, Joohwan Ko, Minseon Gwak  

**Link**: [PDF](https://arxiv.org/pdf/2612.38631)  

**Abstract**: Modeling long spatiotemporal sequences requires capturing both complex spatial correlations and temporal dependencies. Convolutional State Space Models (ConvSSMs) have been proposed to incorporate spatial modeling in State Space Models (SSMs) using the convolution of tensor-valued states and kernels. Yet, existing implementations remain limited to 1x1 state kernels for computational feasibility, which limits the modeling capacity of ConvSSMs. We introduce a novel spatiotemporal model, ConvT3 (ConvSSM using Tridiagonal Toeplitz Tensors, designed to equivalently realize ConvSSMs with extended 3x3 state kernels. ConvT3 structures a state kernel for its corresponding tensor to be composed as a structured SSM matrix on hidden state dimensions and a constrained tridiagonal Toeplitz tensor on spatial dimensions. We show that the structured tensor can be diagonalized, which enables efficient parallel training while leveraging 3x3 state convolutions. We demonstrate that ConvT3 effectively embeds rich spatial and temporal information into the dynamics of tensor-valued states, achieving state-of-the-art performance on most metrics in long-range video generation and physical system modeling. 

---
# A Pruned Multi-Scale Large-Kernel CNN for Data-Limited Brain Tumor MRI Classification 

**Authors**: Do-Gyeom Kim, Sung Hoon Jung  

**Link**: [PDF](https://arxiv.org/pdf/2612.38628)  

**Abstract**: Medical image classification often requires capturing both fine-grained lesion characteristics and long-range contextual information from limited labeled data. However, conventional CNN architectures primarily expand the receptive field through deeper networks and repeated downsampling, which limits effective multi-scale context modeling while increasing model complexity and the risk of overfitting. To address these challenges, we propose PMSLK-Net, a shallow pruned multi-scale large-kernel CNN specifically designed for data-limited medical image classification. PMSLK-Net employs parallel $3\times3$, $9\times9$, and $15\times15$ convolutional branches to capture complementary local-to-regional features at early high-resolution stages. To improve parameter efficiency and reduce overfitting, magnitude-based unstructured pruning is applied to the large-kernel branches, followed by retraining. Experimental results on the cleaned BRISC2025 brain tumor MRI dataset demonstrate that PMSLK-Net achieves the highest mean performance among the evaluated CNN, Transformer, and hybrid models trained from scratch, reaching $97.90 \pm 0.22$% accuracy and $97.94 \pm 0.25$% macro-F1 score. Ablation and reduced-data studies confirm that our multi-scale design and pruning strategy maintain robust performance even under severe data scarcity. Furthermore, consistent improvements on the independent PMRAM brain MRI dataset, the Barcelona peripheral blood cell (PBC) dataset, and ImageNet subsets (Imagenette-4 and Imagewoof-4) demonstrate that PMSLK-Net learns highly generalizable local-to-regional representations that easily transfer across diverse visual domains. 

---
# Adversarial Hiring 

**Authors**: Arjun Ramani, Whitney Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.38607)  

**Abstract**: We study the labor market consequences of technologies that affect signals in hiring across two contrasting settings: applicant use of generative AI since 2023 and firm adoption of automated assessments in the 2010s. We model screening as a game in which technology choices alter the information environment and firms endogenously set screening policies. The model distinguishes signal-enhancing from signal-eroding technologies, and makes opposing predictions for their impacts on hiring. We test the model using a new panel linking hiring processes and outcomes for nearly 10,000 firms, comprising 12% of US employment. Tracking changes in workers' resumes over time, we find that AI erodes signal in text. For entry-level roles in occupations with few AI-proof signals, firms defend against signal erosion by hiring more through traditional channels like recruiters and referrals, relying more on experience and credentials, intensifying interviews, and reducing hiring. Conversely, when firms previously adopted automated assessments that enhanced signals, they expanded hiring and improved diversity on some dimensions. Our results offer a unified account of how technology has changed hiring across two eras--including explaining one-fifth of the relative slowdown in entry-level hiring since 2023--and show that technologies can worsen welfare in adversarial settings. 

---
# RISE: Reconstructing Interactive 3D Scene from a Single Image 

**Authors**: Xiaocong Zeng, Zehuan Huang, Yiran Qin, Yihang Jiao, Yuzhi Zhang, Guangcong Wang, Dongyang Kuang, Ruimao Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.38588)  

**Abstract**: Interactive 3D scenes serve as the foundational infrastructure for embodied AI, digital twins, and immersive metaverses. Existing methods still fail to directly reconstruct interactive scenes with part-level articulated structures for fine-grained physical interactions. The primary challenges lie in integrating fine-grained, interactable object modeling with holistic scene layouts, and in recovering detailed interactive properties from limited supervision. To bridge this gap, we introduce the task of Single-Image 3D Interactive Scene Reconstruction. By unifying fine-grained object articulation with holistic scene synthesis, this task enables the efficient derivation of simulation-ready environments from real-world observations, representing a pivotal step toward the scalable creation of interactive digital worlds. To solve the task, we propose RISE, a unified framework that extends the coarse-to-fine 3D reconstruction pipeline into an interactive paradigm. The coarse stage reconstructs rough object geometry and scene layout, while the fine stage refines object geometry and appearance. To infer interactive properties, we introduce a Generative Articulation Estimation (GAE) module between the coarse and fine stages. By extracting articulation parameters directly from compact coarse-stage representations, GAE efficiently recovers interactive properties while decoupling joint reasoning from entangled geometry. Furthermore, by reformulating articulation estimation as a 4D generative task, GAE leverages 3D priors to ensure geometric- and motion-aware predictions. To evaluate reconstructed interactive scenes, we further introduce three sets of metrics that assess scene reconstruction and interactive property recovery. Experiments on both holistic interactive scene and single articulated object reconstruction demonstrate that our method generates high-quality interactable assets. 

---
# When Does Symbolic Structure Help Retrieval from Meeting Archives? Comparing Evidence Gathering and Precedent Search 

**Authors**: Takumi Yamaguchi, Kazuki Takasan, Daisuke Hashimoto  

**Link**: [PDF](https://arxiv.org/pdf/2612.38552)  

**Abstract**: Advances in large language models (LLMs) and retrieval-augmented generation (RAG) have made grounded question answering widely practical. In enterprise settings, a natural application is supporting decision-making over meeting archives. Such archives face two distinct retrieval needs: gathering broad evidence across meetings, and finding historical precedents from a current situation and task alone. Unstructured summaries blend context, actions, and outcomes into one vector, whereas open entity-relation graphs add extraction and LLM cost without fixed type boundaries. We study a Schema-Fixed, Content-Open neuro-symbolic episodic memory that structures episodes into utterance-grounded Situation ($S$), Task ($T$), Action ($A$), and Result ($R$) types, forming the STAR schema, and extracts STAR-typed concept tags separately from $S$ and $T$ at write time. Across two within-series dense-retrieval benchmarks on 55 International Computer Science Institute (ICSI) meetings totaling 1,145 episodes, structuring reveals a task- and budget-dependent trade-off. For broad evidence gathering, unstructured summaries achieved the highest criterion recall under dense retrieval at the largest retrieval budget we tested, whereas BM25 and hybrid search showed no such advantage. In an exploratory precedent-retrieval study, combining episode text with concept tags from STAR's $S$ and $T$ fields achieved the highest Recall@1 in our main comparison. STAR $S,T$ tags also substantially beat untyped summary tags, and swapping $S,T$ alignments reduced Recall@1. These results suggest typed schemas best serve queries targeting specific episode parts, while unstructured text remains a strong default for broad dense evidence gathering. Finally, we share an enterprise use case and preliminary expert evaluation on real organizational decision-support data. 

---
# Right Paper, Wrong Answer: Evidence Use and Computational Intelligence in Scientific Question Answering 

**Authors**: Vanessander De Matos Muinge, Ufuk Tanrıverdi, Maula Ahmad Syakur  

**Link**: [PDF](https://arxiv.org/pdf/2612.38531)  

**Abstract**: Retrieval-augmented systems often find the right scientific paper and still answer wrongly. The IEEE CIS Technical Challenge requires every team to use the same model, Olmo-3.1-32B-Instruct. In our entry, the needed fact was already in the prompt for most wrong answers, so we treated the task as a problem of evidence use, not evidence search. Our submitted system fuses keyword and semantic search, trusts a named paper only when the search results confirm it, keeps passages in page order and uses the challenge's short starter prompt. It scored 64.76 on the public test and reached the top 20 in the final ranking. We also tested computational intelligence (CI) methods on the same problem: fuzzy aggregation, selection by self-certainty and a Choquet integral, a genetic algorithm, and low-rank adaptation (LoRA). None gave a confirmed gain, and each failed on an assumption that we could measure. The council's decider changed its choice when the answers were reordered, confidence rewarded fluent copying of wrong evidence, retrieval had little room to improve, and the adapters copied the form of their training answers. For each method, we report its assumption and how we checked it. 

---
# How Models Memorize vs. Generalize: Intervening via Features and Labels 

**Authors**: Rishi Singhal, Jung-Eun Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.38506)  

**Abstract**: Although deep learning is widely adopted for its capability to fit training data effectively, it often memorizes outliers and/or mislabeled instances, a phenomenon known as label memorization. Despite this, there has been no clear distinction between memorization and generalization at the feature level, and how they interact with label memorization. Hence, in this paper, first, we precisely distinguish feature memorization from feature generalization and define the conditions under which they occur. Second, we investigate the interactions among feature memorization, feature generalization, and label memorization, revealing that label memorization suppresses feature memorization while causing feature generalization. These findings offer a systematic understanding of memorization and generalization in deep neural networks. 

---
# Farsight: A Database-Native Framework for LLM-Backed Query Processing 

**Authors**: Ashwin Gerard Colaco, Sarvesh Pandey, Vishal Chakraborty, Sharad Mehrotra  

**Link**: [PDF](https://arxiv.org/pdf/2612.38503)  

**Abstract**: Large language and vision models now let analysts pose cross-media queries over relational data such as "list the distinct outcomes across a corpus of dialogues", "join reviews of opposite sentiment", or "flag pricey products whose photo shows a defect". Existing systems contribute two things at once: a language of semantic operators (sem_filter, sem_map, sem_join) for asking such questions, and a custom engine that runs them cheaply. We keep the operators but change the engine. Each operator's output becomes a virtual column, declared in one statement with a domain and an enrichment function; its entries, or cells, are filled on demand by an LLM, an ML model, or an external API, and the analyst's query is plain SQL. Farsight realizes this as middleware over an unmodified SQL engine. For every virtual column a query references, it synthesizes a probe query, ordinary SQL that the database's own optimizer plans and runs, returning the cells whose value can still change the answer; it enriches them in an iterative loop and re-probes until none remain. Relational structure often settles an answer while leaving most cells uncomputed, e.g., a DISTINCT over 361,822 dialogues resolves in 192 model calls. Farsight is lossless: as long as every model output lies in its column's declared domain, the answer is identical to running the model on every cell the query touches, at a fraction of the calls. Enriched cells persist as ordinary data, so later queries reuse them. 

---
# CONTRA-KD: Continuous Trajectory Alignment for Knowledge Distillation 

**Authors**: Dat Dao, Bach Phan, Linh Ngo Van, Duc Anh Nguyen, Thanh Hong Nguyen  

**Link**: [PDF](https://arxiv.org/pdf/2612.38488)  

**Abstract**: While Knowledge Distillation (KD) enables efficient compression of LLMs, current methods focus on matching discrete layer outputs, which fails to capture the continuous, dynamic nature of feature evolution within these models. We propose CONTRA-KD, a new paradigm for KD that reframes the process through continuous-time dynamics and the ordinary differential equations (ODE)-based nature of LLMs. We first learn a student-to-teacher correction flow in feature space using Rectified Flow, which provides a geometrically simple and stable transport path between intermediate representations. We then introduce a curriculum-based distillation strategy that guides the student to progressively follow this flow, targeting dynamic intermediate targets throughout the training process. This design enables the student to align not only with the teacher's representations but also with its underlying feature dynamics, while remaining orthogonal and complementary to standard output-level distillation objectives. Extensive experiments across multiple teacher-student pairs and instruction-following benchmarks demonstrate that CONTRA-KD consistently improves distillation performance and training stability over strong baselines. 

---
# Right Feature, Right Place: Residual-Driven Construction of Cauchy-Adaptive Physics-Informed Neural Networks 

**Authors**: Xin Li, Yunyang Li, Zhihong Jeff Xia  

**Link**: [PDF](https://arxiv.org/pdf/2612.38473)  

**Abstract**: At finite network size, physics-informed neural networks must represent distinct spatial structures that coexist and evolve. We introduce Cauchy-Adaptive Physics-Informed Neural Networks (CAPINN), which use PDE residuals to jointly select feature families, locations, and scales from a supplied Cauchy, tanh-derived, and Gaussian dictionary. Selected geometry is frozen, coefficients are jointly refitted, and bases are reconstructed across time intervals without interior solution labels. Candidate evaluation is parallelized on GPUs. Experiments span one- and two-dimensional PDEs and structured 5D-100D radial benchmarks. CAPINN reaches relative $L^2$ errors below $10^{-6}$ on Benjamin-Ono and Peregrine rational waves, and 0.023% vector-velocity error on two-dimensional sine-lid cavity flow versus 0.152% for parameter-matched Physics-Informed Gaussians. Controlled ablations distinguish dictionary access from effective construction: removing Cauchy features raises rational-wave errors by over three orders of magnitude, while fixed or random construction from the full dictionary leaves errors of 0.47-1.01 on Benjamin-Ono and wide Peregrine at budgets where residual-guided construction reaches below $10^{-3}$. Smooth heat controls select no Cauchy features, while dominant Cauchy components on rational waves align with analytic pole trajectories withheld from training. Together, these results support compact representations built through joint adaptation of feature family and geometry to spatial structure and temporal evolution. 

---
# Safety-Aware Multi-Objective GIT-BO for High-Dimensional Treatment-Protocol Optimization 

**Authors**: Aidos Taiyr, Ramazan Nabidolla, Hari Mohan Rai  

**Link**: [PDF](https://arxiv.org/pdf/2612.38472)  

**Abstract**: Insulin-pump settings for type 1 diabetes are tuned by slow trial and error, and a wrong setting can cause hypoglycaemia. We treat the tuning of 32 pump settings as a constrained two-objective black-box problem: maximise time in range, minimise glycaemic variability, and keep time below range at or under 4%. Our method, SAMO-GIT-BO, extends GIT-BO, a high-dimensional Bayesian optimiser built on the tabular foundation model TabPFN v2, with Chebyshev scalarisation, a subspace from both objectives, and a TabPFN safety classifier that weights and filters candidates. In the simglucose simulator (three virtual adults, five seeds each), SAMO-GIT-BO makes $4.5 \pm 1.4$ unsafe evaluations per 100-step run against $16.0 \pm 5.1$ for unconstrained GIT-BO, a 3.6-fold reduction ($p_{\mathrm{Holm}} < 0.001$) at the same hypervolume. The GP baselines qNEHVI and qParEGO remain stronger at this dimension. As a classifier, the TabPFN safety model reaches ROC-AUC $0.941 \pm 0.036$ on unseen patients and is the best of five models with 20-100 training points, but at a 0.5 threshold it still misses 42% of unsafe protocols (mean over the three held-out patients). All results come from simulation. 

---
# AfriNameBench: Evaluating Cultural Understanding and Fairness of Large Language Models on African Personal Names 

**Authors**: Blessing Ngozi Uzor, Umar Faruk Abdullahi, Abdulhamid Abubakar, Oyinkansola Onwuchekwa, Falalu Ibrahim Lawan, Nuhu Ibrahim, Amanuel Gizachew Abebe, Alfred Malengo Kondoro, Daud Abolade, Tadesse Destaw Belay, Sukairaj Hafiz Imam, Seid Muhie Yimam, Shamsuddeen Hassan Muhammad  

**Link**: [PDF](https://arxiv.org/pdf/2612.38467)  

**Abstract**: African personal names encode cultural meaning, lineage, birth circumstances, and gender. Yet multilingual benchmarks rarely test whether large language models (LLMs) understand these naming systems. We introduce AfriNameBench, a benchmark of 1,627 curated personal names from 10 African languages across West, East, Horn, and Southern Africa. The benchmark assesses meaning, language of origin, validity within a target language, and conventional gender usage. We evaluate 14 models (3 frontier and 11 open-weight). Frontier models lead the best open model by about 25 to 34 points on Meaning, but this advantage almost disappears on Gender. Models fail on most unisex names, and most models, including all frontier models, lean towards boys when wrong. Performance also splits sharply within a single country: frontier models identify almost every Igbo and Yoruba name, but only about a third of Hausa and Fulfulde names. Larger open models are more accurate, but they still trail frontier models and guess more often instead of abstaining. Native speakers of seven languages confirm that models often invent name meanings, and sometimes assign names to the wrong language. 

---
# Padong: Continuous-Time Wave Sequence Architecture for Asynchronous Trajectories and Oscillatory Systems 

**Authors**: Byunggu Yu, Justin Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.38462)  

**Abstract**: Real-world continuous trajectories and oscillatory signals unfold over asynchronous physical time, yet prevailing sequence architectures either assume a rigid discrete clock or incur heavy sequential latency from iterative numerical differential equation solvers. To attack these conceptual limitations, we introduce Padong (pronounced pah-dohng), a solver-free continuous-time wave sequence architecture for asynchronous trajectories and oscillatory systems. Within each layer, non-local damped wave interference (PadongInterference) propagates phase-resonant signals across arbitrary elapsed gaps $\Delta\tau_{ij} = \tau_i - \tau_j$, while consecutive associative wave integration (DAWINLinear) advances local quadrature states in $\mathcal{O}(\log L)$ parallel depth. Theoretically, we prove that standard rotary position embedding (RoPE) attention logits emerge identically as the frictionless, uniform-grid boundary limit ($\gamma_h \to 0^+$, $\tau_i = i$) of Stage 1 damped wave interference, and we establish strict continuous-time causality and bounded wave-state stability under positive minimum sampling intervals. Across 12 parameter-matched benchmark tasks (10 seeds) against nine comparators and ablations---Padong-Linear, Padong-Undamped, DAWIN-Transformer, Time-Transformer, RoPE-Transformer, ContiFormer, GRU-D, Mamba, and S5---Padong achieves the lowest error on real-world pedestrian motion forecasting (0.1710 ADE, 10/10 seed wins over all 7 external comparators, $p < 0.001$) and out-of-range damped oscillator extrapolation (0.4028 NRMSE), preserves long-horizon ($L = 512$) wave recall (0.1378--0.1525 NRMSE), exhibits strong $\Delta t$-intervention sensitivity (+529.98% error shift vs. +0.13% on a $\Delta t$-irrelevant control), and accelerates $L = 4,096$ forward inference by 2.98x over ContiFormer (with 66.6% lower peak VRAM) and 9.43x--30.04x over reference PyTorch recurrences. 

---
# Anomaly Detection in Industrial Settings: Are Autoencoders Still Enough? 

**Authors**: Dennis Rotondi, Leonardo Lavalle  

**Link**: [PDF](https://arxiv.org/pdf/2612.38447)  

**Abstract**: Anomaly detection is a rapidly growing field, and Autoencoders have become a widely adopted method for identifying anomalous samples through the use of a threshold on the reconstruction error. In this study, we introduce a novel extension of Convolutional Autoencoders to address the challenge of handling datasets with multiple categories, such as the MVTec AD dataset containing industrial products. Previous solutions for this benchmark have utilized separate models for different sub-categories, like objects and textures. Our approach instead utilizes a single model, trained on all classes simultaneously, with the incorporation of denoising and contractive strategies to improve anomaly detection performance. Additionally, a classification module is integrated on the latent space to determine the optimal threshold for each class, resulting in a significant improvement of over 1.5 times compared to the baseline model. 

---
# Agentic Performance Analysis of Heterogeneous and Large-Scale Parallel Applications 

**Authors**: Dragana Grbic  

**Link**: [PDF](https://arxiv.org/pdf/2612.38436)  

**Abstract**: Performance tools for parallel applications produce profiles and traces from tens of thousands of processes, attributed to calling contexts on CPUs and GPUs, and interpreting them requires expertise in how they were measured. AI agents can write code and reason over data, but when they read performance databases directly, they can misinterpret the measurements. We present an agentic workflow for analyzing the performance of parallel applications, in which an AI agent queries HPCToolkit databases through hpcanalysis, an interface that encodes the semantics of the measurements, and is guided by an analysis methodology that proceeds from the structure of the measurement to profiles and traces.
We applied this workflow to two executions. For a hybrid CPU-GPU execution of QMCPACK on Aurora, the agent discovered that the GPUs were busy only 10.7% of the time and that the OpenMP worker threads spent most of their time waiting for the main thread of each MPI rank. For an execution of LAMMPS on Frontier across 32,768 MPI ranks with 3.5 TB of performance data, the agent discovered that waiting across MPI ranks reflects coupling rather than load imbalance and that machine-wide stalls can spread across the whole machine within 60 ms. On seven performance databases of six additional parallel applications, the agent with the interface and the guidance recovered 20% more checklist items describing critical performance features than the agent reading the raw performance data directly. 

---
# Post-hoc detection of AI-generated proteins from sequence alone 

**Authors**: Jonathan R. Ouyang  

**Link**: [PDF](https://arxiv.org/pdf/2612.38435)  

**Abstract**: Artificial intelligence tools for de novo protein design are revolutionizing biology. As generation of proteins with diverse functions continues to advance, dual-use concerns of this technology for bypassing biosecurity screening become increasingly relevant. These concerns motivate methods for assessing the provenance of protein sequences. Statistical watermarking, the main approach to provenance, requires cooperation during development of the generator model and is ineffective against the widespread open source ecosystem of design tools. Therefore, we present ALIBI, a post-hoc screening ensemble model which detects AI-generated proteins from sequence alone. ALIBI exhibits cross-model generalization. Trained against a set of ProteinMPNN, ESM-IF, ProtGPT2 and EvoDiff sequences, it flags 98.8% and 97.5% of held-out ProteinMPNN and ESM-IF designs respectively at a 1% False Positive Rate (FPR), and 90.5% and 76.0% at a 0.1% FPR. We achieve AUROC > 0.998 across all model families except EvoDiff (0.959 and 0.968). ALIBI then generalizes without further training to other MPNN-family models (100% of SolubleMPNN designs, 100% of LigandMPNN designs), de novo backbone generation (100% of ProteinMPNN-redesigned RFdiffusion3 backbones and 98.2% of RFdiffusion3's default sequences) and to Frame2seq (96.5% of designs). At a 0.1% FPR, ALIBI flags 95% of post-2022 PDB proteins marked as designed without annotated design method (63 of 66) and none of 225 natural controls. Candidate sequences that evade ALIBI are less designable: 23.5% of unflagged candidates on de novo backbones keep the designed fold, against 66.4% of flagged ones. We anticipate that post-hoc detection will become an increasingly important complement to existing biosecurity screening methods. 

---
# Conservation Laws in Parameterized Quantum Circuits: Complete Characterizations and Rank Separation 

**Authors**: Viet Nguyen, Tung Dao, Hoang Ta, Nhat Ho, Tuan Quang Dam  

**Link**: [PDF](https://arxiv.org/pdf/2612.38417)  

**Abstract**: Conservation laws provide a precise description of parameter combinations that cannot change under gradient flow. While such invariants have been studied extensively in classical neural networks, their role in parameterized quantum circuits (PQCs) is substantially less understood because the trainable unitary, the measurement observable, and the circuit architecture jointly determine which parameter directions are visible to optimization. We develop a geometric theory of local smooth data-independent conservation laws for PQCs and use it to characterize the active training dimension of widely used Basic Entangler and Strongly Entangling architectures. Using the differential geometry of the measurement map, we expose two distinct sources of inactive directions: unitary-parametrization redundancies and nontrivial unitary motions that are invisible to the readout observable. For commuting trainable blocks, we show that all conservation laws arise from linear invariants associated with a fixed matrix nullspace, yielding a complete characterization of Basic Entangler circuits at arbitrary width and depth. For noncommuting circuits, we derive stabilizer-induced laws and establish completeness for two-layer Strongly Entangling circuits and a class of two-layer circuits with Clifford entanglers under explicit readout and support conditions. We further construct circuits whose Lie closure rank exceeds the instantaneous Jacobian rank by an amount that grows with circuit width, showing that invisible directions at a single point can overestimate the number of conservation laws. Experiments on synthetic data and CIFAR-10 confirm the predicted invariants during training. 

---
# Exploiting Long-Horizon Temporal Redundancy in Video Streams to Build Compact Visual Memory for Intelligent Assistants 

**Authors**: Tianhua Xia, Kai Zhang, Xinyuan Zhang, Stefano Ambrogio, Jieyu Lin, Sai Qian Zhang, Xin Luna Dong, Barbara De Salvo, Chiao Liu, Ziyun Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.38416)  

**Abstract**: Personal assistants need compact visual memories that preserve fine detail for questions unknown at capture time. We introduce \textbf{LongViM}, a Visual Token Memory framework that exploits long-horizon temporal redundancy across hours and days to \emph{compress repetition without erasing changes}. During online memory construction, a learned Rate Selector guides a learned variable-rate Tokenizer to preserve new evidence while compressing recurring content. At query time, a keyframe-conditioned Decoder combines compact tokens with historical references to recover detailed observations. We also introduce \textbf{LongViMQA}, comprising fine-grained visual questions spanning seven days of personal recordings. Across three benchmarks and two vision-language models, LongViM achieves \textbf{$5000\times$ compression} relative to raw RGB video while retaining 85--99\% of uncompressed-frame VQA accuracy. On LongViMQA, it delivers \textbf{43\% higher VQA accuracy} than the strongest evaluated SOTA at $2000\times$ compression. At $8000\times$, it still outperforms the best $1000\times$ baseline using \textbf{only one-eighth the storage}. These gains extend to retrieval-based QA, with a \textbf{37.9\% accuracy improvement} over SOTA methods at $8000\times$ compression. 

---
# How Many Samples Does an LLM Agent Need to Play a Mixed Equilibrium? 

**Authors**: Kumar Sanatan, Ayush Kumar Singh, Satendra Kumar, Sarmistha Das, Sriparna Saha  

**Link**: [PDF](https://arxiv.org/pdf/2612.38412)  

**Abstract**: An LLM agent in a game can pay for extra samples and combine them into one decision. We ask how many samples it needs, and how to combine them, when the equilibrium is mixed. Both depend on the distribution $\pi$ of one sample's action, which the prompt and the decoding fix. For two-player zero-sum games we give exact exploitability curves in the number of samples $n$ for five rules, from plurality vote to solving the game restricted to the sampled actions. We also characterize the average play reachable by rules playing sampled actions: with independent samples, it is the set of mixed strategies $x$ with $x(B)\ge\pi(B)^n$ for every set of actions $B$, a special case of a classical theorem on random sets, and samples that share a context can only shrink this set. This gives the least budget $n^\star$ for the equilibrium. The best rule depends on the opponent: the restricted game against one who sees the samples, and against one who knows only the model and the rule, a random ranking of the actions, which plays the equilibrium from $n^\star$ samples. On existing records, the predictions agree with all 36 plurality-vote cells from six models, with $\pi$ estimated from separate single draws and nothing fitted. In a three-action game a 16-sample vote cost Llama-3.3-70B 16 times the tokens of one sample and left it more than twice as exploitable, while the random ranking needs 4 samples. In Matching Pennies the same model plays Tails so rarely that its estimated budget is 83 samples (95% interval 15 to 3286), and the prompt must change. In a later test with every design fixed in advance, GPT-4o-mini's budget there was 15 samples, and from 15 samples the random ranking had exploitability 0.008 against 0.5 for the vote. About half of the measured aggregation gains came from a higher parse rate. 

---
# Context-induced functional states configure flexible computation in large language models 

**Authors**: Ningyu Xu, Xuanjing Huang, Xipeng Qiu  

**Link**: [PDF](https://arxiv.org/pdf/2612.38319)  

**Abstract**: Flexible behavior requires neural systems to dynamically configure computation in response to changing contexts. Research on human cognition has identified representational properties critical for such flexibility, yet how abstract task information inferred from context becomes functionally organized to guide subsequent processing remains unclear. Large language models (LLMs) also exhibit context-dependent flexibility, raising questions about whether and how they achieve such functional organization, and what they might reveal about the computational principles underlying flexible cognition. Here, we identify a context-induced, functionally effective internal state in a pretrained LLM, enabling us to investigate its formation, organization, and computational roles. This state emerges at an intermediate stage of processing, and its organization becomes increasingly consistent across contexts as evidence about the task accumulates. Within this state, task-associated activity shared across queries and structured, task-conditioned query variation play partially dissociable yet complementary computational roles. Crucially, selective manipulation of the state can redirect predictions by reconfiguring the subsequent processing of the same query according to an alternative task. Together, these findings support a functional-state framework for flexible computation without parameter updates. Parallels with representational properties identified in human cognition suggest potentially shared organizational principles underlying flexible computation in biological and artificial neural systems. 

---
# 2CWAIL: Disentangling Suboptimality from Dynamics Mismatch in Cross-Domain Imitation Learning 

**Authors**: Ngoc Minh Luu, Mohammad Abdi, Minh Duong Nguyen, Nathaniel D. Bastian  

**Link**: [PDF](https://arxiv.org/pdf/2612.38318)  

**Abstract**: Imitation Learning (IL) usually assumes demonstrations that are optimal, action-labelled, and generated in the same domain as the learner. We study the setting in which all three assumptions fail at once: suboptimal, action-free demonstrations collected in a source domain whose transition dynamics differ from the learner's. Existing confidence-based methods use source-quality information to reweight imperfect demonstrations. Such information alone does not establish whether a source transition is compatible with target dynamics, motivating an additional target-compatibility signal. We propose Cross-domain Confidence Weighted Adversarial Imitation Learning (2CWAIL), a unified framework with three components: (i) a cycle-consistent latent alignment module that maps source expert observations into the target latent space without paired data; (ii) an Inverse Dynamics Model (IDM) that recovers proxy actions in the target domain, enabling imitation without expert actions; and (iii) a cross-domain confidence weighting scheme that adjusts supplied or predicted source-confidence scores using the Kullback-Leibler (KL) divergence between learned transferred and target transition models, and reweights the Generative Adversarial Imitation Learning (GAIL) objective accordingly. Extensive experiments on continuous-control benchmarks with imperfect demonstrations demonstrate that 2CWAIL consistently outperforms existing confidence-based IL methods, both within the source domain and under cross-domain transfer. 

---
# WorldRUA: Zero-Shot Robot-Use Agents with a Built-in World Model 

**Authors**: Guangyang Wu, Zhibin Qin, Wenting Luan, Xiufeng Song, Wenzhen Li, Xinchao Wang, Yongbin Zheng, Xiaohong Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.38306)  

**Abstract**: Robot-use agents let an off-the-shelf language-model agent operate a robot through software, with no robot data and no training. A coding agent, however, owes much of its competence to its environment: a repository keeps what it has learned, and tests check a change before it ships. A robot's world offers neither and has no undo, so robot-use agents learn by trial and error on the robot and largely relearn in every task. We argue that the agent should grow its own world model while it acts, and present WorldRUA, which rehearses every program in this model and runs on the robot only the steps that the rehearsal certifies as safe. Growing the model raises three questions. How much to model: only enough to decide the next step, a criterion we call plan sufficiency, which yields a foveated model, coarse everywhere and precise where the next contact depends on it. When to look: only when a step cannot be certified; the model then names what is in doubt, and the agent actively moves a camera to find out. What to keep: the model itself, which is persistent and stays with the scene, so later tasks start from what is already known. On RoboTwin 2.0, WorldRUA succeeds in 90.6% of episodes, against 85.0% for the strongest robot-use agent with the same agent model, and takes 37% less time per episode. The gain holds with a weaker open-weights agent model, with which WorldRUA takes 58% fewer environment steps than the same baseline on LIBERO-PRO. Relative to the stronger model, the weaker one doubles the model calls but adds only a tenth more environment steps: its extra trial and error stays in the world model, off the robot. On a real dual-arm robot, the same system completes 8 of 12 trials across three multi-stage tasks without human intervention, against 5 for the best prior robot-use agent, and scene memory makes later tasks in a familiar scene 1.7x faster. 

---
# Beyond Uniform Fisher Non-Degeneracy: Exploratory Compatible Regression for Policy Optimization 

**Authors**: Ankur Naskar, Naman Saxena, Swetha Ganesh, Washim Uddin Mondal, Vaneet Aggarwal  

**Link**: [PDF](https://arxiv.org/pdf/2612.38297)  

**Abstract**: Global convergence analyses of policy gradient methods often rely on uniform Fisher non-degeneracy and strong function approximation assumptions. We show that a widely used combination of these assumptions, when imposed at every parameter, restricts the objective landscape and forces the objective to be constant when approximation error is zero. We relax these requirements by controlling average underestimation rather than mean-squared approximation error, and requiring the update estimation problem to remain well-conditioned under a separate action-sampling distribution. Based on these conditions, we modify natural policy gradient by sampling actions from a separate behavior policy when estimating updates, while retaining the current policy's state distribution and advantage function. The resulting direction can remain nonzero at suboptimal stationary points where conventional natural policy gradient stalls. For fixed problem parameters, the method reaches $\epsilon$ accuracy up to an additive approximation error using $O(\epsilon^{-2}\log^2(1/\epsilon))$ expected transitions for discounted reward with restarts and $O(\epsilon^{-2}\log^4(1/\epsilon))$ transitions for average reward on one continuing trajectory. We verify the conditions for several policy classes, including continuous-space and neural policies, and demonstrate the benefits of the modified updates in numerical experiments. 

---
# Agreeing on Allocation: Shared-Prefix Selective Adaptation for Frozen Speech Codecs 

**Authors**: Shuanglin Li, Ruxiao Qian, Yibo Duan, Xuyang Xing, Sheng Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.38256)  

**Abstract**: Neural speech codecs typically allocate a uniform code budget across all frames. Adaptive frame-wise allocation can improve coding efficiency but often requires retraining or extra signaling. We introduce Agreeing on Allocation, an offline post-hoc method that distributes a fixed code budget across frames of an utterance in frozen codecs. Using the mandatory first-stage residual vector quantization (RVQ) codes as a shared prefix, the encoder and decoder independently recover the same budget-constrained stage assignment without frame-wise signaling. However, agreement alone does not ensure better reconstruction. We therefore add selective deployment, in which the encoder compares proposed and reference reconstructions at the same budget using fidelity and perceptual criteria and signals only an utterance-level choice. On held-out data, we report pointwise upper confidence bounds on unconditional cluster-level PESQ-drop risk relative to the reference, conservatively counting accepted clips with failed PESQ scoring as possible drops. Objective evaluations show codec-dependent quality gains at matched budgets, while a descriptive listening study evaluates ungated proposals rather than the deployed selective policy. Selective deployment reduces observed cluster-level PESQ-drop events relative to always deploying the proposal. 

---
# Gated and Higher-Rank Delta Learning 

**Authors**: Steve Ta, Yifan Zhang, Shuzhen Li, Jianyi Zhang, Hossein Valavi  

**Link**: [PDF](https://arxiv.org/pdf/2612.38228)  

**Abstract**: Deep Delta Learning (DDL) corrects one key-value prediction per sublayer, leaving the residual state unchanged in directions orthogonal to the key. We derive two extensions from a common weighted ridge regression objective. In Gated Delta Learning (GDL), a ridge penalty scales the entire incoming state by $\gamma_l=1-\eta_l\lambda_l$. DDL-2 jointly corrects the $r$ most recent predictions with an update of rank at most $r$. GDL-2 combines both extensions. For the resulting update, we derive a descent condition and the spectrum of the homogeneous operator. At a fixed pretraining budget, GDL-2 achieves the lowest LAMBADA perplexity when its learned window weights initially favor the current key. Initializing those weights equally gives the highest mean accuracy on BABILong QA1-QA5 with distractors. Rank-1 GDL leads on MQAR and StateBench. The trained models rely on directions that carry little energy. Across four windowed checkpoints, the leading singular component captures 95.8-98.7% of correction energy on average. Keeping only that component raises next-token loss on every tested window, even after we restore the original norm. A layer's influence can also persist as its write fades. Gating reduces the fraction of a write retained six layers later, yet skipping the source layer changes later updates by similar amounts with and without the gate. 

---
# REEF: Self-Configuring Laboratories for Autonomous Scientific Discovery 

**Authors**: Sucheendra K. Palaniappan, Ayako Yachie, Yukiko Matsuoka, Samik Ghosh, Hiroaki Kitano  

**Link**: [PDF](https://arxiv.org/pdf/2612.38216)  

**Abstract**: An AI system that carries out a full cycle of scientific discovery must configure its laboratory as well as choose its experiments. Successive experiments often need different equipment, so the system must decide which instruments are installed, how samples and materials move between them and in what order operations run, and revise these decisions as the discovery proceeds. We present REEF (Reconfigurable Experimental Execution Framework), which treats the laboratory configuration as a variable of the discovery process. REEF simulates the equipment, material flows and schedules available at each step and compares policies for changing them. We replayed experiment-by-experiment reconstructions of the discoveries of induced pluripotent stem (iPS) cells and CRISPR-Cas9 on present-day equipment. The best policy depended on the path and on how predictable it was. Over 30 paired simulations per path, a laboratory with a fixed core and mobile modules finished a median of 70 and 96 days earlier than one that installed equipment as each experiment required, assuming two-hour moves. At 48 hours per move, mobility lost 29 days on iPS but saved 25 on CRISPR. Installing every instrument in advance was fastest, but only with the whole sequence known beforehand. When each later experiment had an even chance of being replaced, mobility overtook it in 28 of 30 iPS runs and 19 of 30 CRISPR runs. Two programmes sharing one laboratory finished 84 days sooner than in separate laboratories, whereas sizing the shared inventory to the larger programme delayed them by 122 days. Timings are planning estimates. Physical execution and a laboratory that improves its own configuration policy remain open tests. REEF, its data and all results are available at this https URL. 

---
# CREST: Contrastive Metric Learning for Perturbation Modeling and Retrieval 

**Authors**: An Wang, David Richmond, Meena Subramanian, Alexander P. Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.38195)  

**Abstract**: In target and drug discovery, the vast combinatorial space of genetic and compound perturbations makes exhaustive screening intractable, positioning candidate retrieval -- the in silico prioritization of promising conditions for physical validation -- as a central practical application. Yet current models frequently fail to rank candidates reliably across unseen cellular contexts, suffering from mode collapse, a behavior encouraged by pointwise reconstruction losses that lack geometric constraints to separate distinct perturbation signatures. We present CREST (Contrastive Retrieval of Expression State Transitions), a metric learning framework that co-embeds context-conditioned perturbation queries and measured transcriptional responses via contrastive alignment, learning a shared geometry that separates distinct conditions for similarity-based candidate ranking. On LINCS L1000 profiles, CREST substantially outperforms all evaluated baselines on candidate retrieval under cell line holdout, and as context diversity scales to 92 cell line-modality pairs, CREST exhibits near-linear gains in retrieval, while capacity-matched pointwise models remain nearly flat. Beyond candidate ranking, CREST's discriminative space flexibly extends to transcriptional response prediction: retrieving nearest-neighbor reference profiles for unseen queries yields response estimates that match or outperform dedicated models. Moreover, CREST extends natively to multi-context single-cell Perturb-seq: on a recently released benchmark for inverse perturbation retrieval across unseen contexts, it significantly outperforms 12 of 13 baselines and achieves near-parity with the top method despite training on fewer cellular contexts. Overall, CREST highlights contrastive metric learning as an effective, scalable foundation for candidate prioritization and perturbation response prediction within a single geometric framework. 

---
# PAIR: A Private Agentic Ideation Recommender 

**Authors**: Rafet Sifa  

**Link**: [PDF](https://arxiv.org/pdf/2612.38177)  

**Abstract**: Researchers face numerous choices as to which direction to pursue once a study is completed. Among these, the choice of the next research question plays an important role in turning a paper into a new contribution. However, while hosted large language models (LLMs) nowadays readily propose such directions, deriving them without exposing unpublished intermediate ideas still poses challenges to research groups. Addressing this challenge, we present PAIR, a Private Agentic Ideation Recommender that keeps novelty-bearing intermediate ideas on a single local workstation. We discuss the steps from a single prompt to PAIR and describe its finite-state design, in which local language models generate, critique, revise and ground candidate ideas, a leakage gate admits only their masked abstractions to an optional masked consultation and a local pairwise tournament selects the recommendation. Blind pairwise evaluations by three LLM judges on 59 papers from two domains reveal that PAIR recommended research directions of higher judged overall merit than a generic single-prompt approach, a best-of-four sampling approach and an unmasked cloud workflow on the same paper text. The hosted model consulted by PAIR never received a candidate idea but only masked abstractions approved by the leakage gate, whereas in the unmasked cloud workflow it generated, critiqued and synthesized every idea and exchanged about five times as many tokens, most of them for the public paper text. 

---
# GeoCLNO: Geometry-Conditioned Complex-Linear Neural Operator for Surface Current Prediction Toward RCS Analysis of 3-D PEC Targets 

**Authors**: Ya-Ting Zhou, Yongsheng Zhou, Bing Han, Ming Jin, Fei Ma, Fan Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.38170)  

**Abstract**: Efficient surface current prediction for three?dimensional (3-D) perfect electric conductor (PEC) targets provides a physical basis for rapid electromagnetic scattering analysis in radar applications. Existing prediction methods use joint nonlinear networks to map inputs to surface current density but overlook the conditional complex linearity between incident excitation and surface current implied by the electric field integral equation at fixed geometry and frequency, remaining sensitive to incident-condition coverage in training data. More?over, surface current prediction must account for both nonlocal electromagnetic coupling and local current variations: dense global interactions are costly, whereas local propagation alone cannot capture long-range coupling. To address these issues, we propose a Geometry-Conditioned Complex-Linear Neural Operator (GeoCLNO). First, a geometry-conditioned response operator learning method based on the conditional complex-linear structure of the electric field integral equation is proposed. It separates the generation of geometry- and frequency-dependent response operator parameters from excitation-driven complex-linear propagation, reducing dependence on dense incident-condition sampling during training. Second, a geometry-conditioned complex?linear spatial operator sequentially applies global low-rank propagation and local neighborhood difference-based correction to capture nonlocal electromagnetic coupling and local current variations, respectively, while controlling spatial interaction costs and preserving complex linearity. In few-shot incident-angle experiments with 120 training samples, the proposed method achieves an average relative L2 error of 3.898% for surface current density across two sampling strategies, with an average error reduction of 73.5% relative to Linear Attention Neural Operator (LinearNO). 

---
# Diversity-Preserving RLVR via Information Projection 

**Authors**: Yunlong Hou, Xintian Pan, Fengzhuo Zhang, Jiachun Pan, Zhichao Hou, Dirk Bergemann, Zhuoran Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.38168)  

**Abstract**: Reinforcement Learning with Verifiable Rewards (RLVR), exemplified by Group Relative Policy Optimization (GRPO), is widely used for post-training of modern generative models. Although GRPO improves reasoning accuracy, it can also over-sharpen model output distributions, suppressing alternative correct responses and reducing solution diversity. We mitigate this issue through information projection, seeking the policy that best preserves the response diversity of the base model at a target expected reward. Divergence from the base policy serves as a proxy for diversity loss. To this end, we propose $\beta$-Bregman Policy Optimization ($\beta$BPO), a family of representation-based policy updates derived from information-projection dynamics under $\beta$-Bregman divergences. In a tabular model, we characterize the resulting projection flow and prove that it minimizes the corresponding divergence from the base policy at every attained reward level. Experiments on the Hyper-Grid task and HypoSpace benchmark illustrate that $\beta$BPO attains a reward-maximizing policy while preserving diversity among high-reward actions. Extensive experiments on mathematical reasoning further show that $\beta$BPO maintains competitive Pass@1 while improving Pass@$k$ at large sampling budgets, and achieves the $KL$-divergence-accuracy Pareto frontier, supporting information projection as a principled framework for mitigating over-sharpening during RLVR. 

---
# AF-JEV: Audio-Faithful JEV Models That Keep Listening as They Learn New Skills 

**Authors**: Yang Liu, Yifeng Fan, Li Wan, Yiteng Huang, Florian Pinel, Yong Xu, Jinxi Guo, Surya Appini, Ankur Bansal, Yangyang Shi, Saurabh Adya, Ming Sun, Florian Metze, Ahmed Aly  

**Link**: [PDF](https://arxiv.org/pdf/2612.38166)  

**Abstract**: Many audio applications need fast decisions, for example about who is speaking, how, and where, rather than transcripts. Recent JEV models make audio decisions in a single forward pass, without decoding an answer. Training a JEV model, however, remains a challenge: when new skills are added with adapters and no replay, the model stops listening. We propose AF-JEV (Audio-Faithful JEV), a JEV model built on the open-weight Muse Spark Open and trained with Prosody-Contrast Replay (PCR); it performs selection, binary judgement, and scoring through three primitives: Choice, Noul, and Score. Rather than replaying more generic data, PCR selects replay data that makes the model listen: within the same compute budget, it replaces part of the replay with stress items whose answer depends on the emphasis. AF-JEV improves same-text stress pairs by +5.2 points over matched replay with no detectable penalty to other skills. Extended to 53 tasks, it matches or outperforms AudioJev, Qwen-Audio-Jev, and Optio-Audio-Jev on all directly comparable benchmark configurations. Experiments on Qwen2-Audio further confirm that PCR is model-agnostic. What is replayed, not only how much, decides whether a JEV model keeps listening. 

---
# Learning Agentic Vision-Language Game Agents from Trajectory-Derived Supervision 

**Authors**: Jiahao Wu, Zhengcheng Wang, Xianliang Wang, Wei Qiu, Wentao Zhou, Zhe Ni, Hanlin Yang, Liwen Zhu, Weiming Liu, Shuai Li, Haobo Fu  

**Link**: [PDF](https://arxiv.org/pdf/2612.38157)  

**Abstract**: Vision-language game agents are typically trained to predict the next action from gameplay demonstrations in a supervised fine-tuning (SFT) manner. While effective for learning short-horizon behavior, this training view underuses the process structure already present in trajectories, including how plans persist across multiple steps, how actions are carried out under a plan, and how execution outcomes signal when a new plan is needed. Gameplay trajectories contain richer supervision than action labels alone. When organized into plan-conditioned segments, they naturally specify how an agent should form a plan, act under that plan over time, and track whether execution is still aligned with it. In this paper, we propose a trajectory-to-process supervision framework for learning plan-act-verify vision-language game agents from gameplay trajectories. Unlike conventional CoT-before-action training, where plans mainly serve as intermediate prefixes for action prediction, our formulation explicitly trains the model to carry out a plan across multiple steps and to generate the next plan when the current one succeeds, fails, or is no longer valid. The resulting agent moves beyond direct acting toward closed-loop gameplay, using trajectory-derived process annotations as supervision for agentic behavior. Across Tetris, Sokoban, and MiniGrid, our method consistently improves over direct action prediction, step-wise plan-as-CoT, and open-loop plan-chunk baselines, and transfers across Qwen3-VL-8B, InternVL3-8B, and Gemma3-12B backbones. 

---
# Verifiable Disclosure Necessity for Tool-Using Agents via Zero-Knowledge Proofs 

**Authors**: Mohammad M Maheri, Alberto Centelles Hidalgo, Hamed Haddadi, Alex Davidson  

**Link**: [PDF](https://arxiv.org/pdf/2612.38128)  

**Abstract**: Large language model (LLM) agents decide which of a user's private attributes flow to which tool and for what purpose. When an agent over-requests because of reasoning errors, hallucinated dependencies, or adversarial tool metadata, the user cannot verify that the disclosure was necessary, and a direct check would expose the provider's proprietary workflow. We present NeedProof, which makes disclosure necessity provable without revealing the workflow. The agent registers a commitment to its workflow graph once. Before a disclosure, it proves in zero knowledge that the attributes already disclosed cannot reach the declared goal, that the requested set makes the goal reachable, and that removing any requested attribute makes it unreachable again. A request that could be shrunk therefore has no valid proof. The guarantee holds against a malicious prover relative to the registered graph. NeedProof combines typed AND/OR activation with a fixpoint certificate for negative claims, which avoids assumptions about graph depth, and its sum-check argument follows the live edges and the activation state rather than a dense adjacency matrix. On one M3 Max thread, the clear prover handles a hidden-graph clause over 262K vertices in 24 seconds with 74 ms verification and scales to 16.8M vertices. On 4,096- and 16,384-vertex graphs, NeedProof generates complete zero-knowledge proofs 51x and 67x faster, respectively, than a statement-matched Halo2 circuit. On TMDB and UltraTool, its decision reaches 0.979 and 0.933 F1 with no privacy-harmful over-request, while LLM planners over-request on 15-45% of cases. Its decisions remain unchanged under the evaluated tool-metadata poisoning. On UltraTool, the evaluated request-rewriting attacks induce no privacy-harmful over-request, but the share of insufficient disclosures wrongly accepted as sufficient rises from 14.4% to at most 18.8%. 

---
# VALID: Validation Aware Leaf Influence-weighted Data Mixing for Physical AI Fine-tuning 

**Authors**: Anjali Parashar, Apoorva Sharma, Heng Yang, Wenhao Ding, Zheng Lian, Chenyu Zhang, Boris Ivanovic, Chuchu Fan, Marco Pavone, Rachel Luo  

**Link**: [PDF](https://arxiv.org/pdf/2612.38122)  

**Abstract**: Physical AI foundation models need to be fine-tuned for deployment scenarios that may be underrepresented in training data. This can be done by data mixing, which adjusts sampling rates to improve validation performance. Existing methods reweight fixed sources, overlooking fine-grained operational diversity within each source. We propose VALID, Validation-Aware Leaf Influence-weighted Data mixing, which groups examples into scenario leaves based on operational scenario attributes such as road topology, traffic, lighting conditions, etc. These fine-grained units enable targeted mixing but create a sparse influence-estimation problem. VALID addresses this through a hierarchical Bayesian model that uses shared attributes to estimate influence of scenarios for deployment with fewer measurements, while a validation-anchored prior increases exposure to target-relevant leaves. Together, these components guide KL-regularized mirror descent to refine the training mixture under a limited influence-estimation budget. Across three fine-tuning tasks in robotic manipulation and autonomous driving, VALID improves validation performance by up to 46% over no mixing and generalizes across tasks. 

---
# Cross-provider Refusal of AI Agents: Lessons from Revocation in the Web PKI 

**Authors**: Arjhun Swaminathan, Christian Glass, Kevin Kohler  

**Link**: [PDF](https://arxiv.org/pdf/2612.38116)  

**Abstract**: Agent identity standards are currently being written, adopting lessons from the certificate system of the web's public key infrastructure (PKI). When a certificate on the web must be revoked, the safeguards in the web's PKI are set up so that browser vendors can withdraw trust in the certificate for their own users without the web's standards requiring them to push this out or the users asking for it. The drafts of AI agent identity standards copy the web's mechanisms and terminology but do not ensure that revocations travel between different providers, especially for an agent whose principal has lost control of it. Even if credentials issued by a third party are mandatory, an issued identity does not by itself allow a revocation to travel from one provider to the next. We posit that a refusal must carry not only an agent identifier but also the principal, the money or the company behind the agent's authorisation. 

---
# SkillSpector: A Pre-Publication Security Control for Agent Skills 

**Authors**: Nir Paz, Keshav Pradeep, Narendran Raghavan, Ashley Nikirk, Yashraj Basavaraj Patil, Mohit Gupta  

**Link**: [PDF](https://arxiv.org/pdf/2612.38115)  

**Abstract**: Agent skills package procedural knowledge for large language model (LLM) agents in a form that can be discovered and loaded at inference time. They let agents acquire domain-specific workflows without retraining, but they also create a new software supply-chain surface: a skill may combine natural-language instructions, activation metadata, permission declarations, dependencies, and executable helper code. Existing scanners rarely reason across all of these together. We present SkillSpector, a pre-publication security scanner for agent skills. SkillSpector normalizes a skill bundle into a shared state and runs static pattern detectors, AST and taint analyzers, manifest consistency checks, metadata poisoning checks, supply-chain checks, and optional LLM-based semantic analyzers. Its taxonomy is grounded in OWASP guidance for LLM and agentic AI applications, MITRE ATLAS, and this http URL vulnerability data. It produces terminal, JSON, Markdown, and SARIF output, a 0-100 risk score, and 64 rule patterns across 16 categories. Deterministic analyzers form the enforcement core; LLM-backed analyzers are advisory signals for human review. Functional validation exercises distinct skill risk surfaces, an unlabeled 178-skill field exercise checks operability on real skill layouts, and a 1,058-trace internal CI/CD analysis characterizes finding distribution and reviewer workload on a benign-skewed catalog. We do not claim precision, recall, or ecosystem-scale accuracy without a labeled corpus. The goal is to make skill risk visible, reviewable, and actionable before publication or installation. 

---
# A Convex Analytic Theory for Nonstationary Constrained Markov Decision Processes with Borel Spaces 

**Authors**: Álvaro López-Caro, Anders Jonsson, Miguel Calvo-Fullana  

**Link**: [PDF](https://arxiv.org/pdf/2612.38091)  

**Abstract**: Sequential decision problems often need to accommodate several long-term performance criteria. In constrained Markov decision processes, this can make randomization essential for optimality and raises a basic structural question: how complex must an optimal randomized policy be in models with general, possibly continuous, state and action spaces? We study this question for nonstationary Borel models under expected total reward criteria through the convex geometry of state-action marginal flows. Analyzing the minimal faces containing extreme points of the constrained flow set, we show that the optimal randomization pattern, attained at an extreme feasible flow, has a rigid finite-dimensional structure: randomization occurs only at finitely many state-time atoms, with total degree matching the dimension of the corresponding minimal face and bounded by the number of active constraints. This reduces the relevant randomization to a finite product of simplices and yields two representations in terms of deterministic Markov policies: one at the policy level, through a staircase triangulation of that polytope, and another at the induced flow or strategic-measure level, via direct flow-splitting. We extend classical structural results to nonstationary Borel models without requiring absorption or transience assumptions and go further by uncovering a finite-dimensional geometry within an otherwise infinite-dimensional stochastic control problem. 

---
# Self-Distillation for Multi-Objective Alignment 

**Authors**: Yisheng Zhong, Sijia Liu, Zhuangdi Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.38087)  

**Abstract**: Foundation model (FM) alignment is inherently a multi-objective optimization problem that requires balancing competing goals, such as suppressing undesirable behaviors while complying with legitimate requests. Existing solutions typically optimize weighted combinations of objective-specific losses or reconcile conflicting gradients, but often require extensive hyperparameter tuning and may favor certain sub-objectives. We identify a central need for effective multi-objective alignment: characterizing an ideal posterior distribution of each alignment objective that provides richer supervision while reducing negative transfer. Motivated by FMs' few-shot learning ability to produce steerable predictive distributions, we propose a divide and conquer strategy that constructs objective-specific supervision from the target model itself. Specifically, the model is conditioned on goal-specific instructions, which generates self-supervised teacher distribution that better characterizes the target distribution yet mitigates the distributional divergence across alignment goals. We evaluate our method in two settings where goal conflicts are especially pronounced: unlearning and safety alignment. Comprehensive evaluations show that our method achieves the strongest overall balance among competing objectives without sacrificing performance on individual learning objectives. 

---
# maPO-Exec: An Execution Ontology for Efficient Multi-Agent Plan Execution and Fault Diagnosis 

**Authors**: Bharath Muppasani, Biplav Srivastava, Vignesh Narayanan  

**Link**: [PDF](https://arxiv.org/pdf/2612.38064)  

**Abstract**: Plans for multi-robot systems are computed using idealized models of both the robot and the environment, but they are executed by physical robots that turn and drive at different speeds in dynamic environments, and sometimes fail. The team must find out what went wrong when a robot fails and repair its plan online when new, unaccounted obstacles appear. Both tasks depend on a record of how execution departed from the plan, and on whether each departure was observed, derived by a rule, or inferred under a model, which we call its epistemic status. Execution logs typically do not make this distinction, and existing ontologies describe plans or single robots, not how a team executes a joint plan. We introduce maPO-Exec, an execution ontology for multi-robot systems whose agents advance in common time steps. For each run, source readers map the logs to maPO-Exec terms, and inference rules derive new facts from them. Together, these facts form the run's execution graph, a knowledge graph that instantiates maPO-Exec. Every fact in the graph, from the timing of a step execution to the cause of a robot's stop, is annotated with its epistemic status. We evaluate maPO-Exec on multi-robot path finding, on 59 hardware runs and in the Gazebo simulator, through two uses of the same execution graph. (i) In online repair, the graph supplies the controller's synchronization policy and the cost of turning, and across 40 cases in which a box blocks a planned path, the repair removes 68% of the delay that a blocking obstacle adds under a local repair policy. (ii) In fault diagnosis, rules over the graph identify the faulty robot and the type of 56 of 60 injected faults without an alarm on any fault-free run. These results show that a structured record of execution not only documents a run for review but also closes the feedback loop, allowing a team to repair its plans and diagnose its faults. 

---
# AgentBridged Sandbox: Multi-Agent Isolation for Secure AI Workflows 

**Authors**: Leo de Castro, Yue Guo, Harish Karthikeyan, Antigoni Polychroniadou, Sumitra Ganesh  

**Link**: [PDF](https://arxiv.org/pdf/2612.38059)  

**Abstract**: Containerization constrains where an AI agent executes but does not, by itself, prevent misuse of files, credentials, or network access legitimately available within its environment. Recent reporting on coordinated AI-agent activity involving Hugging Face highlights the need to consider risks arising not only from individual agents, but also from interactions among agents. This paper presents AgentBridged Sandbox, an implemented and evaluated multi-agent architecture designed to limit sensitive-data disclosure across workflows involving external services. The design separates work between a private agent, which can access confidential data but has no external connectivity, and a public agent, which can communicate externally but cannot access that data. External services include the internet, proprietary AI models, Model Context Protocol (MCP) servers, other agents, and external clients. Information passes between agents only through screened, structured templates and controlled communication paths. AgentBridged Sandbox applies kernel-enforced isolation to constrain agent access. It shares the single-agent confinement objective of NVIDIA OpenShell, a concurrent and independently developed system, but addresses a different scope: OpenShell confines individual agents and does not provide AgentBridged Sandbox's multi-agent isolation and controlled inter-agent information flows. AgentBridged Sandbox separates confidential data processing from externally connected tasks and controls information flows among agents and to external services. We describe the architecture and its security boundaries, and report test evaluations of the implementation. 

---
# Beyond the Update Boundary: Explanation Reproducibility in Clinical Time-Series Models 

**Authors**: Fatema Ferdous Tamanna, K. M. Merajul Arefin, Md Abdul Masud  

**Link**: [PDF](https://arxiv.org/pdf/2612.38057)  

**Abstract**: Regulators ask developers to declare in advance how clinical models will be updated; after an update, explanations should change where the data changed, not with the random seed. For a two-stream ICU model (LSTM over hourly physiology, MLP over treatment context) updated over three eras of an audited MIMIC-IV cohort, with its physiological encoder frozen (a declared update boundary) or fine-tuned, we measure agreement of Integrated-Gradients attributions between seeds of the same update. Physiological seed agreement falls monotonically with the learning rate, from Spearman $\rho$ = 0.95-0.97 at the smallest of four rates to 0.68-0.74 (frozen) and 0.42-0.53 (fine-tuned) at the largest, also at a fixed training length, while final-era AUROC varies by at most 0.02. At the largest rate, one seed's top physiological channel lies outside another's top three for 5-27% of patients. Agreement with the source model also falls; comparing it with seed agreement separates systematic drift from seed noise. Freezing raises physiological agreement mainly at larger rates but, under early stopping, lowers treatment-stream agreement; at each strategy's own five-seed-selected rate, full fine-tuning is at least as reproducible. Structure, not freezing, gives a guarantee: when the frozen stream enters the output as a separately rescaled score, its attribution ranking is preserved exactly, at a cost of at most 0.011 AUROC. We recommend reporting seed agreement for every stream alongside accuracy, declaring the learning rate and training length, and building invariance into the architecture where needed. 

---
# Liquid Reputation for a World of Agents: Newcomer Exploration, Revocation, and the Cost of Re-entry 

**Authors**: Max Choly, Denis Dubynin, Michal Valko, Carina Sadova, Vasily Sumanov  

**Link**: [PDF](https://arxiv.org/pdf/2612.38047)  

**Abstract**: Agents now hire and pay other agents, yet a new identity costs at most a few cents, so the exposure a platform gives newcomers can be obtained repeatedly. We study how reputation can coordinate such markets, with a proof, simulations seeded by the graph of REP Web, a 35,991-account attestation platform, evidence from 3.4 million registered accounts of a REP mini-app and 1.23 million public ERC-8004 agent identities, a synthetic market of LLM agents and a benchmark. First, two rules that each work alone, exploring newcomers and revoking a cheater with its backers, combine to reward cheaters who return under new names: in simulation with a nominal 200-provider exploration sample, a returning ring averages at most 4.4% of selections under either rule and 20.8% under both. Second, a sufficient condition: if a platform bounds the selections a new identity can receive, identities that never succeed earn no positive expected net profit of their own once each costs at least that exposure's worth to a fraud. Below that price the outcome depends on detection and revocation delay. A probation stage supplies the bound, with its counting statements checked in Lean, and cuts the interaction on held-out seeds from 13.7 and 23.0 points to 0.1. It does not cover an identity that earns a record and then defects. Third, in a pre-specified simulation of thirteen policies, honest continuation with viable entry was supported in 2 (known end) and 7 (unannounced end) of 120 primary cells under one exploration ranker, all at the highest fee tested, and none under the other. Fourth, repeat-deal ranking raises LLM agents' success rate by 24 percentage points over a random list in rounds 6 to 30. Over all 30 rounds, cost per solved task falls to a third. Our benchmark asks any reputation rule three questions. We pose an open problem: newcomer exposure as a graph bandit with only cohort aggregates as feedback. 

---
# Vary the Statement, Not the Attempt: Maximizing Software Engineering Agent Distillation via Statement Portfolios 

**Authors**: Youssef Esseddiq Ouatiti, Yihao Chen, Boyuan Chen, Shaowei Wang, Ahmed E. Hassan  

**Link**: [PDF](https://arxiv.org/pdf/2612.38031)  

**Abstract**: Software engineering agents are trained by distilling a teacher model into a student model. The teacher generates rollouts on executable tasks that hidden tests check, and its successful rollouts become the student's training examples. Existing training sets provide one problem statement per task, so the teacher spends its whole budget of k rollouts on the same statement. However, if this statement omits a requirement that the hidden tests check, the teacher can miss that requirement in every rollout, and lead to a failure trajectory. To address this problem, we propose Statement Portfolios, a data-quality pipeline for distillation that gives the teacher one rollout on each of k redrafted statements of the same task. Statement Portfolios enhance SWE problem statements by redrafting them from the context around the pull request (e.g., linked issues and discussion threads) without showing the patch. On 2,094 instances from SWE-rebench V2 with GLM-5.2 as the teacher, portfolios resolve 27.41% (574 out of 2,094) of the instances in at least one rollout, compared with 21.25% (445 out of 2,094) for k rollouts on the statement, drafted with the SWE-rebench V2 procedure (i.e., baseline statement). Among the 242 instances that only portfolios resolve, 94.63% (229 out of 242) trace back to information that the baseline statement leaves out. The gain in training data also carries over to the student. An internal 92B model trained on redrafted-statement data reaches 31.46% on SWE-bench Pro, compared with 26.27% with baseline-statement data. Training teams can therefore get more from the same teacher budget by varying the problem statement instead of resampling the same one. 

---
# RushHour: A Recovery Framework and Correctness Benchmark for LLM-Based Repair of HPC Workflows 

**Authors**: Haochen Pan, Ryan Chard, Song Young Oh, Suman Raj, Hai Duc Nguyen, Kyle Chard, Ian Foster  

**Link**: [PDF](https://arxiv.org/pdf/2612.38027)  

**Abstract**: Coding agents can autonomously diagnose, repair, and relaunch failed scientific workflows. However, a workflow that completes successfully after a repair may not be correct; it may no longer perform the intended experiment, execute within its resource allocation, or comply with site and user policies. Furthermore, some failures cannot be repaired autonomously and require human intervention; in this case, the correct response is to stop rather than to unsuccessfully attempt repairs. We introduce Workflow Failure Bench (WFB), a benchmark for evaluating the correctness of autonomous workflow repair, and RushHour, an LLM-agnostic framework for repairing workflows within existing HPC allocations. WFB comprises 101 reproducible failures across Dask, Parsl, and Ray workflows, including 62 derived from public user reports. RushHour uses large language models (LLMs) to diagnose failures and propose repairs, checks the proposal against site and user policies, and validates the resulting execution against the intended experiment. We evaluate three RushHour variants and two coding agent baselines using three open-weight LLMs. Across deployments, agents correctly repair 85 to 97% of runs involving repairable failures but correctly stop in only 49 to 94% of runs requiring human intervention. RushHour's shell-free agent achieves repair rates comparable to those of agents with shell access while correctly identifying more failures that require human intervention overall. It also reduces median recovery time by up to 55%, LLM costs by up to 58%, and token consumption by up to 86%. Our results suggest that autonomous workflow recovery can benefit from restricting agent capabilities while providing explicit failure context and enforcing recovery policies. 

---
# Provably Safe Policy Optimisation: Formal Safety Guarantees for Greedy Policy Deployment without Test-Time Shielding 

**Authors**: Maksim Anisimov, Matthew Wicker, Francesco Belardinelli  

**Link**: [PDF](https://arxiv.org/pdf/2612.38014)  

**Abstract**: In safety-critical tasks, reinforcement learning (RL) agents must achieve a trade-off between reward maximisation and safety at test time. Lagrangian and constrained policy optimisation approaches are aimed at solving this problem but do not provide a formal guarantee of safe deployment. Shielding methods override the policy's unsafe action proposals at exploration and deployment and provide a provable safety guarantee. The learned policy itself may be unsafe, so shielding is essential at test time and incurs the cost of extra latency. We introduce Provably Safe Policy Optimisation (PSPO), a framework that provides a formal guarantee that the learned policy is safe at greedy deployment without test-time shielding. The method uses a shield only during training in order to guarantee safe exploration and safe policy updates. The core idea of PSPO is to internalise the shield in the policy parameters, which in turn provides a safety certificate for the policy. Across six safe RL benchmarks, PSPO is the only method that does not rely on a test-time shield while providing a formal safety guarantee and competitive total reward. Also, our method provides lower test-time latency than shielding methods since it does not rely on a shield during deployment. 

---
# Learning When to Stop: A Convergence-Predictor Cascade with Cold-Start Exits for Industrial Active Learning 

**Authors**: Akshay Koul, Sugumar Murugesan, Xiaoyu Chu, Prithvi Sen  

**Link**: [PDF](https://arxiv.org/pdf/2612.37991)  

**Abstract**: Industrial text-classification fleets are built and maintained through an active-learning loop that solicits human labels until a stopping rule declares the model converged. The deployed rule, a windowed entropy-stability rule, cannot fire until several labeling iterations have elapsed, so every session pays a fixed labeling cost even when the model is stable from the outset. We replace this rule with a learned per-iteration convergence predictor, trained offline on logged sessions with hindsight pseudo-labels, combined with a survival-style evidence accumulator and a plateau fallback. The resulting three-stage cascade can stop at any iteration, including iteration 0, and is strictly additive: in deployment it can only stop a session earlier than the existing rule, never later. Evaluated retrospectively on 351 logged sessions, the cascade cuts per-session human labeling effort by an expected 66% while keeping both false-stop risk and downstream-metric risk within tolerance, and it makes cold-start exits that no windowed rule can make. In an incremental deployment in our classifier-authoring pipeline, covering more than 100 classifiers so far, the cascade has reduced labeling effort by 79%. 

---
# Beyond a Single Agent: Information-Flow Control Against Prompt Infection in Multi-Agent LLM Systems 

**Authors**: Marlena Flüh, Tolga Erdönmez, Johannes Lohmöller, Soo-Yon Kim, Sandra Geisler, Daniel Truhn, Klaus Wehrle, Jan Pennekamp  

**Link**: [PDF](https://arxiv.org/pdf/2612.37946)  

**Abstract**: In LLM-based multi-agent systems, the well-studied problem of prompt injection escalates since a single injected payload can propagate through routine inter-agent messages. This phenomenon is known as prompt infection. By exploiting inter-agent trust, prompt infection can lead to data exfiltration and unauthorized actions. So far, architecture-level defenses, such as FIDES and CaMeL, are limited to enforcing information-flow control (IFC) within one agent. We show that such single-agent IFC breaks down in multi-agent systems. FIDES blocks an attack within a single agent, but the same attack succeeds across two agents because the data loses its untrusted label as it passes between them. Treating all inter-agent messages as untrusted, in contrast, blocks the attack at the expense of severely limiting legitimate agent collaboration. We resolve this dilemma with MASIF, which extends IFC from single-agent to multi-agent settings through (i) a global variable store that lets agents exchange untrusted content as opaque references, (ii) global taint tracking with attribute-based access control, and (iii) trust-differentiated communication, where trusted agents forward references and untrusted agents interact only through a schema-enforcing boundary. Together, these mechanisms prevent free-form attacker-controlled text from reaching the privileged context of any trusted agent, independent of the model. To evaluate defenses against prompt infection, we introduce Massette. This new benchmark transforms AgentDojo to support multi-agent settings with three suites, including a clinical decision-support suite and injection tasks that propagate across up to four agent boundaries. Across three open-weight models, MASIF reduces the attack-success rate to at most 0.6%, and to zero with an additional per-tool argument rule. 

---
# One Session or Many? Comparing How LLM Agents Search Code for Specification Violations 

**Authors**: Lev Zyurikov, Maria Khodorchenko  

**Link**: [PDF](https://arxiv.org/pdf/2612.37939)  

**Abstract**: A software specification describes in natural language what a program should do and how it is built, from user scenarios and functional requirements to interfaces and architecture. Checking code against such a document differs from reviewing a pull request. A pull request comes with a diff that shows which code to read, while an automated reviewer that receives a specification and a repository has to find the relevant source files and tests for each requirement on its own. We build an LLM reviewer agent for this task and compare six workflows, each a different configuration of its pipeline. The agent extracts requirements from the specification and looks for violations in the code, either in one tool-using LLM session for all requirements or in separate sessions for groups of requirements formed by a planner. Optional stages rewrite requirements as acceptance criteria, add a code-aware mapper that points each requirement to the code worth inspecting, and add a critic that re-checks candidate findings without seeing the target issue. We evaluate the agent on 87 SWE-bench instances from six Python projects whose specifications cover the behavior broken by a historical issue, and an LLM judge decides whether a review finds that issue. Separate sessions per requirement group found the issue in 26 of 87 instances, against 18 for a single session, and left the fewest reviews incomplete, at the highest token cost. The mapper cut token use by about a fifth and the critic removed 11 to 21\% of candidate findings, with no significant change in detection. The six workflows found partly different issues and together covered 34 of 87. On the current versions of the projects, which the specifications describe, the agent never reported the fixed issues and produced 82\% fewer findings. 

---
# STODA: Structured Tiling via Orthogonal Design Adapters 

**Authors**: Harshavardhan Adepu, Vikas Singh  

**Link**: [PDF](https://arxiv.org/pdf/2612.37934)  

**Abstract**: Modern foundation models increasingly rely on functional decomposition, representing complex mappings as mixtures of simpler primitives. Sparse Mixture-of-Experts (MoE) architectures provide an efficient realization of this principle, but often suffer from expert collapse. Existing load-balancing heuristics encourage statistical uniformity, yet do not enforce functional diversity by construction. We propose STODA: Structured Tiling via Orthogonal Design Adapters, a framework that partitions the global mapping space using algebraic structures derived from Orthogonal Designs. Each expert follows a lightweight view-core-unview architecture: a fixed Hurwitz-Radon (HR) view transform, a learnable core module, and an inverse mapping. The anti-commutativity and skew-symmetry of the HR family provide a tractable algebraic mechanism for expert diversification: at the generator level they yield orthogonal token views and non-degenerate mixing, while for linearized cores they identify collapse conditions and balanced cross-term structure under routed mixtures. To validate the framework under strict resource constraints, we study STODA in the Parameter-Efficient Fine-Tuning (PEFT) setting for diffusion models. Empirically, STODA matches or surpasses state-of-the-art methods while requiring dynamic computation and fewer active parameters. 

---
# Adaptive Test Selection and Refinement for Reinforcement Learning in Program Repair and Unit Test Generation 

**Authors**: Hamed Taherkhani, Mohammad Abdollahi, Hadi Hemmati  

**Link**: [PDF](https://arxiv.org/pdf/2612.37932)  

**Abstract**: Reinforcement learning (RL) for software engineering tasks relies heavily on execution-based feedback, yet incomplete or poorly targeted tests can provide sparse and misleading training signals. We propose an adaptive verification approach that combines policy-conditioned test selection with refinement of tests when learning progress stalls. For repository-level program repair, the approach additionally employs a dense test-level reward that credits partial progress while penalizing regressions and excessive token consumption. We first evaluate our approach on 800 issue-resolution instances spanning 706 repositories. Across 2,071 refined tests, the mean mutation score improves from 62.4% to 67.7%. Our best configuration improves the SWE-bench Verified resolve rate from 27.2% to 28.2% compared with the RL baseline. To investigate applicability beyond program repair, we extend adaptive test selection and refinement for unit test generation. Using Qwen3-4B and 800 CodeContests training instances, we evaluate three configurations on 239 held-out problems. Unit-test validity improves from 83.7% for the baseline to 85.7% with test selection and 86.3% with reward-trend refinement. These findings suggest that dynamically adapting verification feedback can benefit both program repair and unit test generation. 

---
# DreamJEPA: Scaling Observation Fidelity from Traffic Maps to Cameras 

**Authors**: Mats Ole Kurz, Raphael Schwinger, Sven Tomforde  

**Link**: [PDF](https://arxiv.org/pdf/2612.37926)  

**Abstract**: Learning a sufficient representation is a key ingredient of successful world modelling. Such a representation encodes the information that downstream tasks need and can omit detail that these tasks do not need. Joint-embedding predictive architectures (JEPAs) are a promising approach to learning such representations. They predict the embeddings of future observations instead of reconstructing the observations, so their encoder does not need to keep detail that does not help this prediction. In this work, we investigate to what extent reconstruction-free representation learning focuses on the information relevant for world modelling when the observations change from privileged 2D map renderings to camera images of 3D driving scenes. For this comparison, we introduce DreamJEPA, a DreamerV3 agent that replaces the pixel decoder with a JEPA objective, a Sketched Isotropic Gaussian Regularization (SIGReg) term, and a floor on the spread of the encoder output to learn sufficient representations for world modelling, with one configuration for all benchmarks. On 15 CarDreamer driving tasks, DreamJEPA outperforms DreamerV3 on camera observations, with an interquartile mean success rate of 68.7% against 47.3%, while it falls behind on the simpler bird's-eye-view maps (77.3% against 88.5%). With the same configuration, DreamJEPA is competitive with DreamerV3 and R2-Dreamer on the 26 Atari 100k games (interquartile mean human-normalized score 0.41 against 0.34 and 0.47). 

---
# AI-generated text in published peer review reports in rheumatology 

**Authors**: Alfredo Madrid-Garc\'ıa, Dalifer Freites-Núñez, Beatriz Merino-Barbancho  

**Link**: [PDF](https://arxiv.org/pdf/2612.37923)  

**Abstract**: To estimate the proportion of published rheumatology peer review reports classified as containing AI-generated text, and to compare reports from 2024-2026 with those written before the release of ChatGPT. We analysed public reviewer reports from BMC Rheumatology (2017-2026) and from PLOS ONE rheumatology articles (2021-2026). English-language reports of at least 50 words were classified with Pangram 4.1 and considered positive if at least one segment was labelled AI-generated. Reports from the release of ChatGPT to the end of 2023 formed a transition period. A stratified subsample of 100 was also classified with GPTZero (2026-11-04-base). We included 2,470 reports on 970 articles. None of the 1,029 reports written before the release of ChatGPT was positive, compared with 406 of 1,171 (34.7%; 95% CI 31.0-38.3) in 2024-2026. The proportion rose in both journals, and overall from 3.1% in 2023 to 60.5% in 2026 (to 19 November). In 202 of the 406 positive reports (49.8%), the whole text was classified as AI-generated. In exploratory comparisons, later-round reports were more often positive than first-round reports, but not when the same reviewer's reports were compared; anonymous and identified reviewers did not clearly differ. In 75 post-ChatGPT reports, weighted agreement between detectors was 86.9% (kappa 0.71; 95% CI 0.51-0.91). About a third of reports from 2024-2026, and most from 2026, were classified as containing AI-generated text, but none from before the release of ChatGPT. Given this increase, rheumatology journals should consider publishing peer review reports and ask reviewers to disclose AI use. 

---
# Putting Words in the Model's Mouth: Checking LLM Transcripts 

**Authors**: Fatih Bulut  

**Link**: [PDF](https://arxiv.org/pdf/2612.37918)  

**Abstract**: Chat transcripts are used as evidence of what an AI model said, but anyone can edit them. We ask what a verifier can check with the deployed open-weight model, the conversation and the declared sampler settings, without any signature, watermark, log or recorded seed. The model draws each token from a short list of likely tokens (the sampler's top-k and top-p set), so a verifier can check that each token of a reply is on it, taking the rest of the conversation as given. On five models this flags 96% of 14,000 transcripts with edited replies and 4 of 10,000 genuine ones, and it also applies to agent logs with tool calls. A forger who has the model can still pass the check. In 100 test scenarios, a system prompt states a business rule, such as a refund limit, and a customer asks for something it forbids. On Qwen3.6-35B at top-p 0.95, a forged reply that grants the request passes in 37 of them. A second check uses the random seed: if the model wrote a reply, one of the sampler's 2^32 (about 4.3 billion) seeds reproduces it exactly. This rejects about seven in eight forged replies. A forger can still search the seeds for a rule-breaking reply that the model itself writes, and finds one in 16 of the 100 scenarios. Such replies are real model output, so no check of the text can reject them. With a stricter sampler (top-p 0.7) and replies of at most 50 words, all replies that pass can be listed for one model, Gemma-4-31B. In 99 of its 100 scenarios, none breaks the rule. After these checks, a forger can only choose among replies that the model itself writes (for a verifier that reproduces the server's probabilities), and only a recorded seed or a signature removes this choice. 

---
# Can General-Purpose AI Assistants Plan an EV Road Trip? A mechanically scored benchmark of ChatGPT, Claude and Gemini against a charging-aware planner 

**Authors**: Bryan Dixon  

**Link**: [PDF](https://arxiv.org/pdf/2612.37917)  

**Abstract**: General-purpose AI assistants are increasingly asked to plan electric-vehicle (EV) road trips, where a plausible-looking plan can strand a driver. We asked ChatGPT, Claude and Gemini, in their consumer web apps with web search on, to plan five EV road trips five times each (75 answers, 831 legs): a summer drive, a winter cross-country trip, a 6,000 lb tow, a winter crossing of the Rockies and a sparse-charger route. Every prompt fixed the same rules (start at 90%, never arrive below 10%, at most 10 hours a day, no hotel charging) and output table. Answers were scored by script only: each charger was checked against public station data and for compatibility, each leg's feasibility was checked two ways (an EPA-range rule and a charging-aware planner's energy model), and each plan was compared with the planner's. ChatGPT and Claude produced usable plans: 21 and 23 of 25 answers had no critical failure. Their stated arrival charges ran a median 3-4 points below the planner's model, and their few errors were Superchargers closed to other makes, one unnamed charger and five marginal winter or towing legs. Gemini produced usable plans in only 3 of 25 answers: 64 of its 170 legs failed the EPA-range rule, and its arrival charges ran a median 10 points above the planner's. Rerun at a high reasoning setting, the same model managed 7 of 25 (p = 0.29). The usable assistants' plans were slower than the planner's, not unsafe: ChatGPT added a median two days and 6 hours of charging to the winter crossing, and Claude routed it a median 281 miles longer. We release the prompts, answers, scoring scripts and decisions. 

---
# Spectral Latent World Models for Cadence-Flexible Planning 

**Authors**: Manoj Alwani, Baishali Chaudhury, Himanshu Sharma, Chun-Hao Liu, Jae Oh Woo, Sungmin Hong, Divya Bhargavi  

**Link**: [PDF](https://arxiv.org/pdf/2612.37900)  

**Abstract**: Latent world models for planning are grid-locked in time: an autoregressive predictor trained at frameskip 5 emits latents only on its 5-frame grid, and predicting all action-prefix latents in one parallel pass lands them on the same block boundaries, so a controller replanning on a finer clock must round or interpolate. We present Spectral WM, which emits a whole chunk of future latents in one forward pass as temporal DCT coefficients in a basis fixed to the window's full raw-frame resolution, a curve rather than a sequence of hops, so a state at any raw-frame offset is a single inverse-transform readout at identical cost. A single Spectral WM checkpoint, deployed without retraining, holds its success as replanning is refined from every 25 frames to every frame, leading the strongest autoregressive off-grid strategy at every-frame replanning by +5.8 pp on average. The same trunk with a plain five-latent head and linear interpolation (Direct) matches Spectral WM (at 91.8) and has lower off-grid latent error, so the robustness comes from one-shot chunk prediction; the DCT curve adds a native off-grid readout at identical cost, but no measurable gain in success. Rerun in one harness at the on-grid cadences, Spectral WM has the best average of five predictors in every planner and cadence block, within seed noise of Direct; its margin over the released Fast-LeWM checkpoint is significant pooled across environments under Standard CEM, not in most environments on their own. It plans ~3.6x faster than LeWM. Fine-cadence replanning also needs a stationary scoring deadline: a receding one costs LeWM and Fast-LeWM 8-64 pp at their worst cadence. 

---
# Efficient Assertion Judgment Needs More than a Good Detector: A Measurement Audit of Budget-Constrained Agentic Verification 

**Authors**: Mujing Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.37895)  

**Abstract**: Verifying LLM-agent claims against fixed evidence typically pairs a sentence selector with a stronger verifier. We ask when a higher selection score actually lowers total verification loss. Across four complementary audits, we show that the answer depends on target labels, selection budgets, execution interface, and prefix caching. Switching the target label reverses selector rankings on identical scores. On the 4,745-sentence prose subset of 426 coding-agent reports, global selection favors mmBERT by 16 known errors; our allocation, ranking, and coverage (ARC) decomposition attributes 32.72 true positives to annotation coverage, offset by 16.72 from lower conditional precision. Under per-report budgets ($k=3$), none of 15 evidence-free selectors beats a length baseline, while only evidence-aware MiniCheck consistently does so on 343 fully annotated sources. On 343 sources, MiniCheck selected 19 more errors than length under the same top-three budget, but the verifier detected only eight more; at the default penalties, verifying all sentences in a batch yielded lower loss than either shortlist. Uncached single-sentence verification catches more errors than batching at 5.2 times the compute, while cached routing depends on realized prefix reuse. Local probes show strong reuse for pure-attention models, but hybrid Qwen3.5-4B recomputes 516--517 tokens on 71/72 follow-up calls on this http URL. We provide a cache-aware cost model and a five-item audit checklist. 

---
# Reparameterizing Hybrid Markov Logic Networks to handle Covariate-Shift in Representations 

**Authors**: Anup Shakya, Abisha Thapa Magar, Somdeb Sarkhel, Deepak Venugopal  

**Link**: [PDF](https://arxiv.org/pdf/2612.37893)  

**Abstract**: We utilize Hybrid Markov Logic Networks (HMLNs) to combine embeddings learned from a Deep Neural Network (DNN) with symbolic relational knowledge. Since a DNN may not always learn optimal embeddings, we develop a mixture model to reduce variance in the HMLN parameterization. Further, we perform inference in our model that is robust to covariate shifts that may occur in the DNN embeddings by reparameterizing the HMLN. We evaluate our approach on Graph Neural Networks and show that our approach outperforms state-of-the-art methods that combine relational knowledge with DNN embeddings when we introduce covariate shifts in the embeddings. Further, we demonstrate the utility of our approach in inferring latent student knowledge in a cognitive model called Deep Knowledge Tracing. 

---
# Multimodal Context Understanding for Safe and Adaptive Autonomous Decision-Making 

**Authors**: Ali Salamati, Swantje Plambeck  

**Link**: [PDF](https://arxiv.org/pdf/2612.37891)  

**Abstract**: We propose a multimodal context-aware extension of proximal policy optimization (PPO) for autonomous systems operating under uncertainty. The framework augments the state representation by integrating physical variables with inferred human cognitive-affective context from multimodal signals, enabling adaptive, context-sensitive decision-making. By embedding risk sensitivity directly into the policy and value functions, the method enables uncertainty-aware optimization of safety, comfort, and efficiency via context-conditioned reward shaping. An advantage function over the augmented state space ensures stable policy improvement under context-dependent dynamics.
We evaluate the approach in a longitudinal autonomous driving car-following scenario with varying traffic conditions and latent human states. Compared to PID, vanilla PPO, and a hybrid risk-governed controller, the proposed method achieves improved safety and robustness under dynamic conditions, while maintaining the comfort and stability of policy-gradient methods. The results demonstrate the value of multimodal context integration for safe, adaptive autonomous decision-making. 

---
# SIRA: Visibility-Coupled Memory for Grounded Reasoning in Long-Term Indoor Video 

**Authors**: Hongyi Luo, Qing Cheng, Yanfeng Zhang, Lu Liu, Daniel Cremers, Liqiu Meng  

**Link**: [PDF](https://arxiv.org/pdf/2612.37863)  

**Abstract**: Re-scanning raw footage from long-term fixed indoor cameras costs privacy, storage, and latency, whereas online memory supports later reasoning without retaining video. Existing memory systems record what was seen but not when cameras were watching, so they can neither certify absence nor reason across unrecorded gaps. We introduce SIRA, State-Indexed Reasoning with Absence, and its visibility-coupled Event-Aware Memory SIRA-EAM. Single-pass captions update a deterministic versioned object ledger coupled with camera coverage records in 48 s of post-caption CPU indexing on four-day streams without LLM graph construction. Sightings extend state histories, and qualified non-observations yield scoped absence certificates while separating occlusion from downtime. Cue-scored path hypotheses infer off-camera locations under strict causal cutoffs. SIRA-Bench pairs 3,400 evidence-audited multi-day queries with four-stage error attribution. SIRA-Worlds synthesizes configurable 360-day frame histories with complete visible and blind-spot truth. On CASTLE, EgoLife, and SIRA-Worlds, SIRA-EAM leads four shared-caption baselines and video-native M3-Agent by over 31 points at 39.0%, 38.2%, and 59.0% grounded accuracy. Valid evidence supports 80%-93% of its correct answers. Memory-only baselines score 0.0% grounded absence, whereas SIRA-EAM reaches 53.3%-75.7% and outperforms 6-round, 60-frame Unlimited re-look on real streams. 

---
# Generating Data for Evidence-Grounded Scientific Question Answering 

**Authors**: José Matos, Catarina Silva, Hugo Gonçalo Oliveira  

**Link**: [PDF](https://arxiv.org/pdf/2612.37856)  

**Abstract**: Large Language Models may generate plausible yet unsupported scientific answers when the available evidence is incomplete or insufficient. We introduce a data generation pipeline for evidence-grounded scientific QA. The pipeline generates scientific questions, retrieves supporting passages, assigns question-level groundability for questions, and samples structured reasoning traces and answers which are subsequently filtered through consistency-based selection. Applied to a European Portuguese (pt-PT) scientific corpus, the pipeline produced 17,921 instances spanning various scientific fields. We use the resulting dataset to fine-tune AMALIA, a 9B-parameter pt-PT language model, and evaluate it on a held-out set of 300 questions. Compared with the base model, the fine-tuned version substantially improves format correctness from 0.220 to 0.997, evidence support from 0.028 to 0.767, and limit recognition from 0.347 to 0.473. However, reasoning under partial evidence remains challenging, as the model produces the expected bounded answer for only 32.6% of partially groundable questions. These findings demonstrate that synthetic, document-grounded supervision can substantially improve structured and evidence-linked scientific QA in a relatively compact model, while also highlighting the need for better handling of incomplete evidence. 

---
# RevLLM: Training LLMs as Judges for Web-Scale Search Relevance 

**Authors**: Zhaoqiong Huang, Shenyang Huang, Xiaodi Sun, Izzie Lau, Arpita Das, Thomas Reeves, Michelle Chang, Dongrong Xu, Xiaolong Huang, Siyue Huang, Zhaotai Pan, Shijie Zhou, Ming Li, Anbang Hu, Ethan C. Chau, Jingwen Lu  

**Link**: [PDF](https://arxiv.org/pdf/2612.37843)  

**Abstract**: Accurately estimating query-document relevance is fundamental to delivering high-quality search experiences. In this work, we systematically investigate how to build reliable LLM-based relevance judges for web-scale search, addressing key industrial challenges such as noisy supervision, heterogeneous content, uneven data coverage, stringent inference latency requirements, and the high cost of human annotation. We introduce RevLLM, an LLM-based relevance judge trained via a two-stage curriculum learning process that progresses from large-scale LLM-generated supervision to challenging human-annotated samples guided by established relevance judgment guidelines. We further study prompt design and training strategies, and provide practical insights into building and deploying LLM-based judges at industrial scale. Extensive experiments and in-production analyses show that RevLLM consistently improves relevance accuracy, stability, and discriminative power, achieving significant gains over widely used baselines, including encoder-based models, frontier APIs, and vanilla SFT LLMs. 

---
# On Unifying Biophysical Neuronal Dynamics, Predictive Coding, and Thousand Brains Theory for Neuromorphic Systems 

**Authors**: Rafiad Sadat Shahir, Md. Golam Rabiul Alam  

**Link**: [PDF](https://arxiv.org/pdf/2612.37822)  

**Abstract**: Neuromorphic computing seeks to reduce the costs of computation and data transfer in artificial intelligence by leveraging biological principles such as neuronal dynamics, local learning mechanisms, and parallel network architectures. However, many existing learning approaches for neuromorphic neural networks rely on simplified neuronal models, surrogate gradient approximations, or non-local error propagation mechanisms. The study introduces an exploratory brain-inspired neural architecture that unifies Hodgkin-Huxley neuronal dynamics, synaptic transmission kinetics, predictive coding, and a multi-column architecture inspired by the Thousand Brains Theory. Information is represented through continuous synaptic state variables, while synaptic weights are updated using layer-local prediction energies. By computing gradients through the discretized neuronal and synaptic dynamics, the proposed approach avoids the need for surrogate gradient approximations of spike-threshold functions. Simulations of individual neurons and neuron pairs demonstrate characteristic neuronal excitability and conductance based synaptic transmission. The framework is further evaluated on classification problems using both single-column and multi-column configurations, demonstrating its ability to learn across different network architectures. These results offer an initial proof of principle for integrating biophysically grounded neuronal dynamics, predictive coding based learning, and multi-column organization within a unified computational framework. 

---
# When Decodable Grid States Fail to Compose 

**Authors**: Zhiyuan Tao  

**Link**: [PDF](https://arxiv.org/pdf/2612.37803)  

**Abstract**: Can a model compute the right intermediate result and still fail to use it? Models often struggle to combine operations they have learned individually. We investigate where these failures arise in Transformers that execute sequences of operations on synthetic grids. On previously unseen pairs of familiar operations, the model's own output head recovers the correct intermediate grid in 98.2% of trials, yet final accuracy is only 43.5%. We freeze the model and feed its intermediate prediction back through the original input encoder. This simple intervention raises final accuracy to 81.9%, close to what the model achieves when given the correct intermediate grid. In separate training experiments, we find that learning to transform continuous hidden states also improves composition without requiring explicit intermediate predictions. Our findings reveal a gap between the information a model can decode from its intermediate states and its ability to use that information in subsequent computation. 

---
# Emergence of a minimal world model in model-free agents -- shaped by the body it helps regulate 

**Authors**: Mathis Immertreu, Achim Schilling, Thomas Kinfe, Patrick Krauss  

**Link**: [PDF](https://arxiv.org/pdf/2612.37772)  

**Abstract**: Animals remember where they found water and return when thirsty. Such behaviour requires integrating information about the external world and the body's internal state. Whether model-free reinforcement learning agents spontaneously develop such interacting representations remains largely unexplored. We probed and edited the recurrent state of agents trained to survive in a partially observable multi-agent environment under a homeostatic reward. The state encoded the agent's bodily condition, position, recent path and out-of-view resources. Removing the encoded path disrupted forward movement, while rotating it redirected movement. Weakening the representation of a familiar water source reduced the likelihood of drinking there next. Conversely, perceived thirst accelerated returns to remembered water, and perceived need increased the persistence of spatial memories even under identical external observations. Model-free reinforcement learning can thus give rise to a minimal world model that supports bodily regulation and is itself shaped by the needs it helps satisfy. 

---
# When Code Models Inherit Mistakes: A Counterfactual Study of Error Transfer in LLM-Based Program Repair 

**Authors**: Yuvraj Verma  

**Link**: [PDF](https://arxiv.org/pdf/2612.37761)  

**Abstract**: A pass/fail score can hide which mistake a model inherits from a faulty draft. We give a model two drafts for the same task in separate prompts and measure which draft's wrong value appears in the repair. The main study comprises 15,300 generations from five model configurations on 104 archived MBPP+ pairs and 66 HumanEval+ pairs that differ by one digit. On archived drafts, Qwen2.5-Coder 1.5B matched the shown error 58.70 percentage points more often than the alternative (95% task bootstrap interval 52.29 to 64.95). On the one-digit panel, the gap was 63.83 points for Gemma 3 1B and 27.08 for Qwen 1.5B. In 13.04% of task-weighted comparisons on that panel, Qwen 1.5B gave the right answer unaided and reproduced both errors when shown their respective drafts. A five-arm follow-up on 66 HumanEval+ tasks found a 90.91-point gap for faulty drafts and 0.00 points for equivalent correct drafts under a common prompt. Public code, benchmark pairs and trial records support recomputation of the results. 

---
# Safety and KV Compression Do Not Couple: Harmfulness-Refusal-Guided Token Deletion against Jailbreaks 

**Authors**: Xue Piao, Xuying Li, Huizhen Shu, Wenjie Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.37759)  

**Abstract**: KV-cache compression has recently been repurposed as a training-free, input-level jailbreak defense, on the assumption that attention-importance rankings (RobustKV) and key-space geometry (AnchorKV) can contribute to a safety decision. We show that safety and KV compression do not couple on the models we test. We find that (i) attention-based token importance is uncorrelated with harmfulness and with refusal, so eviction ordered by it cannot localize the harmful request, and (ii) no direction we find in the key projection causally mediates refusal, since keys route attention but do not determine the content that is refused. We identify a Harmfulness-then-Refusal Trajectory, in which the harmfulness signal peaks at the request and the refusal signal immediately after it; the model identifies the request as harmful before it constructs a refusal. We therefore propose HaRD (Harmfulness-Refusal-guided token Deletion), a defense against three major families of jailbreak attack, semantic manipulation, automated adversarial search and context accumulation, which deletes tokens before prefill and leaves the model and its inference unchanged. HaRD reads harmfulness and refusal directions to detect the jailbreak and locate the harmful query, then deletes the jailbreak prompt around it, exposing the query and leaving the model's own alignment to refuse. We evaluate HaRD on three models across seven jailbreak attacks. On Llama-3.1-8B-Instruct, relative to the undefended model, our method cuts the aggregate harm rate from 69% to 10% and raises explicit refusal from 30% to 86%. HaRD achieves this at minimal utility cost, without increased over-refusal or latency, and substantially reduces both memory and KV cache size on attack prompts. Our code is available at this https URL. 

---
# One Signal for All: Repurposing Photoplethysmography for Disease Risk Assessment Across the Clinical Spectrum 

**Authors**: Jiaming Liu, Cheng Ding, Jian Wu, Hongxia Xu, Yingli Zuo, Daoqiang Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.37758)  

**Abstract**: Photoplethysmography (PPG) is routinely and passively acquired during clinical monitoring, yet its clinical use remains largely limited to derived endpoints such as heart rate, oxygen saturation, respiratory rate, and atrial fibrillation detection. We argue that PPG morphology and its hemodynamic content carry far more physiological information than these endpoints exploit. In this study, we traverse the full spectrum of ICD coded diagnoses and pair each with concurrently recorded PPG. For acute conditions, we formulate an early warning task after three hours of observation together with prognosis status prediction; for chronic conditions, we perform classification at the patient level with strict separation by patient. A total of 63 conditions exhibit associations with PPG morphology across eight disease families: cardiovascular, respiratory, infection, renal, metabolic, neurological, gastrointestinal, and hematologic. These findings extend the potential scope of PPG beyond its conventional cardiopulmonary applications. Compared with structured electronic health record models developed within each dataset, PPG models show competitive performance across clinical tasks, with gains varying by target and metric. The improvement is not the central point. Rather, an inexpensive and continuously acquired signal carries physiological evidence across organ systems that current practice rarely examines, positioning PPG not as another predictor for one disease but as a reusable and continuously available view of systemic physiological state. 

---
# PULSE: Real-Time Flagging of Patch-Induced Stop-Sign Misses in Autonomous Vehicles 

**Authors**: Tahmid Hasan Sakib, Abhijeet Solanki, Syed Rafay Hasan, Terry Guo, Syed Ali Asad Rizvi  

**Link**: [PDF](https://arxiv.org/pdf/2612.37756)  

**Abstract**: Autonomous vehicles rely on camera-based object detectors to find stop signs, and a printed adversarial patch can hide a sign from the detector for long enough that the vehicle does not stop. Defenses that remove the patch are too slow to run on every frame of an embedded computer, so recent work runs them only when a low-cost trigger suspects an attack. We show that a fixed trigger does not transfer reliably across object detectors. It raises false alarms in 93% of clean runs with one detector and flags at most 5% of patched runs with four others. We therefore propose PULSE, a trigger calibrated using clean runs from the detector in use. PULSE uses these runs to model normal detector behavior. At runtime, it accumulates missed detections and frame-to-frame changes in confidence to flag abnormal missed detections of the sign. It needs no attack data and no additional neural network, and it costs 23 microseconds per frame. On five object detectors in the CARLA simulator, PULSE keeps the false alarms at or below 5%. After calibration at three new signs, the PULSE fallback reduces stop-line violations from 42% to 25%, while a simpler rule calibrated on the same clean runs leaves 40%. On a small-scale vehicle (QCar2), the vehicle stopped at all 20 black- and white-patched signs in 10 runs with the fallback on, while all three black-patch runs with the fallback off failed. Our patches cover part of the sign or were optimized for another detector, and the thresholds must be fitted again for each detector, site and session. 

---
# AdaGeoVLN: Selective Geometry Across Representation Depth and Navigation Time for Vision-Language Navigation 

**Authors**: Quan-Dung Pham, Anh Dao, Danh Vinh Le, Nguyen Viet Tri Pham, The-Anh Nguyen, Zhirui Dai, Yiyu Chen, Tuyen P. Le, Truong Nguyen, Quan Nguyen  

**Link**: [PDF](https://arxiv.org/pdf/2609.18789)  

**Abstract**: Vision-language navigation requires aligning language with visual observations while maintaining spatial understanding over time. Geometry foundation models (GFMs) expose intermediate representations throughout their hierarchy, but how navigation policies should use these features and retain historical geometric evidence remains unresolved. We introduce \method{}, a streaming VLN framework that addresses these questions across \textbf{representation depth} and \textbf{navigation time}. Hierarchical GFM--VLM fusion couples earlier, intermediate, and later GFM representations to successive policy stages instead of repeatedly injecting a terminal feature. Navigation-aware GFM memory retains historical VGGT global-attention KV states according to instruction relevance, geometric confidence, and transition novelty under a bounded per-layer budget. Retained states provide geometric context for subsequent observations before fusion with the policy. Across R2R-CE and RxR-CE, \method{} achieves strong performance using a single RGB stream without additional navigation-specific external data. Controlled ablations show that multi-depth coupling substantially outperforms repeated terminal-feature injection at matched fusion locations. Bounded navigation-aware retention preserves navigation performance while considerably reducing GFM-KV memory relative to larger-memory temporal retention. These findings support jointly examining the geometric representations exposed to the policy and the historical evidence retained for future inference. Code will be released upon acceptance at this https URL. 

---
