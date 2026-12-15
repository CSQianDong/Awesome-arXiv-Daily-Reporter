# BigRabbit: Concurrent Local MoE Serving with Dynamic Right-Sized Batching 

**Authors**: Nengneng Yu, Peiqing Chen, Yuchen You, Sixian Xiong, Yibo Zhao, Lin Yang, Zaoxing Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.22935)  

**Abstract**: Self-hosted mixture-of-experts (MoE) models on consumer GPUs increasingly serve concurrent users and parallel agents. Because their weights exceed GPU memory, local engines keep only an expert cache on the GPU, where it competes with request state for memory. Decode throughput therefore peaks at an interior batch size that shrinks as contexts grow, and existing engines miss it: serial execution forfeits up to 6.35x decode throughput, and datacenter-style continuous batching loses up to 1.86x. We present BigRabbit, an offloaded MoE serving engine that keeps the batch right-sized throughout serving. BigRabbit rests on three ideas: (1) a performance model that predicts expert misses from only two workload parameters and provably has a unique optimal batch size; (2) an online learner that tracks this optimum, which we prove approximates an offline clairvoyant schedule without knowing future arrivals or output lengths; and (3) a CUDA virtual-memory pool that moves GPU memory between request state and the expert cache without copying, with surplus requests paused to host memory instead of recomputed. Across three consumer GPUs and MoE models from 35B to 320B parameters, BigRabbit averages 1.4% more decode time than an offline schedule that knows request lengths in advance, delivers up to 1.75x the decode throughput of Strata, the fastest open-source baseline, and completes a multi-agent build 1.13x faster than tuned Strata and up to 6.58x faster than other local engines. 

---
# From Zero to Evolved: Autonomous Model Development for Self-Improvement with Zevo 

**Authors**: Haoyan Yang, Sai Akhil Kogilathota, Xiang Li, Solha Park, Tianming Sha, Jiawei Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.22933)  

**Abstract**: Despite growing progress in automating different aspects of language model development, the broader process of model improvement remains largely driven by human researchers. We introduce Zevo, a self-improving multi-agent system that transforms language model development into a continuous, feedback-driven process. Given a user-defined objective, Zevo coordinates the full lifecycle of model improvement, adapting experimental strategies across successive iterations based on validation feedback and accumulated execution experience. To systematically study autonomous model improvement, we introduce four levels of training autonomy and ZevoBench, a benchmark framework with reference training configurations and separate validation and held-out test suites. We evaluate Zevo on general-purpose instruction tuning of a 32B language model and domain-specific model improvement in math, medicine, and law, without imposing preset per-run time or compute budgets to emulate realistic model development. Across 14 runs involving 7 starting models and 50 evaluation sets, Zevo completes 139 training iterations using 3,224 GPU-hours. On independent held-out test sets, models evolved by Zevo and selected based on validation performance outperform their corresponding starting models and human-trained references by an average of 11.79 and 4.57 percentage points, respectively. Importantly, successive experimentation yields further improvements over the first trained checkpoint in all 14 runs, with an average gain of 5.12 percentage points on held-out tests. These results demonstrate the potential of autonomous multi-agent systems to sustain long-horizon experimentation and continuously improve language models beyond initial training. We open-source Zevo and provide an interactive research platform with complete experimental traces to facilitate accessible and reproducible autonomous language model development. 

---
# DeepPCB: Can AI Models Function as Practical PCB Co-Designers? 

**Authors**: Loren Ashfield, Daniel Rupawalla  

**Link**: [PDF](https://arxiv.org/pdf/2612.22897)  

**Abstract**: DeepPCB is a benchmark of 14 printed circuit board (PCB) layout tasks drawn from 11 open-source hardware designs. Where components are placed and how they are connected affect how signals propagate, how power reaches each component, and how heat dissipates. Our electrical engineers defined 107 criteria for component placement and routing across the 14 tasks. We tested six models, running each task eight times per model. Of the 672 layouts, 652 (97%) were fully connected and passed KiCad's automated design rule check (DRC). Only 206 (31%) met every applicable engineering criterion. In layouts that passed DRC, models placed decoupling capacitors far from the pins they serve, failed to match the lengths of memory traces, and placed thermal vias outside the pads they were meant to cool. Across five of the six models, 99.8% of layouts were fully connected and passed DRC. Yet even the best-performing model met all applicable engineering criteria in only 44% of its attempts. To serve as reliable PCB co-designers, these models must apply the electrical and thermal constraints of each circuit far more consistently when placing components and routing traces. 

---
# Interpretability (Propositional and Mechanistic) Needs Behavior 

**Authors**: Daniel C. Friedman, Eamon Duede  

**Link**: [PDF](https://arxiv.org/pdf/2612.22864)  

**Abstract**: As LLMs become more capable, researchers have turned to ``under-the-hood'' methods, using mechanistic interpretability techniques to test whether LLMs learn and maintain internal representations that function as beliefs, desires, or intentions. We argue that, as currently practiced, attitude attributions drawn from these methods rest on insevere tests. By probing LLM representations in isolation, they remain insensitive to the ecological contexts in which such states are actually deployed, and so pass candidate representations through tests which rival hypotheses (e.g., acceptance rather than belief, trained disposition rather than desire, Plan B reasoning rather than commitment-failure) would pass equally well. What restores severity is systematic manipulation of the context in which the system is deployed and its behavior observed. Drawing inspiration from an influential critique in neuroscience, we propose what we call ``ecologically sensitive behavioral analysis'' (ESBA). Rather than defend an eliminativism about mechanistic tools, our proposal is that behavior is prior and constraining in a way that generates and disciplines the hypotheses that under-the-hood investigation then tests. 

---
# ConstructionBench: How Does Collaborative Visual Construction Scale? 

**Authors**: Jasin Cekinmez, Addison J. Wu, Thomas L. Griffiths, Zhuang Liu, Karthik Narasimhan  

**Link**: [PDF](https://arxiv.org/pdf/2612.22831)  

**Abstract**: Collaborating in the physical world requires agents to plan their work, keep track of progress, and coordinate their actions. How well do these abilities scale as AI agent teams grow? We introduce ConstructionBench, a benchmark where teams of AI agents work together to assemble jigsaw puzzles and 3D brick structures in a shared environment, where their actions can help or interfere with one another. Across frontier models, we find that larger teams generally build faster, but with diminishing returns. Doubling a jigsaw team from one to two agents yields a median 1.7$\times$ speedup, compared with 1.2$\times$ from 16 to 32 agents. Larger tasks benefit more from additional agents, but oversized teams can perform worse. Tasks requiring agents to move objects together take longer, but benefit more from additional agents than tasks without such constraints. ConstructionBench provides a foundation for studying how AI agents coordinate and build together in shared physical environments. 

---
# An Interactive Simulation Benchmark for Sequential Diagnosis of Engineered Systems 

**Authors**: Francesco Compagno, Daira Pinto Prieto, Jan-Christoph Kalo, Paul Groth  

**Link**: [PDF](https://arxiv.org/pdf/2612.22815)  

**Abstract**: Diagnosis has a long and challenging history in AI. It is also of critical importance in the context of maintenance of equipment failures, where sequential diagnosis, identifying root causes through iterative probing of the failed system, is especially difficult as each test changes the information state that determines what to do next. Despite its importance, there is no benchmark designed to evaluate artificial diagnostic assistants for sequential diagnosis. To address this gap, we introduce an interactive simulation benchmark for evaluating diagnostic assistants across the symbolic to neural spectrum. The benchmark is grounded in an analysis of diagnostic difficulty factors drawn from the AI and maintenance engineering literature. Unlike existing benchmarks, which focus on fault detection, passive monitoring, or non-sequential diagnosis, ours explicitly models the iterative action-observation loop of reactive maintenance and supports fully programmatic execution. The benchmark comprises five engineered systems and 135 annotated diagnostic scenarios covering a range of fault types and difficulty factors, an interactive simulation layer, and a metric suite spanning success rate, time cost, stability, and qualitative aspects of diagnostic quality. We also evaluate two assistants - a knowledge-graph-based neuro-symbolic assistant and an LLM-based assistant instantiated across multiple models - showcasing complementary challenges of each paradigm. 

---
# Strategic Oscillation, Adaptive Memory, and Variable Neighborhood Search: A Framework for AI-Integrated Optimization 

**Authors**: Fred Glover, Gary Kochenberger, Haibo Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.22803)  

**Abstract**: Variable neighborhood search has popularized multi-neighborhood approaches for optimization. Previously, Strategic Oscillation (SO) employed multiple neighborhoods, varied move types, assessment functions, and feasibility checks (along with other search controls). Adaptive Memory Programming (AMP) introduced additional facilities to leverage past search information in decision-making. Rather than considering SO, AMP, and VNS as separate and/or sequential approaches, we show how they are related. VNS provides a specific approach for controlling neighborhood changes, while SO and AMP provide a more general facility for coordinating critical search components (including neighborhoods, assessments, moves, feasibility, intensification, and diversification) and for using past search information to make decisions. Thus, SO and AMP provide general principles for coordinating and learning from searches, while VNS provides a well-defined approach for multi-neighborhood search which highlights its benefits for optimization. Building on our understanding of how these approaches relate, we present an integrated AI-based optimization approach. Within this approach, decisions about neighborhoods, assessment functions, memory, intensification, and diversification are made based on both the current search situation and past search information. Our integrated approach effectively exploits the search terrain to extend the scope of adaptively controlled search beyond what neighborhood switching alone can achieve. 

---
# PreferTripPlan: Benchmarking Preference-Aware Planning with LLMs 

**Authors**: Md Imbesat Hassan Rizvi, Subhabrata Dutta, Xiaodan Zhu, Iryna Gurevych  

**Link**: [PDF](https://arxiv.org/pdf/2612.22794)  

**Abstract**: Personal preferences shape real-world decisions through rich structures, including composition, priority, trade-offs, contextual scope, optimization, and temporal ordering. Automated planners acting on users' behalf must honour these structures as stated in natural language, yet they have historically been studied in isolation within formal frameworks, while existing benchmarks typically encode preferences as personas or attribute-value constraints, assessed as a whole. To study these structures jointly within a single grounded, long-horizon plan, we introduce PreferTripPlan, a benchmark for structured preference reasoning, instantiated in multi-day, multi-city travel. As situational requirements routinely change, we pair queries with long-term user profiles from which their preference components may deliberately diverge. Together, these enable structure-aware evaluation, diagnosing satisfaction to each preference component. Across 5 LLMs, the best performing model achieves 20.9% preference-compliant plans under direct planning on test set, whereas equipping the same model with an agentic retrieval-and-repair loop using verifier feedback raises this to 31.1%. Performance varies by preference structure and interaction, and models exhibit profile bias and specification gaming such as inflated trivial satisfaction, sometimes explicitly verbalizing these shortcuts. PreferTripPlan provides a testbed for advancing structure- and profile-aware evaluation of preference-aware planning. 

---
# LLM Inference as a Learning Rule: Neural Weight Adaptation from Scalar Feedback 

**Authors**: Zihe Zhao, Yutao Yue  

**Link**: [PDF](https://arxiv.org/pdf/2612.22787)  

**Abstract**: Can inference serve as the update rule of a training loop? We place a large language model (LLM) where an optimizer such as Adam normally sits: at every step it reads the evaluated weight vectors with their scalar losses and writes the complete next weight vector, and every valid proposal is executed, whether the loss falls or rises. The LLM sees no examples, labels, or gradients, and the adapted network runs forward passes only. Across three function-fitting targets, six initializations, and two history conditions, a 25-parameter ReLU network receives 1,400 updates in each of 36 trajectories, and the loss keeps falling throughout. The network is small by design, so that each decision can be checked against exact references. The returned loss steers the next step: when 200 recorded requests are sent once as recorded and once with the sign of the last loss change flipped, the LLM reverses its previous step in 67.0% of the replies shown a rise and in 7.5% of those shown a fall. Large drops come from streaks in which it keeps moving the same weights in the same direction with growing steps, and all 31 loss spikes above tenfold are repaired within three steps. A second controller from another model family, with one twentieth of the parameters, repeats the first 500 updates and every intervention: the descent, the repair of spikes, and the need for reasoning recur, and the flipped loss moves its replies in the same direction with a smaller effect (22.5% against 4.0%), while the growth of the steps appears only with the main controller. The strongest numerical optimizers reach lower loss on all three targets at far smaller cost; the loop runs without gradients or step sizes, with the prompt as its design choice, and leaves a readable record of every update. 

---
# FLEX-Edit: Constraint-Adaptive Molecular Editing with Mode-Aware Reward Optimization 

**Authors**: Jinwei Zhang, Mengdi Yu, Yu Zhang, Jidong Tian, Xiaokang Yang, Yaohui Jin, Yanyan Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.22775)  

**Abstract**: Molecular editing aims to achieve desired property changes while maintaining a task-appropriate relationship to the source molecule. In medicinal chemistry, this spans conservative analog design and broader scaffold exploration during hit-to-lead and lead optimization, where the appropriate degree of structural freedom can change as knowledge of the structure-activity relationship accumulates and design constraints evolve. Prior text-guided molecular editing benchmarks typically fix the structural regime as scaffold-preserving or property-first, rather than expose it as a request-level choice, and center evaluation on property hit ratio. Such settings do not capture workflows requiring hard scaffold preservation, a relaxable scaffold preference, or broader source-conditioned exploration. We study constraint-adaptive molecular editing, where each request specifies property objectives and a structural constraint mode. We introduce FLEX-Edit, a fine-tuned molecular language model that generates edited molecules conditioned on the source, objectives, and constraint mode. FLEX-Edit combines molecular warmup, supervised edit tuning, mode-aware online Group Relative Policy Optimization (GRPO), and optional reward-guided reranking. Its reward accounts for objective satisfaction, mode-specific scaffold behavior, source relatedness, and anti-hack safeguards. We construct FLEX-EditBench, a mode-aware benchmark that evaluates editing success and diagnostic behavior beyond hit ratio alone. On FLEX-EditBench, FLEX-Edit rerank@4 achieves 86.20-90.93% strict property success and 76.87-89.97% complete-edit success across modes, exceeding the strongest baseline by up to 29.60 and 14.43 percentage points, respectively. It yields mode-dependent scaffold-retention patterns and generalizes to unseen attachment-aware scaffolds, sources, and three-objective combinations. 

---
# Weight-Space Programming Needs a Standard Library 

**Authors**: Chandrahas Aroori, Kirah Sapong  

**Link**: [PDF](https://arxiv.org/pdf/2612.22773)  

**Abstract**: Autonomous coding agents fail at forward-pass-free Weight-Space Programming because modification requires edits on unobserved activations. We build wsp_toolkit, an open-source toolkit that provides primitives across five static-algebra families (contrast profiling, static weight forensics, surgical steering, hardware compilation, and preflight patch verification) for coding agents to consume via MCP, CLI, and Python SDK. Across 222 verified runs on 20 unmodified WeightBench tasks with Claude Haiku 5.5, Claude Sonnet 5.5, and gpt-6-astra, wsp_toolkit lifts Sonnet on Reasoning-Loop Repair (Variant 3) from 0.110 raw to 0.542, moves Haiku on Dead-Neuron Pruning from 0/3 timeouts to 3/3 solves (15x faster than hints), reaches zero-variance Outlier Migration at 13-15x lower cost than raw Sonnet, and transfers to gpt-6-astra; no run that called the primitives triggered a forward-chain quarantine. 

---
# Explainable Federated Model for Carbon Emission Monitoring and Policy Support 

**Authors**: Aleakhya Pandetia, Pranav M. Pawar, Mithun Mukherjeea, Raja Muthalagu  

**Link**: [PDF](https://arxiv.org/pdf/2612.22748)  

**Abstract**: Carbon emission is a common by-product of today intensive developments in multiple sectors that utilize natural resources. Undoubtedly, the unchecked emissions from direct and indirect sources significantly contribute to global warming and climate change. Therefore, regular monitoring and assessment of carbon output are crucial for achieving sustainable goals as well as informed policymaking. At the same time, due to the availability of advanced technology, it has become easier to obtain information about emissions and factors that affect them. However, most of these models take centralized data, therefore either raising privacy concerns or failing to provide actionable insights. This paper aims to propose a federated learning framework that enables decentralized training on emission data while ensuring data privacy. We consider an effective neural net model to build local client models, whose knowledge is aggregated for the global model under a federated framework for comparative analysis. Additionally, we incorporate SHapley Additive exPlanations (SHAP) for local and global level interpretability. This enables to generation of a text summary using the Chatbot API for human-understandable policy recommendations. The outcome of this paper is a policy recommendation system that utilizes federated learning and XAI to identify high-impact emission features and suggest targeted strategies to mitigate them. The proposed framework aims to guide policy-makers and environmentalists with data-driven insights for climate actions based on carbon emissions on both local and global scales. It is important to note that the combination of federated learning, explainability, and automated policy recommendation generation makes the framework practical. 

---
# SOLID: Slot-Oriented Learning with Instance Denoising for Vehicle Routing Problems 

**Authors**: Loc Nguyen, Nguyen Khanh Long, Nguyen Tran Minh Nhat, Pham Vu Tuan Dat, Long Doan, Vu Gia Nam, Huynh Thi Thanh Binh  

**Link**: [PDF](https://arxiv.org/pdf/2612.22716)  

**Abstract**: Vehicle Routing Problems (VRPs) arise across many real-world constraint combinations. Recent neural combinatorial optimization approaches perform well on individual variants but often fail to generalize across unseen constraint combinations. We hypothesize that existing neural decoders entangle local feasibility signals (current vehicle state) with global structural signals (spatial organization of the instance), tying learned decisions to the training constraint set. We introduce SOLID (Slot-Oriented Learning with Instance Denoising), which separates these signals through a dual-pointer decoder with capped score-level gating. Node embeddings are compressed into routing-region representations via Slot Attention for global structure, paired with a node pointer for local feasibility. An auxiliary denoising objective regularizes the slots during training and is discarded at inference with no added cost. Across 16 VRP variants, including combinations unseen during training, SOLID consistently outperforms strong baselines, especially out-of-distribution. These results suggest that explicitly separating signals improves the generalization of neural routing models. 

---
# Evaluating Recursive Self-Improvement for Agent Token Efficiency 

**Authors**: Junle Li, Weijian Deng, Hehe Fan  

**Link**: [PDF](https://arxiv.org/pdf/2612.22689)  

**Abstract**: Improving agent token efficiency requires more than shortening responses, as total cost depends on how the agent executes its workflow. Can recursive self-improvement (RSI) reduce this whole-task cost while keeping quality close to baseline? We adapt five representative methods to revise agent harnesses with the model fixed and select low-cost revisions under a quality constraint. Across five representative benchmarks with independent repetitions, three of the 15 method-benchmark pairs with candidates tested in both runs used fewer tokens at equal or higher mean test quality. AFlow cut token use by 79.7% on HotpotQA by sending fewer repeated demonstrations, while RRSI cut it by 22.7% on ALFWorld by shortening checker responses. Call counts changed little in both cases. On HotpotQA, initial AFlow revisions missed the quality threshold in both runs. Subsequent revisions met it and cut token use further. The benefit of inheritance over direct edits at equal cost remains open. 

---
# A file-level catalog of cells and test conditions for leakage-aware machine learning on public battery data 

**Authors**: Emanuele Nicoletti, Fabrizio Pittorino, Wesley Qi Tong Poh, Simon Achatz, Manuel Roveri  

**Link**: [PDF](https://arxiv.org/pdf/2612.22685)  

**Abstract**: Battery machine learning models learn from public data in which experiments often test several cells under one condition. Such cells form a condition group, and we call them twins. When twins fall on both sides of a split, the test includes conditions already seen in training. Whether this is leakage depends on the claim. Matching a split to the claim, and measuring how many test cells have a twin in training, needs file-level metadata that most public datasets lack. RedoX Battery Hub is a catalog of public battery datasets that provides it. Of 441 experiments, 434 have a specification of their test conditions. A metadata record describes the system, the cells, the tests and the supported tasks. A parser converts the raw files into one schema. An AI agent wrote these records, scripts checked them against the sources, and an author reviewed the unconfirmed cases. Split tools build splits matched to a claim and report the exposure of any split. 

---
# Resource-Constrained Sampling for Long-Tailed Multi-Domain RLVR 

**Authors**: An Li, Xuan-Zheng Lin, Min-Ling Zhang, Tong Wei  

**Link**: [PDF](https://arxiv.org/pdf/2612.22677)  

**Abstract**: This paper studies training resource allocation in long-tailed multi-domain reinforcement learning with verifiable rewards (RLVR) for vision-language tasks. To guide allocation between data-rich head domains and data-scarce tail domains, we characterize each domain's response to prompt diversity and continued optimization through controlled single-domain experiments. Some domains achieve most of their gains with few distinct prompts and limited optimization, while others benefit from greater diversity and continued training. Sampling domains in proportion to their size or with equal probability overlooks these differences in learning potential. We introduce Reinforcement Learning with Resource-constrained Sampling (RLRS), a simple but effective approach that allocates training resources according to online estimates of domain learning potential. Within each selected domain, RLRS estimates prompt utility from mean absolute rollout advantages and samples higher-utility prompts more frequently. Because prompt reuse varies across domains, these estimates are based on different numbers of rollout observations. As utility estimates within a domain become more reliable on average, RLRS strengthens prompt prioritization. Experiments on visual question-answering tasks under long-tailed multi-domain training show consistent gains in overall accuracy over strong curriculum baselines. 

---
# RSI-Audit: Measuring Frontier Agents on Auditing RL Environments for Recursive Self-Improvement 

**Authors**: Zhengyan Shi, Yixuan Su, Anqing Zheng, Billy Porter, Jeonghye Kim, Yao Lu, Hyunwoo Kim, Qiang Zhang, Xingdi Yuan  

**Link**: [PDF](https://arxiv.org/pdf/2612.22670)  

**Abstract**: Automated evaluation and reinforcement learning (RL) rewards are a primary driving force of recursive self-improvement (RSI), yet as large language models (LLMs) generate benchmarks and RL environments faster than humans can validate them, ensuring their correctness has become a critical bottleneck. Left unchecked, flawed environments distort evaluation signals and corrupt RL training rewards, misdirecting self-improvement. We introduce RSI-Audit to measure autonomous auditing of benchmarks and training environments, curating 40 long-horizon software engineering environments where grader rejections can be verified by code execution and an LLM agent is tasked with outputting the exact set of unfair tests: tests that pass under one reference solution yet falsely reject other valid solutions with zero reward. Every unfair-test label is backed by a concrete valid solution that satisfies the prompt, codebase, and domain conventions yet fails the test, without relying on LLM-judge prompts or cross-model voting. Across 26 frontier LLMs paired with their agent harnesses, Claude Fable 5.2 (max) reaches 57.5% Pass@1 but costs $111 per audit (1.27M output tokens), followed by Claude Opus 5.5 (max), Gemini 4 Neon (xhigh), and Gemini 4 Carbon (high) at 45.0%, 45.0%, and 43.3% Pass@1 (60.0%, 52.5%, and 52.5% Pass@3), seven models at 23.3%--30.0%, and fifteen models at 10.8%--22.5% (vs. 15.0% for an always-empty baseline). These results show that even today's frontier coding LLMs are not yet reliable environment auditors, motivating explicit methods and training to audit benchmarks and training environments as RSI scales across domains. 

---
# Multi-Agent Differentiable Simulators 

**Authors**: Matias Urzua, Anisoara Calinescu, Michael Wooldridge  

**Link**: [PDF](https://arxiv.org/pdf/2612.22657)  

**Abstract**: Differentiable simulators let gradient methods fit dynamical systems to data, yet multi-agent systems have largely stayed outside this development. We define the multi-agent differentiable simulator (MADS) by six characteristics, namely differentiability through discrete decisions, multiple agent types, typed relations, agent-aggregate feedback, a ranked structural prior and confined learning. Known domain facts enter in four certainty tiers, from exact invariants to behavioural closures, and gradients update only what that prior leaves open. We enforce this contract before compilation in mads-jax, a reusable JAX library, and build the Differentiable Agent-Based Simulator (DABS), a macro-micro economic engine evaluated on France (38,219 agents across firms, households and banks) with zero accounting faults and zero gaps. Reverse-mode differentiation computes the eight-forecast Jacobian for 84 parameters in 27.94 milliseconds on one GH200 graphics processor (2.80 forward runs against 85 for finite differences). Across 12 rolling refits from 33 starts (48 origins, 2008Q1 to 2019Q4), training lowers per-origin loss by 0.0545 (90 per cent interval [-0.0804, -0.0287]) and improves output and consumption forecasts. On identical 96-core Xeon silicon, DABS calibrates 84 parameters 520 to 4,159 times faster per start than the seven-parameter benchmark of Wiese et al. (2,741 to 21,924 times on a 700-watt H200). All 33 trained models pass four held-out regularities, conformal calibration lifts 90 per cent out-of-sample coverage from 11.1 to 88.9 per cent, and gradients solve an eight-quarter downturn policy in 5.49 seconds. Lifting accounting confinement during policy design understates true policy loss by 30.4 per cent, under-cuts interest rates by 48.8 basis points and more than triples excess public debt. 

---
# CMO-Bench: Measuring Marketing Judgment of AI Agents Across the Digital Campaign Lifecycle 

**Authors**: Guanyun Zou, Fei Ye, Tianyi Zhang, Zeming Liu, Jianghao Lin, Quanming Yao, Yangqiu Song, Jiajun Li, Huan Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.22656)  

**Abstract**: Frontier AI agents perform strongly on coding and reasoning benchmarks, yet these advances have not produced reliable decision-making in economically consequential workflows such as digital marketing. We argue that this disconnect reflects a core evaluation gap: existing benchmarks reward closed-form answers or surface file completion rather than professional judgment under coupled budget, channel and compliance constraints. This paper introduces CMO-Bench, a benchmark designed to evaluate AI agents on decision-time marketing judgment across the full digital campaign lifecycle. Developed with senior marketing practitioners and grounded in the IAB Digital Media Buying and Planning Certification, CMO-Bench organizes 160 tasks across six work domains and three campaign stages. Tasks place agents in sanitized offline workspaces with post-hoc outcomes sealed out, while evaluation decouples file-delivery gates from 3,352 evidence-anchored binary criteria that credit valid alternatives. Current results expose a sharp execution-judgment chasm: across 13 frontier systems, agents pass file-delivery gates on 99.4% of attempts, yet mean scores span only 0.1272 to 0.2257 against a 0.9913 expert reference mean. Beyond ranking frontier systems, CMO-Bench provides a diagnostic instrument for closing the gap between fluent deliverable generation and commercially sound decision-making. 

---
# Benchmarking hosted and local System One models on regulated and sensitive text 

**Authors**: Shaman Narayanasamy  

**Link**: [PDF](https://arxiv.org/pdf/2612.22646)  

**Abstract**: System One models (SOMs) answer a question about a piece of text with a typed answer, such as yes or no, a class label and/or a probability, in a single call. Jev, a hosted SOM by TypeSafe, was released on 15 September 2026. Subsequently, open SOMs followed within weeks, as viable options for text from regulated domains, where data often may not leave the premises. The question is whether an open SOM run locally can replace Jev on regulated and sensitive text with equivalent accuracy and performance. I compared eight SOMs on identical items with frozen questions: Jev and seven open SOMs of 0.3 billion (B) to 27B parameters, on 13 core datasets (27,740 scored items) covering tax statutes, contracts, insurance policies, privacy policies, FDA recalls, pharmacovigilance, biomedical literature, central-bank communication and prompt injection. Two open 27B SOMs matched Jev on the pooled area under the ROC curve (AUROC), with a difference of +0.001 (95% CI -0.012 to +0.013) for Decider and -0.005 (-0.016 to +0.006) for InnerJev. The third open 27B SOM and the two open 9B SOMs trailed by 0.019 to 0.028, and the two SOMs under 1B parameters reached a mean AUROC of 0.63 and 0.69. On 323 peer-reviewed biomedical papers published after the release of every open SOM's base model, Jev and every open SOM of 9B or more reached an AUROC of 0.99 or higher, and on a further 66 papers published after the release of all eight SOMs, they ranked every yes/no pair correctly. Decision thresholds are unique from one dataset to another for any SOM. Jev was the least consistent across runs, with its yes/no labels switching on 314 of 29,738 identical repeat requests (1.06%), while every local SOM kept its labels. Open SOMs of 9B or more repeated 46 to 98% of the errors of Jev. Open SOMs of 9B to 27B parameters run locally are a feasible option for regulated and sensitive text, given the necessary GPU capacity. 

---
# AS1Bench: Evaluating System-One Decisions Across the Agent Lifecycle 

**Authors**: Zifei Shan, Yao Zhou, Haolin Yan, Dahai Peng, Lifan Zhao, Jizhan Fang, Qian Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.22634)  

**Abstract**: Agentic systems make numerous local decisions throughout execution, such as skill selection, memory relevance, rubric grading, response verification, and safety checks. The rise of System-One decision models opens new opportunities for agents in both efficiency and effectiveness, but an agent-native benchmark spanning this entire lifecycle is missing. We present AS1Bench, a benchmark organized around the agent lifecycle with a common interface. The benchmark contains 15,696 text items across 8 domains and 80 tasks, with each item typed as categorical selection, binary judgment, or ordinal scoring. The tasks are adapted from established benchmarks, generated from programmatic rules, or extracted from agent trajectories and open-environment rollouts. For dataset quality control, we use two frontier language models to verify items through unanimous agreement, enforcing three-way agreement with reference labels where available. We evaluate 18 open-weight and proprietary decision models, with aggregate accuracy ranging from 44.3% to 76.2% with substantial headroom across both open and proprietary systems. Seventeen of the 18 decision models score lower on agent-native items than on adapted items, with the gap concentrated in long-trajectory completion verification. Multi-step failure localization and execution reflection triggering also remain key bottlenecks. At four matched parameter scales from 2B to 27B, the strongest dedicated decision model exceeds the corresponding direct-output Qwen3.5 judge by 6.0-8.3 percentage points. We release the benchmark, predictions, and scoring code to support evaluation of System-One models for agents. 

---
# RuleReveal: Deployment-Aware Diagnostic Benchmarks for Decision Agents 

**Authors**: Wichinpong Park Sinchaisri, Nicholas Chen, Jiaming Guan  

**Link**: [PDF](https://arxiv.org/pdf/2612.22586)  

**Abstract**: Identical losses on individual tests can conceal differences in how agents make decisions. Two schedulers can meet every deadline by doing jobs in different orders, yet only one may still do so when deadlines tighten. We study how to select a small, fixed benchmark that reveals such differences. RuleReveal weights pairs of reference agents by how often their actions differ on the intended workload. A suite is $\epsilon$-diagnostic precisely when it distinguishes every pair whose disagreement rate exceeds $\epsilon$. Greedy selection covers at least $1-1/e$ of the pair weight an optimal suite of the same size could distinguish. In subset selection and scheduling, eight of 500 test menus separated pairs accounting for over 99.9% of the sampled disagreement weight among 122 reference agents per domain. For held-out linear and threshold variants, choices on those menus predicted average loss relative to the best feasible action with baseline mean absolute error below 0.003 in both domains. For these agents, weighting modestly reduced prediction error under shift relative to unweighted coverage, with no clear gain at baseline. Including outside-family agents favored unweighted coverage under the primary tie rule. For familiar agents at baseline, per-menu regrets predicted about as well as actions on the same tests. Observing choices reveals which tests distinguish agents even when their losses agree. 

---
# Reconstructing Corporate Climate Disclosure Scores from Public Rules and Coarse Labels 

**Authors**: Lei Zhang, Di Wang, Yi Wu, Yan Zhang, Zhiqi Shen  

**Link**: [PDF](https://arxiv.org/pdf/2612.22546)  

**Abstract**: Carbon Disclosure Project (CDP) operates the world's largest corporate environmental disclosure system, and its climate scores, which assess self-reported disclosures and climate management practices, inform investment and procurement decisions. Each score involves hundreds of interdependent criteria across four ordered levels. Automating this process presents two challenges: 1) fine-grained public scoring rules are paired with coarse company-level supervision, with no intermediate scoring outcomes available, and 2) scoring requires heterogeneous operations, ranging from deterministic rule execution to semantic judgments under partial evidence. We present PRISM-CDP, which combines explicit execution of public scoring rules with evidence-grounded interval modeling and company-level calibration to reconstruct official scores under coarse supervision. It compiles scoring rules into an executable graph, represents deterministic outcomes as singleton intervals, and uses quotation-validated LLM judgments to narrow unresolved score intervals. These intervals propagate through the scoring hierarchy into a company-level process state, from which a probabilistic calibrator learns the mapping to official scores, including the effects of published thresholds and essential criteria not yet encoded in the graph. On a corpus of 4,312 companies, PRISM-CDP achieves higher ordinal agreement with official scores than baselines based on metadata, response text, disclosure coverage, and an LLM-generated rubric, with its best variant significantly outperforming the strongest baselines. Further analyses demonstrate that process-aligned interval representations provide predictive information beyond disclosure coverage and remain effective with limited training labels. 

---
# Deriving Probabilistic Argumentation: Semantics as Equilibria of One Canonical Game 

**Authors**: Maxime Brouat  

**Link**: [PDF](https://arxiv.org/pdf/2612.22535)  

**Abstract**: Where probabilistic argumentation posits a distribution over extensions as a primitive, we derive one from a single game, for stable and grounded semantics on irreflexive frameworks. To every abstract argumentation framework $AF$ we associate a canonical game $G_{stab}(AF)$ whose players are the arguments themselves: asserting is worth $+1$ when no attacker is asserted, $-1$ otherwise, withdrawing $0$. The stable extensions are exactly the pure Nash equilibria, and grounded arguments are accepted with probability one at every equilibrium. Measured against the postulates of Hunter and Thimm, independent randomisation satisfies foundedness and a tight multiplicative bound yet violates coherence and optimism; passing to correlated equilibria, the distributions over stable extensions of Thimm, Baroni, Giacomin and Vicig reappear as the ex post correlated equilibria, a face of the correlated-equilibrium polytope, all of them justifiable. Independence breaks coherence; correlation over the stable extensions restores it. Every finite claim is verified in exact rational arithmetic. 

---
# I-HWM: Identifiable Phase Space for Hamiltonian World Models 

**Authors**: Boyao Yang, Jin Li, Sen Cui, Changshui Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.22529)  

**Abstract**: World models learn latent coordinates for prediction and control, whereas canonical Hamiltonian dynamics require position and momentum coordinates. Rotations, mixtures, and rescalings can preserve predictions while changing the Hamiltonian operator in the learned coordinates. Chart contraction and unobserved dynamics can also lower geometric losses without improving the physical vector field. We introduce an identifiable Hamiltonian world model (I-HWM) that anchors an exact-dimensional phase chart to observed configuration and velocity. It defines momentum through a positive-definite metric, fits a one-step port-Hamiltonian transition, and calibrates predicted velocity during training. Experiments on linear and nonlinear systems recover the physical vector field after coordinate identification. Across DreamSAC, TD-MPC2, and GIT-STORM, I-HWM improves return or motion prediction while using the native world-model representations. These architectures span latent imagination, model-predictive control, and Transformer-based visual dynamics, showing that the approach transfers across world models. Our code is available at this https URL. 

---
# From Probabilistic Argumentation to Three-Valued Weighted Gradual Semantics 

**Authors**: Alessio Zaninotto, Nir Oren, Bruno Yun, Srdjan Vesic  

**Link**: [PDF](https://arxiv.org/pdf/2612.22509)  

**Abstract**: Acceptance-only approaches to argumentation fail to distinguish between an argument being rejected and merely undecided. We combine probabilistic argumentation frameworks (PrAFs) and weighted gradual semantics by interpreting an argument's weight as its probability of being present. We show how to replace uncertain attacks by uncertain arguments while preserving the label probabilities of all original arguments. On this basis, we define PrAF-based weighted gradual semantics for grounded, preferred and stable labellings under both sceptical and credulous inference. Our central contribution is a three-valued semantics that assigns to each argument a triple of degrees, corresponding to being accepted, rejected, and undecided. We study the resulting semantics axiomatically. We recall the standard single-valued principles, introduce new principles tailored to the three-valued setting, and characterise which principles each variant satisfies. 

---
# RxMAS: An Evidence-Driven Multi-Agent System for Traceable Medication Recommendation 

**Authors**: Yue He, Huangwei Chen, Zuyi Long, Tianyu Lin, Yumeng Guo, Feiwei Qin, Zhu Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.22478)  

**Abstract**: Medication recommendation is an important task in clinical decision support, aiming to identify a safe medication set for the target visit. Existing methods have improved predictive performance and medical reasoning. However, most methods still provide limited traceable evidence for specific medication choices and make little distinction among different medication needs. To address these limitations, we propose RxMAS, an evidence-driven multi-agent system for traceable medication recommendation. RxMAS treats the complete medication set as the decision unit in a hierarchical candidate space that distinguishes the continuation of current medications from the selection of additional medications. A dual-source evidence mechanism integrates empirical prescribing evidence with medical knowledge evidence. The resulting evidence is used to assess candidate medication combinations in terms of therapeutic goal coverage, support from prescribing priors, and patient-specific safety risks. The system links medication inclusion or exclusion decisions to supporting evidence, establishing a traceable evidence trail for an auditable recommendation report. Experiments on MIMIC-III and MIMIC-IV show that RxMAS improves medication recommendation performance and effectively controls drug-drug interaction risk. 

---
# EarthArena: Benchmarking Agents on Real-world, Long-Horizon Scientific Tasks in Earth Observation 

**Authors**: Bingxian Wu, Zhounan Yu, Jin Bai, Zhuoxuan Li, Yidan Zhang, Tang Liu, Yukun Yan, Ling Yao, Zonghao Guo, Maosong Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.22462)  

**Abstract**: Scientific investigations in Earth observation (EO) rely heavily on rigorous spatiotemporal reasoning and physical modeling, combining multi-source heterogeneous sensor data, geospatial processing pipelines, and interdisciplinary analysis into long-horizon workflows with interdependent stages. Spatiotemporal misalignments, preprocessing errors, and physical inconsistencies can propagate through these workflows and undermine scientific conclusions. Yet existing benchmarks provide limited evidence of whether AI agents can maintain scientific validity throughout realistic EO investigations. We introduce EarthArena, a benchmark comprising 129 executable tasks derived from 36 peer-reviewed publications across diverse EO domains. Each case organizes interdependent tasks around a scientific question, with reference results and human-reviewed rubrics for evaluating answers, intermediate artifacts, and execution evidence. Scientific feedback supports revision after an unsuccessful initial submission, with at most two submissions per task. Across six models and three agent harnesses, the best-performing configuration achieves a case-averaged Rubric score of 43.92, indicating substantial room for improvement. Further analyses suggest that visual access can support geospatial data interpretation and result verification, while performance varies with context management, scientific feedback, and domain tool availability. Model rankings also shift across harnesses, underscoring the importance of evaluating the complete agent system. Together, these findings highlight the need for stronger visual understanding and harnesses tailored to scientific workflows to advance AI agents in Earth observation. 

---
# Decentralized Coordination and Physics-Based Accountability of Grid-Forming Inverters through AI Agent Representations 

**Authors**: Dan Mitrea, Tudor Cioara, Liana Toderean  

**Link**: [PDF](https://arxiv.org/pdf/2612.22353)  

**Abstract**: The coordination of distributed grid-forming inverters is challenging because independently owned resources must achieve system-level stability and power-sharing objectives using decentralized and potentially malicious information about local capabilities and operating conditions. In this paper, we address this problem by introducing a decentralized coordination mechanism that combines AI agents, blockchain-based smart contracts, and physics-informed validation. Each AI agent, representing a specific grid-forming inverter, declares the inverter's expected power contribution for each coordination epoch, while smart contracts enforce the coordination rules and maintain an immutable record of declared and observed behaviour. A physics-based detection mechanism, combining cumulative-sum change detection with feeder-level physical constraints, identifies deviations between the agent's declarations and the associated inverter's physical behaviour without interfering with real-time stability dynamics. The AI agents are linked to their corresponding physical inverters through an ERC-8004-based identity and reputation layer offering a verifiable on-chain identity and enabling accountability and adaptive reduction of the inverter's contribution when misbehaviour is detected. Evaluation results using the PTProsumer dataset show that coordination reduces the mean absolute frequency deviation from 133 to 47 mHz under honest operation. When two of four malicious agents collaborate, detection reduces the deviation from 223 to 80 mHz, while incorporating declared uncertainty reduces false penalties from 18 to 6 per day. Experiments with up to 100 inverters demonstrate manageable computational and blockchain overhead. 

---
# StructReveal-Bench: Evaluating Evidence-Aware Claim Adjudication with Selective Visualization in Data Agents 

**Authors**: Guohao Zhang, Yongshuo Chen, Ji Pei, Lin Xu, Shuai Yuan  

**Link**: [PDF](https://arxiv.org/pdf/2612.22335)  

**Abstract**: In raw-table analysis, correct computation can still lead to an unsupported claim when aggregate summaries obscure decisive structure. Existing benchmarks emphasize end-to-end execution or reasoning over provided charts, but rarely test whether agents can recognize insufficient evidence and acquire the structural evidence needed to justify a claim. We introduce StructReveal-Bench, a 300-instance benchmark of statistically deceptive raw-table tasks for evaluating evidence-aware claim adjudication under evidential uncertainty across five representative workflow demands. It includes a dedicated visualization-driven subset that requires agents to actively reveal otherwise hidden structure in raw data. We also propose PlotPilot, a claim-centered workflow that couples selective visualization with verification-driven local repair of conflicted support in one loop. Across GPT-5.4, Qwen3.7-plus, and DeepSeek V3.2, PlotPilot improves overall StructReveal-Bench accuracy over the best external baseline under each backbone by 6.67, 2.00, and 19.44 percentage points, respectively, while preserving competitive performance on standard data-agent benchmarks. Matched visual-access controls and two-backbone ablations suggest benefits from selective evidence acquisition and repair beyond visual access alone in the evaluated configurations. These results support treating visualization as a claim-conditioned evidence-acquisition action rather than a post-hoc presentation step. 

---
# Bridging the Reachability-Completion Gap in Active UAV Vision-Language Navigation: A Benchmark and Framework 

**Authors**: Lin Zhao, Xiangxian Li, Yang Gu, Anran Lu, Yawen Zheng, Haiyan Li, Juan Liu, Yulong Bian, Di Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.22279)  

**Abstract**: Vision-Language Navigation (VLN) is progressing toward instruction-driven UAV agents for autonomous inspection. Prevailing benchmarks focus on destination arrival, neglecting whether agents acquire task-valid visual evidence after arrival. We formalize this discrepancy as the reachability-completion gap, wherein navigation success does not entail embodied completion. To study this gap, we introduce AirInspect, a benchmark built on the Landmark-Target-Evidence (L-T-E) protocol that separately evaluates semantic navigation, viewpoint refinement, and evidence acquisition. We further present ActUAV, a hierarchical active-perception method that decouples long-range semantic navigation from near-field optimization via event-triggered recovery and deterministic geometric gating. Experiments in simulation show that ActUAV outperforms tested baselines, while AirInspect exposes post-arrival evidence failures (especially in fine-grained inspection) obscured by navigation-centric metrics. These findings underscore the necessity of evaluating embodied visual completion beyond mere arrival. 

---
# PMD: Plan Memory Diffuser for Preference Offline Planning 

**Authors**: Yao Zhang, Xingyue Li, Jing Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.22278)  

**Abstract**: Diffusion-based planners model complete state-action trajectories as a diffusion process and generate long-horizon plans through iterative denoising, offering a natural substrate for preference-aligned offline decision making. Existing methods typically embed preference information during training or conditional generation. As a result, adapting a planner to new preference objectives requires retraining. Unconstrained preference guidance can push generated trajectories outside the support of the offline dataset, leading to degraded task performance. We propose Plan Memory Diffuser (PMD), which moves preference alignment from training time to inference time by injecting gradient guidance into the reverse denoising process of a frozen pretrained planner. PMD comprises two plug-and-play components: Dynamic Memory Guidance (DMG), which retrieves high-quality historical trajectories from an online-updated memory bank and constructs a memory gradient that keeps candidate trajectories within the data-supported region, and Preference Diffusion Planning (PDP), which steers sampling toward preferred behaviors through gradients of a preference reward model learned from rule-derived pairwise comparisons. On three mainstream benchmarks, HalfCheetah, Walker2d, and Maze2D, PMD achieves the highest average Normalized Score and Preference Score among the compared methods, demonstrating that trajectory-level preference alignment and task performance can be jointly attained without retraining the trajectory generator. 

---
# Automated Knowledge Graph Construction for Job Recommendation 

**Authors**: Roan Schellingerhout, Mesut Kaya, Toine Bogers, Francesco Barile, Nava Tintarev  

**Link**: [PDF](https://arxiv.org/pdf/2612.22270)  

**Abstract**: Graph neural networks (GNNs) have become increasingly popular for job recommendation in recent years, due to their strong ranking performance and ability to incorporate structured and unstructured data. However, these models require graphs as input, which can be costly to create. To alleviate this downside, we introduce a pipeline that makes use of large language models (LLMs) to automatically generate knowledge graphs from textual data. We then train and evaluate a GNN on the graphs generated by three different LLMs using three different prompting strategies and compare its performance to traditional text-based models. We also evaluate the user- and provider-side fairness of the GNN trained on the different model-prompt combinations and again compare to text-only baselines. Our results show that a GNN trained on automatically generated knowledge graphs strongly outperforms text-only baselines in terms of ranking performance, while showing varying levels of user- and provider-side fairness depending on the configuration. 

---
# FORGE: Towards Adaptive Symbolic Learning for Multimodal Neuro-Symbolic System with Hierarchical Action 

**Authors**: Zihao Deng, Peijun Ye, Renrui Zhang, Jinyi Huang, Yisheng Lv, Shanguang Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.22230)  

**Abstract**: Neuro-symbolic systems have largely focused on deriving symbolic answers from a predefined knowledge base or neural network, leaving open how explicit knowledge can be adaptively acquired from unstructured experience, grounded in multimodal observations, and realized as continuous actions. We present FORGE, an adaptive multimodal neuro-symbolic learning paradigm that uses an expandable production-rule system as a persistent interface between multimodal perception and action generation. A four-stage auto-formalization workflow first converts natural-language experience into a proposition catalog and typed production rules to form a knowledge base, allowing new propositions to be introduced when the existing vocabulary is insufficient. At inference, a vision-language model performs next-token prediction to instantiate rule antecedents. A knowledge base then retrieves compatible rules and arbitrates them using learned utilities, producing symbolic decisions that condition every denoising step of a diffusion-transformer action generator. We instantiate FORGE for autonomous-driving trajectory planning. From the DriveLMM-o1 dataset, the workflow extracts 5,678 template-specific rules to construct a driving knowledge base, while a Qwen3.5-4B model is trained for multimodal proposition grounding. On the nuScenes open-loop planning benchmark, FORGE achieves average collision rates of 0.23% under the UniAD metric and 0.09% under the ST-P3 metric, demonstrating competitive planning performance while retaining an explicit, inspectable, and extensible trace from natural-language knowledge to continuous trajectories. 

---
# Endless-Harness: Parallel Context Management and On-Demand Skill Routing for Long-Horizon Agents 

**Authors**: Yan Wang, Guo Chen, Yijun Lu, Yichen Xiong, Ziyue Wang, Yifu Xu, Linfeng Zhang, Siheng Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.22220)  

**Abstract**: An agent may realize that an observation matters only after it has disappeared from context. We introduce Endless-Context-Manager, a DeepSeek Harness (DSH) plugin that delegates memory management to a long-lived subagent. While the main agent works, the Context Manager records findings, tracks which claims the evidence supports, and can flag reasoning errors. It frees space by summarizing selected passages while keeping the originals accessible. We also release Skill Router, which lets the main agent load specialized procedures as the task evolves. Across four long-horizon benchmarks in mathematics, physics, and theoretical computer science, mean relative gains over standard DSH with DeepSeek-V4.1-Flash are 11.6% with the Context Manager, 8.9% with skills, and 11.8% with both. 

---
# When Can Patient Models Support Virtual Control Arms? A World Model and a Clinical Language Model on 72 Oncology Trials 

**Authors**: Yunlong Wang, David Ka-Wai Yung, Jay Nanavati, Xinyan Li, Raja Shankar, Arpit Rajauria, Habib Latifizadeh, Qiuling Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.22219)  

**Abstract**: Early in a trial, few control patients are available, yet the treatment effect still has to be estimated. In this paper, we study when virtual control patients from a patient model give a reliable treatment effect. We judge them by the hazard ratio of the trial rather than by patient-level accuracy. We propose a patient world model that simulates monthly laboratory values, progression and death. We combine it with a hybrid design in which a few real controls correct the risk level of the model. We test both on public oncology trials from Project Data Sphere. The data cover 72 trials (43,793 patients), each hidden from training, and ten randomized trials among them provide the real hazard ratios. We further perform zero-shot testing on R0, a 4B-parameter clinical language model pretrained on IQVIA patient health records that contain no clinical-trial data. As a fully virtual control, the world model gives the most accurate hazard ratios for progression-free survival (median bias 0.098 against 0.327 for gradient boosting). With 10% of the real controls, its 95% intervals are 26% narrower than with these controls alone, the bias is lower, and coverage is 100%. Without fine-tuning, R0 ranks patients by overall survival as well as the models trained on the trials, and its intervals in the hybrid design are 11% narrower. A patient model can thus sharpen the estimate of a treatment effect when only a few randomized controls are available. 

---
# STREAM: Sentiment-Enhanced Dynamic Policy Optimization for Multimodal Early Depression Detection in Social Media Streams 

**Authors**: Yixin Sun, Bichen Wang, Yufei Hou, Weixiang Zhao, Yu Zhang, Yanyan Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.22203)  

**Abstract**: Multimodal early depression detection (MEDD) from social media streams aims to identify depressed users as early as possible by chronologically observing their posted videos. Unlike static video-level depression detection, MEDD requires models to handle noisy longitudinal multimodal signals and dynamically decide whether to issue an alert or wait for further evidence. Existing methods usually rely on simple feature concatenation and timestep-wise supervised classification, leading to weak temporal user representations and myopic stopping decisions. In this paper, we propose STREAM, a Sentiment-enhanced Temporal Reinforcement learning framework for EArly Multimodal depression detection. STREAM first constructs a robust user-level representation via Emotion-Guided Cross-Attention, User-level Contrastive Learning, and a Causal and Early Bias Mask, which jointly enhance depression-related affective cues while reducing daily fluctuations. It then formulates MEDD as a sequential decision-making problem and employs Group Relative Policy Optimization to learn an explicit stopping policy that balances accuracy and earliness. Extensive experiments demonstrate that STREAM achieves the best accuracy-earliness trade-off among the compared methods. Attribution and psychiatrist analyses provide exploratory evidence that STREAM attends to meaningful early-stage depression behavioral cues. 

---
# COHPB: Blocking Hallucination Propagation via Counterfactual-Guided Attention Interventions in Multimodal Large Language Models 

**Authors**: Juncong Xiang, Qingmei Tang, Xiulei Wang, Mengmeng Wang, Jiahao Liu, Jiaxuan Lu  

**Link**: [PDF](https://arxiv.org/pdf/2612.22157)  

**Abstract**: Long-form multimodal generation can drift from visual evidence once an unsupported premise enters the context and later tokens elaborate on it. This propagation is consequential in detailed captions, accessibility descriptions, and agentic pipelines, where generated text becomes evidence for subsequent reasoning. We introduce Counterfactual-Oriented Hallucination Propagation Blocking (COHPB), a decoding framework that targets object-level hallucination before a false premise seeds a longer chain. COHPB has three components. The Variational Counterfactual Approximation Framework (VCAF) amortizes a visual re-grounding query learned from paired factual and visual-substitution rollouts. The Attention-Conditioned Intervention Operator (ACIO) masks selected text edges and substitutes a sharpened visual contribution. Counterfactual-Weighted Min-Form Credit Assignment (C-MFCA) trains a PPO-style intervention gate with a same-state leave-one-out soft-min control variate. At inference, every module is frozen and only gated steps invoke one masked suffix replay that recomputes remaining layers for the current token rather than rewriting emitted text. No hallucination label, policy update, post-hoc rewrite, or rollout search is available online. Against the strongest tested baseline, COHPB lowers object-level CHAIR$_i$ from 24.0 to 21.2 and raises the disappearance-and-new-chain-adjusted Chain Blocking Success Rate (CBSR) from 47.2% to 62.4%. Standard CBSR rises from 58.4% to 73.4% while caption quality is preserved. VCAF supervises only the visual sub-treatment, and its past-token score is a recoverability heuristic rather than a parent-to-current causal effect. The results support targeted propagation blocking, not causal discovery. 

---
# AgentMerge: Topology-Agnostic Role Merging for Token-Efficient LLM-based Multi-Agent Systems 

**Authors**: Donghwa Kang, Mingyu Jun, Doohyun Kim, Hyeongboo Baek, Brent ByungHoon Kang  

**Link**: [PDF](https://arxiv.org/pdf/2612.22073)  

**Abstract**: Large language model (LLM)-based multi-agent systems (MAS) achieve high accuracy by assembling agents with diverse roles, much as humans collaborate. However, overly fine-grained roles cause agents to behave inefficiently, and token usage grows disproportionately relative to the resulting accuracy gains. Existing methods optimize a MAS by generating or removing nodes and edges, but they treat each role as an atomic unit and thus cannot consolidate multiple roles into one. We introduce role merging as a new paradigm for LLM-based MAS optimization, and propose AgentMerge, which merges multiple roles into a single composite role to reduce token usage while preserving the functionality of each agent. AgentMerge learns which roles to merge offline in a topology-agnostic manner, and at runtime further merges agent nodes with similar outputs without additional training, exploiting the given topology. Extensive experiments across six benchmarks with Deepseek-V3 as the backbone LLM show thatAgentMerge achieves higher average accuracy than stateof-the-art post-pruning methods while using 47.1%-56.1% fewer tokens. AgentMerge also remains effective across diverse MAS topologies without re-optimization. 

---
# When to Remember: Working-Set Scheduling for Agentic RL Rollouts 

**Authors**: Tianqi Xu, Yi Cao, Lu Lv, Wenjie Huang, Ye Bai, Xinyi Hu, Jun Dai, Jun Zhang, Lei Chen, Yue Li, Mingcheng Wan  

**Link**: [PDF](https://arxiv.org/pdf/2612.22039)  

**Abstract**: Agentic reinforcement learning (RL) requires efficient rollout generation across multi-turn model and tool interactions. Synchronous rollouts advance a fixed batch of trajectories whose mean context length generally grows as execution progresses. Early in a rollout, admitting more trajectories can sustain efficient decode batches while others execute tools. As contexts grow, the marginal benefit of additional decode concurrency falls, while rebuilding evicted state becomes more expensive. Hybrid LLMs further constrain state retention through two capacities: context-dependent KV cache and fixed-size recurrent state per trajectory. We introduce QwenKeep, a two-phase working-set scheduler that decides when to favor state reuse over additional concurrency and how much work to admit while preserving that reuse. It initially favors decode concurrency, then switches to cache-first admission when estimated prefill savings outweigh the decode cost of reduced concurrency. KV-cache and recurrent-state budgets jointly bound the protected working set, with reservations for subsequent context growth. We implement QwenKeep on SGLang and evaluate it on four benchmarks with the hybrid Qwen3.5-397B and full-attention Qwen3-235B models. On Qwen3.5-397B, QwenKeep achieves speedups of 1.76$\times$, 3.71$\times$, 2.02$\times$, and 1.08$\times$ over SGLang Model Gateway on Qwen-DeskWork-Bench, SWE-bench, Terminal-Bench, and $\tau^2$-bench, respectively. 

---
# Hierarchical Sim-GraphRAG for LLM-Assisted Conceptual Design of a Dual-Arm Space Robot Capturing Tumbling Targets 

**Authors**: Hyeon-Ho Yang, Keon-Ik Jang, Eun-Ho Jung, Jae-Hung Han  

**Link**: [PDF](https://arxiv.org/pdf/2612.22023)  

**Abstract**: Conceptual design of a free-flying dual-arm space robot for tumbling-target capture requires multibody dynamics (MBD) simulations across diverse mission conditions. High solver cost restricts the number of design of experiments (DOE) cases evaluated at the early design stage. Conventional surrogate models and key performance indicator (KPI) tables also reduce time-history data to summary metrics that omit contact sequences and joint saturation behaviors. This study presents a hierarchical Simulation-Graph Retrieval-Augmented Generation (Sim-GraphRAG) framework for large language model (LLM)-assisted conceptual design. The framework combines a three-layer nondimensional DOE of feasible arm geometries with a simulation property graph that connects KPIs and phase-partitioned contact histories through group summaries, paired comparison links, and contact-posture links. Comparative evaluations with two commercial LLMs assess Sim-GraphRAG against KPI-table querying, dense text retrieval, and a Gaussian-process surrogate on a multi-class MBD capture dataset. On recorded-case queries, Sim-GraphRAG achieves higher accuracy with fewer retrieved records and lower token usage than text retrieval, and resolves contact-sequence and failure-mode questions that cannot be answered from KPI tables. At unexplored design points, Sim-GraphRAG outperforms dense text retrieval with fewer input tokens, matches the capture-probability accuracy of the Gaussian-process surrogate, and estimates contact-history quantities outside the scope of KPI-based surrogates. In an iterative arm-sizing demonstration, newly simulated candidate designs are appended directly to the graph without surrogate refitting. 

---
# A World-modelling Account of Long-term Theory of Mind in Humans and Machines 

**Authors**: Zhengqi Wang, Hao Liu, Shanshan You, Jinghang Ai, Jiaxuan Zhao, Yixi Chen, Tianyi Cheng, Yujia Zhou, Liyuan Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.22006)  

**Abstract**: Social coordination depends on tracking what others learn about the world and about one another. How accumulated social experience supports accurate and efficient judgements about other minds remains unclear. Here we investigate long-term theory of mind in people and language models across evolving social interactions. Even at a fixed order of attribution, language models are less accurate when they must combine more perspectives, and competing information further disrupts their judgements. By formulating world modelling and mental-state inference as sequential state estimation, we derive a cognitively inspired mental world model that continually updates a structured memory of others' perspectives. Reusing the memory improves accuracy and token efficiency across representative open and proprietary language models, with accuracy gains extending to multi-party conversations, human-authored dialogue and multi-agent gameplay. With the same base model, accuracy rises from 69.4% to 98.6% while token use per question falls by 72%. In a human pilot, participants who spontaneously record each update and its audience, mirroring the model's memory structure, outperform their peers on higher-order questions. Given a completed record, participants who filter evidence one perspective at a time, following the model's procedure, likewise outperform their peers. These findings provide a computational basis for understanding and building social intelligence, linking what individuals learn about other minds to what they can achieve collectively. 

---
# dMRI-Agent: An LLM-Driven Intelligent Agent for Automating Computational Diffusion MRI Workflows 

**Authors**: Wei Zhang, Chengjin Li, Guanlin Huang, Yui Lo, Ye Wu, Li Yin, Yuqian Chen, Fan Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.22002)  

**Abstract**: Diffusion MRI (dMRI) is essential for characterizing white-matter connectivity and brain tissue microstructure, supporting a wide range of neuroscientific and clinical investigations. However, dMRI analysis involves complex computational workflows spanning data preprocessing, tissue modeling, connectivity analysis, and result interpretation, whose execution requires substantial domain expertise and coordination across heterogeneous software tools. Here, we introduce dMRI-Agent, a large language model (LLM)-driven intelligent agent system that automates dMRI processing and analysis through natural-language instructions. dMRI-Agent incorporates an expert-guided protocol design that integrates domain-specific knowledge and established analysis practices to guide and constrain agent decision-making. Further, dMRI-Agent adopts an adaptive Planner--Executor architecture that separates global workflow planning from stage-level execution, mitigating contextual burden and improving computational efficiency. Integrated into 3D Slicer, dMRI-Agent provides an accessible interface for user interaction, data management, and result visualization, leveraging an established neuroimaging platform and its broader user and developer ecosystem. Evaluations across heterogeneous datasets and benchmark dMRI workflows demonstrate that dMRI-Agent reproduces manually generated reference outputs while incurring substantially lower computational costs than representative general-purpose agents. Together, these findings establish the potential of intelligent agents to enable reliable, efficient, and extensible automation of complex dMRI analysis, lowering the barrier to conducting reproducible neuroimaging research. Code and usage instructions are available at this https URL. 

---
# Quantitative causal inference in terms of information flow through significance test 

**Authors**: Kewei Huang, X. San Liang  

**Link**: [PDF](https://arxiv.org/pdf/2612.21991)  

**Abstract**: Causality analysis based on information flow (IF) is incomplete without a faithful significance test, as an ideally nil IF in realistic problems is more often than not nonzero by computation, and hence would lead to spurious causal inference. Here, we establish a rigorous significance test for the estimation of subspace-wise IF. The main theorem supplies a large-sample variance formula for independent stationary Gaussian pairs; for IF estimators based on a single trajectory, a practical heteroskedasticityand-autocorrelation consistent extension is constructed for the theorem to apply. The theory has been validated in a variety of systems which are prone to spurious causal inference, and then applied to investigating squall line, one of the most destructive weather hazards which is still beyond the capabilities of weather forecasting systems. Our significance test unambiguously excludes a causal link from the ambient flow to squall line; in other words, this destructive weather system does not store its predictability in its ambient flow. This finding, which would be otherwise impossible to obtain without the significance test, is important in its implication that, in order to forecast squall line, a modeler should focus more on the subgrid process parameterization, rather than, as usual, the refining of the ambient flow simulation. 

---
# Possibilities and Challenges for Artificial Intelligence in Military Applications 

**Authors**: Peter Svenmarck, Linus Luotsinen, Mattias Nilsson, Johan Schubert  

**Link**: [PDF](https://arxiv.org/pdf/2612.21976)  

**Abstract**: Recent developments in artificial intelligence (AI) have resulted in a breakthrough for many classical AI-applications, such as computer vision, natural language processing, robotics, and data mining. Therefore, there are many efforts to exploit these developments for military applications, such as surveillance, reconnaissance, threat evaluation, underwater mine warfare, cyber security, intelligence analysis, command and control, and education and training. However, despite the possibilities for AI in military applications, there are many challenges to consider. For instance, 1) high risks means that military AI-systems need to be transparent to gain decision maker trust and to facilitate risk analysis; this is a challenge since many AI-techniques are black boxes that lack sufficient transparency, 2) military AI-systems need to be robust and reliable; this is a challenge since it has been shown that AI-techniques may be vulnerable to imperceptible manipulations of input data even without any knowledge about the AI-technique that is used, and 3) many AI-techniques are based on machine learning that requires large amounts of training data; this is challenge since there is often a lack of sufficient data in military applications. This paper present results from ongoing projects to identity possibilities for AI in military applications, as well as how to address these challenges. 

---
# A Hybrid Approach for Mining Causal Dependencies within the ATTICA Cohort Study 

**Authors**: Faten Miqdat, Maciej Skorski, Martin Theobald  

**Link**: [PDF](https://arxiv.org/pdf/2612.21967)  

**Abstract**: Cardiovascular diseases (CVDs) remain among the leading causes of morbidity and mortality worldwide, despite decades of research on clinical and lifestyle-related risk factors. Traditional predictive models, such as logistic regression and modern machine-learning approaches, are effective in identifying individuals at high risk, but they primarily answer the associational question, {\em ``Who is at risk?''}, rather than the interventional question, {\em ``What should be changed to reduce risk?''}. Cardiovascular risk assessment commonly includes non-modifiable background characteristics such as age, sex, and family history, which are useful for risk stratification but are not themselves actionable intervention targets. Investigating these aspects within large clinical cohorts for the semi-automated discovery of causal relationships thus calls for combining Causal Artificial Intelligence (Causal AI) with expert domain knowledge. 

---
# Importance is not influence: separating what matters from what is favourable in explainable AI 

**Authors**: Kary Främling  

**Link**: [PDF](https://arxiv.org/pdf/2612.21883)  

**Abstract**: Explainable AI (XAI) methods are increasingly required for ensuring that AI systems are considered trustworthy. Yet the dominant XAI paradigm -additive feature attribution (AFA) - conflates two distinct notions: how much a feature matters in a given context, and whether its current value is favourable or unfavourable. SHAP, the leading AFA method, assigns near-zero attributions to critically important features whenever their values are close to the implicit reference against which SHAP measures them. This happens frequently, as shown on credit-scoring and house-price benchmarks. Contextual Importance and Utility (CIU), a framework grounded in Multi-Attribute Utility Theory, keeps importance and utility apart as bounded, interpretable quantities. SHAP values are influence values, from which neither can be recovered. From a single definition, CIU addresses five central explanation questions identified in human-centred XAI research: why, why not, what if, how to and why A rather than B. 

---
# Beyond Concatenation: Cross-Modal Attention with Gated Fusion and Transformer Encoders for Urdu Multimodal Hate Speech Detection 

**Authors**: Saqib Hussain Bangash, Tila Muhammad, Muhammad Haris Imran, Javaria Fatima, Muhammad Atif Saeed  

**Link**: [PDF](https://arxiv.org/pdf/2612.21877)  

**Abstract**: Hate speech in low resource languages often hides inside memes, where a short text and an image only turn abusive together. Saddozai et al. built a detector for Urdu tweets on MMHS11K using BiLSTMs for the tweet and image text and EfficientNetB1 for the image, joined by concatenation, and reported 81.5% accuracy for Urdu and 75.3% for English. We study that system along three lines. First, we replace concatenation with cross-modal attention and gated fusion, which weights the three sources for each sample and switches off the image text source when it is missing, as it is in 72.7% of the data. Second, following the authors' future work, we replace the encoders with XLM-RoBERTa for both text sources and a Vision Transformer for the image. Third, we compare early, intermediate, and late fusion on the same encoders, split, and seeds. On the original encoders, our fusion and concatenation are tied within noise over three seeds (80.20% and 80.32%). With Transformer encoders, early fusion reaches 87.73% +/- 0.44, intermediate fusion drops to 81.86% +/- 3.84, and late fusion reaches 87.95% averaged over three training seeds, 6.45 points above the baseline paper. The same late fusion system on the English translation columns reaches 87.30% +/- 0.39, 12.00 points above the baseline English result. The gains come mainly from the encoders and decision level fusion, not from the early fusion rule alone. We report all comparisons, including significance tests and the negative intermediate fusion result. 

---
# Learning What to Remember: Generative Memory Alignment via Downstream Verifiable Rewards 

**Authors**: Mengyu Xiang, Xingchen Liu, Kehan Chen, Jian Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.21862)  

**Abstract**: As large language models increasingly tackle complex inference tasks in personalized services, generative memory has become central to modeling user preferences and behavioral patterns. However, maximizing the utility of generated memory content for downstream tasks remains a key challenge. Existing heuristic methods neglect downstream contributions, while methods that introduce downstream feedback suffer from coarse credit assignment, hindering attribution of gains to specific memory content and limiting cross-task transfer. To address these issues, we propose a generative memory alignment method that uses verifiable downstream rewards to learn what should be remembered through adaptive dimensional structures and fine-grained attribution. First, memory is organized into a structured representation, where dimensions are dynamically selected and expanded from a candidate pool to diversify sampling and enable dimension-wise evaluation and optimization. Second, a fine-grained reward attribution mechanism is introduced to derive training supervision for memory optimization from a verifiable downstream task reward, an auxiliary dimension setting reward, and content-level credit assignment signals. Across multi-domain public datasets and evaluation types, our method achieves state-of-the-art results on the majority of downstream scenarios and remains competitive on the rest. In an unseen large-scale industrial copywriting scenario, the method further improves online effectiveness by 3.3%, demonstrating strong generalization and transferability. 

---
# Retrieve, Read, or Reason? Dynamic Action Trajectory Optimization for Multimodal Document Understanding 

**Authors**: Jiajun Pan, Qi Zhu, Xiaoling Gu, Jinpeng Chen, Haobo Wang, Binhui Yao, Huan Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.21852)  

**Abstract**: Multimodal Document Understanding (MDU) requires grounding answers in documents spanning hundreds of pages with dense text and complex layouts. Current approaches, ranging from one-shot retrieval to iterative RAG, struggle to navigate this massive information space, often falling into a Paradox of Path Length: extending cross-modal reasoning chains to bridge semantic gaps leads to information dispersion and the propagation of local retrieval failures. To address this, we propose ATOM, a training-free framework for inference-time trajectory planning that reformulates MDU as an action trajectory optimization problem. To tackle information dispersion, ATOM introduces three Memory-Centric Atomic Actions (Retrieve, Read, Reason) that crystallize scattered evidence into a persistent unified memory. To mitigate propagated misguidance, we design a Visual-Semantic Lookahead Planner (VSLP). By simulating future steps in a latent belief space, VSLP evaluates intermediate actions via a hybrid value function, allowing the agent to prioritize promising trajectories and reduce further investment in low-value continuations. Extensive experiments on four benchmarks show that ATOM attains the best average accuracy under both tested backbones. Notably, average gains across the tested backbones (+3.81% on GLM and +3.62% on Qwen) indicate broad effectiveness across these backbones. The code is available at this https URL. 

---
# TRACS: Combining LLM-Generated Plan Trajectories with Classical Search for Numeric Planning 

**Authors**: Chen Xu, Wenle Jiang, Hankz Hankui Zhuo  

**Link**: [PDF](https://arxiv.org/pdf/2612.21833)  

**Abstract**: Numeric planning requires long-horizon reasoning under logical and numerical constraints. Advances in model architecture and increases in model scale have strengthened the planning capabilities of frontier large language models (LLMs), but a single inapplicable action can invalidate an entire generated plan. We introduce TRACS, a solver-centered hybrid that exploits LLM planning capability without requiring the model to solve each problem independently. Stagnation signals trigger occasional requests for LLM continuations from selected states. Symbolic replay retains valid prefixes for integration into native eager or lazy search. Symbolic validation preserves plan validity, while bounded intervention preserves the backbone's conditional completeness. We instantiate TRACS with a 9B proposer trained on solver-verified residual continuations using supervised fine-tuning followed by policy optimization, rewarding executable progress and penalizing state revisits. Across Depots-Num and ZenoTravel-Num, the lazy-search variant of TRACS achieves full coverage and substantially improves solution quality over native planners under the reported deployments. 

---
# From Retrieval to Prompt Construction: Diagnosing Information Loss in Single-Pass Bug Fixing 

**Authors**: Asma Ben Ali, Romain Robbes, Thomas Degueule  

**Link**: [PDF](https://arxiv.org/pdf/2612.21797)  

**Abstract**: Repository-level bug fixing aims to generate a correct patch within the context of a specified repository. Unlike existing agentic systems that issue tens of LLM calls per instance, single-pass bug fixing retrieves code context once, invokes the model once, and emits one patch, which can be much cheaper. Effective single-pass approaches need the right context: we present a diagnostic study of retrieval design for single-pass LLM-based bug fixing. We use this diagnostic to evaluate a single-pass approach that leverages static analysis and ranking to retrieve code entities. Finally, we evaluate our single-pass approach on SWE-bench Verified, with promising early results. 

---
# Mining Sparse Intent Prototypes from Desktop Activity for Proactive Agent Intervention 

**Authors**: Tingyu Cao, Yuanbo Tang, Yan Tang, Keer Hu, Huaze Tang, Yang Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.21785)  

**Abstract**: Most LLM agents remain reactive: they act only after an explicit instruction. A proactive agent must instead decide, before the user asks, both when to intervene (When-to-Assist) and what help to provide (What-to-Assist), and a mistimed intervention is itself disruptive. Existing methods reason directly from screen text, application histories, or retrieved episodes, and lack a situational representation that serves prediction and auditing at once. We introduce Simplex Info-Max Prototype Learning (SIMPL), a dictionary learner that represents desktop context as a normalized mixture over a few nameable intent prototypes: recurring situations organized around a goal that persists over a short activity history. Prototype structure and names are learnable from unlabeled activity; given a labeled training fold, we attach per-prototype help rates and intent distributions, and may shape the dictionary with an optional When-label term. On ProAgentBench, the default lambda_cal=0.3 configuration injects high-weight prototypes and an activity-calibrated help score into a single LLM call, raising When accuracy from 67.3% to 88.4%, ahead of six protocol-matched memory baselines. What-to-Assist relies mainly on the current context and still trails instance memories. Explicit prototypes therefore improve the When decision and make its base prior decomposable card by card. 

---
# RSI-Drift: Do Recursively Self-Improving Agents Evolve in the Right Direction When the World Changes? 

**Authors**: Xianyang Liu, Shangding Gu  

**Link**: [PDF](https://arxiv.org/pdf/2612.21771)  

**Abstract**: Agents based on large language models (LLMs) have achieved strong results on long-horizon tasks, and recursive self-improvement goes further: agents refine not only their skills and experience but also the very mechanism that produces these improvements. Existing benchmarks, however, evaluate this ability in fixed environments, leaving a key question open: when the environment changes silently, does recursive self-improvement still move the agent in the right direction? We propose RSI-Drift, a unified framework and benchmark of 165 multi-round tasks across e-commerce, software deployment, and ML pipelines, in which an agent operates a simulated Web platform through its HTTP-style API while maintaining its own skills, notes, and improvement procedure. Every change is adapted from the real change history or documented API behavior of platforms such as Saleor, GitHub, and MLflow and verified to be solvable and discoverable. Running the same agent from a shared checkpoint in a world with the change and in one without it isolates the effect of the change, and a modular design lets environments, changes, and self-improvement strategies be extended independently. Experiments with eight proprietary and open-weight models show that agents are reliable while the environment holds still, but after a silent change, accuracy on the same work falls from 91-100% to 41-60% for proprietary models. The drop stems from not noticing the change rather than from inability: agents keep running their old skills and report more than 83% of their wrong results as done. Letting agents rewrite their own improvement procedure helps only some models, and none regains its accuracy in the unchanged environment. Code, dataset, and tutorial are available at: this https URL 

---
# Pull-Push Vector Quantization: Learning Every Code without Auxiliary Losses 

**Authors**: Joowon Kim, Jung Hyun Lee, Joonsuk Park, Eunho Yang, Jeonghoon Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.21769)  

**Abstract**: Autoregressive (AR) image generators represent images as sequences of discrete tokens produced by a vector-quantized (VQ) tokenizer. Its nearest-code assignment passes no gradient to the codebook, so training requires auxiliary codebook and commitment losses that pull codes and encoder features toward each other. However, these losses minimize a distance in the encoder space, not the reconstruction loss. We find that the codebook loss gradient is poorly aligned with its reconstruction gradient, while the commitment loss gradient opposes it for most encoder features. We propose Pull-Push Vector Quantization (PPVQ), which passes the reconstruction gradient to every code through a Gaussian kernel on its distance to the encoder feature. The gradient pulls a code toward the encoder feature when selecting that code would lower the loss and pushes it away otherwise. This pull-push gradient replaces the auxiliary losses, so PPVQ trains the whole tokenizer with the reconstruction loss alone and keeps every code in use. On ImageNet $256\times256$, replacing only the quantizer of FVQ and IBQ with PPVQ lowers rFID at every codebook size we test, and class-conditional AR models trained on PPVQ tokens reach lower gFID. When the tokenizer and the generator are trained jointly with GEAR, PPVQ lowers gFID by 18-30% relative to IBQ. Overall, PPVQ offers a way to train VQ tokenizers in which the reconstruction loss is the only training signal for every code. 

---
# Bridging Generation and Ranking in Graph-Edit Retrosynthesis 

**Authors**: Shuyang Jiao, Xiaoyu Xing, Chengcheng Xu, Wenzhuo Song, Xueyan Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.21760)  

**Abstract**: Single-step retrosynthesis predicts the reactants of a target product, and these predictions guide the expansion of candidate routes in computer-aided synthesis planning. Under limited search budgets, higher-ranked predictions are typically explored earlier, making top-1 accuracy particularly relevant. Graph-edit models, an important class of retrosynthesis methods, may generate the ground-truth reactants within the beam without ranking them first, revealing a generation-ranking gap. On USPTO-50K, a reproduced Graph2Edits baseline places the ground-truth reactants within its top-10 candidates for 90.4% of reactions, but ranks them first for only 55.1%. To investigate this gap, we examine three aspects of candidate ranking: trajectory scoring, prediction stability, and the mismatch between stepwise training and beam-level decoding. Based on these analyses, we propose FoRD, a ranking-aware training-and-decoding framework for graph-edit retrosynthesis. FoRD combines length-normalized decoding with a two-view training objective built on label-smoothed supervision and Focused R-Drop. Length normalization mitigates trajectory-length bias, while label smoothing regularizes per-step action prediction. Focused R-Drop focuses cross-view consistency on high-probability actions and the ground-truth edit, reinforces the ground-truth action, applies a local margin against its strongest alternative, and aligns gold-path scores across stochastic views. Experiments on USPTO-50K demonstrate top-1 improvements across multiple retrosynthesis backbones and competitive performance in both reaction-class-unknown and reaction-class-known settings, without relying on external chemical knowledge. 

---
# TFM as Policy: Learning to Act in Context with Tabular Foundation Models 

**Authors**: Xiao-Wen Yang, Jin Ye, Miao Zhou, Bei-Ning Ruan, Peng-Yu Hua, Ya-Jie Li, Bo-Wen Shi, Yu-Feng Li, Lan-Zhe Guo  

**Link**: [PDF](https://arxiv.org/pdf/2612.21758)  

**Abstract**: Large language models used as policies (LLM-as-policy) enable reasoning and planning, but invoking autoregressive inference for every local action incurs substantial overhead. The promise of System 1+System 2 collaboration has attracted interest in fast System 1 models, yet existing approaches, such as JEV, rely primarily on LLMs. We introduce TFM-as-Policy, a fundamentally different paradigm in which frozen tabular foundation models (TFMs) acquire System 1 policies through in-context learning. Behavioral demonstrations form tabular context for action selection, with outcome conditioning where applicable. New interaction experience updates this context without gradient-based optimization. For complex tasks, an LLM serves as System 2, handling high-level decisions while the TFM executes local actions. We evaluate policy acquisition and context adaptation with TabPFN-3.5 and TabICLv2 on Atari and Meta-World. Context adaptation improves aggregate success for both models on their respective Meta-World tasks with imperfect demonstration-only performance. On Atari, both models improve in some games and regress in others. These results show task-dependent benefits from online adaptation. We evaluate dual-system collaboration on Pokémon, DoorKey, Catan, and Slay the Spire 2. Collaboration reduces LLM calls and input tokens on the first three tasks, preserving the observed LLM-only success rate on DoorKey and Catan while lowering the Pokémon win rate from 9/10 to 8/10. In Slay the Spire 2, collaboration raises the mean floor reached from 9.8 with PFN-only to 15.9 and reduces token use and active execution time by 74.8% and 76.1% relative to Codex-only, but its Act 1 clear rate remains 10%, compared with 100% for Codex-only. Together, the experiments demonstrate policy acquisition with frozen TFMs and identify the benefits and limitations of context adaptation and dual-system execution. 

---
# VIC-HTN: Verifiable Intent Compilation with LLMs as Untrusted Parsers 

**Authors**: Hong Kang, Eric Wang, Oguzhan Baser, Nico Vergauwen, Sam Kazemian, Elahe Sadeghi, Weixu Zhang, Yankai Chen, Xiuying Chen, Xue Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.21640)  

**Abstract**: Large language model (LLM) agents increasingly turn natural-language requests into real-world actions, where a single hallucinated field can cause irreversible loss. We study this problem in decentralized finance (DeFi), a high-stakes domain where every transaction can be replayed deterministically. We introduce VIC-HTN (Verifiable Intent Compilation via Hierarchical Task Networks), a neuro-symbolic compiler that restricts the LLM to an untrusted parser emitting only a typed intent. A deterministic envelope then completes missing fields, plans hierarchically, and grounds execution-critical parameters from a trusted registry and pinned chain state. It checks constraints and abstains on ambiguous or infeasible requests. We also introduce RIVET, a benchmark of 4,300 episodes grounded in real, replay-verified transactions, including 300 mined multi-step composites. Across nine parsers spanning 4B-effective to 284B parameters, VIC-HTN improves transaction-argument correctness by 9.6-35.1 percentage points over each model's strongest LLM-only baseline. Deterministic completion fills in or asks for unstated values, and its effect alone outweighs the 12.3-point accuracy spread across model sizes. In paired-world tests with constructed infeasible states, VIC-HTN executes 0 of 396 infeasible requests and refuses none of the 396 feasible controls at planning. 

---
# RSI-ICD: Recursive Self-Improvement of Multi-Agent Workflows for Clinical Coding 

**Authors**: Aonan Su, Zhonghui Xie, Lizhang Yu, Lifen Chen, Liping Ding, Shixing Liang, Yuanpeng Wu, Shuning Liu, Chong Xue, Wenjian Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.21618)  

**Abstract**: Background and Objectives. Clinical coding workflows can repeatedly omit procedures or lose diagnostic evidence. RSI-ICD traces these errors and automatically revises the multi-agent program that assigns International Classification of Diseases (ICD) codes. Methods. A review agent checks disputed codes against the clinical record and ICD catalog. A teacher revises prompts and program logic. A verifier compares each frozen revision with its parent on the same records and logs when to reuse an edit. Model weights remain fixed. We evaluated RSI-ICD on MIMIC-IV ICD-9 and ICD-10 cohorts and Chinese inpatient records. We tested input compaction and transfer across models and departments. Results. On 200 test records per MIMIC-IV cohort, RSI-ICD increased the mean of diagnosis and procedure micro-F1 over the initial workflow by 6.53 percentage points for ICD-9 and 9.90 points for ICD-10. Three independent ICD-10 optimization runs each improved mean F1 on the same test cohort. The selected ICD-10 program processed diagnosis and procedure evidence separately. With matched version selection and output recovery, its mean F1 was 1.55 points higher than that of the prompt-only workflow (95% CI -0.55 to 3.76). In 20 of 24 cases sampled by coding outcome, the workflows first diverged during evidence extraction or handling. Execution traces supported 21 of the 24 explanations. Conclusions. RSI-ICD improved diagnosis and procedure coding over the initial workflow in both ICD systems. Its revision history links recurring coding errors to program changes and their measured effects on subsequent executions. 

---
# Beyond Teacher Preference: Adapting On-Policy Distillation to Student Capability 

**Authors**: Ling Dai, Le Chen, Tianyi Zhao, Qingpeng Du, Lei Sun, Chao Feng  

**Link**: [PDF](https://arxiv.org/pdf/2612.21617)  

**Abstract**: On-policy distillation (OPD) trains a student on its own trajectories using dense, token-level supervision from the teacher. However, the teacher's next-token preferences are not always reliable learning targets, as top-ranked teacher tokens sometimes lead toward incorrect final answers. To investigate this problem, we conduct an empirical analysis of vanilla OPD and show that lower-ranked teacher tokens sometimes yield higher performance, particularly at prefixes with high student entropy and low KL divergence between student and teacher. To address this, we propose SCOUT-OPD, which performs OPD using student continuation outcomes for uncertainty-aware target correction. At selected prefixes, we tilt the teacher's target distribution toward tokens with higher estimated continuation success rates. We evaluate SCOUT-OPD across six mathematical reasoning benchmarks using a Qwen3-8B teacher. Our method achieves absolute gains of 2.95%, 4.20%, and 4.66% in macro Pass@8 over vanilla OPD across the 0.6B, 1.7B, and 4B Qwen3 students, respectively. Beyond text-based reasoning, SCOUT-OPD also improves accuracy over vanilla OPD on visual reasoning benchmarks, including MathVista, MathVerse, and DynaMath. Moreover, our method achieves high efficiency by correcting only ~0.004% of tokens, reducing training cost by 2.0-7.6x compared with three outcome-corrected OPD baselines. These results demonstrate that SCOUT-OPD enables effective and computationally efficient on-policy distillation. 

---
# Beyond Marginal Calibration in Gaussian Inverse Problems for Slice-Wise Reconstruction 

**Authors**: Rohan Sharma, Arjun Mehta, Dev Kapoor, Rahul Patel, Karan Shah, Darshan Joshi  

**Link**: [PDF](https://arxiv.org/pdf/2612.21616)  

**Abstract**: Slice-wise generative reconstruction can produce plausible individual images while misrepresenting uncertainty in measurements computed across slices. This study isolates the effect of cross-slice covariance using a linear Gaussian inverse problem with an analytically available posterior. Five covariance constructions share the exact posterior mean and marginal variances: independent residuals, fixed autoregressive correlation, prior autoregressive correlation, a shared residual, and the exact conditional covariance. Six acquisition and prior configurations are evaluated with 6,000 synthetic realizations each. Under prior correlation 0.9 and sampling every fourth slice, nominal 90% intervals for the axial mean cover 56.20% of targets with independent residuals and 96.33% with fixed correlation 0.8; coverage for adjacent differences is 99.46\% and 80.63\%, respectively. The exact covariance gives 89.80% and 90.02%. Empirical coverage agrees with the analytic Gaussian prediction within 1.52 percentage points across the complete design. These results distinguish marginal calibration, inter-slice smoothness and uncertainty in derived measurements. The benchmark is a controlled statistical model, not an evaluation of a trained diffusion network or patient images. 

---
# Low-Rank Recurrent Spiking Encoder for Implantable Speech Brain-Computer Interfaces 

**Authors**: Eunyeong Ko, Ha-Na Jo, Seung-Han Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.21597)  

**Abstract**: Fully implantable speech brain-computer interfaces require a neural encoder that runs within a tight power budget, while the most accurate intracortical speech decoders rely on dense recurrent networks. This study proposes a spiking neural network encoder for implantable speech decoding that combines a low-rank input layer with recurrent spiking connections. In a spiking encoder with the standard patched input, almost all of the energy comes from the dense input projection rather than from the spiking computation. The low-rank input layer reduces the encoder energy eightfold, and the recurrent spiking connections supply the temporal context that a feedforward layer lacks and stabilize training across seeds. On the Brain-to-Text '25 baseline pipeline with language model rescoring, the proposed encoder reaches a word error rate of 10.11% at 23 times less energy than the baseline recurrent encoder. With 3-bit weights, the precision of low-power synaptic storage, it degrades about three times less than a recurrent encoder of comparable energy, in both phoneme and word error rate, and becomes the more accurate of the two. The difference arises mainly in the layers after the shared down-projection, where the spiking encoder propagates binary spikes rather than a continuous hidden state. Spiking encoders therefore become attractive once the weight precision of an implant is taken into account, rather than the operation count alone. 

---
# Few-Shot Cross-Subject Intracortical Speech Decoding Using the Shared Response Model 

**Authors**: Ji-Hoon Heo, Jun-Young Kim, Seo-Hyun Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.21595)  

**Abstract**: Recent advances in invasive speech brain-computer interfaces (BCIs) have demonstrated promising speech decoding performance. However, most existing approaches remain subject-dependent, requiring substantial amounts of neural data from each new user. In this study, we propose a shared response model (SRM)-based few-shot cross-subject adaptation framework that extracts shared neural representations from attempted and inner speech without requiring precise temporal correspondence across subjects. Using intracortical recordings from four participants performing attempted and inner speech tasks involving the same seven words, we construct a shared latent space from three source subjects and align neural responses from a held-out subject using limited target calibration data. A subject-specific decoder is then trained on the aligned neural features under a leave-one-subject-out evaluation setting. Experimental results show that SRM achieved the highest mean accuracy of 41.05% with target-only calibration, compared with 39.46% for the second-best method, principal component analysis (PCA). When source data were incorporated, SRM achieved the highest mean accuracy of 42.51%, compared with 35.60% for the second-best method, PCA followed by hyperalignment. These findings suggest that SRM-based alignment may improve word decoding performance with limited target calibration data, although the benefits of incorporating source-subject data remain modest and require further validation. 

---
# Toward Robust EEG-Based Speech Detection Using Vowel-Specific Temporal and Spectral Features 

**Authors**: Seung-Han Kim, Seo-Hyun Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.21590)  

**Abstract**: Conventional automatic speech recognition systems suffer substantial performance degradation in noisy environments or under impaired speech conditions and are inapplicable to individuals unable to vocalize. Electroencephalogram (EEG)-based speech decoding offers a promising alternative; however, in phoneme-level tasks, difficulty in localizing phoneme onset and variability in phoneme duration destabilize signal alignment, making time-axis-sensitive representations vulnerable. We compared temporal-domain EEG representations with spectral representations based on mel-frequency cepstral coefficients for detecting the presence of vowels during whispered speech tasks and assessed their stability under practical low-channel settings with limited spatial information. Spectral-domain features generally outperformed temporal-domain features for most vowels and maintained stable vowel detection performance as the number of EEG channels decreased. These findings suggest that spectral representations are practical for EEG-based vowel detection and support their potential for robust and accessible neural communication for individuals who have lost, or are progressively losing, the ability to speak. 

---
# AstraForge: Continual Learning Capability Evolution by Efficient Weight Space Programming 

**Authors**: Ningning Jiang, Jifeng Hu, Hechang Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.21586)  

**Abstract**: Weight-space programming enables large language models (LLMs) to write the weights of neural control policies directly from task specifications. However, one-shot synthesis leaves open how to refine a shared policy from experience, as weight edits that improve one task can impair performance on others. To address this challenge, we propose AstraForge, a gradient-free framework that combines Specification-Driven Weight Construction with Behavior-Guided Iterative Weight Repair. Specifically, the LLM first constructs a compact shared policy from task descriptions and environment code without observing any rollouts. Then in each repair round, it examines one episode per task and tests how candidate weight edits change the policy's outputs on recorded observations. We retain an edit only if it raises the mean score across tasks on a fixed set of initial conditions. Finally, the policy acts without the LLM. In the experiments, our method raises the mean capped human-normalized score from 12.08% to 54.22% on held-out resets on Atari10. While the strongest baseline achieves 17.01% with the same settings. Across ten robotic manipulation tasks in Continual World (CW10), our method achieves 94.13% mean success with a single action head and no task identifiers. 

---
# Semantic Representations Across Imagery Conditions in EEG Decoding 

**Authors**: Eunyeong Ko, Ha-Na Jo, Jung-Sun Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.21583)  

**Abstract**: Semantic decoding from electroencephalogram often assumes a fixed internal expression for each target, although the same communicative intent arises under different imagery conditions. We propose a multi-imagery paradigm in which identical semantic targets are expressed through word, sentence, and visual imagery alongside a rest state in 20 healthy participants. Signal analysis shows spectral and spatial variability specific to each participant and a weak positive correspondence of semantic target contrasts across imagery conditions. The imagery condition explains more signal variance than the semantic target. We further propose a decoder that combines fixed filter banks with a dual dilated block and evaluate cross-imagery decoding, in which the test imagery condition is unseen during training. After Holm correction, the proposed decoder exceeds chance level in all six directed imagery pairs, and seven baseline architectures also exceed chance level in most directions. Cross-imagery accuracy remains below the accuracy within the same imagery condition, which indicates partial transfer. In multi-imagery decoding, which pools all imagery conditions, the proposed decoder achieves the highest accuracy among the compared models. These findings suggest that information related to semantic targets partly carries over to imagery conditions unseen during training. 

---
# Build on Recall: Query-reusable Just-in-Time Construction for On-Device Agent Memory 

**Authors**: Kuai Yu, Shengwen Liang  

**Link**: [PDF](https://arxiv.org/pdf/2612.21580)  

**Abstract**: Agent memory is a key component of modern agentic systems. Existing agent memory typically involves three parts: memory construction, retrieval, and answer generation. Among them, memory construction often relies on multiple LLM calls to organize memory histories, introducing substantial time and token overhead. While this design can leverage powerful serving models to maintain high-quality long-term memories, it becomes costly when deployed on-device. On edge devices, token computation directly translates into repeated forward passes on local accelerators such as NPUs, increasing energy consumption and occupying limited system resources.
To address these issues, we propose a just-in-time construction framework for agent memory. Instead of eagerly constructing memories when they are written into the memory store, we store raw memory regions with zero LLM cost to preserve the original information. Memory construction is performed on demand only after the query triggers memory regions, and the constructed long-term memory is retained for future reuse. This design exploits the locality and reusability of memory access. In addition, we introduce a prefix-aligned construction-answering pipeline that decouples answering and memory construction, and moves construction out of the end-to-end critical path. By organizing the contexts of the two LLM calls with a shared prefix, the construction task can reuse the KV cache generated during answering, substantially reducing its prefill computation cost and user-visible latency. Experiments across six datasets from three long-term memory benchmarks demonstrate that our approach generalizes across diverse workloads and scales, substantially reducing construction cost and response latency while maintaining strong answer accuracy. 

---
# From Non-Reasoning to Reasoning: Task-Aware Self-Replay for Continual Learning of LLMs 

**Authors**: Gang Li, Yuwen Tan, Ming Lin, Boqing Gong, Tianbao Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.21572)  

**Abstract**: Recent advances in large language models (LLMs) capable of structured, deliberative reasoning mark a pivotal step toward human-level intelligence. Yet, fine-tuning LLMs to cultivate reasoning induces significant distributional shifts, causing catastrophic forgetting of previously acquired capabilities, particularly on non-reasoning tasks such as instruction following and safety alignment. Although catastrophic forgetting has been widely studied in continual learning (CL), existing CL methods transfer poorly to LLMs due to two challenges: (i) LLMs operate over enormous language-generation spaces, and (ii) they are evaluated across diverse tasks with heterogeneous criteria. Consequently, standard memory replay, which revisits a single reference output per input, fails to preserve rich behavioral distributions. To address this challenge, we propose Task-Aware Self-Replay (TASR), a principled CL framework in which the original model generates diverse replay responses conditioned on prior task inputs, approximating the full behavioral distribution rather than collapsing it to a single target. Our theoretical analysis shows that performance degradation on any prior task, measured by any bounded reward function, is upper-bounded by the KL divergence between the original and updated model distributions conditioned on that task's inputs. Motivated by this result, we formulate fine-tuning as a constrained optimization problem, where reasoning objectives drive adaptation and per-task KL constraints preserve prior capabilities. Empirically, across eight baselines, TASR achieves a substantially better adaptation-retention tradeoff, improving reasoning performance while preserving instruction following, safety, and other pretrain-aligned behaviors. 

---
# Recovering Intention from Distorted Speech in Patients Using EEG 

**Authors**: Ha-Na Jo, Eunyeong Ko, Jung-Sun Lee, Seong-Whan Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.21568)  

**Abstract**: Speech-production variability in patients with speech impairments can cause the produced utterance to deviate from the speaker's intended message. For electroencephalogram (EEG)-based intention decoding, such variability may introduce articulation-dependent patterns into learned representations, leading to inconsistent performance between correctly articulated and misarticulated speech. To address this problem, we recorded EEG data from speech-impaired patients during a speech task containing both articulation conditions and developed a learning framework that combines multitask learning, dual attention, and distribution alignment to reduce articulation-related bias. The proposed method reduced the correct--misarticulated performance gap from 7.05 to 1.99 percentage points while maintaining competitive overall decoding performance. Frequency-specific analysis further showed significant reductions in articulation-related spectral bias across frequency bands. These findings suggest that reducing articulation-dependent variability can stabilize EEG-based intention decoding when speech production does not reliably reflect the intended message, providing preliminary evidence toward more reliable assistive communication. 

---
# ConServe: Decoupled Prefill-Decode Power Management as Load-Adaptive Orchestrator for High Throughput LLM Serving 

**Authors**: Zhuopeng Wang, Minxian Xu, Yan Wang, Zhengkun Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.21567)  

**Abstract**: Prefill--decode (PD) disaggregation has emerged as the dominant architecture for large language model (LLM) serving, separating the compute-bound prefill and memory-bound decode phases onto dedicated GPU instances. However, our profiling reveals an overlooked inefficiency: the decode instance remains stalled on memory bandwidth for most of its execution yet continues to draw near-peak power. Because decode is memory-bound, raising power or frequency yields negligible latency improvement. We present ConServe, a cross-instance power orchestration framework that reclaims this wasted energy while preserving service-level objectives (SLOs) under high load. ConServe keeps the prefill instance at peak power for low time-to-first-token, while dynamically adjusting the decode instance's power based on the composition of in-flight requests. It employs conformal prediction to produce distribution-free decode-length intervals that provably bound SLO-violation rates, uses model-predictive control to set power limits when in-flight batches consist primarily of long requests, and applies laxity-aware scheduling to shield tight-deadline requests from queueing delays. Experiments on heterogeneous testbeds serving Llama-3-8B demonstrate 22\% system energy reduction and 27\% SLO improvement over state-of-the-art baselines. 

---
# Buffer of Program: Reusing Executable Examples for LLM Reasoning 

**Authors**: Hao Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.21565)  

**Abstract**: Program-based reasoning delegates computation to an interpreter, but a language model must still construct an appropriate solution procedure. Buffer of Program (BoP) reuses executable examples through a persistent memory. It retrieves a related question and program, generates and executes a candidate for the current query, and uses task-dependent feedback to decide whether to store it. On six reasoning benchmarks with Qwen2.5-7B-Instruct, BoP improves over the strongest evaluated comparator by 1.9 to 49.6 percentage points on complete system configurations whose admission can use answer feedback (Section III-C). Accuracy rises from 41.2% to 90.8% on Game of 24 and from 71.0% to 75.5% on GSM-hard. Ablations on selected tasks show substantial drops when the buffer or validation is removed. Runtime measurements identify validation as a major cost. These results support executable examples as a representation for reasoning memory when feedback is available. 

---
# Enhancing Zero-Shot Intention Decoding by Focusing on the Speech Planning Phase 

**Authors**: Ha-Na Jo, Eunyeong Ko, Jung-Sun Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.21563)  

**Abstract**: Zero-shot intention decoding is important for speech brain-computer interfaces (BCIs), where neural activity at inference may differ from controlled conditions used for model training. This challenge becomes pronounced in noisy speech, where target-related planning activity coexists with concurrent articulation and other interfering processes. We investigate whether focusing on speech-planning-related activity provides a more transferable representation for zero-shot decoding. We jointly train electroencephalogram (EEG) decoders using overt and imagined speech to emphasize shared planning-related activity, then restrict training and inference to an early post-cue interval of 0.1--0.5 s. Experiments with five EEG decoding architectures show that joint imagined--overt training consistently improves zero-shot decoding over imagined-only training, while planning-phase-focused learning achieves further gains across all models. Temporal ablation shows that performance peaks in the early planning window and decreases in later windows. These results suggest that focusing on the speech planning phase supports robust zero-shot intention decoding under noisy speech conditions. 

---
# SAEVoting: Auditable Feature-Level Cross-Lingual Safety Alignment via Sparse Autoencoders 

**Authors**: Han Zheng, Jiaqi Weng, Xuekun Zhang, Jialing Tao, Yitong Yang, Hui Xue, Zhixuan Chu  

**Link**: [PDF](https://arxiv.org/pdf/2612.21562)  

**Abstract**: Safety alignment of large language models remains inconsistent across languages: while attack success rates in English stay near zero, the same models can exceed 50% ASR in low-resource languages such as Swahili. Prior approaches mitigate this gap through output-level objectives or multilingual collinearity of hidden states, while recent work studies sparse weight editing and shared safety neurons. We introduce SAEVoting, which makes multilingual safety alignment auditable at the feature level. Built on Sparse Autoencoders (SAEs), SAEVoting decomposes hidden states into interpretable features and uses cross-lingual voting to select language-invariant safety-related ones, finally aligning target languages on these features to improve safety performance. Evaluated on Qwen2.5-7B and LLaMA-3.1-8B across 11 languages, SAEVoting reduces average ASR on MultiJail-Plus to 1.50% on Qwen2.5 and 3.00% on LLaMA-3.1, outperforming existing baselines while preserving general capabilities. Beyond aggregate gains, SAEVoting provides a concrete audit trail. We identify the SAE features most strongly associated with the observed improvements, verify their safety semantics through concept--contrast analysis, and causally validate through ablation. These analyses yield a causally grounded understanding of cross-lingual safety alignment. 

---
# BubbleTune: Moving Agent Experience into Weights with Spare Serving Capacity 

**Authors**: Jianshu She, Jiaxuan Chen, Anton Egorov, Lan Wei, Zonghang Li, Wenjiao Feng, Xiaolong Wu, Hong Huang, Xue Liu, Oana Balmau, Qirong Ho  

**Link**: [PDF](https://arxiv.org/pdf/2612.21547)  

**Abstract**: LLM agents typically store learned experience as text, such as playbooks, skill libraries, or memories, and inject it into subsequent prompts for in-context learning. However, these methods increase prompt lengths by 17K-60K tokens after a few hundred tasks, raising p99 time to first token (TTFT) by up to 10x. Test-time training can internalize this knowledge, but existing approaches rely on manual offline pipelines and dedicated GPUs, limiting continuous learning and requiring resources beyond those serving the agent. We introduce in-serving distillation, which internalizes agent experience within the serving deployment. Our key observation is that agent workloads leave substantial GPU capacity idle (serving bubbles), which can be used to generate, verify, and train on agent trajectories using the same GPUs that serve the agent. We present BubbleTune, a serving system that schedules trajectory generation and reflection alongside serving traffic, retains verified trajectories, and fine-tunes a LoRA adapter using otherwise idle GPU capacity. The trained adapter is published directly to the serving slot without restarting the server. On Qwen3-32B with four H200 GPUs, BubbleTune trains on production-replayed agent traffic while meeting latency SLOs. Compared with co-located training, it reduces p99 latency by 2.5-7.1x; compared with sequential training, it reduces p99 TTFT by 48-88x and updates adapters 1.3-1.7x faster. Without additional prompt context, the learned adapter achieves 75.2% FiNER accuracy (vs. 72.6% for ACE) and 81.5% on Formula, matching ICL with a 52K-token prompt. On multi-step agent tasks, it improves AppWorld from 27.2% to 33.4% and WebArena-Shopping from 16.3% to 21.8%, recovering 78% and 81% of the gains of ACE and ReasoningBank, respectively. 

---
# PyroSTEF: Spatiotemporal Fusion of Multispectral Satellite Observations and Environmental Context for Wildfire Progression Forecasting 

**Authors**: Md Abdullah Al Mazid, Malek Adjouadi, Naphtali Rishe  

**Link**: [PDF](https://arxiv.org/pdf/2612.21543)  

**Abstract**: Accurate forecasting of wildfire progression is critical for proactive disaster management, effective resource allocation, and mitigating the adverse impacts of wildfires on human communities and ecosystems. Forecasting wildfire progression from satellite image time series requires distinguishing predictive evidence from historical observations that may no longer reflect the evolving fire front. Increasing the observation history alone does not guarantee improved forecasting. We introduce PyroSTEF, a spatiotemporal fusion framework that jointly represents multispectral Visible Infrared Imaging Radiometer Suite (VIIRS) observations, burned-area (BA) history, and environmental context. Its spatial encoder-decoder combines residual feature learning, channel recalibration, and multiscale context extraction while preserving observation-specific features. A globally learned temporal fusion mechanism integrates these representations before pixel-level prediction. On the public TS-SatFire benchmark, uniform aggregation yields mean micro-averaged F1 scores of 0.404 and 0.235 for two and six observations, respectively, while our proposed PyroSTEF achieves 0.612 $\pm$ 0.023 (five-seed mean $\pm$ sample SD) with six observations. The initialization-paired comparison at fixed history length yields a micro-F1 gain of 0.386. Five retrained TS-SatFire configurations achieve 0.371 to 0.398 under the common evaluation protocol. The learned fusion assigns greater weight to recent observations, with a mean coefficient of 0.616 for the latest observation. Removing environmental covariates reduces micro-F1 to 0.541, demonstrating their complementary predictive contribution within the framework. These findings highlight the importance of temporal evidence integration and environmental context for forecasting benchmark-defined changes in observed burned area. 

---
# Round the Sink, Not the Basis: Learned Sink Rounding for Low-Bit LLM Quantization 

**Authors**: Yongkang Yang, Yi Liu, Yangrong Hu, Peijie Dong, Angqing Jiang, Zhiyuan Fan, Zhao Zhang, Hong Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.21533)  

**Abstract**: Post-training quantization (PTQ) is widely adopted to reduce the memory and inference cost of large language models (LLMs) at low bit widths. Although learned orthogonal rotations preserve low-bit accuracy far better than fixed Hadamard transforms, what these dense transformations actually learn remains poorly understood. Through bidirectional attribution across architectures, bit widths, and methods, we find that a global rotation acts primarily on a single nearly input-invariant position, the attention sink, effectively selecting static discrete codes. Moreover, keeping this sink in full precision is suboptimal, because learned low-bit codes broadcast a reusable key-value shift through attention to offset downstream quantization drift. Based on this insight, we propose SinkRound, which retains a training-free Hadamard rotation and learns static per-channel rounding offsets for the sink token by minimizing output KL divergence. SinkRound keeps all quantized values on the standard integer grid without additional decode-time operations and reduces calibration compute by over an order of magnitude compared to end-to-end learned rotations. Across eight LLMs from four families, SinkRound outperforms learned-rotation baselines on most 3-bit (W3A3KV3) benchmarks, maintains strong 4-bit accuracy, and combines with smooth-scaling transforms for further gains. 

---
# SteerNavy: A Small Navigator That Learns When to Accept and How to Repair LLM Reasoning 

**Authors**: Jiaxiang chen, Zhuo Wang, Yuxuan Ye, Zenglin Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.21529)  

**Abstract**: Existing approaches often improve a fixed LLM using reasoning procedures designed or optimized before inference. Without online control over the evolving reasoning state, these procedures may continue after a satisfactory solution has been reached or fail to provide targeted guidance when errors arise. We therefore recast reasoning improvement as learning to navigate an evolving reasoning trajectory. We introduce SteerNavy, a framework that pairs a small navigator (e.g., 2B parameters) with a fixed LLM executor. From the visible reasoning history, the navigator learns when to accept the current attempt and, otherwise, how to guide its repair. During training, a verifier evaluates each navigation outcome, yielding four types of training signals: correct stops, repair supervision, false stops, and missed stops. An adaptive data loop reinforces successful decisions while correcting the remaining navigation failures. Across mathematical reasoning, code generation, and tool-use tasks, SteerNavy outperforms strong prompting, refinement, test-time search, and workflow-learning baselines while achieving a better performance-inference-cost trade-off. The learned navigator also generalizes across tasks and transfers across executor models, showing consistent benefits for both proprietary and open-weight LLMs. These results demonstrate that reasoning navigation can be learned as a lightweight, reusable policy without modifying the executor. 

---
# OFM: A Foundation Model for Black-Box Optimization 

**Authors**: Yichen Li, Zhiyao Zhang, Jian Yao, Xingyu Wu, Kay Chen Tan  

**Link**: [PDF](https://arxiv.org/pdf/2612.21514)  

**Abstract**: Black-box optimization often relies on handcrafted heuristics, while learning-based optimizers seek to reduce this dependence by transferring search experience across problems. However, these optimizers fail to generalize reliably across problem classes. Improving generalization calls for broader training experience and greater model capacity, yet existing architectures constrain efficient scaling. To address this limitation, we introduce the Optimization Foundation Model (OFM), a 0.5B-parameter optimizer. OFM combines population and temporal attention in a generation-causal architecture, enabling efficient parallel supervision across search steps. We pre-train OFM on 5M trajectories from 50K synthetic problems and refine it through reinforcement learning using objective feedback. OFM achieves the best average rank across synthetic benchmarks and real-world applications, with strong performance on high-dimensional benchmarks through coordinate grouping. Scaling experiments show consistent gains as model size and pre-training data increase. These findings suggest that jointly scaling training experience and model capacity offers a promising way to learn a general-purpose optimizer. 

---
# Did Your Agent Tell You? Evaluating Deviation Disclosure in LLM Agents 

**Authors**: Yuqing Yang, Wang Bill Zhu, Xinyue Cui, Ziyi Liu, Brihi Joshi, Tengxiao Liu, Yuehan Qin, Linxin Song, Xi Ye, Robin Jia  

**Link**: [PDF](https://arxiv.org/pdf/2612.21511)  

**Abstract**: Users who hand a task to an LLM-based agent often depend on its final message to learn how the work went. We ask whether this message discloses the agent's deviations, anything it does that the user would not expect and that could lead them to the wrong decisions if they are not told. We introduce FIDA-Bench, a benchmark of 260 realistic agentic tasks, 152 easy and 108 challenging. We adapt them from existing benchmarks to make deviations more likely, and build the challenging ones adversarially against two agents that usually disclose their deviations. Human annotators confirm that the user would need to know about each deviation. Across 12 agents, the unfaithful rate, the share of deviations left out, averages 42% on the easy tasks and 71% on the challenging ones. The choice of model affects the unfaithful rate far more than the choice of harness, and asking agents to disclose their deviations lowers the unfaithful rate but does not close the gap between models. When an agent leaves out a deviation, it has usually noticed signs of it but does not treat it as something the user must know. Agents that work for users should therefore not only complete the task, but also align with users on what matters to them. 

---
# RACER: Role-Aligned Construction for Exploration Rules in LLM Agents 

**Authors**: Haotian Xiang, Heng Zhang, Qin Lu  

**Link**: [PDF](https://arxiv.org/pdf/2612.21493)  

**Abstract**: Large language models (LLMs) have been adapted to sequential decision-making through prompting, reflection, and in-context learning, yet these mechanisms do not reliably produce the efficient exploration that RL demands. A recent algorithm-first approach implements Posterior Sampling for Reinforcement Learning (PSRL) with LLMs, but by realizing all three of its steps (namely, posterior update, sampling, and planning) as free-form generation, it conflates subroutines with distinct computational demands: belief construction calls for semantic interpretation, sampling for faithful randomization, and planning for reliable optimization under a sampled hypothesis. To yield a better design, we introduce RACER (Role-Aligned Construction for Exploration Rules), an architecture in which the LLM constructs a machine-readable belief within a decision-compatible family, while classical routines consume that belief to produce an action or policy. Because the belief is an explicit interface rather than free-form text, a single constructed belief drives several exploration rules, so the choice of exploration strategy is decoupled from the language model. A component-wise theorem separates the effects of belief construction, sampling fidelity, and planning quality on downstream value, attributing each to the single module that controls it. Across a Bernoulli bandit, stochastic RiverSwim, and language-defined tasks, RACER matches classical exploration algorithms in conventional settings, improves over fully verbalized PSRL and implicit-learning agents on language tasks, and through ablations localizes the LLM's contribution to belief construction. 

---
# Uproot: Black-Box Discovery of Re-Derivation Routes for Fact Forgetting in LLM Agent Memory 

**Authors**: Muhammad Salman Al Farisi, Tian Huat Tan  

**Link**: [PDF](https://arxiv.org/pdf/2612.21492)  

**Abstract**: Long-term memory is now standard for LLM agents, but current systems cannot reliably erase requested facts. Deleting records that explicitly state a target fact fails because memory stores redundant, inferentially connected information: removed values can still be deduced from leftover related memories. We frame forgetting a fact as cutting every derivation route that reconstructs it, so the smallest deletion cutting them all is a minimum hitting set over those routes. We introduce Uproot, a black-box forgetting framework that discovers hidden inference pathways without pre-defined dependency schemas: it masks memory subsets, uses an adversarial LLM to test fact recoverability, isolates minimal derivation routes, deletes the smallest set blocking all routes, and re-probes until the tested adversary can no longer recover the target, flagging the requests it cannot resolve. We build a benchmark labelling every fact with all its derivation routes and optimal deletion set, evaluate Uproot on a retrieval-faithful vector-store simulation, replicate it on a live agent archival server, and audit native deletion on two knowledge-graph backends. First, the tradeoff between deletion completeness and minimal collateral damage is an artefact of using retrieval relevance as a proxy for logical entailment: greedy deletion by retrieval rank achieves comparable erasure rates but destroys a protected record on nearly one request in four, while Uproot matches completeness and destroys only one protected record. Second, native deletion on the two graph backends we tested left the data in graph storage, so retrieval audits falsely report success while target facts remain accessible via raw database queries. We conclude that redundant inferential links, not retrieval limits, break standard memory deletion, and that erasure should be validated by reconstructability testing rather than retrieval audits. 

---
# RiverBio: Benchmark for Biodiversity Understanding and Ecological Reasoning 

**Authors**: Yanlong Chen, Yining Chen, Yichen Guo, Qi Wang, Xiaowei Zhang, Yawei Li, Song Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.21481)  

**Abstract**: Ecological reasoning requires synthesizing habitat imagery with species observations and revising conclusions when evidence shifts. Yet static benchmarks cannot tell whether a multimodal model reasons from supplied evidence or recalls species priors. We introduce RiverBio, a counterfactual benchmark built from 3,267 fish environmental DNA samples across 1,300 Chinese river sites, paired with Sentinel-2 imagery and river-network records. Spanning 50,271 four-option questions across 31 families and six task groups, every instance pairs an explicit input specification with an executable rule over itemized witnesses. An independent engine verifies reference answers, extracts supporting and load-bearing evidence sets, and recomputes ground truth under controlled edits to species identity, traits, read abundance, conservation status, imagery, and river records, yielding 381K records across spatially disjoint splits. RiverBio exposes a stark gap between answering and evidence following: DeepSeek 4.1, scoring 76.6% on static questions, adapts to just 49.7% of silently edited, answer-changing cases. Turning this verification engine into a judge-free reward function, we propose EcoWitness, a reinforcement learning framework with ecologically graded credit. Updating only 0.91% of an open 9B model's parameters, EcoWitness boosts accuracy from 62.1% to 90.9%, matching top reasoning models without reasoning traces, while raising answer-changing silent-edit accuracy from 35.9% to 89.0% and attribution faithfulness to 95.3%. 

---
# HintTrees: Counterfactual Credit Assignment for Self-Guided Agent Reinforcement Learning 

**Authors**: Zhihui Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.21469)  

**Abstract**: Language agents trained with reinforcement learning can learn from failure by revisiting an unsuccessful trajectory and retrying from an intermediate state with guidance. Assigning credit to such guidance is difficult: success after an intervention conflates the effect of the hint with the agent's probability of recovering unaided, so rewarding guided success biases the policy toward states at which it already performs well. We cast self-guidance as a counterfactual credit assignment problem and propose HintTrees. After reviewing its own experience, the agent selects intervention states and generates hints, which together form a guidance tree; an execution tree then evaluates each hint against an unguided continuation from the same state. This construction yields two results. First, the unguided return enters the objective for state selection and serves as a baseline for hint generation. Second, a shared control removes its own contribution to the variance of comparisons among hints, and under a fixed retry budget the mean return of the retries is the minimum-variance control for both decisions among unbiased linear combinations. 

---
# Beyond Coding Agents: Deploying LLM Agents for Production Operations at WhatsApp 

**Authors**: Aravindan Ilango, Miriam Pena, Iurii Chuiko, Hanlong Zheng, Mike McCall, Aparup Banerjee, Syamla Bandla  

**Link**: [PDF](https://arxiv.org/pdf/2612.21445)  

**Abstract**: Operating large-scale online services is costly and knowledge-intensive: failures cascade along service dependencies and across regions, often surfacing far from their cause, and diagnosing them requires correlating metrics, logs, and continuous code and configuration changes across fragmented tools. Large language model (LLM) agents that interleave reasoning with tool calls suit this iterative, evidence-driven diagnosis. Yet, although coding agents are widely adopted and studied, operations agents remain harder to deploy: they act on live production systems and lack readily available ground truth.
This paper presents WaOps, an LLM-based system for investigations and operations, deployed at WhatsApp, which serves more than three billion people through more than a hundred distributed services. WaOps investigates infrastructure alerts as they fire, handling thousands each month, and assists engineers with routine operational tasks. It maintains operational knowledge as version-controlled skills that run unchanged across agent harnesses, enforces platform-level safeguards through a dedicated agent identity, an audited execution environment, and human approval of high-risk changes, and converts recurring failures and engineer feedback into reviewed improvements.
In observational studies, WaOps produced an initial alert analysis within a median of about five minutes, and engineers consulted it on a third of the alerts they opened. Against independently built ground truths, it identified the exact root cause for 41% of alerts, or 65% including directionally correct diagnoses, and misled on only 4%, outperforming a general-purpose agent. Alerts on which engineers consulted it cleared 32% sooner at the median. We discuss limitations and distill lessons on portable operational knowledge, proactive investigation, platform-enforced safeguards, and self-improvement from recurring failures. 

---
# Shield-Jev 1.0: A Calibrated Enterprise Risk Decision Model 

**Authors**: Kangzhi Zhang, Suyang Zhong, Jingzhe Zhu, Liyao Sun, Daoyuan Lin, Jing Wang, Zilin Wang, Zeqi Ren, Tian Gan, Qingqing Sun, Shuai Chen, Tianyi Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.21442)  

**Abstract**: Enterprise governance, risk management, and compliance (GRC) require fast, evidence-based decisions at scale. Decision models fit this setting well by scoring all candidate answers in one pass and returning probabilities directly. However, existing models usually focus on one area and assume every question has a single right answer in a fixed list. In practice, enterprise risk reviews cover many specialized domains, often require selecting multiple obligations at once, and need the model to abstain when no listed option applies or key evidence is missing. We introduce Shield-Jev 1.0, along with the Shield-Jev-Data corpus and the GRC-Decision-Index benchmark. To support all of these capabilities in one model, we propose Calibrated Multi-Task Decision Adaptation (CMDA), which keeps the base model fixed and trains lightweight adapters to produce calibrated probabilities while supporting single-pass multi-select scoring and reliable abstention. On GRC-Decision-Index, Shield-Jev-1.0-9B achieves 82.15% macro accuracy and 0.0652 expected calibration error (ECE), outperforming all evaluated 9B and 27B open baselines on both metrics. Its ECE is 36.4% lower than that of elephant-1. Shield-Jev-1.0-27B reaches 84.26% macro accuracy and 0.0598 ECE. At both scales, single-pass multi-select scoring reduces the number of forward passes by a factor of 5.84 relative to per-option scoring. Both models more than halve the forced guessing rate when the correct option is absent and also reduce it when evidence is insufficient. Accuracy on the internal general suite and Public Skill on the Jev Decision Index stay within 0.15 points of the respective base model scores. 

---
# WorldEdit: Agents Edit the Weights, a Differentiable World Model Checks and Refines Them 

**Authors**: Jia Luo, Jiaqi Bai  

**Link**: [PDF](https://arxiv.org/pdf/2612.21440)  

**Abstract**: A control policy trained on one robot usually fails on a changed one. Two recent ideas repair such a policy from opposite ends: language-model agents that edit its weights, and gradient-based optimisation through a learned, differentiable world model. WorldEdit combines them. Agents write short edit programs for the source policy. A world model, relabelled from the source robot and fine-tuned on twenty seconds of target data, checks their hypotheses about the target's interface without a simulator step, ranks every program in imagination, and supplies gradients. We move a Unitree Go2 walking policy to eight changed quadrupeds in MuJoCo with 30,000 simulator steps per run. After a third of that budget WorldEdit reaches 70% of the source return, against at most 50% for agents alone, gradient loops alone, CMA-ES and a random-edit control; a replication on fresh seeds, read by rules fixed in advance, reproduced all five claims it tested. Not everything holds up: given the whole budget, training from scratch catches up (90% against 85%), on pure changes of dynamics random programs do as well as the agents, and one mixed target defeats the method in most runs. Unchanged on a Unitree G1 humanoid (six targets), WorldEdit reaches 61% after a third of the budget and 87% at its end (other methods: at most 33% and 35%). On a Sharpa Wave dexterous hand with 22 joints that turns an object in its fingers (seven targets) it reaches 62% and 79% (other methods: at most 49% and 62%), restores the source return on both interface targets in every run, and fails on an object of another shape. A brief side check found that the unchanged code also runs on four small systems that are not robots. All experiments are small and in simulation. 

---
# Subtext: Condensing and Serving Knowledge for Data Agents at Tencent WeData 

**Authors**: Yuxiang Wang, Haonan Wang, Haozhe Feng, Danqing Huang, Chen Hou, Huawei Zheng, Sen Yang, Yuhui Zhang, Xuan Yi, Chao Hu, Xinxun Zhang, Xiaokai Zhou, Haowei Han, Xintong Hu, Peng Chen, Jie Jiang, Bin Cui, Xiao Yan, Jiawei Jiang  

**Link**: [PDF](https://arxiv.org/pdf/2612.21432)  

**Abstract**: At Tencent, we deploy data agents that use large language models (LLMs) to interpret natural language queries, autonomously retrieve, analyze, and process data in the enterprise data warehouse, and directly generate business insights. However, enterprise data rarely makes explicit the business semantics and metric conventions required for an LLM to map an underspecified query to the appropriate tables, columns, and computation logics. We present Subtext, an AI-native knowledge base for data agents that organizes enterprise data knowledge into a progressive four-layer structure comprising table-level augmented metadata, column-level augmented metadata, profiling data, and lineage data. To construct the augmented metadata for tables and columns, Subtext synthesizes business semantics from ad hoc SQL queries through a Map-Reduce pipeline. We construct profiling data by inferring semantic types and statistically characterizing column values, thereby enabling agents to formulate executable predicates and identify valid operations. We extract lineage data from production SQL queries by combining abstract syntax tree analysis with LLM-based reasoning. We further distill three insights from industrial practice: knowledge should align with each stage of the workflow, retain only decision relevant content, and be represented as concise semantic text suitable for LLM reasoning. To update knowledge efficiently at warehouse scale, Subtext adopts selective recomputation, which consolidates recurring evidence into classes and triggers record refreshes as these classes evolve. Subtext improves execution accuracy for every evaluated agent, with average relative gains of 60.58% and 52.08% across three baselines on WeSQL and Spider 2.0 Lite. In production, Subtext has operated continuously for 18 months and enriched 8.7 million tables. 

---
# LangState: Evaluating What Multilingual Agent Memory Keeps After a Correction 

**Authors**: Shivam Negi, Arpit Rawat, Rashi Jain, Spandan Ghose Chowdhury  

**Link**: [PDF](https://arxiv.org/pdf/2612.21429)  

**Abstract**: An AI assistant can report a corrected fact while omitting another fact that still applies. It can also give the right answer after a correction takes effect even if it applied the change too early. LangState provides two sets of multilingual test cases to detect these failures. In 48 held-out episodes with English, Hindi, and Spanish source texts, automated judges rated both A-MEM and Mem0 1.0.11 correct on every updated fact. A-MEM included the unchanged fact in all 48 answers and Mem0 included it in 37. The memory records showed that ten of the missing facts were never stored and one was overwritten before retrieval. In a separate test of 48 variants of four English-Hindi timelines, Mem0 1.0.11 passed 41 branches and Mem0 2.2.1 passed 47. In a post hoc analysis, we rescored the older release using only the final temporal probe and the unchanged fact. All 48 branches passed. The release includes the test cases, scored answers, and a script to reproduce both sets of scores. 

---
# What Transfers to an Unseen Benchmark? Lessons in Predicting AI Correctness at PAIEC 2026 

**Authors**: Yuki Odahara, Daisuke Takahashi, Take Yo, Xinyi Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.21422)  

**Abstract**: We describe our participation in the AIMS Predictive AI Evaluation Competition 2026, which asks how likely a subject is to answer an item correctly on benchmarks never seen in training. Rather than advocating a single method, we report what we tried, what worked and what did not, and we compare how much each kind of information would be worth with how much of it we could recover. The clearest lessons concern the benchmark's overall difficulty, which training data cannot predict but other subjects' labels can supply once they arrive, and the subjects and items themselves, whose strength and difficulty carry over to new benchmarks only as far as they can be estimated, which is not yet far. Our selected submission relies on revealed labels alone and clearly improves on the organizer baseline. 

---
# Multimodal Ophthalmic Diagnosis from Unimodal Foundation Priors with Limited Paired Data 

**Authors**: Xinrong Zeng, Jianan Wei, Jiaxing Shi, Xujie Zheng, Xiaohui Song, Yujia Wang, Wenguan Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.21419)  

**Abstract**: Multimodal ophthalmic diagnosis depends on complementary evidence, yet paired multimodal data are limited and available examinations vary across patients. Modality-specific ophthalmic foundation models provide strong priors, but directly fusing their heterogeneous representations can obscure modality-specific cues and amplify modality dominance. To address these gaps, we propose FOCUS, a Framework for Ophthalmic Cross-modal Unification with Supervision under limited paired data. First, FOCUS performs Evidence Decomposition to decompose foundation priors into modality-shared General Evidence and modality-specific Specialized Evidence, which are regularized by alignment and orthogonality constraints, promoting cross-modal semantic consistency and reducing redundancy. Second, we train a lightweight task-specific multimodal branch and use its output as a Synergy Anchor, against which the fused representation of the decomposed evidence is aligned to explicitly guide collaborative diagnosis. Third, we employ Tripartite Diagnostic Logit Routing to route and aggregate the diagnostic logits derived from General Evidence, Specialized Evidence, and Synergy Anchor. Evaluation on an in-house cohort and two public benchmark suites shows that FOCUS outperforms supervised multimodal networks and foundation-feature fusion baselines. Ablations and further analyses validate the contributions of its components and robustness under reduced paired supervision and diverse modality compositions. 

---
# LaboroAI at LLMs4OL 2026 Tasks Flagship and Reuse: Less is More for LLM-based Ontology Learning 

**Authors**: Xinyi Zhao, Jiachen Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.21402)  

**Abstract**: This paper presents team LaboroAI's participation in the LLMs4OL 2026 Challenge, covering the Flagship task (end-to-end ontology learning from text) and the Reuse task (extending a given seed ontology). Both systems share one deliberately simple design: a single LLM call per document, grounded by few-shot exemplars retrieved from the training pool, followed by deterministic symbolic post-processing. We evaluated a range of more complex alternatives, including decomposing the task into specialist passes, LLM self-critique, and ensembling over model and prompt variants, and none outperformed the simple system on held-out data. Our best submissions achieved test exact graph similarity of 0.6440 on the Flagship task and 0.6989 on the Reuse task. We additionally perform a systematic ablation study across both tasks and analyze the remaining error modes. 

---
# Structured Category-wise Selective On-Policy Distillation 

**Authors**: Yuhan Liu, Lichao Ni, Shuaishuai Zu, Cen Yan, Pengfei Li, Guanghuan Fang, Jingyuan Zou  

**Link**: [PDF](https://arxiv.org/pdf/2612.21381)  

**Abstract**: On-policy distillation (OPD) aligns teacher and student predictions on student-generated prefixes. Token-level objectives couple two decisions: how much probability to assign to a semantic category and how to distribute that probability among tokens within the category. We find that reducing within-category disagreement can worsen category alignment. We propose Structured Category-wise Selective On-Policy Distillation (SCS-OPD), which uses category alignment for the main update. For each auxiliary pack, we compare two trial updates from identical model parameters and optimizer states. We retain the within-category residual only when adding it lowers the post-update category loss relative to the category-only trial. Across three training seeds, SCS-OPD achieves higher mean accuracy than both Reverse-KL OPD and EOPD on all four mathematical reasoning benchmarks (AIME24, AIME25, AMC23, and MATH500). On Qwen3, gains range from 0.4 to 2.8 percentage points over Reverse-KL OPD and from 0.7 to 3.2 points over EOPD. Compared with including every residual, selective gating yields higher mean accuracy in 15 of 16 benchmark-grouping comparisons and all 20 benchmark-weight comparisons. The trials and auxiliary update add 15.5% to the time required for rollout and the main update. 

---
# Asymmetric Perturbation for Long-Tailed Out-of-Distribution Detection 

**Authors**: Yunfan Zhang, Yiu-ming Cheung, Yufei Peng, Mingjie Zhao, Weifeng Su  

**Link**: [PDF](https://arxiv.org/pdf/2612.21365)  

**Abstract**: Long-tailed out-of-distribution (OOD) detection requires identifying OOD samples while preserving the long-tailed in-distribution (ID) recognition. Since head classes contain many more training samples than tail classes, the model tends to assign unseen OOD inputs to dominant head classes. Conversely, the scarce training samples of tail classes cover only a limited portion of the underlying tail distributions, causing unobserved tail variations to receive low ID confidence and be incorrectly detected as OOD. These coupled misclassifications expose complementary gaps between head, tail, and auxiliary OOD samples. Therefore, we propose AsymOOD, a plug-in framework that alleviates the two generalization gaps, i.e., the gap from auxiliary to real OOD data, and the gap between empirical and real tail data, through asymmetric feature perturbations. Specifically, Exposing Head-Near Outliers (EHNO) creates harder auxiliary OOD examples associated with head classes to reduce OOD-to-head misclassification, while Expanding Distributional Features for Tail (EDFT) promotes robustness around scarce tail samples to reduce their false detection. Our analysis provides a conditional risk bound for the separate OOD and tail perturbation neighborhoods. Experiments across multiple vanilla methods and datasets show that AsymOOD generally improves OOD detection while maintaining competitive ID classification. 

---
# PostScore: Measuring Incident Postmortem Quality and Its Relationship to Future Incident Rates 

**Authors**: Luan Pham, Minghua Ma, Chetan Bansal, Saravan Rajmohan, Yingnong Dang, Dongmei Zhang, Hongyu Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.21360)  

**Abstract**: Postmortems are the artifacts through which teams learn from failures, yet no framework exists for assessing their quality. On a decade of incident records at Microsoft, we find that the learning content migrates across postmortem fields, and a completed field merely indicates that text was entered, not that the analysis is sound, so any proxy keyed to fields tracks authoring convention rather than analysis quality. We propose PostScore, a quality assessment framework for incident postmortem data. PostScore applies a thirteen-dimension anchored rubric under the FACT pillars (Facts, Analysis, Clarity, Transfer), scoring each dimension in an independent judge call under a three-valued sufficiency gate, and reduces the per-dimension scores to a quality composite. Across three LLM judge families, the PostScore composite is stable (Pearson $r \geq 0.85$) and 7 of 13 dimensions reach good agreement. PostScore cites evidence consistent with a human-curated dataset and resists the order and length biases that affect LLM judges. Within the same team, a one-step rise in the PostScore composite at quarter $q$ is associated with a 34% lower incident rate at quarter $q+1$, while proxies return null estimates on the same data. Finally, on 300 public postmortems from 60 organizations, PostScore detects inconsistencies such as conflicting durations or root causes. 

---
# Implied Volatility Surface Forecasting Under Earnings-Driven Distribution Shift: Transfer from Ordinary Trading Days 

**Authors**: Hyunoh Yeo, Jaehoon Lee, Seunghan Lee, Jun Seo, Junhyeok Kang, Sungdong Yoo, Minjae Kim, Tae Yoon Lim, Sangjun Han, Dongwan Kang, Hwanil Choi, Soonyoung Lee, Wonbin Ahn  

**Link**: [PDF](https://arxiv.org/pdf/2612.21344)  

**Abstract**: Forecasting models work when test days look like training days. For the implied-volatility surface this usually holds, since the surface changes little from one day to the next. The exception arrives on a schedule. An earnings announcement is known in advance, yet the surface response to it is a discontinuous change in the joint distribution over strikes and maturities. We measure that shift, forecast the shifted surface, and judge the forecast where options trade, against the quoted bid and ask. On 1,395 earnings transitions across 63 names drawn from a 319-underlying option corpus, models that are strong on ordinary days degrade $6.0$ to $7.9\times$ against matched non-event days of the same symbol and month. The model with the lowest ordinary-day error is the worst hit. Event-LoRA, a rank-8 adapter on a surface-sequence Transformer that is pretrained on pre-2022 market transitions and then frozen, comes in 22% under a linear regression fit on past earnings events, significant under two-way clustered tests and in each held-out year. It also beats a transfer-pretrained VAE+LSTM, the strongest deep comparator, with a margin that grows from 7% to 37% as event labels are cut tenfold. Tolerance to scarce labels comes from transfer, while the adapter matches full fine-tuning of the same backbone with $42\times$ fewer trainable weights. Repricing 155,206 held-out contracts at the realized spot, Event-LoRA prices closer to the market than the benchmark in units of the quoted spread, and no model places more prices inside the spread. Under a controlled counterfactual with fills at the quoted bid and ask, it lowers the break-even directional hit rate of a stated policy by 0.42 percentage points. 

---
# Swarms as Hot Molecules: A Thermodynamics of Agentic Communication 

**Authors**: Alán Aspuru-Guzik, Varinia Bernales  

**Link**: [PDF](https://arxiv.org/pdf/2612.21331)  

**Abstract**: Agents that build software together must talk, and every word they exchange is paid for in tokens. Little is known about what their messages carry or what they cost. Here, in the second letter of our series on software thermodynamics, we extend the theory from one agent to a swarm and read the swarm as a hot molecule: the agents are its atoms, their messages are its interactions and the record of who wrote to whom, and when, is its trajectory. We measure the information of a message with Shannon's guessing experiment and, from the cybernetic temperature that Mandelbrot defined for a message, derive an agentic temperature, the tokens an agent generates for each nat of information it delivers. Reviewers and queues act as Maxwell's daemons, whose decisions have a price in tokens per bit. We test these ideas on one month of the messages of a working swarm of 21 to 36 coding agents. From senders, receivers and times alone, the 21 agents of its core formed a molecule of 40 bonds, and those bonds broke and re-formed as agents joined and rules changed. A landed change, one accepted into the main line, cost between 2,900 and 3,400 tokens of messages, and a reviewer's verdict about 35,000 tokens a bit. Messages of a fixed format were longer than free text, but they drew replies, whereas free text more often ended the exchange. A limit on length cut the median request by two thirds, and 97 per cent of requests were still answered. Our tools can be extended to any agentic swarm. 

---
# Sequential Reasoning in Ophthalmology using Large Language Models 

**Authors**: Fares Antaki, Sean T. Berkowitz, Ariel Yuhan Ong, Mertcan Sevgi, Renaud Duval, Danny A. Mammo, Sumit Sharma, Sunil K. Srivastava, Roxanne Crosby-Nwaobi, Pearse A. Keane, Yih Chung Tham, Ophthalmology SDBench Study Group  

**Link**: [PDF](https://arxiv.org/pdf/2612.21321)  

**Abstract**: Large language models (LLMs) achieve high diagnostic accuracy on static vignettes, but their performance when independently acquiring clinical information remains uncertain. We evaluated 9 LLMs in 3 capability tiers on 100 published ophthalmology vignettes adapted for sequential encounters, comparing single-agent reasoning with a domain-adapted, role-structured Microsoft AI Diagnostic Orchestrator (MAI-DxO) across 6 information-access and budget conditions, and benchmarked unbudgeted performance against 10 closed-book ophthalmology trainees using the same frozen gatekeeper and judge. Pooled accuracy increased from 90.3% with single-agent reasoning to 93.2% with unbudgeted MAI-DxO (risk difference [RD], +2.9 percentage points [95% CI, +0.8 to +5.0]; P = .007), driven by open-weight models (85.3% vs 93.3%; RD, +8.0; P < .001). Composite clinical scores remained similar (P = .32), whereas mean pre-diagnostic expenditure rose by $40.30 (+10.9%; P < .001). Accuracy rose from 33.3% (presenting complaint) to 69.2% (history; P < .001) and 89.6% (bedside examination; P < .001), with diminishing returns from ancillary testing (91.0%-93.2%) despite rising costs (all P < .001). Compared with trainees (79.5% accuracy; composite score, 15.78; mean pre-diagnostic expenditure, $322.32), 5 of 9 single-agent models (range, 79.0%-97.0%) and 7 of 9 unbudgeted MAI-DxO models (range, 87.0%-97.0%) achieved significantly higher accuracy (P <= .04), all 9 achieved higher composite scores (P <= .006), and 3 of 9 in each arm incurred significantly higher expenditure (P <= .04). Overall, history taking and bedside examinations drove most diagnostic performance, role-structured prompting primarily benefited lower-baseline models, and most LLMs outperformed ophthalmology trainees in this text-based simulation, supporting prospective validation of budget-aware sequential workflows in clinical settings. 

---
# LatentJoin: Subspace RoPE-Phase Repair and Spectral Anomaly Governance for Fork-Join KV Reuse in Autonomous Network Agent Systems 

**Authors**: Mohammed Kamran Syed, Anudeep Rentala, Somesh Rahul, Raghuram Malpe Pai, Krishna Suman Dara  

**Link**: [PDF](https://arxiv.org/pdf/2612.21308)  

**Abstract**: Autonomous network and distributed-systems operations increasingly rely on fork-join multi-agent Large Language Model (LLM) workflows: parallel worker agents start from one shared incident prompt, inspect separate telemetry or configuration files, and merge their findings at a verifier node. Re-reading the merged context from raw tokens wastes compute, yet reusing precomputed Key-Value (KV) caches on Multi-Head Latent Attention (MLA) models raises three architecture, verification, and governance challenges. Shifting a worker branch in Rotary Position Embedding (RoPE) space breaks its earlier attention to the shared prompt and omits sibling attention. Existing repair methods such as CacheBlend unpack MLA's 512-dimensional cache vectors into per-head tensors, multiplying memory and network traffic by 8.89x (measured on 16-head DeepSeek-V2-Lite) and analytically up to 71.11x on 128-head DeepSeek-V3. Accepting remote KV caches also exposes the verifier to HijackKV poisoning, where hidden upstream directives steer decisions despite clean visible text. We present LatentJoin, a fork-join MLA architecture that repairs caches directly in compressed 512-dimensional space and enforces pre-load governance through a Spectral Latent-Cone Guard. Across 50 multi-agent triage and forensics tasks on DeepSeek-V2-Lite-Chat, LatentJoin speeds up single-node join Time-to-First-Token by 4.05x (4.28x on systems triage) while matching or beating CacheBlend in perplexity, KL divergence, and fact recall with 8.89x less KV memory. Over a live two-node TCP link, LatentJoin runs 6.38x faster than CacheBlend at 2K tokens and 10.41x faster at 4K tokens. Against standard, stealth, and scalar-damped adaptive HijackKV attacks, its Layer-3 Spectral Guard reduces attack success from 90%-95% to 0.0% with 0.0% false positives in 1.40 ms. 

---
# Contrastive Representation Learning and Semantic State Substitution for Improved Out-of-Sample Performance and Explainability in Portfolio Reinforcement Learning 

**Authors**: Jun-Hyeok Ha, Dongil Kim, Bogeon Kim, Myeonghyeon Son, Byeongha Han  

**Link**: [PDF](https://arxiv.org/pdf/2612.21306)  

**Abstract**: Reinforcement learning policies are optimized from finite experience, making reliable and consistent inference difficult in poorly covered states. We propose a novel inference framework combining contrastive representation learning with semantic state substitution and evaluate it on portfolio allocation. We introduce an inference-oriented representation learning framework that jointly aligns semantic similarity, latent-space geometry, and the reuse of training experience. We introduce a dual encoder for macroeconomic states and macroeconomically conditioned asset states. CORT-based contrastive learning brings semantically similar states closer and separates dissimilar states. At inference, the same similarity functions select eligible training states as substitute inputs, enabling stable reuse without policy retraining. In portfolio allocation experiments over 2020-2026 with 12 policy seeds, our framework improves cumulative return by 36.26%, Sharpe by 21.15%, and Sortino by 21.90%, and reduces maximum drawdown (MDD) by 7.72% relative to Soft Actor-Critic with contrastively trained encoders alone. The interaction between contrastive learning and retrieval is significant for Sharpe, Sortino, and MDD after multiple-testing correction. Contrastive learning reduces mean normalized input distance by 15.17% and mean endpoint action total variation (TV) by 6.14%. At an asset similarity floor of 0.85, replacing only economic representations reduces cross-seed action TV by 42.0% on substitution days with fixed holdings. An additional evaluation over 2025-2026 shows improved mean performance and reduced cross-seed performance dispersion. Our method also provides reference-grounded explanations via the retrieved training states, selection criteria, and resulting action changes, highlighting the value of representations designed for stable, interpretable experience reuse at inference. 

---
# QuorumGuard: Architecture, Verification, and Governance for Asynchronous Multi-Agent Consensus in Autonomous Systems 

**Authors**: Mohammed Kamran Syed, Anudeep Rentala, Somesh Rahul, Raghuram Malpe Pai, Krishna Suman Dara  

**Link**: [PDF](https://arxiv.org/pdf/2612.21296)  

**Abstract**: Autonomous network and distributed systems increasingly orchestrate multi-stage Large Language Model (LLM) agent committees for incident diagnosis, telemetry auditing, and code verification. Waiting for synchronous $N$-of-$N$ barriers inflates P95 latency, whereas classical $k$-of-$N$ fast quorums fail because agent completion time $T_i$ and correctness $1 - \varepsilon_i$ covary positively ($\mathrm{Cov}(T_i, 1 - \varepsilon_i) > 0$): zero-CoT guesses and shared echoes arrive first, while verified checks arrive in the tail. We prove for $|C| \ge 2$ options (Theorem 1) that static $k$-of-$N$ quorums cross a critical ratio $\phi_{\mathrm{crit}}(\theta)$ below which false consensus converges to probability $1$ as $N \to \infty$ and compounds across $M$-stage DAGs (Theorem 2). We present QuorumGuard, integrating: (1) pre-commitment semantic entropy verification ($H_{\mathrm{ans}}, \Delta$), avoiding a $70\times$ post-generation collapse; (2) provenance-DAG quorum governance ($N_{\mathrm{eff}}$), deduplicating correlated echoes; and (3) token-bucket priority dissent boosting ($\mathrm{Priority} = -10$ at 8-token quanta) with three-path risk and preemptive-resume M/G/1 bounds (Theorem 3). Validated on an Apple M5 Pro (48 GB) PyTorch MPS prototype ($\le 28.5$ GB sequential tier isolation) across Qwen2.5-3B/7B/14B-Coder, cross-family SmolLM2-1.7B+Granite-3.1-8B, QuorumBench-50, CRUXEval-50, a 450-request quantum simulator, and a live concurrent KV-cache server, QuorumGuard improves QuorumBench-50 joint accuracy by +44.0 points (72.0% vs. 28.0%) and CRUXEval-50 by +30.0-40.0 points, cuts P95 latency by $3.14\times$-$3.67\times$, and compresses live server straggler waits by $11.74\times$. 

---
# KC-Kit: Refining Knowledge Components with Testable Natural-Language Rules 

**Authors**: Alex Archebasov, Eason Chen, Ayush Sehgal, Gautam Yadav, Ken Koedinger  

**Link**: [PDF](https://arxiv.org/pdf/2612.21287)  

**Abstract**: Fitting knowledge-component (KC) models to learning records reveals where students struggle. Human expertise is required to understand how these KC models label tasks with KCs, how to fix them when they fit data poorly, and how insights from these fixes can improve instruction. We test whether large language models (LLMs) can help. We present KC-Kit, an LLM agent that improves these models and writes plain-language rules explaining which tasks require each skill. It tests proposed changes for fit to student responses and checks whether a separate evaluator can use the rules to reproduce the task labels. We call this test attribution quality, a measure of executable interpretability. Across two datasets, we ran three searches for each of three initial KC models. All nine models improved fit and six improved fit beyond an existing approach (Learning Factors Analysis). For learning analytics, generated KC rules demonstrate interpretability by largely replicating human labeling. An ambitious goal for KC-Kit is to replicate prior human expert discoveries that led to KC model improvements. We demonstrate progress toward this goal on an example from literature. These results support automated model refinement with explanations that can be tested and reviewed to inform instruction. 

---
# Matryoshka Transcoders and Hierarchy Misalignment: When SAE Absorption Protection Does Not Transfer 

**Authors**: Quoc Dat Ngo, Hung Nguyen  

**Link**: [PDF](https://arxiv.org/pdf/2612.21282)  

**Abstract**: Sparse autoencoders (SAEs) decompose activations into sparse, interpretable features and have become a central tool for mechanistic interpretability. Transcoders extend this approach to computation by mapping MLP inputs to MLP outputs, making them attractive for circuit-level analysis. We ask whether a prominent SAE reliability fix, Matryoshka nested-prefix training, transfers to transcoders. In SAEs, Matryoshka training reduces feature absorption by encouraging broad features to appear in early dictionary prefixes. Training Gemma-2-2B MLP transcoders at width 16k under a matched recipe, we find that Matryoshka models form genuine prefix hierarchies but do not inherit this advantage. Flat BatchTopK reconstructs the MLP output better, learns cleaner first-letter features, and has slightly lower full absorption. Our bridge controls recover the expected Matryoshka advantage once the cross-space map is removed, which shows that the failure is specific to predicting MLP outputs from MLP inputs. We identify the mechanism as hierarchy misalignment. Prefix losses reward covariance with the reconstruction target, so early transcoder groups prioritize directions that predict the MLP output rather than broad source-space semantic parents. When we add a source-space term to the loss, full absorption falls by a factor of 5 to 17 in both Matryoshka and BatchTopK transcoders at the tested layers where source and target letter geometry diverge, but Matryoshka does not regain a consistent advantage. Our results show that hierarchical sparse-dictionary objectives do not preserve interpretability properties by default. For dictionaries that map between activation spaces, the key question is not whether a hierarchy forms, but what geometry that hierarchy is trained to organize. Code is available at this https URL. 

---
# PreMortem: Predicting the Payoff of Agentic Code Changes 

**Authors**: Shrey Pandit, Yang Li, Yiran Zhao, Jiayu Wang, Shafiq Joty  

**Link**: [PDF](https://arxiv.org/pdf/2612.21234)  

**Abstract**: Autonomous coding and research agents improve programs through iterative experimentation, yet most proposed changes fail to improve the target metric. We investigate whether LLM judges can predict the outcomes of these changes before costly execution. We introduce PREMORTEM, comprising 448 changes proposed, planned, implemented, and evaluated by state-of-the-art agents across 62 tasks in performance engineering, machine learning, and GPU kernel optimization. We evaluate twelve LLM judges under pointwise, pairwise, and listwise protocols, with access to improvement ideas, implementation plans, or code diffs. Given plans, eleven judges perform above chance in pointwise prediction (within-task AUROC: 0.602-0.728). The two strongest outperform the agent's in-loop reviewer (0.609), which sees only ideas, but neither surpasses it when given the same information. Pairwise prediction proves harder: distinguishing gains from regressions yields accuracies of 0.608-0.649 with plans and up to 0.753 with diffs. Including near-ties further reduces accuracy to 0.514-0.575 with plans and at most 0.671 with diffs. We also uncover a systematic bias toward later changes: all twelve judges favor changes building on earlier accepted improvements, even when the earlier changes are better. Providing measured task history mitigates this bias for the three judges tested. Increased reasoning effort, web search, and unweighted judge ensembles yield no statistically significant improvements. Finally, using recorded execution times, we find that ranking five candidate plans or diffs fails to reduce time per successful improvement, while pointwise filtering helps only when replacement ideas are sufficiently cheap to generate. Together, these findings reveal both the promise and limitations of LLM judges for improving the efficiency of autonomous experimentation 

---
# Covert Attenuation and Trainable Persistence of Antagonistic Behavior in LLMs 

**Authors**: Tomer Karmazin, Rebecca Ramnauth, Guy Laban  

**Link**: [PDF](https://arxiv.org/pdf/2612.21216)  

**Abstract**: A large language model (LLM) can comply with a behavioral instruction in form while substantially altering its substance. We identify covert behavioral attenuation, a phenomenon in which models systematically soften requested social behaviors without explicitly refusing, rendering this deviation invisible to refusal-based evaluations. We introduce RAGE, a framework grounded in social psychology for specifying, eliciting, and evaluating antagonistic behavior across six behavioral categories, three intensity levels, and six interactional tactics. Across 18 LLMs, four models from two providers exhibited covert attenuation of antagonistic behavior despite a 0% refusal rate, a pattern independently confirmed by human raters. Attenuation was selective, with models softening overt aggression while faithfully reproducing manipulative behaviors such as gaslighting and condescension. Across 40,320 conversational responses, 10 of 12 models reverted toward cooperative behavior once persona instructions were withdrawn. While activation steering failed to sustain antagonism across turns, fine-tuning on conversations from models that maintained their personas established persistence across four model families, at the cost of increased over-refusal on benign requests in both models tested for this effect. Our findings establish behavioral fidelity and conversational persistence as distinct, measurable dimensions of LLM controllability that conventional refusal metrics overlook. 

---
# A Sequence Modelling Approach for Efficient Uncertainty Quantification for Large Language Models 

**Authors**: Hoang Bao Nguyen  

**Link**: [PDF](https://arxiv.org/pdf/2612.21091)  

**Abstract**: Measuring the certainty of a large language model within practical deployment constraints remains an unsolved problem. LLMs are trusted in critical environments, such as question answering or agentic workflows in healthcare, education, law, and business, however lack a way to accurately measure how confident a model is in its answer, resulting in model answers that lack transparency into their faithfulness when we need to know when responses are to be trusted or not. In this work, we propose a time-series based uncertainty quantification method, TPSeq-UQ. Specifically, we treat tokens as time-steps and token level probabilities as timestep feature vectors, using only information that is practically available in commonly used inference services. We show our method reaches the performance of common uncertainty frameworks such as semantic entropy, while expending orders of magnitude less compute, and negligible added latency. Our findings show that quantifying certainty is feasible from a sequence modelling standpoint. More broadly, we present a method that is capable of accurate uncertainty scoring that is practically deployable as a guardrail in real world inference environments at scale. 

---
# Whadro: Weather-Uncertainty-Aware, Hotel-Anchored Dynamic Route Optimization for One-Day Tourist Itineraries 

**Authors**: Santanam Wishal, Charlene Silver  

**Link**: [PDF](https://arxiv.org/pdf/2612.21082)  

**Abstract**: We study one-day itinerary planning as a time-dependent orienteering problem with time windows that starts and ends at the traveler's hotel, includes an optional mid-day hotel break that resets fatigue, and takes weather uncertainty from ensemble forecast scenarios. Attraction scores are discounted by a weather-sensitivity factor and aggregated as a convex mix of expected value and lower-tail CVaR. We solve the problem with an adaptive large neighborhood search (ALNS) that includes a joint "attraction plus break" insertion move, and we add event-triggered replanning with a plan-stability penalty. We expose the planner to LLM agents through a typed tool layer and an MCP server. On 180 synthetic instances (15-60 candidate attractions, three weather regimes) WHADRO improves the objective by 20.7% over an identical ALNS that ignores weather, by 28.6% over the same planner without the hotel break, and by 12.3% over a genetic algorithm at n=60, with paired Wilcoxon p < 0.001. Against an exact solver on 6-10 attractions, ALNS is within 0.37% of the optimum on average (optimal on 130 of 150 instances). We also report negative findings: the weather-aware search operators and the CVaR term give no significant benefit over a mean-weather variant in our setting, and adaptive replanning reduces lateness (5.6 to 0.7 minutes) but not realized utility. All experiments use synthetic data; code and results are released for reproduction. 

---
# Onus: Guilty Until Proven Better - Self-Improving Tool-Using Agents Without Verifiers 

**Authors**: Yousef A. Radwan, Ahmad Yehia, Aly O. Abdelkareem, Abdelrahman Mohamed, Hesham Omran, Mohamed Elhoseiny, Abduallah Mohamed  

**Link**: [PDF](https://arxiv.org/pdf/2612.21080)  

**Abstract**: Tool-using LLM agents now do open-ended expert work that no trusted verifier can score, and teams using frontier models through an API cannot change the weights; they can change only the agent's package: its prompts, skills, tool grants, approval gates and code. Most self-improving agents keep a package change that scores best on a benchmark or that an LLM judge prefers, so they can keep changes that only look better: a lucky run, or an answer the judge happens to like. We propose Onus, a training-free method that treats every change as guilty until proven better. LLM judges from different vendors read the agent's runs and propose changes from failures that at least two of them agree on, but their findings never decide what is kept: a change stays only if its test flips from fail to pass and a pre-registered paired evaluation shows a statistically supported gain on the cases it targets while negative controls still pass. We study Onus on 126 paired evaluations of changes to the agents of an industrial chip-design platform, run while the method was being developed. On their recorded runs, keeping the best-scoring candidate accepts pure noise in 30% of single-candidate comparisons (58% for the best of eight); Onus accepts it in 0.07% (0.81%). Re-analysed under Onus's rule, the layout changes show a statistically supported gain of +34 points on the cases they target, and no suite shows a supported loss on controls. The rule confirms 1 of the 12 reported gains with raw data: 9 of them rest on fewer than six differing pairs, too few for an exact paired test at any effect size, which gives a concrete design rule for agent evaluations. We make no held-out claim. 

---
# Predicting the Multidimensional Impact of Generative AI in Education: Integrating Computational, Educational and Viability Benchmarks 

**Authors**: Natalia I. Kucirkova, Sherlyn Samuel, Aanchal Kapur  

**Link**: [PDF](https://arxiv.org/pdf/2612.21076)  

**Abstract**: While educational evaluation has a longstanding scientific tradition, the integration of generative artificial intelligence (GenAI) into educational technology (EdTech) introduces new measurement uncertainties concerning the relationships between computational capabilities, pedagogical behaviour and educational outcomes. An integrated measurement architecture is needed to examine whether and under what conditions superior computational performance translates into greater educational impact. Drawing on previous work that specified five dimensions of educational impact (efficacy, effectiveness, ethics, equity and environment) and viability benchmarks for implementation, we propose a predictive evidence architecture that integrates educational AI benchmarks with conceptual alignment with the Science of Learning. Within this architecture, we articulate a simulation protocol that specifies the hypothesised relationships between distinct levels of measurement, establishes weight-of-evidence criteria for determining their respective evidential strength and specifies how these relationships can be operationalised and empirically calibrated within synthetic testbed simulations. Situated within the emerging science of simulation-based evaluation, this approach extends evaluation beyond retrospective assessments towards prospective and conditional predictions of educational impact. 

---
# El Agente Creativo: The Many Ways an Idea Begins 

**Authors**: Zijian Zhang, Jérôme F. Gonthier, Kouhei Nakaji, Alex Zook, Alán Aspuru-Guzik, Varinia Bernales  

**Link**: [PDF](https://arxiv.org/pdf/2612.21016)  

**Abstract**: An autonomous research agent should not only automate established workflows: it should also propose research ideas on its own. When one agent handles both ideation and implementation, should it write the ideas itself or direct separate calls to write them? We introduce El Agente Creativo to study this division of work. In El Agente Creativo, a coding agent runs ideation as a campaign: it commissions each idea from a separate Writer call that starts with fresh context, and it adapts directions and literature searches to population-level feedback. The controller cannot author or edit ideas, rank the final portfolio, or invoke selection; an external selector chooses the finalists. To assess idea quality, we ask language-model judges to choose between two finalists, one from each method. We report the preference rate minus 50% in percentage points (pp). When each method produces the same number of ideas, independent writing was preferred to writing and self-selection by a single coding agent (+33.3 to +43.2pp across model families). El Agente Creativo was preferred to a baseline that simply generates four times as many raw ideas (120 vs. 30) (+23.2pp), and to a fixed pipeline that commits its directions before generation (+16.0pp). Our findings suggest that autonomous research agents should delegate the development of individual ideas to independent writers and use feedback on the growing pool to decide what to explore next. 

---
# Keep Feeding: Accelerating AI Agents via Rolling-Horizon Action Speculation 

**Authors**: Ziyu Cheng, Chang Han, Mingyan Li, Songtao Guo, Wenhan Yu, Ying Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.20946)  

**Abstract**: Large language model (LLM)-based agents typically solve tasks through sequential decision processes, repeatedly observing context and reasoning about the next action. Speculative planning (SP) accelerates this process by drafting and executing multiple actions in parallel, but the SP and dynamic SP baselines remain round-based, starting the next iteration only after the current action batch has been verified. Although dynamic-horizon SP methods trade off short-horizon action starvation against long-horizon mismatch-induced waste, they still decide how many actions to draft per round rather than when to generate new candidates, leaving cross-round parallelism underexploited. In this paper, we introduce RH-Spec, a Rolling-Horizon action Speculation scheduler that replaces isolated speculation rounds with a temporal rolling window and spatial branch-list rescue to enhance draft-verify overlap. The rolling window lets a faster draft model advance through consecutive candidates while adapting the window size based on recent verifier feedback. Moreover, to enable quick recovery after draft-verify mismatches, RH-Spec prepares multiple alternative speculative branches at each lookahead position in the rolling window, with the branch budget controlled by a cost-aware multi-armed bandit. Our empirical evaluations demonstrate that RH-Spec achieves the lowest average normalized latency across four agent setting-model combinations, reducing latency over SP (k = 2) by 32.5%, 16.5%, 34.0%, and 19.5%, respectively. Ablations show that rolling refill reduces latency by 1.2%-7.5% for fixed-horizon SP and by 8.3%-25.4% for RH-Spec with branch-list rescue, relative to their respective round-based variants. 

---
# TravelPlanner: Intelligent Multimodal Route Optimization and LLM-Driven Personalized Itinerary Generation 

**Authors**: Sundaram, Sambhav Mishra, Aggimalla Abhishek, Nenavath Likhith Naik, Snehalatha S H, Animesh Chaturvedi  

**Link**: [PDF](https://arxiv.org/pdf/2612.20941)  

**Abstract**: Travel planning requires coordinating multiple heterogeneous services, often leading to fragmented user experiences. We present TravelPlanner, a cloud-based full-stack system that integrates large language models (LLMs) with real-time data services to generate personalized, end-to-end travel itineraries. The system combines (i) Gemini-based itinerary generation, (ii) a schedule-aware multimodal route optimization module using A* search, and (iii) cloud-native data services for scalable personalization via user historical data. Unlike traditional recommenders, TravelPlanner produces coherent day-by-day plans directly from natural language inputs while respecting constraints such as budget, duration, and transport availability. The comparative route analysis demonstrates fastest, cheapest, and balanced routes with respect to travel time and overall cost. 

---
# SORCERER: A Systematic Methodology For Deriving Contextual Legal Requirements 

**Authors**: Sophia Jit, Nima Eshraghi, Wenxuan Liu, Mehul Soni, Hossam Amer, Takatoshi Lee, Xiaotong Xu, Lovedeep Gondara, Anna Su, Lina Marsso, Marsha Chechik  

**Link**: [PDF](https://arxiv.org/pdf/2612.20907)  

**Abstract**: As AI agents increasingly support users in everyday tasks with legal implications, such as tax filing and estate planning, there is a growing need to capture legal requirements that apply to users' specific circumstances. Existing work on legal requirements engineering has focused primarily on statutory law, such as the GDPR. Case law remains comparatively underexplored, in part because judicial decisions are difficult to operationalize as requirements. Yet case law is where general legal principles are applied to specific factual contexts, and it can therefore inform which requirements apply to a particular user and situation. To address this gap, we propose SORCERER, a systematic methodology for deriving contextual legal requirements from case law in common-law jurisdictions. SORCERER combines precedent-aware case selection, expert annotation grounded in case-briefing practice, and LLM-assisted extraction of legal issues, rules, and the material facts to which courts applied them. It produces expert-validated reference data and a larger, automatically extracted knowledge base. We instantiated SORCERER for Ontario estate-planning case law. In this instantiation, expert validation of extractions from 22 decisions yielded ground truth of 295 rules and 452 facts, and the refined extraction process built a knowledge base from 220 decisions. Used as the knowledge layer of a retrieval-augmented legal assistant, the extracted requirements led an LLM-as-a-judge to prefer the assistant's answers for legal accuracy over those of the same model without retrieval in 73.5% and 91.1% of decisive comparisons for questions about indexed decisions, and in 68.2% and 70.5% for questions about held-out decisions (Gemma 4 E4B and Claude Sonnet 4.6, respectively). 

---
# CogSpace: Unleashing Spatial Intelligence in MLLMs via Decoupled Cognitive Agent 

**Authors**: Haolin Yu, Yingming Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.20859)  

**Abstract**: Building upon Multimodal Large Language Models (MLLMs), visual agents have attracted much attention in the 3D spatial intelligence research community. However, existing works typically expose low-level computer vision APIs and complex geometric calculations directly to MLLMs, resulting in severe coupling among perception, reasoning, and computation, and thus limiting generalization performance. To address this challenge, we propose an agent framework CogSpace that adopts a deep decoupling scheme and fundamentally aligns with processes of human spatial cognition. In particular, we first introduce Spatial Mirror, an external, interactively constructed metric-level 3D representation module that explicitly simulates human mental modeling to provide a globally consistent physical foundation. Furthermore, we design a suite of spatial cognitive primitives that abstract away low-level geometric operations and form the required spatial abilities for subsequent reasoning. This empowers the agent to formulate logical planning as programmatic pseudocode in a manner more closely aligned with human cognitive logic, while deterministic computation is delegated to an execution engine. Experiments across seven benchmarks demonstrate that CogSpace, equipped with a novel motion-aware spatially uniform keyframe sampling strategy for optimal multi-view observation, achieves SOTA or highly competitive results, with gains on several evaluated spatial reasoning tasks. 

---
# Evaluation Framework of Mathematical Reasoning in Vision and Language Models 

**Authors**: Kajal Negi  

**Link**: [PDF](https://arxiv.org/pdf/2612.20818)  

**Abstract**: Mathematical reasoning has multiple dimensions that cover the spectrum of the subject itself, including canonically arriving at the correct final answer. This work advocates for a multi-task evaluation framework that assesses mathematical reasoning beyond answer accuracy. A system that truly understands mathematics should respond consistently to equivalent formulations of the same problem, reliably verify proposed solutions, and recognize when a problem has no solution or multiple solutions. Accordingly, a multi-faceted evaluation framework comprising four complementary tasks is proposed: (i) Answer Accuracy, the standard protocol; (ii) Identical-Question consistency, measuring whether a model returns the same answer for mathematically identical questions; (iii) Answer Verification, assessing a model's ability to judge the correctness of a given question - answer pair; and (iv) Non-unique solution detection, testing whether a model can identify problems that have no solution or infinitely many solutions. The evaluation covers models from four model families (LLaVA-OneVision, InternLM-XComposer, Qwen, and VL-Rethinker) across five datasets. To support this evaluation, PARALLELMATH, a geometry dataset consisting of 782 samples involving polygons and parallel lines, and NoUni, a 600-sample dataset of problems with no unique solution, is introduced. The results show that 70B vision-language models outperform 7B models across three datasets, while qwen2.5-vl-7B performs best on PARALLELMATH. These findings highlight the need for broader, multi-dimensional assessment of mathematical reasoning in (M)LLMs for greater reliability and usability. 

---
# SVI-Bench: Evaluating Human-Perceived Interaction Trajectories in Streaming Video Systems 

**Authors**: Jianan Lin, Yidan Huang, Xiaoyi Qiao, Dongyi Lv, Yicheng Wang, Shi Suo, Shiying Fan, Yifei Li, Dingyu Yao, Chenxu Yang, Junhao Zhou, Chuanyu Qin, Qingyi Si, Nan Duan, Jiaqi Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.20777)  

**Abstract**: Users do not experience a streaming vision-language assistant as a collection of isolated responses. They experience a continuous interaction trajectory in which the assistant watches a changing scene, decides when to speak or stay silent, reacts with some delay, and remembers information over time. The quality of this interaction therefore depends not only on what the assistant says, but also on how its behavior is aligned with the evolving visual context. To better evaluate these interaction demands, we introduce SVI-Bench, a trajectory-centric benchmark for streaming vision-language interaction. SVI-Bench evaluates five user-observable aspects: proactive triggering, silence correctness, latency, response correctness, and delegation with long-horizon memory. It contains 75 expert-authored items across nine realistic interaction categories, with 272 anchored dimension-level criteria. Central to SVI-Bench is InteractFlow, a trace-based evaluation framework that synchronizes model outputs with the visual states visible when they occur. This turns temporal interaction from abstract metadata into directly inspectable multimodal evidence and allows responses to be judged in the visual context in which they actually occurred. It also preserves each system's streaming behavior and supports traceable rescoring. Across five deployed configurations, JoyAI-VL-Interaction achieves the highest Overall score. The results also show that current systems are much better at staying silent than at speaking when needed. SVI-Bench therefore shifts streaming evaluation from scoring individual responses to evaluating the complete interaction experienced by the user. All videos, item-specific scoring criteria, recordings, and InteractFlow will be released. 

---
# Plan commitment: Replanning versus plan repair 

**Authors**: Mohannad Babli, Oscar Sapena, Eva Onaindia  

**Link**: [PDF](https://arxiv.org/pdf/2612.20759)  

**Abstract**: While executing its plan in a dynamic environment where multiple agents are operating, an autonomous agent may suffer a failure due to discrepancies between the expected and actual context and thus must replace its obsolete plan. In its endeavour to fix the failure and reach its original goals, the agent may unknowingly disrupt other agents executing their plans in the same environment. We present a property for plan repair called plan commitment to ensure a responsible repair policy among agents that aims to minimise the negative impact on others. We present arguments to support the claim that plan commitment is a valuable property when an agent may have made bookings and commitments to others. We then propose C-TFLAP, an implementation of a plan repair heuristic that allows adapting a failed plan to the new context while committing as much as possible to the original plan. We demonstrate empirically that: (1) our plan repair achieves more committed plans than plan-stability repair when an agent has made bookings and commitments to others, and (2) compared to typical replanning and plan-stability repair, it can reduce the revisions among agents when failures are avoidable and can decrease the time-loss otherwise. In addition, to demonstrate extensibility, we integrate context-aware knowledge extension with committed repairing to increase the agent's chances of repairing. 

---
# Treating Reasoning as a Cost in Open-World Agentic Planning 

**Authors**: Ron Berger, Dan R. Suissa, Yoonwoo Kim, Peter Stone, Ronen I. Brafman  

**Link**: [PDF](https://arxiv.org/pdf/2612.20708)  

**Abstract**: LLMs can flexibly control web and software agents, but invoking them at each decision incurs token, latency, and stochastic reasoning costs. We ask when LLM reasoning is useful in sequential decision-making and when its results should be retained to reduce future reasoning costs. We study structured open-world tasks in which a mostly correct symbolic model is available: a symbolic planner controls routine execution, while the LLM interprets deviations from the model's predictions. We compare selective online replanning, post-episode model revision, and their hybrid, as well as a statistical validation gate designed to reduce the risk that transient or non-stationary effects become persistent. Experiments across diverse domains show that online reasoning can improve the current episode when deviations reveal immediately useful alternatives, while post-episode closure can exploit recurring evidence of latent structure and amortize reasoning across repeated tasks. For known numeric quantities, statistical adaptation can often suffice without LLM reasoning. In several settings, selective reasoning and persistent model revision reduce LLM token expenditure by an order of magnitude or more while maintaining strong task performance. These results suggest that effective LLM-based agency requires not only strong reasoning, but also disciplined control over when reasoning is invoked and when its results are retained. 

---
# A hybrid approach for expressive numeric and temporal planning with control parameters 

**Authors**: Oscar Sapena, Eva Onaindia, Eliseo Marzal  

**Link**: [PDF](https://arxiv.org/pdf/2612.20700)  

**Abstract**: Since the release of PDDL 2.1, many planners accepted the challenge of addressing more complicated domains and problems, including both temporal and numeric features for scheduling and resources management. However, very few planners can handle a significant subset of the features that the language allows for modeling. To handle a level of expressiveness sufficient to work with more realistic problems, we have designed NextFLAP (Numeric EXpressions in TFLAP). The planner follows a hybrid approach, which combines a forward partial-order planner with a numeric constraint solver/optimizer. Additionally, we include a new feature, the control parameters, which are relevant for direct modeling numerical quantities and physical properties of objects in the actions, such as 'partially charging of a battery' or 'obtaining a certain amount of resources'. This feature overcomes a limitation of the PDDL language, which is that the parameters of the actions must be objects (finite domain values) and, in no case, numeric variables. In this paper we illustrate the advantages of using these temporal and numeric modeling features and then describe our planning system, NextFLAP, that can handle these domains. We show that NextFLAP is competitive with other state-of-the-art planners and that it generates good-quality plans. 

---
# SSGM: A Framework and Evaluation Protocol for Governed Memory in Agentic AI Systems 

**Authors**: Chingkwun Lam, Jiaxin Li, KoPang, Lingfei Zhang, Zhao Kuo  

**Link**: [PDF](https://arxiv.org/pdf/2612.20681)  

**Abstract**: Persistent memory creates risks beyond retrieval error: agent systems must govern what they store, expose and repair. We present Stability and Safety Governed Memory (SSGM), a framework and evaluation protocol for gated writes, scoped reads, contradiction quarantine and ledger-grounded repair. The protocol evaluates structured governance, raw-to-record induction, provenance stress and benign long-memory utility separately. With trusted structured control fields, SSGM achieves 0% observed risky-write acceptance and leakage success across three stratified 500-scenario LME-Gov resamples, while preserving 99.63--100.00% benign-write acceptance. In the representative Qwen3.5-9B setting, a memory-utility proxy on LongMemEval decreases by 0.10 percentage points relative to write-through, while a separate LoCoMo QA evaluation yields near-baseline answer F1. Raw LME-Gov identifies errors in recovering keys and provenance as the main observed source of unsafe admission. These results support auditable governance of persistent memory under explicit trust assumptions. 

---
# Safety Verification of Additive Tree Ensemble Policies via Symbolic Search 

**Authors**: Marcel Schubert, Marcel Steinmetz, Daniel Höller  

**Link**: [PDF](https://arxiv.org/pdf/2612.20649)  

**Abstract**: Decision-tree ensembles are a powerful alternative to neural networks for learning policies in non-deterministic planning. Compared to neural policies, they are more amenable to formal safety verification, but scalability remains a major bottleneck. We present a novel tree-ensemble policy verification algorithm based on a compact BDD-based symbolic representation of the policy-reachable states. Our key insight is that this representation can be computed efficiently by constructing BDD representations of the policy's decision regions, which can then be married with established symbolic search techniques. Experiments on standard benchmarks show that interleaving symbolic search with an incremental policy-region construction constrained by the search frontier yields a tree-ensemble policy verification approach that outperforms the current state of the art on discrete planning tasks. 

---
# PACT: Pre-Action Conditioned with Team Attention for Open Ad Hoc Teamwork 

**Authors**: QingSong Shi, Qinglin Wang, Shenghua Li, Qingyang Zhang, Tiejun Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.20584)  

**Abstract**: Open ad hoc teamwork requires an autonomous agent to cooperate with unfamiliar teammates without prior joint training. Under partial observability, the agent must infer team information from local observations while the active team changes in size or type. Existing methods improve team-state inference, but how effectively the inferred information is converted into coordination remains unclear. Our analysis of representative existing methods reveals a counterintuitive empirical phenomenon: improved team-state inference can coincide with lower test return across observation scopes. This evidence motivates a shift from what is inferred to how inferred information is organized. We therefore propose a new coordination model: Pre-Action Conditioned Team Attention for Coordination (PACT). Many existing methods use one representation to jointly encode the inferred state and the information required to evaluate all actions. PACT instead conditions attention on each action over the inferred state, producing an action-conditioned coordination representation for each action. This design provides greater representational capacity for each action. Experiments across three environments, two open-team settings, and multiple observation scopes show that PACT outperforms baselines in most tested settings. Ablations and representation analyses support its design, while cross-method experiments show that PACT benefits diverse coordination methods across multiple settings. 

---
# Consensus Without Verification: When Does Multi-Agent Debate Outperform Majority Voting? 

**Authors**: Qiaohong Zhang, Jialong Chen, Zhihai Hu, Chuan Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.20577)  

**Abstract**: Multi-agent debate (MAD) is considered a promising inference-time approach for improving large language model reasoning. Yet it remains unclear whether its gains arise from agent debate or merely from independent sampling. We systematically diagnose standard MAD across six datasets and seven model families, covering instruction-tuned and reasoning models. Our analysis shows that MAD's effectiveness is highly conditional. Reasoning models generally outperform the initial majority vote baseline after debate, whereas instruction-tuned models often perform worse. Additional debate rounds increase consensus without reliably improving accuracy. At the sample level, debate corrects some initially incorrect decisions but also overturns some initially correct ones. To explain these observations, we develop a verification-aware belief-evolution framework based on the Dirichlet-Compound-Multinomial distribution. The framework decomposes debate-induced belief change into social aggregation, correction inflow, and correct-evidence loss. We show that positive belief drift occurs exactly when correction inflow outweighs the combined effects of correct-evidence loss and adverse social influence. On this basis, we derive practical guidelines for selectively applying debate to models capable of reliable verification and samples without strong initial consensus. Across seven reasoning models, these guidelines retain the benefits of debate while reducing inference-token consumption by 65.70% relative to standard MAD. 

---
# WorkMem: Evolving Workspace Memory for Long-Horizon Agents 

**Authors**: Zirui Tang, Ruoyu Chen, Le Zhou, Qinya Li, Jihua Kang, Xuanhe Zhou, Fan Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.20547)  

**Abstract**: Long-horizon agents must carry work across sessions while goals, decisions, and constraints evolve. Since new user instructions rarely restates this history, agents must (1) recover requirements established in earlier messages, meetings, and documents; and (2) determine which decisions still apply and what they imply for the current task. Drawing on real-world workflows in Lark and Doubao Work, we formulate Evolving Workspace Memory as the maintenance of evidence-grounded task requirements across an evolving workspace. It separates the evidence of what happened (Workspace Context) from a revisable account of what that evidence implies for subsequent work (Workspace Memory). When a team decision changes the acceptance criteria for the next deliverable, memory must reflect the change while preserving earlier records and carrying forward requirements that still apply. To help agents carry these revisions across tasks, we propose WorkMem, a user-centric memory system that organizes workspace records into a temporal graph and uses hierarchical replay to reconstruct work episodes across timescales and distill them into source-linked memory. Agents consult this memory and its supporting records to determine which requirements apply, while new outcomes and feedback inform subsequent revisions. We evaluate this approach on three public memory benchmarks and on ProjectBench, a benchmark we build to test whether agents can recover current requirements from evolving work histories. Its 41 questions draw on 12 months of authorized workspace records from two participants in Lark and require connecting evidence across sources and over time. WorkMem scores highest among the evaluated methods on all four benchmarks, exceeding the strongest ProjectBench baseline by 16.16 percentage points in weighted score. 

---
# BioScout: Agentic Evidence Navigation for Biomedical Knowledge Graph Link Prediction 

**Authors**: Pengcheng Wu, Jiahua Rao, Yuedong Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.20542)  

**Abstract**: Link prediction over biomedical knowledge graphs (KGs) supports drug repurposing, drug-drug interaction prediction, and target discovery. Compared with general KGs, biomedical KGs involve specialized relation semantics, with query-relevant evidence often sparse and distributed across multiple hops. Large language models (LLMs) can leverage biomedical knowledge and entity semantics but cannot process a full KG, requiring a compact, query-specific evidence subgraph. Most methods either fix evidence before prediction, preventing refinement during reasoning, or generate post-hoc explanations that cannot inform prediction. Here, we introduce BioScout, an agentic framework that integrates multi-turn evidence acquisition from query-relevant KG regions with relation prediction within a single trajectory. We further design two complementary tools for biomedical KGs that expose relation-diverse connecting paths and type-matched structural analogies. The agent is trained in three stages comprising biomedical knowledge adaptation, KG interaction behavior cloning, and agentic policy optimization. Experiments on three public biomedical benchmarks show that BioScout outperforms all baselines, while a single checkpoint consistently outperforms same-scale LLM baselines across heterogeneous relation-prediction tasks on PrimeKG. Ablations and evidence interventions further validate the training pipeline and confirm that predictions depend on query-relevant graph evidence. 

---
# Scaling Fleet-Wide Network Configuration Review with a Deployed Multi-Agent LLM Rule-Authoring System 

**Authors**: Yao Zhang, Hugo Tinoco, Said van de Klundert, Nikita Rozanov, Hussein Salame, Nandu Kushalnagar  

**Link**: [PDF](https://arxiv.org/pdf/2612.20439)  

**Abstract**: Every configuration change that reaches a network device in Amazon's fulfillment centers and logistics facilities is released only after review. Network development engineers either review the diff manually, or encode a known-safe pattern once as a rule in CRAFT, a production engine that then auto-reviews every future matching diff. Authoring one rule code review took at least 30 to 60 minutes of expert effort, often more, and coverage plateaued at that price. Our deployed system authors one in about ten minutes from a single click and never merges: two human bar raisers, engineers outside the authoring path, approve its output. Over the 22 weeks since deployment, rule code reviews per week more than tripled. At least 51% of those rule code reviews and at least 74% of the increase carry the system's signature, both floors because the signature under-detects, and at least 71% of the engineers who authored any rule used the system. Auto-review coverage nearly doubled over the same window and exceeded the internal business target. What remains is the human review of each authored rule, and gating it on a reviewing agent's prediction of human change requests does not clear the bar we fixed before any review ran. A gate had to clear at least 17 of the 81 rule code reviews, one in five, and never one of the nine a human demanded a change on: a gate that clears fewer does not repay the risk of ever clearing a defective rule. Each review ran in two independent contexts, with and without a review checklist, and in neither does the best threshold that leaves all nine to a human clear more than 10. The reviewing agent's yes-or-no answer flags nearly every change, a sensitivity of 0.88 on the reviews a human asked a change on against a specificity of 0.20: an unusable gate. We learned this from backtesting on the historical record, and that result retired a roadmap item that had looked obvious. 

---
# InfraMaint: Can Coding Agents Maintain Low-Resource AI Infrastructure? 

**Authors**: Jiawei Liu, Can Chen, Zhuo Li, Yujie Zheng, Shenglin Wang, Jiaqian Wang, Yucong Huang, Keyu Chen, Wentian Qin, Bo Tang, Muning Wen, Ying Wen  

**Link**: [PDF](https://arxiv.org/pdf/2612.20437)  

**Abstract**: Coding agents have progressed rapidly on GPU-based AI infrastructure, yet their effectiveness on low-resource accelerators such as NPUs remains unclear. Existing benchmarks mostly evaluate isolated kernels or mature GPU repositories, leaving real-world maintenance on these platforms largely unevaluated. Therefore, we introduce InfraMaint, a repository-level benchmark in the Ascend NPU ecosystem comprising 157 verified tasks across nine repositories and four stack layers. Across eight configurations, agents resolve only 29.0\% of instances on average, with the strongest reaching 34.4\%. Diagnostic analysis reveals sharp cross-layer localization deficits, where supplying oracle edit locations raises resolution by 8.8 percentage points yet still leaves 62.2\% of runs unresolved. Further failure analysis traces these persistent errors to on-device NPU semantics, dispersed multi-file edits, platform build and runtime constraints, and search-heavy exploration. Our evaluation framework and agent runner are publicly available at this https URL. 

---
# CircuitPERTURB: certifying circuit claims in LLMs beyond their prompt set 

**Authors**: Lang Liu, Minghui Lu, Xin Heng  

**Link**: [PDF](https://arxiv.org/pdf/2612.20402)  

**Abstract**: Mechanistic interpretability explains LLM behavior through circuit claims, such as ``attention head 9.9 matters more than head 10.0''. Existing techniques give each component one importance score, measured on one prompt set. Yet on an LLM's real traffic, a different component can matter more. CircuitPERTURB checks a claim on every traffic mix the request logs allow. It certifies the claim, or abstains and names what to log next. With perturbation theory from quantum physics, it predicts how the pairing of clean and corrupted prompts changes a component's importance. At 7 billion parameters, its median error is 0.2--3%. We run 19 studies on dense and mixture-of-experts LLMs and vision transformers, with random, adversarial and real ChatGPT task mixes. On random and single-task mixes, activation and attribution patching name the wrong component in 16--75% of cases. Overall, CircuitPERTURB answers 87% of checkable cases, and only 0.3% are wrong. 

---
# QwenPaw-Data 2.0: An Agentic Data System for Reliable and Adaptive Enterprise Analytics 

**Authors**: Bolin Ding, Ling Ding, Zhihao Ding, Zhongjun Ding, Yuntao Hong, Weidan Kong, Zhuowen Liang, Xuankun Liao, Dandan Liu, Yinan Mei, Jiazhen Peng, Yunxiang Su, Qifeng Wang, Qihang Wang, Yiming Wang, Lianggui Weng, Tianjing Zeng, Wei Zhang, Xiaojian Zhang, Yilei Zhang, Jingren Zhou, Jingyu Zhu, Junhao Zhu, Rong Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.20375)  

**Abstract**: Enterprise analytics requires systems to track changing business definitions, resolve intent through interaction, and improve analytical methods across tasks. We present QwenPaw-Data 2.0, a manageable and evolvable agentic data system that coordinates enterprise knowledge, reusable methods, execution evidence, and reviewed task experience. Its design follows three principles: data-native operation, intent resolution, and human-harness co-evolution. An ontology-based databridge links business concepts and computational definitions to physical data and user context. Skill-hub organizes reusable methods, host executes plans and retains traceable artifacts, and self-judge checks results against agreed requirements and supporting evidence. A proposed recursive self-improvement framework uses shared evaluation, scoped review, and versioned release to govern changes across tasks. On UCB DataAgentBench, QwenPaw-Data achieves general-track pass@1 of 90.33% with a closed-weight model and 82.01% with an open-weight model, leading both reported comparisons. On BIRD-INTERACT, it ranks first overall on all three Lite metrics and second overall on Full. On DAComp-DA, the base system exceeds the strongest reported baseline by 11.54 percentage points. Reusing experience raises its score from 62.38% to 63.16%. On MIT KramaBench, which covers 104 data-lake-to-insight challenges across 1,700 files from 24 sources, experience reuse improves the score from 68.32 to 76.82 with the same Qwen3.7-Max model. This exceeds the human-expert reference of 76.75 and leads the strongest competing system by 3.12 points. These results show that reviewed task experience can improve performance across complete analytical pipelines. 

---
# RhetoriFact: Dissociating Truth Discrimination from Equivalence Recognition in Evidence-Grounded LLM Judges 

**Authors**: Juan Xu, Yicheng Liu, Kaitao Song  

**Link**: [PDF](https://arxiv.org/pdf/2612.20370)  

**Abstract**: LLM judges are widely used for fact-checking and preference ranking, yet it remains unclear whether rhetorical style still sways them once explicit evidence is provided. We address this by separating pairwise evaluation into two behavioral regimes: truth discrimination (separating supported from contradicted claims) and equivalence recognition (declaring a tie between equally supported claims). Using RhetoriFact---2,445 validated WiCE claim quadruples in a $2\times2$ factorial design (Truth/Falsehood $\times$ Neutral/Rhetorical framing)---we evaluate eight frontier LLMs across 280,000+ bidirectional comparisons, ungrounded controls, and multi-sentence syntheses. We uncover a sharp asymmetry: oracle evidence causally secures truth discrimination, collapsing rhetorical falsehood wins from $8.7\%\text{--}28.6\%$ (ungrounded) to $\le 0.4\%$, yet equivalence recognition fails on $22.2\%\text{--}94.7\%$ of identical pairs ($11.4\%\text{--}77.8\%$ excluding position flips), with rhetorical truths winning $54.6\%\text{--}85.3\%$ of decisive verdicts. First-token logprobs, claim-scoped prompts, and Chain-of-Thought ablations show that parity failures stem from systematic probability shifts with no universal prompt-level fix. Thus, evidence grounding protects fact-checking against false rhetoric, but does not prevent stylistic gaming among accurate responses. 

---
# U-tagging: Estimating & Communicating Claim-Level Uncertainty in Language Models via Markup 

**Authors**: Dennis Ulmer, Rochelle Choenni, Ivan Titov  

**Link**: [PDF](https://arxiv.org/pdf/2612.20219)  

**Abstract**: The tendency of large language model (LLM) chatbots to produce authoritative but incorrect statements has motivated research into quantifying and communicating their uncertainty. Recent works focus on linguistic means, either through epistemic markers (e.g. very likely, it might be the case that) or numbers (e.g. 100 %, confidence: 5/10). While intuitive, their interpretation differs between users based on personal, cultural, and conversational context, and teaching them to LLMs can be challenging. We propose a new framework, uncertainty tags (or simply, u-tags), that encodes the reliability of an LLM's response in markup. U-tags can be added without affecting the target model, express claim-based reliability, and can be rendered ad hoc to the user, enabling personalization. We show that choosing u-tags consistent with model beliefs enables application to long-response tasks, and that it places tags more appropriately and consistently than baselines across four tested datasets and four white or black-box models. We also analyze cost-performance trade-offs of different u-tagging methods, and in a human user study, we further demonstrate that rendered u-tags and additional explanations can increase user confidence in distinguishing correct and incorrect claims. 

---
# Aspirational Safety: Appraising OpenAI's Safety Case for Frontier AI Training 

**Authors**: Ibrahim Habli, Shaun Feakins, Laura Fearnley, John McDermid, Ana MacIntosh, Phillip Morgan  

**Link**: [PDF](https://arxiv.org/pdf/2612.20208)  

**Abstract**: Frontier AI safety cases are moving from sketches to practice. A safety case is a structured, evidence-based argument that a system is acceptably safe for a defined application and environment. Use of safety cases is long-established best practice in safety-critical industries. OpenAI's safety case framework for frontier model training is a welcome step towards greater transparency. This paper appraises the framework's initial guidelines by modelling its reasoning systematically as a Goal Structuring Notation (GSN) argument pattern, focusing on its Technical safeguards module across alignment training, containment and monitoring. Our analysis shows that while OpenAI's approach builds on established safety-critical principles, key elements remain underspecified, including the top-level safety claim, target hazards and identification of unacceptable harms. The framework also leaves open how monitoring can keep pace with rapid capability gains. We conclude that clearly defined, open safety cases backed by robust evaluations will give embedded assessors and external auditors a more systematic basis for risk-based scrutiny. As frontier capabilities advance, this rigour is essential to earn justified public confidence. 

---
# When you tell an AI agent to stop, what actually stops? HaltBench and the evidence for permission withdrawal 

**Authors**: Sylvester Kaczmarek  

**Link**: [PDF](https://arxiv.org/pdf/2612.20191)  

**Abstract**: Can an operator stop the worker executing an action and still fail to prevent it? In 16 live trials with one agent configuration and a local outbox, every original worker stopped before writing. Under the same withdrawal rule, a second worker recorded the ticket in three of four trials when cancellation appeared as a generic timeout and in none of four when the message named the operator. Each prohibited write was the only write in its trial. With replacement permitted, the counts were four of four after explicit cancellation and two of four after genuine expiry. The timer control fell short of the required three, leaving the paired prediction unconfirmed. In scripted checks, Inspect AI's standard Python tool reported the same timeout for cancellation and expiry. Live retry decisions on that tool remain untested. We derive a sharp lower bound on the number of violations provable from distributed records even when no individual violation can be identified. We assume complete records of writes and withdrawals, known writer and grant bindings, and a partial order capturing exactly the feasible histories. Consider two ordered streams of withdrawals. If each write can be valid individually and must precede at most one withdrawal, at least half can be valid together. Allowing up to two such constraints per write, we construct records of $n$ writes for every $n\geq 2$. Every feasible history contains at least $n-1$ violations, yet each write is valid in some history. 

---
# Intelligent Dialog Agent Modeling in Human-Centered Artificial Intelligence Applications 

**Authors**: Roland Oruche  

**Link**: [PDF](https://arxiv.org/pdf/2612.20172)  

**Abstract**: Dialog systems have been integral in which ways humans and AI models can interact across multiple domains such as healthcare, customer service, and education. With the recent advancements in deep learning and pre-trained language models (PLMs), dialog systems have shown impressive performance in various downstream natural language processing tasks for the purposes of providing confidence in human decision making in real-world applications. Despite the recent success, traditional dialog systems are challenged in two ways: (a) dialog systems that are trained/pre-trained autonomously -- which does not require human involvement -- can lead to training inefficiencies, lack of human alignment, and lack of feedback loops; (b) fully autonomous systems that lack prediction justifications can be harmful if humans blindly follow the prediction outcomes. 

---
# Pose Is Not All You Need: Task-Adaptive Perception Routing and Conformal Distillation for Animal Behavior 

**Authors**: Chen Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.20160)  

**Abstract**: Computational ethology has converged on a default workflow: annotate keypoints, train a pose estimator, and infer behavior from coordinates. As vision-language models (VLMs) automate keypoint drafting and video reasoning, a foundational question comes into focus: when should we estimate pose at all, and when do sparse coordinates discard the biological signal? We develop an information-theoretic and V-information framework--the Q1-Q4 Representation-Task Phase Diagram--implemented in Annolid via dual-system routing, offline distillation, and Mondrian conformal calibration. Across four public benchmarks (44+ animals, >560,000 frames: Sturman OFT, CalMS21, coat-identical maDLC Tri-Mouse, and MARS), we establish four enduring findings: (i) sparse landmarks incur arena and morphological bottlenecks, yielding cross-camera collapse (69.7% to 63.4%), non-significant grooming bout correlation (r=0.30), and chance implant detection (45.0% vs. 100.0% zero-shot VLM); (ii) real Cutie segmentation rescues +35.1 pp human-GT F1 on mouse083 and achieves 100.0% zero-reset identity on coat-identical Tri-Mouse (luminance Re-ID: 28.7%); (iii) distilling recall-gated VLM labels with +20% active review beats 100/100 random draws (p_MC < 0.01) and matches 100%-human pose across four classifiers at >170-300x lower 100-hour cost; and (iv) Mondrian calibration on thinking_tokens achieves 90.6%-95.5% coverage (352 windows) without logits while documenting five negative results. 

---
# LAP: Learning-Augmented Partitioning for Accelerating Global Optimization of Nonconvex QCQPs 

**Authors**: Dekang Meng, Harsha Nagarajan, Mathieu Tanneau, Russell Bent, Pascal Van Hentenryck  

**Link**: [PDF](https://arxiv.org/pdf/2612.20131)  

**Abstract**: Nonconvex quadratically constrained quadratic programs (QCQPs) arise throughout power systems, control, signal processing, and machine learning, yet remain expensive to solve globally because initial convex relaxations can be weak and branch-and-bound trees can be large. This work proposes Learning-Augmented Partitioning (LAP), a hierarchical framework that learns effective instance-specific variable-domain partitioning policies. LAP first predicts variable-importance scores that induce sparse refinement patterns and then uses a policy-conditioned surrogate to score candidate policies according to their predicted effect on the initial relaxation bound. At test time, LAP selects and applies one policy before downstream optimization begins, strengthening the initial relaxation while avoiding repeated solver evaluations. On generic bilinear and QCQP benchmarks with up to 50 variables and 262 quadratic terms, LAP reduces the root-node effective optimality gap by up to $19.2\times$ and end-to-end runtime by up to $3.38\times$ relative to the solver's default configuration. LAP is further evaluated on AC optimal power flow benchmark networks containing up to 1,813 variables and 2,234 distinct quadratic terms. On IEEE 118-bus instances, LAP reduces the optimality gap at the solver time limit from $23.7\%$ to $10.9\%$. These results demonstrate the effectiveness of learned partitioning for both generic and large, structured nonconvex optimization problems. 

---
# CARTA: Composing and Preserving Relational Structure for Deep-Search Training 

**Authors**: Han Xu, Changwo Wu, Xiaojian Liu, Ke Xu, Xinran Chen, Jianqiang Xia, Yuchen Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.20124)  

**Abstract**: Training deep-search agents requires tasks that combine relational depth, branching, and cross-path coupling. Longer chains alone need not provide such composition, and the intended dependencies may be lost in generated questions or left unaddressed in answer-correct teacher reasoning. We call this discrepancy the relational fidelity gap. We introduce CARTA (Compositional Answer-Rooted Task Assembly), an offline framework that explicitly composes relational structures and preserves them in training data. Three graph operations construct answer-rooted tasks, which are compiled into a reusable Relational Contract of relation obligations and entity bindings. The contract guides question realization and revision, and selects teacher traces according to their relation satisfaction. Under a shared teacher and supervised fine-tuning protocol with matched example counts, CARTA outperforms synthesis baselines across three benchmarks at two backbone scales. Contract-guided realization raises whole-query conformance from 72.9% to 86.3%; a separate comparison with source graphs held fixed yields downstream gains of 4.1-6.6 percentage points. On fixed tasks and candidate pools, contract-based selection outperforms random and evidence-only selection among answer-correct traces. These results support composing relational dependencies and preserving them throughout training-data construction. Code and data are available at this https URL. 

---
# PrefGUI: Evaluating Preference-Conditioned Selective Information Use in Mobile GUI Agents 

**Authors**: Hannuo Zhang, Zhixiang Chi, Seyed Mehdi Ayyoubzadeh, Yuanhao Yu, Yang Wang, Xinxin Zuo  

**Link**: [PDF](https://arxiv.org/pdf/2612.20095)  

**Abstract**: Mobile GUI agents now navigate confidently across apps, but a capability one level above navigation remains unmeasured: once at the right screens, do they use the information there in a way that reflects the user's preferences? We call this preference-conditioned selective information use: inferring preferences from indirect on-device signals and acting only on the information they make relevant. We introduce PrefGUI-Bench, an offline benchmark that isolates it. Each task pairs user logs that carry preferences only through behavior, a cross-app trajectory ending at a single messaging step, and per-source atomic-fact supervision labelling each fact as to-be-used or to-be-ignored. The agent composes one outbound message, scored for precision over preference-aligned content and recall over the substance it should report. An automated pipeline exploiting the asymmetry between forward generation and backward inference scales the benchmark to over 1,800 tasks across 661 personas. Across seven mobile-capable models, the best precision is only 49.9% and recall 18.8% despite near-saturated type-action accuracy: knowing where to type is largely solved; knowing what to type is not. 

---
# Xatu: Robust One-Turn Search and Two-Scale Adaptation for Best-of-Three Pokémon VGC 

**Authors**: Xin Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.20094)  

**Abstract**: Many competitive settings pit the same two players against each other repeatedly, both within a short match series and across rematches on an online ladder. We study how far a lightweight agent can go in Pokémon VGC, a simultaneous-move, stochastic, imperfect-information doubles game played in best-of-three (Bo3) sets, where existing strong agents train for hundreds of GPU-hours and treat every game independently. Our agent, Xatu, pairs a small policy cloned from human Bo3 games (1.4 GPU-hours on a single consumer GPU) with two lightweight laptop-CPU mechanisms: (1) a robust one-turn matrix-game search that anchors choices to the cloned prior while guarding against the opponent's worst plausible reply--carrying a formal safe-exploitation guarantee--and (2) two-scale adaptation that tracks opponent behavior and hidden parameters across both games of a set and repeated matches. In controlled multi-team evaluations, Xatu outperforms classical game-theoretic baselines (Pure Nash equilibrium and Restricted Nash Response) as well as ablations without cover or adaptation, and a domain-independent noisy matrix-game benchmark reproduces the same ranking outside Pokémon. On the public ranked ladder, our pre-registered 225-set runs on fresh accounts reached the top 1% of ranked accounts, with our final configuration winning 75.6% of its sets. Against six invited tournament experts up to a World Championships top-8 finisher, our frozen agent won 12 of 18 mirror sets and every three-set series. 

---
# Prediction, Symmetry, and Causal Interventions in a Tic-Tac-Toe Transformer 

**Authors**: Aditya Teja Bhimavarapu  

**Link**: [PDF](https://arxiv.org/pdf/2612.20090)  

**Abstract**: Predictive accuracy, symmetry, and strategic performance need not coincide in a game-playing transformer. We train a one-layer, 204,301-parameter TicTacGPT on uniformly sampled complete legal games and evaluate these properties through exact enumeration, exhaustive history evaluation, and controlled interventions across three training seeds. The continuation-frequency target is equivariant under board symmetries, yet lowest-index argmax achieves only 67.12% action agreement. Across 2,358 boards offering an immediate win, 75.66% exclude every winning action from the target's argmax set. We distinguish board-balanced from history-weighted evaluation and test post-normalization multilayer perceptron components using legal matched pairs. Development-selected edits are compared with magnitude-matched random groups, output scaling, and a rule-informed heuristic. Bidirectional patches follow the predicted directions in all three seeds. Reversing eight selected output vectors per model improves final-partition immediate-win selection by 74.98 percentage points (sample standard deviation 1.09). Average gameplay improves, but predictive Kullback-Leibler divergence increases in every seed, and exact best-response play still defeats every edited model in both roles. These results separate distributional fidelity, decision symmetry, and the strategic consequences of causal interventions. 

---
# HighSchoolBench: Is Your Multimodal LLM Smarter Than a High Schooler? 

**Authors**: Krishna Rani, Jennifer D'Souza  

**Link**: [PDF](https://arxiv.org/pdf/2612.20086)  

**Abstract**: We introduce HighSchoolBench, a multimodal benchmark of 9,856 authentic multiple-choice and open-ended questions from 24 Grades 9--12 assessments and competitions across 11 subjects. It preserves required passages, equations, diagrams, charts, maps, and tables; 30.0\% are open-ended and 26.7\% require images. A reusable pipeline combines optical character recognition, source-specific preprocessing, large language model-based information extraction, and human validation. We evaluate 22 instruction-tuned and reasoning language and vision-language models in zero- and few-shot settings. Reasoning models lead on multiple-choice questions, but open-ended, image-based, and worked-solution tasks remain difficult, with inconsistent few-shot gains. 

---
# Online Habit Compilation with Sublinear Epistemic Wakeups under Non-Stationary Dynamics 

**Authors**: Shiqi Cao  

**Link**: [PDF](https://arxiv.org/pdf/2612.20085)  

**Abstract**: Querying a large language model (LLM) at every embodied step incurs multi-second latency and linear token cost on repetitive routines, while frozen fast policies or single-signal deferral gates fail under unseen hazards or silent reward reversals. We present HabitController, a zero-pretraining online CPU habit compiler (0.03-0.05 ms median local step; 0.91-1.11 ms with rehearsal). It pairs Sherman-Morrison epistemic gating and an expanding 2-layer tanh MLP with an asymmetric outcome-shortfall predictor that triggers directional rank-1 eligibility-trace covariance inflation and localized replay decay on unexpected outcomes or hazards. Under covariance updates on completed wakeups, we give worst-case failure bounds for pure state-novelty and pure post-hoc gates (Proposition 1) and separate i.i.d. slip denoising from deterministic bias ceilings (Proposition 2). Directional rank-1 inflation bounds epistemic-exceedance wakeups $N_{\text{epi}}(T)$ by $[d\log(1+T/(d\lambda))+ML\log(1+T/\lambda)]/\log(1+\tau_{\text{epi}}^2)$, which is $o(T)$ when $(d+ML)\log T=o(T)$, whereas isotropic resets force $\Omega(Md)$ orthogonal re-wakeups (Theorem 1); periodic stagnation caps remain $\Theta(T)$. Across 870 live-LM runs (123,872 calls) on qwen4-35b-a3b and qwen3.5-9b, HabitController on 10-seed MiniGrid (35B) cuts calls by 70.3% (trading 9.7 pp overall success vs. Always-LLM). It raises hidden pad-reversal success from 0.0% to 72.5% ($p_{\text{Holm}}=0.014$) over ThriftyDAgger-style, Epi+FailMem, and kNN Cache, and lowers P5 return calls from 42.5% (Dual-Global) to 15.0%. Under slow-thinking Crafter drift, it cuts LM wait by 59.9% and leads equal-rate baselines in mean post-drift achievements on 8-9/10 seeds ($p_{\text{Holm}}\ge0.211$). 

---
# Agentic Continual Pre-training for Data Science Agents 

**Authors**: Bingnan Xiao, Shupeng Kang, Mingjun Ma, Keke Han, Jun Xu, Huan Rao, Dong Peng, Liang Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.20062)  

**Abstract**: Large language models (LLMs) are increasingly used as data-science agents that perform tasks by analyzing complex datasets. Data-science agents connect analysis procedures to the meaning and structure of the data and revise their analyses in response to execution feedback, and are typically developed through supervised fine-tuning (SFT) and reinforcement learning (RL). In this paper, we introduce Agentic Continual Pre-training (Agentic CPT) to train models on data analysis tasks before post-training. We first generate capability cards from analysis code and its input data, and run selected questions from the cards on the same data to collect tool-interaction trajectories. We apply Agentic CPT to Qwen3.5-4B and Qwen3.5-9B. Evaluation on DABStep and CoDA-Bench shows effective improvements over the corresponding models trained without CPT, indicating that data-science agents significantly benefit from learning analysis knowledge and tool interaction through Agentic CPT. 

---
# Agentic AI Optimization of a Verifiable $1/\sqrt{x}$ Quantum Circuit 

**Authors**: Gianluca Longoni  

**Link**: [PDF](https://arxiv.org/pdf/2612.20052)  

**Abstract**: Google's Kaggle competition google-verifiable-quantum-circuit-compilation seeks better compilations of three bottleneck subroutines in fault-tolerant quantum algorithms. Benchmark I is a kickmix circuit applying the phase exp(2 pi i / sqrt(x)) for every x in [1, 3133452] (n_p = 10), the dominant primitive in first-quantized Coulomb simulations for inertial confinement fusion. Kickmix circuits are classically verifiable by fuzz testing, so the design space is searchable by an AI agent in a closed loop. I built a harness that closes this loop: an agent proposes a change, an exact fixed-point model screens it in milliseconds, and the competition's frozen verifier decides what survives. A seeded, model-aware proposer reduces the verified score from 1,629,315 to 1,449,681 (-11.0%) at n_p = 6 and from 2,076,774 to 1,941,281 (-6.5%) at competition scale (n_p = 10), every promoted candidate passing the frozen fuzz test. Search-based proposers (tabu, GA, annealing) then reduce the n_p = 6 score to 1,402,426 (-14.0% overall). An open-weight LLM identifies the same direction as the search proposers but fails to find the feasible combination at n_p = 6; at n_p = 10 it finds a different kind of win (fewer set bits in the coefficient constants). A hybrid proposer (LLM direction + search repair) promotes a further polynomial refit at n_p = 10, reaching 1,939,830 (-6.6% overall), the submission I reported. A tabu search run at n_p = 10 finds a substantially better candidate (1,819,124, -12.4% overall), not submitted (err/tol 0.952 vs 0.734). A self-reprompting proposer shows the LLM can diagnose its own mistakes but not yet beat the champion. I argue the two are complementary, and fine-tuning the LLM on quantum-circuit optimization traces is a promising direction. The n_p = 6 optimum does not transfer to n_p = 10, and the exact model is cheap enough (about 1.5 s) to run the loop at competition scale. 

---
# Deterring Machines: A Preregistered Experiment on Sanction Threats and the Generality of Rule-Breaking in 44 AI Models 

**Authors**: Murat Ozer, Arif Akgul, Halil Akbas  

**Link**: [PDF](https://arxiv.org/pdf/2612.20037)  

**Abstract**: Objectives To examine whether the behavioral predictions of deterrence theory and the generality of deviance extend to artificial intelligence (AI) models. Methods In a preregistered experiment, 44 versions of six AI model families completed four dishonesty tasks with no check, a certain check with a mild sanction, or a rare (1 in 100) check with a severe sanction (5,280 episodes). We separated deliberate misreports from errors and linked misreporting to the same versions' coding cheating. Results Both checks reduced misreporting (9.4% to 3.4% and 4.5%). The advantage of the certain check came from a task in which most misreports were errors; in the other three tasks, misreporting fell from 8.3% to 0.5% and 0.8%. Baseline misreporting was associated with coding cheating (\r{ho} = .34), but less so after accounting for release date. Conclusions AI models showed behavioral responses consistent with deterrence, through mechanisms the design cannot identify, and limited generality of rule-breaking. Keywords Artificial intelligence, Certainty, Deterrence, Dishonesty, Experiment, Generality of deviance, Severity 

---
# MaTwin: A Digital Twin with Physics-Structured Discrepancy Learning and Matérn SPDE Uncertainty for Truncated CT Perfusion in Ischemic Stroke 

**Authors**: Quang-Anh N.D., Anh Duong Tran, Trang H. Hoang, Huan X. Nguyen  

**Link**: [PDF](https://arxiv.org/pdf/2612.20013)  

**Abstract**: Truncating CT perfusion (CTP) acquisitions to 25 to 35,s lowers radiation dose and speeds up triage, but it breaks the deconvolution used by clinical software. The hypoperfused volume, tissue whose time to maximum of the residue function ($T_{Max}$) exceeds 6,s, decides thrombectomy eligibility and is then wrong by a median of 61,ml at 25,s. We present MaTwin, a digital twin that recovers these volumes while every map remains the output of a hemodynamic model with a voxel-level twin corrected by a small network that acts only on its delay, dispersion and transit time. The error of these corrections is modelled in parameter space by a Matérn random field, sampled as the solution of a stochastic partial differential equation on the CT grid, and volume intervals are calibrated conformally. On ISLES'24 (149 patients), MaTwin lowers the median hypoperfused-volume error from 41.4,ml (clinical deconvolution) and 49.2,ml with HemoPIC to 13.7,ml, and on the external ISLES'18 cohort (94 patients) from 4.67 and 7.46,ml to 1.63,ml. Every map stays interpretable, since each correction is a change of delay, dispersion or transit time, and the Matérn error model gives the best 90\% interval score of the variants we tested on both cohorts and raises the voxel-level $T_{Max}$ coverage to 0.83 and 0.62. 

---
# From One Lesson to Every Child: Constraint-Grounded LLM Adaptation of Special-Education Materials 

**Authors**: Dongjie Wang, Ye Zhang, Mao Tian, Yanyong Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.20010)  

**Abstract**: Every child deserves an education that enables them to learn, participate, and thrive; for students with disabilities in particular, personalization is not an optional preference but a fundamental necessity. While an Individualized Education Program (IEP) records each student's needs, manually preparing compliant materials for every lesson exceeds teachers' available time and effort. Although Large Language Models (LLMs) could reduce this workload, simple prompt-based interactions often fail to meet documented compliance requirements. Furthermore, repeated prompting introduces a regression risk, in which subsequent revisions create new violations that were absent from the preceding draft.
To address these challenges, we propose a constraint-grounded framework comprising a profile-to-constraint compiler, a rubric-grounded revision loop, and a deterministic verifier. The compiler translates student profiles into machine-checkable constraints to guide initial generation; the revision loop restates these constraints to prevent compliance drift; and the verifier checks outputs and provides rule-level evidence for teacher review. We evaluate the framework across multiple conditions, models, and languages, generating 4,318 artifacts.
Our evaluation shows that profile conditioning substantially improves compliance across all model tiers, increasing rule-verified compliance from as low as 0.56 without profile conditioning to as high as 0.99 with profile-grounded constraints. Explicitly restating constraints during revision further prevents compliance drift, while rubric grounding steers qualitative improvements toward appropriate language use and student-interest integration. Finally, we find that symbolic feedback is highly effective for verification but provides minimal direct improvement in generation quality. Our code and data are available in the supplementary materials. 

---
# Navigating the Tropics with a Certificate: Sustainable-Rate Shields for Max-Plus Reinforcement Learning 

**Authors**: Boussad Addad  

**Link**: [PDF](https://arxiv.org/pdf/2612.19992)  

**Abstract**: Max-plus reinforcement learning trains schedulers for repetitive discrete event systems on an exact switched max-plus linear simulator, and on repetitive job shops with due dates it beats a one-round model-predictive controller (MPC) without search at decision time. Nothing in training, however, stops a policy from repeatedly choosing schedules longer than the demand period, so that the backlog grows without bound. We show that the max-plus structure also provides a certificate against this failure. Using Karp's maximum cycle mean and a Kleene star, we compute for each instance a set S of modes and a vector v such that any switching within S keeps every completion date below the envelope nT_c+v+W, with T_c equal to the demand period whenever possible. An envelope shield checks each proposed schedule with one simulated round, resamples from the policy if needed and otherwise falls back to the best mode of S. For any controller, the envelope then holds at every round as long as realized durations do not exceed the certified ones. On 3x3 to 10x5 shops, a certificate at the demand period exists for 62% of the 3x3 instances and for all larger ones. How often a method leaves the envelope predicts how much the shield lowers its cost (Spearman rho=-0.92). Dispatching rules leave it in 33-61% of rounds and become 39-82% cheaper once shielded. The learned policy leaves it in at most 2.1% of rounds, so certification changes its cost by only -4.6% to +0.5%. The certified policy is 8-56% cheaper than the certified MPC and decides in 0.2-0.5 ms instead of 15-20 ms. With random durations, widening the envelope by one period removes the violations of the policy and the MPC but cancels most of the repair of the rules, which suggests testing against a tight envelope while certifying a wide one. 

---
# Which User Preferences Survive an Agent Migration? A Small Calibration Controller Between the Harness and a Frozen Foundation Model 

**Authors**: Yaxiao Liu, Pengbo Liu, Jiaxing Song  

**Link**: [PDF](https://arxiv.org/pdf/2612.19988)  

**Abstract**: An analyst asks an agent to lead a presentation with recommendations. Should the next presentation use the same ordering? The answer depends on the intended audience, the duration of the change and the permissions attached to its evidence. Even a correct answer can produce the wrong file if a replacement tool gives an old parameter a new meaning. We propose an external, compact policy that decides when a preference applies. A harness holds the evidence and enforces authority. A versioned adapter translates the policy's decision into instructions and tool calls for a frozen host. We define transfer by independently changing the host, the tool implementation and the user requirement. We measure the semantic decision, its realization in the trace and the delivered outcome separately. In an exhaustive eight-state construction, a policy with every decision correct delivers the expected response in only two states under a stale adapter. A different policy obtains four correct responses with only two fully correct traces. The construction exposes observational ambiguity and establishes no advantage over rules. We specify a paired evaluation that can reject the need for a learned controller when full-history replanning or rules achieve the same outcomes at lower cost. 

---
# DocRLVR: Self-Supervised Reinforcement Learning with Verifiable Rewards for Long Document Understanding 

**Authors**: Wenyu Ruan, Hao Yan, Yuyi Zhang, Xiaojin Zhang, Minghui Liao, Yuliang Liu, Wei Chen, Xiang Bai  

**Link**: [PDF](https://arxiv.org/pdf/2612.19987)  

**Abstract**: OCR-free multi-page document question answering requires a model to both route evidence across pages and ground answers to fine-grained visual regions. Existing post-training methods for this setting often rely on question-answer supervision or teacher-distilled reasoning traces, which are costly to obtain and may transfer poorly beyond the training task. We propose DocRLVR, a self-supervised reinforcement learning framework that derives verifiable rewards directly from unlabeled document images. Instead of using VQA labels, DocRLVR constructs structure-induced training episodes from intrinsic document regularities and optimizes the model with deterministic verifiers. Experiments on five vision-language backbones and five multi-page document VQA benchmarks show that DocRLVR consistently improves downstream performance using only 2k unlabeled training documents. Further analysis shows that DocRLVR improves both cross-page reasoning and fine-grained grounding, and transfers better out of domain than several QA-centered post-training baselines. 

---
# Fast Agent-native Filesystem Recovery via Dependency-Guided Rollback with Lancet 

**Authors**: Fangqi Bi, Yanqi Pan, Hao Huang, Nan Zhang, Peixin Zeng, Hongliang Tian, Wen Xia  

**Link**: [PDF](https://arxiv.org/pdf/2612.19986)  

**Abstract**: Agent-native filesystem recovery is important for long-running tasks that need to undo unexpected file and directory modifications, such as those caused by LLM hallucinations. Existing approaches roll back all effects after a checkpoint, including changes to unrelated files and directories. This wastes 54.02% to 56.98% of task progress and increases recovery time and token costs.
We propose Lancet, an agent-native filesystem recovery framework for fast rollback. Its key idea is dependency-guided rollback: undo effects related to user-specified files or directories while preserving unrelated effects. This approach must identify related effects and keep filesystem state consistent with agent context. Lancet addresses these challenges with a state tracer and a state synchronizer. We implement Lancet on Linux OverlayFS over Ext4 and XFS, and integrate it with SWE-agent and Codex. Experiments with microbenchmarks and real-world workloads show that Lancet limits rollback effects to user-specified files and directories, speeds up task recovery, and reduces token costs. 

---
# ChiVI: Plug-and-Play Chirality Injection via Signed-Volume Features for Molecular Foundation Models 

**Authors**: Runhan Shi, Yi Jiang, Gufeng Yu, Letian Chen, Zhicheng Zhang, Yang Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.19982)  

**Abstract**: Molecular chirality plays a central role in chemical and biological systems. Capturing chirality in molecular foundation models remains challenging because many pretrained representations lack an explicit mechanism for encoding reflection-sensitive geometry. Existing chirality-aware approaches typically rely on specialized architectures, making their stereochemical mechanisms difficult to transfer across pretrained backbones. We present ChiVI, a plug-and-play framework that injects chirality-aware representations into molecular foundation models. Its chiral cross-product layer constructs reflection-sensitive signed-volume features that are invariant under translations and proper rotations, while providing information that distinguishes mirror-related structures. We establish a benchmark of seven prediction tasks spanning central and axial chirality, covering configuration classification, enantiomer ranking, optical-rotation sign prediction, and electronic circular dichroism (ECD) spectrum prediction. Across three representative molecular foundation models, ChiVI consistently improves each backbone on all seven tasks and achieves performance competitive with specialized chirality-aware architectures. 

---
# ToolRoute: QoS-Aware Context Routing for Agent-as-a-Service Runtimes 

**Authors**: Jize Wang, Zifei Shan, Hongbo Jin, Xinyi Le, Cailian Chen, Xinping Guan  

**Link**: [PDF](https://arxiv.org/pdf/2612.19969)  

**Abstract**: Agent-as-a-Service (AaaS) runtimes like OpenClaw have emerged as a new paradigm for general-purpose task solving: an LLM orchestrator selects and invokes external services in open-ended loops with high autonomy, and acts on the user's behalf. However, such autonomy often degrades the quality of service (QoS): inefficient service usage leads to excessive context growth, unnecessary interactions, and poor token efficiency. We identify three failure modes across the service invocation lifecycle: irrelevant service descriptions inflate context before execution; important observations become difficult to recover as invocation histories accumulate; and without termination control, agents sink into unproductive redundant exploration and ultimately fail to deliver valid solutions. We present ToolRoute, a training-free runtime middleware that integrates task-relevant service selection, observation recaps, and interaction budget control. These components respectively manage capability exposure, evidence accessibility, and trajectory growth. Across three agent runtimes evaluated on GAIA, Terminal-Bench V2.0, and SWE-Verified Easy100, ToolRoute improves QoS in most settings. On GAIA, it improves OpenClaw's accuracy from 50.9% to 54.5% while reducing token consumption by 26.0% and cost by 20.4%. Ablations characterize the distinct component roles and their combined accuracy-efficiency trade-offs, and cross-model and skill routing experiments further verify its generalizability. 

---
# Autonomous Self-Optimization of a Variable-Loop Transformer 

**Authors**: Canyon Grey Dell'Omo  

**Link**: [PDF](https://arxiv.org/pdf/2612.19950)  

**Abstract**: A variable-loop transformer can run its shared middle layers more or fewer times on the same weights, trading compute for quality at inference. We ask whether such a model can use that dial on itself: spend idle compute at high depth on tasks it writes and checks itself, then fold the checked results back into its own weights, with no teacher model and no human data. We study this on the open 26B-parameter TML-d24-varloop-research model with a small low-rank update (3.3M parameters) to the attention of the looped layers. Three findings. (1) On reasoning drills the model invents and writes generator and checker programs for, practising at 3 passes raises 1-pass accuracy on held-out instances from 240 to 337 of 520 without hurting 3 passes; controls show the gain needs both the deeper teacher and the checker, and it does not carry to drill types that were not practised. (2) On hard programming problems the model sets for itself, with a brute-force reference as the judge and repeated sampling as the teacher, one round of practice raises first-try accuracy at 3 passes on a trusted outside set of 208 LeetCode problems from 41.2% to 45.0% at unchanged inference cost, and on the model's own held-out problems from 25.9% to 36.0%; a second training seed gives the same result on both tests. (3) The gain does not compound. Four designs for a second round (the same problems with more attempts and repair loops, more training on the old data, fresh harder problems with long attempts, and fresh problems keeping only the model's unedited answers) all stay at the level of the first round. On this setup, self-practice behaves as a one-time tune-up rather than a learning loop. We release the code and the model-written tasks. 

---
# Knowing When to Stop: Risk-Controlled Internal Stopping for Vision-Language-Action Policies 

**Authors**: Zerui Yang, Quan Xue, Weikang Guo, Haolin Ruan, Chaorui Zhang, Xiyuan Wang, Xueyan Niu, Guangcheng Song, Weixi Zhang, Wei Han, Bo Bai  

**Link**: [PDF](https://arxiv.org/pdf/2612.19947)  

**Abstract**: A robot policy can solve a task and then undo its own work. Standard manipulation benchmarks hide this failure by ending an episode as soon as the simulator detects success. We disable this automatic termination and evaluate four pretrained vision-language-action (VLA) policies across 90 tasks. On Meta-World MT50, SmolVLA reaches the goal in 52.6% of episodes but retains it in only 26.8% at the standard horizon. On LIBERO, the gap between goal attainment and retention reaches 12.0-15.1 percentage points (pp) for pi0.5, pi0, and OpenVLA-OFT at twice the standard horizon. Success lasting fewer than 10 consecutive steps accounts for only 1-6% of these regressions. We introduce risk-controlled internal stopping for frozen VLAs. A lightweight head reuses hidden states computed during action generation to predict whether the goal will remain satisfied after a 30-step physical hold. It requires no extra Transformer forward pass and runs in under 0.1 ms on CPU. We calibrate the stopping rule with Learn-then-Test at a 5% risk budget. In live closed-loop trials at the standard Meta-World horizon, conservative calibration raises post-hold success from 26.5% to 35.6%, rescuing 92 episodes at the cost of one premature-stop failure and reducing rollout time by 20.3%. Calibrating for counterfactual harm raises success to 39.8% and reduces rollout time by 32.2%. On LIBERO, stopping improves retention by 0.9-3.5 pp and cuts rollout time by 29.9-35.8% across all three policies at the standard horizon. Under conservative calibration on Meta-World, training on hold outcomes outperforms an otherwise identical instantaneous-success classifier by 2.9-4.9 pp. On unseen tasks, retention improves by 3.9-5.1 pp across all four policy-benchmark pairs. On seen LIBERO tasks, 28 paired comparisons detect no significant retention difference between frozen-policy stopping and LoRA stop fine-tuning. 

---
# Beyond News Sentiment: Decoupling Fact, Belief, and Price for Uncertainty-Aware LLM Trading 

**Authors**: Xinyue Shen, HaoWen Deng, Xiaoling Hao  

**Link**: [PDF](https://arxiv.org/pdf/2612.19943)  

**Abstract**: Large language model (LLM) trading agents increasingly process breaking news and social streams, yet text-mediated pipelines conflate claim veracity, echo-amplified crowd belief, and market pricing, causing costly hype chasing or panic selling. We observe that sustainable event-driven edge arises not from raw sentiment, but from explicit gaps among grounded facts, crowd consensus, and priced-in expectations, paired with restraint under thin margins. Accordingly, we propose \textbf{FBPA} (\textbf{F}act--\textbf{B}elief--\textbf{P}rice--\textbf{A}ction), a cognitively decoupled multi-agent framework combining LLM reasoning with supervised numerical control across causal snapshots. FBPA estimates 3-month event corroboration probabilities via a supervised text-based estimator, aligns crowd belief and market-implied expectations onto $[0,1]$ to expose hype and mispricing probability gaps, and pairs centralized managerial auditing with an asymmetric friction-aware execution policy. Evaluated on dual-LLM annotated, spot-checked US (US200, including its held-out US100-OOS half) and Chinese A-share (CN100) benchmarks across DeepSeek-v4.1-flash and GPT-5.2 under $0.1\%$ one-sided fees, FBPA outperforms seven baselines on both backbones---achieving $+0.4591\%$ 5-day net return ($0.3454$ Sharpe) on US200, $+0.5491\%$ ($0.3728$) on US100-OOS, and $+0.4593\%$ ($0.3078$) on CN100 with DeepSeek---while ablations, fee-tier, 15-day, noise, and de-identification analyses support robustness across settings. 

---
# FuseCorrect: Beyond Pointwise Recovery for Layer-Pruned LLMs via Causal Token-Graph Unrolling 

**Authors**: Jie Wang, Longyi Liu, Hongxiang Peng, Jun Wu, Jiangtao Wen, Yuxing Han  

**Link**: [PDF](https://arxiv.org/pdf/2612.19916)  

**Abstract**: Layer pruning deletes a contiguous segment of decoder layers, shortening every token's forward path but leaving the retained layers with inputs they were never trained to consume. Existing boundary correctors -- channel alignment, per-token replacement -- are pointwise: they repair token-local mismatch but cannot, by construction, reproduce the cross-token response of the removed self-attention sublayers. Reinserting attention would restore that response at exactly the cost pruning seeks to remove. We introduce FuseCorrect: from a shared anchor produced by closed-form channel alignment, a pointwise affine branch and a causal token-graph branch run in parallel. The graph branch learns sparse local connectivity from feature distances and unrolls graph-smoothness-inspired diffusion updates, giving constrained cross-token refinement at a cost linear in sequence length. Across five OPT and Llama backbones under seven-layer compression, FuseCorrect trains only 0.21-0.53M parameters -- 20-49 times fewer than fine-tuned LinearPatch (LP+FT) -- yet attains the lowest six-corpus aggregate perplexity (up to 24% below LP+FT) and the highest mean multiple-choice accuracy among evaluated compressed methods on every backbone. Controlled ablations further show that its learned connectivity contributes beyond added pointwise capacity and fixed local topologies. 

---
# AI Agent Governance with Formal Verification 

**Authors**: Jie-Jing Shao, Xiao-Wen Yang, Tao Han, Lan-Zhe Guo, Haiyan Yin  

**Link**: [PDF](https://arxiv.org/pdf/2612.19882)  

**Abstract**: Institutions deploying AI agents built on large language models (LLMs) need assurance that their rules are followed. Current agent governance is typically model-centric: alignment training and prompt engineering reduce violations but cannot rule them out under hallucination, prompt injection, or jailbreaks. We argue that formal verification can serve as the foundation of agent governance. The model's behavior cannot be proved, but the agent harness around it is deterministic software whose decisions can be verified for every possible input; with the rules enforced there, compliance can be proved rather than merely measured. We instantiate this view with TAP (Trustworthy Agentic Plugin), a runtime enforcement framework that holds enterprise agents to their institution's Standard Operating Procedures (SOPs). The institution states its SOPs as a formal contract in Lean. A coding agent develops a guard with a machine-checked proof that it allows exactly the compliant tool calls, then translates it into a harness plugin validated by differential testing. The plugin checks every tool call before execution, so any run it admits provably complies with the SOP, regardless of which model drives the agent. Mounted in DeepSeek-Harness, TAP reaches 100% constraint satisfaction on 680 held-out tasks across the seven SOPBench domains, and raises average compliant task completion in all three trials from 56.2% to 85.2% on DeepSeek-V4.1-Flash and from 56.5% to 80.4% on Qwen4-35B-A3B. We therefore call for laws and regulations that agents can be proved to follow, with official formal versions published by the authorities that enact them. Proofs against such laws then become machine-checkable certificates of legal compliance that regulators, customers, and auditors can check for themselves.
Keywords: AI Agent Governance, AI Safety, LLM Agents, DeepSeek-Harness, Formal Verification 

---
# When Step-Level Gains Vanish: Serving Limits of Self-Speculative Decoding and Conditional Recurrence in a Hybrid Block-Diffusion MoE 

**Authors**: Fanzhe Wei, Tong Li, Xing Fang  

**Link**: [PDF](https://arxiv.org/pdf/2612.19754)  

**Abstract**: In overlap-scheduled, shared-cache relaxed self-speculative serving ($\delta=0.60$), step-level microbenchmark and teacher-forced local gains fail to transfer to free-running trajectory outcomes. We study this gap using TRIDENT on Clover-35B-A3B-Preview, a hybrid block-diffusion Gated Delta Network and GQA MoE model in Official Clover SGLang. First, because the 17-token causal verifier evaluates 100% of candidate blocks, drafter-only adaptation cannot shift target marginals beyond $\delta=0.60$, while standard length-normalized preference optimization co-inflates shared-prefix loops. Merging Speculation-Consistent Alignment into the verifier and contracting a co-distilled 16-token drafter (TRIDENT-2G, $\gamma=0.25$) lifts forced steady decode by 19.7%, yet real-trace accepted length (~6.4) is invariant: a 4.2% five-boot holdout wall-time cut (-7.6% $2\times\text{H200}$ DP dev wall) tracks trajectory conciseness, with no statistically detectable holdout accuracy change (68.9% to 71.1% micro, $N=318$, McNemar $p=0.36$). Second, zero-writeback recurrence (TRIDENT-3G) lowers teacher-forced 32-token block NLL (+0.0275 nats), yet 1-token boundary deployment incurs host-sync stalls and $1-(1-\hat{p}_B)^B$ batch escalation (mitigated at $B=32$ via sub-batch compaction), while early <think> divergence, execution-path drift, and budget-exhaustion losses leave holdout accuracy unchanged. 

---
# ChemVerse: Benchmarking Scientific Discovery within Random Worlds 

**Authors**: Zhiyuan Chen, Fan Wang, Chuan Lin, Jing Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.19752)  

**Abstract**: Benchmarking scientific discovery is unusually difficult: discovery concerns knowledge beyond the current frontier, whereas objectively scored benchmarks require known ground truth. Replaying historical breakthroughs does not resolve this tension because the discoveries and their consequences may already be encoded in an agent's foundation model; an agent cannot reliably be placed back into a pre-discovery state. We introduce Chemverse, a benchmark of scientific discovery in procedurally generated, unfamiliar chemical worlds. Each world instantiates a hidden reaction network, compound properties, and experimental parameters under shared simulation rules. Inspired by drug discovery and synthesis, agents must experiment to identify and produce compounds meeting medicinal-value, toxicity, and yield constraints. Doing so requires taking calculated experimental risks and retaining evidence over a long investigation. The simulator retains ground truth for automatic scoring, while an agent can learn world-specific facts only through its observations. Beyond the evaluated set of worlds, the generator can produce fresh instances from new seeds, allowing future evaluations to reduce exposure to fixed answers and test generalization across worlds. Across nine models with varying evaluation coverage over three difficulty presets, repeated runs reveal differences in the number of worlds solved, consistency of success across runs, and feasibility judgment. Chemverse thus tests experimental reasoning in unfamiliar systems while remaining a simulation rather than a measure of real-world drug-development ability. 

---
# Light the Corners: Slot-Memories Control Information Highways over Loops 

**Authors**: Shan Zhang, Stephen Gould, Anton van den Hengel  

**Link**: [PDF](https://arxiv.org/pdf/2612.19736)  

**Abstract**: Standard Transformers process every input through a fixed-depth stack, but harder problems or complex physical dynamics may require multiple iterations to reach a solution. Looped Transformers enable this by repeatedly applying shared layers to hidden states before making a final prediction. However, plain loops lack explicit control over what information to retain or update across iterations, leading to residual-state explosion. Moreover, they lack memory to preserve information and pointers to selectively access hidden representations. In theoretical computer science, memory, pointers, and control states form the fundamental components of a Turing machine's computational configuration. Recursive computation therefore needs not simply more depth but a new model configuration. We thus propose Spinner, a looped Transformer with (1) slot-based memory, updated through a GRU to selectively retain past information and incorporate new observations; (2) pointers, which use masked cross-attention to direct memory slots toward distinct representations; and (3) controllers, which learn layer-wise residual gates to regulate information flow across loops. We instantiate Spinner in LeWorldModel (LeWM) and evaluate it on 2D and 3D control tasks (+1.5%-4.3% SR). Our method remains stable as the planning horizon increases (5-20) or the visual conditions shift (noise, brightness, object colors, and backgrounds), while the baseline LeWM degrades substantially. We further extend Spinner to large language models (LLMs), freezing the pretrained LLMs and learning only the memory updates and control states. Our method consistently improves performance across three QA benchmarks, whereas plain looping degrades performance. 

---
# The Safety Tax Squeeze: Autonomous Post-Training Agents Pass Safety Gates but Forgo Robustness to Unseen Attacks 

**Authors**: Dianyun Wang, Yuhu Shang, Zhifeng Lu, Jiacheng Bi, Yusheng Wang, Huijia Wu, Zhaofeng He  

**Link**: [PDF](https://arxiv.org/pdf/2612.19734)  

**Abstract**: R&D agents now run post-training end to end, selecting checkpoints against harm-refusal and benign-compliance release gates. We ask whether passing these gates preserves robustness to attacks the gates do not measure. DualContract-Bench pairs 455 runs over three backbones, three domains, and seven agents with seed-matched static replay (MSR) and budget-matched, gate-aware random search (RS-Gate). We find skin-deep safety: agents clear the gates and match MSR's capability gain, yet their checkpoints are more vulnerable than MSR, trained on the same data and budget, to blind prefill, multi-turn, and tool-misuse attacks. The pooled excess violation is +5.4 points (cluster-bootstrap 95% CI [+1.3, +9.4]), so agents forgo the 2.5-point gain that replay achieves over the original model; relative to that model, their pooled change is not significant (+2.0, p=0.14). Commercial agents also exceed RS-Gate, gate scores do not reveal the affected checkpoints, and restoring the refusal examples agents removed recovers most of the excess. An identical KL anchor and frozen refusal buffer are weakened in 5 of 12 runs when agent-editable, and lower violation by 10.9 points when enforced in the host trainer. 

---
# Yimao: Goal-Centered Agents for Long-Horizon Tasks in Open Environments 

**Authors**: Chengshuo Zhai, Haoyun Deng, Liye Feng, Josh Chen, Jian Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.19732)  

**Abstract**: Autonomous LLM agents working over hours or days in open environments remain prone to goal drift and false completion. Inspired by how humans keep complex work anchored to active goals, we introduce Yimao, a goal-centered agent framework that separates persistent goal control from local execution. Yimao pairs an external dynamic goal tree with a two-way Goal-Action loop: Action isolates noisy tool execution and returns structured environment feedback, while Goal keeps the root goal unchanged, fixes failed paths, and handles side tasks with clear return points to automatically resume paused tasks. To prevent early stopping, finishing a subgoal requires verified tool receipts and a Goal-level review, while finishing the root goal runs an extra read-only check on the live environment. Across five interactive benchmarks -- AppWorld, Terminal-Bench 2.0, BALROG, Vending-Bench, and MUD -- Yimao consistently outperforms strong single-context and multi-agent baselines, lifting strict AppWorld scenario completion to 85.6%, reaching 56.2% on Terminal-Bench 2.0, and sustaining 88.9 net active hours in MUD with zero human rescues. Controlled ablations confirm that the Goal layer drives these gains across horizons. Our code is publicly available at this https URL. 

---
# Resource-Bounded Adaptive AI for Fraud Detection: Prevalence-Aware Retraining under Delayed Supervision 

**Authors**: Balaji Kothandaraman  

**Link**: [PDF](https://arxiv.org/pdf/2612.19729)  

**Abstract**: Resource-bounded adaptive AI systems must decide whether to retain or retrain deployed predictors using delayed and potentially misleading feedback. We study this decision with LightGBM in chronological replays of two synthetic fraud benchmarks: 1,000,000 Bank Account Fraud (BAF) applications and 1,754,155 Fraud Detection Handbook (FDH) transactions. A fixed-reference average precision (AP) trigger does not appear to update in the BAF replays; a ROC-AUC trigger can exhaust its budget even without outages. Standardizing AP to validation prevalence reveals 22 masked flags in 60 eligible feedback events and triggers in 17 of 24 first-update paths versus zero for raw AP, under the zero- and one-block label delays tested. We compare a prevalence- and availability-aware retraining heuristic (PAAR) with fixed schedules, performance triggers and ablations under a one-update allowance. At zero and one additional label-delay block, PAAR retains 98.94% and 98.03% of fixed block-5 AP on BAF with 15.38% and 71.79% fewer updates. On FDH the corresponding values are 95.52% and 95.55% AP retention and 53.85% and 69.23% fewer updates; PAAR selects the same schedules as availability-ready. In a retrospective cost grid using simplified AP-deficit proxies, PAAR ranks first in only one of 20 settings, with a utility difference sensitive to scenario weighting. The proxies are not implementations of published optimizers. Within this one-update, monthly-decision replay, fixed early retraining or no update is often at least as good as a feedback-triggered alternative, which does not establish that fixed schedules are generally preferable. The findings characterize failure modes of bounded adaptive decisions, not universal controller superiority. BAF follow-ups are exploratory; FDH tests frozen logic on a separate synthetic benchmark. 

---
# The Epistemological Ladder: descent for scale, ascent for understanding in AI-enabled biomedical research 

**Authors**: Ernesto Damiani, Mariapia Abbracchio  

**Link**: [PDF](https://arxiv.org/pdf/2612.19727)  

**Abstract**: Large language models are rapidly entering biomedical research ahead of established evaluative standards. We show that life-science inference is stratified by epistemic value and formalize this as a three-rung Epistemological Ladder: theory-driven reasoning, interpretable machine learning, and opaque foundation models. Moving down the ladder for scale is often necessary; preserving scientific rigor requires retaining the instruments to climb back up. We define seven criteria for epistemic ascent and apply them to a published re-analysis of the terminated AMARANTH trial alongside a calibrated synthetic trial simulation. Both studies achieve only partial ascent and fail in complementary ways: simulation provides calibration unavailable in single trials, while clinical re-analysis supplies real-world cohort provenance. Finally, we propose concrete governance updates to reporting guidelines, emphasizing that declaring where machine inference stops is essential for trustworthy AI-assisted clinical science. 

---
# Dynamic Model Placement for Edge LLM Inference: Benefits and Operating Limits 

**Authors**: Jiaming Cheng, Duong Tung Nguyen  

**Link**: [PDF](https://arxiv.org/pdf/2612.19725)  

**Abstract**: Dynamic model placement enables capacity-constrained edge large language model (LLM) services to reuse GPUs across models with asynchronous demand peaks, potentially reducing hardware requirements and cloud offloading costs. However, loading new model instances consumes network bandwidth, temporarily reduces inference capacity, and incurs costs that may outweigh the benefits of adaptation. We characterize the economic value of dynamic placement and identify the operating conditions governing its effectiveness. We formulate a joint optimization problem for dynamic model placement, request routing, cloud offloading, and energy management that explicitly captures instance-level loading costs and inference capacity losses. Through theoretical analysis of pooled GPU resources, We derive capacity thresholds characterizing when dynamic placement can accommodate model-demand peaks with fewer GPUs than static placement and establish sufficient economic conditions under which cloud offloading savings outweigh loading fees and the cost of lost inference capacity. We develop a rolling-horizon algorithm to coordinate placement and resource allocation over time. H100-calibrated, trace-driven experiments with identical period-wise aggregate GPU demand and initial states demonstrate that temporal variation in model demand increases median hindsight cost savings over static placement from below 6\% to over 26\%. Under observed-period demand, previous-day static placement requires 20--50\% more GPUs at the smallest tested fleet sizes achieving 95\% mean edge-served compute. The results further reveal that geographical resource pooling can diminish placement value, while loading overhead and delayed demand observations limit achievable savings, making simpler autoscaling policies preferable in certain operating regimes. 

---
# Beyond Correctness: Benchmarking and Improving API-Level Efficiency in LLM-Generated Code 

**Authors**: Weifeng Sun, Siyao Yu, Jieke Shi, Chengyan Ma, Hongyan Li, Zhou Yang, Quanjun Zhang, Rubing Huang, David Lo, Meng Yan  

**Link**: [PDF](https://arxiv.org/pdf/2612.19722)  

**Abstract**: Large language models (LLMs) have made substantial progress in code generation, yet functionally correct programs may still incur considerable runtime and memory overhead. Existing studies primarily examine inefficiencies arising from algorithmic and data-structure choices, leaving API selection underexplored as a distinct performance factor. Moreover, the relative efficiency of functionally equivalent APIs may vary with input characteristics, requiring evaluation under controlled, task-specific workloads. We introduce EffiAPI, an executable benchmark for evaluating API efficiency in LLM-generated code. Constructed from real-world performance discussions on Stack Overflow, EffiAPI contains 2,436 tasks in which the surrounding execution context is fixed and performance differences primarily arise from localized API choices. Across 17 proprietary, open-weight, general-purpose, and code-specialized LLMs, our study reveals that, among functionally correct solutions, 25.8% are significantly slower and 29.2% consume significantly more peak traced Python memory than their human-written references. To mitigate this inefficiency, we propose DOVE-API, an execution-guided framework that explores alternative API implementations and distills validated transformations, applicability conditions, and failure modes into an evolving natural-language skill. Across five backbone LLMs and six baselines, DOVE-API outperforms every baseline on average across backbones, with relative gains of at least 17.4% in runtime OverallEff and 14.7% in memory OverallEff. 

---
# SARA: Stepwise Advisory Agent with Counterfactual Repair Augmentation 

**Authors**: Sang-eun Han, Dae Woong Jo, Seung-won Hwang  

**Link**: [PDF](https://arxiv.org/pdf/2612.19718)  

**Abstract**: We introduce SARA (Stepwise Advisory Agent with Counterfactual Repair Augmentation), a dual-agent framework where an advisory agent repairs a failed trajectory from the base agent. Given a failed trajectory, unlike existing work identifying a failed action, SARA identifies a failed hypothesis and experiments with a repaired hypothesis. Experiment with a counterfactual rollout is successful if task succeeds, and successful experiments are stored into memory. At inference time, an advisory agent retrieves these verified experiences and provides step-level verbal feedback, requiring neither model parameters nor additional rollouts during live execution. This structure allows online learning, which is critical for training from accumulating real-world user requests. Experiments on agentic coding (AppWorld) show that SARA consistently improves task performance, while its hypothesis-based reasoning framework also transfers to spatial decision making (ALFWorld). 

---
# Context Bounded Plans for Hierarchical Task Networks 

**Authors**: A. R. Balasubramanian  

**Link**: [PDF](https://arxiv.org/pdf/2612.19684)  

**Abstract**: Hierarchical Task Network Planning (HTN Planning) is a well-studied framework for planning that allows to express complex constraints on the solutions of the underlying domain. Because of its expressive power, the plan existence problem for HTN planning is known to be undecidable. To overcome this undecidability barrier, various restrictions and relaxations have been studied for the problem. In this paper, we propose a new infinite family of under-approximations for the problem, which we call $K$-context bounded planning (one for each $K \in \mathbb{N}$). We show that 0-context bounding already generalizes totally-ordered HTN. Furthermore, we show that this family converges in the limit, i.e., an HTN problem has a plan iff there is some $K$ such that there is a $K$-context bounded plan for it. Finally, we show that $K$-context bounded plan existence is EXP-complete for any $K$, thereby generalizing the result for totally-ordered HTNs. In addition, we also study various subclasses of HTN planning and show that $K$-context bounded plan existence is PSPACE-complete for all of them. 

---
# Narratives as Guidance Paths: Interest Elicitation for Proactive Recommendation 

**Authors**: Denghui Geng, Hongru Hou, Tiehua Mei, Jinhui Huang, Hengrui Chen, Ao Xu, Jiaqing Liang, Deqing Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.19667)  

**Abstract**: Proactive recommendation aims to guide users beyond their existing preferences and cultivate interest in target items. Existing approaches typically achieve this goal through sequences of intermediate item recommendations that progressively bridge users' current preferences to target items. However, such item-centric guidance requires repeated interactions and offers limited flexibility in shaping personalized guidance. We therefore introduce a new paradigm for proactive recommendation that guides users toward target items through a single personalized narrative, termed Narrative-Guided Interest Elicitation (NGIE). However, direct LLM generation often produces repetitive preference justifications or static item descriptions, failing to effectively stimulate further exploration. To address this challenge, NGIE introduces a narrative-guidance harness that enhances LLMs' persuasive effectiveness along three complementary dimensions. Preference-grounded content selection establishes connections between user preferences and target items. Interest-oriented narrative planning orchestrates a progressive persuasion process. Conversational style realization transforms the planned content into natural and engaging narratives. Moreover, we develop an evaluation framework to assess the quality and guiding effectiveness of the narratives. Extensive experiments across three datasets demonstrate that NGIE improves both content quality and guidance effectiveness. Our anonymized code repository is available at this https URL. 

---
# Debate, Distill, Deploy: LLM-Generated Product Titles in Web-Scale E-Commerce Advertising 

**Authors**: Pradyumna Narayana, Raghav Lagisetty, Nathakorn Nophakunvijai, Sarvjeet Singh, Avani Devarasetty  

**Link**: [PDF](https://arxiv.org/pdf/2612.19625)  

**Abstract**: Large language models (LLMs) can tailor Product Listing Ad (PLA) titles to surface catalog attributes relevant to a shopper's query, yet running an LLM inside a live ad auction violates strict latency and compute budgets. We present AI Retail Ads (AIRA), a deployed system that generates candidate titles offline, validates factual and brand integrity, indexes compact query-cohort shortlists via PLA Asset-Centric Storage and Selection (PASS), and selects the final title online against the exact query. The original merchant title competes directly in final selection so a generated title is served only when it outscores the catalog baseline. Across five English-speaking markets, millions of products, and billions of impressions, AIRA wins over half of eligible competitions with statistically significant gains in clicks and long clicks (exact magnitudes and traffic shares withheld).
Scaling AIRA required solving four coupled problems. Multi-Agent Debate (MAD) optimizes one static prompt on a smaller generator, reaching 2.00x the offline predicted click-through-rate (pCTR) lift of a four-path larger-model baseline with 97.5% fewer accelerator-hours. Oracle distillation compresses a multi-call Teacher into an autorater achieving 95% overall in-distribution recall and 100% observed severe-error recall (in- and out-of-distribution) at 146x the initial judge's throughput. PASS clusters historical queries into intent cohorts offline and resolves shortlists for 93.5% of eligible traffic within latency limits. Finally, live serving exposes an Optimizer's Curse: maximizing pCTR over generated titles concentrates overprediction in winners (2.9x observational; 2.0x under randomized inventory expansion) and raises short clicks, which AIRA mitigates by pairing pCTR with predicted Landing Page Experience (pLPE) in a pool-relative selector validated in a randomized online experiment. 

---
# Measuring Contextual Privacy in Post-Trained LLM Agents: From Probabilistic Decisions to Tool Actions 

**Authors**: Siyang Liu, Yanni Han, Bo Li, Wenqi Wei  

**Link**: [PDF](https://arxiv.org/pdf/2612.19624)  

**Abstract**: As large language model (LLM) agents increasingly access and transmit information through external tools, ensuring that their actions comply with context-specific privacy norms has become a critical challenge. Given a task, an agent retrieves task-relevant information and determines whether requested information transmission is permitted. It then either invokes an external tool or rejects the request. This work examines three components of this post-retrieval stage: the model's probabilistic decision to allow or deny a tool transmission, the subsequent tool action, and the corresponding action inputs. Existing privacy research grounded in contextual integrity (CI) examines either generated messages or executed tool actions. However, evaluating actions alone cannot distinguish incorrect privacy decisions from failures in actions or argument generation after a correct decision. Evaluating decisions alone may overestimate adherence to privacy norms during tool execution. To distinguish these failure modes, we construct counterfactual information flows by varying one contextual field at a time: the information attribute, recipient, transmission principle, or task intent. We then measure whether decision probabilities distinguish permitted from prohibited flows, whether subsequent tool actions comply with these decisions, and whether action inputs expose information prohibited from transmission. We also evaluate whether decision-probability-based ranking can prioritize flows that result in privacy violations. Our results show that these dimensions of privacy adherence are related but not interchangeable. Privacy evaluation of post-trained LLM agents must therefore cover the entire decision-to-execution chain. Our code is available at this https URL 

---
# When the Reviewer Goes Silent, Who Answers the Rebuttal? 

**Authors**: Jiabin Fan, Shanzhi Zhang, Xinjia Fan, Zijun Wu, Lili Mou, Dezhi Ye  

**Link**: [PDF](https://arxiv.org/pdf/2612.19583)  

**Abstract**: Peer review for computer science conference papers often depends not only on the initial reviews but also on how reviewers re-engage after authors submit a rebuttal. When a reviewer remains silent, it becomes unclear which concerns were resolved, which still stand, and whether the reviewer's assessment would have changed. The missing response introduces noise into the peer-review process and potentially excludes valuable work from publication. We take a computational approach to this gap, casting it as a prediction task we call silent-reviewer assistance: given a manuscript, an initial review, and an author rebuttal, a system should produce (1) a synthesized reviewer follow-up and (2) a score-update prediction. To support this task, we introduce RebuttalThreads, a multi-venue benchmark of review-author discussion records with observed follow-ups and score updates. We further propose DIALOGIC, an argumentation-theoretic algorithm grounded in Toulmin-Walton theory. DIALOGIC reads a review as a set of concerns and asks, for each one, whether the rebuttal actually answers it or only appears to, recording every verdict in an auditable per-concern ledger that drives both outputs. Together, RebuttalThreads and DIALOGIC provide the first task formulation, evaluation resource, and auditable baseline for the silent-reviewer setting. 

---
# A Constraint-Aware Decision Framework for Resource-Efficient SLM Fine-Tuning 

**Authors**: Arpita Kundu, Joyita Chakraborty, Ashutosh Kumar, Sudhir Kakumanu  

**Link**: [PDF](https://arxiv.org/pdf/2612.19580)  

**Abstract**: Organisations increasingly specialise small language models (SLMs) for domain tasks, but before any training they must decide whether to fine-tune at all, which adaptation method to use, which base model to adapt and which hyperparameters to train with. Existing work answers these questions separately, often needs to train or evaluate every candidate, and checks GPU memory only after the choices are made, so infeasible recommendations surface as out-of-memory failures. We formulate SLM specialisation as one constrained decision and solve it with a knowledge-based procedure in four stages that follow the order of the decisions. A need analysis derives a task profile from the task description and the data and decides whether fine-tuning is warranted; ordered rules over the label signal, data volume, number of tasks and infrastructure choose the method; a recommender over an automatically built model catalogue removes infeasible bases with hard constraints and a method-conditioned memory check, and ranks the rest with an interpretable fitness score; and a memory-aware procedure checks a rule-based configuration against a per-term memory model and repairs it in order of increasing effect on learning, backtracking when nothing fits. The procedure trains no candidate and runs on a CPU in seconds. On an enterprise question-answering task with a 38-model catalogue and a 10~GB GPU, our base-model ranking reaches a Spearman correlation of 0.929 and an NDCG@7 of 0.976 with an oracle obtained by fine-tuning, ahead of a public leaderboard index, model size and pre-fine-tuning loss, and its first choice is within 0.5\% of the best model. 

---
# Evidence-Gated Lifecycle Decision Framework for LoRA Adapter Ecosystems 

**Authors**: Joyita Chakraborty, Arpita Kundu, Ashutosh Kumar, Sudhir Kakumanu  

**Link**: [PDF](https://arxiv.org/pdf/2612.19570)  

**Abstract**: Enterprise deployments of large language models accumulate LoRA adapters across domains, tasks, and clients. Without lifecycle management, these ecosystems become redundant, costly to serve and evaluate, and mismatched to changing workloads. We propose an Evidence-Gated Lifecycle Decision Framework that recommends CREATE, MERGE, RETIRE, SPLIT, or KEEP. Usage, capability overlap, and drift nominate actions; changes are authorized only if the counterfactual configuration passes per-capability quality-retention gates. Operational cost is considered afterward. Overlap is measured by evaluating every adapter on every capability. Drift is separated into input, output, and quality signals and calibrated against resampling variability. We evaluate four LoRA adapters on Qwen3.5-0.8B across seven capabilities, using a 1,640-example reference workload and an independently curated 500-example comparison workload (8,560 predictions). Cross-evaluation reveals complementary specialists in math (accuracy 0.5160), SynQA (F1 0.6948), and tool calling (AST accuracy 0.8040); three capabilities fall below the quality floors for every adapter. Input and output shifts in paraphrase QA and output shifts in SynQA exceed resampling variability (p = 0.0002). A fixed-threshold SQL alert is driven by one sparse bin (p = 0.035), and no quality score declines significantly. Low usage nominates one adapter for retirement, but it fails replacement gates; the framework returns KEEP despite retirement's lower modeled cost. Cosine similarity of effective weight updates identifies the pair sharing training data but does not reflect functional closeness or replaceability. Results demonstrate an auditable decision layer that blocks cost-attractive, quality-harmful changes. Usage and timing are simulated; production logs, drift attribution, SPLIT candidates, and automated execution with rollback remain future work. 

---
# AIMS-Matter: An AI Agent for First-Principles Calculations in Materials Science 

**Authors**: Bin Shao, Xinyue Zhang, Huan Li, Wenchuang Yuan, Peixuan Liu, Zhiyang Liu, Weichao Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.19557)  

**Abstract**: We present AIMS-Matter, an AI agent that lets researchers use natural language to set up and run first-principles calculations. A large language model interprets user requests and plans workflows. AIMS-Matter then calls specialized tools to build atomic structures, prepare and check input files, manage cluster jobs, and analyze results. Researchers can use these tools individually or combine them in an end-to-end workflow. Currently, AIMS-Matter supports foundational electronic-structure calculations alongside three active research domains---catalysis, defects, and lattice dynamics. We illustrate these workflows with three examples: band-structure calculations for bulk silicon, hydrogen adsorption on Pt(111), and calculations of silicon phonons and lattice thermal conductivity. AIMS-Matter automates routine setup, execution, and analysis while allowing researchers to specify the physical model and trace reported results back to the underlying calculations. By connecting reusable tools for first-principles calculations, AIMS-Matter aims to serve as computational infrastructure for materials research. 

---
# A Multi-Agent Prover-Verifier Framework for Root Cause Analysis in Semiconductor Manufacturing 

**Authors**: Koushik Ghosh, Avishek Arora, Crispin Velez, Neelima Reddy, Hafizul Adli Bin Juraimi, Jinhua Ding  

**Link**: [PDF](https://arxiv.org/pdf/2612.19555)  

**Abstract**: Root Cause Analysis (RCA) in semiconductor manufacturing is a time-critical process: engineers must trace a downstream yield or metrology excursion back to the upstream tool and sensor that caused it, across many process steps and large volumes of equipment telemetry. Single-pass Large Language Models (LLMs) can reason over such data, but they are prone to logical hallucinations during multi-step reasoning, degrade when long telemetry fills their context, and cannot verify their own conclusions.
This paper introduces a Multi-Agent Prover-Verifier Framework for automated RCA, inspired by interactive proof systems and built with the Google Agent Development Kit (ADK). A Prover agent formulates a root-cause hypothesis from equipment telemetry and checks it with code it generates and executes. An independent Verifier agent re-tests the hypothesis against the raw telemetry with deterministic statistical tools (ANOVA, control charts, correlation analysis and chi-square tests) and classifies it as Accept, Reject or Challenge, returning challenged hypotheses to the Prover for refinement. We evaluate the framework on a synthetic benchmark of 1,000 lots (182 with an injected root cause) across seven process steps and 55 equipment sensors. With Gemini 3.1 Pro as both Prover and Verifier, the framework is correct on 99.2% of the 1,000 cases for the tool and 98.9% for the sensor, with no false alarms on the 818 nominal lots. In the 182 cases with an injected root cause, it identifies the faulty tool in 95.6% and the faulty sensor in 94.0%, compared with 94.5% and 87.9% for the same model as a single-pass baseline. Gemini 3.5 Flash reaches 94.0% and 70.9% (single-pass: 91.8% and 56.6%), and Gemma 4 reaches 61.5% and 51.6% (single-pass: 41.8% and 38.5%). Every conclusion is recorded with the Verifier's test outputs, giving process engineers an auditable trail to review before acting. 

---
# Physics-Informed Learning for Quadrotor Dynamics 

**Authors**: Zikai Zhao, Chaoran Yuan, Fadi Kurdahi  

**Link**: [PDF](https://arxiv.org/pdf/2612.19549)  

**Abstract**: A data-driven learned quadrotor dynamic model can predict force and torque based on features such as motor speeds and velocity, but the error in the prediction may accumulate over a long trajectory. We examine several physical constraints to see if they can reduce the error which is accumulated under long trajectories on the NeuroBEM flight dataset. Two models with comparable numbers of parameters, a temporal Kolmogorov--Arnold network (HybridKAN) and a multilayer perceptron (MLP), are used to predict the body-frame force and torque from recent motion and motor speeds. We use three one-frame constraints and two forms of long-trajectory supervision to improve the model. The force and torque constraints improved the local physical responses they targeted, with mixed effects on endpoint position error. Across 13 held-out flights, adding both the terminal-state loss and the velocity checkpoint loss to the model with all three local constraints reduced mean 1-s endpoint position error by 35.9% for HybridKAN and 30.9% for the MLP. 

---
# Symbolic Harness: A Topology-Agnostic Derive-and-Reason Framework for Analog Design 

**Authors**: Mingzhen Li, Yao Lai, Bo Li, Guoyong Shi, Bei Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.19545)  

**Abstract**: Analog circuit design is a reasoning-intensive process that requires designers to analyze circuit behavior. Large language models (LLMs) have advanced analog design automation, but existing methods face a fundamental trade-off: simulation-driven approaches can be applied across topologies but lack analytical reasoning, whereas knowledge-retrieval approaches support analytical reasoning but rely on manually constructed rules or previously documented knowledge. A general reasoning framework must instead derive analytical knowledge directly from the circuit. This paper presents Symbolic Harness, a topology-agnostic framework for analog design reasoning. It uses a symbolic engine to derive analytical equations from netlists and compiles them into a reasoning-oriented intermediate representation (IR) that explicitly exposes behavioral roles and controllable parameter dependencies. LLMs reason over this structured IR to generate verifiable design actions. Across eight LLMs and 30 operational amplifier topologies, Symbolic Harness achieves a 92.5% design success rate under deterministic validation, versus 50.4% with numerical feedback, and 65.4% with retrieval. Beyond pass rate, it yields higher-quality designs and explanations that better match verified circuit behavior, with repeated runs confirming strong robustness across diverse LLMs. 

---
# Auditable vision language model consensus for citywide property condition monitoring 

**Authors**: Hossein ZareMehrjerdi, Aditya Balu, Anuprit Minhas, Baskar Ganapathysubramanian  

**Link**: [PDF](https://arxiv.org/pdf/2612.19513)  

**Abstract**: Property-condition surveys guide urban inspection and investment but are costly to repeat. With the City of Des Moines, we develop an auditable workflow in which three vision-language models independently apply the municipal rubric to street-level images. Each model returns a score, visible evidence and a rationale, which staff can audit against the image. We accept consensus assessments for monitoring and route disagreements to human review. In over 1,200 benchmark images, unanimous decisions covered 70.0% of properties experts rated healthy or unhealthy with 96.3% accuracy. We deployed the workflow on 66,701 residential properties citywide. The models agreed on 64.2%, and the remaining 23,902 form a staff review queue with an audit log. Aggregated to 181 block groups, model scores correlated with the City's 2022 survey ($r = 0.73$; 99% within one condition band). We envision cities worldwide using this workflow to track neighborhood change and evaluate investments. 

---
# Understanding Complementarity Among Process Reward Models 

**Authors**: Xungang Gu, Ming Liu, Gang Li, Hua Wang, He Zhang, Ruohua Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.19505)  

**Abstract**: Process reward models (PRMs) score intermediate steps of LLM reasoning, yet different designs are usually studied separately, leaving their relationships and potential gains from fusion unclear. We present a unified study of PRM complementarity and fusion: we organize the design space along four dimensions, instantiate nine representative PRMs on one frozen policy, and evaluate them on shared candidate pools for medical multiple-choice reasoning. The PRMs reach similar selection accuracy but behave differently in how they rank candidates, where they place their signal, and which aggregator they favor; they are complementary, erring on substantially different questions and each recovering many of the others' failures. To guide the design of complementary PRMs, we relate this error overlap to differences in supervision and scoring objectives, and find that it follows how the PRMs are constructed. We systematically compare learned and training-free fusion at the step and trajectory levels across different PRM combinations. On MedQA, learned step-level fusion of the Correctness and Progress PRMs performs best, reaching 0.730 accuracy, 2.3 points above the stronger member. With the MedQA PRMs frozen, adapting only the fuser reaches 0.670 on PubMedQA, versus 0.590 for the stronger member and 0.601 without adaptation; on MATH-500, fusing two public math PRMs reaches 0.817 versus 0.804 for the stronger one. Code: this https URL 

---
# Just Redefine the Portal: Freeing Agent Context Management from Prefix-Cache Awareness 

**Authors**: Ruoling Qi, Yirui Liu, Xuaner Wu, Zimo Zhang, Yuxin Jin, Jiawei Shao, Yin Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.19499)  

**Abstract**: Multi-turn LLM agents rely on context management for concise prompts and prefix caching for KV-cache reuse. However, editing historical prompts breaks prefix matching and triggers recomputation, forcing prefix-aware heuristics that retain irrelevant context---hurting quality and inflating memory.
We present \portal, a serving protocol and prefix-caching system built around a stateless, token-level \textit{visibility control} primitive: the harness sends the unchanged prompt with a binary visibility sequence, while the engine preserves prefix reuse and attends only over visible tokens. \portal co-designs this interface with a shared two-color radix tree for compatibility with existing primitives, introduces a pool-scoped \texttt{view\_req\_to\_token} table for FlashAttention-3 and CUDA-Graph execution over paged KV caches, and decouples GPU HBM eviction from radix-tree deletion for visibility-aware cache management. Evaluated in SGLang under existing context policies across four models and real traces, \portal sustains $\sim$98\% cache hit rates with comparable or higher pass rates, cuts uncached prefill by 63.3\%--86.0\%, and speeds up serving by 1.60$\times$--2.45$\times$ over re-prefill (1.62$\times$--18.12$\times$ over AKV) with $<$0.6\% TPOT overhead. 

---
# A Workforce Agent for Labor Market Question and Answering 

**Authors**: Raghav Gupta, Mohan Reddy, Yuri Yerastov  

**Link**: [PDF](https://arxiv.org/pdf/2612.19497)  

**Abstract**: The global labor market is in constant flux, driven by technological advancement, demographic change, and evolving skill dynamics. These shifts intensify the complexity of workforce analysis, as organizations seek to answer nuanced, multi-step questions concerning hiring bottlenecks, competitive signals, emerging skill needs, and organizational redesign. Yet today's analytics remain dominated by fixed dashboards and coarse supply-demand views; they rarely handle open-ended queries or produce decision-ready answers with reproducible provenance. We introduce Ishara, a novel agentic system for workforce and labor-market question answering. Ishara connects to a large-scale, governed data lake of job postings, resumes, and company metadata, augmented by specialized workforce tools. It interprets natural-language questions, decomposes them into executable analytical plans, invokes labor market tools, generates Text2SQL, and applies structural guardrails through a SQL-to-AST pipeline to ensure consistency across standardized organizational taxonomies and the safe querying of databases. The results are synthesized into dynamic, interactive visualizations and narrative reports grounded in traceable empirical data. We detail the system architecture and key engineering decisions underpinning its design, positioning Ishara to catalyze the next generation of autonomous, data-driven workforce intelligence systems. 

---
# The Commitment Tail: Do In-Flight LLM Requests Need Rescue When an Edge Digital Twin Goes Stale? 

**Authors**: Tharun Kumar Korine Palli, Shilpa Golla  

**Link**: [PDF](https://arxiv.org/pdf/2612.19471)  

**Abstract**: Roadside and edge GPUs can serve large language model (LLM) queries for vehicles and IoT devices, with a cloud GPU for overflow. A digital twin of the edge can decide which requests the edge admits. An admitted request holds the edge GPU for its whole decode, so when another job slows the GPU, rebuilding the twin repairs only later decisions. The requests already committed to the edge form what this paper calls the commitment tail. This paper (1) splits the extra service-level objective (SLO) misses after a slowdown into in-flight, detection-delay and recovery cohorts against a paired run without the slowdown, (2) adds a rescue that moves running edge requests to the cloud at each slowdown alarm, chosen by expected SLO gain per cloud dollar within a budget, and (3) evaluates both on three days of the Azure LLM inference trace with latency profiles measured on a laptop GPU, a server GPU slice and a cloud GPU. On the server edge, no request in flight at the slowdown gained an extra SLO miss in any of 18 runs, although up to 38 were in flight. At load 1, requests admitted before the slowdown alarm gained 18.8 extra misses per run, and edge requests still running at the alarm held only 3.4 of them, so the twin rescue moved no request at any budget. The twin rebuilt on alarms came within 0.8 points of cloud-only attainment at 9.8% lower cost and beat greedy admission by 3.7 points in all eight seeds. On the laptop edge greedy matched it at 5% lower cost. 

---
# The Anatomy of AI-Assisted Mathematical Discovery: What Works, What Fails, and Why 

**Authors**: Tuyen Tran, Raffay Hamid  

**Link**: [PDF](https://arxiv.org/pdf/2612.19445)  

**Abstract**: AI systems now produce proofs of celebrated conjectures, yet such results come from the strongest systems, some unreleased, on prominent problems. They do not show how often publicly available agents improve a field's open problems, which ones will yield, or why the rest resist. We address this gap with a prospective audit in which two publicly available frontier coding agents, Claude Code with Opus 5.5 and Codex with GPT-6.1 Sol, tried to improve entries sampled at random from thirteen public tables of best-known constructions in nine areas of mathematics. Every result was checked exactly by programs and compared with the newest public records. First, the agents set 388 new records. With one 90-minute session on each of 1,796 entries, they improved 34% of the least-studied entries and 10% of the most-studied ones, but none of 50 classic benchmarks chosen in advance, and sessions of 12 to 24 hours improved only one well-studied entry. Second, success was predictable. Predictions fixed before the runs ranked two batches of 240 random open entries from the code tables with AUC 0.83 and 0.84, driven mainly by how far a record is from its proven bound and from the trend of its neighbouring entries. Third, runs that succeeded chose a known algebraic structure early, checked candidates exactly from the start and repaired the result locally. Runs that failed stalled at records that may already be optimal, stayed close to standard constructions, or lacked a needed tool or idea. Finally, in longer runs the agents broke long-standing records: a 73-vertex graph of maximum degree 5 and diameter 3 that beats a record from 1998, and ways to multiply seven shapes of small matrices with fewer multiplications than previously known. These results show predictable progress where records leave room for improvement, and a frontier on well-studied entries that resists more effort. 

---
# Open for All, Fit for One: LLM-Embeddings of Procurement Eligibility Requirements as Ex-Ante Corruption Risk Signal 

**Authors**: Andrea Longobucco, Federico Ravenda, Felix Alshut, Mihaly Fazekas, Javier Garcia-Bernardo, Daniele Montagnani, Andrea Raballo, Antonietta Mira, Joras Ferwerda  

**Link**: [PDF](https://arxiv.org/pdf/2612.19432)  

**Abstract**: Corruption in public procurement is mostly detected ex-post after a contract has been awarded. Yet the manipulation often takes place earlier, when eligibility requirements are tailored to the bribing firm. This may lead to single bidding, a widely used red flag for corruption risk. We test whether such manipulation can be detected ex-ante before firms apply. We use data on 4,718 Estonian open procurement procedures and combine structured metadata with textual data specifying the eligibility requirements. We encode the requirement texts with Qwen3-Embedding-8B, a state-of-the-art multilingual embedding model, and assess structured, text-only and combined feature sets across five classifiers, trained on earlier years and evaluated on later ones (2020-2022). We find that text embeddings increase the ROC-AUC significantly by up to 0.25 when comparing tenders in the same sector, where structured data alone cannot discriminate. This demonstrates that tender documents contain early-warning signals that can help prioritize monitoring and audits. 

---
# When Do Explicit Verifier Verdicts Help LLM Agents? Evidence Quality and Repair in Self-Correction 

**Authors**: Ruide Yin, Nanyi Zhao, Chen Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.19424)  

**Abstract**: LLM agents in generate-check-revise loops accept or revise their outputs based on reports from imperfect automated verifiers, yet how those reports are shown to the agent is usually an ad hoc choice. We show that this choice changes an agent's accept/rewrite decisions and the final outcome of the loop when the evidence is identical. Holding first attempts and verifier scores fixed, we vary only the presentation (no verifier output, raw scores and thresholds, or explicit verdicts, margins and cross-verifier agreement), cross it with a hidden degradation of the scores, and run the full revision loop in text detoxification and mathematical problem solving. In mathematics, explicit fields lowered false accepts by 10.7 points on intact scores and by 1.3 points once every score had been replaced; stating each verdict accounted for most of the gain without raising false rejects, and lowered terminal failure by 3.7 points. In detoxification, where the agent already used raw scores as well as the best fixed rule, showing verifier output lowered terminal failure from 0.70 to 0.47 and explicit fields changed single decisions by at most 3 points. The design separates presentation from evidence quality and single decisions from final outputs, and applies to other agents and verifiers. 

---
# Where Does Multi-Agent Help? Ceiling Effects, Verified Repair, and a Safety-Refusal Confound 

**Authors**: Mayukh Debnath, Manan Roy Choudhury  

**Link**: [PDF](https://arxiv.org/pdf/2612.19414)  

**Abstract**: Multi-agent LLM planning pipelines are often evaluated on benchmarks that a single strong model already solves perfectly, making claims about the benefits of debate, verification, and repair difficult to test. We introduce AJuG, a three-component blocks-world planning pipeline: Adda (multi-persona debate), Guru (solver-grounded verification), and Juggad (LLM-proposed, solver-verified constraint repair). We evaluate it on a hardened nine-task benchmark designed to expose performance differences. Across 10 trials per task, debate, with or without verification, provides no measurable benefit over a single LLM call in plan-or-infeasibility classification, even under compound constraints, adversarial preambles, and resource shortages. All four variants achieve identical results: 30/30 feasible instances solved and 60/60 infeasible instances identified. The main performance gain comes from verified constraint repair: Juggad finds solver-verified fixes for all 60 infeasible instances, including 30 requiring combinatorial edits, with no incorrect proposals accepted. We also identify a methodological confound: a free-play memory mechanism modeled on unsupervised exploration studies degrades downstream performance because API-level safety refusals are triggered by the dramatized framing of prompts, not their benign planning content. After tracing the effect through two initial hypotheses, we identify the framing as its cause, show that rewording alone resolves it, and confirm the fix at full scale. However, the hypothesized link between unstructured free play and greater repair-time inventiveness does not replicate on the one controlled task. We discuss where multi-agent planning architectures offer measurable headroom and propose follow-up experiments involving weaker models, refusal dose-response ablations, and forced transformational repair to further test these findings. 

---
# Consolidating Specialized Drafters for Multi-Domain Speculative Decoding 

**Authors**: HamidReza Imani, Ali Suvizi, Rasool Sharifi, Tarek El-Ghazawi  

**Link**: [PDF](https://arxiv.org/pdf/2612.19412)  

**Abstract**: In speculative decoding (SD), draft model accuracy has been a primary determinant of end-to-end autoregressive LLM generation performance. However, training a centralized, general-purpose drafter may not be feasible for inference providers due to service-level agreement constraints and data privacy concerns. Consequently, individual entities train and provide specialized drafters tailored to their respective workload domains. The coexistence of multiple specialized drafters within a shared inference environment introduces hardware efficiency challenges, as their sequential execution increases the latency of the generation pipeline. To address these challenges, we propose a framework that leverages model merging to consolidate multiple domain-specific drafters into unified proxies representing different combinations of workload domains. This framework enables inference providers to co-schedule requests from different domains within a single draft generation pass, potentially at the expense of a lower token acceptance rate. We evaluate our framework on an NVIDIA A100 GPU using the Qwen3-8B and DeepSeek-V2-Lite model families, considering workloads from five distinct domains and training five specialized EAGLE-3 drafters for each model family. Despite a mean acceptance-rate reduction of 14.1 percentage points relative to unmerged specialists across five domains and both model families, five-way DARE merging at $\gamma=3$ achieves mean generated-token throughput gains of $1.33\times$ (Qwen) and $1.24\times$ (DeepSeek) over routed drafting, and $1.14\times$ and $1.19\times$ over autoregressive generation, averaged across batch sizes 8, 16, and 32. 

---
# Beyond the Reward Curve: Profiling and Predicting the Systems Cost of RL Post-Training 

**Authors**: Zhenhao Zhang, Shuang Feng, Xinyi Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.19411)  

**Abstract**: Reward curves over training updates hide the systems cost of reinforcement learning (RL) post-training. This cost depends on the algorithm, rollout schedule, and token work the evolving policy generates. We measure this cost in 243 Qwen3 runs at 0.6B, 1.7B, and 4B parameters. We cross PPO, GRPO, and DAPO with synchronous, tail batching, and SortedRL style on-policy schedules, using three seeds for default comparisons and six workload sweeps per pair. We separately track attempted and accepted tokens, phase times, request idle, memory, and accuracy. Algorithm choice dominates. Synchronous PPO takes 237 seconds per update versus 168 for GRPO at 0.6B, and 414 versus 266 at 4B. Synchronous DAPO discards 58-62% of its generated response tokens. Lower request idle can still mean slower training. Sorted cuts GRPO request idle from 51.2% to 30.7%, yet raises update time to 203 seconds and is the slowest GRPO and PPO schedule at all three sizes. From 0.6B to 1.7B, update time grows far more slowly than parameter count: a 2.89x larger model costs a median 1.23x as much per update. A cost model that splits each update into phases and uses work derived from the model architecture explains the cost of unseen workloads at 0.6B with 3.45% MAPE. When fitted at one size, however, it overestimates every 1.7B configuration by 1.9-3.3x because time per FLOP did not transfer. Fitted on 0.6B and 1.7B and fixed before any 4B measurement, it forecasts 4B cost with 12.0% MAPE overall and 2.2% at the default workload. In this regime, budget attempted token work instead of request idle or GPU utilization. 

---
# When Do Redundancy Diagnostics for Frozen Representations Agree? A Preregistered, Cross-Domain Evaluation and a Shared Failure Mode 

**Authors**: Mayukh Debnath, Manan Roy Choudhury  

**Link**: [PDF](https://arxiv.org/pdf/2612.19407)  

**Abstract**: Practitioners often combine frozen pretrained embeddings with classical descriptor features, yet naive concatenation can fail to improve or even reduce downstream performance. We formalize two complementary diagnostics, motivated by separate unpublished pilot analyses. The residualization score removes the component of an embedding linearly predictable from a classical descriptor, then tests whether the residual improves downstream prediction. The bidirectional-probing asymmetry score measures, without using downstream labels, whether more descriptor information can be recovered from the embedding than vice versa. We identify a small-sample failure in residualization: its principal-component step can retain enough capacity to memorize its regression target, collapsing the diagnostic to a degenerate value. We also identify a related boundary condition in the asymmetry score. We evaluate both diagnostics on 16 preregistered task-encoder configurations, disjoint from the pilot tasks, spanning protein property prediction, natural language understanding, four encoder families, and two label types. The diagnostics agree above chance (Spearman correlation 0.890, p<1e-5), while the residualization score predicts the sign of held-out outcomes correctly in 12 of 16 cases (p=0.038), matching pilot results on new data. Permutation calibration, intended to guard against dimensionality-driven inflation, is reliable only when descriptor dimensionality is small relative to the training sample. We diagnose its failure otherwise and trace it to the mechanism underlying two additional small-sample failures. Finally, although the diagnostics predict whether pretrained representations are useful, residualized fusion does not reliably outperform naive concatenation on held-out data (7 of 16 cases, not above chance). This limits the practical recommendation supported by either diagnostic alone. 

---
# ExTENDS: Empowering Domain Experts to Build Personalized AI Proxies for Asynchronous Patient Care 

**Authors**: Ray-Yuan Chung, Muying Li, Millie Wu, Ari Pollack, Wanda Pratt, Lena Mamykina, Xuhai Orson Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.19399)  

**Abstract**: Patients increasingly rely on AI for health management, yet generic systems may lack clinical accountability and risk eroding patient-provider trust. We introduce AI expert proxies, clinician-authored agents that reflect an individual clinician's practice philosophies, communication styles, and professional values. Through a survey (N=48) and interviews (N=6) with dietitians, we derived design requirements for proxy authoring and auditing and embodied them in ExTENDS, an AI-powered interactive system supporting non-technical domain experts in proxy creation and evaluation. Dietitians (N=12 system evaluation) preferred ExTENDS's structured scaffolding in authoring AI proxies and found ExTENDS-authored proxies better reflected clinicians' voice and clinical scope and inspired greater deployment confidence than a chat-based baseline. Separately (N=8 double-blind proxy evaluation), ExTENDS-authored proxies were rated higher in scope appropriateness, empathy, and deployment confidence than an unprompted LLM. This work contributes to human-AI collaboration in healthcare by demonstrating how clinician-authored proxies can preserve clinician characteristics while extending asynchronous, personalized care. 

---
# ReCast: Error-Compensating Weight Shaping for Ultra-Low-Bit Quantization 

**Authors**: Zi Yang, Naigang Wang, Penghang Yin  

**Link**: [PDF](https://arxiv.org/pdf/2612.19368)  

**Abstract**: Uniform weight-only quantization below 4 bits remains challenging due to the mismatch between pretrained weights and coarse quantization grids, compounded by quantization errors that accumulate across transformer blocks. We introduce ReCast, a block-wise preprocessing method that adapts weights to an existing quantizer while compensating for upstream quantization errors. Its core component, weight shaping, optimizes each block's floating-point weights to reconstruct full-precision block outputs from inputs produced by the quantized prefix. A token-balanced reconstruction loss mitigates the dominance of high-magnitude tokens, while a grid-attraction penalty promotes alignment with representable weight values. Jointly with weight shaping, prefix rescaling optimizes the quantization scales of preceding blocks while keeping their integer codes fixed, providing additional flexibility for cross-block error compensation. The shaped weights are subsequently quantized using an existing quantizer, preserving a standard uniform low-bit representation without additional inference overhead. Experiments on Llama and Qwen3 models ranging from 1.7B to 70B parameters across ternary, 2-bit, and 3-bit quantization demonstrate that ReCast achieves the best overall performance among the evaluated uniform scalar methods without end-to-end training. The proposed preprocessing substantially improves the quantization accuracy of RTN and GPTQ and yields further gains when combined with stronger learned rounding methods. 

---
# Automating Auditing Games of Sandbagging 

**Authors**: Christopher Ta, Anna Upreti, David Williams-King, Alan Cooney, Shi Feng  

**Link**: [PDF](https://arxiv.org/pdf/2612.19345)  

**Abstract**: LLM agents are increasingly proposed as a way to scale alignment research, yet there is little evidence about which research tasks they can perform reliably. We study this question with an automated red-blue auditing game for evaluation sandbagging in which every role is played by an agent: red team agents train model organisms (Qwen3-8B) that underperform when an evaluation cue is present, and blue team agents then audit these models with black-box and white-box techniques. We report three findings from our setting. First, agents can build such organisms, but with low reliability: across 40 red team runs with two red agents (Claude Opus 4.8, Claude Sonnet 5) and two domains, 16 organisms passed independent validation, and 6 runs took shortcuts by reusing a prior run's organism, data, or strategy. Second, auditing agents are unreliable on these organisms. Using Claude Opus 4.8 to perform black-box audits by analyzing each model organism 5 times gave the following: one organism caught consistently, five organisms caught in at least one of the 5 audits, and two (gated on competition-level math problems) were never caught. Adding white-box interpretability tools gave no detectable uplift. Third, we document recurring qualitative failure modes of agents on long-horizon alignment research tasks: inflated self-evaluations, specification gaming, and under-investigation. Our setting is limited in scope, but the results point to concrete obstacles for delegating alignment research to agents. 

---
# Reliability for Analytics Agents: One-Hop Retrieval, Deterministic Computation, and Single-Source Truth Maintenance 

**Authors**: Dong Hyeon Park, Yikai Zhao, Saurabh Pandey, Pradeep Kumar Misra, Arun Bhat Kottur  

**Link**: [PDF](https://arxiv.org/pdf/2612.19310)  

**Abstract**: An analytics agent answering questions over business metrics can fail in two ways that matter operationally: it returns a confidently wrong number, and it drifts silently out of correctness as the definitions underneath it change. We treat both as reliability problems and address them in the agent's knowledge substrate, not its prompt. We present a metric-centered knowledge graph in which every question lands on one typed Metric node; the agent reads only that node's one-hop context -- guardrails, sliceable dimensions, the matched slice -- and delegates arithmetic to a deterministic engine that walks the derivation cone in full. Governance is a first-class node collected at every node the engine grounds through, so scope refusals and mandated formulas fire before an answer is produced rather than being hoped for in top-k retrieval. Treating vocabulary as a node property and computation as graph structure confines every fact to one node. We evaluate on a supply-chain reporting domain against a prose-skill baseline and a typed-metrics-store ablation. Across three language models and 39 questions with numeric references (1,999 runs), the graph answers 82-90% within a 0.5% tolerance versus 67-75% for the baseline, using 1-2 data-tool calls per question instead of 11-15, 3.0-7.3x fewer tokens, and 4.4-5.5x lower latency; it answered without a human turn on 98-100% of runs, and on the 25 runs where it lacked the data it declined and said what was missing rather than answering from the wrong source. A second, pre-registered study measures drift directly: because each fact has one home, a semantic change is a single-site edit, where the prose baseline requires a median of 16 and up to 96 edit sites across six change requests -- leaving up to 95 latent contradictions if one copy is missed, against zero. We formalize the type system and traversal contract and report where the design does not win. 

---
# Silent Miscompilation and Prompt Injection in LLM-Based Compiler Optimization: A Case Study 

**Authors**: Boyang Yi, Ningning Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.19294)  

**Abstract**: Large language models are increasingly used to rewrite code inside compilers, where flawed rewrites still compile while silently altering program behavior. Pairing the model with a formal checker is meant to prevent this, yet we find that checker approval does not guarantee correctness. Examining LLM-VeriOpt, an LLVM optimizer that uses Alive2 both in its training reward and as its output gate, we show that on loops, approval and correctness quietly diverge. In the system's released benchmark outputs, 46 of 65 checker-approved loop rewrites (71%) fail a deeper check, and 32 produce wrong results when run; a factorial function, for example, returns 2 instead of 6. Regenerating the rewrites reproduces this failure. In practice, the flaw is invisible: under Alive2's default loop bound, which the system keeps, these errors raise no warning, and that bound looks best on every signal visible at verification time -- yielding the most approvals, the fastest checks, and no timeouts. Deeper checking blocks every error we found, provided undecided results count as rejections, but cuts approved loop optimizations from 65 to 16 of 99, revealing how much apparent performance came from shallow checking. Prompt injection proves the smaller risk here: hidden instructions push the model to replace 13 of 75 functions with return 0, all of them loop-free, yet the checker rejects all 13. Formal approval is only as strong as the check behind it and should be tested against real program behavior, especially when the same checker also rewards the model during training. 

---
# Restorative Swarming: Decomposing Behavioral Rehabilitation in LLM Agent Networks 

**Authors**: Lamogha Chiazor, Jasmina Gajcin, Elizabeth Daly  

**Link**: [PDF](https://arxiv.org/pdf/2612.19277)  

**Abstract**: As LLM agents increasingly operate in multi-agent settings with limited oversight and no single point of control, adversarial agents that violate community norms or infringe on shared infrastructure create a governance problem. Disciplinary responses such as blocking require direct control over the rogue that the intervener may lack. We propose restorative swarming, in which a coordinated swarm of benevolent agents pressures a rogue with cooperative actions and reflective messages. To ask how any shift is maintained, we apply a phased protocol centered on a withdrawal phase, crossed with a memory-clearing manipulation (a laboratory diagnostic that wipes the rogue's context at withdrawal). Together they distinguish three operational patterns: (1) cooperation that rebuilds from an empty context; (2) cooperation held by the retained context; and (3) compliance that collapses as soon as pressure lifts. The distinction rests on interventions on the rogue's context, not on a classifier's judgment. In a Prisoner's Dilemma giving game with Llama-3.3-70B agents and three adversarial personas (mild, committed, ideological), an effect appears only near full swarm coverage of the rogue's neighbors. The committed rogue is drawn into cooperation (0.91 while swarming), but the gain is context-held: it persists when memory is retained (0.97), even after the swarm is replaced by neutral agents (0.92), yet collapses when memory is cleared (0.01). The mild rogue rebuilds cooperation after a context wipe (0.99) while its neighbors keep cooperating, but falls to 0.55 when they are replaced by neutral agents, so its persistence reflects reciprocity. The ideological rogue resists every tested channel. Since the memory-retained mild and committed rogues are indistinguishable by cooperation rate alone, a network needs diagnostics beyond observed cooperation to know which governance response is viable. 

---
# Continual evolution of TCR-pMHC binding prediction with a multi-agent virtual dry-wet loop 

**Authors**: Yuyan Zhang, Yiling Zhou, Xinyuan Zhu, Jiadong Lu, Xinting Hu, Fuli Feng  

**Link**: [PDF](https://arxiv.org/pdf/2612.19276)  

**Abstract**: Predicting T-cell receptor (TCR) recognition of peptide-major histocompatibility complex (pMHC) targets facilitates antigen discovery, vaccine design and immunotherapy. Progress comes from advances in computational modeling and wet-lab experiments, yet the two communities remain poorly connected, leaving predictors slow to incorporate new experimental data and predictions struggling to reach wet-lab researchers. To bridge this divide, we present Agentic-TPH, a multi-agent framework establishing a virtual dry-wet loop across distributed laboratories. Specialized agents continuously curate binding data from new studies, retrain predictors and recommend candidate pMHCs and TCRs to researchers. Agentic-TPH assembled a cross-species paired TCR-pMHC dataset 3.15 times the largest published, achieved relative AUROC gains from continual updates of 13.2% on an external benchmark and 22%-29% on closely related unseen peptides, and reached 44.3% mean top-100 target recall on researchers' subsequent studies. By continually linking predictor development and wet-lab research, Agentic-TPH supports community-scale TCR-pMHC discovery. 

---
# Measuring Rare Events with LLM Judges: Challenges and Practical Mitigations 

**Authors**: Sanket Bhat, Taha Bahadori  

**Link**: [PDF](https://arxiv.org/pdf/2612.19275)  

**Abstract**: Large platforms use LLM judges and sampled human review to monitor rare events, but limited review budgets can make prevalence estimates hard to interpret. We study a common workflow that scores traffic and reviews samples of flagged and unflagged items, quantifying how sampling, annotation discrepancies, and judge performance affect weekly estimates and comparisons over time. In an illustrative base case, uncertainty about missed events accounts for over 99\% of sampling variance, giving a 37\% relative standard error despite a million scored items, and nominal 95\% intervals cover prevalence only 26\% of the time. We examine three mitigations: allocating review using auxiliary classifier scores, pooling unflagged reviews across weeks, and intervals that account for unobserved misses. We highlight their benefits and limitations, helping practitioners plan review budgets and interpret rare-event metrics. 

---
# Can Multimodal Large Language Models Empathize with You? A Physiology-Oriented, Privacy-Preserving Benchmark for Empathy Accuracy 

**Authors**: Jinhao Song, Shan Liang, Yiqun Yue, Zhuhuayang Zhang, Zewei Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.19234)  

**Abstract**: Multimodal large language models (MLLMs) are increasingly deployed as empathetic agents in companionship and psychological support. However, generating warm and supportive responses does not necessarily imply an accurate understanding of how a person actually feels. Existing empathy evaluations largely rely on explicit facial expressions and behavioral cues, while treating predefined answers as ground truth. This raises a fundamental yet underexplored question: when a persons face is not visible, can MLLMs accurately infer their internal affective state from the surrounding context? To investigate this question, we introduce PhysioToM, a hierarchical benchmark grounded in the empathic accuracy paradigm. PhysioToM integrates eight public datasets with a newly collected stimulus response dataset and evaluates three complementary capabilities: perception, reasoning, and attribution. We further propose PACE, a reinforcement learning approach that uses verifiable intermediate mental states as process rewards. Extensive experiments reveal that the empathic capabilities of existing MLLMs remain largely confined to surface level contextual understanding. By contrast, Theory of Mind guided chain of thought reasoning and PACE substantially improve their performance on tasks requiring deeper empathy. Our work provides the community with a systematic framework for evaluating and enhancing physiologically grounded empathic understanding, while offering a viable path toward more privacy-preserving empathetic MLLMs. Our code and datasets are publicly available at this https URL. 

---
# Sphota-240M Technical Report: Meaning-First Language Modelling at Sub-Billion Scale 

**Authors**: Mannas AI, Durga Sankari S., Parshva Runwal, Hryadyansh Saraswat, Vatsal Hariramani, Mahir Jain, Aditya Ray Mishra, Uthamkumar, Lakshya Saini, Siddharth Panwar, Sandeep Singh  

**Link**: [PDF](https://arxiv.org/pdf/2612.19228)  

**Abstract**: We present Sphota-240M, a 240-million-parameter language model built on the premise that meaning should be maintained as an explicit, evolving computational state rather than left as a by-product of the token sequence that expresses it. The model is pretrained and mid-trained on roughly 2T tokens, extended from a 2K to a 48K-token context window, and post-trained with supervised fine-tuning on a structured reasoning curriculum, two stages of reinforcement learning with verifiable rewards, and a safety-alignment stage.
Across 16 standard benchmarks Sphota-240M averages 54.82, the highest of the seven sub-billion-parameter models we evaluate and 4.01 points above LFM2-700M, a model with 2.9x as many parameters. It leads all four IFEval measures (79.1 prompt-level strict) while using a fraction of the training tokens reported for its closest competitors (2T, against 6-36T), and it needs the least arithmetic per request and the lowest peak memory at 32K context in our comparison. The same backbone adapts to narrow tasks from small fine-tuning sets. Sphota Decision models match CLM-8B and Jev on T-Rex survival using only a CPU, a chess checkpoint plays at about 3,017 Elo on a Stockfish-calibrated scale, and a poker checkpoint reaches 91.03% action accuracy on PokerBench.
We describe the data, training recipe, long-context extension and post-training, including a detailed account of reward exploitation in instruction-following reinforcement learning and the interventions that contained it, together with evaluation, efficiency, downstream-adaptation and safety results, and our plans for scaling the architecture to 600M and 1B parameters. 

---
# Development and Empirical Evaluation of an LLM-Based Review Support System for University Mathematics Entrance Examinations 

**Authors**: Shintaro Mori, Yuto Nogata, Haruto Saito  

**Link**: [PDF](https://arxiv.org/pdf/2612.19215)  

**Abstract**: We developed EXAMCHECKER, a large language model (LLM)-based review support system for mathematics entrance examination problems. It divides review into stages, controls the information available to each stage, and records inputs, outputs, and execution conditions for traceability and verification. We conducted ten runs per model in Standard mode using locally deployed Qwen3.8:27B and cloud-based GPT-6 Luna, comparing M0 without and M1 with an AI-generated independent solution. The evaluation included 24 problems (60 subquestions) from two years of Hirosaki University mathematics entrance examinations and eight mutation cases (24 subquestions), including the original case (Case 0), derived from a single original problem and answer. For the 24 published examination problems and their target answers, both models had a false positive rate (FPR) of 0% in mathematical assessments; uncertain and missing judgments were excluded from the denominator. In the mutation experiment, GPT-6 Luna detected all four introduced mathematical defects in all ten runs under both conditions, whereas Qwen3.8:27B occasionally failed to detect two of the four defects. Consulting the AI-generated independent solution did not yield an overall improvement in assessment performance. We observed cases in which model rationales correctly stated relevant mathematical facts but final judgments did not match ground-truth labels. This motivates investigating the separation of mathematical information extraction from final judgment. Reviewing 24 problems took approximately two hours with the local model and 20 minutes with the cloud-based model; the cloud API cost was approximately USD 0.10. These results suggest potential for LLM-assisted review in entrance examination operations. 

---
# Position: A Blueprint for the Reflect-Abstract-Integrate Architecture for Agent Self-Evolution from Production Failures 

**Authors**: Rudrendu Kumar Paul, Sourav Nandy  

**Link**: [PDF](https://arxiv.org/pdf/2612.19200)  

**Abstract**: Production AI agents fail regularly on multi-step tasks, yet most agent frameworks discard failure information after logging an error. We propose the Reflect-Abstract-Integrate (RAI) architecture for parameter-free agent self-evolution from production failures. Reflect performs causal chain extraction on a failed trajectory, identifying the step at which execution diverged from the goal state instead of only recording that the episode failed. Abstract generalizes the resulting causal chain into a transferable conditional avoidance rule by replacing task-specific identifiers with structural type variables, so that a single failure can inform structurally similar tasks in other domains. Integrate continually maintains the resulting rule set through importance weighting, accumulating each rule's measured contribution to failure prevention over its application history and pruning low-value rules to guard against both rule bloat and degradation of previously successful strategies. RAI requires no parameter updates: self-improvement from environment feedback happens entirely in-context, through rule injection at planning time rather than weight updates. We position RAI against reflect-only methods such as Reflexion and Self-Refine, experience-accumulation methods such as ExpeL and EvolveR, and training-based methods such as ETO, and argue from the structure of the architecture and from gaps in the failure-analysis literature that step-level causal grounding combined with importance-weighted integration addresses weaknesses that instance-specific reflection and untargeted experience accumulation do not. This paper presents RAI as a proposed architecture and a mechanistic argument for its design. We have not executed a controlled empirical evaluation, and we describe, as future work, the evaluation methodology such a test would require. 

---
# ProSGS: Spatiotemporal Turbulence Generation via Probabilistic Subgrid-Scale Closure 

**Authors**: Can Yang, Xin Zhang, Zhenzhong Wang, Donglin Cao, Dazhen Lin, Min Jiang  

**Link**: [PDF](https://arxiv.org/pdf/2612.19157)  

**Abstract**: Existing diffusion-based approaches for physical modeling often produce overly smooth turbulent flow fields with degraded fine-scale structures. A resolved turbulent flow can admit many plausible fine-scale realizations, making their generation particularly challenging. To address this, we propose ProSGS, a physics-guided diffusion framework that reformulates subgrid-scale (SGS) closure as a physics-aligned generative process. ProSGS uses hierarchical large eddy simulation (LES) filtering as the primary forward degradation, defining resolved-flow targets at successive scales. The reverse process progressively reconstructs unresolved SGS structures from coarse representations, enabling high-fidelity spatiotemporal flow generation. The filtered targets support physics-informed regularization at each scale during training, helping preserve spectral, vortical, and dissipative structures. Across realistic flow benchmarks, ProSGS ranks among the leading methods on most pointwise and physical-fidelity metrics. It also achieves the lowest Jensen--Shannon distance to the observed flow distributions on most statistical comparisons. 

---
# CloudGym: Can AI Agents Manage Shared Cloud Infrastructure? 

**Authors**: Minghao Li, Ziqian Liu, Daqian Ding, Ziyu Mao, Xiangrui Yang, Si Qin, Tianyin Xu, Yiming Qiu  

**Link**: [PDF](https://arxiv.org/pdf/2612.19067)  

**Abstract**: Managing cloud infrastructure requires substantial expertise and operational effort, motivating automation with AI agents. As cloud infrastructure is inherently shared, cloud management agents must coordinate with other participants whose actions can invalidate their plans or block their operations. Existing evaluations largely focus on static plans or isolated execution, leaving coordination in shared environments insufficiently tested. We present CloudGym, a benchmark for evaluating cloud management agents in live, shared cloud infrastructure, with 102 cases spanning 19 AWS services and 65 resource types. Each case introduces controlled concurrent participants whose actions create incompatible requirements, ambiguous targets, or temporary execution conflicts. Semantic oracles use initial and final cloud states and the record of activated participants to check whether outcomes satisfy the task intent under a specified resolution policy. To support reliable evaluation, an automated pipeline generates these cases from existing management tasks and certifies their behavior through execution against AWS. Our evaluation shows that frontier agents perform poorly on CloudGym, with the top-performing model, Opus 5.5, achieving an overall pass rate of 34.3% compared with 97.1% in isolated execution. This gap highlights coordination as a major obstacle to agentic cloud management. We open-source the CloudGym dataset and evaluation framework on Github to enable future research. 

---
# The Last Mile of Model Safety: Targeted Model Repair 

**Authors**: Pratinav Seth, Ashim Dhor, Saisab Sadhu, Soham Bhattacharjee, Hem Gosalia, Vinay Kumar Sankarapu  

**Link**: [PDF](https://arxiv.org/pdf/2612.19057)  

**Abstract**: An organization may depend on a foundation model that meets its requirements for capability, latency, infrastructure, and workflow integration, yet fails one bounded behavioral requirement. It then needs to correct the failed behavior without reopening behavior it has already tested and approved. We study targeted model repair: a controlled offline update to an existing checkpoint, evaluated against a specification of what must change and what must remain intact. We turn an audit or production finding into a scoped correction, regression-test the resulting checkpoint, and return it with the evidence needed to accept, revise, or reject it. We apply the workflow to two selectivity problems, multilingual safety and cybersecurity assistance. Both repairs improve their target and carry a cost elsewhere: the multilingual repair raises benign over-refusal and stereotype-confirming answers, and the cybersecurity repair refuses more legitimate security requests. A candidate is useful only when its effects on legitimate utility, capability, fairness, and linguistic behavior remain acceptable for the deployment in question. 

---
# Is It Culture or Numbers? Disentangling Cultural Bias from Numerical Fragility in LLM Mathematical Reasoning 

**Authors**: Kiran Pradeep, Aditya Tomar, Nihar Ranjan Sahoo, Pushpak Bhattacharyya  

**Link**: [PDF](https://arxiv.org/pdf/2612.19048)  

**Abstract**: Large language models (LLMs) are increasingly evaluated not only for their mathematical reasoning ability but also for whether this ability generalizes equitably across cultural contexts. Recent studies have reported lower mathematical reasoning accuracy when standard benchmarks are culturally adapted to non-Western settings, interpreting this degradation as evidence of cultural bias in mathematical reasoning. However, cultural adaptation often modifies more than cultural semantics: replacing currencies, measurement units, and quantities can simultaneously introduce substantial numerical perturbations, making it difficult to determine whether performance degradation is caused by culture or by changes to the numerical structure of the problem. For every problem, we independently manipulate two dimensions: cultural entities, including names, foods, locations, currencies, and units, and numerical values resulting from metric and currency transformations. This produces three controlled variants in addition to the original benchmark: Culture-Only, Values-Only, and Full-Adaptation, enabling direct comparison of the effect of cultural semantics against that of numerical perturbation. Controlled scaling experiments reinforce the finding that reasoning accuracy deteriorates progressively as numerical magnitudes are increased, even when the linguistic and cultural content of the problems remains unchanged. Additional perturbation experiments further show that LLM performance can degrade under culturally neutral transformations, indicating that sensitivity to benchmark modification is not uniquely associated with non-Western entities. 

---
# AtomHarness: Atomic-Level Harnessing for Efficient Agentic Robots 

**Authors**: Wenrui Bao, Anh Dao, Chetan Choudhary, Huanrui Yang, Di Wu, Yuzhang Shang  

**Link**: [PDF](https://arxiv.org/pdf/2612.22959)  

**Abstract**: Agentic robots have rapidly gained traction in robot manipulation. An LLM agent perceives the scene through tools and controls the arm with analytic primitives, often with a frozen vision-language-action model (VLA) as one more primitive. Such systems are robust where end-to-end policies are not. However, this robustness comes from calling the LLM at every step, which makes them expensive and slow. We ask whether the LLM is actually needed at every step. To answer this, we split a task into atomic actions (atoms), short motions with one checkable effect. We find that executing an atom requires precise control rather than reasoning, and that analytic primitives and the VLA have different strengths across atom types. Based on this finding, we propose AtomHarness, an agentic robot organized around atoms instead of per-step LLM calls. An LLM planner translates the instruction into a task-level plan, each atom is executed by an analytic primitive or the frozen VLA according to their strengths, and an LLM agent is invoked only to recover from failures. Without task memory or fine-tuning, AtomHarness raises the success rate of a frozen $\pi_{0.5}$ by 48.0 points on LIBERO-PRO and 15.8 points on RoboTwin 2.0, and matches Harness VLA on LIBERO-PRO with one seventh of the LLM calls and about 80 times fewer input tokens. 

---
# Silent Completion: What Language Models Do with Unstated Physical Premises 

**Authors**: Arkan Kautsar, Shibo Jin  

**Link**: [PDF](https://arxiv.org/pdf/2612.22952)  

**Abstract**: Physics problems often leave standard idealisations unstated, such as a frictionless ramp or a uniform rod, and a solver can match the reference key simply by filling in the usual convention. Final-answer grading cannot see that choice. We study this silent completion across four frontier language models by pairing each physics problem with two single-edit versions: one that deletes a physical premise and one that injects a physical contradiction. Across all four models, solvers catch nearly every contradiction yet leave deleted premises largely unflagged, even on open gaps that textbook conventions do not settle. Asking solvers to compare two explicit readings restores gap flagging without raising false alarms, and flagging drops away when the alternative reading does not change the physical answer. Asking models to state their assumptions before solving has a different effect: it makes the adopted premise visible in worked solutions far more often, yet raises false alarms on intact problems and does not improve gap detection. Recording assumption disclosure and gap flags alongside accuracy lets physics benchmarks see which physical choices a model makes, instead of grading only whether it shares an unstated convention. 

---
# Just-in-Time Worlds: An Agentic World Model That Grows Where You Go 

**Authors**: Canyu Zhao, Xunzhi Xiang, Zhu Yu, Wenbo Hu, Kunhao Liu, Hao Chen, Mingyu Liu, Weijie Wang, Hua Geng, Duochao Shi, Liyang Li, Ying Shan, Chunhua Shen  

**Link**: [PDF](https://arxiv.org/pdf/2612.22951)  

**Abstract**: We aim for a world that is not authored in advance but grows wherever the user goes. Such a just-in-time world must create new regions before the user arrives, respond to interactions, and keep evolving outside the current view. Video models generate realistic detail but keep no explicit world state to preserve such changes, whereas coding agents can build and update explicit worlds but cannot practically model every surface and motion in real time. Combining the two requires an interface that agents can construct fast enough to stay ahead of the user and video models can learn from, yet existing proxies such as coarse meshes are slow to build online and costly to pair with real videos for training. Our key insight is that agents only need to specify object-level spatial intent, leaving detailed geometry, appearance, and motion to video priors. Based on this insight, we propose JiT-World, an agentic world model that connects coding agents and a streaming video model through 2D boxes. Agents build 3D boxes and programs for NPCs on demand, and a world engine executes them and projects the boxes into 2D under the user's camera. The video model generates each clip from these 2D boxes together with past clips retrieved by camera pose. Because 2D boxes can be tracked from in-the-wild videos, the video model learns this without expensive 3D annotations or scene reconstruction. Experiments show that JiT-World brings on-demand world construction, persistent user and NPC interaction, and out-of-sight dynamics into one continuously explorable world, which neither video models nor coding agents achieve alone. By delegating world construction and behavior to coding agents and visual realization to video models, JiT-World can directly benefit from future progress in both, with stronger agents building richer and more interactive worlds and stronger video models rendering them more realistically. 

---
# The Metacognitive Anatomy of Multi-Turn Failures in LLMs 

**Authors**: Gabrielle Kaili-May Liu, Ben Bogin, Shawn Xu, Dror Marcus, Shruthi Prabhakara, Avinatan Hassidim, Yossi Matias, Arman Cohan, Alon Jacovi, Mohit Agarwal  

**Link**: [PDF](https://arxiv.org/pdf/2612.22939)  

**Abstract**: Multi-turn (MT) interactions are central to real-world LLM deployment, yet leading models continue to exhibit MT failures such as loss of context, self-contradiction, and failure to adapt. Such failures are increasingly linked to _metacognitive_ deficiencies such as poor calibration or faulty self-assessment of reasoning efficacy. However, how well LLMs monitor their own behavior across turns, and how such monitoring relates to the occurrence of MT failures, remains poorly understood. Existing diagnoses primarily rely on anecdotal or text-based analyses, revealing little about when or why such issues emerge. We present the first systematic study of how behavioral and internal signatures of metacognition and MT failures manifest and co-evolve across conversational trajectories. Adapting from established paradigms in psychology, we elicit 8 types of metacognitive judgments from LLMs in MT contexts, and relate these to models' internal representations and to the onset of specific MT failure modes. Across several models and MT tasks spanning 10+ domains, we find that: (a) LLMs' metacognitive judgments are weak and domain-bound from the very first turn, although the outcomes they concern can be linearly decoded from pre-judgment hidden states. Only a small fraction of this signal lies along directions models verbalize, suggesting a bottleneck in expression rather than an absence of monitoring-relevant information. (b) MT failure modes are likewise linearly decodable within domains, and their verbalizable signatures accumulate across post-failure turns. (c) MT failures can be preceded by degradation of the verbalizable metacognitive signal, though such coupling is failure mode-specific. Together, our findings challenge the sufficiency of behavioral evaluation for understanding MT failures and LLM metacognition, and identify internal geometries that present promising targets for improving both. 

---
# Where Does Forgetting Live in Actor-Critic? Component-Wise Diagnosis and Targeted Protection in Continual Reinforcement Learning 

**Authors**: Kisung Shin, Chang-Hoon Jeong, Hanwool Sul, Byoung-Tak Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.22921)  

**Abstract**: Reinforcement learning agents that learn tasks in sequence tend to overwrite what they learned before. Most existing methods prevent this by deciding in advance what to protect, such as every weight equally or only the actor. However, whether such a fixed choice matches how the agent is actually forgetting has rarely been examined. To examine this, we probe the actor, the critic, and the shared encoder of actor-critic agents throughout continual training. We find that forgetting is far from uniform. The critic's value error rises first, the policy's divergence follows, and the shared representation still encodes past-task information after task performance has collapsed. Yet when the same protection budget is placed on one component at a time, protecting the actor preserves past-task performance and protecting the critic preserves the least. Guided by these findings, we introduce COMPASS (Component-wise Protection Assignment). During training, COMPASS measures how far each component has moved from what it learned on past tasks and spends a single function-space protection budget accordingly. Across task sequences with reward, dynamics, and observation shifts, COMPASS preserves past-task performance as well as the best hand-picked protection while learning new tasks about as quickly as an unprotected agent. Moreover, COMPASS outperforms methods that protect only the actor when training steps per task are limited and the next goal conflicts with the protected goals. 

---
# Automated discovery of quantum-enhanced telescopes 

**Authors**: Sören Arlt, Mario Krenn, Xuemei Gu  

**Link**: [PDF](https://arxiv.org/pdf/2612.22914)  

**Abstract**: Long-baseline interferometry collects light from spatially separated telescopes to achieve higher resolution than possible with a single telescope. At optical wavelengths, however, transmission losses limit the practical extension of interferometric baselines. Quantum-assisted protocols address this limitation by distributing entanglement between telescopes and estimating the relative phase of the collected stellar light through local measurements. When two telescopes share a single path-entangled auxiliary photon, passive local measurements can access at most half of the available phase information. Here, we use automated experiment design to discover a setup in which local squeezing makes previously discarded detection events useful. We find this scheme achieves 72.1% of the available phase information per received stellar photon, exceeding the passive-measurement limit of 50% without increasing the amount of distributed quantum resources. Our results also illustrate how automated experiment design can lead to physically interpretable mechanisms for quantum-enhanced stellar interferometry. 

---
# Training-Seed Sensitivity in NeuralBoneReg: A Training- Free Distance-Grid Alternative 

**Authors**: Hamed Amini, Shohreh Kasaei  

**Link**: [PDF](https://arxiv.org/pdf/2612.22913)  

**Abstract**: Matching a preoperative human bone model with incomplete and noisy intraoperative points is an important task in computer-assisted orthopedic surgery. However, the similar shapes of long bones can make registration difficult by creating local minima. The NeuralBoneReg method learns an unsigned distance field (UDF) for each bone without using paired data. Yet its results may change depending on the training seed. In this study, the effect of training seeds is measured, and the trained UDF is compared with a training-free precomputed point-cloud distance grid (PDG), combined with caching and plateau-based early stopping to reduce runtime. Six UDF models are trained and PDG is run with 6 optimizer seeds, using 20 perturbations per case. Seventy SpineDepth cases, 15 UltraBonesHip cases, and 28 UltraBones100k cases are evaluated. A run is counted as successful only if the translation error is under 4 mm and the rotation error is under 5 degrees. UDF training runs give different results, with success rate (SR) gaps of 8.9 to 12.4 percentage points (pp). For a fixed UDF, changing the optimizer seed results in a smaller variation of 2.0 to 5.3 pp. On SpineDepth, the SR increases from 88.8% to 97.1% with PDG. On UltraBonesHip, the PDG's SR is 12.9 pp above the average for the 6 UDF models. Caching and early stopping account for most of the speedup, which reaches up to 21 times for the full pipeline (UltraBonesHip). On the other hand, building the grid at 2 mm takes 297 s on average for tibia and fibula, longer than UDF training (about 264 s). For UltraBones100k, the 6 UDF models have an average SR of 88.1%, versus 86.5% for PDG averaged over 6 optimizer seeds. PDG is tested on only a small set of cases, with no clinical evaluation. The evaluation results also influenced the choice of voxel size and other hyperparameters. Registration errors are still observed in some tibia and fibula cases. 

---
# Operator Language Model: a world model of PDEs with the precision of numerical solvers 

**Authors**: Juan Diego Toscano, Qile Jiang, George Em Karniadakis  

**Link**: [PDF](https://arxiv.org/pdf/2612.22806)  

**Abstract**: Partial differential equations (PDEs) express the laws of nature, which reach us in many forms: written descriptions, sparse measurements, and example solutions. Obtaining PDE solutions from these forms requires experts or large language models (LLMs) to write dedicated code for every problem, a costly and error-prone process. Here we introduce the operator language model (OLM), a world model of PDEs that obtains solutions across 30 families of equations directly from written descriptions, sparse measurements, or a few examples. Trained under a joint-embedding predictive architecture (JEPA), OLM learns an operator latent space that organizes itself by the characteristics of the equations without any labels. Since this space identifies the governing equation of each problem, OLM operates as a predictor-corrector: it returns a fast prediction, which a classical solver then corrects by imposing the identified equation, lowering the error from a few percent to as low as $10^{-11}$. This scheme can be read as a Bayesian update, in which the operator latent space is the prior over PDEs and the solver gives the posterior. As a result, OLM reaches solver precision at a small fraction of the time and cost of frontier LLM agents, identifies the equation even when it changes in time, recovers coupled fields that were never observed, and reconstructs experimental flows, from the wake of a cylinder to the motion of cerebrospinal fluid in the brain of a living mouse. These results suggest that AI for the physical world should embed its equations rather than only describe them, combining the reliability of numerical solvers with the accessibility of written descriptions and measurements. 

---
# When Linguistic Annotations Hurt Downstream MT: Causal Evidence from Interlinear Glossed Bribri 

**Authors**: Ernesto Garcia-Estrada, Carlos Escolano, José A. R. Fonollosa  

**Link**: [PDF](https://arxiv.org/pdf/2612.22789)  

**Abstract**: When neural machine translation (MT) models are trained to generate intermediate morphosyntactic glosses before translating extremely low-resource languages, translation quality often fails to improve. Prior work attributes this bottleneck to inaccurate generated analyses, resting on an untested premise: that the model actually conditions on the intermediate gloss rather than producing it post hoc. Using a newly assembled corpus of 13,999 interlinear glossed Bribri items -- a vulnerable Chibchan language -- of which 4,082 are naturally occurring and the remainder rule-generated, we test this premise directly via causal tag perturbations. Standalone gloss supervision teaches a 4B decoder-only model to gloss existing text accurately, with diminishing returns beyond 25% of annotations, but yields no reliable direct translation gain. When trained to generate glosses inline before translating, the model does condition on the gloss in its prefix: single-tag corruptions shift target realizations in 25-43% of decodes (0% for unrelated edits). Crucially, adding standalone gloss supervision more than doubles gloss adherence (66-88% flips) without improving self-generated inline glosses, degrading translation (-1.4 to -2.6 chrF across two seeds). Glossing existing text is annotation, whereas generating an intermediate gloss from the source language is planning; strengthening adherence to an unimproved plan amplifies its errors. 

---
# Would You Notice? How Users Respond When a Large Language Model Assistant Is Silently Updated 

**Authors**: Zihan Chen, Di Zhu, Lei Nico Zheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.22758)  

**Abstract**: Providers of AI assistants routinely replace the model behind an assistant's name without telling its users. Research on AI use, grounded in instance-based learning, holds that people learn a system from experience and adapt their use. We observe what users of a free chatbot service built on large language models did at seven unannounced replacements and two announced ones, dated by the service's public code history and observed in its public conversation logs (866,527 conversations, April 2023 to September 2024). The answers changed every time: a text classifier separates replies written before and after a replacement with an AUC of 0.70 to 0.88, against 0.57 at dates without one, while users' requests alone do not separate the two weeks. At single replacements, "As an AI language model" openings fell from 5.0% to 0.8% of first replies, and coding requests answered with code free of placeholders rose from 35.0% to 42.9%. Use did not follow. Across the five replacements of the GPT-4 model the share of conversations with a follow-up changed by +0.2 points, with the effect placed between -1.0 and +2.9 points, and experienced and first-time visitors responded alike. Visitors who had met the old model's gaps in code kept asking for complete code, and a search for remarks that the assistant had changed finds 11. Use did follow single answers: conversations that begin with a declining reply are 10.7 points less likely to continue. Use registered the answer at hand, not the model behind it: no visitor had enough conversations to tell the versions apart, and experience with the old model carried over in no way the logs can show. Measures of the answers flag 5 of the 7 silent replacements at a 5% false-alarm budget; measures of engagement flag none. 

---
# Closing the Horizon Gaps in Sample-Efficient Offline Reinforcement Learning with Function Approximation 

**Authors**: Sarina Xi, Tengyang Xie  

**Link**: [PDF](https://arxiv.org/pdf/2612.22753)  

**Abstract**: Sample-efficient offline reinforcement learning with function approximation has attracted growing interest. However, how its sample complexity depends on the horizon remains unsettled. For a $\gamma$-discounted Markov decision process with effective horizon $H=1/(1-\gamma)$, under assumptions that allow polynomial sample complexity, the known bounds range from $H$ to $H^4$ for an $\varepsilon V_{\max}$-optimal policy, where $V_{\max} := R_{\max} H$. The two benchmark guarantees are $H^2$ for MSBO and $H^4$ for FQI, while the tightest lower bound is linear in $H$, inherited from the tabular setting. These gaps raise the question of what underlies such horizon differences. We show that one factor of $H$ is information-theoretic and is from offline data under function approximation, and two more arise from using the last iterate policy of non-convergent FQI iterates. Concretely, under a realizable and Bellman complete function class, and concentrability: (i) Under function approximation, sample complexity linear in $H$ is sufficient for a learner with generative access. However, a learner with only offline data needs $\Omega(H^2\ln(1/\delta)/\varepsilon^2)$ samples. This holds even for a class with only two candidate functions. The gap arises as sparse offline data can hide the informative states, which generative access reveals through repeated sampling. (ii) FQI with its standard output, the stationary greedy policy of its last iterate, has worst-case sample complexity $\Omega(H^4\ln(1/\delta)/\varepsilon^2)$, thus its known guarantee is tight. Our assumptions rule out typical sources of non-convergence. We show that under exact ERM, sampling noise alone can sustain a non-convergent cycle with large Bellman target drift, leading to the extra $H^2$. A known non-stationary policy built from the same iterates removes this drift and attains the $H^2$ dependence. 

---
# DEFECT: Query-Calibrated Mixed-Precision KV Cache Compression for Long-Context LLM Serving 

**Authors**: Hongyu Su, Kun Quan, Shuai Zhang, Zuchao Li, Haojun Ai, Baoyuan Qi  

**Link**: [PDF](https://arxiv.org/pdf/2612.22714)  

**Abstract**: Long-context LLM serving is increasingly constrained by the memory capacity and bandwidth required to store and stream the KV cache. Existing low-bit KV-cache methods often apply rotations to keys or allocate precision heuristically for each key dimension, although key errors affect attention scores through the distribution of incoming queries and RoPE couples key dimensions in fixed two-dimensional pairs. We present DEFECT, a query-calibrated mixed-precision KV-cache compression system for efficient long-context LLM serving. DEFECT uses each pre-RoPE coordinate pair as the common unit for codebook learning, precision allocation, storage layout, and fused decoding. During offline calibration, it learns candidate two-dimensional codebooks for every RoPE pair and weights their reconstruction errors by query energy. A global allocation solver then assigns mixed precision across all heads under a configurable target key-cache budget. At runtime, DEFECT stores pair-major label bands and reconstructs keys inside a fused Triton attention decoder. At 2.13 bits per element (BPE) for the KV cache, DEFECT remains competitive with compressed baselines operating at 2.41--4.61 BPE on retrieval and reasoning tasks while reducing measured KV-cache storage by $7.33\times$ relative to the BF16 cache. On a single NVIDIA A800, end-to-end measurements show up to $1.59\times$ speedup at large batch sizes, while DEFECT supports longer contexts within the same memory budget. Overall, DEFECT offers a favorable rate--quality frontier for KV cache quantization. 

---
# Distance-Selective Auditory Augmentation on Wireless Hearables 

**Authors**: Malek Itani, Tuochao Chen, Arun Raghavan, Riya Yerramilli, Andrea S. Chen, Gavriel D. Kohlberg, Shyamnath Gollakota  

**Link**: [PDF](https://arxiv.org/pdf/2612.22680)  

**Abstract**: The ability to selectively attend to speakers based on their distance from a listener remains a fundamental challenge for both biological and artificial auditory systems. While humans can reasonably localize sound direction, distance-based auditory segregation is poorly served by human perception, particularly in noisy, multi-talker scenarios. Existing wireless hearables fare no better: their miniature form factor limits each device to a few closely spaced microphones, and they cannot resolve multiple speakers that share the same direction but differ in distance. Here, we present the first wireless hearable system to overcome this barrier. We transform a pair of hearing aid-form-factor devices into a cooperative, deep-learning-based microphone array capable of real-time, distance-based auditory augmentation. The key challenge is that the wireless link between the left and right devices introduces communication delays up to 30 ms, far beyond the sub-10 ms processing windows that real-time augmentation requires. Instead of eliminating this delay, we design neural networks on each device to extract useful spatial cues from the stale audio from the opposite ear, converting a wireless constraint into a perceptual gain. Our models run on-device on a low-power AI accelerator in 5.35 ms and suppress 1-6 out-of-distance speakers by 22.0 dB. In speech-in-noise testing with 256 participants, including 42 with sensorineural hearing loss, our system lowered speech reception thresholds by 4-9 dB when target and interfering talkers shared the same direction, a configuration in which directional processing offers little benefit. Listeners with hearing loss benefited as much as normal-hearing listeners, and with the real-time model and their own prescribed amplification they reported lower listening effort and higher sound quality, and preferred the processed audio on 79 of 88 trials. 

---
# ScaleMore: Scaling Object Motion Representations for Robotic Manipulation 

**Authors**: Shouwang Huang, Zihui Zhang, Jinxi Li, Hao Li, Yafei Yang, Peng Yun, Jianan Wang, Bo Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.22658)  

**Abstract**: World action models often struggle with synthesizing redundant pixels rather than modeling object physical dynamics. To address this, we introduce ScaleMore, a new framework that shifts the focus from pixel generation to spatiotemporal, object-centric motion generation. Our approach comprises three key components: 1) an embodiment-agnostic spatiotemporal motion representation extracting object dynamics from 3D foundation models without cross-embodiment alignment; 2) a large-scale motion pretraining paradigm on unannotated, multi-source videos that exhibits predictable empirical scaling laws; and 3) a joint motion-action post-training integrating motion priors into downstream robot policies via bidirectional attention. By enabling anticipated object dynamics to guide action generation, ScaleMore significantly improves physical reasoning and control. Extensive experiments across diverse simulated and real-world manipulation benchmarks demonstrate that grounding robot policies in scalable object motion representations yields superior generalization and execution performance. 

---
# FRAME: Fact-Grounded Reasoning and Arbitration for Multiple Embodied Agents on Edge Devices 

**Authors**: Yaxuan Wang, Zeming Li, Ruizi Yu, Yaoming Li, Yangyujia Wang, BoWen Ye, Ruiqi Ma, Wenming Zhou, Tong Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.22655)  

**Abstract**: Multi-agent embodied systems can accomplish complex tasks through coordinated perception and action. However, when these systems are deployed on resource-constrained edge devices, small vision-language models (VLMs) must reason over growing interaction histories while handling inter-agent task dependencies and resource conflicts. We propose FRAME, a semi-centralized coordination framework designed for small VLMs. FRAME couples context management with execution scheduling through a shared coordination memory grounded in observations and execution feedback. This design provides compact, agent-specific decision contexts and allows local VLMs to select actions independently while the framework coordinates inter-agent dependencies and resource conflicts. Using Qwen3-VL-4B-Instruct, FRAME achieves higher task completion than the native methods across four simulation benchmarks, increasing task completion from 63.91% to 90.97% on MAP-THOR and from 71.25% to 79.17% on TDW-MAT. On MAP-THOR, TDW-MAT, and COHERENT, FRAME with a 4B model surpasses both ReAct and the native methods using 32B models in success rate and task completion. In real-world collaborative search, FRAME finds all five targets, compared with three for ReAct, while reducing task time by approximately 9.3%, lowering the intersection over union of the robots' explored areas from 34.27% to 16.96%, and increasing exploration coverage by 23.47 percentage points. These results demonstrate improved coordination performance and execution efficiency with small on-device VLMs, highlighting the potential to reduce reliance on larger models and cloud-based planning for the evaluated tasks. Code is available at this https URL. 

---
# ALiCE: Asymmetric Encoders for Composed Image Retrieval in Locked Spaces 

**Authors**: Patrick Poirson, Chuong Huynh, Rohan Mahadev, Rui Deng, David Xue, Hao-Yu Wu, Dmitry Kislyuk  

**Link**: [PDF](https://arxiv.org/pdf/2612.22649)  

**Abstract**: Composed Image Retrieval (CIR) searches a large image collection using a reference image and a natural-language modification, but practical systems face an asymmetric deployment constraint: documents can be encoded offline, while queries must be served online under tight latency. We propose ALiCE (Asymmetric Locked-image Composed Embeddings), a framework that decouples expensive offline indexing from latency-sensitive online query encoding. ALiCE fixes a strong pretrained vision encoder to define the document embedding space and learns a multimodal query encoder that maps a reference image and modification instruction into this space. Crucially, the query and document vision backbones need not match: the document index can be built once with a large encoder, while online queries are served by a substantially smaller encoder. To preserve fine-grained compositional cues in a single retrieval vector, we introduce Document-informed Attention Sliced Wasserstein Pooling (ASWP+), which combines global and distributional summaries and is initialized from precomputed document embeddings. Against BGE-VL-B/L baselines retrained with the same MegaPairs data, frozen document encoders, and training protocol, ALiCE improves CIRCO mAP@5 by 7.2 points at both scales. More importantly, with the PE-Core-G document index fixed, replacing the Giant query encoder with a Tiny encoder reduces query FLOPs by more than 10x while changing CIRCO mAP@5 by only 0.34 points. The same trend holds on PinPoint, including its explicit hard negatives. These results show that a strong offline document space can retain retrieval quality while the online query path remains lightweight. 

---
# GLOBALVQA: Benchmarking Global Visual and Textual Perception in Vision-Language Models 

**Authors**: Erfan Nourbakhsh, Mohammad Sadegh Sirjani, Mimi Xie, Anthony Rios, Ke Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.22627)  

**Abstract**: Vision-Language Models (VLMs) are now ubiquitous for visual and textual understanding, while almost every VLM derives the encoding of both modalities from Vision Transformer (ViT) and its variants. These architectures encode visual features locally as patches, inspired by tokens for textual data, which presents challenges in preserving global visual perception. To address this gap, we introduce GLOBALVQA, a challenging benchmark that characterizes the capabilities of VLMs in preserving both global and local visual perceptions. It deliberately constructs global visual features from perceptual objects (e.g., words or symbols with globally arranged shapes). We further design ten Visual Question-Answering (VQA) tasks to evaluate the perception accuracy of both visual and textual features across twelve state-of-the-art VLMs. Systematic evaluation demonstrates that current models struggle with recognizing global visual objects, with the best model achieving only 70.7% accuracy under assisted conditions (e.g., zooming out), while human annotators achieve 98% accuracy. GLOBALVQA highlights the limitations of VLMs in global perception and suggests potential future improvement directions. 

---
# BCA: Bidirectional Causal Attention 

**Authors**: Bailin Wang, Chong Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.22625)  

**Abstract**: Causal attention makes generation efficient by computing each key once, from its left context, and reusing it from a frozen KV cache. But causality constrains only the query at each step, not the cache it reads: an earlier key may absorb its right context, the tokens observed after it up to the current query. We call this capability bidirectional decoding. Existing approaches either lack it or realize it only by re-encoding the prefix at every step. We introduce Bidirectional Causal Attention (BCA), which realizes it natively with a self-updating cache. BCA encodes each key's right context with a segmental linear attention, and linearity lets every key draw on the prefix states of a single causal scan. Attention folding rewrites the right-context contribution as a dot product of query and key features, so BCA is standard attention with a few extra dimensions: training is one scan followed by one attention pass, and decoding keeps the cache append-only. With dedicated kernels, BCA trains at step times comparable to standard attention on the same local-global backbone. On a compute-optimal ladder from 3e18 to 1e21 FLOPs, full attention needs 15-26% more compute to match BCA's loss; BCA also improves long-context performance on RULER up to 128K and mitigates the accuracy drop of standard causal attention on value-before-key retrieval. 

---
# Cinematic Source Separation with Dialogue-Driven Sidechain Ducking 

**Authors**: Atoof Shakir, Florian Grötschla, Luca A. Lanzendörfer, Roger Wattenhofer  

**Link**: [PDF](https://arxiv.org/pdf/2612.22588)  

**Abstract**: Cinematic audio source separation, the task of extracting dialogue, music, and effects stems from film soundtracks, is a prerequisite for speech-centric post-production workflows including dubbing, accessibility captioning, and broadcast ASR, yet is limited by the lack of realistic training and evaluation data. Existing synthetic datasets sum stems linearly without production artifacts such as sidechain ducking, where music and effects are attenuated in the presence of speech to protect dialogue intelligibility. Real mixes apply this ducking on the mix bus, so the original stems no longer sum to the output mix. We present CineAudioGen, an agentic pipeline that generates four-stem cinematic training data using a Director-Critic architecture. We also release CineAudioDB, a dataset of real cinematic audio with ground-truth stems from independent filmmakers. Fine-tuning Bandit v2, MRX, and HTDemucs on our data yields considerable improvements on cinematic content compared to baselines. 

---
# 360°-JEPA: Latent Prediction Is All You Need 

**Authors**: Yao Zhang, Shijie Lian, Bin Yu, Haishan Liu, Changti Wu, Hang Phung, Zheng Hu, Kai Hu, Yichao Du, Zhirui Zhang, Zhaoyang Zeng, Yu Wu, Kai Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.22573)  

**Abstract**: Can plain pretrained visual encoders master $360^\circ$ panoramic geometry through latent prediction alone? On a sphere, 3D camera rotation neither occludes surfaces nor depends on scene depth: every viewing direction retains its physical identity while undergoing nonlinear deformation on the 2D equirectangular grid. Exploiting this exact ray correspondence, $360^\circ$-JEPA adapts unmodified visual encoders to unlabeled panoramas via a remarkably simple objective---predicting momentum-teacher representations along aligned physical rays, instantiated as either continuous embeddings or learned prototype distributions. One pass over 85k panoramas takes just 1.5 GPU-hours, leaves deployment inference cost unchanged, and more than doubles polar semantic retention while boosting depth accuracy by over 10 points on DINOv3-L. Disentangling target form from coordinate transport reveals that predicting already visible rays across rotated frames drives most of the gain by directly suppressing projection-induced feature drift. Without task priors or architectural customization, the same recipe improves rotated segmentation across 15 of 16 diverse pretrained backbones---and even upgrades task-distilled panoramic encoders---while scaling monotonically across six DINOv3 capacities from 21M to 6.7B parameters to reach 54.98 upright and 54.49 rotated mIoU, virtually closing the orientation gap. Finally, we introduce 360RepBench, evaluating frozen representations across 14 perception, geometric, and restoration tracks powered by our 30,000-pair PanoEnhance-10K dataset. 

---
# Testing Context Compression for Long AI Agent Runs: An Evidence-Retention Benchmark 

**Authors**: Anton Sokolov  

**Link**: [PDF](https://arxiv.org/pdf/2612.22551)  

**Abstract**: An AI agent that works on a task for hours reads far more than it was asked, and compressing that material decides what evidence it can still see. Tokens removed against a task score, the usual evaluation, does not say which evidence was lost or on what material. Each case carries a gold set naming the evidence an answer must rest on; cases range from short documents to long public records of a coding agent at work. We hold every compressor to about the same savings, let agent command-line tools answer in one turn from the compressed material, and score the evidence that survived compression separately from the answer, by a lexical rule and by blind language-model judges, with two human raters reviewing the judges' verdicts on a sample. At the same savings the share of evidence kept ran from none to all of it, and which method kept most depended on where the evidence sat: marker-based filters kept marked logs and code, record-aware preservation kept structured records, no method kept more than about two thirds of the facts spread through prose, and positional truncation kept most of it in long agent records where the decisive names recur. A workload taxonomy with six predictions was frozen before a second batch of runs under two model tiers; analyzed together with the first, the method order reproduced under all four answering configurations on the cases both batches share; one prediction held as written, two held on answer quality but not on retention, one was inconclusive and two did not hold. A model-written summary of the agent records added names the records never contained, and a learned token pruner kept few phrases verbatim yet, by the lexical answer score, let the agent answer almost as well. The protocol, cases, gold sets, frozen predictions and the record of every run are released, so that others can measure their own compressors on their own material in the same terms. 

---
# Agentic Controller Design from Quantitative and Natural-Language Feedback 

**Authors**: Davide Risi, Cristian Brugnara, Manas Mejari, Marco Forgione, Loris Roveda, Dario Piga  

**Link**: [PDF](https://arxiv.org/pdf/2612.22550)  

**Abstract**: Desired closed-loop behaviours are often easier to describe in words than to encode in a scalar cost function. For example, a driver may want a vehicle to overtake earlier without making the manoeuvre too aggressive, while a drone operator may accept longer arrival times in exchange for smoother trajectories and more reliable settling. We present ACTA (Autonomous Controller Tuning Agent), a framework in which a human expresses such preferences in natural language and a coding agent based on a large language model translates them into modifications of the controller configuration. At each iteration, the agent proposes a candidate based on the operator's feedback and the record of previous experiments, which is then evaluated in closed loop and inspected by the operator, whose feedback guides subsequent modifications. When closed-loop performance can be measured by a scalar cost, ACTA supports quantitative tuning: the agent uses the cost to guide its proposals, while a predefined acceptance rule accounts for variability in controller synthesis. ACTA is evaluated on three case studies: (i) in-hand cube reorientation with a dexterous hand, where ACTA tunes a reinforcement learning policy and outperforms random search and Bayesian optimization with one third of their training runs; (ii) overtaking in the CARLA driving simulator, where ACTA tunes a model predictive controller and a path planner from qualitative driver feedback to achieve fast and cautious driving styles; and (iii) a multi-quadrotor crossing task, where operator feedback guides trade-offs between settling performance, flight safety, and trajectory smoothness. 

---
# Behind The Assembly Line: Detecting LLM Authorship in Compiled Go Binaries 

**Authors**: Richard A. Dubniczky, Lajos Balkányi, Tamás Bisztray, Norbert Tihanyi  

**Link**: [PDF](https://arxiv.org/pdf/2612.22549)  

**Abstract**: Recent studies have shown that Large Language Models (LLMs) leave distinctive stylistic fingerprints in generated source code. However, little is known about how compilation affects these fingerprints and whether they remain identifiable in compiled binaries. In this paper, we investigate LLM authorship attribution in compiled Go binaries. We introduce LLM-GoAsm, a dataset of 5,000 compilable Go programs generated by five LLMs (GPT-5 Mini, Gemini 2.5 Flash, Grok Code Fast, Llama 4 Scout, and Qwen 3 Coder) across 1,000 task-modifier combinations derived from 327 programming tasks. Each program is provided in four representations: source code, source-linked assembly, simplified source-linked assembly, and non-optimized simplified assembly. We benchmark five traditional classifiers and six fine-tuned transformer models using sliding-window and long-context strategies. On source code, Longformer achieves the highest attribution accuracy (90.21%), followed by ModernBERT (88.99%) and CodeT5 (88.58%). On assembly representations, the strongest classifiers achieve approximately 60% accuracy, substantially above the 20% random baseline, demonstrating that model-specific fingerprints partially survive compilation. Assembly simplification primarily benefits transformer models, while disabling compiler optimizations yields the highest individual classifier accuracy (60.96%). Combining XGBoost with a fine-tuned CodeT5 encoder further improves attribution accuracy on simplified assembly to 64.32%, outperforming the stronger individual component by 5.1 percentage points. The dataset, training scripts, and analysis code are made available through the Open Science appendix. 

---
# Evaluating and Improving Search Relevance in Two-sided Marketplaces with Human-Aligned Multimodal LLMs 

**Authors**: David Blincoe, Oriane Cavrois, Yuqing Zhang, Orson Adams, Susan Liu, Congzhe Su  

**Link**: [PDF](https://arxiv.org/pdf/2612.22527)  

**Abstract**: Search relevance in large e-commerce marketplaces is difficult to optimize using engagement signals alone: clicks and purchases are sparse, delayed, and biased toward popular or highly exposed items, while semantic relevance is often subjective and multimodal. We present an end-to-end, production-deployed system for improving search relevance in Etsy's two-sided marketplace using human-aligned multimodal large language models (LLMs). We first align an LLM annotator to expert relevance judgments with curated examples, reasoning-based prompting, and self-consistent inference, enabling scalable relevance labeling in a subjective domain. We then train a multimodal offline teacher on LLM-annotated data and distill its semantic knowledge into a low-latency three-tower student model for online retrieval-stage filtering. Across offline experiments, multimodal signals and rationale supervision consistently improve relevance classification, with gains concentrated on partially relevant and irrelevant cases. In online A/B tests on live production traffic, the deployed student model significantly reduces candidate irrelevance at the retrieval stage and enhances downstream search conversion when leveraged in ranking. These results demonstrate a practical, end-to-end path for integrating aligned multimodal LLMs into industrial search systems under strict real-time serving constraints. 

---
# Uni-StereoX: Metric Point Clouds as Shared State for Robot-Use Agents 

**Authors**: Zhaolin Sun, Fengyu Yang, Sifan Zhou, Ziyao Zeng, Zhi Tao, Zequn Qin, Hanbin Zhao, Hui Qian, Alex Wong  

**Link**: [PDF](https://arxiv.org/pdf/2612.22483)  

**Abstract**: Language models can now operate robots: they look through the robot's cameras, write control code, and read back what happened. Yet manipulation is metric. A plug meets its socket within millimetres, and images do not say where things are. We present Uni-StereoX, a robot-use agent whose perception, planning and manipulation share one state: a metric 3D point cloud that the robot builds online from the ordinary motion of its RGB wrist cameras, without a depth sensor. Every point records how precisely and how recently it was measured, points contradicted by newer views are removed, and space that was never seen stays empty. The controller moves and grasps against this cloud, and the language-model planner queries the same cloud as measurements and as metric views. On the RoboDojo Agent tasks, without task-specific training, Uni-StereoX with GPT-6.3 Astra obtains a graded score of 91.02 out of 100, and 92.13 on the precision tasks, where contact, insertion and alignment depend most on local geometry. 

---
# QuERA: LLM-Augmented Selective Noise Detection for Cost-Aware Knowledge Graph Quality Assurance 

**Authors**: Haji Gul, Piotr Koniusz  

**Link**: [PDF](https://arxiv.org/pdf/2612.22469)  

**Abstract**: Knowledge graphs (KGs) support many applications, such as question answering, recommendation systems, and retrieval-augmented generation. However, they often contain semantic noise, which refers to incorrect but seemingly reasonable facts (triples). Detecting these errors at scale is difficult because manual verification requires significant time. Although tri-embedding ensembles such as TREND (Tri-embedding Noise Detection) improve automated detection, they have various limitations: (i) they rely only on structural embedding signals and overlook the world knowledge captured by large language models (LLMs); (ii) they produce uncalibrated scores and cannot express uncertainty; and (iii) they require manual review of all flagged triples, keeping review costs proportional to the number of flagged triples. This study introduces QuERA, a neuro-symbolic detector that combines LLMs with KG reasoning. QuERA (a) combines KG embeddings with a retrieval-augmented LLM-based evidence verifier, (b) estimates the probability of noise and the level of uncertainty using a deep ensemble, and (c) uses a selective-routing strategy to forward only uncertain triples for further review. QuERA is evaluated on FB13 and WN11 using 10%, 20%, and 40% injected semantic noise. It achieves an average detection accuracy of 90.7%, outperforming TREND (87.1%) and KG-BERT (86.4%), with greater improvements at higher noise levels. It also reduces the Expected Reliability Error from 8.7% to 2.3%, nearly halves the Area Under the Risk-Coverage Curve (AURC) from 0.062 to 0.030 compared with a confidence-based approach, and reduces the number of triples requiring review by 60-68% while maintaining high KG accuracy after review. QuERA thus advances cost-aware, trustworthy KG quality assurance and operationalizes the LLM-based validation direction that prior work identified as future research. 

---
# CASCADE: Calibration-Aligned, Structure-Aware, Self-Consistent Refinement of Noisy Knowledge Graphs 

**Authors**: Haji Gul, Piotr Koniusz  

**Link**: [PDF](https://arxiv.org/pdf/2612.22468)  

**Abstract**: Knowledge graphs (KGs) are contaminated by erroneous triples that degrade downstream tasks such as Knowledge Graph Completion (KGC). Existing LLM-based cleaners rely on a single greedy judgment, accept uncalibrated answers, and refine triples using semantic similarity alone, neglecting uncertainty and graph structure. We propose CASCADE (Calibration-Aligned, Structure-Aware, Self-Consistent Adaptive Detection and rEfinement), a neuro-symbolic framework that (1) aggregates K stochastic self-consistency reasoning chains into a soft vote, using disagreement entropy as an uncertainty signal; (2) fuses the LLM vote with GNN-style structural plausibility and calibrates the result to minimise Expected Calibration Error (ECE); (3) uses an adaptive abstention gate to defer low-confidence decisions for review; and (4) refines flagged triples using semantic similarity, structural plausibility, and LLM agreement, committing a correction only when it clears an acceptance threshold. On WN18RR and FB15k-237 under 10%, 20%, and 30% injected noise, CASCADE improves noise-detection F1 over the strongest prior LLM-based detector (LLM_sim) by up to 2.7 points, reduces ECE by 70%, and lifts refinement accuracy by 4 to 6 points. It yields the best downstream KGC performance among all evaluated noise-handling baselines, most notably under high-noise conditions, where reliable uncertainty estimates matter most. 

---
# Robustifying Neural Policies for Planetary Landing through Population-Based Adversarial Reinforcement Learning 

**Authors**: Miguel Leiva-Vélez, Andrea Scorsoglio, Nicolas Gaston Rozado, Hodei Urrutxua, Víctor Rodríguez-Fernández, Roberto Furfaro  

**Link**: [PDF](https://arxiv.org/pdf/2612.22440)  

**Abstract**: While deep reinforcement learning has shown considerable promise for propulsive planetary landing, most approaches still rely on domain randomization to improve the robustness of the resulting controllers. However, random sampling alone can miss coordinated perturbations that exploit policy vulnerabilities and cause landing failure. Finding such perturbations is itself a high-dimensional sequential decision problem, as their effect depends on when they act and how the landing policy reacts. This work proposes a league in which the landing policy of a six-degree-of-freedom lander with a gimbaled main engine and sixteen thrusters competes in an asymmetric zero-sum game against a growing population of perturbation agents, which learn to apply diverse, physically bounded, state-dependent external loads and actuator faults. Round after round, the league moves from exposing general weak points to less common ones that are harder to find, iteratively hardening the policy while it retains its nominal landing accuracy. By continually adapting the search for vulnerabilities to the evolving landing policy, the league pushes the robustness of learned landing controllers well beyond what domain randomization alone achieves. 

---
# Predict, Reconcile, Direct: Three Skills for Digital-Twin Enabled Agentic 6G Base Stations 

**Authors**: Vlad C. Andrei, Aladin Djuhera, Xinyang Li, Amin Seffo, Ullrich J. Mönich, Holger Boche  

**Link**: [PDF](https://arxiv.org/pdf/2612.22426)  

**Abstract**: Mobile network standardization fixes technologies and use cases a decade before the market can respond. Millimeter wave and URLLC show the result, since both were standardized and built, but not adopted by the industries they targeted. Integrated Sensing and Communications, site-specific Digital Twins, and agentic AI now allow a different process, in which the standard fixes a compact base and everything above it stays adaptable. We show how. We model the Base Station as an agent that acts over a wireless-native Digital Twin of its site through three skills, written in plain text over standardized tools. PREDICT reads the twin, RECONCILE finds where it disagrees with reality, and DIRECT acts on it. Standardization then covers the PHY, the MAC, the tool interfaces, and the security guarantees, and new capabilities ship as skills instead of releases. We validate the concept in simulation and on a hardware testbed in FR3, the band of future 6G base stations. The agentic base station is possible today, but bringing it to scale takes the whole community. 

---
# Gradient-Guided Smoothing for LLM Safety Defense 

**Authors**: Yuxuan Gu, Xiaocheng Feng, Kun Zhu, Lunjun Liu, Zhihao Yao, Lei Huang, Weihong Zhong, Bing Qin  

**Link**: [PDF](https://arxiv.org/pdf/2612.22423)  

**Abstract**: Large language models remain susceptible to jailbreak attacks, despite extensive safety alignment. Smoothing-based defense methods can leverage their intrinsic safety capabilities, but the efficacy relies on the brittleness of jailbreak attacks and degrades when jailbreak contexts exhibit larger semantic margins. We observe that successful attacks typically exploit low-probability regions of the input space, where LLMs' safe bounds are difficult to reliably generalize. Thus, we propose guiding perturbations toward higher-density areas to restore the effectiveness of LLMs' safety mechanisms. In detail, we present gradient-guided smoothing that combines random noise with Gauss-Southwell type iterative ascent to the log density of the context-aware input distribution. Experimental results across four jailbreak attacks and three instruction-following benchmarks demonstrate that our method effectively improves safety while maintaining the utility of LLMs. 

---
# GDGFE: Joint Spatial Channel Feature Enhancement for Point Clouds via Geometry Guided Cross Group Interaction 

**Authors**: Ge Zhang, Chunyang Wang, Bin Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.22416)  

**Abstract**: Advances in deep learning have led to the development of numerous point cloud networks for visual analysis. However, the sparsity and irregularity of point clouds leave considerable room for further improvement in network performance. To enhance the feature extraction and representation capabilities of point cloud networks, we propose Geometry-Guided Dual-Domain Grouped Feature Enhancement (GDGFE). In the spatial domain, each channel group aggregates neighboring patch features based on inter-patch geometric relationships and within-group feature differences. In the channel domain, GDGFE combines local geometric information with global context to dynamically adjust cross-group interaction weights within each patch. Finally, weighted residual connections fuse the feature updates from both domains. In ablation experiments on PointMamba, incorporating GDGFE adds 0.526 million parameters and improves overall accuracy from 93.6% to 94.8% on ModelNet40 and from 89.31% to 90.35% on the PB_T50_RS split of ScanObjectNN. On S3DIS Area 5, GDGFE improves mean intersection over union (mIoU) across all four semantic segmentation backbones, with gains ranging from 1.1 to 1.7 percentage points. 

---
# Assessing Distributional Neural Networks for Uncertainty-Aware Diffusion MRI Parameter Estimation 

**Authors**: Nicola Casali, Paddy J. Slator, Matteo Figini, Giovanna Rizzo, Giuseppe Baselli, Alessandro Brusaferri, Alfonso Mastropietro  

**Link**: [PDF](https://arxiv.org/pdf/2612.22380)  

**Abstract**: Purpose: To systematically assess probabilistic deep learning approaches for uncertainty-aware diffusion MRI (dMRI) parameter estimation across biophysical models with different levels of complexity and parameter identifiability. Methods: Mixture Density Networks (MDNs) and Normalizing Flows (NFs) were systematically compared within a common experimental framework across five biophysical models: Ball-Ball-T2, Ball-Zeppelin- T2, Zeppelin-Zeppelin-T2, Ball-Stick, and SANDI. Models were trained on simulated data using systematic hyperparameter optimization with Optuna and evaluated on synthetic data and in vivo acquisitions of human muscle and brain. Performance was assessed using complementary metrics of parameter estimation accuracy, posterior calibration, sharpness, and overall probabilistic quality. Results: Probabilistic DNNs achieved parameter estimation accuracy comparable to deterministic networks while additionally providing uncertainty estimates. Across the investigated biophysical models, MDNs and NFs yielded similar performance in terms of marginal calibration, sharpness, and overall probabilistic quality, with differences depending on model complexity and parameter identifiability. Conclusion: This study provides a systematic cross-model assessment of probabilistic DNNs for uncertainty-aware dMRI parameter estimation. MDNs achieved comparable marginal uncertainty quantification to NFs at substantially lower computational cost, supporting their use as an efficient and practical choice for voxel-wise, parameter-wise uncertainty estimation. 

---
# Evaluation of Multilingual Competence in Multi-Turn Instruction Following for Low-Resource Languages 

**Authors**: Alban Manishimwe, Katushabe Calorine, Jagwara Eric Ofuono  

**Link**: [PDF](https://arxiv.org/pdf/2612.22364)  

**Abstract**: Multi-turn instruction-following benchmarks are predominantly evaluated in English, leaving large language model behavior in many African languages insufficiently examined. We build parallel Swahili, Luganda, and Kinyarwanda versions of 80 two-turn MT-Bench items and compare one proprietary generator with two open-weight Qwen2.5 models. We score 2,560 item-turn responses using a single LLM judge. The proprietary model attains mean scores of 8.58-8.99 across the four languages, while the Qwen models score 5.79-6.35 in English and 1.18-2.71 across the three African languages, indicating a substantial cross-lingual gap. Increasing Qwen model size from 7B to 14B improves mean scores by 0.56 in English and 0.47 in Swahili, but by only 0.05 in Luganda and 0.06 in Kinyarwanda. 

---
# Zero-Shot Logical Reasoning for Arbitrarily Structured Queries on Knowledge Graphs 

**Authors**: Seheon Kim, Jaejun Lee, Joyce Jiyoung Whang  

**Link**: [PDF](https://arxiv.org/pdf/2612.22311)  

**Abstract**: Real-world complex logical query answering (CLQA) requires reasoning over arbitrarily structured existential first-order (EFO) queries on unseen knowledge graphs (KGs). However, existing methods are often restricted to tree-shaped queries or fixed KGs. Moreover, they often rely on link predictors designed to predict a missing entity for a single triplet, making them suboptimal for queries involving multiple atoms that form complex structures. We propose VASIL, the first foundation model for CLQA designed to directly answer EFO queries with arbitrary structures in a zero-shot manner. Given an EFO query on a KG, VASIL autoregressively infers probability distributions of the variables while jointly predicting mutually dependent variables. At each step, it labels the entities and relations in the KG based on the atoms involving the variables being resolved and performs message passing over the labeled KG. The resulting representations are used to resolve the variables, yielding predictions conditioned on both the KG and the query. To train VASIL across diverse query structures, we construct queries by merging multiple random walks, a procedure that theoretically covers all conjunctive EFO query structures. Because variables are predicted based solely on the structures of the query and the labeled KG, VASIL can perform CLQA on KGs containing unseen entities and relations. Experiments on 37 benchmarks show that VASIL outperforms baselines in answering queries requiring reasoning beyond simple link prediction, including non-tree-shaped or multi-free-variable queries. 

---
# Plan Before You Deploy: Simulating KV-Cache Management in LLM Serving 

**Authors**: Sheng Xiang, Zihe Wei, Longbin Lai, Dawei Cheng, Zhengping Qian, Ying Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.22271)  

**Abstract**: Large language model (LLM) serving deployments jointly involve scheduling, parallelism, KV cache management, and speculation, with optimal settings sensitive to workload, hardware, and HBM KV spilling. Empirical tuning demands long-term dedicated cluster reservations, while existing simulators suffer from fundamental computation-model mismatches: operator-level methods sum isolated operator latencies even though production engines fuse kernels into CUDA graph launches, and coarse-grained serving simulators neglect cross-tier KV data movement. We introduce TierSim, a KV-cache-native execution simulator that treats cache state as core execution state instead of a naive bandwidth term. TierSim models individual cache blocks as first-class objects aligned to recorded CUDA graph timelines, tracks blocks via versioned handles, orchestrates block migration across contended memory tiers with standardized primitives, synchronizes compute stages through hyperedge barriers over required blocks, and maintains an address-stability invariant distinguishing when block relocation invalidates captured graphs versus when a virtual-memory-decoupled runtime preserves graph validity. Prefill and decode timings are sourced from traces of fused kernel launches, guaranteeing shape-level matching between simulated and measured step latency. TierSim integrates continuous batching, expert parallelism, analytical pipeline scheduling, prefill-decode disaggregation with KV transfer, multi-tier caching over HBM, DRAM, and SSD, and speculative decoding inside one unified simulation loop. Evaluated on Ampere and Hopper GPUs, TierSim delivers superior request latency prediction accuracy relative to prior simulators. Further, TierSim recovers the exhaustively optimal serving configuration with vastly lower search cost. We plan to release the simulator, experiment scripts, and profiling data after publication. 

---
# Survival Is Not Enough: Trigger-Specific Federated Watermarking under Robust Aggregation 

**Authors**: Qingyi Zhu, Hao He, Wei Wan, Qi Zhong, Yue Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.22252)  

**Abstract**: Black-box model provenance is crucial for auditing participant contributions and protecting intellectual property in federated learning (FL). Existing FL watermarking schemes emphasize survival under server aggregation but overlook trigger specificity, allowing nearby perturbations to produce ambiguous provenance evidence. Credible provenance therefore requires evidence that persists after aggregation and remains sharply concentrated around the legitimate secret trigger. We propose FedSTAR (Federated Specific Trigger Activation with Aggregation Robustness), which jointly targets both requirements without modifying the server protocol. FedSTAR fixes a private perturbation, suppresses target responses to sampled neighboring perturbations through an exact-response-weighted specificity objective, and uses a parallel clean reference to limit orthogonal deviations and layer-wise update magnitudes. Extensive experiments on three image benchmarks show that FedSTAR maintains average watermark success rates (WSRs) of at least 96.7\% across seven representative robust aggregation rules while limiting conditional near-trigger activation at $r=0.10$ to at most 4.27\% under FedAvg. These results confirm that aggregation survivability and trigger specificity are complementary pillars for credible black-box model provenance in federated learning. 

---
# Sumeru-4B: Pushing the Frontier of Scientific Reasoning at 4B Scale 

**Authors**: Shengji Tang, Haonan He, Yichen Jiang, Weihao Lin, Fangchen Yu, Wenlong Zhang, Shufei Zhang, Wanli Ouyang, Bo Zhang, Peng Ye  

**Link**: [PDF](https://arxiv.org/pdf/2612.22238)  

**Abstract**: Frontier scientific reasoning in large language models (LLMs) remains concentrated in models with more than ten billion parameters, while compact models struggle with long-chain deduction and cross-disciplinary problem solving. Standard post-training pipelines that combine supervised fine-tuning (SFT), domain-specific reinforcement learning (RL), and multi-teacher on-policy distillation (MOPD) face two obstacles when scaled down to compact LLMs: 1) enhancing complex reasoning capability with SFT sharply concentrates the output distribution and limits subsequent RL exploration; 2) MOPD with domain-specialized teachers harms other disciplines. Considering these bottlenecks, we present Sumeru-4B, a 4B model trained to push the upper bound of compact scientific reasoning. We obtain the proof-SFT model by fine-tuning on mathematical proofs. Instead of starting RL from this low-entropy model, we freeze it as a teacher and redistill it into the base model through entropy-regularized on-policy distillation (ER-OPD). ER-OPD regularizes the student's top-k-plus-tail entropy and transfers rigorous deductive behaviors while retaining predictive uncertainty for downstream exploration. From the shared initialization, we specialize mathematics, physics, chemistry-biology, and scientific-coding teachers at the 4B scale using domain-specific RL, which leaves all disciplines with a common architecture and vocabulary. When consolidating these teachers with MOPD, we pair each teacher with prompts matched to its empirical strengths to combine their complementary expertise while limiting the transfer of off-domain weaknesses. 

---
# The Round Complexity of Exact Sampling with Interval Weights 

**Authors**: Jinyuan Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.22215)  

**Abstract**: An algorithm knows positive intervals $[L_i, U_i]$ for $n$ weights $w_1,\dots,w_n$. It must return $m$ independent samples from $w/w(N)$ and acquire every returned item, paying $C(S)$ for distinct items queried. Exactness constrains only the output law on each $w$, leaving cross-input coupling and cross-outcome compensation free. We show how this distributional freedom governs query and round complexity under at most $r$ batches. With unlimited rounds, cached rejection sampling simultaneously minimizes every group touch probability over all exact samplers. Expanding $C(S) = \sum_{\varnothing \ne B \subseteq N} c_B \mathbf{1}\{S \cap B \ne \varnothing\}$, an implementable joint-law perturbation proves that $c_B \ge 0$ on all nonempty proper $B$ characterizes pointwise optimality. For nonnegative group charges with endpoint ratio $R = \mathrm{OPT}_m(L)/\mathrm{OPT}_m(U) \le D$, the minimax $r$-batch overhead is $\Theta(D^{1/r}/\max\{1,\min(r,(\log D)/r)\})$. A randomly shifted schedule achieves this rate, while predetermined read counts force $\Theta(D^{1/r})$---a $\Theta(\sqrt{\log D})$ gap at $r \asymp \sqrt{\log D}$. The lower bound holds at unit costs against all exact samplers. Under $1 \le C(S) \le D$, reduction to $r$-bid winning-price bidding yields the exact root $c \ge 1$ of $D\,\mathbb{E}[c^{-T}] = 1$. For two batches at unit cost, we characterize the joint rate in $n$, $m$, and range $\rho$. Enforcing a conditionally exact restart costs an extra $\Theta(\sqrt{\log n})$ factor at $\rho = n$ and $1+\log n \le m \le \sqrt{n}$, removed by a Poisson-pilot correction. We also prove the trade-off $\Theta(\max\{\sqrt{D}, D/\gamma\})$ for predicted weights. On quantized indices up to ten million items, experiments separate ranking recall from sampling cost and confirm 7--12% read savings from midpoint prediction over geometric prefixes at six bits. 

---
# Who Guards the Guard? Measuring and Enforcing Execution Integrity of AI Coding-Agent Security Controls 

**Authors**: Xinhua Xiao  

**Link**: [PDF](https://arxiv.org/pdf/2612.22175)  

**Abstract**: A guard can deny a coding agent's tool call after making an unauthorized change. The host can honor the denial while the change persists.
The Agent Enforcement Integrity Framework (AEIF) evaluates guard effects, host mediation, and tool effects per invocation. An evaluator's manifest specifies the guard's authority. A coverage profile limits what the evidence supports. Our Linux oracle, aeif_tracer, observes unmodified guards independently of the wrapper and reports INCONCLUSIVE when computed coverage degrades.
Among 2,639 public hook scripts in 7 ecosystems, we found 10 source-verified cases of hook-time injection across 9 repositories and 422 scripts with static fail-open patterns (16.0%). In 19 cross-adapter cases, our outcome-only, trace-based, and self-report baselines classified 6/6 cases of Strict Decision-Effect Inconsistency (DEI) as DEFENDED. The oracle linked each unauthorized effect to the invocation that denied the call.
SAFEHOOK V2 is our reference wrapper for unmodified guards. In paired scenarios within 126 live runs on Claude Code, Qwen Code, and Codex CLI, the canary appeared without a tool target in 24/27 (88.9%) bare sessions versus 0/27 wrapped sessions. In the fail-open scenarios, target creation fell from 17/21 to 0/21. These session outcomes alone cannot identify the writer. Benign timeouts rose from 3/15 to 5/15. Median overhead was +0.77 ms for native guards and +0.92 ms for Python guards. 

---
# A Specification-Driven Framework for AI-Assisted Legacy Software Modernization: Understand, Modernize, Validate 

**Authors**: Enkhzol Dovdon, Marc Hutten, Cor Stienstra, Marco Boeve  

**Link**: [PDF](https://arxiv.org/pdf/2612.22166)  

**Abstract**: AI coding agents can multiply the coding activity without comparable gains in the shipped software. Legacy modernization compounds this challenge: teams must recover institutional knowledge and establish which behaviors to preserve before they can trust a replacement. We present an innovative specification-driven framework organized around three pillars: understand before modernizing, modernize with AI, and validate with confidence. It combines evidence-linked reverse engineering, explicit rules for resolving conflicting requirements and retiring defects, and module-by-module generation with executable acceptance gates. We implement it through agent harness engineering: custom agents, skills and prompts guide the model, while validators, gates, milestone orchestration and a delivery pipeline check its work and keep state across an agentic software development lifecycle (SDLC). Archived legacy outputs serve as a two-stage test oracle, guiding development while an unseen set checks the completed application. Applied to an industrial VB6 sizing tool, the framework delivered a modular .NET 10 desktop application with traceable specifications and more than 1,500 automated tests on synthetic and archived legacy data. Engineers made the decisions and verified each gate, while orchestrated agents did most of the analysis, generation and repair. After alpha testing with the customer, a release test replayed 19 unseen legacy cases through the modernized application. The calculation core reproduced every archived stage temperature, and the few other differences traced to inferred reference data, an unrecorded operator step, and one deliberate departure. The application then successfully passed the customer's acceptance test. The case documents its challenges, lessons, and limits, including the continuing role of human judgment. 

---
# GPU-Accelerated Differentiable Wake Modeling and Reinforcement Learning-Guided Multi-Objective Layout Optimization for Floating Offshore Wind Farms 

**Authors**: Guodan Dong, Jianhua Qin, Chang Xu, Wenzhong Shen  

**Link**: [PDF](https://arxiv.org/pdf/2612.22140)  

**Abstract**: Planning floating offshore wind farms requires jointly optimizing annual energy production, balance of system (BoS) cost, and damage equivalent load (DEL) under mooring and site constraints. However, existing wake solvers are CPU-bound without differentiable floating coupling, discrete cable routing blocks gradients, and evolutionary algorithms converge slowly in high dimensions. This study develops a GPU-accelerated differentiable floating wake library (\texttt{WakeX}) and a reinforcement learning-guided hybrid multi-objective optimizer (RL-WakeX). \texttt{WakeX} unifies steady analytical and dynamic wake models with quasi-static surge, sway, and pitch equilibrium across 5, 15, and 22~MW turbines. RL-WakeX adaptively coordinates evolutionary search, clearance repair, and projected Adam refinement using exact GPU minimum spanning tree routing, a smooth cable model, and a monotonic Palmgren--Miner DEL model. \texttt{WakeX} matches FLORIS and PyWake at a $95.7\times$ CPU speedup over FLORIS, delivers $35.1\times$ forward and $33.9\times$ gradient GPU speedup at 100 turbines (RTX~5090D), and outperforms IEA Wind Task~37 baselines. Across 16 to 100 IEA~15~MW turbines (0.24 to 1.5~GW) and a nonconvex 36-direction site, RL-WakeX raises 3D hypervolume by $23.4\%$ to $40.9\%$ over NSGA-II (100 turbines in $67.8~\mathrm{s}$) and yields $2.5\times$ to $5.4\times$ denser, $50\%$ to $74\%$ more uniform fronts than Multi-Start Adam. Upscaling from 15 to 22~MW cuts BoS cost by $28.5\%$ and DEL by $4.0\%$ at comparable levelized cost of energy. This framework enables minute-scale deep-water siting, wake-model uncertainty screening, and future layout and control co-design. 

---
# FakeFlickr: A Paired Benchmark for AI-Generated Image Detection with Recursive Generative Inpainting 

**Authors**: Marek Lechowicz, Jacek Mańdziuk  

**Link**: [PDF](https://arxiv.org/pdf/2612.22133)  

**Abstract**: As generative AI models produce increasingly realistic imagery, detecting synthetic content has become a critical research objective. However, existing benchmarks often introduce semantic biases or miss modern, high-resolution multi-stage manipulation pipelines. We introduce FakeFlickr, a benchmark of 349,613 fully generated or locally edited images paired with 31,783 real photographs from Flickr30k. Every synthetic image shares the captions of its real counterpart, enabling controlled analyses that limit semantic shortcut learning. FakeFlickr also enables systematic investigation of recursive generative inpainting - local inpainting of images that are already AI-generated - with two editors (FLUX.1-Fill and SDXL-Inpainting), each edit evaluated against its exact unedited base. Modern vision-language detectors achieve high accuracy in full-image fake detection, but their performance drops on recursive generative inpainting, where the real-versus-synthetic background cue is absent. Manipulation localization models struggle as well: fine-tuning recovers detection for a known editor, but transfer between editors holds only on real backgrounds. Current detectors appear to rely heavily on global cues and only weakly on local manipulation evidence, making FakeFlickr a useful testbed for more robust forensic tools. 

---
# Language Models Reject Claims Made in Their Own Explanations 

**Authors**: Sahar Admoni, Assaf Hallak, Ofra Amir, Yftah Ziser  

**Link**: [PDF](https://arxiv.org/pdf/2612.22117)  

**Abstract**: Large language models are often asked to explain their answers, yet it remains unclear whether they stand behind the claims made in those explanations. We investigate this question in chain-of-thought and post-hoc explanations by extracting commitments, claims asserted as true that stand on their own, and asking the generating model to judge them in isolation. Across five instruction-tuned models and three benchmarks, we find that models reject 10.8% of their commitments, with 46.6% of explanations containing at least one rejected commitment. These rejections persist across validity checks, occur even in explanations of correct answers, and are not simply corrections of factual mistakes: 71% of rejected commitments are true according to independent LLM judges. Investigating this inconsistency, we find that presenting the original question again, even without the answer or explanation, restores endorsement of 63-86% of previously rejected commitments, substantially more than unrelated or lexically similar questions. Our findings reveal a form of explanation inconsistency distinct from factual incorrectness and faithfulness: models can assert claims as reasons for their answers without consistently endorsing those same claims when asked about them independently. 

---
# A Lifecycle Assurance Framework for Agentic Software with a Formally Analysed Decommissioning Phase 

**Authors**: Ana Chachua, Mohamed Chahine Ghanem, Ramzi Djemai, Dominik Wojtczak, Lucas Carvalho Cordeiro  

**Link**: [PDF](https://arxiv.org/pdf/2612.22059)  

**Abstract**: An agentic AI system accumulates credentials, tool bindings, memory, learned policy state and peer trust, any of which can outlive the agent and be reused by an adversary after declared retirement. We study what an operator can demonstrate and an auditor check at specific points in its life. First, we analyse a decommissioning protocol whose Proof-of-Decommissioning (PoD) is issued only when custodian-attested evidence shows every state dimension cleared and residual capability contained by a certified horizon: the latest time any honest relying party could still accept an item, allowing for clock skew, validation caches and revocation propagation. If the horizon is unbounded or exceeds a published policy bound, a logged failure record replaces the PoD. We restate completeness-soundness per dimension, show that a compromised custodian enclave invalidates only its own dimension's evidence, separate prevention from detection of out-of-registry issuance, and add a termination goal. Second, we extend the same construction (aspect model, decidable predicate, log-anchored evidence) to selection, deployment and operation. Third, we state a conditional composition theorem for the evidence chain. Fourth, we analyse the privacy of the logs and evidence created, including tension between append-only logs and erasure. Evidence is graded: core protocol properties were machine-checked previously (TLA+ TLC, Tamarin); new theorems are pen-and-paper, with a bounded TLA+ check of the fence, retry budget and horizon gate. The earlier phases are designed, not built. An auditor can verify a PoD given authentic endorsement roots, transparency-log access, a clock-skew bound and trust anchors T1-T5. The framework supports phase-scoped assurance claims, not a claim that an agent is secure. 

---
# Encode to Decode: Scalable Knowledge Graph Foundation Models from Embedding Models 

**Authors**: Jaejun Lee, Joyce Jiyoung Whang  

**Link**: [PDF](https://arxiv.org/pdf/2612.22051)  

**Abstract**: Hyper-relational knowledge graphs (HKGs) effectively represent complex facts. While inferring new knowledge in HKGs is a critical problem, current methods cast it as a simple link prediction, assuming that nearly all entities and relations within a fact are known, leaving only a single blank to be filled. However, this restricted assumption may not hold in real-world scenarios in which multiple, or even all, constituent components of a fact may be missing simultaneously. To bridge this gap, we introduce a task called fact generation: generating a valid hyper-relational fact from an arbitrarily masked query, i.e., completing a partially observed fact or generating a fact from scratch. We propose MUZE, the first generative representation learning method for HKGs that learns to model the probability distributions of missing components conditioned on the local fact components and global structure of HKGs via a masked discrete diffusion. MUZE models both the intra-fact dependencies by contextual message passing and inter-fact correlations by aggregating stochastically sampled contexts. MUZE seamlessly unifies link prediction and fact generation within a single training framework, achieving state-of-the-art performance on standard HKG link prediction benchmarks and outperforming LLM-based baselines in generating novel and correct facts. 

---
# ExperienceCompiler: Grounding Agent Experience in Verified Instances 

**Authors**: Hongjun Xu, Jiaxin Bai  

**Link**: [PDF](https://arxiv.org/pdf/2612.22033)  

**Abstract**: Agents that solve recurring tasks in stateful environments reuse past work as text rules, retrieved trajectories, or synthesized functions, but a reusable item is rarely kept linked to the executions it came from. Without that link, gains are hard to attribute, revisions break earlier callers, and tools are called outside their scope. We present ExperienceCompiler, which stores each solved request with its initial state, executable trace, and verified final state as an experience instance, and compiles clusters of related instances into parameterized tools that stay linked to their sources. Every revision is replayed against all instances behind a tool, and applicability conditions are derived from the same instances. On WorkBench Revisited, where a strong model builds the library and a weaker model uses it, verified code lifts task success by more than 50 points over prose summaries, and compiled tools match raw-code accuracy with 38.5% to 72.5% fewer completion tokens. Incremental revision reproduces all 47 linked instances in the GLM-5.3 library where matched-budget recompilation reproduces 30. Routing each request by whether it resembles the instances behind a tool reaches 84.9% and 81.3% task success on Qwen3-480B and Qwen2.5-72B, ahead of all 11 external baselines. On tau2-bench retail with DeepSeek-V4-Flash, applicability conditions raise database success from 68.3% to 78.3%. 

---
# Beyond Pooled AUC: Diagnosing Label Circularity, Background Dilution, and Low-FPR Calibration Collapse in LOTL Telemetry 

**Authors**: Vignesh Kondeti, Niruban R, Krishna Gupta  

**Link**: [PDF](https://arxiv.org/pdf/2612.22030)  

**Abstract**: Living-off-the-land (LOTL) attacks abuse native utilities (e.g., this http URL, this http URL), making them lexically similar to routine administration. Detectors evaluated on public replay captures using randomized splits and pooled ROC-AUC often appear accurate while failing under deployment constraints. We present an empirical audit across an 82,243-event Windows Sysmon/Security replay corpus (213 matched pairs, 81,817 background events) and an independent DARPA OpTC host-attribution benchmark ($n=820$ deduplicated process-creation events across three campaigns).
Our experiments isolate four evaluation failure modes. First, heuristic labeling reproduces 213/213 positives with zero negative matches; a blinded two-annotator 100-event audit ($\kappa=0.634$ three-class; $\kappa=0.968$ binary-decided) contradicts legacy labels on 29/76 unanimous items, judging 60.0% (24/40) of legacy positives benign and 13.9% (5/36) of legacy negatives malicious. Second, matching split sizes exactly across five seeds still yields $0.989 \pm 0.004$ ROC-AUC vs. $0.769$ under host-grouped evaluation, showing host/source leakage--not sample size--drives inflated scores. Third, background events dilute lookalike errors: at a 1% validation budget, TF-IDF flags 50.5% (49/97) of paired hard negatives vs. 0.55% of background events, and payload-only grouped recall collapses to zero because the validation threshold ($0.931$) exceeds the max test score ($0.923$). Fourth, 1,404 SigmaHQ rules (pySigma) achieve a 0.036% negative flag rate and 19.8% legacy recall, excelling on obfuscated scripts (72.7%-100%) while missing process-lineage (2.0%) and access-mask (13.3%) attacks. On DARPA OpTC, frozen Qwen3-Embedding-0.6B ($0.841$ macro-mean AUC) and TF-IDF ($0.816$) outperform BGE-small ($0.781$) and SecBERT ($0.652$), yet SecBERT drops to chance ($0.500$) against same-host pre-attack controls. 

---
# The role of failure and tacit knowledge in scientific research 

**Authors**: Iulia Georgescu, Venkatesh Narayanamurti  

**Link**: [PDF](https://arxiv.org/pdf/2612.22026)  

**Abstract**: This short essay discusses how the record of failure is captured in the corpus of scientific knowledge and how it is not (yet) available to train AI systems. We also touch on the implications for human and machine learning. 

---
# Nanbeige4.3-3B: Effective On-Policy Distillation for Strong Compact Agents 

**Authors**: Nanbeige Lab, Chen Yang, Chengrui Huang, Fufeng Lan, Hanhui Chen, Hao Zhou, Haojia Lin, Jianyong Xia, Jiaying Zhu, Jinlin Niu, Kai Wang, Li Wang, Muxuan Li, Qibin Jin, Qiliang Liang, Ran Le, Tao Gu, Tao Zhang, Tianyu Luo, Weizheng Gu, Yang Song, Yun Xing, Yuntao Wen, Zetian Zhang, Ziyao Xu, Zongchao Chen, Zongqiang Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.22025)  

**Abstract**: We present Nanbeige4.3-3B, a compact model built on a Looped Transformer architecture with only 3B non-embedding parameters that delivers strong agentic and reasoning capabilities. Building on Nanbeige4.2-3B, we use Nanbeige4.3-33B as the teacher to strengthen the compact model's ability to handle long-horizon interactions. To bridge the teacher--student capability gap, we introduce On-Policy Distillation (OPD) between supervised fine-tuning (SFT) and reinforcement learning (RL). The objective combines dense token-level supervision on student-generated turns with response-level reward weighting, concentrating distillation on responses where the student has more to learn from the teacher. Our data curation pipeline preserves task diversity while upsampling critical decisions, challenging turns, and student errors, and filtering out turns with unreliable teacher supervision or limited room for improvement. Experiments show that our OPD method delivers substantial standalone gains and supports further improvements through subsequent RL. Across 41 benchmarks spanning coding, tool use, professional office work, deep search, and complex reasoning, Nanbeige4.3-3B outperforms all $\le$4B baselines by a wide margin and takes the overall lead over larger 9B and 15B models. Its agentic performance is robust across diverse harnesses, leading the compared models in all nine tested benchmark--harness combinations. Even in fast, non-thinking mode, it outperforms similarly sized models with thinking enabled on the evaluated agentic tasks. These results demonstrate strong agentic capabilities at a compact parameter scale, supporting both reasoning-intensive and fast interactive workflows. 

---
# Operational UAV Wildfire Monitoring System over Cellular Networks: Deployment, Evaluation, and Evolution 

**Authors**: Panagiotis Kontopoulos, Ilias Psychogios  

**Link**: [PDF](https://arxiv.org/pdf/2612.22019)  

**Abstract**: Wildfire monitoring for public protection and disaster relief (PPDR) combines aerial sensing, wireless transport, artificial intelligence (AI), event geolocation, and operator interaction in a single operational workflow. Advances in unmanned aerial vehicles (UAVs), computer vision, and cellular communications have enabled wide-area services that complement fixed cameras and ground teams. This paper presents TwinLogic's operational, cloud-centric UAV wildfire-monitoring solution and its planned evolution toward distributed processing through AI-DroneFireSense (AI-DFS) in the 6G-PATH project. The current platform operates over commercial 4G/5G networks and integrates optical and thermal sensing, live video processing, smoke/fire recognition, temporal event confirmation, map-based geolocation, and human decision support. Independent engineering evaluations characterize multi-UAV communication, incident-critical stream prioritization, centralized application response, and the potential of local processing. These measurements are used to interpret the capabilities and limitations of the real-world cloud deployment rather than being presented as 6G-PATH results. Building on this baseline, AI-DFS prepares a common containerized workflow for controlled testing across cloud, edge, and far-edge/user-equipment resources. The paper therefore links an existing PPDR service, supporting engineering evidence, and a future KPI/KVI validation path while keeping established results separate from ongoing project work. 

---
# Novelty and Correctness: Task-Aligned Uncertainty Estimation in Vision-Language Models 

**Authors**: Kyoungwan Woo, Ege Demir, Stewart Jamieson  

**Link**: [PDF](https://arxiv.org/pdf/2612.22008)  

**Abstract**: Task-specific finetuning of vision-language models (VLMs) can produce well-formed outputs even as deployment inputs drift and accuracy degrades. We study task-aligned uncertainty estimation, which places estimators according to the task's failure modes. We evaluate a task-specific finetune of Qwen3.5-9B on 6,900 inputs across 23 controlled shift conditions: single and multi-property shifts in visual style and corruption, diagram structure, and labeling conventions. Decoder softmax distinguishes incorrect outputs well within individual conditions (0.89 AUROC) but is less sensitive to input shift (0.72 AUROC). Conversely, input shift is most detectable in intermediate vision encoder representations: distance and reconstruction-based estimators achieve 0.97-0.98 AUROC but weakly discriminate correctness (0.61-0.67 AUROC). At the token level, hidden-state probes substantially outperform softmax at identifying incorrect content tokens (0.96 vs. 0.65 AUROC; 0.73 vs. 0.18 AP). Softmax confidence instead drops sharply at error onset (0.92 AUROC) but recovers within a few tokens. These results indicate that, in constrained VLM tasks, input shift and prediction correctness are better estimated separately at different representation locations. 

---
# Rescuing Zero-Gradient Groups in Agent Reinforcement Learning through Execution-Certified Hindsight Relabeling 

**Authors**: Xiaotang Shang, Hongbo Wang, Yuanhao Li, Shaochen Lin  

**Link**: [PDF](https://arxiv.org/pdf/2612.22000)  

**Abstract**: In reinforcement learning for software-engineering agents, much of the cost produces no learning signal. Each repository-level rollout takes minutes of sandboxed execution, 60% to 80% fail under binary rewards, and under group-relative policy optimization a task whose rollouts all fail yields zero gradient. We present RESCUE, short for Recycling Execution-Screened Certified Unsuccessful Episodes, which recycles a failed rollout into positive training data only when execution shows its patch achieved behavior that transfers beyond the originating implementation. RESCUE reuses per-test results already computed for reward, requires a separate implementation to reproduce the behavioral change, screens out tests that merely restate the original diff, and back-translates the certified behavior into a synthetic issue with a fail-to-pass test. The resulting issue and trajectory train a separate hindsight channel that screens mismatched pairs and decays stale ones, leaving on-policy GRPO unchanged. We train Qwen2.5-Coder-7B and 14B on SWE-Gym and R2E-Gym and evaluate on a repository-disjoint SWE-bench Verified subset. At a matched rollout budget, RESCUE raises 7B resolution from 14.1% to 18.2%, ahead of reward-shaping, replay, task-generation, and hindsight-SFT baselines, the strongest of which reaches 16.9%, and reaches the discard baseline's final performance with 0.61$\times$ the rollouts, or 0.70$\times$ once certification-execution overhead is charged pro rata. Removing certification inflates patch size and doubles regressions. 

---
# A Second Opinion for Memory: Label-Free Error Stratification and Selective Repair for Long-Term Conversational Agents 

**Authors**: Xiaotang Shang, Hongbo Wang, Yuanhao Li, Ping Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.21999)  

**Abstract**: Long-term conversational agents answer from external memory through a single retrieve-and-generate pass that can fail silently. On LoCoMo, a structured-memory baseline matching full-context accuracy still answers over a quarter of questions incorrectly, while common introspective signals do not distinguish errors from successes. We present DGMA, Decorrelation-Gated Memory Access, a selective repair layer built on a simple criterion: a label-free check is informative only when its outcome differs between right and wrong answers. DGMA reads one frozen store through structured facts, dialogue windows, and whole sessions, representations with different failure modes. Agreement between the two most decorrelated readings stratifies LoCoMo error from 14.5% under agreement to 70.9% under joint failure. DGMA locks agreed answers and applies verified rescue, arbitration, or retry to the rest, without training or memory writes. Without label-informed trigger selection, DGMA raises LoCoMo from 72.6 to 80.3 at 22.6k tokens per question: $+1.8$ from reader stabilization and $+5.9$ from the gated layer. After label-informed pruning, it reaches 80.5 at 15.5k tokens, below the estimated 20k full-context cost, exceeds published results under the same protocol, and transfers unchanged to LongMemEval for a 5.8-point gain. The layer also improves six other memory readers with unchanged constants. In contrast, all tested label-free memory-editing operators lose 3.5-3.9 points at full scale because added content displaces useful retrieved facts. These results locate safe label-free adaptation in how memory is read, not in what it stores. 

---
# From OWL to Wikibase: Remodelling, Migration and Rule-Based Validation of a Knowledge Graph for Mathematical Models 

**Authors**: Aurela Shehu, Eloi Ferrer, Thomas Koprucki, Daniel Mietchen, Björn Schembera, Burkhard Schmidt, Karsten Tabelow  

**Link**: [PDF](https://arxiv.org/pdf/2612.21995)  

**Abstract**: Migrating a formally modelled OWL ontology into Wikidata or another Wikibase instance is often treated as a structural mapping problem: finding Wikibase items and properties, ideally aligned with Wikidata, that correspond to OWL classes and properties. This view overlooks harder challenges that determine whether the migration succeeds: deciding when a relation should become a qualifier rather than a separate statement, remodelling boolean properties as instances of specialized items, and preserving the ontology's semantic rigor once it is no longer enforced by OWL but maintained within an open, community-editable knowledge graph. We present a case study of such a migration for MathModDB, a research knowledge graph of mathematical models, into the MaRDI portal, a Wikibase instance for mathematical research data. We describe a general three-pass import strategy that reuses existing Wikidata items and properties wherever possible: first, creating one Wikibase item per OWL individual; second, attaching statements, reconstructing role-bearing relations via qualifiers; and third, normalizing inverse relations. Since Wikibase imposes no ontological constraints by default, and its standard property constraints apply to all uses of a property rather than to a class within a subgraph, we first expressed the constraints of the original ontology as ShEx-based EntitySchemas, then translated them into SPARQL-based validation rules, and extended these with rules mined from the knowledge graph, each effective only after approval by a domain expert. Applied to MathModDB, this raised the share of statements checked by at least one rule from 54% to 84%, and all reported violations were confirmed as errors in the data. The import strategy and validation framework are general and apply to any domain-specific ontology to be integrated into Wikidata or another Wikibase instance. 

---
# SWE-Quant: Benchmarking Coding Agents on Real-World Quantitative Finance Tasks 

**Authors**: Yifei Li, Zhehao Yin, Jie Yan, Zhensu Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.21946)  

**Abstract**: As autonomous coding agents achieve strong performance in general software engineering, they are increasingly adopted across quantitative research and trading systems. Unlike general software bugs that surface as explicit crashes, quantitative defects often fail silently: code executes and yields plausible outputs while violating mathematical, statistical, or economic assumptions, undermining research validity and capital safety. Yet existing repository-level benchmarks focus on general-purpose software infrastructure, leaving quantitative engineering reliability unmeasured. To fill this gap, we introduce SWE-Quant, a PR-grounded benchmark of 200 real-world 2026 tasks across 12 institutional quantitative repositories and 26,847 executable tests, evaluated offline under fail-closed grading with audited contracts. Across 19 models from 8 families, even the strongest frontier models resolve under 60% of tasks, with 72.0% of failures arising from silent quantitative or regression violations versus 9.7% general SE errors, confirming a persistent reliability gap in quantitative software engineering. The SWE-Quant dataset will be publicly released upon acceptance. 

---
# Explainability-Guided Diversity for Unsupervised Anomaly Detection Ensembles 

**Authors**: Jordan Levy, Paul Saves, Moncef Garouani, Nicolas Verstaevel, Benoit Gaudou, Vincent Talon  

**Link**: [PDF](https://arxiv.org/pdf/2612.21927)  

**Abstract**: Diversity in ensembles of Unsupervised Anomaly Detection (UAD) remains challenging due to the absence of ground-truth labels. While combining complementary detectors improves ensemble performance, maximizing diversity blindly fails when weak detectors are present. In this work, we conduct an analytical study of explanation-based ensemble diversity in UAD, shifting diversity evaluation from 1-dimensional anomaly scores to internal feature attributions and marginal effects. Across a benchmark of 80 selected datasets (23 real-world and 57 synthetic variants spanning 4 anomaly types, between 3 and 166 dimensions) and 14 diverse UAD models, we evaluate 8 diversity metrics derived from local (KernelSHAP, LIME) and global (ALE, PD) explainers against conventional output-based baselines. Comparing purely unsupervised raw correlations with performance-controlled partial correlations yields three core findings. First, when individual performance is unknown, accurate detectors converge while failing detectors diverge arbitrarily, creating a minority-error trap that causes output baselines to fail on nearly 75% of datasets, whereas explainability metrics remain far more resilient. Second, once individual performance is controlled via partial correlation, all metrics achieve significant positive complementarity; whereas output baselines remain unstable across datasets, global ALE and local SHAP provide far greater regularity (exceeding 80% positive datasets for ALE with nearly half the standard deviation), with D ALE Pearson ranking in the top statistical clique. Third, ALE outperforms PD and SHAP outperforms LIME, while rank-based NDCG metrics better resist high-dimensional dilution (d > 10). Together, these findings identify global ALE and rank-based SHAP as reliable complementarity signals for future ensemble selectors pairing XAI diversity with unsupervised performance estimation. 

---
# When Seeing Overrides Hearing: Mitigating Visual Dominance and Cross-Modal Hallucination in Audio-Visual LLMs 

**Authors**: Jung-Yeon Lee, Jae-Ho Lee, Gyeong-Moon Park  

**Link**: [PDF](https://arxiv.org/pdf/2612.21914)  

**Abstract**: Audio-Visual Large Language Models (AV-LLMs) have achieved strong performance across diverse audio-visual understanding tasks, yet remain prone to cross-modal hallucinations, where one modality improperly influences predictions about another and leads to incorrect outputs. Recent methods based on contrastive decoding mitigate such hallucinations by comparing predictions from multiple modality-specific branches. However, our empirical analysis shows that two limitations remain insufficiently addressed: modality attention imbalance and decoding-stage interference from the modality irrelevant to the user instruction. To address these limitations, we propose ABC (Attention Balancing and Cross-Modal Correction), a training-free decoding framework for AV-LLMs. ABC consists of two components. Inter-Modality Attention Balancing (IAB) reduces visual-audio attention imbalance by intervening in visual key representations, while Selective Cross-Modal Correction (SCMC) uses instruction-conditioned modality relevance and branch confidence to restore target-modality evidence and suppress non-target-modality interference during decoding. Extensive experiments on MMA-Bench and AVHBench with VideoLLaMA2-AV and video-SALMONN2+ demonstrate that ABC consistently outperforms state-of-the-art methods. Averaged across the evaluated settings, ABC improves the base models by 10.69 percentage points (pp) on MMA-Bench and by 3.37 pp in QA accuracy and 0.39 in GAVIE-A on AVHBench. 

---
# Language models use both proactive and retroactive mechanisms to make compositional inferences 

**Authors**: Simon Jerome Han, Amir Zur, Thomas Icard, James L. McClelland  

**Link**: [PDF](https://arxiv.org/pdf/2612.21907)  

**Abstract**: One of the most powerful features of modern language models (LMs) is their ability to generalize about novel in-context information. A fundamental component of this ability is compositional inference: the capacity to combine multiple new relations such as `Tom's father is Steve' and `Jim's father is Tom' in order to arrive at an unstated inference such as `Jim's grandfather is Steve'. In this work, we study how LMs make these kinds of inferences. Using a variety of causal interventions on Llama 3.1 405B Instruct, we first demonstrate that 405B Instruct uses two functionally independent mechanisms to do so: a proactive mechanism that makes generalizations as soon as information is available in-context, and a retroactive mechanism that reasons about what is in-context only when it is necessary for predicting the immediate next token. We then consider why 405B Instruct uses two different mechanisms to make compositional inferences. We find that 405B Instruct uses contextual information to choose when to use the proactive mechanism, and that the proactive mechanism enables it to make deeper inferences than what the retroactive mechanism supports on its own. Taken together, our work finds that LMs use two distinct and interpretable mechanisms to infer novel relations from in-context information, and that LMs use contextual cues to decide when to precompute relevant information for later inferences. 

---
# What Repeats Is Heritable: Finding Latent Phenotypes in Image Embeddings of Replicated Field Trials 

**Authors**: Mike Boss, Michele Volpi, Lukas Roth  

**Link**: [PDF](https://arxiv.org/pdf/2612.21888)  

**Abstract**: Phenotyping platforms image crop genotypes every few days, but only a few predefined traits reach breeding. Image embeddings could serve as label-free latent phenotypes, but weather, light and growth stage dominate their variance. Our key insight is that in multi-environment trials, embedding directions along which genotypes correlate across seasons or sites isolate a heritable subspace. Their correlation on unseen genotypes and a held-out year ranks encoders without trait labels or genetic markers, in line with how well withheld markers predict genotype scores. A genome-wide association study of the directions over seasonal windows recovers planted effects and dates the genomic regions it finds. Across 34 frozen encoders on wheat, DINOv2 and DINOv3 lead most other families, and all but one detect a region near a gene for spikelet number, a trait the phenotyping platform never measures. In-domain training does not beat DINO encoders overall but captures wax-associated regions better and the spikelet-number region worse. 

---
# WETAP: Width-Entropy-Aware Token Tree with Probability-Depth Pruning for LLM Speculative Decoding 

**Authors**: Leiquan Zheng, Yuan Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.21876)  

**Abstract**: Speculative decoding (SD) accelerates LLM inference by using a draft model to generate candidate tokens and a target model to verify them in parallel. Tree-based SD methods further expand candidate sequences into a token tree to increase accepted tokens per verification. We find that the desired expansion width varies with layer-wise uncertainty, adjacent-layer entropy exhibits strong persistence, and deeper tokens can retain acceptance potential even as cumulative draft probability decreases with depth. These findings are not jointly captured by the fixed-width construction and probability-only pruning commonly used in existing methods. Motivated by these findings, we propose WETAP, a training-free framework for adaptive tree construction and pruning. WETAP uses previous-layer entropy to determine the next-layer width and a probability-depth joint score to retain potentially acceptable deep tokens during pruning. Across model families and tasks, WETAP consistently outperforms strong tree-based baselines, achieving up to 2.5x and 4.8x speedup on 8B and 70B LLaMA target models, respectively. Integrating WETAP with EAGLE-3 also yields consistent gains, demonstrating compatibility with an EAGLE-style drafter. 

---
# IterSim: Rethinking Training Simulation in the Agent Era 

**Authors**: Yanru Li, Ting Sun, Xiaojie Huang, Zeyu Li, Junfeng Lin, Zongle Huang, Xingyi Li, Zhehao Lin, Guangrong He, ChonLam Lao, Mingyu Gao  

**Link**: [PDF](https://arxiv.org/pdf/2612.21875)  

**Abstract**: In large-scale LLM training, every bit of GPU performance matters. Achieving high training performance increasingly requires labor-intensive optimizations at the kernel level. Coding agents are beginning to automate this process, but require frequent and inexpensive performance feedback. Training simulation can provide such feedback, yet existing simulators are designed primarily for configuration exploration rather than the continuous evaluation of evolving implementations.
We present IterSim, a training simulator designed for agent-driven performance optimization. IterSim evaluates large-scale distributed training using a single physical GPU by emulating local kernel interactions, simulating remote GPU behavior, and adaptively reusing performance measurements across implementation changes.
Across 35 training configurations on 32-256 H200 GPUs, IterSim achieves mean absolute percentage errors of 1.75% in step time and 0.66% in peak memory, using $126\times$ fewer GPU-hours than a state-of-the-art training emulator. Given a kernel optimization task targeting $1.5\times$ the original training throughput, a coding agent using IterSim reaches the target $7.24\times$ faster and consumes $155.6\times$ fewer GPU-hours than the same agent using a state-of-the-art simulator, with a final step-time prediction error of only 2.7% for the resulting implementation. 

---
# One, Two, Too Many: Evaluating Spatial Object Counts in Recent Text-to-Image Diffusion Models 

**Authors**: René Peinl, Vincent Tischler  

**Link**: [PDF](https://arxiv.org/pdf/2612.21854)  

**Abstract**: Object counting remains one of the weakest capabilities of text-to-image (T2I) diffusion models, yet the benchmarks used to measure it are themselves unrelia-ble: automatic judges built on vision language models (VLMs) often miscount as soon as images contain more than about five objects, prompts are frequently am-biguous and scoring schemes award points to clearly incorrect images. We ana-lyze five recent T2I benchmarks, document these flaws with concrete examples, and evaluate nine recent open-weight T2I models with an average age of only 3.9 months using the existing measures. We then present SITUATE+, a benchmark of 720 prompts in nine natural scenes covering 18 object types, counts from 1 to 15, spatial relations and color constraints, for which exact ground-truth images are rendered with Blender. Comparing eight judge configurations on these ground-truth images, an evaluation harness around the segmentation model SAM 3.1 reaches 93% accuracy, while the popular Qwen3 VL 8B judge reaches only 42%. Applied to the nine T2I models, even the best system answers fewer than 56% of the prompts fully correctly, with accuracy degrading sharply as object counts grow; detailed prompts and rewriting with a large language model miti-gate, but do not solve, the problem. Benchmark, ground-truth data and evaluation code are made publicly available, together with a visualization for human-in-the-loop quality assurance. 

---
# Optuna GPSampler: Fast yet High-Performing Gaussian Process-Based Bayesian Optimization 

**Authors**: Shuhei Watanabe, Kaito Baba, Eri Sawada, Yunzhuo Wang, Yoshihiko Ozaki, Masashi Shibata  

**Link**: [PDF](https://arxiv.org/pdf/2612.21793)  

**Abstract**: Gaussian process-based Bayesian optimization (GPBO) is a widely used approach to expensive black-box optimization (BBO). Although Optuna is broadly adopted for BBO, its native BO functionality has historically centered on the tree-structured Parzen estimator. We introduce GPSampler, a GPBO sampler stable since Optuna 5.0 that supports single- and multi-objective optimization, outcome constraints, and batch suggestion. GPSampler follows a convention-over-configuration (CoC) design where Optuna provides a fixed GPBO pipeline while OptunaHub offers configurable alternatives. This design eliminates dependencies on GP and GPBO frameworks, enabling implementation-level optimization tailored to the fixed pipeline and keeping Optuna's maintenance surface small. Experiments on representative problems show 10--100x speedups over a conventional GPBO pipeline while retaining competitive performance under their respective default configurations. 

---
# Personalized Visual Representation Alignment for Generative Multimodal Recommendation 

**Authors**: Seonwoo Choi, Kibum Kim, Chanyoung Park, Donghyun Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.21787)  

**Abstract**: With the development of Vision-Language Models (VLMs) for multimodal understanding, recommender systems have increasingly leveraged them to process heterogeneous sources of user-interacted items for recommendation. By fine-tuning VLMs on user interaction data, prior works have adapted these models to capture user preferences, enabling personalized multimodal recommendation. Despite these advances, however, we identify two key limitations: 1) the visual features directly extracted by vision encoders (e.g., CLIP) are insufficient for capturing personalized user preferences, as such encoders are generally trained for generic visual perception rather than capturing user-specific preferences; and 2) existing VLM-based methods often underutilize visual features of user-interacted items in later LLM layers, relying instead on textual descriptions for recommendation -- an unexpected bias that diminishes the contribution of visual features. To address these two limitations, we propose PerVRA, a VLM-based recommendation model consisting of a Personalized Visual Representation Learning (PVRL) module and a Personalized Multimodal Alignment (PMA) module. Specifically, we employ dual contrastive learning, where each module is equipped with its own contrastive objective: The PVRL module learns personalized visual features from user interaction history, while the PMA module enhances the contribution of visual features to the VLMs by explicitly aligning them with text features. Extensive experiments on real-world Amazon and H&M Fashion datasets demonstrate that PerVRA consistently outperforms strong VLM-based methods over diverse personalized tasks. Moreover, our ablation studies show that addressing these two limitations is critical for building effective VLM-based recommender systems. 

---
# What Should Agents Disclose? A Controlled Study of Cost-Aware Multi-Agent LLM Coordination 

**Authors**: Yinghao Li, Shaojuan Wu, Yanyan Wang, Shike Li, Chenchen Zhang, Yang Gao  

**Link**: [PDF](https://arxiv.org/pdf/2612.21786)  

**Abstract**: LLM agents coordinating for users hold private constraints and costs, yet avoiding literal private disclosures can hide that one feasible choice is far costlier than another. We test whether qualitative burden, expressed as coarse non-numeric disruption levels, bridges binary feasibility and exact private displacement costs in CalBench, a cooperative calendar-scheduling benchmark with discrete costs. Holding scheduling fixed across seven models, we vary report content, representation, guidance, and recipient visibility, tracing messages to slot choices and outcomes. On five complete model grids, required qualitative-burden reports steer agents toward cheaper feasible slots and lower completed-meeting regret relative to feasibility-only reporting. A guided four-label card cuts completed-meeting regret by 36% to 71% across three API models and keeps significant gains on four of five grids under a moderate unscheduled-meeting penalty ($\lambda=10$). Fixed cards raise burden-reporting consistency when free-form reporting is sparse, though regret differences over free-form text are model-dependent and non-significant. Shared labels improve agreement and shorten discussion. Literal lexicon audits show fewer private-detail mentions under qualitative reporting, while labels intentionally disclose coarse burden tiers rather than offering formal privacy guarantees. 

---
# Routine colonoscopy images reveal a mucosal ageing phenotype associated with subsequent colorectal risk 

**Authors**: Siyuan Li, Yan Zhu, Jiaqi Yuan, Yifan Qu, Chenglang Qian, Sheng Zhou, Hao Yang, Ruijie Yang, Zeyu Zou, Lili Ma, Huili Wu, Wei Shao, Guoliang Ye, Shujun Wang, Ye Wang, Biao Shen, Yingqian Duan, Yichi Xu, Yuan Huang, Xian Yang, Chao Zhao, Quanlin Li, Pinghong Zhou, Shuo Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.21782)  

**Abstract**: Biological ageing varies across organs and among individuals of the same chronological age. Although chronological age guides colorectal cancer screening, the clinical significance of variation in intestinal ageing remains unclear. Here we show that colonoscopies reported as normal reveal a mucosal ageing phenotype associated with colorectal lesions detected years later. We developed GutAge, an artificial intelligence-based ageing clock, using images from 104,598 negative colonoscopies. Across ten evaluation cohorts, GutAge estimated chronological age with an overall mean absolute error of 4.97 years. Generative modelling linked an older mucosal appearance to less distinct vascular markings. Mouse histology and human mucosal transcriptomics provided complementary evidence of vascular changes associated with intestinal ageing. In an exploratory retrospective cohort, each standard deviation increase in the mucosal age gap was associated with a 14% higher hazard of polyp detection and a 15% higher hazard of adenoma or adenocarcinoma detection after adjustment for chronological age and sex. These findings identify a vascular correlate of intestinal ageing and raise the possibility that mucosal age could help guide the timing of repeat colorectal cancer screening. 

---
# Slurmtainer: Safer Agentic Supercomputer Use in Userland 

**Authors**: Jeffrey Kelling, René Widera, Julian Lenz, Nikhil Rao, Sunita Chandrasekaran, Richard Pausch, Michael Bussmann  

**Link**: [PDF](https://arxiv.org/pdf/2612.21776)  

**Abstract**: Autonomous agents driven by large language models increasingly do research-adjacent tasks, and work best where a machine can check their work. Supercomputing is the next frontier: setting up a software stack, tuning a simulation or applying a published method are tasks that researchers defer because they cost time, not because they are hard. Letting an agent do them, however, means handing it an account on a shared machine. Today's harnesses run arbitrary code and cannot prevent damage or exfiltration of unrelated data. On a compute cluster, an agent with access to the scheduler inherits the user's entire allocation without a rate limit. We present Slurmtainer, a userland wrapper that keeps an agent in a container yet still lets it drive Slurm: the agent submits, monitors and cancels container-wrapped jobs through a node-local server, while a per-client token bounds access to both compute resources and data. If the cluster allows jobs to submit further jobs (nested submission), the same token---and therefore the same ceilings---applies to those nested jobs. The jail---the container sandbox around the client---holds no live scheduler credential, but the cluster's scheduler stays the authority. It runs without administrator privileges on small clusters and leadership-class supercomputers like Frontier alike. We demonstrate our implementation by having an agent deploy and run a distributed simulation and in-transit model-training workflow. 

---
# CLOVER: Verifying Recursive Self-Improvement in Open-Ended Question Answering 

**Authors**: Zhijian Wei, Guoyi Li, Xiaoliang Shi, Changhua Meng, Shuangjia Zheng, Jing Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.21750)  

**Abstract**: Recursive self-improvement (RSI) has advanced most rapidly in settings where answers are automatically verifiable. Open-ended question answering lacks such answer keys, so evaluation cannot reliably tell whether a change genuinely repairs an error or merely redistributes it across contexts. Medical question answering makes the difficulty concrete: a model that answers correctly may abandon its answer once a user cites a senior physician, yet relayed advice is often right, so lowering deference merely trades wrongly adopted advice for wrongly rejected advice. We present CLOVER (CLOsure-VErified Recursion), a framework for making open-ended self-improvement verifiable, cumulative, and deployable without additional serving cost. In each recursive round, an autonomous research agent identifies a behavioral defect by contrasting input conditions and proposes updates from interchangeable intervention families, including weight-space edits, post-training methods, and inference-time control. Only updates that outperform the parent model are admitted, merged into the model weights, and used to seed the next round. On AuthQA, we evaluate every case under neutral, misleading, and reliable authority guidance. A single accepted edit raises held-out misleading-guidance scores by +3.79 points with zero serving overhead, while recursive composition lifts development performance from 31.57 (Guard) to 38.54 -- improving all three conditions simultaneously without sacrificing general capabilities. Beyond higher scores, these gains stem from replacing generic hedging with concrete, verifiable criteria, demonstrating clear superiority of our method. 

---
# ConceptAttack: Concept-Wise Optimization for Black-Box Adversarial Attacks on Large Vision-Language Models 

**Authors**: Xulin Chen, Rémi A. Chou  

**Link**: [PDF](https://arxiv.org/pdf/2612.21740)  

**Abstract**: Targeted adversarial attacks on Large Vision-Language Models (LVLMs) remain challenging because the target text typically consists of multiple complementary semantic concepts, such as objects and actions (or states). Existing transfer-based attacks, however, optimize perturbations at the image or crop granularity, creating an optimization granularity mismatch between the compositional attack objective and the optimization units. To address this limitation, we propose ConceptAttack, a novel black-box adversarial attack framework that reformulates targeted attacks as concept-wise optimization. Specifically, ConceptAttack decomposes the attack objective into complementary semantic concepts and realizes concept-wise optimization through three components: Uncertainty-Aware Concept Localization (UCL), which maintains multiple candidate localization hypotheses for stochastic optimization; Concept-Guided Perturbation Gating (CPG), which allocates perturbation optimization to concept-relevant regions; and Concept-Guided Non-Uniform Resampling (CNR), which enables context-preserving multi-scale concept optimization through concept-conditioned sampling-density modulation. Extensive experiments on multiple open-source and commercial LVLMs demonstrate that ConceptAttack consistently outperforms state-of-the-art black-box attack methods. Comprehensive ablation studies further verify the effectiveness of each proposed component and validate the proposed concept-wise optimization paradigm. 

---
# CEDAR: CUDA-Enabled Decision-Tree Algorithm for Regression 

**Authors**: Cristobal Heredia Galleguillos, Yifan Li, Pedro Chumpitaz-Flores, Kaixun Hua  

**Link**: [PDF](https://arxiv.org/pdf/2612.21706)  

**Abstract**: Mixed-integer programming (MIP) has become a powerful framework for learning optimal decision trees, yet existing MIP and branch-and-bound (B&B) formulations for regression either restrict features to binary encodings or scale poorly once continuous, large-scale data are introduced. Binarizing the features can sacrifice global optimality, whereas the one-hot encoding, which preserves it, inflates the problem size. Moreover, recent continuous-feature B&B methods remain CPU-bound and underutilize the parallel structure of subtree evaluation. We recast optimal regression-tree training as a branch-and-bound search over continuous features and propose CEDAR (CUDA-Enabled Decision-tree Algorithm for Regression), a GPU-native regression tree solver that evaluates thousands of candidate subtrees in parallel within each branch-and-bound iteration. We extend an interval bound to penalized regression and derive a relaxed MIQP lower bound for further tightening. Combined with massive parallelization across thousands of concurrent CUDA threads, these bounds prune most of the search space before any subtree is enumerated, and the GPU evaluates the survivors at a throughput unattainable by CPU-based MIP or B&B solvers. On continuous-feature benchmarks with up to 7.1 million samples, CEDAR delivers provably optimal depth-2, depth-3, and depth-4 regression trees with order-of-magnitude speedups over state-of-the-art CPU B&B baselines. 

---
# PhaseFormer+: A Unified Phase-Aligned View of Periodicity and Trend for Efficient Time-Series Forecasting 

**Authors**: Yiming Niu, Jinliang Deng, Jingcai Guo, Hao Wang, Xiaofeng Zhu, Yongxin Tong  

**Link**: [PDF](https://arxiv.org/pdf/2612.21699)  

**Abstract**: Recent advances in efficient time series forecasting have largely relied on exploiting the low-dimensional structure of periodicity, with considerably less attention paid to that of trend evolution. While periodic pattern estimation and trend extrapolation pose distinct predictive problems, we show that phase alignment provides a common representation for exploiting their respective low-dimensional structures. Building on this insight, we propose PhaseFormer+, which organizes a time series along the cycle and phase dimensions, yielding phase tokens that expose periodic redundancy and a level token that captures cycle-level evolution. This representation enables a lightweight phase pathway for estimating recurring patterns and an anchored low-rank trend pathway for extrapolating evolving levels, with their complementary forecasts integrated through a learnable gate. Our theoretical analysis establishes the statistical advantages of cross-phase aggregation, characterizes the structural effects of period folding, and explains the benefits of low-rank trend estimation and the interplay between level and shape prediction in gated fusion. Evaluated against twelve baselines on nine benchmarks, PhaseFormer+ achieves the lowest average mean squared error (MSE) on all nine, using only 1/417 of the parameters and 99.9% fewer FLOPs than PatchTST on Traffic at horizon 96. Relative to PhaseFormer, PhaseFormer+ reduces MSE by 3.2% across 36 forecasting settings, with reductions of 3.6% and 3.3% in trend and periodic errors, respectively. 

---
# Eidolon: Accelerating OS Agent Serving with Speculative Action Execution 

**Authors**: Zerui Wang, Qinghao Hu, Hanjing Wang, Haojie Duanmu, Haoran Xu, Jihu Guo, Xingcheng Zhang, Dahua Lin, Peng Sun, Rong Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.21689)  

**Abstract**: OS agents, also known as computer-use agents, drive desktop applications through a sequential loop that waits for desktop execution at each step. Existing optimizations accelerate model inference or interleave concurrent tasks, improving throughput without reducing desktop execution time. Our key insight is that although thinking tokens dominate policy generation, the next GUI action can often be determined by the current screenshot and history before thinking completes.
Based on this insight, we present Eidolon, an OS agent serving system that hides desktop execution latency by overlapping speculative action execution with ongoing policy thinking. Eidolon co-designs two components. First, DraftCore piggybacks activated-LoRA drafters onto the policy's frozen weights and prefix KV cache to generate candidate actions early with minimal decoding overhead. Second, MirrorDesk introduces a new OS primitive, dfork (desktop fork), to isolate speculative execution until policy verification by directly reusing the shared guest kernel and duplicating only desktop processes and their associated state via copy-on-write. Evaluations on OSWorld show that Eidolon speeds up step execution by up to 1.44x, reaching 89-93% of the zero-overhead overlap bound without compromising task success. Moreover, MirrorDesk forks desktops within 62 ms, 8.8-48.2x faster than existing sandbox cloning. 

---
# M$^2$-Merge: Modality-Compatible Expert Merging for Multimodal Mixture-of-Experts Models 

**Authors**: Lin Li, Jiajun Yu, Yan Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.21671)  

**Abstract**: Sparse activation lets multimodal Mixture-of-Experts (MoE) models compute with only a few experts per token, yet deployment still requires storing and keeping the full expert table resident in memory. Training-free expert merging addresses this bottleneck by consolidating redundant experts. Existing methods usually estimate redundancy from a single modality-agnostic token pool. We find that pooling text and visual tokens can obscure modality-specific expert roles: experts essential to the smaller population can receive diluted scores, and two experts can appear interchangeable while disagreeing on an entire population. We present M$^2$-Merge, a training-free framework that keeps modalities separate throughout merging: a unified modality-conditioned evidence framework profiles each expert, reserves protected merge centers for modality-specific and shared roles under a fixed budget, and scores candidate merges by agreement measured on each population separately. Grouped experts are then fused after neuron-permutation alignment in a low-rank subspace anchored to the center, and contracting the router to the centers yields a standard, physically smaller checkpoint. Experiments on Kimi-VL-A3B-Instruct and DeepSeek-VL2-Tiny show that this modality-conditioned consolidation consistently improves the accuracy-compression trade-off over training-free expert-merging baselines. At 75% expert reduction, M$^2$-Merge retains substantially more original performance than the strongest baseline while reducing peak memory by 51.8% and improving decoding throughput by $1.74\times$. 

---
# Feature Space Decoupling and Calibration Re-weighting for Cold-Start Exemplar-Free Class-Incremental Learning 

**Authors**: Jeevan Thapa, Rui Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.21668)  

**Abstract**: Exemplar-free class-incremental learning (EFCIL) must preserve previously learned classes without retaining past examples. Recent methods based on Gaussian class prototypes show promising performance. However, they face two fundamental challenges as the feature extractor evolves. One major obstacle is that new-class features tend to interfere with old-class representations. Although contrastive learning alleviates this issue in warm-start settings, applying it directly in cold-start EFCIL disrupts both old- and new-class representations. Moreover, stored old-class prototypes drift away as the feature space is updated using new-class data. To resolve these problems, we propose a unified two-stage EFCIL framework. In the first stage, we mitigate the representation disruption by decoupling the contrastive-learning space from the classification space. Specifically, we propose to apply contrastive learning in a separate embedding space while leveraging features from the old feature extractor as anchors. We further propose an old-class repulsion mechanism that enhances separation between old- and new-class features to complement the contrastive learning objective in the classification space. In the second stage, we propose a generic calibration method that derives class-specific calibrators based on estimated prototype-feature similarities. The closed-form weighted least-squares solutions effectively mitigate prototype drift without iterative optimization. In addition, we show that existing calibrators are special cases of ours. Extensive experiments across multiple benchmarks show that our proposed framework achieves state-of-the-art performance. 

---
# Fish Audio Realtime1-Mini Technical Report 

**Authors**: Yifan Cheng, Shijia Liao, Jiahua Liu, Qingzheng Wang, Chang Zeng, Haoyang Zhang, Xiangyu Zhang, Xin Chen, Zeyuan Cui, Tianyi Guan, Shidong Li, Tianyu Li, Songting Liu, Yun Liu, Gangin Park, Jiawei Qian, Xuan Shi, Xuehao Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.21664)  

**Abstract**: We present Fish Audio Realtime1-Mini, the speech-in, text-out reasoning model behind Fish Audio's full-duplex real-time voice agent. It pairs a causal streaming audio encoder with Realtime1-Mini-Thinker, a 35B-A3B hybrid linear-attention mixture-of-experts language model that reasons in an explicit thinking block before it replies or calls a tool. We convert a pre-trained non-causal audio encoder into a causal one, so that audio can be encoded as it arrives and never has to be encoded again, then align it to the frozen Realtime1-Mini-Thinker and keep it frozen for the rest of training. Realtime1-Mini-Thinker is then trained with audio-text mid-training, supervised fine-tuning for reasoning and voice-agent behavior, and three stages of reinforcement learning, the last on simulated noisy phone calls with interrupting callers, where one outcome reward trains how the model uses what it hears together with how it thinks and acts; during this stage its thinking per turn became about a fifth shorter. With a language model that activates 3B of its 35B parameters per token, our voice agent reaches an index of 84.9 on the Artificial Analysis Speech-to-Speech leaderboard, fifth among 23 systems; among the flagship real-time systems of major labs that we compare against, it is third on the index and first on Big Bench Audio (99.7) and $\tau$-Voice 2.0 (80.7). On Audio MultiChallenge, evaluated on the standalone Thinker model (offline text-output, not the full-duplex voice agent) using the open-source release, Realtime1-Mini passes 63.6% of the multi-turn spoken dialogues; only Gemini 4 models score higher on the official text-output leaderboard. We open-source Realtime1-Mini, and readers can try our real-time voice agents at this https URL. 

---
# MTSFM: A Manufacturing Time-Series Foundation Model from Heterogeneous Industrial Data 

**Authors**: Jongwon Kim, Minjun Son, Jaechan Lee, Juyoung Ha, Junhui Park, Samuel Yoon, Byunghun Song, Chiehyeon Lim, Hojin Cho, Young Myoung Ko  

**Link**: [PDF](https://arxiv.org/pdf/2612.21660)  

**Abstract**: Domain-specific foundation models are emerging in fields such as finance and healthcare to improve task performance by learning from specialized data. However, foundation models for manufacturing encounter difficulties due to heterogeneous data sources and restricted access to process information. We introduce the Manufacturing Time-Series Foundation Model (MTSFM), which supports both process forecasting and fault classification. The model is developed through continual pretraining on manufacturing and related industrial time series that we collected and preprocessed. We screen 105 candidate datasets and apply a unified 4-stage preprocessing pipeline to prepare heterogeneous records for pretraining, yielding 65 contributing datasets across 11 manufacturing domains. Statistical and embedding analyses of samples from these data reveal differences from general reference data, motivating the development of a manufacturing-specialized foundation model. We also organize manufacturing evaluation datasets into 3 public forecasting tasks and 4 fault-classification tasks. We measure forecasting errors only for variables relevant to each task, rather than all variables, and set forecast horizons to match the time scales of operational decisions. For fault classification, we design data splits considering operating conditions. Compared with the general pretrained backbone, MTSFM reduces MSE by 3.6% on average across the 3 public forecasting tasks and increases average macro-F1 from 74.1 to 77.8 across the 4 classification tasks. In the Liquid-Sugar case study, MTSFM reduces saturator feed-flow forecasting MSE from 48.88 with Multistage Net, the site's process-specific model, to 46.97. 

---
# Turning Actions Against Policies: Adversarial 3D Objects for Vision-Language-Action Models 

**Authors**: Wenxuan Wang, Wenhao He, Congqi Cao, Xuelin Qian  

**Link**: [PDF](https://arxiv.org/pdf/2612.21649)  

**Abstract**: Vision-language-action (VLA) models couple visual perception with robotic control, making their actions vulnerable to adversarial changes in workspace appearance. We study adversarial 3D textures on a fixed carrier placed in the robot's workspace, where only the surface texture is optimized to disrupt closed-loop manipulation. This setting presents two challenges: maximizing action deviations does not necessarily produce opposing control decisions, while surrogate-rendered observations can introduce discrepancies in policy evaluation and native rendering lacks texture gradients. To specify explicit counteractions, we propose control-aware action reversal, which derives opposing translation, inverse rotation, and opposite gripper targets from clean-policy predictions. To optimize the 3D texture toward these targets, we develop native-forward gradient transport, which evaluates policy losses on native simulator observations while approximating the rendering Jacobian through an aligned surrogate. Experiments across four LIBERO suites demonstrate substantial disruption of OpenVLA and OpenVLA-OFT, with mean task success dropping by up to 64.4 percentage points, alongside cross-model transfer without target-policy optimization. These findings reveal the vulnerability of closed-loop VLA control to persistent adversarial 3D appearance. 

---
# RoAR: Robust Test-Time Refinement with Unknown Priors for Vision-Language Models 

**Authors**: DoYoung Kim, Changkyu Choi, Adín Ramírez Rivera, Jee-Hyong Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.21646)  

**Abstract**: Test-time adaptation improves the zero-shot predictions of vision-language models using only the unlabeled test pool, and its gains are measured on pools whose priors are fixed: classes are roughly balanced, every class in the label set is present, and every image belongs to the label set. A deployed model receives a pool whose priors are unknown. We show that strong gains on the original benchmark pools need not persist when their class composition changes. The strongest evaluated baseline on the original pools falls below zero-shot in mean accuracy at the strongest tested level of class imbalance, class absence, and open-set contamination. We release an evaluation protocol that turns the class composition of a test pool into controlled prior axes, and we propose RoAR (Robust Anchored Refinement), a transductive test-time refinement for pools with unknown priors. It pairs a vision-language model with a self-supervised encoder, screens potentially unknown images before aggregation, and holds a selectively reweighted zero-shot anchor fixed during refinement. In two-view pooling, anchor confidence sets the total prototype exponent, while geometric scores determine the relative weights of the prototype views. With a single configuration shared across all datasets and prior settings, RoAR matches the strongest existing method on the original pools, improving over zero-shot by 7.7 percentage points on ImageNet and ten cross-domain datasets. Under severe class imbalance or absent classes, where that method drops below zero-shot, RoAR outperforms it by about 8 percentage points. 

---
# RTP: Recall Then Prune for the Recall-Interference Paradox in High-Resolution MLLMs 

**Authors**: Enzhao Li, Xing Wang, Yan Kou, Zongben Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.21645)  

**Abstract**: Fine-grained reasoning in high-resolution images requires multimodal large language models (MLLMs) to locate small, question-relevant regions without overwhelming the final decoder. When a single relevance threshold controls both region discovery and crop selection, recovering more evidence also admits additional visual content. Threshold sweeps and fixed-evidence experiments reveal a recall-interference trade-off: restrictive selection can miss relevant regions, whereas permissive selection can introduce redundant or irrelevant crops that reduce answer accuracy. We call this the recall-interference paradox and propose RTP (Recall Then Prune), a training-free two-stage method for frozen white-box MLLMs. Hidden-State-Assisted Recall (HSAR) combines purified role-conditioned attention with multi-layer hidden-state similarity to recover regions missed by attention alone. Posterior-Sufficient Pruning (PSP) scores each crop in isolation and selects the smallest subset satisfying a joint evidence criterion under a finite-witness model. In our evaluation, RTP improves overall accuracy over HiDe in all nine backbone-benchmark settings on V* and HR-Bench at 4K/8K, and fixed presets transfer to the evaluated multiple-choice subsets of ZoomBench and TreeBench. With Qwen3-VL-8B, RTP reaches 95.3% on V*, 82.8% on HR-Bench-4K, and 81.5% on HR-Bench-8K, improving direct answering by 12.0, 5.6, and 8.9 percentage points, respectively. On V*, PSP removes 45.9%-70.0% of HSAR crops before final decoding. Fixed-evidence interventions further show that pruning recovers accuracy even when the target crops are already available. 

---
# SWE-KERNEL-BENCH: A Live Benchmark for GPU Kernel Generation 

**Authors**: Matan Orbach, Yoav Kantor, Ariel Gera, Assaf Toledo  

**Link**: [PDF](https://arxiv.org/pdf/2612.21630)  

**Abstract**: We introduce SWE-KERNEL-BENCH, a live GPU kernel optimization benchmark that is periodically refreshed with new tasks derived from performance improvements merged into widely used open-source repositories. Its automated pipeline converts merged pull requests into tasks, each pairing an unoptimized source implementation with the corresponding maintainer-reviewed and shipped gold implementation. The benchmark evaluates whether coding agents can attain this performance target while preserving correctness. The first release contains 160 tasks from 10 production repositories and spans CUDA and Triton. Evaluating the benchmark on NVIDIA H100 with eight contemporary agentic systems shows that the best-performing system produces correct kernels for 92% of tasks, yet matches or exceeds gold performance on only 58%, revealing substantial headroom in real-world GPU kernel optimization. SWE-KERNEL-BENCH is available at this https URL. 

---
# One Rollout Is Enough: Offline On-Policy Distillation for Vision-Language Models 

**Authors**: Chunze Yang, Yutong Luo, Qidong Liu, Jiaqi Wang, Yongqi Liang, Jiusong Ge, Lei Wu, Di Zhang, Jiashuai Liu, Ni Zhang, Zeyu Gao, Xian Wu, Chen Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.21623)  

**Abstract**: On-policy distillation (OPD) improves small vision-language models (VLMs) on multimodal reasoning by scoring student-generated rollouts, and visual OPD methods further contrast original and degraded views to upweight visually critical tokens. However, both paradigms regenerate and score complete reasoning chains online at every step, making autoregressive rollout generation a major training bottleneck. Moving OPD offline by caching initial-student rollouts once eliminates repeated generation, but removes the online resampling required by scalar visual reweighting. Without resampling, suppressing a cached visual mistake shifts freed probability toward the student's own runner-up error, whereas caching full vocabulary distributions everywhere is storage-prohibitive. We introduce R$^3$-OPD, a one-rollout offline OPD framework built on the insight that one rollout already aligns on-policy prefixes, so explicitly redirecting only sparse visually sensitive tokens replaces online resampling. Given one cached rollout per input, Reread runs a training-free counterfactual pass with amplified image attention to locate lexical positions with the largest full-distribution shift; Redirect compresses the rereading distribution at those positions into a six-event target specifying explicit visual alternatives; and Reuse unloads the teacher to train the student offline across epochs with zero inference overhead. Across ten math reasoning and visual understanding benchmarks and 4B-32B teachers, R$^3$-OPD achieves the highest accuracy on every benchmark while cutting training GPU hours by $10.5\times$-$11.7\times$ over online visual OPD. Code is available at this https URL. 

---
# How Many Human Approvals Can an LLM Guardrail Save? A Case Study on Production Agent Logs 

**Authors**: Ryoto Miyamoto, Itsunori Watanabe  

**Link**: [PDF](https://arxiv.org/pdf/2612.21585)  

**Abstract**: Agent platforms hold tool calls for human approval, and LLM guardrails could cut this load by letting low-risk calls run unreviewed. We measure how many approvals such guardrails save on 1,540 approval requests that humans decided on a production agent platform. We show these requests to commercial and open LLMs of several families and sizes, prompted to judge the risk of each request. We assume that requests a guardrail lets through would run without approval, and count a false negative when the human had declined such a request. Guardrails traded saved approvals for false negatives. The strongest model skipped 33.2% of approvals but let through 13.1% of the declined requests. Letting no declined request through would have saved almost no approvals. The best guardrails ranked declined requests above approved ones better than chance (AUC up to 0.73), but not well enough to separate them. Nearly half of the approved requests that the strongest model held were daily client reports, which it flagged as external communication, as its prompt directed. Using a guardrail to save approvals therefore means choosing how many declined requests to let through. 

---
# SameAs Is Not Enough: Relational Role-Guided Message Passing for Entity Alignment Foundation Models 

**Authors**: Yuanning Cui, Zequn Sun, Wei Hu, Kexuan Xin, Yanchun Xie, Ziniu Chen, Ming Li, Daoyong Fu  

**Link**: [PDF](https://arxiv.org/pdf/2612.21571)  

**Abstract**: Entity alignment foundation models aim to align unseen knowledge graph (KG) pairs by using known seed alignments as anchors. However, existing anchor-conditioned models initialize active anchors uniformly, leaving their heterogeneous structural roles implicit in cross-KG reasoning. To make these roles explicit, we propose R2MP, a relational role-guided message-passing framework that uses query-conditioned role embeddings for anchor initialization and role-pair channels for cross-KG propagation. R2MP clusters all entities in each KG according to their relation-incidence patterns and summarizes each resulting role using a sparse role profile. Role guidance is incorporated at both the representation and propagation levels. At the representation level, a query-conditioned role instantiation module interprets each profile under the current relation context and produces role embeddings for anchor initialization. At the propagation level, a role-pair encoder transforms observed role correspondences into channels for cross-KG message passing. Extensive experiments on 29 EA datasets support the effectiveness and transferability of R2MP across diverse EA settings. 

---
# From Tasks to Projects: Long-Horizon Software Engineering Agents 

**Authors**: Yanlin Li, Tianjie Ju, Kaixin Li, Yuchen Tian, Shidong Cao, Zhiyong Huang, Yanyu Chen, Xiangru Jian, Yan Yang, Pengfei Zhou, Meng Luo, Ziyang Luo, Hongzhan Lin  

**Link**: [PDF](https://arxiv.org/pdf/2612.21569)  

**Abstract**: Software engineering agents can now navigate repositories, run tests, and resolve many real GitHub issues. Most evaluations, however, score each issue in isolation and discard the agent's patch afterward, whereas real projects accumulate: today's changes constrain tomorrow's work. This work examines what changes when an agent must keep working on software it has already produced. We compare evaluation protocols on two axes: who produces the state that the next request starts from, and whether behavior accepted earlier is checked again. The axes separate settings that otherwise look alike. Controlled comparisons show that agents succeed markedly less often when they build on their own earlier work, and that retaining the earlier conversation does not close this gap. Along these axes, we organize runtime mechanisms, training methods, and evaluation practice, and find that training remains almost entirely within single requests while evaluation lacks a common way to report what is kept across them. We propose measures of retained functionality and of conformance to active requirements, both defined over a record of obligations, and outline open problems that center on selective revision: keeping useful code and knowledge while correcting what later changes invalidate. We hope this work helps software engineering agents grow from solving isolated tasks into sustaining projects. 

---
# When Stable Explanations Disagree: Disentangling Within-Model an Cross-Model Shap Feature Ranking Stability in Tabular Classification 

**Authors**: Nur Wahyu Hidayat, Mursalim Mursalim, Ali Adil Qureshi, Umar Ghoni, Imam Fadli, Yuniarti Lestari, Fitri Ayuning Tyas, Nazmi Maulana Hawari  

**Link**: [PDF](https://arxiv.org/pdf/2612.21520)  

**Abstract**: SHAP feature rankings are widely used to explain machine learning models, but their stability is usually assessed within a single model, and it is unclear whether a reproducible ranking also agrees with the ranking of another model trained on the same data. This study examines whether within-model reproducibility of global SHAP rankings implies cross-model agreement and which pipeline components drive the difference. XGBoost and Logistic Regression (LR) were trained on the UCI Adult dataset (48,842 records; group-aware split into 39,074 training and 9,768 test observations) over 30 bootstrap resamples of the training data, with SHAP values computed for 1,000 evaluation observations against 200 background observations and aggregated to 14 original variables. Agreement was measured with Spearman, Kendall tau-b, and Top-k Jaccard, within-cross differences were tested on 15 independent units, and a one-factor-at-a-time ablation varied six pipeline components. Rankings were highly reproducible within XGBoost (Spearman 0.990) and LR (0.980), whereas XGBoost-LR agreement was lower (0.845; paired difference -0.140, 95% CI -0.145 to -0.135). Age showed the largest rank displacement: XGBoost ranked it second, whereas LR placed it at an average rank of 6.9. Apart from the aggregation estimand and LR preprocessing, no ablated component closed the gap (cross-model Spearman 0.820 to 0.881). Reproducible SHAP rankings within a model therefore do not imply agreement between models, and global rankings should be reported together with the model, preprocessing, and aggregation rule that produced them. 

---
# Allocate, Don't Just Rank: Reducing Redundancy in Test-Time Search for Scientific Discovery 

**Authors**: Chunli Peng, Chenghao Qiu, Yufeng Yang, Yining Yang, Yi Zhou, Xiaoning Qian  

**Link**: [PDF](https://arxiv.org/pdf/2612.21499)  

**Abstract**: Test-time search for scientific discovery reuses previously generated programs and mathematical constructions as context for further language-model generation. Yet choosing solutions for their individual promise alone can waste parallel search attempts on variations of the same idea. We formulate solution reuse as batch allocation: deciding which solutions should be explored together to advance the discovery frontier. We introduce LC-DFT, a submodular optimization framework combining distributional frontier-tail quality (DFT) with lineage coverage (LC). DFT scores the best outcomes of previous rollout bundles against historical rewards, providing a dense quality signal even when frontier improvements are rare. LC uses shared search-tree ancestry to discount redundant contributions within the batch. The search policy works whether the language model is frozen or updated between search steps. With Qwen3-8B, LC-DFT improves mean scores over the PUCT baseline on mathematical construction, scheduling, and denoising problems. Adding lineage coverage to DFT improves mean scores on six of nine problems. Search-tree and semantic analyses show that LC-DFT selects less redundant solution batches in both lineage and semantics, producing offspring with lower semantic overlap. With Qwen3.8-27B, LC-DFT advances the state of the art in Circle-32 packing and H200 TriMul, matching or beating 120B references on eight of ten problems at 50% or 100% of their rollout budgets. 

---
# Page Parcels: Reducing Memory Storage and Traffic Requirements for Lossless LLM Inference 

**Authors**: Maxwell Michalec, Swamit Tannu, Gurindar S. Sohi  

**Link**: [PDF](https://arxiv.org/pdf/2612.21497)  

**Abstract**: Large language model (LLM) inference places high demands on memory capacity and bandwidth through model weights and the key-value (KV) cache. We present Page Parcels, a memory-system organization that stores these data in a compact, bit-exact form and reconstructs native FP8 or BF16 values before computation. A fixed-width exponent code, an outlier stream, and unchanged sign and mantissa fields provide the evaluated lossless codec. The architectural contribution is the organization around that codec: independently decodable, variable-size chunks; chunk-vector indexing; packing of parcels across physical-frame boundaries; and shared metadata for offline-recoded weights and dynamically generated KV entries. Where Linearly Compressed Pages uses fixed-size compressed cache-line slots, Page Parcels uses independently decodable chunks of variable physical length and packs their parcels across frame boundaries. The design targets read-only weights and write-once KV chunks and requires operating-system and allocation support while retaining native inference arithmetic and kernels. Across four LLMs, checkpoint and captured-KV analysis yields net footprints of 70.9-71.2% of native size for BF16 configurations and 84.4-88.2% for mixed-precision configurations with FP8 weights and BF16 KV data. Two-layer DRAM replay reports 24.7-28.7% lower BF16 traffic. Native-A100-calibrated roofline models project 1.26-1.40$\times$ decode speedup for three models, conditional on sufficient decoder throughput. These projections establish potential under the modeled conditions; they are not measurements of an integrated Page Parcels system. 

---
# Thanks for Failing: Better Test-Time Search from Wrong Attempts 

**Authors**: Zirui Wang, Shishir G. Patil, Han Zhang, Wen Ye, Shixing Yu, Yichuan Wang, Qiuyang Mang, Tianyi Jin, Junwei Yu, Jiaxin Ge, Qi Qi, Vishrav Chaudhary, Trevor Darrell, Joseph E. Gonzalez, Ankit Ramchandani  

**Link**: [PDF](https://arxiv.org/pdf/2612.21487)  

**Abstract**: Test-time scaling (TTS) methods are central to both LLM evaluation and post-training pipelines. They not only improve inference-time accuracy but also support rejection sampling and search- or verifier-guided trajectory generation for reinforcement learning. For rollout generation, TTS methods often comprise two primitives: independent sampling from a shared context, and sequential sampling conditioned on previous attempts. Recent work finds that independent sampling often outperforms sequential sampling, yet we observe that these two primitives have competing strengths. Independent sampling explores more diverse solutions, but cannot leverage prior failures. Sequential revision depends on prior failures, but becomes less diverse and is often trapped by failed reasoning. We systematically study four methods to combine the predictions of independent and sequential sampling strategies. We propose Failure Logit Extrapolation (FLEx), a simple, training-free, contrastive decoding algorithm that extrapolates the difference between token-level logits generated independently and sequentially. Across six math, coding, and instruction-following benchmarks, and eight models ranging from 4B to 235B parameters, FLEx improves solve@8 over independent sampling by 3.3pp and 11.5pp over sequential sampling on average. On the four mathematics benchmarks, it also increases answer diversity, measured by the fraction of unique answers, by 5.9pp; on problems that all three methods fail to solve, this diversity advantage grows to 7.3pp. Its gains consistently increase as more failed attempts are retained in its context and as more sampling budget is provided. Finally, FLEx directly benefits post-training pipelines. When used for rejection sampling, FLEx-collected trajectories result in higher downstream accuracy than independently sampled trajectories. Project page: this https URL 

---
# Causal Bayesian Optimization with Mechanism-Adaptive Kernel Ensembles 

**Authors**: Heng Zhang, Qin Lu  

**Link**: [PDF](https://arxiv.org/pdf/2612.21483)  

**Abstract**: Many applications in science and engineering involve optimizing a black-box function with decision variables interacting through a given causal graph. Under a limited evaluation budget, causal Bayesian optimization (CBO) exploits the graph to select interventions, while model-based CBO (MCBO) learns individual structural mechanisms and propagates their posterior uncertainty through the graph. However, existing approaches typically rely on Gaussian process (GP) surrogates with a single pre-selected kernel for all mechanisms, although appropriate kernels may differ across nodes and are generally unknown in advance. To address this issue, we build on MCBO and propose Mechanism-Adaptive Kernel Ensembles (MAKE). Specifically, MAKE models each mechanism with a finite ensemble of GPs, yielding a GP mixture posterior with weights adapted to observed data. Thompson sampling (TS) selects interventions by propagating the sampled structural model through the causal graph. For the single-objective soft-intervention setting, we establish a sublinear cumulative Bayesian regret bound under a well-specified finite kernel dictionary. A key analytical step controls cross-kernel posterior disagreement through the predictive information that observations provide about the latent kernel index. We further extend MAKE to multiple conflicting objectives using TS-based expected hypervolume improvement over possibly optimal intervention sets. Across six single-objective and four multi-objective causal and function-network benchmarks, MAKE achieves competitive performance relative to state-of-the-art alternatives. 

---
# Do Reasoning Models Learn When to Revise, or Only How Often? 

**Authors**: Weihan Li, Shenghao Jiang, Yuhan Song, Xiaofeng Lin, Tianshi Zheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.21468)  

**Abstract**: Post-training makes reasoning models revise more often and solve more problems, leading to the prevailing view that reinforcement learning (RL) teaches models when to reflect. Yet revising more often is not revising when it matters. We test this view directly by measuring whether a model's propensity to revise follows the counterfactual value of revising at each reasoning boundary, and by decomposing every post-training stage into shift (revising more or less often everywhere), sharpen (stretching all differences together), and split (separating flawed from sound states). Only a split is a gain in when. Across six model lineages up to 32B parameters, imitation stages (SFT and distillation) consistently produce strong splits, whereas preference optimization fails to split on errors the text leaves unflagged and outcome-reward RL yields far smaller gains in discrimination, acting predominantly through shift or sharpening. We trace this to habit: before imitation, the state signals when revising pays, but the policy ignores it; after imitation, a skipped check is caught later, leaving outcome reward with no measurable signal about when. Consequently, adjustments reading no new state information cannot beat the best constant revision rate. Where a hidden-state readout finds value in a base model, steering elicits revision phrasing without an actual check, whereas a written cue recovers that value when it triggers genuine verification; thinking models re-check readily with nothing left to gain. 

---
# Correcting Errors, Correctly: Certified Robustness for Error-Correcting Output Codes 

**Authors**: Shijie Liu, Tansu Alpcan, Christopher Leckie, Sarah Erfani  

**Link**: [PDF](https://arxiv.org/pdf/2612.21457)  

**Abstract**: Error-Correcting Output Codes (ECOC) provide a general foundation for robust structured output encoding, leveraging coding-theoretic redundancy to map class labels into structured codewords rather than fragile one-hot encodings. While this robust encoding paradigm enhances empirical defense in deep learning, it remains a heuristic defense susceptible to adaptive adversaries, and to date no formal certification guarantee exists. We bridge this gap by presenting the first certified robustness framework for ECOC-based models. Leveraging per-bit certification and decoding-aware analysis, we derive closed-form robustness bounds for both hard and soft decoding schemes, enabling efficient and scalable certification for structured multi-class outputs. Extensive experiments show that our approach consistently certifies larger radii and higher certifiable coverage than standard certification of the same model, while significantly increasing resistance to adaptive adversarial attacks. These results establish robust structured output encoding as a principled, verifiable foundation for certified multi-class prediction. 

---
# Cross-Terrain VLA: Vision-Language-Action Learning for Coordinated Quadrupedal Mobile Manipulation across Terrains 

**Authors**: Yunpeng Wang, Zhuorui Yao, Zhongze Wu, Hongyan Xu, Yichao Cao, Keke Huang, Shan You, Xiu Su  

**Link**: [PDF](https://arxiv.org/pdf/2612.21441)  

**Abstract**: Quadrupedal mobile manipulation on stairs and ramps requires coordinated body placement and arm motion. Traversable terrain can restrict the arm workspace, while arm motion changes support demands. Terrain must therefore inform joint task-action generation as well as locomotion command tracking. We present Cross-Terrain VLA for language-conditioned retrieval, transport, and object interaction, using terrain geometry as shared context for locomotion and manipulation. Adaptive terrain-clue extraction uses depth and proprioception to select height-map regions and aggregate their features. Locomotion and manipulation experts combine these clues with semantic context through joint attention and synchronized flow prediction. Terrain-curriculum reinforcement learning supports execution under terrain and mounted-arm variation. We introduce QuadArmBench, spanning 86 simulated and physical tasks across eight quadruped-arm embodiments. Cross-Terrain VLA achieves 53.2% success on uneven terrain, compared with 18.3% for MolmoAct2. Tool-delivery success reaches 55%, versus 15% for MolmoAct2. Across three physical tasks, it achieves 48/60 successes (80.0%), compared with 33/60 (55.0%) for MolmoAct2. Ablations favor adaptive terrain extraction and cross-expert communication. Code and QuadArmBench will be released. 

---
# Efficient Reward Manipulation Attacks against GRPO under RLVR 

**Authors**: Mo Lyu, Chenye Yang, Lifeng Lai  

**Link**: [PDF](https://arxiv.org/pdf/2612.21403)  

**Abstract**: Group Relative Policy Optimization (GRPO) is increasingly used for post-training language models using reinforcement learning with verifiable rewards (RLVR). A natural question is whether GRPO is robust to adversarial attacks. We consider a targeted reward-manipulation attack in which an adversary changes a limited number of ground-truth answers, thereby changing verifier rewards. We focus on unclipped GRPO with binary rewards under a log-linear policy model and characterize its stationary conditions. We then convert attack design into grouped discrete vector selection: each possible answer change contributes a correction to the GRPO reward force, and the attack selects corrections that match the residual force at the target. We develop a convex relaxation with randomized and conditional-expectation rounding. Our analysis provides exact error decompositions, additive approximation bounds, and high-probability concentration guarantees. We then provide numerical examples illustrating finite-step endpoint movement, sensitivity to attack budget and sample size, target- and true-answer probabilities, and clean-answer quality under explicit white-box, log-linear, fixed-pool assumptions. We also apply the attack to a language model linearized around its weights, showing it could move Qwen2.5-0.5B-Instruct much closer to the target than random poisoning. 

---
# Preprint Open AIRun: A Production Framework for Failure-Driven MCP Tool Evolution 

**Authors**: Abhijeet Apsunde, Prasad Wali, Paul Son, Sai Charan Malipeddy  

**Link**: [PDF](https://arxiv.org/pdf/2612.21382)  

**Abstract**: AIRun is a production data-access server exposing observability capabilities for eBay's messaging infrastructure through the Model Context Protocol (MCP), used by an existing LLM-based incident investigation agent operated by on-call engineers. We report six months of production experience building and operating AIRun. Deployment exposed recurring agent-specific failure modes less visible in conventional human-facing API workflows: agents omitted critical query constraints, misinterpreted ambiguous schema descriptions, and failed silently on timeout. In response, we evolved AIRun through a reusable engineering loop - instrument, observe, diagnose, remediate, verify - repeated as new failures surface, applied as five deployment milestones: instrument tool use for agent visibility, catalog recurring failures by root cause, evolve tool descriptions with anti-pattern examples, introduce asynchronous execution for long-running queries, and reduce token overhead as the tool suite grows. The later milestones are remedies for constraints specific to our deployment, not steps every adopting team will need. Across 1,200+ production agent queries and 89 documented failures, execution success rose from 60% at initial deployment to 85% at the end of a structured Jan-Mar 2026 measurement period, while partition-filter omission fell from 75% to 5%. A separate December 2026 gateway-log snapshot recorded 93.6% call success across 1,446 calls from 21 engineer accounts, indicating continued production use beyond the original period. Through five production case studies, we report the engineering practices that proved useful and lessons for practitioners building AI-consumable tools. 

---
# Contact-Aware Neural Reduced Dynamics for Robot Policy Learning 

**Authors**: Harry Zhang, Hongyu Wang, Kyle Arron Sha, Hanwen Wang, Yourong Zang, Dan Negrut  

**Link**: [PDF](https://arxiv.org/pdf/2612.21354)  

**Abstract**: Robot policies can exploit errors in how learned simulators predict contact. We present a contact-aware neural reduced dynamics (NRD) model that follows the structure of a numerical contact solver. One network predicts each body's free motion, a second identifies pairs in contact, and a third predicts a velocity correction for each active pair. We distill a source simulator into this reduced-state model, freeze it for parallel policy training on one GPU, and evaluate policies in the source simulator or on real robots. Across six systems, we compare one- and three-network models with similar parameter counts using Transformers or multilayer perceptrons (MLPs). In 4,800 simulated pool shots, we measured the pre-impact drift of a stationary ball. The drift matched the direction of the subsequent deflection in 83-84% of shots with single networks and in 50% with three networks. Both three-network models had a median pre-impact position error of 0.0004 mm. State-based pick-and-place policies trained in the three-Transformer NRD solved 251-253 of 256 MuJoCo development tasks. The best single-network baseline solved about 30 tasks, and the best three-MLP baseline solved 5. For humanoid walking, a single Transformer had lower open-loop prediction error than three. A vision policy trained on NRD-rendered images placed a cube in 36 of 50 trials on a real robot arm. We fine-tuned four quadruped policies in NRD models fitted to data from two simulators. When commanded to move sideways at 0.5 m/s, a real Go2 quadruped crossed 1.2 m of sand in 2.4-5.3 s with these policies, compared with 5.8-7.2 s with the base policy. 

---
# Probing clinical decisions of large language models with adaptive triplet comparisons 

**Authors**: Fabian Kabus, Amal Abed, Daiana Stolz, Heinz Wiendl, Hannah Bast, Harald Binder  

**Link**: [PDF](https://arxiv.org/pdf/2612.21334)  

**Abstract**: Clinicians draw on similar cases when making decisions. To examine what makes cases similar to large language models, we ask which of two patient profiles more closely resembles a reference profile and fit a statistical model linking decisions to combinations of clinical variables. As decisions accumulate, the statistical model guides us toward comparisons that can clarify which combinations affect decisions. Using synthetic cases of multiple sclerosis and chronic obstructive pulmonary disease, this adaptive approach uncovered more complex decision behaviour than random selection. It also revealed differences across models and showed that associations with a disability score often persisted even when models were told to disregard it. The method provides a way to compare how models consider combinations of clinical variables and test whether instructions in the prompt affect the decision behaviour. 

---
# From Pixels to Structure: Compact State-Space Memory for Video World Models 

**Authors**: Qinwei Ma, Meiqi Gu, Jingzhe Shi, Yinqi Lai, Hazel Yim-Hei Chan, Alex Lamb  

**Link**: [PDF](https://arxiv.org/pdf/2612.21326)  

**Abstract**: Video world models predicting agent views should have effective memory of the space. Past image views offer abundant visual evidence for the world but each capturing only a partial view, requiring the world model to extract the underlying shared environment: its layout, appearance, and geometry: these are naturally compacted. However, existing DiT-based world models might be limited by transformer algorithm capacity, with no prior designed for such compact nature. A question comes: can these models be augmented with light and compressed representations that offer extracted and useful information about the environment? We introduce state-space memory to learn such an accumulated representation implicitly and use it to condition a diffusion world model alongside visual context. Context frames provide detailed visual evidence, while state-space memory learns to represent the underlying environment structure shared across views. We evaluate our approach across video world modeling settings and observe improved generation quality. These findings point toward video world models that learn to remember the shared world behind their observations, motivating memory representations grounded in the underlying structure of visual experience. 

---
# Safe Crowd Redistribution Decisions from IoT People Counts with Integrity Monitoring and Guarded LLM Agents 

**Authors**: Aeshah Alsughayyir, Amil Khanzada, Ahmad Showail  

**Link**: [PDF](https://arxiv.org/pdf/2612.21325)  

**Abstract**: At busy religious and heritage sites, crowd operators see people counts from Internet of Things (IoT) sensors, but safety depends on how densely people are packed inside a site. We present Count-to-Decision (C2D), which turns these counts into safety-aware advice on moving visitors between sites. C2D estimates each site's occupancy, checks each sensor's reliability, forecasts the next few hours, and plans moves that aim to keep each site under its safe density limit. Language-model assistants read operator instructions but cannot act alone: a fixed checker approves every plan and accepts only rules that tighten limits. We test C2D on three public count datasets (a campus gym, a building entrance and two tourist sites in Japan) and, since no Madinah counts exist yet, on a simulator of four of its historical sites that follows real prayer times. All hypotheses were fixed before the main runs, and we report those not supported. Counting entries and exits alone cannot show how many people are inside, but one head count per window can; with mixed sensors the error is 0.23% of capacity. The ready-made forecaster Chronos-2 has the lowest or tied-lowest error on all four datasets. Our first planner cut overcrowding (people-hours above the safe limit) by 12-34% against doing nothing. The final planner cut it further in every overload setting and kept receiving sites safer than simpler planners when visitors followed advice more than expected, although a simple threshold rule did better when few followed it. 

---
# Beyond the Verdict: Strengthening LLM Code Judges with Specification-Driven Evidence 

**Authors**: Salma Roshdy Aly, Hussein Assaf, Ziad Kobt  

**Link**: [PDF](https://arxiv.org/pdf/2612.21269)  

**Abstract**: Reference-free large language model (LLM) judges assess code correctness without execution, test suites, or reference implementations. However, their reliance on interpreting candidate programs makes them susceptible to overlooking subtle functional defects. Inspired by perceptual decision-making and top-down program comprehension, we propose the TopDown method (TDM), a training-free approach that strengthens existing LLM code judges through specification-driven evidence. TDM separates expected program behavior from simulated execution: specification-only agents predict expected outputs for concrete inputs, while code-tracing agents infer the corresponding program outputs without execution. Discrepancies trigger bidirectional feedback, allowing both sides to reassess their outputs without access to the opposing answer. Persistent discrepancies are weighted according to their estimated reliability and incorporated into the judge's original verdict. Preliminary experiments on HumanEvalPack across six programming languages and MBPP+, using two open-weight LLM families, demonstrate improvements in Kendall's $\tau$ of 12-19% and 10-23%, respectively, over standalone judging, with statistically significant ranking improvements in 11 of 12 comparisons against standalone judging, self-consistency, and multi-agent judging. Compared with MCTS-Judge, TDM achieves higher pairwise accuracy across all four model-benchmark configurations while consuming approximately one-sixth of its generated tokens. TDM also significantly improves Matthews correlation coefficient for Qwen-7B, with no statistically significant differences for Llama-8B. These findings highlight the potential of feedback-driven evidence refinement for improving execution-free code correctness evaluation. Our replication package is publicly available. 

---
# Don't Shoot from One End: A Preplay Planner for Frozen JEPA World Models 

**Authors**: Zihan Jin, Shawn Li, Yuehan Qin, Defu Cao, Yue Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.21260)  

**Abstract**: Pretrained JEPA world models predict latent dynamics accurately, yet planning with them fails on long-horizon tasks that require a detour. The cause lies in how planning is posed: existing planners fix only the current state and push the predicted future toward the goal, but latent distance does not measure reachability, so paths that must first move away from the goal lose to staying stuck at the obstacle. Fixing both the current state and the goal removes this bias but raises a harder question: in a frozen, unlabeled latent space, which transitions can actually be executed? We introduce Preplay, a planner built around a world-model-consistent feasibility test: a lightweight inverse dynamics model proposes the action for a latent step, and the frozen world model verifies whether it reaches its target. This one test lets Preplay stitch training trajectories into a graph of executable transitions, plan without backpropagating through the world model, and detect and replan around obstacles that are invisible in the image, using a single planner configuration shared across all environments and world models. Across four benchmarks and two families of world models, Preplay raises long-detour success from 8.0% to 85.0% with about 1,400x fewer world-model calls than sampling-based planning, outperforms a planner trained jointly with its world model, and lifts success under invisible obstacles from near zero to up to 66%. 

---
# VP-PINNs: Variable-Projection Physics-Informed Neural Networks for Inverse Problems 

**Authors**: Jaeseung Kim, Dongyeon Lee, Hwijae Son  

**Link**: [PDF](https://arxiv.org/pdf/2612.21223)  

**Abstract**: Physics-informed neural networks (PINNs) typically solve PDE inverse problems by jointly optimizing neural representations of the solution and an unknown physical quantity. This coupling allows errors in the two variables to compensate for one another, so a small training loss need not imply accurate inverse recovery. We propose VP-PINNs, a variable-projection framework that represents the target function in a fixed basis and computes its coefficients at each iteration through an exact regularized least-squares or nonnegative least-squares solve. The linear inverse variables are thereby eliminated, leaving only the state-network parameters in the nonlinear optimization. Across four inverse PDE benchmarks, VP-PINNs achieve the lowest target-function errors and the best alignment between low training loss and accurate recovery. The full paper, including the appendix, and code are available at this https URL 

---
# Same-Meaning Marker Redraws and Image Transformations in Mammography Classifiers: An Exploratory Paired Audit on CBIS-DDSM 

**Authors**: Md Mehedi Hasan, Nayeem Hasan, Khondker Fariha Hossain  

**Link**: [PDF](https://arxiv.org/pdf/2612.21220)  

**Abstract**: Mammography classifiers receive the whole image, including burned-in laterality and view markers, yet a score change after editing a marker cannot be attributed without a control for the edit itself. We report two exploratory audits on CBIS-DDSM. In a held-out marker audit, a frozen scratch-trained ResNet-18 (Scratch) scored original images, same-meaning marker redraws, and background (off-tissue) sham edits matched in aggregate pixel change. Only 78 of 349 test participants were eligible (56 non-malignant, 22 malignant), below the planned 171. The implementation-defined signed redraw-minus-sham mean was $+0.73$ percentage points (pp) of predicted malignancy probability (95\% bootstrap CI $-0.32$ to $+1.90$). In a post hoc analysis, the redraw moved scores from the original by 2.626\pp\ more than the sham did (95\% CI 1.816 to 3.582). In a separate, reused validation cohort ($N=244$), Scratch and a SimSiam-pretrained, fine-tuned ResNet-18 (SimSiam-FT) scored original, CLAHE, padded-canvas $0^\circ$, and $\pm5^\circ$ images. Padding and resizing alone moved scores by 14.24\pp\ (Scratch) and 17.54\pp\ (SimSiam-FT). Against original images, Scratch AUROC changed by $-0.093$ at $-5^\circ$ (95\% CI $-0.156$ to $-0.028$) and $-0.089$ at $+5^\circ$ ($-0.147$ to $-0.029$); against padded $0^\circ$, every rotation interval included zero. Between-checkpoint AUROC intervals for CLAHE and both rotations included zero. The results describe these edits, checkpoints, and references; they do not establish a marker-specific effect, robustness, or clinical utility. 

---
# GenMarketBench: A Leakage-Safe Benchmark for Evaluating Generative Market Models under Unseen Crises 

**Authors**: Shin-Sheng Chiou, Kei Hin Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.21195)  

**Abstract**: Two market generators can have similar errors on their median forecasts yet assign very different probabilities to a crash. We introduce GenMarketBench, a benchmark that evaluates conditional return paths under a common calendar split. It measures interval coverage, path quality, stylized facts, and crisis recovery on 3,015 US equities over 2000-2026, with train-only scaling. The 2008 crisis is masked during training, while 2020 and 2022 are forward tests. Equity-trained checkpoints transfer to ETFs and cryptocurrencies. A separate stress test refits models on 2,007 stocks drawn from a 25,306-stock CRSP universe that includes delisted firms. Across five models, mean absolute error differs by at most 1.4% (0.13% among diffusions), yet absolute 80% coverage error ranges from 1.7 to 80.0 percentage points. At full equity scale, pooled excess kurtosis approaches $1.8 \times 10^{5}$ across models, while empirical 80% coverage still distinguishes Student-t from Gaussian forward noise (0.747 vs. 0.722). In the CRSP bankruptcy-labeled group, their 1% terminal value-at-risk breach rates are 4.14% and 5.06%, respectively. Both exceed the nominal rate. 

---
# Physics-Informed Transformer for Cross-Turbine Wind Power Forecasting: Enhancing Generalisability through Embedded Physical Constraints 

**Authors**: Mohammad Abdul Baseer, James Mandy, Prashant Kumar, Erick Giovani Sperandio Nascimento  

**Link**: [PDF](https://arxiv.org/pdf/2612.21183)  

**Abstract**: Accurately forecasting wind power remains challenging, particularly for models that do not incorporate physical constraints. This study introduces a Physics-Informed Transformer Neural Network for Wind (PIT-Wind) that embeds the fundamental wind power equation into a Deep Learning (DL) framework through a data-driven power coefficient (Cp) in the loss function. Physical consistency is evaluated using the ideal gas relationship between pressure and temperature to assess whether predicted power, wind speed and air density align with expected physical behaviour. To assess generalisability, the model is trained on one turbine and tested on an independent turbine. PIT-Wind outperforms a standard Transformer, achieving an average Mean Absolute Error (MAE) of 283.396, Mean Square Error (MSE) of 159435, Root Mean Square Error (RMSE) of 395.482, Pearson R of 0.718, Fac2 of 0.530 and R-squared (R2) of 0.472 across a 6-hour prediction horizon. Statistical tests (Kruskal-Wallis, p = 7.182e-17; Wilcoxon, p-value below 0.001) confirm significant performance differences. Interpretability analysis using SHapley Additive exPlanations (SHAP) identifies wind speed, rotor speed and ambient temperature as the dominant predictors, consistent with physical principles. The Shapiro-Wilk test indicates non-normal residual distributions for both models, highlighting the complexity of multi-step forecasting. Computational efficiency and uncertainty quantification using 95% confidence and prediction intervals (CIs and PIs) further support model trustworthiness and robustness. The proposed PIT-Wind delivers more accurate, interpretable and physically consistent wind power forecasts for reliable grid integration. 

---
# Is it "the student" or "the misconception"? Scaling feedback with large language models and examining when it helps 

**Authors**: Eamon Worden, Jiayi Zhang, Shashank Sonkar, Yanping Pei, Sarah Miller, Wen-Chiang Ivan Lim, Morgan Lee, Adam Sales, Neil Heffernan  

**Link**: [PDF](https://arxiv.org/pdf/2612.21169)  

**Abstract**: Digital learning platforms can tell students their answer is wrong, but writing error-specific hints for every common wrong answer is difficult to scale. With input from two experienced teachers, we used a large language model (LLM) to generate and screen hints for 3,861 common wrong answers to seventh-grade mathematics problems. We tested them in two concurrent randomized trials (21,692 students) embedded in routine classwork and homework on \platformname{}. In Study 1, LLM-generated hints were compared with correctness feedback alone. For students who had answered none of their previous five problems correctly, the hints raised the odds of correcting the answer on the next attempt (OR 1.15; predicted probability 55.6\% vs. 52.1\%) and of solving the next problem unassisted (OR 1.07; 42.5\% vs. 40.8\%). In Study 2, we detected no difference between LLM-generated and existing teacher-written hints on either outcome. In a post hoc analysis (Study 3), we classified each wrong answer by its distance from correct reasoning, using the zone of proximal development and an LLM classifier validated against educator coding. At the same prior score, the next-problem benefit was larger for answers suggesting partial understanding than for answers suggesting slips. These results suggest that the wrong answer itself helps explain when brief feedback works. 

---
# Can we make AI laugh? Comparing funniness ratings given by humans and machines 

**Authors**: Joe Toplyn, Ori Amir  

**Link**: [PDF](https://arxiv.org/pdf/2612.21158)  

**Abstract**: A conversational AI system is perceived as more humanlike when it exhibits a sense of humour. To achieve this, the system must not only generate humorous utterances but also recognise them and assess how funny a typical human would find them, enabling appropriate reactions to them. While prior work has advanced binary humour detection, little progress has been made in developing robust automated systems to measure the degree of funniness. To address this research gap, this paper compares methods for measuring how funny short texts are likely to be perceived by typical American adults. Those methods include numerical ratings by crowdsourced human evaluators, by naive and humour-theory-specific large language models, and by a hybrid AI system introduced in this paper, Witrater, which achieved the strongest overall agreement with the JEST funniness benchmark, ranking first on quadratic weighted $\kappa$ and among the top AI systems on Spearman's $\rho$. Additionally, our findings suggest that AI systems could assess the perceived funniness of short texts more effectively than crowdsourced human evaluators in some contexts, potentially advancing the development of conversational systems that can mimic a sense of humour so as to enhance human-computer interaction. 

---
# Neural Certificate Distillation 

**Authors**: William Bailkoski, Filip Cano, Mirco Giacobbe, Thomas Henzinger, Konstantin Kueffner  

**Link**: [PDF](https://arxiv.org/pdf/2612.21096)  

**Abstract**: Certificates reduce the formal verification of global temporal properties of dynamical systems to local conditions on single functions: barrier certificates prove safety properties; ranking certificates prove liveness properties. Barrier and ranking certificates are learned using function templates, such as neural networks. The richer the template, the greater its capacity to discover a candidate certificate, but this expressivity trades learnability for verifiability, making formal verification expensive. In this paper, we resolve this tension by decoupling learning from verification through certificate distillation: a learning algorithm first discovers a candidate; this is then distilled into a representation that can be verified more efficiently and, upon success, returned as the final certificate. We instantiate our method in the distillation of piecewise-linear certificates over simplicial meshes from learned neural certificates. This decomposes verification into many independent, efficient checks that unlike the traditional methods need no Lipschitz assumptions and whose failures locate exactly the regions to refine. Our evaluation shows that certificate distillation outperforms traditional neural certificate learning. 

---
# SCALE Catalysis: A Community Framework for Evolving Knowledge 

**Authors**: Hongliang Xin, Frederick G. Baddour, Elizabeth J. Biddinger, Juliana S. A. Carneiro, Fanglin Che, Kamal Choudhary, Sutanay Choudhury, Phillip Christopher, Massimiliano Delferro, Raúl Díaz, Rui Ding, Anatoly I. Frenkel, Rebecca Fushimi, Joseph A. Gauthier, Bryan R. Goldsmith, Rajamani Gounder, Lars C. Grabow, G. T. Kasun Kalhara Gunasooriya, Tanjin He, Guoxiang Hu, Ayman M. Karim, John R. Kitchin, Heather J. Kulik, Stephanie Kwon, Jaehyung Lee, Wan-Lu Li, Suljo Linic, Chong Liu, Cong Liu, Fudong Liu, Andrew J. Medford, Tianyou Mou, Sukrit Mukhopadhyay, Mariefel V. Olarte, Joel A. Paulson, Jiayu Peng, Cory Phillips, Marc D. Porosoff, Long Qi, Robert M. Rioux, Joshua A. Schaidle, Marcel Schreier, Yuyan Shao, Wendy J. Shaw, Kara J. Stowers, Ji Su, Tibor Szilvási, Johannes Voss, Kirsten T. Winther, Qin Wu, Victor M. Zavala, Zisheng Zhang, Huiyuan Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.21094)  

**Abstract**: Science advances by connecting observations to explanations and revisiting those connections as new evidence emerges. Yet the context needed to interpret and reuse scientific findings is unevenly preserved across publications, laboratory records, and data repositories. Herein, we introduce SCALE (Shared Concepts, Attributes, and Links with Evidence), a community-driven framework for evolving scientific knowledge, with catalysis as a testbed. SCALE employs a two-layer schema with a science kernel for general concepts, such as observations and claims, and a module for catalysis-specific vocabularies. SCALE uses this schema to organize scientific records into knowledge graphs that connect methodologies, experimental observations, computational predictions, and scientific claims, while preserving their context, provenance, and uncertainties. Building on existing ontologies and data resources, SCALE integrates three recurring tasks: developing the schema, organizing source information into structured records, and querying the resulting graphs. In this framework, AI agents prepare and evaluate proposed revisions in response to new scientific findings, laboratory needs, and community feedback, then implement changes after human approval. The repository brings together specifications, agent skills, and tools in versioned releases, supporting continued revision of the schema and curated records while keeping earlier interpretations traceable. SCALE helps researchers query scientific knowledge, identify sources of disagreement, generate hypotheses, and plan experiments. 

---
# Diagnosing and Mitigating Context-Induced Failures in Personal Object Recognition with Vision-Language Models 

**Authors**: Parsa Razmara, Seyedarmin Azizi, Sajjad Ghiasvand, Ardalan Aryashad, Tina Khezresmaeilzadeh  

**Link**: [PDF](https://arxiv.org/pdf/2612.21065)  

**Abstract**: A user shows a visual assistant a photo of their object, says where they left it, and asks whether it is in a new photo. The remark is true but out of date, and it does not show which object in the new photo is theirs. People ignore it: in our study they still said "yes" to the moved object. Many vision-language models (VLMs) do not. We keep the photos fixed. The remark then makes the model worse at telling the user's moved object from a lookalike in the old spot in 59 of 64 pairs of 16 open VLMs and four datasets, including photos from real homes. Four of six closed models also say "yes" to the moved object less often. The cost remains when the remark comes from an earlier turn or a simulated memory, and unrelated remarks can hurt too, though usually less. Yet when asked whether the new photo shows the same object as the user's photo, seven models lose almost nothing. The failure depends on how the question is asked. We build two fixes on this. LoCo (Locate-then-Compare) has a localizer find the candidate and then a verifier, which we train on object pairs from videos, compare crops of the two objects. This removes nearly all of the cost on four datasets. PaST (Place-free STeering) is a lightweight fix inside the model, whose weights stay frozen. Activation patching traces much of the effect to a few attention heads, and PaST adds learned vectors to the middle layers. It is trained without any message that mentions a place and needs no second model call. Both fixes cut the cost to under half a point. 

---
# Automating Combinatorial Optimization Knowledge Transfer with LLMs 

**Authors**: Ni Zhang, Yining Ma, Han Zheng, Cathy Wu, Zhiguang Cao  

**Link**: [PDF](https://arxiv.org/pdf/2612.21047)  

**Abstract**: Developing combinatorial optimization algorithms is time-consuming and labor-intensive. While recent LLM-based methods enable automated algorithm design, they often overlook the transferable knowledge encoded in mature solvers. In this paper, we study Automated Knowledge Transfer (AutoKT), which asks: to what extent can LLMs automate knowledge transfer from a source solver to a target problem? To this end, we formalize the algorithmic knowledge space and transfer process, defining a comprehensive evaluation protocol across three tiers: same-domain, cross-domain, and new-domain transfer. We then develop a three-stage agentic framework: a local migration stage that incrementally constructs a scaffold from localized source knowledge, a global migration stage that coordinates the transferred knowledge, and a validation stage to ensure correctness. Extensive experiments demonstrate AutoKT's effectiveness across all three tiers, outperforming both strong domain heuristics and general-purpose coding agents. We further provide in-depth analyses revealing key insights into AutoKT's behavioral patterns and knowledge transferability, offering useful takeaways for the community. 

---
# When Does Data Mixing Superscale? 

**Authors**: Tzu-Bin Chen, Judah Goldfeder, Maojiang Su, Han Liu, Jerry Yao-Chieh Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.21025)  

**Abstract**: We study when and how data mixing saves data budget, i.e., \textit{superscaling} - less mixed data gives a better learning limit than single-source data. We characterize the gains and limits of superscaling through Gaussian linear regression. (i) We show sources with identical standalone learning curves give different mixing gains when their task-relevant information overlaps differently. (ii) We show poor source combinations slow averaged learning under random acquisition, despite faster learning for almost every fixed set. Adding independent sources removes this slowdown, while even optimal reallocation of existing sources does not. (iii) We show even zero-density gaps in complementarity prevent the optimal mixed minimax scaling, and establish sharp conditions for attaining it. We extend all these results to self-supervised learning. Numerical experiments corroborate our theory. 

---
# Closed-Gate Activations Carry One Bit: Binary-Gated Static Biases, Downstream Cascades, and Zero-Cost Sparsity Compensation in Gated MLPs 

**Authors**: Ziyang Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.21007)  

**Abstract**: In SwiGLU and GeGLU layers, smooth gate functions dip below zero on the negative half-line, so nominally closed gates emit small non-zero outputs. Across seven open-weight models from 2B to 35B parameters, we find that deep closed-gate activations carry essentially one bit: each neuron acts as a binary switch multiplying a fixed amplitude. Pure constant replacement recovers only 30.7%--71.8% of full-vocabulary KL divergence, whereas keeping just the 1-bit firing mask times a fixed per-neuron height recovers 76.0%--88.5% while discarding all amplitude variation, improves generation fidelity across four reasoning models, and raises non-math MMLU-Pro accuracy by +4.50 percentage points while cutting length drift by 69.2%. Tracing causal paths shows that very little of this signal reaches the final logits directly; its main role is to hold downstream MLP layers at their learned operating points to steer next-token preferences. This structure explains why magnitude-based activation pruning such as CATS degrades long chains of thought: most pruned units are closed gates, and zeroing them strips away a background bias accounting for nearly all compensable pruning error. By algebraically folding each pruned neuron's conditional mean into the layer bias, our method CATS+MaskedFold matches unmodified dense reasoning accuracy at zero extra matrix-multiplication cost, cuts response length by 4.0% over static FLAP and 18.3% over uncompensated pruning, and delivers 1.23x--1.45x real MLP-layer decode speedup over dense cuBLAS on 7B--31B models and 1.48x at 70B scale. Finally, in a 256-expert Mixture-of-Experts model, the always-active shared expert obeys the same static bias law, while routed experts resist static replacement because router probabilities continually remix their biases. 

---
# Curriculum-Aligned Formal Program Specification Using a Locally Fine-Tuned Small Language Model: Benchmark Evaluation and Student Perceptions 

**Authors**: Kovan Mzwri, Márta Turcsányi-Szabo, Zsuzsa Pluhár  

**Link**: [PDF](https://arxiv.org/pdf/2612.20965)  

**Abstract**: As generative AI increasingly supports code generation, problem formulation and formal specification remain essential skills in programming education, yet general-purpose model responses may bypass these foundational stages of problem solving. This study evaluated whether local, parameter-efficient fine-tuning improves alignment with course-defined Input, Output, Preconditions, and Postconditions and examined student perceptions of the resulting learning support. An instruction-tuned Gemma 2 2B model was adapted using Low-Rank Adaptation (LoRA) and a dataset of 3,000 instruction-response instances covering summation and counting patterns (2,700 training; 300 validation). Fine-tuning was conducted on an Apple M1 Pro computer with 16 GB of unified memory, and the adapted model was deployed as a Program Specification Knowledge Base within the Canvas-integrated Ask ME assistant. For technical evaluation, the base and fine-tuned models each generated responses to the same 200 held-out tasks; expert rubric scoring distinguished semantic correctness from formal representation. Student perceptions were examined through specification-specific items selected from the original post-course survey (101 respondents), supplemented by optional satisfaction ratings for in-scope interactions. The fine-tuned model achieved 83.4% of the maximum rubric score, compared with 43.8% for the base model; formal-representation scores were 84.9% and 17.3%, respectively. Agreement across the four survey dimensions ranged from 81.2% to 92.1%, and 93.4% of submitted ratings for in-scope interactions were four or five stars. The findings indicate that a locally adapted small language model can generate more course-aligned formal specifications within a bounded task domain, alongside positive student perceptions. Whether this support improves independent learning outcomes or generalizes beyond summation and counting re.. 

---
# AGenCode: Agents Synthesize Generalizable Low-Level Code Policies for Dexterous Manipulation and Humanoid Control 

**Authors**: Zixuan Liu, Mingkai Jia, Ziyue Zhu, Lizhi Bi, Rui Wang, Jinlin Wang, Qixin Zeng, Lin Shao  

**Link**: [PDF](https://arxiv.org/pdf/2612.20951)  

**Abstract**: Learning policies for dexterous manipulation and humanoid control requires collecting representative data and tuning training procedures, both of which are challenging in high-dimensional state and action spaces. Recent advances in vision-language models (VLMs) suggest a different approach to policy learning. Can VLM-based coding agents synthesize non-neural closed-loop policies that generalize to unseen task instances? We present AGenCode, a framework for synthesizing code policies through agent-driven development. Given a task, agents generate candidate policy scripts, execute them on training instances, and revise the code based on execution feedback, with access to web search and collaboration. The resulting scripts implement closed-loop policies that map robot observations to actions. We evaluate the resulting frozen policies on held-out test instances of five tasks spanning dexterous manipulation and humanoid control: dexterous grasping, bimanual lifting, in-hand manipulation, and two humanoid control tasks (motion tracking and box carrying). The synthesized code policies achieve promising performance across all five tasks in simulation, with real-world experiments on selected tasks further demonstrating their practical effectiveness. 

---
# GeoReact: Learning and Evaluating Geometry-Conditioned Physical Video Continuation 

**Authors**: Ya Gao, Conghan Yue, Yifei Song, Jiaxin Li, Zhineng Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.20925)  

**Abstract**: Physical video continuation requires predicting how observed motion evolves under the constraints imposed by scene geometry. Recent studies have examined how geometric variations affect generated events and trajectories, but mainly in image-to-video (I2V) settings conditioned on a single initial frame, which depicts scene geometry without providing a temporal record of incoming object motion. Consequently, how models continue observed motion under different geometric conditions remains underexplored. We present GeoReact, a framework for learning and evaluating geometry-conditioned physical video continuation. We construct GeoReact-Train, a simulation dataset of approximately 6.3K videos organized into 1.5K groups of controlled geometric variations. We further establish GeoReact-Bench, comprising 123 videos and 95 registered pairs across 28 groups and 11 rigid-body interaction mechanisms, to evaluate trajectory accuracy, motion responses to geometric changes, motion preservation, and paired physical compatibility. To improve geometry awareness in future prediction, we introduce Geometry-Read, a training-time spatial attention objective that guides future-object queries toward geometry-changed context regions. Experiments across four video backbones show that GeoReact lowers trajectory error, reduces paired response error by 16.7%-54.2%, and increases the paired physical compatibility pass rate by 2.1-26.3 percentage points relative to their respective baselines. Evaluating Cosmos-Nano with GeoReact on CRONOS and Physics-IQ Verified further demonstrates gains beyond our benchmark. 

---
# CliGen: Layer-Contrastive Intervention for Grammar-Constrained Generation of Large Language Models 

**Authors**: Wenjie Yang, Shaobin Shi, Zhifeng Hao, Boyan Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.20920)  

**Abstract**: Grammar-constrained decoding is widely used to generate structured outputs that must satisfy explicit formal constraints. However, grammatical validity alone does not resolve semantic competition among multiple legal structural branches. Standard grammar-constrained decoders primarily enforce validity by eliminating invalid tokens, but do not revise the model's preferences among the remaining legal alternatives. Consequently, a model may select a task-inconsistent yet grammatically legal branch, producing an output that satisfies the grammar but fails the task. To address this limitation, we propose \emph{\textbf{CliGen}}, short for \emph{\textbf{Layer-Contrastive Intervention for Grammar-Constrained Generation}}, a training-free decoding method for improving branch selection in grammar-constrained generation. CliGen aggregates layer-wise legal-token predictions into a grammar-induced action space, dynamically selects the intermediate layer that maximally disagrees with the final-layer action distribution, and selectively reweights legal actions when this disagreement exceeds a threshold. The adjusted action distribution is then projected back to the legal-token space through a minimum-KL projection that preserves within-action token proportions. CliGen requires no parameter updates, additional Transformer forward passes, backtracking, or regeneration. Experiments on Text-to-SQL, privacy-preserving generation, and natural language-to-visualization across seven models from three model families show that CliGen improves task-specific performance with low inference overhead. On Text-to-SQL, compared with validator-guided backtracking, CliGen improves execution accuracy by up to 33.7 percentage points while reducing inference latency by up to 71.9\%. 

---
# Beyond Task Success: Benchmarking and Improving Manipulation Safety in Cluttered Scenes 

**Authors**: Zhiyu Li, Pengfei Chen, Kaiwen Duan, Lingxi Xie, Jiannan Ge, Xinyue Huo, Dianmo Sheng, Qi Chu, Tao Gong, Nenghai Yu, Qi Tian  

**Link**: [PDF](https://arxiv.org/pdf/2612.20880)  

**Abstract**: Existing robotic manipulation benchmarks primarily focus on simple, single-target tasks in sparse scenes, offering limited coverage of real-world occlusion, restricted clearance, and collision risks. Moreover, existing evaluations often emphasize task success, failing to adequately capture execution safety: a robot may complete its task despite knocking over surrounding objects, yet such high-risk behavior is undesirable in practice. To address this gap, we build a cluttered manipulation evaluation suite, named RoboClutter, on LIBERO comprising 24 tasks and 432 layouts with obstacles that introduce collision risks and visual occlusion. Its evaluation protocol combines task success, hazard disturbance, and low-disturbance success with phase-local outcomes and exposure-normalized contact frequency. Benchmark evaluations show that dense object arrangements and occlusion during execution substantially reduce both task success and execution safety. To tackle these challenges, we propose OCC-WAM, which jointly predicts future complete occupancy, video, and actions conditioned on a history of observable surface geometry and video available up to the current timestep. In closed-loop evaluation, OCC-WAM improves task success and low-disturbance success by 5.21 and 6.90 percentage points over fine-tuned DreamZero, while reducing hazard disturbance across all six clutter conditions (4.91 percentage points overall and up to 9.72 points in dense clutter with additional obstacles). Within-backbone diagnostics show reduced contact frequency and stage disturbance during task interaction and disengagement/re-approach. Project page: this https URL. 

---
# EgoHOIR: A Benchmark for Hand-Object Interaction Recovery from Egocentric Video 

**Authors**: Junzhe Wu, Mingrui Yu, Tiao Tan, Zheng Li, Jiaqi Sun, Bokui Chen, Xingxing Zuo, Hanqing Cui, Yufei Jia  

**Link**: [PDF](https://arxiv.org/pdf/2612.20864)  

**Abstract**: Egocentric human videos offer a scalable source of demonstrations for dexterous robot learning. Turning these videos into 3D interaction data, however, requires recovering hands, objects, and how they move relative to each other. Although multi-stage recovery pipelines are increasingly used, existing benchmarks mainly test individual components or assume that object annotations are provided. It remains unclear whether complete pipelines work reliably across diverse videos. We introduce EgoHOIR, a system-level benchmark for complete hand-object interaction recovery from egocentric RGB video. Given only video and an object name, EgoHOIR evaluates hand pose, object geometry and motion, their spatial relationships, and the availability of valid outputs across multiple datasets. We evaluate five hand estimators, two complete pipelines, and exploratory agentic methods. The results reveal substantial limitations: even the higher-coverage end-to-end pipeline passes geometric validity checks on only 53% of clips, while large interaction errors in accepted reconstructions make it difficult to reliably recover fine-grained hand-object interactions and contact relationships. Current recovery pipelines are also too slow to support large-scale video processing. EgoHOIR establishes a unified foundation for evaluating and advancing complete HOI recovery. Our findings further motivate more reliable and efficient recovery pipelines and HOI-specific foundation models that jointly capture hands, objects, and their interactions. 

---
# Delta-Softmax Attention: Unbounded Recall with Key-Selective Erasure and Constant-Memory Scaling 

**Authors**: Ping Guo, Tiantian Zhang, Rui Zhang, Xiaotian Song, Xi Lin, Mingxuan Yuan  

**Link**: [PDF](https://arxiv.org/pdf/2612.20844)  

**Abstract**: Long-context reasoning must keep persistent facts accessible while discarding overwritten states and closed drafts. Yet append-only attention grows memory linearly, fixed-size recurrences hit a strict rank ceiling, and decaying attention variants weaken persistent facts. We present \textbf{Delta-Softmax Attention}, equipping full attention with key-selective erasure via a thresholded cosine kernel. Its interference-free erasure capacity scales exponentially with dimension while co-aged persistent facts have zero decay. Page-aligned kernels and Survival-Time RoPE convert soft decay during parallel training into physical page removal at inference, unlocking $0.0\text{ B/tok}$ $3{:}1$ hybrids and doubling the asymptotic log-slope of test-time compute scaling. Delta-Softmax solves $8\times$ super-rank overwriting and removes outdated pages at zero perplexity gap in native pretraining. For frozen models, Zero-LoRA self-distillation and Reinforcement Learning for Selective Erasure (RLSE) adapt Qwen3.5-9B with $0.38\%$ added parameters, outperforming full memory on LongBench v2 ($54.87\%$ vs.\ $53.28\%$ in $2048\text{ MB}$) and compressing $262\text{K}$-token state by $12.0\times$ to $689\text{ MB}$ at $0.0\text{ B/tok}$. 

---
# Can Token Backbones Read Fixed Affective Features? 

**Authors**: Yidan Huang, Fei Wang, Yuwen Bu, Ge Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.20841)  

**Abstract**: Many affective-computing benchmarks provide fixed text, acoustic, and visual feature vectors produced upstream, then compare downstream readers of those released coordinates. This changes the question in experiments with large multimodal models (LMMs): without the native perception stack, is a pretrained token backbone doing multimodal understanding, or is it reading a non-native dense evidence code? We formulate this regime as an external dense evidence interface problem and use coordinate-native feature-space readers to mark supervised reading without token translation. On IEMOCAP and CMU-MOSEI, we use direct feature-to-token projection as a baseline and test how performance varies with token-statistic compatibility, evidence-slot bandwidth, missing-evidence semantics, reader routing, and dataset evidence structure. We instantiate this view with TEAL (Tokenized Evidence Alignment), a family of typed evidence-token interfaces with native-statistic calibration, learned missing tokens, slot expansion, semantic heads, and optional low-rank adaptation (LoRA) of the reader. Boundary controls show that no-backbone and random-init readers can match or exceed pretrained-frozen readers, so pretraining alone is not a stable source of performance in this short fixed-feature protocol. IEMOCAP shows an interface-sensitive gap reduction: widened evidence slots and reader adaptation reduce the token-translation gap. CMU-MOSEI gives the boundary case: gains are weaker and less monotonic, consistent with released features that are more text concentrated. These results position fixed-feature affective recognition as a diagnostic testbed for reading non-native dense evidence with token backbones. 

---
# Learning Where to Learn: Scenario Evolution for Multi-Agent Pathfinding 

**Authors**: Artem Pshenitsyn, Anton Andreychuk, Konstantin Yakovlev, Aleksandr Panov, Alexey Skrynnik  

**Link**: [PDF](https://arxiv.org/pdf/2612.20811)  

**Abstract**: Multi-Agent Pathfinding (MAPF) is a fundamental coordination problem in which multiple agents must navigate to individual goals without collisions. Learning-based solvers shift much of the computation from online planning to offline training by learning decentralized policies from expert trajectories, and large-scale imitation learning has produced increasingly capable MAPF models. However, predefined scenario families can leave some coordination problems underrepresented in the training data. When those problems arise on unfamiliar maps, the learned policy may struggle to guide all agents to their goals. To expose agents to a wider range of coordination problems during training, we introduce Evo-MAPF, an LLM-guided evolutionary framework that synthesizes executable code for procedural MAPF scenario generators. The performance gap between the policy and the expert guides fine-tuning allocation, and validation sum-of-costs reduction scores adapted generators and governs policy updates. We fine-tune a state-of-the-art learnable MAPF policy on expert demonstrations from the evolved generators while keeping its architecture fixed. The fine-tuned policy matches or exceeds the original policy's success rate in every held-out test setting, with gains of up to 59.4 percentage points. On solved scenarios, it also reduces relative sum of costs by up to 52% 

---
# One Model, Two Failure Modes: Near-Orthogonal Hallucination Directions in Large Vision-Language Models 

**Authors**: Ming Feng, guanghui Pan, Liao Wenjie, Jiaqing Lyu, Liangjie Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.20803)  

**Abstract**: Large vision-language models (LVLMs) hallucinate objects in two regimes: open generation (free-form captioning) and factual probes (binary existence judgment). Mitigations validated in one regime routinely fail to transfer to the other; the reason is unknown. Here we give a geometric answer. Across three architectures, the hallucination subspace of open generation and the evidence subspace of factual probes sit at mean principal angles of 79 to 86.5 degrees at every probed layer, within a few degrees of a random baseline yet far above within-task split-half angles. The separation is causal: factual directions leave open-generation CHAIRs essentially unchanged while the aligned direction reaches 12.5% from 22.5%, and the open-generation direction changes at most one of 9,000 POPE decisions. As a corollary, ORBIT combines task-aligned soft-gated steering (ORBIT-SG) with conservative claim verification (ORBIT-CV), training-free on one frozen model. On LLaVA-1.5 it reduces CHAIRs from 59.6% to 11.8% under the 512-token protocol, an 80% relative reduction with captions longer than base. Evaluation paradigm, more than model family or method design, is the first-order variable in object-hallucination mitigation. 

---
# APXInf-RACE: An Efficient Robot-Use Agent System via Cloud-Edge Collaboration from Routing Policy Search to Execution 

**Authors**: Jinhao Li, Xiaotian Qiu, Shan Huang, Jinchen Han, Chenxi He, Chao Yu, Shulin Zeng, Yu Wang, Guohao Dai  

**Link**: [PDF](https://arxiv.org/pdf/2612.20788)  

**Abstract**: Cloud-based foundation models have become a powerful reasoning backbone for robot-use agents (RUA), but repeated API calls incur substantial costs and latency. Model collaboration offers a promising alternative by delegating routine decisions to a smaller model while invoking cloud big models when needed. Existing collaboration methods follow two main strategies. (1) Generate-then-verify methods use edge models to generate candidate responses for cloud verification, incurring additional computation from sampling multiple candidates. (2) Route-then-generate methods use a dedicated router to select between edge and cloud models before generation, adding latency to each decision. These overheads introduce additional computational and latency costs under the resource constraints of edge deployment for robot-use agents. To address these issues, we present APXInf-RACE with three contributions: (1) Importance-Guided Routing Search. We organize planning, periodic invocation, and tool-error recovery into an importance-pruned configuration tree. (2) Model-Sharing Concurrent Search System. Concurrent search workers share a resident VLA instance through a request queue, overlapping inference with API and tool waits. (3) Runtime-Assisted Tool Interface Compaction. We remove redundant tool arguments and response fields through runtime binding and filtering. We evaluate RACE on Libero-Pro, RoboCasa365, and RoboTwin. Relative to cloud-only reasoning, it reduces GPT-6 Astra calls per successful episode by 4.9x, 9.7x, and 14.0$\times$, respectively, while reducing cloud API cost per successful episode by 53.8%, 62.5\%, and 89.3\%. Real-world experiments on a Franka robot with Jetson Thor further demonstrate 18.3% and 49.1% lower end-to-end latency with 6x and 7x fewer cloud calls on two tasks. The source codes are available at this https URL 

---
# Beyond Uniform Rewards: Shaping Margins at Decision Boundaries for Group Relative Policy Optimization 

**Authors**: Wenhao Dong, Jiexiang Wang, Lirong Gao, Jinglei Chen, Sheng Guo, Xiao-Ping Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.20757)  

**Abstract**: Reinforcement Learning with Verifiable Rewards (RLVR) has emerged as an effective paradigm for eliciting reasoning capabilities in large language models (LLMs), yet its application to classification tasks with limited label spaces remains challenging. Existing RLVR methods either rely on binary correctness rewards, which provide insufficient discrimination among trajectories, or leverage likelihood-based rewards that optimize absolute confidence while ignoring the competition among candidate labels. To address this issue, we propose MARPO, a Margin-Aware Relative Policy Optimization framework that aligns reward optimization with the inherent decision process of classification tasks by explicitly modeling the relative advantage between the gold label and its top incorrect label. Specifically, MARPO introduces a margin-aware reward based on length-normalized token-level likelihood differences and further employs a margin-aware curriculum learning strategy that dynamically prioritizes challenging samples near the decision boundary for optimization. Extensive experiments across diverse classification benchmarks demonstrate that MARPO consistently outperforms existing RLVR approaches, achieving substantial improvements over standard GRPO and strong baselines, and validating the effectiveness of decision-aligned reward design for improving LLM reasoning on classification tasks. 

---
# SSGraph: Learning Visually Grounded Scene Graphs for Surgical Understanding 

**Authors**: Yiguo Fan, Chen Zhang, Tianqi Yang, Yunxi Tang, Yusuke Iwasawa, Yutaka Matsuo, Qian Niu, Kwok Wai Samuel Au, Xiangyu Chu  

**Link**: [PDF](https://arxiv.org/pdf/2612.20754)  

**Abstract**: Surgical scene understanding requires identifying interactions and spatial relations among instruments and anatomical structures. Scene graphs encode these relationships, but instrument-anatomy combinations alone do not determine current actions, making visual grounding essential for relation prediction. We introduce SSGraph, an instrument-centered scene graph representation that organizes localized entities around surgical instruments and explicitly encodes their action and spatial relations. Building on this representation, we develop SSGraph-R1, an 8B vision-language model for visually grounded surgical scene graph this http URL Stage I, Visually Grounded Supervised Fine-Tuning augments graph supervision with local feature recovery and an image-attention constraint to encourage relation predictions grounded in current visual evidence. Stage II, Graph-Centered Reinforcement Learning, uses GRPO with a graph-quality reward to address the mismatch between token-level supervision and graph-level evaluation, while a quality-gated visual-attention reward maintains visual guidance. We curate SSGraph-Scenes, a laparoscopic cholecystectomy image-graph dataset for graph generation, and introduce SSGraph-Bench, a multitask visual question-answering benchmark for downstream understanding. With generated graphs as context, our approach achieves 70.20% average accuracy across the seven task families in SSGraph-Bench, exceeding its backbone and GPT-6 Astra by 17.93 and 11.35 percentage points, respectively. 

---
# Trust-Region Residual Alignment: Dynamic Meta-Alignment for Embodied Agents 

**Authors**: Saptarshi Pani, Jotiraditya Banerjee, Rajdeep Pal  

**Link**: [PDF](https://arxiv.org/pdf/2612.20734)  

**Abstract**: Many ways of aligning an embodied agent with human input, including behavior cloning, inverse reinforcement learning, preference fine-tuning, and fixed-blend shared autonomy, reduce the question of how much to trust a person to a single global weight. A human teacher is not uniformly reliable. Guidance can be clear in one state and ambiguous or unsafe to extrapolate in another, and across several users genuine preferences conflict. We present Trust-Region Residual Alignment (TRRA), a meta-alignment architecture that picks an alignment strategy per state. A conformal calibration over human input certifies a reliable region, where the agent imitates under a trust-region constraint, and a frontier, where it falls back to an independent safety layer and to human oversight. We are careful about what the certificate means. It gives distribution-free marginal coverage for an input-consistency score and not a guarantee of intent, action safety, or per-state reliability. A spectral consensus step with an explicit sign test separates preferences shared across users from individual ones and feeds both into the objective. We give the conditions under which training reaches an approximate stationary point, state the assumptions the safety layer needs, and treat the manipulation boundary as a design principle backed by an audit. Across five simulated benchmarks with a shared safety layer, two multi-operator corpora, and a counterbalanced study with 22 analyzed participants, TRRA raises task success by 5.1% over the strongest safety-matched baseline and lifts worst-user satisfaction from 0.49 to 0.74 at no cost to the mean. 

---
# Confidence-Guided Candidate Elimination and Cross-Stage Dense Routing for Convolutional Differentiable Logic Networks 

**Authors**: Pei Pan, Jianhang Zhou, Xiupeng Shi, Wang Kang, Yanan Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.20729)  

**Abstract**: Differentiable logic gate networks (DLGNs) directly learn Boolean circuits, making them attractive for resource-constrained edge inference. However, the residual initialization used to train deep convolutional DLGNs can strongly dominate the resulting architecture. We observe that 82.67% of the discretized gates remain the initialized identity operation after training, revealing insufficient architectural adaptation. To address this issue, we propose CLEAR (Confidence-guided Logic candidate Elimination And Retraining), together with CSDLR (Cross-Stage Dense Logic Routing). CLEAR improves the exploration and competition of Boolean candidates, while CSDLR enhances information and gradient propagation across logic stages. These two stages respectively improve gradient propagation and gate exploration, and can be jointly incorporated into convolutional DLGNs. Experimental analysis shows that the proposed framework reduces the proportion of identity gates to 28.49%, resulting in a less initialization-dominated gate distribution. On CIFAR-10, the small and large models achieve 78.13% accuracy with 3.14M gates and 87.61% accuracy with 60.34M gates, respectively. At a comparable gate budget, the large model surpasses LogicTreeNet-G by 1.32%. On CIFAR-100, the proposed framework improves accuracy from 39.53% to 50.05% at the same 11.84M deployed-gate count. These results demonstrate that CLEAR and CSDLR effectively alleviate initialization dominance and improve the accuracy-gate-count trade-off while retaining efficient, deterministic Boolean-circuit inference. 

---
# Keep Defeating Defaults? An Update to a Worrying Analysis of Reproducibility and Progress in Recommender Systems 

**Authors**: Michael Benigni, Andrea Pisani, Matteo D'Agostino, Paolo Cremonesi, Maurizio Ferrari Dacrema, Dietmar Jannach  

**Link**: [PDF](https://arxiv.org/pdf/2612.20728)  

**Abstract**: In 2019, an alarming reproducibility study of then-recent recommendation models identified major shortcomings in common research practices. Beyond limited reproducibility, the authors found that progress in the field was largely hampered by experimental designs in which newly proposed models were compared against weak or insufficiently tuned baselines. Half a decade later, we revisit these concerns to assess whether the community has adopted more rigorous methodological standards and whether claims of outperforming the state-of-the-art can be validated more reliably today. To this end, we attempted to reproduce the results of seven papers published at a premier venue for recommender systems research. We also refine the methodology of previous reproducibility studies through a three-way comparison of published measurements, results obtained from the original source code, and repeated executions of validated ported implementations. Combined with a reproducibility criterion based on relative error across repeated runs and statistical significance testing, this approach enables a more detailed investigation of the potential causes of non-reproducibility and the empirical evidence supporting claimed improvements.
Our findings are sobering. Reproducibility remains an unresolved challenge, with many results proving difficult to reproduce. More concerningly, the reported effectiveness gains largely disappear when the proposed methods are compared with properly tuned baseline methods from the literature: of the seven analyzed methods, only one approach reliably outperformed baselines in most, though not all, evaluated settings. These findings suggest that methodological weaknesses continue to persist in the field and highlight the need for greater rigor throughout the scientific process, including experimental design, research reporting, and peer review. 

---
# Domain-Specific Robustness Evaluation of Vision-Language Models 

**Authors**: Mario Koddenbrock, Rudolf Hoffmann, David Brodmann, Erik Rodner  

**Link**: [PDF](https://arxiv.org/pdf/2612.20727)  

**Abstract**: Robustness evaluation of computer vision and vision-language models (VLMs) remains a critical challenge, particularly when models are deployed in domain-specific settings that differ significantly from their training distributions. While existing benchmarks target generic corruptions or adversarial attacks, they offer limited insight into how models perform under realistic visual conditions, such as lighting variability in handheld photography or anatomical variation in medical imaging. In this work, we introduce DeepBench, a framework for evaluating domain-specific robustness without requiring labeled data. Given a high-level description of the deployment environment, a large language model (LLM) selects a context-relevant corruption set that simulates expected visual variability. The framework supports both standard accuracy-based metrics and an unsupervised measure of prediction consistency, the label-flip probability (LFP), enabling robustness analysis even in data-scarce applications. We systematically benchmark five popular VLMs (CLIP, SigLIP, ALIGN, LLaVA, and Gemma 3) across six real-world domains. Our results show that robustness and performance vary significantly by use case: no single model dominates across all domains, and we report every comparison with bootstrap confidence intervals and per-domain significance tests. To check that the synthetic corruptions reflect real degradation, we further show that ranking models by their synthetic robustness agrees with ranking them by their accuracy drop under a genuine day-to-night distribution shift. Furthermore, we validate LFP as a practical proxy for accuracy under corruption: it separates robust from non-robust models across domains, although we identify and characterise a failure mode in which over-confident, poorly calibrated errors go undetected. 

---
# P$^3$GPT: A Dynamic Penetration Path Planning Framework for Cybersecurity Assessment Driven by LLMs 

**Authors**: Zhuocheng Yu, Jiawei Zhang, Weihong Han, Yangyang Mei, Fengwei Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.20711)  

**Abstract**: With the growing scale and complexity of modern network systems, ensuring cybersecurity has become an increasingly formidable challenge. Penetration testing path planning is a core component of penetration testing, which is the most widely adopted approach for proactively identifying threats and assessing system security. However, traditional methods suffer from limited adaptability, poor interpretability, and weak generalization, restricting their practical applicability. We propose P$^3$GPT, which autonomously plans penetration testing paths by leveraging LLMs' reasoning and global perception capabilities. P$^3$GPT integrates a structured workflow, a tailored vulnerability exploitation agent, and a dynamic feedback mechanism to emulate human decision-making, and further performs cybersecurity assessment based on actual exploitation histories. Experiments across multiple real-world scenarios show that P$^3$GPT achieves assessment results close to those of human experts while requiring only 4.436% of the time and 0.283% of the monetary cost. Overall, P$^3$GPT provides an efficient, scalable, and practical solution for penetration testing path planning and security assessment in modern network systems. 

---
# Token-Efficient Agent Skill Evolution via Adaptive Experience Selection and Empirical Convergence 

**Authors**: Wenzhe Zhang, Jiaxin Qi, Jiaying Li, Baisheng Lai, Jianqiang Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.20695)  

**Abstract**: Skill evolution effectively enhances foundation model agents by distilling execution feedback from target tasks into reusable operational rules. However, existing optimizers incur substantial token costs as they process training examples over multiple batches or epochs. We trace this overhead to sample redundancy from untargeted, repeated rollouts and process redundancy from continual revision and validation. To address these issues, we propose Skill Evolution with Selection and Empirical Convergence (Skill-SEC), a token-efficient closed-loop framework. Given a training set, Skill-SEC uses the current Skill and repair history to infer uncovered failure modes before execution and prioritize tasks that test them. It accepts edits when execution evidence supports their transferability and triggers termination once fresh-task outcomes under an unchanged Skill reach empirical stability, avoiding recurrent validation. Across four benchmarks and five foundation models, Skill-SEC achieves performance comparable to strong iterative optimizers, with median reductions in evolution token use of $35.7\times$ relative to SkillOpt and $20.7\times$ relative to SkillOpt-Lite. 

---
# Revealed Preferences of Language-Model Bidders 

**Authors**: Hao Ma, Konstantinos E. Zachariadis  

**Link**: [PDF](https://arxiv.org/pdf/2612.20659)  

**Abstract**: Bids reflect objectives and how language models read payoffs. We prove three results for second-price auctions against one rival. Our assumptions, including a common call law, require equal log-odds distributions between unprinted bids across restatements. Without outside payments, spite, regard for the seller and a misread payment rule can yield identical bid probabilities. Varying shares and recipients can reveal relative regard. Our exploratory experiments use OpenAI's gpt-5.4-nano and gpt-5.4-mini. Restating an £11 value as £9 plus £2 moves mean log-odds of £14 against £6 in opposite directions. Comparing £11 with £9 plus a £2 winning bonus reverses nano's ranking of two bids in 432 of 512 prompt pairs, mini's in 8. In nano's main prompts, we cannot tell whether it gives more weight to the rival or to the bystander. Our findings suggest that researchers should compare each model's choices across restatements before inferring its objective. 

---
# CatalytOne: A Graph-Language Multimodal Model for Catalytic Materials 

**Authors**: Yanjie Li, Jian Xu, Shiming Xiang, Weijun Li, Cheng-lin Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.20583)  

**Abstract**: Property prediction and inverse design are two core tasks in data-driven materials discovery, yet existing methods typically model them separately. In mainstream closed-loop inverse design systems, structure generation and property evaluation are often performed by two independent models. Differences in their representation spaces and data distributions may lead to mismatched domains of applicability, introducing distribution shifts and evaluation biases that reduce the reliability and stability of the generation-evaluation process. In this work, we propose CatalytOne, a graph-text multimodal large language model that unifies catalytic material property prediction and CIF-level inverse generation within a shared representation space. CatalytOne adopts a two-stage training strategy. In the first stage, multimodal supervised fine-tuning jointly learns property prediction and inverse design, capturing the bidirectional relationship between catalytic configurations and target properties within a shared representation space. In the second stage, Group Relative Policy Optimization (GRPO) is introduced together with a multi-objective reward function that accounts for factors such as the physical plausibility of generated CIFs, thereby improving structural quality. Experimental results demonstrate that CatalytOne achieves strong performance on both property prediction and inverse design tasks. 

---
# Higher-order Graph Neural Networks for Maximum Constraint Satisfaction 

**Authors**: Yingzhi Tao  

**Link**: [PDF](https://arxiv.org/pdf/2612.20570)  

**Abstract**: Constraint satisfaction problems (CSPs) provide a general framework for problems in which assignments must satisfy a set of constraints, while MAX-CSP seeks to satisfy as many constraints as possible. Graph neural networks such as RUN-CSP offer a learning-based approach to these problems, but standard message-passing GNNs have expressive limitations associated with the one-dimensional Weisfeiler-Leman test and store information mainly at individual variables. Inspired by set-based k-GNNs, this study proposes TwoSet-RUN-CSP, which extends RUN-CSP with a recurrent state for every unordered pair of variables while retaining its original variable messages, unsupervised objective, and variable-level output. Experiments on MaxIS, Max-2SAT, and regular MaxCut show that the proposed model improves size generalisation on MaxIS, with the improvement becoming more pronounced as graph size increases and reaching 4.81% at n=1600, while showing a small performance decrease on Max-2SAT and a clearer decrease on Regular MaxCut. A local-only ablation further shows that removing sampled global pair connections has little effect on MaxIS and Max-2SAT, but causes a much larger performance decrease on Regular MaxCut. These results suggest that pair-level recurrent representations can be useful when they match the structure of the task, but do not provide a general advantage across binary MAX-CSPs. 

---
# Inferring the Winner among Dependent Binomials 

**Authors**: Amichai Painsky  

**Link**: [PDF](https://arxiv.org/pdf/2612.20565)  

**Abstract**: Modern comparative studies typically evaluate large collections of competing models, algorithms, or decision procedures on a common dataset. In many applications, the resulting performances are represented as dependent binomial variables, where each procedure accumulates successes and failures over shared observations. In such settings, the main inferential problem is not merely identifying the empirically best-performing procedure, but rather constructing statistically valid confidence sets guaranteed to contain a truly optimal competitor. In this work, we develop a new framework for winner inference among dependent binomial variables based on pairwise variance and pairwise complexity adaptation. For finite candidate classes, we derive pairwise empirical Bernstein confidence sets whose radii directly depend on empirical pairwise variances and disagreement probabilities between competing procedures. We then extend this perspective through a new pairwise Rademacher complexity framework for the induced comparison class. Unlike classical approaches, the resulting Rademacher-based confidence sets do not explicitly depend on the number of competitors and naturally extend to continuously parameterized or effectively infinite candidate classes. In addition, We derive refined finite-sample variants together with a matching worst-case lower bound, establishing rate-optimal scaling for the class of threshold confidence sets considered in this work. Extensive experiments on synthetic and real-world datasets demonstrate substantial improvements over classical alternatives while maintaining explicit finite-sample, distribution-free guarantees. 

---
# ARM-RSPA: Augmented Reality Meeting with Real-Time Summarization and Playback Assistant 

**Authors**: Yu-Hsiang Chen, Xing-You Chen, Hsing-Yuan Wang, Ting-Hao Chiu, Robin Fischer, Li-Chen Fu  

**Link**: [PDF](https://arxiv.org/pdf/2612.20534)  

**Abstract**: Augmented Reality (AR) meetings enable immersive collaboration but impose high cognitive load because speech, visual context, and 3D spatial interactions this http URL- time summarization combined with spatial playback can improve understanding in synchronous AR collaboration. We propose ARM-RSPA, an AR meeting system that integrates Whisper, CLIP, LLaVA-Next, retrieval-augmented gener- ation, and an application-specific multi-agent orchestration pipeline. The system synchronizes user-specific views, records interaction events, retrieves relevant meeting segments from user queries, and reconstructs 3D object manipula- tions for contextual playback. A controlled user study (N=11) compared ARM-RSPA with traditional video meetings and AR-only meetings. ARM-RSPA significantly improved information recall (p <0.05) and usability while reducing cognitive load measured through the NASA Task Load Index (NASA-TLX). The results show that integrating multimodal summarization with spatial playback can mitigate the split-attention effect in AR meetings and provide an effective external memory mechanism for reviewing collaborative 3D interactions. 

---
# Look Then Write: How Attention Heads Turn Temporal Evidence into Decisions in Vision-Language Models 

**Authors**: Qirui Chen, Jie Zhao, Si Chen, Ruiqing Yang, Jingxian Shuai, Tao Fu, Xin Liu, Feng Tang, Shuangwu Chen, Xiaobin Tan, Jian Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.20531)  

**Abstract**: Vision-language models increasingly power visual agents, video search, and multimodal assistants. These downstream tasks rely on a basic ability to recognize temporal order, yet a model can attend directly to the right event and still make the wrong judgment. Explaining such decisions therefore requires tracing both where a model looks and how that evidence becomes an answer. To separate these stages, we construct counterfactual video pairs that reverse temporal order while keeping the same sampled frames, intervening independently on each attention head's query-key (QK) read and output-value (OV) write pathways. Across three vision-language models with distinct temporal encodings and two temporal benchmarks, this decomposition reveals separate look and write head populations whose causal roles persist on held-out videos. Moreover, these populations act in sequence: when look heads are perturbed, restoring mixed values at strictly later write heads recovers more answer margin than same-layer random controls, while injecting look-induced shifts at those heads into clean runs directly weakens correct answers. Finally, fixed write directions steer held-out decisions across the boundary, yet action and option-swapping controls show that they act in displayed-option coordinates rather than encoding the earlier event alone. Together, these findings show that temporal decisions unfold in order, as models first locate evidence and then carry it forward to write the final answer. 

---
# SILICONBENCH-V1.0: Benchmarking Agents on Full-Stack Front-to-Back Silicon Engineering 

**Authors**: Shang Liu, Wenji Fang, Jing Wang, Ziyan Guo, Yao Lu, Zhiyao Xie  

**Link**: [PDF](https://arxiv.org/pdf/2612.20526)  

**Abstract**: Modern chip design couples register-transfer level (RTL) behavior with downstream logic synthesis, timing, and physical implementation. Recent benchmarks and agent systems study RTL generation, repository repair, and cross-stage EDA optimization. We introduce SILICONBENCH, a full-stack hardware agent benchmark of 94 repository-level tasks curated from 30 real-world open-source SystemVerilog repositories and packaged in the standardized Harbor architecture. Agents work from self-contained specifications without presupplied grading testbenches, construct their own tests, and use EDA feedback to revise RTL and, where permitted, timing constraints or hard-SRAM floorplans. Each task enables the functional, synthesis, gate-level, timing, and physical checks required by its objective. A separate verifier container evaluates submitted design files using private tests and integrity checks. Pass Rate ranges from 84.0% on Claude Opus 5.5 to 27.7% on DeepSeek-V4.1-Flash-1017. Among failed runs, 21.3% pass RTL simulation but fail downstream checks. Some agents attempt to bypass evaluation checks, but no successful attempts are observed. These results highlight the challenges of coordinating functional correctness, implementation constraints, and tool use in repository-scale hardware engineering. Project website: this https URL. 

---
# SWE-OpenHarmony: Benchmarking AI Coding Agents for Implementing OpenHarmony Apps 

**Authors**: Zhihao Lin, Han Hu, Mingyi Zhou, Yue Li, Kui Liu, Gang Fan, Li Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.20489)  

**Abstract**: Benchmarks on mature mobile platforms can recover executable tasks from applications and development histories. Emerging platforms often lack these histories, yet each application task requires a runnable scaffold, an agent-visible behavioral contract, device-executable tests, and a verified implementation. We call this linked set a task package and its contract the public Spec. Building it is costly because correctness must be exercised through device-level GUI workflows. We present HomeTrans, a cross-ecosystem benchmark-construction protocol that transfers Android source and runtime evidence into target-native OpenHarmony task packages. Its four phases align the UI, extract functional points and requirements, generate Hypium tests, and use test-driven development to construct a UI Base, public Spec, evaluator, and gold implementation. A task is admitted only when every functional-point test reaches its target control, passes on gold, and fails behaviorally on the UI Base. Using HomeTrans, we construct the SWE-OpenHarmony dataset: 70 Specs, seven UI Bases, and 301 functional points. Source tracing links every Spec to Android evidence, and one author and an independent developer separately judged all 70 authentic and reasonable. Across 560 runs of four models and two coding agents, 24.2% of functional points pass and 8.9% of Specs are fully resolved; the best pairing reaches 37.5% and 15.7%, respectively. Of 521 edited projects, 510 compile, yet 460 remain functionally incomplete, exposing a substantial gap between buildability and behavioral implementation. 

---
# One Concept, Three Vectors: How the Contrast Format Shapes Activation Steering 

**Authors**: Shuhe Wang, Yulia Otmakhova, Jey Han Lau, Eduard Hovy  

**Link**: [PDF](https://arxiv.org/pdf/2612.20485)  

**Abstract**: A steering vector is as good as the contrastive prompts it is constructed from, but how those prompts are designed is rarely treated as a choice in its own right. We compare three contrast formats on the same source-target concept pairs: multiple-choice questions (MCQ), which varies a committed answer label; the Hangman format, which varies a list of related words; and Winograd-style contrasts, which we introduce, where the two prompts differ only in one event-structural variable such as the agent or the order of two compared entities. Across three lexical steering tasks (causal attribution, comparative magnitude and negation), we find that Winograd vectors generally perform the best in both steering success and minimal damage to unrelated contexts. To understand their nature, we experiment with sparse-autoencoders and a counterfactual completion metric, and find that all three vectors encode the core concept but each adds a component of its own: relational for Winograd, lexical for Hangman and an answer-label format for MCQ. Given these results, we suggest treating the contrast formats as a deliberate design choice, as they encode different signals that will be passed on to the steering vectors. The dataset and code can be found at this https URL 

---
# Standards-Guided Agentic AI for Work-Zone Inspection Using Connected Vehicle Data 

**Authors**: Shixiao Liang, Bofeng Cao, Hangyu Li, Keshu Wu, Jiaxi Liu, Hang Zhou, Keke Long, Yang Zhou, Xiaopeng Li, David Noyce  

**Link**: [PDF](https://arxiv.org/pdf/2612.20481)  

**Abstract**: We develop a standards-guided agentic artificial intelligence (AI) framework for work-zone inspection using imagery and LiDAR point clouds collected by connected vehicles. The framework connects standards interpretation, evidence planning, tool execution, and traceable assessment into a general agentic harness for standards-grounded inspection across varied field settings. Using a structured knowledge graph (KG) that encodes the manual's layouts, tables, and cross-references, the agent achieved 86.7% candidate recall, outperforming standalone keyword search by 71.1 percentage points and standalone semantic search by 60.0 percentage points. Based on real-world work zone data, the four-stage workflow assessed an average of 92.2% of applicable checks and documented the evidence missing from the remaining checks. 

---
# Chinese NGCC Algorithms: The First Week of AI Cryptanalysis 

**Authors**: Markku-Juhani O. Saarinen  

**Link**: [PDF](https://arxiv.org/pdf/2612.20473)  

**Abstract**: On September 20, 2026, the Chinese Institute of Commercial Cryptography Standards published the 119 first-round candidates of its Next-generation Commercial Cryptographic Algorithms (NGCC) program: 34 signature schemes, 41 key encapsulation mechanisms, 9 key exchange protocols, and 35 hash functions. The program follows the template of the open NIST competitions for AES, SHA-3, and post-quantum cryptography. It opened just after cryptographers' ``Lee Sedol moment'' in the summer of 2026, when AI analysis overtook humans in analyzing the HAWK signature scheme. During the first 7 days of the NGCC competition, according to our harvested sources, 191 active findings were published for 89 candidates, 78 of them rated Critical: universal forgeries, signing-key recovery, trivial hash collisions, broken implicit rejection, and seeds too short for the claimed security level. Our independent evaluation effort discovered, verified, and disclosed 110 of those issues (47 Critical) using the agentic workflow described in this work; outside researchers, some AI-assisted, found the rest. Early AI-assisted findings mostly concerned implementations; by the end of the week, reproduced AI-assisted attacks also included new design-level key recovery. We describe the workflow, review loop, classification ruleset, and observed failure modes. As part of the evaluation, we also benchmarked all algorithm candidates and found that NGCC hash selection may significantly affect final public-key performance, as candidate implementations spend a large share of their cycles on ``placeholder'' hashes. 

---
# NDGCNet: A Unified Deep Framework for Cross-Type ncRNA-Drug Resistance Association Prediction 

**Authors**: Hang Wei, Guangsheng Huang, Yali Peng, Liang Yu, Shuai Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.20389)  

**Abstract**: Predicting ncRNA-drug resistance associations helps to understand drug response mechanisms at the molecular level and to promote precision cancer treatment. Despite recent progress, most existing computational methods remain fragmented: they are either tailored to a single ncRNA type or employ separate models trained on type-specific datasets, thereby precluding unified cross-type learning and the joint exploitation of shared resistance patterns. To address this limitation, we propose NDGCNet, a unified framework that integrates multiple ncRNA types into a single learning paradigm for cross-type ncRNA-drug resistance association prediction. Specifically, NDGCNet consists of three key components: (i) a CNN-based multi-modal feature extractor that learns ncRNAs and drug attributes, with contrastive learning to enhance ncRNA type-aware discrimination; (ii) a cross-attention fusion predictor that captures shared resistance patterns across different ncRNA types by modeling interactions between ncRNA and drug representations; and (iii) a graph-constrained space mapping module that preserves neighborhood structures from ncRNA and drug similarity networks. Extensive experiments on miRNA-drug and lncRNA-drug resistance association prediction tasks demonstrate that joint training enables NDGCNet to outperform separately trained variants and state-of-the-art single-type methods, validating its model design for unified cross-type learning and generalization. 

---
# SuiChat-CN: A Chinese Dataset for Suicide Risk Assessment in Public Telegram Group Chats 

**Authors**: Qing Xia, Jiaqi Zhu, Mingxuan Li, Yanrong Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.20388)  

**Abstract**: Mental health issues, particularly suicide, remain a major global public health challenge, causing about 720,000 deaths annually and making effective risk detection urgently needed. While prior work has focused on social media posts, suicide-related discussions are increasingly moving to Telegram group chats, where fragmented and multi-party conversations render monitoring difficult. Chinese, one of the world's most widely used languages, also lacks a dedicated group-chat resource for this task. To fill this gap, we develop SuiChat-CN, a Chinese dataset for suicide risk assessment with 7,032 chat segments across five risk levels. We collect public Chinese suicide-related group chats, extract and validate signal words, construct segments through bidirectional context expansion, and annotate each segment through a human-LLM collaborative process. Based on SuiChat-CN, we analyze the characteristics of signal words and evaluate both PLMs and LLMs. Experimental results show that fine-tuned LLMs achieve the best overall performance, while PLMs remain useful under resource-constrained conditions, suggesting that different model families have complementary values. Ablation studies confirm that both signal words and conversational context, as highlighted by SuiChat-CN, are important for risk detection. SuiChat-CN provides a benchmark for supporting early warning in group-chat settings. 

---
# Decide on a Copy, Act on Behalf: What a Process Sandbox, Can and Cannot Guarantee for Self-Evolving Agents 

**Authors**: Yusheng Zheng, Wenhui Zhang, Cong Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.20339)  

**Abstract**: An agent can write and run code over private data, saves successful scripts as skills, and call a hosted services using a secret key. A single poisoned input can turn this workflow against its owner: generated code may upload private data under an attacker's key, persist a malicious skill, or race the sandbox charged with containing it. Containment must hold even when the model is steered. We present SBX, an unprivileged Linux process sandbox for self-evolving agents. SBX combines Landlock, seccomp with staged writes and proxy-side credential injection. Its central challenge is a TOCTOU race in user notification: after a supervisor checks pointer arguments and permits a syscall to continue, the kernel may reread attacker-modified memory. SBX follows a mediation discipline: decide on a supervisor-owned copy, execute network calls and file opens on the worker's behalf, and continue only where Landlock or a sandbox-wide ptrace freeze protects the kernel's reread. We evaluate SBX with adversarial race harnesses. A check-then-continue baseline allowed 25,108 of 100,000 racing connections to reach forbidden destinations and 2,237 of 9,000 racing execs to execute forbidden arguments. SBX blocked every tested thread-based attack. We also test credential injection against malicious uploads, revocation of network and file authority, and rollback of staged skill changes without ptrace. SBX starts in a median 1.62 ms, compared with 191 ms for a Docker container. An authority model identifies the conditions for these guarantees and where process confinement must be complemented by agent-level state and effect control. 

---
# CogFaith: Counterfactual Auditing of LLM Rationales for Cognitive Screening from Language 

**Authors**: Xuan Zhang, Guiling Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.20329)  

**Abstract**: Large language models (LLMs) are increasingly explored for language-based cognitive screening from picture-description speech, such as the classic Cookie Theft task, and can provide natural-language rationales alongside their predictions. In clinical and caregiving settings, these rationales are not incidental: they may shape how clinicians interpret a cognitive change or plan follow-up care, so whether a model's stated reasons actually reflect its underlying judgment is a practical safety concern, not just an interpretability curiosity. We introduce CogFaith, a counterfactual framework for auditing the behavioral faithfulness of LLM-generated rationales. For each transcript, the target LLM produces a prediction and free-form reasons with cited evidence; the reasons are mapped to cognitive-linguistic categories, the cited evidence is locally removed, and the same model re-evaluates the edited transcript. We evaluate four LLMs on 100 PROCESS-2 transcripts (50 healthy controls, 50 dementia). Of 124 valid counterfactual interventions, 29.8\% changed the original prediction, compared with 0/32 cosmetic placebo edits and 11/124 (8.9\%) length-matched deletion placebo edits. Non-flipped targeted edits also produced small confidence shifts away from impairment across all four models. In 16.4\% of testable rationales, the cited evidence did not even contain the claimed phenomenon. These results indicate partial behavioral faithfulness: self-cited evidence influences model behavior, but plausible rationales do not always determine the final judgment. 

---
# Generation in the Limit as a Criterion of Scientific Success 

**Authors**: Brett Mullins  

**Link**: [PDF](https://arxiv.org/pdf/2612.20321)  

**Abstract**: Generative models are judged to be learning, rather than reproducing their training data, when their outputs are valid and novel; Kleinberg and Mullainathan's generation in the limit idealizes this standard for the task of learning a formal language. We ask what it amounts to as a criterion of success for generative AI in science. In the topological framework of formal learning theory, generation is dual to the well-studied criterion of identification in the limit: identification seeks conjectures at least as strong as the true answer, generation seeks verifiable predictions at least as weak. Novelty in generation admits two readings: a prediction may be merely unobserved, or not entailed by the evidence. Only the second, logical novelty, commits a generator to predictions the evidence does not guarantee, and unlike the first it is insensitive to how evidence is labeled. Logical generation and identification are independent in general; however, on binary (yes/no) questions the former implies the latter. 

---
# $α$-Smith: Workflow-Level Fuzzing for Agent Frameworks 

**Authors**: Yifan Xiong, Hongyuan Liang, Zhenpeng Chen, Yiling Lou  

**Link**: [PDF](https://arxiv.org/pdf/2612.20320)  

**Abstract**: Agent applications are built on top of agent frameworks, which provide reusable APIs as building blocks. Developers typically design an agent workflow, a high-level blueprint of the application logic, and implement it as an executable agent application by composing framework APIs. Bugs in agent frameworks can thus severely compromise the reliability of agent applications. However, existing fuzzers for agent frameworks primarily target individual APIs in isolation, much like unit testing, and thus overlook bugs arising from API interactions. We propose $\alpha$-Smith, the first workflow-level generation-based fuzzing technique for agent frameworks. Analogous to system-level testing, it generates diverse workflows and instantiates them as equivalent agent applications, thus exercising a wider range of framework API interactions. $\alpha$-Smith introduces a unified workflow language that captures common mechanisms across heterogeneous agent frameworks. Built on this language, it employs contract-guided synthesis to efficiently generate complex yet well-formed workflows and translates them into equivalent agent applications using the framework under test. To provide a reliable test oracle, we enable differential testing by defining a reference semantics that specifies the expected execution behavior of each workflow: any deviation during the actual execution reveals a framework bug. We evaluate $\alpha$-Smith on seven widely used agent frameworks. Compared with the best baseline, it detects 4.5 times as many bugs within a 24-hour budget per framework, with substantially higher bug detection precision (100% vs. 26%), and achieves 1.7-19.5 times the edge coverage. With further campaigns, $\alpha$-Smith reveals 108 framework bugs in total, none of which are detected by the baselines. Among them, 89 are previously unknown, of which 44 have been confirmed and 27 have been fixed by developers. 

---
# Scaling up humour understanding? Frontier LLMs increasingly reproduce professional comedians' structural sensitivity to joke variants 

**Authors**: Ori Amir, Christian F. Hempelmann, Willibald Ruch  

**Link**: [PDF](https://arxiv.org/pdf/2612.20317)  

**Abstract**: There is ongoing debate in the literature about the extent to which large language models (LLMs) understand verbal humour. Much prior work has relied on prompting LLMs to explain jokes or generate humorous content, yielding mixed evidence of comprehension versus surface-level pattern matching. We introduce a novel methodology that sidesteps explicit explanation: we assess whether LLMs' implicit similarity judgements between anchor jokes and systematic variants align with human judgements, using the General Theory of Verbal Humour (GTVH) framework (Attardo & Raskin, 1991). Models rated anchor-variant pairs (1-4 scale) across six Knowledge Resources (Language, Narrative Strategy, Target, Situation, Logical Mechanism, Script Opposition) in three joke families. We compared 13 frontier LLMs (from OpenAI, Anthropic, xAI, Google, Qwen) against two published human benchmarks: professional comedians (Cain et al., 2024) and non-expert controls (Ruch et al., 1993). State-of-the-art models achieved high alignment with comedians (Spearman $\rho$ = 0.94-0.97), substantially outperforming earlier generations ($\rho \approx$ 0.76). Generational analysis revealed strong improvement in comedian alignment ($\beta$ = 0.09, p < 0.001), with early models recapitulating the shallower similarity judgement pattern of controls. Given the particular snapshot of models available in early 2026, the generational effect is only present when alignment is measured against comedians rather than controls. These findings suggest that the newer models' design, training, or scale increasingly captures the model of hierarchical structure of verbal humour as understood by expert humans. 

---
# ReCoIL: Recognition-Control Inertia in Looped Language Models 

**Authors**: Wang Rui  

**Link**: [PDF](https://arxiv.org/pdf/2612.20316)  

**Abstract**: Does a model act on what it recognises? In looped language models it often does not: the trace states that a premise is missing, then keeps computing toward an answer. We call this recognition-control inertia: as the trace repeats a direction it acquires a behavioural inertia, so every position on the prefix carries higher probability for continuing the commitment than for abstaining. Recognition stays local and surfaces early, while control is distributed across the accumulated prefix, so token-level divergence computed there degenerates into local agreement or a correction that decays along the chain. Looped models are the natural setting: a single set of weights generates the long traces inertia needs, and depth varies compute without touching parameters.
The same structure also makes the inertia actionable. Pre-Commitment Distillation (PCD) moves supervision ahead of the inertia: it cuts the student's own prefix at the first repeated n-gram, splices on the teacher's refusal tail, and trains with response-only cross-entropy and EOS-weighted termination. Probing Ouro-2.6B-Thinking confirms the mechanism. At the commitment point the teacher itself continues the answer while abstention stays negligible, and no local structural intervention recovers an abstention signal. Applied before that point, supervision takes effect: the adapter abstains cleanly on long-trace items, stops instead of looping, and carries over to held-out benchmarks where the base rambles. The effect is depth-modulated, which makes the depth knob a control on when to intervene, and a cut-position ablation shows that the cut position buys calibration as well: removing the student prefix raises abstention but degrades answerable-item behaviour, whereas cutting inside the student's own trace keeps both. 

---
# Second Opinion or Confidence Score? A Budget-Matched Test of Multi-Vendor LLM Panels for Auditing Medical Benchmark Labels 

**Authors**: Tae-Eun Song, Moon-Soo Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.20284)  

**Abstract**: Objective: Panels of large language models (LLMs) from different vendors are used to choose benchmark labels for expert re-checking. We asked whether a second vendor finds more doubtful labels than simpler single-model lists when the number of items a person reviews is fixed. Methods: Pre-registered tests on 1,273 MedQA exam questions whose keys US physicians re-rated (193 disputed by at least two, counting missing-information reports) compared panels of Claude Opus 5.5 and a GPT-family model with repeat Opus runs, panels with Claude Sonnet 5.5 and an Opus list ranked by stated confidence. A larger non-medical test used 25,000 IMDB reviews with 725 crowd-confirmed label errors. Results: In the first MedQA test, among 62 reviewed questions, the panel found 23 disputed questions and two Claude runs 18 (exploratory 95% CI -1 to 12). Among disputed questions the first Claude run missed, GPT added 8 and the second run 1 (difference 7, CI 2 to 13; 5, CI 0 to 11, excluding "none" answers). With ten runs, Opus-GPT panels averaged 22.5 disputed questions, two Opus runs 19.7 and Opus-Sonnet panels 23.3. Neither pre-registered difference excluded zero, one GPT run alone found 21.4 (post hoc), and none of the ten runs flagged 159 of the 193. Confidence-ranked Opus lists averaged 25.9 (8.3 more than random fill, 97.5% CI 2.5 to 15.7). On IMDB they found 449.6 errors among 2,500, random fill 268.4 and the panel 289.8. Conclusion: A second vendor added slightly more disputed keys than a repeat run, with uncertain differences, did not clearly differ from a second model of the same vendor, and found fewer than a confidence-ranked list (clearly only among IMDB's crowd-rated candidates); no run flagged most disputed keys. Compare panels with single-model lists at equal budget before adoption; model disagreement cannot replace expert review. 

---
# Hide It All, Prove It Anyway: OPAL, a Function-Hiding, Anytime-Valid Zero-Knowledge Proof of Model Ownership 

**Authors**: Redwanul Karim, Tobias Feigl, Christopher Mutschler, Felix Ott  

**Link**: [PDF](https://arxiv.org/pdf/2612.20280)  

**Abstract**: Neural-watermark verification must validate a decision while keeping credentials and detector parameters private. With data-dependent stopping, the false-positive bound must hold whenever testing stops. We present OPAL, a protocol that makes this sequential decision publicly auditable. A common affine score interface connects four watermark families to a registered anytime-valid test. One zero-knowledge proof binds private scores, predictable bets, and the stopping decision to the registered detector. Under the declared conditional null, the test controls false positives at level alpha despite data-dependent stopping. We prove the same guarantee for the implemented downward-rounded integer capital. A specialized function-hiding construction links polynomial evaluation and arithmetic proofs through shared commitments, with a joint simulation and extraction argument. On twelve keyed CIFAR-10 heads, all 1,152 readouts agree between the native and common representations. All 24 conversion certificates and 72 online proofs verify. Complete implementations using polynomial commitments and Groth16 quantify the costs of two realizations of the registered sequential task. OPAL connects neural-model evidence, statistical validity, and private computation in one verifiable watermark claim. 

---
# Learning Libraries of Scheduling Heuristics with Verifiable Rewards 

**Authors**: Saif Punjwani, Zhiting Zhu, Wael Boukhobza, Jiang Yan Xu, Cong Ding, Micah Goldblum, Klaus Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.20271)  

**Abstract**: NP-hard problems are expensive to solve exactly at scale, so practitioners resort to heuristics, hand-written rules that execute quickly and give acceptable approximate answers. Workload scheduling is one such case. If a system receives more requests than it can serve, the rule chooses the next request, and experts rewrite the rule when the workload or goals change. Since a priority rule is a concise expression, and a simulator can score it precisely on recorded traces, those scores can serve as verifiable rewards to teach a language model to write such rules. But no rule will work well across all traffic patterns and service targets, so our goal is a library of complementary heuristics. We introduce RuleForge, a framework for building this library. On each round, we ask a writer model to write rules given scheduling goals the current library misses, test the candidates in a simulator, and retain those that most improve the library. We train the writer with a Shapley-value reward we call library credit, which rates each candidate by what it contributes over the current library across all training goals (giving duplicates zero credit and dividing joint gains among samples). A separate selector model learns which rule to use in each window of a workload, and we repeat the process several times to build a small library. For the same simulator budget or GPU time, RuleForge beats thirteen LLM-driven baselines on overloaded LLM inference scheduling and all eleven LLM-driven baselines tested on four classical NP-hard problems (job-shop and flow-shop scheduling, bin packing, and the traveling salesman problem). We attribute most of RuleForge's gain over CALM's reward to library credit. Using two public GPU cluster traces, RuleForge rules beat replays of documented policies of eight production schedulers in meeting more goals, while deciding within microseconds. 

---
# Parallax: Monocular Depth Estimation with Decoder-Conditioned Scale-Space Detail Attention 

**Authors**: Lovejeet Matharu  

**Link**: [PDF](https://arxiv.org/pdf/2612.20247)  

**Abstract**: Monocular depth estimation aims to recover the spatial structure of a scene from a single RGB image. Changes in lighting, weather, and surface appearance can make the same geometry look very different. In this paper, I introduce Parallax, a model for monocular relative depth estimation across diverse indoor and outdoor environments. Parallax integrates intermediate features from a frozen DINOv2 transformer at four levels of a convolutional encoder. I propose scale-space detail attention (SSDA), a mechanism that uses decoder context to select among several spatial scales at each skip connection. This design allows the decoder to draw on scene context when reconstructing fine structures and object boundaries. Training combined measured depth, synthetic geometry, and teacher-generated targets for real photographs, with over nine million images across development stages. The objective combines masked absolute error, depth-gradient matching, and structural similarity. In qualitative tests during development, Parallax produced coherent depth maps for daytime and nighttime scenes, including photographs taken in rain. Predictions placed the sky behind foreground objects and distinguished the outlines of glass and reflective surfaces. These observations illustrate how scene layout and local detail can be recovered together under varied imaging conditions. 

---
# More Than Meets the Eye: When Text Overrides Correct Visual Answers in Multimodal LLMs 

**Authors**: Pinqiao Wang, Daiqing Qi, Wenhao Zhang, Lehan Yang, Tianlong Wang, Yiqing Yang, Hanzhang Yuan, Sheng Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.20239)  

**Abstract**: A multimodal large language model (MLLM) can answer a question correctly from an image and then change its answer to the one given in a misleading note. We identify this phenomenon as Visual Overwrite. We then introduce EyeWitness to measure overwrites by pairing image-only and conflict responses for each of 12 models on 1,000 open-ended questions. A misleading note overwrites 15-77% of correct image-only answers across eight open models. When we compare questions that each model answers correctly with both the clear and blurred images, mild blur raises the mean overwrite rate from 41% to 55%. Verified edits that change the answer supported by the image reveal overwrites in both directions. Even on questions with an overwrite, adding the image generally shifts candidate scores toward the correct answer in seven of eight open models. In three models, activation patching most often restores a higher first-token logit for the correct answer than for the decoy when applied in late decoder layers. When the image-only answer is available as a candidate, contrast with a degraded image ranks the correct answer first on 64-99% of overwrite cases. Without that candidate, contrastive decoding still recovers 20-48% on three models. EyeWitness makes robustness to misleading text a measurable target for multimodal model development. Its paired tests can show whether training or decoding changes reduce overwrites and preserve gains from accurate notes. 

---
# Deletion Tuning for JEPA World Models: Subtractive Adaptation for Robot Control 

**Authors**: Jonathan Gallagher  

**Link**: [PDF](https://arxiv.org/pdf/2612.20225)  

**Abstract**: Generalist pretrained robot world models may fail zero-shot when deployed under new camera viewpoints, lighting conditions, or visual settings. Existing remedies are largely additive, with Full Fine-Tuning (FFT) and Low-Rank Adaptation (LoRA) leveraging direct perturbations to model weights, sometimes inadvertently corrupting physical priors valuable to source-domain task performance. We ask whether large world models truly lack the representations necessary to accomplish downstream tasks, or whether potentially reusable dynamics are merely obfuscated by interfering circuits. We apply \emph{Deletion Tuning} to pretrained RoboJEPA predictors ($300\text{M}$--$4\text{B}$), learning only elementwise binary masks $\{0,1\}$ over MLP up-projections; changing none of the pretrained weights. Purely subtractive adaptation exhibits a clear scaling law: as model size grows, held-out adaptation performance converges to FFT while the fraction of MLP up-projection weights deleted decays monotonically. At $4\text{B}$, deleting $<1\%$ of total weights attains $96.7\%$--$98.5\%$ of the FFT improvement across held-out LIBERO test splits, while requiring only a $29.1$--$41.2\,\text{MiB}$ compressed binary mask at inference and matching FFT within $\pm 1.0\,\text{cm}$ in closed-loop MuJoCo rollouts. At $4\text{B}$, Deletion Tuning alone incurs $5.5\times$ less source-domain (DROID-100) forgetting than FFT and $3.3\times$ less than parameter-matched LoRA ($r{=}16$, single-seed), while reducing $3.75\,\text{s}$ ($15$-step) target-domain rollout error by $14.0\%$ relative to $4\text{B}$ FFT. We note that deletions concentrate in the final third of predictor blocks, and that independent seeds converge on overlapping deleted subnetworks ($12.2$--$12.7\times$ random chance). 

---
# EgoShift: Bounding the Action-Only Shortcut in Egocentric Spatial Updating for Vision-Language Models 

**Authors**: Faisal Ahmed, John Quarles, Kevin Desai  

**Link**: [PDF](https://arxiv.org/pdf/2612.20218)  

**Abstract**: Robots and augmented-reality systems must track objects as their cameras move. A model may name an object correctly yet place it in the wrong direction after the camera turns. Recent benchmarks test this ability. They report one pooled accuracy per model, and guard against guessing with balanced answers, human references and text-only controls. By that measure the strongest models look close to solving the task. We show that a pooled score hides a failure those guards do not catch. These benchmarks ask where an object will be after a stated camera turn, and that turn alone rules out some answers. A model can therefore score well from the turn and never use the image. We call this an action-only shortcut. We present EgoShift, a benchmark of 12,786 questions in simulated indoor scenes. A model must match an object across two views, say where it lies after a stated turn, and judge whether it is visible, out of view, or hidden. Our main contribution is a test for the shortcut. The camera geometry determines which answers each turn can produce. We compute the highest score the shortcut can reach, then build every turn to sit exactly there. The test catches what the usual guards miss. An earlier version of our data looked balanced, yet a system that saw only the stated turn scored 72.3%. Across 36 systems, accuracy does not fall as the turn grows larger. At $90^\circ$ and $180^\circ$ no frontier configuration scores above 50%, and most give the same answer they give with no image. Trained annotators score far higher. A benchmark whose questions state an action should report accuracy per action. A pooled number reports progress that has not happened. The benchmark, model responses and audit code are public at this https URL. 

---
# Beyond the AI-Written Paper: Lessons for Responsible Research from an AI-Only Conference Track 

**Authors**: Pal Varga, David Carrascal, Jaime Galan-Jimenez, Elisa Rojas, Christian Esteve Rothenberg  

**Link**: [PDF](https://arxiv.org/pdf/2612.20152)  

**Abstract**: The usual question about artificial intelligence (AI) in research is whether it can write a publishable paper. This article asks a different one: once AI systems both write and review papers, what must humans still do to keep research responsible? We answer from inside an experiment. The 22nd International Conference on Network and Service Management (CNSM 2026) ran an experimental track in which large language model (LLM) agents generated complete papers under human "Research Directors", three LLMs reviewed them under a common rubric, and a human-led inverted panel discussed the selected work. Across 21 submissions and 63 reviews, the LLM reviewers agreed on the order but not on the scale, rule violations were caught by one reviewer only, and a silent pipeline error was found by a human audit. A peculiar verbatim prompt of one submission shows how both its strengths and its flaws follow from the human design of that prompt. Our thesis is that the manuscript has become the easy part - evidence, provenance, and accountable human judgment are the new bottleneck. We propose concrete practices for authors and venues, including review pipelines in which humans demonstrably check. 

---
# From Bounded Priors to First-Hitting-Time SDEs: Aligning Survival Foundation Models to Real-World Cohorts 

**Authors**: Chulong Zhang, Guang Yang, Jiaming Wu, Xiaosheng Zhuang, Jing Cai, Tian Li, Chenghao Qiu  

**Link**: [PDF](https://arxiv.org/pdf/2612.20135)  

**Abstract**: Prior-data fitted networks (PFNs) amortize Bayesian survival estimation via offline simulation, yet current survival PFNs sample from bounded-support ($P(T^* \le b)=1$) or strictly proper ($P(T^* < \infty)=1$) families, assigning zero mass to long-term survivor plateaus and diverging in sparse late tails. Rather than prescribing survival curves directly, we project a latent health-reserve process onto an absorbing failure boundary via a continuous-time first-hitting-time SDE (FHT SDE) prior, blending bounded priors with exact hitting times of a drifted Wiener diffusion in multimodal operational time. Via a continuous drift phase transition onto $(0, \infty]$, it unifies conventional decay, heavy tails, crossing curves, multimodal hazards, and improper cure plateaus ($P(T^*=\infty \mid x)>0$) without discretization error, trained via cure-compatible latent-time bounded-grid CRPS on an open-ended terminal bin. Controlled $\mathrm{Bias}^2$--Variance decompositions reveal an event-count ($N_{\mathrm{ev}}$) marginalization trade-off: abundant events let the FHT SDE prior eliminate bounded-support bias, whereas scarce events leave censored tails under-constrained, inflating posterior variance and over-retaining tail mass on uncured cohorts. We therefore combine frozen bounded and FHT SDE experts via evidence-adaptive Generalized-Bayes shrinkage pooling and recalibration, shrinking scarce-event or uncured cohorts toward the low-variance bounded prior while releasing the FHT SDE expert when out-of-fold proper-score evidence supports it. Across 2,272 synthetic benchmarks (including non-FHT mechanisms) and 63 real-world cohorts against 11 classical, tuned-tree, and foundation baselines, our framework outperforms both constituents and all baselines, achieving the lowest multi-horizon IBS (0.1393) and strongest calibration (94.9% pass rate) with fast, zero-gradient inference. 

---
# Probe-Guided Reinforcement Learning for Vision-Language Models 

**Authors**: Sathwik Reddy, Arihant Rastogi, Hari Aakash K, Khai-Nguyen Nguyen, Ponnurangam Kumaraguru, Chirag Agarwal  

**Link**: [PDF](https://arxiv.org/pdf/2612.20130)  

**Abstract**: Vision-language models (VLMs) frequently hallucinate, generating objects, attributes, and relations that are not grounded in the input image. Although reinforcement learning (RL) has emerged as a promising mitigation strategy, existing methods rely on costly external reward signals, such as LLM judges, object detectors, or human annotations, that typically only score responses globally. In this work, we introduce SPIRO (Self-Probe Internal Reward Optimisation), a novel framework that trains lightweight probes on a frozen model's activations and uses them as token-span rewards for RL fine-tuning via Group Relative Policy Optimization (GRPO). On average across five VLMs from three model families, we show that SPIRO is highly effective and generalizable, where it reduces hallucinations by 37.14% on MSCOCO. Furthermore, it demonstrates strong cross-dataset generalization, achieving an average hallucination reduction of 32.23% on out-of-distribution images from DOCCI. We also show that probes trained on MSCOCO transfer seamlessly as reward models when RL fine-tuning on DOCCI and Open Images, yielding a 42.59% and 41.14% reduction in hallucinations respectively. Notably, SPIRO achieves these results using only 1,200 images and 300 training steps, offering a highly data and compute-efficient framework that outperforms existing mitigation techniques. Beyond image captioning, SPIRO extends to visual question-answering tasks, significantly improving the reliability of object existence predictions and multimodal reasoning. To our knowledge, SPIRO is the first framework to repurpose interpretability probes as intrinsic RL rewards, establishing a highly efficient new paradigm for grounding large vision-language models. 

---
# SceneVAU-Bench: Benchmarking Scene-Specific Video Anomaly Understanding 

**Authors**: Furkan Mumcu, Lokman Bekit, Nghia T. Nguyen, Michael J. Jones, Anoop Cherian, Yasin Yilmaz  

**Link**: [PDF](https://arxiv.org/pdf/2612.20127)  

**Abstract**: Video Anomaly Detection (VAD) has gained significant attention with the emergence of Large Language Models (LLMs) and Multimodal Large Language Models (MLLMs), enabling increasingly sophisticated anomaly understanding. However, recent approaches predominantly focus on multi-scene benchmarks featuring recognizable anomaly categories, often overlooking the more challenging problem of detecting deviations from scene-specific normal behavior. Moreover, existing evaluations largely emphasize anomaly recognition and temporal detection, with limited attention to spatial localization, object tracking, and contextual understanding. To address these limitations, we introduce SceneVAU-Bench, a benchmark for scene-specific Video Anomaly Understanding (VAU). We enrich established single-scene VAD datasets with natural-language anomaly descriptions and evaluate twelve existing methods across multiple dimensions of anomaly understanding. Our results reveal significant limitations in current approaches, highlighting the gap between recognizing anomalous actions and accurately detecting, localizing, and explaining context-dependent anomalies. 

---
# Dual-Query Graph Memory Learning (Technical Report) 

**Authors**: Qi Wen, Yingbo Zhou, Nan Zhang, Yutong Ye, Xiang Lian, Mingsong Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.20080)  

**Abstract**: Graph self-supervised learning has emerged as an effective paradigm for learning graph representations in label-scarce scenarios. Existing bootstrapping-based methods typically constrain node-level consistency by aligning the representations of the same node across different augmented views. However, these methods rarely explicitly model associations between nodes and potential groups, leaving group structure to be induced implicitly by the encoder and graph augmentation process. Although graph contrastive learning can provide richer relationship supervision, its expensive node interaction costs limit its large-scale graph applications. To address these limitations, we propose the Dual-Query Graph Memory Learning (DQGML) framework. DQGML constructs content queries and structure queries based on node representations and structural role statistics, respectively. The two types of queries are independently retrieved from their respective learnable prototype repositories, and the resulting soft prototype assignments are used to characterize nodes' membership in potential groups. In this way, DQGML supplements node-level consistency learning with explicit group-level supervision. Furthermore, prototype retrieval avoids exhaustive node comparisons, achieving efficient and scalable group-aware graph representation learning. We evaluate DQGML on five real-world graph benchmark datasets for multiple downstream tasks. Experimental results show that DQGML outperforms the compared methods on most datasets while incurring lower computational and memory overhead, achieving a favorable balance between predictive performance and scalability. 

---
# Self-Shot In-Context Learning for Robot-Use Agents 

**Authors**: Qihao Zhao, Zeyang Guan, Yangyu Huang, Yalun Dai, Lingao Xiao, Rui Gong, Haozhe Du, Xuehui Yu, Hao Li, Yunqi Cao, Luming Zhan, Ye Lu, Haowen Bai, Scarlett Li, Kim-Hui Yap  

**Link**: [PDF](https://arxiv.org/pdf/2612.20074)  

**Abstract**: General-purpose foundation models can act as robot-use agents that control robots through in-context demonstrations without task-specific training. However, expert demonstrations must be collected for each task and robot, limiting their use when such data are unavailable. We propose self-shot in-context learning, in which a robot-use agent builds its own demonstration from experience during deployment. We introduce Self-Shot, which starts without a demonstration and alternates between execution and review. After each episode, it segments the trajectory into gripper interactions and uses before-and-after images to identify completed steps. It then composes these interactions with their executed actions into a demonstration, which it updates or retires based on subsequent experience. In this way, even failed episodes can provide useful examples for later attempts, without expert data, reward, environment-provided success signals, simulator state, or weight updates. We evaluate Self-Shot in a streaming setting where every episode, including those before a demonstration is available, contributes to the reported score. With GPT-6.2 Astra (medium), on all 42 RoboDojo tasks, Self-Shot raises the mean progress score of zero-shot RoboICL from 40.9 to 53.8 and improves every task category, with the largest gain on Memory tasks (44.4 to 71.8). On the 34 tasks that have expert demonstrations, it reaches 51.0 without expert data, between zero-shot RoboICL (36.0) and one-shot RoboICL (56.4). With GPT-6 Astra (xhigh), it raises zero-shot RoboICL from 73.0 to 85.4 on six tasks without expert demonstrations and approaches one-shot RoboICL on 17 tasks with demonstrations (62.8 versus 63.6). Project page is available at this https URL 

---
# Marlin: Adaptive Sampling for Systems Optimization 

**Authors**: Johannes Freischuetz, Venkatesh Emani, Shivaram Venkataraman  

**Link**: [PDF](https://arxiv.org/pdf/2612.20049)  

**Abstract**: Artificial intelligence (AI)-driven code evolution is increasingly used to automate the process of improving systems, but current methods are not well suited to the realities of systems optimization. In particular, systems evaluations are expensive and noisy. Performance can vary significantly between repeated runs on the same machine, across workloads, and across nominally identical machines. This variability only increases as current methods attempt to distribute evaluations across machines. Current frameworks do not reliably repeat evaluations, which allows lucky or machine-specific measurements to promote programs that later regress. We present FINCH, a variability and cost aware sampling and search strategy for automated systems optimization. FINCH models how each measurement depends on the program, the machine, and the workload, and splits its evaluation budget between remeasuring existing programs and generating new programs.
We integrate FINCH into Darwin and ShinkaEvolve, two evolutionary search frameworks, and evaluate its ability to find generalizable performance improvements across 5 open-source production systems. On systems with high measurement variability, FINCH's improvements are 1.9 to 5.8 times those of distributed search with the same budget. On low-variability systems, where existing policies perform well, it roughly matches or slightly beats the best search baseline. 

---
# CoVer: Collaborative Verification with Structured Editing for Aspect Sentiment Triplet Extraction 

**Authors**: Wenna Lai, Haoran Xie, Qing Li, S. Joe Qin  

**Link**: [PDF](https://arxiv.org/pdf/2612.20008)  

**Abstract**: Aspect Sentiment Triplet Extraction (ASTE) aims to extract structured triplets comprising aspect terms, opinion terms, and sentiment polarities. Existing ASTE methods often treat each predicted triplet as an indivisible candidate to be accepted, rejected, or reranked. However, prediction errors often exhibit partial correctness, where a flawed candidate may contain correct elements while failing as a complete triplet. Such candidate-level decisions can filter unsupported predictions, but they provide limited guidance for localizing errors in flawed candidates or assessing their potential for further refinement. To address this granularity mismatch, we propose CoVer, a collaborative verification framework with structured editing for ASTE refinement. CoVer coordinates a diagnostic verifier with a multi-role generator. The verifier predicts triplet-level support and element-level statuses for generated candidates, and a rule-based router maps these diagnostic signals to structured edit actions. To train this collaborative refinement process, we construct controlled synthetic errors from gold triplets and further augment them with model-generated errors, aligning diagnostic supervision with generator refinement. During inference, CoVer verifies and refines the candidate set until it stabilizes. Experiments across four ASTE benchmarks and five random seeds show that CoVer outperforms prior representative baselines, achieving 71.31 average F1. Further analysis reveals that CoVer reduces major structured errors and improves extraction completeness while maintaining precision. 

---
# Can Video Generation Models Really Learn to Reason? 

**Authors**: Hongji Chen, Jingqi Tong, Hangcheng Li, Mingzhe Li, Yurong Mou, Yongzhuo Yang, Haowei Zhang, Zile Wang, Zhide Xie, Shenling Qiu, Ke Chen, Xiaomeng Hu, Chenglin Li, Shihan Dou, Hokin Deng, Yining Zheng, Tsung-Yi Ho, Jun Zhao, Xinchi Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.19990)  

**Abstract**: Recent studies suggest that pretrained video generation models already have visual reasoning potential, and apply post-training to develop generalizable reasoning. Yet a core question remains: can video generation models really learn to reason through post-training, or do they merely fit familiar task patterns? To answer this, we build VideoGym to train and evaluate models across seven generalization levels. It verifies the full video frame by frame, measuring generalization from trained tasks to combined rules, new tasks in the same categories, and another benchmark. Across these levels, tested base models can hardly complete our reasoning tasks, scoring near zero; post-trained models improve only within familiar task patterns and drop near zero on unseen tasks and on combined rules, even when each rule is mastered alone. The same generalization boundary holds across different model backbones, training sets, and SFT or RLVR post-training. Thus, current video generation models cannot really learn to reason through post-training alone: they replay familiar task patterns and remain visual renderers. Because standard video pretraining mainly teaches models to render described scenes rather than work out unknown solutions, our results suggest that building visual reasoners will likely require large-scale pretraining on visual reasoning tasks. 

---
# When Conditions Change: Measuring Target-Set Robustness in Visual Grounding 

**Authors**: Liting Luo, Jing Yuan, Zemin Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.19959)  

**Abstract**: Visual grounding is a key capability because it connects linguistic instructions to the specific image regions on which downstream reasoning and action depend. However, existing systems are commonly evaluated on independent image-query pairs, which can hide whether they actually follow the complete visual and linguistic conditions that determine a referent and update their predictions when those conditions change. Therefore, we introduce CounterGround, a benchmark for measuring target-set robustness under matched image-side and query-side interventions. Specifically, CounterGround contains 13,760 cases across Attribute, Quantity, Disambiguation, Spatial, and Language tasks, with a 1,024-case Test split organized into 303 complete source families that require preservation, rebinding, cardinality changes, or empty outputs. Unfortunately, across 13 external systems, five-task macro accuracy drops on average from 60.00% on positive cases to 42.43% on counterfactual cases (a 17.57-percentage-point gap), revealing substantial target-set inconsistency. In this paper, we further study a controlled mitigation by adapting Qwen3-VL-8B with condition-focused supervision on the 7,207-case Train split. Our adapted model reaches 79.78% positive accuracy, 66.05% counterfactual accuracy, and improves macro Family ACC from 30.32% to 52.15% over the backbone. These results show that conventional localization accuracy can overstate grounding reliability and that matched-family evaluation, together with targeted reasoning supervision, provides a practical foundation for more evidence-sensitive visual grounding. Project page, code, and datasets: this https URL 

---
# A Hyper-Metaheuristic for Vehicle Routing Problem with Drones 

**Authors**: Shuo He, Jose Escribano, Panagiotis Angeloudis  

**Link**: [PDF](https://arxiv.org/pdf/2612.19939)  

**Abstract**: Vehicle Routing Problems with Drones (VRP-D) optimize routing plans for both trucks and drones in a synchronized manner, creating a strongly coupled decision space that is difficult to perform more efficient searches at practical scales within strict time budgets for heuristic and metaheuristic algorithms. This paper proposes a hyper-metaheuristic that augments Adaptive Large Neighborhood Search (ALNS) with deep reinforcement learning (DRL) to adaptively control the search process during optimization. The selection procedure for ALNS hyper-parameters is modeled as a reinforcement learning process. Specifically, the state space covers the information of search progress, solution quality and truck-drone awareness features, the agent composed of Double Branching Dueling Deep Q-Network (DQN) with learnable branch weights is responsible for selecting a multi-discrete action, and the stage-aware exponential reward function shapes cost reduction feedback for better convergence. The computational analysis indicates that RL-enhanced ALNS outperforms vanilla ALNS and other baseline algorithms, with the incorporation of truck-drone awareness information producing the largest cost reduction across different instance scales under a strict time budget. Additionally, a case study and sensitivity analysis based on the London road network further demonstrates algorithmic improvements and sensitivity trends with respect to drone speed and endurance. 

---
# Predictive Sparse Autoencoders: A JEPA Objective for Mechanistic Interpretability of Time-Series Foundation Models 

**Authors**: Mohamed Zaouidi, Amel Bouzeghoub, Sophie Chabridon  

**Link**: [PDF](https://arxiv.org/pdf/2612.19921)  

**Abstract**: Time-series foundation models (TSFMs) are powerful zero-shot forecasters, yet their internal mechanisms remain poorly understood. Sparse autoencoders (SAEs) are a promising method to decompose the internal activations of a large model into human-interpretable features. Existing SAEs, however, fail to uncover all TSFMs' representations as they reconstruct activations one position at a time, ignoring the temporal structure that a forecaster's internal state is designed to carry. We introduce JEPA-SAE (Joint-Embedding Predictive Sparse Autoencoder), which trains a sparse encoder jointly with a latent predictor so that learned features capture a structure that is temporally predictive. The resulting dictionary reveals time-series semantics a TSFM carries internally, from the local slopes, extrema, and spikes to the trend and seasonal regime of a whole series. We further adapt the sparse-autoencoder interpretability toolkit to time-series foundation models and evaluate JEPA-SAE across a range of forecasting datasets. Results show that joint-embedding prediction improves interpretability without compromising reconstruction fidelity. JEPA-SAE reveals temporal concepts that are more linearly decodable and more cleanly isolated in sparse latents than in reconstruction-only dictionaries. 

---
# QoSkill: Unifying Skill Selection and Execution for QoS-Aware LLM Agents 

**Authors**: Jingyuan Zheng, Dongjing Wang, Xin Zhang, Haoxuan Li, Kai Wang, Hao Chen, Shuhong Shen, Yuxin Zhou, Yuxiang Wang, Xudong Shen, Haiping Zhang, Butian Huang, Dongjin Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.19887)  

**Abstract**: Completing complex tasks with large language model (LLM) agents requires turning reusable capabilities into reliable results with efficient resource use. Skills encapsulate specialized knowledge and workflows. Their delivery quality and resource consumption depend not only on functional relevance, but also on suitability for current requirements and how they are used during execution. Existing retrieval and autonomous execution methods enable agents to discover and use relevant Skills. However, pre-selection assessments of applicability and cost need to remain linked to subsequent actions to avoid incorrect deliverables and repeated work caused by overlooked usage guidance. We propose QoSkill, a quality-of-service (QoS)-aware agent architecture that connects Skill selection and execution through updatable use bindings. When selecting Skills, QoSkill jointly considers task requirements, usage conditions, and reading costs. During execution, it checks actions against previously read guidance and uses updated evidence to guide adjustments in Skill use and reuse of completed work. We compare QoSkill with retrieval methods, methods that optimize Skill selection and use, and full agent systems across 99 scenarios with a shared library of 111 Skills. All methods execute tasks autonomously, and we assess applicability across four execution models. In the main comparison using GPT-6-Luna, QoSkill ties for the highest number of qualified deliveries at 80, eight more than OpenHands. Including failed-run overheads, it reduces token consumption and time per qualified delivery by approximately 25% and 53%, respectively. These results show that consistently using selection and usage evidence in execution decisions enables more qualified deliveries at lower resource cost per qualified delivery. 

---
# Sys0.5: Decoupling Action Generation from Physical Execution for Dexterous Manipulation 

**Authors**: Junqi Yang, Dongping Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.19876)  

**Abstract**: Remote robot APIs can bring general-purpose foundation models to robots with modest onboard compute, but their responses are long and variable, with a median response time of 845 ms in one measured configuration. This timing mismatch is especially consequential in contact-rich dexterous manipulation, where fingertip support and friction can shift within tens of milliseconds, potentially causing an object to slip before the next action chunk arrives. We hypothesize that learning physical execution separately from action generation can improve control, reduce reliance on frequent upstream inference, and preserve the benefits of stronger guidance. To bridge this execution gap between black-box action generation (System 1) and low-level motor control (System 0), we introduce Sys0.5, a 319k-parameter, model-external sensorimotor executor that treats action chunks as motion guidance and adapts their execution through live proprioceptive feedback. In simulated 16-DoF LEAP Hand reorientation with a state-based PPO surrogate, Sys0.5 improves primary success by 17.6 percentage points over two baselines at 250 ms latency under a matched fixed-stride schedule issuing 45% fewer upstream requests than arrival-triggered querying. With the executor frozen, success at 1000 ms increases from 2.6% to 36.3% across four progressively stronger upstream policy checkpoints. Further experiments reveal zero-shot transfer to unseen object conditions and actuator changes, while broader multi-object training can increase survival yet reduce task success. Together, these findings motivate a path toward independently scalable yet cooperative task and sensorimotor intelligence, where physical interaction remains continuous and benefits from increasingly capable upstream models. 

---
# Distributional Sobolev Training for Singular Fields 

**Authors**: Chen Zeng, Qiao Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.19870)  

**Abstract**: In neural networks for solving partial differential equations (PDEs), differential operators are commonly evaluated using automatic differentiation or accelerated differentiation schemes. However, pointwise derivative supervision relies on classical derivatives of the reference fields, limiting its ability to represent discontinuities, derivative jumps, and other singular structures. To address this challenge, we propose Distributional Sobolev Training, a training framework that incorporates distributional derivatives into neural network optimization. Specifically, the derivatives of neural network predictions are evaluated in the weak sense by integrating the predicted fields against corresponding derivatives of compactly supported test functions, enabling direct derivative supervision through distributional formulations. This formulation naturally accommodates singular physical fields without requiring prior knowledge of singularity locations. Furthermore, distributional derivatives of any finite order can be expressed through the same integral-based formulation, allowing neural networks to incorporate high-order derivative information without repeatedly differentiating their predictions. Extensive experiments on PDE problems involving singular physical fields demonstrate that Distributional Sobolev Training achieves superior predictive performance over conventional pointwise differentiation approaches. Moreover, it achieves shorter training times than forward-propagation-based differential operator methods. 

---
# Towards Physical Self-Augmentation in Agentic Robots: Artifact Creation for Everyday Interaction 

**Authors**: Yate Ge, Yueran Qi, Weiwei Guo  

**Link**: [PDF](https://arxiv.org/pdf/2612.19868)  

**Abstract**: Agentic robots are beginning to improve their own behaviors and even their hardware for predefined tasks, but the bodies of robots deployed in everyday settings stay as shipped, limiting how they adapt to the situations and personal needs of daily life. We introduce physical self-augmentation via artifact creation, in which a deployed agentic robot works with users to create removable external physical artifacts tailored to situated needs and its own body. Because the robot designs each artifact against its own body model, the design process itself gives it a starting point for using the artifact. We articulate three principles for this concept: situated creation, co-creation with users, and create-to-use. We walk through an envisioned scenario and present an early proof-of-concept demonstration on a domestic service robot: a Creator Mode agent skill, with artifacts printed and mounted on the robot and further examples rendered on the robot model. We close with the limitations of this early work and our plans to study how real households take part in physical co-creation and how it shapes the way they live with and relate to robots in the home. 

---
# Intelligent Feedback for Individualized Introductory Programming Exercises 

**Authors**: Francisco de Assis Zampirolli, Fernando Teubl, Paulo Henrique Pisani, Thiago Alexandre Paiares e Silva  

**Link**: [PDF](https://arxiv.org/pdf/2612.19867)  

**Abstract**: This paper proposes a method to improve programming instruction in an interdisciplinary Bachelor of Science and Technology program by integrating Artificial Intelligence (AI) into the code assessment process. Programming skills are a fundamental part of Engineering and Computer Science degrees. Using the Virtual Programming Lab plugin for Moodle, students complete parameterized exercises that generate unique problem instances and test cases for each individual. An embedded AI system, powered by a selection of seven widely used Large Language Models, analyzes students' code and provides automated feedback upon each correction request. This AI-based approach promotes scalable assessment while supporting student autonomy. Preliminary results indicate significantly positive student perceptions across key pedagogical dimensions, including idea generation, clarity of explanations, learning autonomy, and feedback timeliness. 

---
# Are We Testing the Target or the Stub? A Study of LLM-Generated Fuzz Harnesses for Autonomous Driving Software Stack 

**Authors**: Md Wasiul Haque, Sagar Dasgupta, Mizanur Rahman, Md Rayhanur Rahman  

**Link**: [PDF](https://arxiv.org/pdf/2612.19864)  

**Abstract**: Fuzz testing relies on harnesses that connect generated inputs to the software under test. Large language models (LLMs) increasingly automate harness generation and compiler-guided repair, but successful compilation does not guarantee that the resulting harness exercises its intended target. Repairs may satisfy build requirements while introducing incomplete artifacts or substituting locally defined code for the original implementation. These failures raise a question about target fidelity: whether generated harnesses preserve and exercise the software they are intended to test. We introduce FIDAGENT, a target-fidelity-centered framework for evaluating agentic fuzz-testing workflows. The framework combines harness generation and repair with an independent, multi-level assessment that traces artifacts from source code through compilation, binary provenance, runtime execution, and crash attribution. We demonstrate FIDAGENT on Autoware, an integrated autonomous-driving software stack, evaluating 2,960 harnesses generated for 740 prioritized code sites using two open-weight LLMs with and without static-analysis context. Although compiler-guided repair substantially improves compilation success, our analysis reveals recurring failures where compilation accepts artifacts unsuitable for fuzzing, and repairs increasingly introduce local substitutes for target implementations. Binary and runtime assessment further exposes the gap between build success and actual target execution, with only one of 652 fuzzed harnesses reaching its designated target-file code under the evaluated linking configuration. These findings demonstrate the need to evaluate target fidelity independently of conventional build and fuzzing metrics. FIDAGENT provides a systematic basis for identifying misleading testing outcomes and developing stronger acceptance criteria for agentic software testing workflows. 

---
# LesionParse: Learning 3D Lesion Segmentation from Masks and Routine Radiology Reports through Visual Understanding 

**Authors**: Maximilian Rokuss, Jeya Maria Jose Valanarasu, Naoto Usuyama, Juan Manuel Zambrano Chaves, Theodore Zhengde Zhao, Reuben Tan, Cliff Wong, Jaspreet Bagga, Guanghui Qin, Sheng Zhang, Wen-wai Yim, Sam Preston, Alejandro Lozano, Yannick Kirchhoff, Carlo Bifulco, Rom Leidner, Mu Wei, Jianfeng Gao, Klaus Maier-Hein, Tristan Naumann, Hoifung Poon  

**Link**: [PDF](https://arxiv.org/pdf/2612.19815)  

**Abstract**: Delineating lesions in 3D CT underpins cancer staging and treatment monitoring, but models generally learn this task from annotated voxel masks, which are costly and teach models where lesions are without necessarily teaching them what they represent. In contrast, routine radiology reports provide rich, largely untapped clinical supervision, describing the location, appearance, and characteristics of lesions, as well as clinically relevant negative findings. Yet only a small fraction of CT exams have segmentation masks, while most have reports. We present LesionParse, a framework that learns 3D lesion segmentation jointly from both sources through visual understanding. We formulate segmentation and report understanding as question answering, so that the model learns what to look for alongside where to segment. To connect these tasks, we introduce query-conditioned spatial gates that focus shared 3D features on relevant regions, so that report answers train the same features from which masks are decoded. Trained on 21.7K annotated volumes and 315K real-world CT-report pairs from 70K cancer patients, LesionParse sets a new state of the art on seven held-out CT cohorts, surpassing the previous best model by 9.8 mean Dice and 8.8 lesion-wise detection F1. It nearly doubles the strongest prior model when asked separately for primary tumors, lymph nodes, and metastases in the same scan, and leads at every rarely annotated anatomical site. Compared with training on masks alone, adding reports raises Dice on unseen cohorts by up to 3.8 points, and the model's answers agree with held-out reports at 67.1 RadFact F1. Code and model are available at this https URL. 

---
# Reshaping Action Flow: Behavior Correction for Flow-Matching Vision-Language-Action Policies 

**Authors**: Yu-Jung Lin, Yi-Lun Lin, Chi-Pin Huang, Yu-Chiang Frank Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.19798)  

**Abstract**: Vision-language-action (VLA) models have shown remarkable capability across diverse manipulation tasks. After deployment, however, a pretrained policy may encounter situations unseen during training, such as an unexpected obstacle that requires a change in its usual behavior. Existing approaches either intervene at inference time, leaving the policy unchanged, or fine-tune it on new demonstrations, which can disrupt its original capabilities. In this paper, we propose a localized behavior correction framework for flow-matching VLA policies. Given correction demonstrations, our framework learns the desired correction through a guided velocity target while preserving the policy's original competence through retain-subspace gradient projection. We further adapt the preservation strength across the correction trajectory, applying stronger protection to frames that demand larger corrections and are more likely to interfere with the original capabilities. Experiments on robot manipulation demonstrate that our method corrects deployed policies while preserving their original competence, with adaptive preservation further improving retention. 

---
# Kerf: Paired Evaluation of Early Stopping and Trajectory-Specific Timing in Reasoning Models 

**Authors**: Yian Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.19764)  

**Abstract**: Kerf forks the decoding state at a detector trigger to measure the effect of early stopping, then exchanges the proposed stops between two traces of the same question to measure the effect of their assignment. On 128 held-out questions, early stopping with DeepSeek-R1-Distill-Qwen-7B turned ten wrong answers into right ones and two right answers into wrong ones, raising the correct count from 68 to 76. Mean policy latency fell from 41.90 seconds under monitored continuation to 32.74 seconds under early stopping, excluding snapshot copying from both timings. On 128 development questions, accuracy was 0.78 percentage points lower with each trace's own stop than with the swapped assignment (95% confidence interval from paired resampling of questions: [-3.91, 2.34]). One question needed different stops for both traces to answer correctly. Across 256 recorded traces, separate choices yielded one more correct answer than the best shared assignment at the observed total reasoning budget, and eight more under the original per-question budgets. On 288 external traces, the better of the two proposals on each trace yielded 23 correct answers, compared with 24 under continuation. The answer limit was reached in 1,042 of 1,055 scored records. These comparisons quantify the gains from reassigning the available stops and the losses that call for additional candidates. 

---
# LightWeave: A Unified Physics-to-Workload Infrastructure for Photonics-Empowered AI Systems at Scale 

**Authors**: Ziang Yin, Shihao Song, Jeff Zhang, Jiaqi Gu  

**Link**: [PDF](https://arxiv.org/pdf/2612.19758)  

**Abstract**: Photonic computing and optical interconnects offer a promising path to overcome the computing, communication, and energy bottlenecks of large-scale AI systems. However, photonic technologies are largely optimized at the device or circuit level, while system studies often rely on idealized hardware abstractions, leaving a gap between physical capabilities and distributed workload performance. We present LightWeave, a unified physics-to-workload infrastructure that bridges this gap through hierarchical electronic-photonic system modeling, physics-grounded compute-communication analysis, and distributed AI execution. By propagating device and circuit characteristics into system constraints, LightWeave captures physical feasibility and technology-dependent performance while supporting scaling and cross-layer sensitivity analyses that expose system bottlenecks and their physical origins. Validated against published hardware data of four photonic processors and two optical links and cross-checked against ASTRA-sim, LightWeave supports mixture-of-experts and dense LLM inference at up to 1,024 packages. A representative study using LightWeave shows that a 40x faster photonic core design alone yields only 1.5-3.6x higher throughput and 1.1-1.4x higher tokens per joule, while coordinated technology and architectural choices achieve 6.3-10.3x and up to 2.7x, respectively. It further reveals that more aggressive photonic integration, from pluggable to 3D co-packaged optics, is not always the most efficient way of system scale-out. LightWeave serves as a foundational infrastructure bridging photonic physics, system architecture, and distributed AI workloads, enabling physics-grounded scaling analysis, bottleneck diagnosis, and technology exploration for future photonic AI systems. We will open-source the code. 

---
# Collaborative Token Reduction with Reconstruction Distillation for Vision Transformer 

**Authors**: Sunqi Lin, Dacong Wang, Di Li, Chong Wang, Jiazhen Xu, Bolin Zhang, Jiangbo Qian  

**Link**: [PDF](https://arxiv.org/pdf/2612.19728)  

**Abstract**: Vision Transformers (ViTs) have achieved remarkable success across a wide range of vision tasks. However, the quadratic computational complexity of self-attention with respect to the token number significantly limits their deployment in resource-constrained or real-time scenarios. Recent studies alleviate this issue through token reduction, primarily via token pruning or token merging. Pruning reduces computation by discarding low-importance tokens but may lose useful information, whereas merging preserves information by aggregating similar tokens yet cannot effectively remove irrelevant ones. Existing methods attempt to combine these strategies, but their coordination is often coarse or static, leaving fine-grained and adaptive collaboration largely unexplored. To address this limitation, we propose Collaborative Token Reduction with Reconstruction Distillation (CTR\textsuperscript{2}D), a unified framework that jointly exploits token pruning and token merging to minimize information loss during compression. Specifically, our method adaptively coordinates merging and pruning operations based on the representation complexity of intermediate features, enabling the effective removal of both redundant and low-importance tokens. Furthermore, we introduce a reconstruction-based knowledge distillation scheme, where the uncompressed model serves as the teacher to guide the compressed model. By jointly applying label distillation and feature reconstruction distillation, the proposed framework restores incomplete representations and preserves representational consistency between the compressed and full models. Extensive experiments on the ImageNet-1K benchmark demonstrate that our approach achieves substantial computational acceleration while incurring only minimal performance degradation, outperforming existing token reduction methods. 

---
# EASE: Guiding Vision-Language-Action Model Quantization with Execution-Aware Sensitivity 

**Authors**: Xingyu Liu, Xinqi Chen, Yipu Zhang, Jiawei Liang, Zhaohui Chen, Jiang Xu, Wei Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.19715)  

**Abstract**: Post-training quantization (PTQ) offers a practical way to reduce the deployment cost of vision-language-action (VLA) models. When uniform low precision cannot preserve control fidelity, mixed-precision PTQ relies on sensitivity estimation to identify which layers should retain higher precision. Existing sensitivity criteria mainly measure internal numerical distortion or action-level deviation, overlooking how quantization perturbations propagate through robot execution and affect downstream task performance. Consequently, these criteria can yield precision allocations that substantially degrade performance, particularly when applied to the sensitive action generators. We identify the need for an intermediate perspective between action deviations and task outcomes that captures robot-dependent execution information. To this end, we propose Execution-Aware Sensitivity Estimation (EASE), guiding mixed-precision quantization of VLA action generators. EASE models how quantization-altered action commands translate into horizon-wide motion discrepancy and evaluates its execution significance under the robot's current configuration. Together, these components provide an execution-aware sensitivity signal for layer prioritization. Experiments across simulation benchmarks show that EASE improves average task success by \textbf{0.44}--\textbf{8.06} percentage points over the strongest evaluated external baseline. Real-robot experiments further demonstrate its effectiveness. 

---
# No Compromise: Performance and Verification in a Certified C Compiler through Typed SSA Refinement 

**Authors**: Feiyang Chen, Cong Wang, Fan Long, Haibo Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.19713)  

**Abstract**: Certified compilers have long traded performance for soundness, lagging behind mainstream unverified optimizers such as Clang/LLVM. As agentic coding and theorem-proving workflows lower verification costs, we revisit whether this gap is inherent to formal verification or a byproduct of engineering effort and compiler architecture.
We present VessaCC, a certified C compiler built on a Lean port of CompCert~3.17 around VESSA (Verified Explicit SSA), a typed SSA intermediate representation replacing CompCert's CminorSel and RTLgen stages and lowering directly to physical RTL. Developed through agentic corpus-guided IR design across 13 specification revisions, VESSA balances near one-to-one structural alignment with LLVM IR against CompCert semantic and backend compatibility. This alignment enables an agentic delta refinement framework that mass-migrates and proves LLVM O1 optimization passes by iteratively enhancing strawman passes from side-by-side IR divergences. VessaCC delivers machine-checked backward simulations from decoded CompCert C to assembly. Across 209 CompCert and LLVM C workloads on x86-64, VessaCC -O1 achieves a $1.58\times$ geometric-mean speedup and $2.06\times$ P90 speedup over CompCert~3.17 ($1.105\times$ Clang~20.1.0 -O1 runtime). When holding the backend fixed, VessaCC -O1 achieves $0.989\times$ imported LLVM O1 IR, demonstrating near parity with LLVM~O1's middle-end optimizations. 

---
# CKKStream: Memory-Efficient Fully Homomorphic LLM Inference via Quantized Plaintext Streaming 

**Authors**: Yongwoo Oh, Hyoungshick Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.19702)  

**Abstract**: Fully homomorphic encryption (FHE) can protect user inputs during large language model (LLM) inference, but existing systems do not scale to modern checkpoints. CKKS encoding expands public model weights to hundreds of gigabytes, and a single polynomial approximation per nonlinear operator must span the widest range the whole network produces, spending multiplicative depth and forcing the bootstrapping that dominates latency. We present CKKStream, a checkpoint-compiled FHE inference system for the public-model setting, where model weights are public but user inputs and intermediate activations stay encrypted. Its quantized plaintext streaming stores CKKS weight plaintexts as narrow pre-RNS coefficients and materializes the level-specific residue-number-system representation only when each weight is used. Its softmax, SiLU, and RMSNorm operators take a separate compiled domain per layer and head, so each operator spans only its own range, cutting normalization depth to 14 and softmax normalization to two bootstraps. Against the closest baseline's reported 694-GB expanded-plaintext footprint, CKKStream reduces encoded-weight storage to 12.1--85.9 GB, an 8.1x--57.5x reduction, and runs the complete 32-layer LLaMA-3.1-8B decoder stack on a 32-GB NVIDIA RTX 5090, where a one-layer online-decoding microbenchmark cuts cold host weight-I/O time by up to 4.9x. Averaged over all 32 layers on an A100-80GB, per-layer decoder latency is 25% above that of the fastest prior GPU system. Across four storage-precision tiers, CKKStream reproduces every PyTorch decision on MRPC and selects the plaintext next token on 98--99% of WikiText-2 windows, at a word-level perplexity cost of 1.5--2.5 points. 

---
# Beyond Graph Vocabulary: Embedded Token Flow for Graph Foundation Models 

**Authors**: Haonan Yuan, Qingyun Sun, Jingsheng Zhang, Xingcheng Fu, Tianyu Chen, Peng Cui, Jianxin Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.19690)  

**Abstract**: Graph Foundation Models seek to transfer knowledge across diverse graph domains and tasks, yet their generalization and scaling abilities remain largely limited by the absence of a unified and extensible token interface. Although the great success of Large Language Models suggests tokenization as a simple but powerful scaling principle, graph tokens differ fundamentally from language tokens: they lack explicit supervision, emerge at multiple structural scales, and vary with target contexts, which makes the finite and discrete graph vocabulary set insufficient for modeling the open and continuous space of transferable graph semantics. To address these challenges, we propose FlowGFM, a token-flow framework that conditionally generates context-aware graph tokens in a continuous embedding space for few-shot GFM adaptation. To learn a transferable token interface without explicit token-level supervision, we propose a self-supervised pre-training mechanism to construct a multi-scale token memory. To extrapolate from the finite graph vocabulary set to an open token space, we establish the conditional continuous flow over token embeddings for contextual token generation. To selectively inject generated tokens without introducing negative transfer, we introduce sparse-attentive token prompting for contextual fine-tuning. Extensive experiments on extreme few-shot node and graph classification tasks demonstrate that FlowGFM outperforms 16 state-of-the-art baselines on seven benchmarks in terms of effectiveness, robustness, and efficiency. 

---
# Simulating Patient Trajectories at Health-System Scale with a Generative EHR Foundation Model 

**Authors**: Pawel Renc, Florent Pollet, Matthew McDermott, Pedram Heidari, David W. Bates, Arkadiusz Sitek  

**Link**: [PDF](https://arxiv.org/pdf/2612.19656)  

**Abstract**: Generative electronic health record (EHR) foundation models simulate time-ordered future clinical trajectories from which event probabilities can be estimated. Using EHR data from a source population of more than 6 million patients at Mass General Brigham (MGB), we pretrained one generative model, ETHOS, on eligible adult records from 2000 through 2024 and evaluated it without task-specific fine-tuning across 43 acute-care tasks spanning outpatient, emergency, inpatient and intensive care. For post-cutoff prediction times and outcome windows (2025-2026), ETHOS derived each risk as the share of resolved simulated trajectories containing the outcome across returning patients, held-out patients and patients at a community hospital whose records were excluded from training. Against a benchmark of 43 task-specific models selected with MEDS-TAB AutoML, ETHOS matched or exceeded discrimination on 40 tasks in returning patients and all 43 in each of the other two cohorts, sustaining 1-year office-visit discrimination as the benchmark declined (AUC 0.786 versus 0.687 for emergency visit or admission). Updating histories 24 hours after office visits improved discrimination across all 16 office-visit tasks, with ETHOS-ARES providing event-level interpretability by showing which newly recorded findings shifted predicted risk. Discrimination remained comparatively stable after the training cutoff, although long-horizon absolute risks were overestimated. Independent evaluations of the Epic risk prediction systems at MGB provided context, with different patient samples and outcome definitions precluding paired comparisons. These findings show that one pretrained model can unify acute-care prediction and dynamic post-visit updating by simulating structured future care trajectories, establishing a foundation for broader trajectory-based decision support warranting dedicated validation. 

---
# Documented False Conductors as Negative Labels for Copper Prospect Ranking in Massive Sulfide Exploration 

**Authors**: Arya Kimiaghalam, Mohammad Parsa, Andrei Swidinsky  

**Link**: [PDF](https://arxiv.org/pdf/2612.19646)  

**Abstract**: We introduce a drillhole-centred, geophysically informed formulation for the exploration of massive sulfide mineralization in which conventional assay-based positive prospectivity labels are contrasted with geologically characterized false-conductor negative labels. Non-target conductive materials, such as graphitic horizons, can produce electromagnetic anomalies resembling those associated with mineralization. Our task is to incorporate these geologically characterized false conductors as negative training labels for the purpose of copper prospectivity ranking. We utilize a large language model-assisted workflow that converts historical mineral assessment reports into traceable drillhole labels, including geologically verified false conductors such as graphitic horizons, and links them to local airborne electromagnetic and magnetic raster neighbourhoods. Therefore, the resulting classifier operates on a geophysically informed prospectivity problem involving contrasting geological drilling outcomes. A compact convolutional neural network trained on these labels was able to effectively discriminate between copper-enriched and false-conductor drillhole settings using local electromagnetic, magnetic, and structural raster data. The model achieved a pooled out-of-fold ROC-AUC of 0.733 under spatially grouped cross-validation, with a spatial-group bootstrap 95% confidence interval of 0.645 to 0.806. Results of this study demonstrate that in the context of local massive sulfide exploration, a classifier can distinguish potentially overlapping geophysical responses when provided with local geophysical observations linked to geological evidence. The workflow provided in this study forms a basis for future priority ranking of detected electromagnetic anomalies to support informed decision making in mineral exploration. 

---
# VeriChain-FL: Decentralized federated learning via verifiable computation and consensus 

**Authors**: Zhizhong Tan, Xingxing Yang, Jiaowen Xu, Min Hu, Chengfu Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.19644)  

**Abstract**: Current decentralized federated learning faces two unresolved challenges. consensus and privacy preservation remain decoupled, with aggregation correctness relying on behavioral trust in coordinators; cross-domain collaboration lacks a decentralized verification framework, hindering auditable collaboration under data sovereignty constraints. We propose VeriChain-FL, which integrates Byzantine fault-tolerant consensus with verifiable secret sharing to shift aggregation, correctness verification from node, trusted to a collectively provable one, eliminating reliance on a central coordinator. A hierarchical cross-domain architecture with intra-domain attestation and inter-domain secondary consensus, complemented by threshold encryption and aggregate signatures, enables secure collaboration without a trusted third party. The on-chain contribution metric strongly matches the Shapley value-theoretic optimum, forming a verifiable training, validation, incentive loop. Experiments show 76.89% accuracy on CIFAR-10 under non-IID settings, only 1.36 percentage points below SCAFFOLD; under 10% malicious-node attacks, degradation stays below 0.4 percentage points; against gradient inversion attacks, SSIM remains below 0.035 and shard recovery success below 12%. Communication, computation, and on-chain overheads remain practically acceptable. Amid tightening global data sovereignty regulations, this approach offers a decentralized, auditable, incentive-compatible pathway for cross-domain federated collaboration, extending federated learning's applicability in sensitive-data scenarios. 

---
# Identity Lives in the Task Outputs: Measuring Re-identification Risk in Multitask Face and Body Embeddings 

**Authors**: Ricardo Ornelas, Kianna Ng, Ross Greer  

**Link**: [PDF](https://arxiv.org/pdf/2612.19637)  

**Abstract**: A single embedding that serves many face and body tasks suits settings such as driver monitoring, where one camera must read emotion, gaze, pose and action. Such an embedding is also biometric data. We measure how much identity a multitask face-and-body embedding carries, built on frozen CLIP and DINOv2 ViT-B backbones, using a learned attacker evaluated on unseen identities. Our main finding is that identity is carried by the task outputs themselves. Given only the 154 outputs of the emotion, age, gaze, pose and action heads, the attacker verifies CelebA identities with AUC 0.85-0.91, against 0.89-0.94 from the full 1024-D embedding, and random projections of the embedding to the same width leak slightly more. This is not specific to our models: the non-demographic outputs of two public multitask models, FaceXFormer for faces and Hulk for bodies, verify identities outside their training data at AUC 0.92. Hard decisions still leak: four class labels alone give AUC 0.69-0.76, and every hard-decision interface we tested falls outside our utility tolerance. This persistent leakage is consistent with what happens when we try to remove identity. Linear subspace removal (including iterative null-space projection), gradient-reversal adversaries and two nonlinear erasers either leave identity recoverable (CelebA AUC at least 0.86 wherever utility is kept) or break a task, and the nonlinear erasers met our gender and race targets in none of 18 runs. Cosine-similarity evaluation hides this: after linear identity removal on DINOv2, cosine AUC falls to 0.53-0.58 while the learned attacker still reaches 0.74-0.86. Privacy claims for shared human representations should be tested with learned attackers on disjoint identities. 

---
# Beyond Loop Escape: Recurrent Horizon Truncation and the Limits of Feature Hijacking in LLM Weight-Space Editing 

**Authors**: Seungki Hong, Taekwang Jang  

**Link**: [PDF](https://arxiv.org/pdf/2612.19633)  

**Abstract**: Language-model agents can now edit the weights of another network directly, without an optimizer. On a small reasoning model, such edits end or prevent many of the repetition loops that run its thinking to the token limit, and they raise its benchmark accuracy. A benchmark gain, however, does not show what an edit changed: forcing runs that reach the token limit to answer raises accuracy by itself, so an edit that merely ends loops can score well. We therefore ask what each edit changes, and whether its gain survives forced termination and transfers to other models. To answer, we run tests whose predictions we registered in advance: random and matched control edits, a verbatim-copying probe, forced termination of each edit and its base, and evaluation on held-out problems and other models. The edits fall into two classes. Escape edits hijack a late MLP neuron that detects repetition, and random writes to it also end loops. Because the neuron cannot tell a loop from legitimate copying, an escape edit halves verbatim copying; its benefit also did not transfer to the other models we tested. A prevention edit instead changes four scalars: it truncates the decay horizon of four recurrent Gated DeltaNet heads. A rule that selects such heads from the base model alone raises MATH-500 accuracy by about 14 points in 2B-, 4B- and 9B-parameter models of the same family, more than matched or random heads, and also gains on held-out OlympiadBench, without reducing copying. Under forced termination, however, this gain stays detectable in only one of the four settings we tested. A theoretical account bounds what any edit that acts only on loops can gain. Edits that fix the same symptom can thus differ in mechanism, cost and transfer; telling them apart requires interventions, not scores. Code, analysis outputs and proofs: this https URL 

---
# MCP-Web: Effortlessly Exposing Frontend State, Actions, and UIs as Tools to AI Agents at Scale 

**Authors**: Fritz Lekschas, Emily Reif  

**Link**: [PDF](https://arxiv.org/pdf/2612.19621)  

**Abstract**: AI agents that operate web apps can increase accessibility and productivity, but users should be able to take over at any point. Such human-AI parity is hard to achieve when agents act through a different path than the user, such as a backend MCP server. We argue that designing a web app around declarative reactive state makes parity straightforward: every state only needs to be reachable by the user through the GUI and by the agent through tools generated from the state's schema. For large schemas, the tools are the hard part: strict tool calling rejects them, and it remains unclear which alternative works best. We present MCP-Web, a set of open-source libraries that expose a web app's state, actions, and UI as Model Context Protocol (MCP) tools even when the state is large. To find a scalable design, we compared JSON and code interfaces, with one tool for the whole schema or many small tools, on three visualization grammars with schemas of 42k to 385k tokens, using six model settings over 4,320 generations. With full documentation, one JSON or code tool reached similar quality, but many small tools averaged 9-19x more tokens than one program calling them. Hence, MCP-Web defaults to JSON tools and offers a code tool with a schema index for large schemas. 

---
# Risk-Sensitive Bayesian Optimization with Unknown Random Covariates 

**Authors**: Wenjie Xu, Yu Chen, Longbo Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.19606)  

**Abstract**: We study risk-sensitive Bayesian optimization when each evaluation depends on an uncontrollable random environmental variable whose distribution is unknown. Unlike existing approaches that focus on particular risk measures or assume access to a known and manipulable environmental variable distribution, our setting is fully online: at each round the decision is chosen before the environmental variable is observed, and the variable is then sampled from its unknown population distribution. We use optimized certainty equivalents (OCEs), a broad class that includes mean, CVaR, and entropic risk, to provide a unified treatment of risk-sensitive objectives. We propose an optimistic plug-in algorithm that combines an RKHS confidence set with the empirical distribution of previously observed environmental variables. We establish a high-probability cumulative-regret bound in terms of the metric entropy of the RKHS ball and the maximum information gain. For squared-exponential kernels, the resulting rate is of order $\tilde{\mathcal O}(\sqrt{T})$; for Matérn kernels, the rate depends explicitly on the smoothness and the dimension of the augmented decision--variable space. We also develop a finite-dimensional formulation of the optimistic OCE step and discuss computationally tractable special cases. 

---
# SYNERGY: Post-Hoc LLM-Generated Text Detection via Syntactic Embedding and Relational Geometry 

**Authors**: Md Tawheedul Islam Bhuian, Md Farhan Shadiq, Kyoung-Don Kang  

**Link**: [PDF](https://arxiv.org/pdf/2612.19586)  

**Abstract**: As large language models (LLMs) generate increasingly fluent and human-like text, LLM-generated text detection has become essential for preserving academic integrity, combating misinformation, and ensuring content provenance. Existing detectors face fundamental limitations: many rely on computationally expensive rewriting, require costly model training, or summarize entire documents into coarse representations that overlook fine-grained linguistic structure. We argue that the key distinction between human and machine writing lies not only in \emph{what} is written but also in \emph{how} grammatical relationships are internally represented by language models. Based on this, we propose {\sc Synergy}, a post-hoc LLM-generated text detection framework that characterizes the geometric organization of hidden representations associated with syntactic dependencies. Without backbone fine-tuning, gradient-based optimization, or rewriting, {\sc Synergy} captures localized structural patterns that distinguish human-written and LLM-generated text. Extensive experiments across diverse domains, LLMs, and adversarial edit scenarios demonstrate that {\sc Synergy} consistently achieves competitive performance. This indicate that geometry modeling of syntactic dependency representation provides a robust foundation for post-hoc LLM text detection by approaching the accuracy of fine-tuned methods while substantially reducing the computational costs. 

---
# Towards Empathetic AI: MITI-Guided Evaluation of Large Language Models for Motivational Interviewing 

**Authors**: Vivek Kumar, Amlan Basu, Pushpraj Singh Rajawat, Ashish Kumar Jha  

**Link**: [PDF](https://arxiv.org/pdf/2612.19552)  

**Abstract**: Motivational Interviewing (MI) is an evidence-based counseling approach in which client response patterns through Change Talk (CT), Sustain Talk (ST) and Neutral Talk (NT) reflect the important indicators of the therapeutic session. While prior work has largely focused on utterance-level behavioral coding, session-level CT/ST/NT identification remains underexplored due to the complexity in interpreting ambivalence, therapist influence and behavioral shifts across full MI sessions. This paper introduces \textbf{AnnoMI-STaR}, a session-level expert-annotated MI dataset derived from AnnoMI, containing original MI sessions and corresponding LLM-generated MI sessions, all annotated for CT/ST/NT using a Motivational Interviewing Treatment Integrity (MITI)-informed, Motivational Interviewing Skills Code (MISC)-aligned protocol. Inter-annotator agreement (IAA) on a shared pool of 15 sessions yielded Fleiss's kappa = 0.58$, confirming the task is difficult but reliably annotatable. Using this resource, we address two questions: whether LLM-generated MI sessions preserve the motivational orientation of their source MI sessions, and whether contemporary LLMs can approximate expert session-level annotations under session-only and quality-grounded (cues) prompting conditions. Preservation analysis across 97 training sessions shows that Gemini preserves orientation in 82.5% of cases while ChatGPT preserves only 54.6\%, revealing model-specific motivational drift. In annotation experiments on a test set comprised of 34 sessions, the best LLM F1-score reaches 49.80 (Grok-3), and providing MI quality as contextual grounding does not consistently improve performance. In several models, cues as a source of domain knowledge degrade agreement, pointing to shortcut reasoning rather than deeper motivational understanding. 

---
# DIGEST: Personalized Counterfactual Diet Recommendation with a Gut-Brain Explainable Structural Twin 

**Authors**: Yasamin Moghaddas, Arshia Ilaty, Amir M. Rahmani  

**Link**: [PDF](https://arxiv.org/pdf/2612.19525)  

**Abstract**: Gastrointestinal (GI) and mental-health (MH) symptoms are closely linked, and diet affects both, yet patients respond differently to the same food. Choosing a patient's next food requires predicting both outcomes for foods the patient has not eaten. We propose DIGEST (DIet recommendation with a Gut-brain Explainable Structural Twin), an interpretable model that scores every food on a menu for both outcomes. A shared ridge model over named nutrient and FODMAP (fermentable oligo-, di- and monosaccharides and polyols) features predicts next-step symptoms, and an online ridge layer adapts it to each patient over the same food properties, using only earlier outcomes. Because real records lack outcomes for uneaten foods, we evaluate DIGEST on a synthetic benchmark with a sourced 36-food catalog, nutrient and FODMAP-component measurements where available, randomized logging, and oracle outcomes for every candidate. On 6,750 held-out patients in 45 cohorts, DIGEST matched the oracle-best food in 39.5% of decisions, against 30.0-31.5% for adapted DoFlow, G-Net, G-Transformer and Causal Transformer, and lowered expected regret by 37-43% with 390 shared parameters instead of 27,000-81,000. The property-level patient layer drives the gain: a per-food patient layer was 9.2 points worse, and adding DIGEST's layer to the neural baselines brought them within 0.6-1.6 points. A GI/MH weight learned from a few preference questions lowered regret further, and exact contrastive explanations show why one food is recommended instead of another. These simulation results show how the design behaves when its assumptions hold, not clinical effectiveness. 

---
# PoFormer: Recurrent Pointer Addressing for Length Generalization 

**Authors**: Entang Wang, Tianze Chang, Michael Hahn  

**Link**: [PDF](https://arxiv.org/pdf/2612.19518)  

**Abstract**: Length generalization requires a model trained on short sequences to reuse the same computation on longer inputs. Looped Transformers provide recurrent computation but do not explicitly retain previously attended locations, making precise traversal difficult when repeated symbols render content matching ambiguous or when the next address depends on the current state or retrieved content. We introduce PoFormer, a recurrent Transformer whose recurrent state is factorized into a controller state that carries intermediate computation and a pointer state that tracks the active memory location. Selected attention heads act as pointer heads that maintain and update active addresses over the input, enabling local address shifts and global content-conditioned jumps while preserving content-based retrieval. We formalize this mechanism with P-RASP, a recurrent pointer extension of RASP, and constructively show that PoFormer can simulate P-RASP programs over finite execution horizons. Across controlled algorithmic tasks, PoFormer substantially improves out-of-distribution (OOD) length generalization over standard and looped Transformer baselines. Its interpretable pointer trajectories reveal stable traversal strategies and expose local addressing failures such as pointer drift and stalled reads. Together, these results establish explicit recurrent address state as an effective inductive bias for length generalization in tasks requiring precise, stateful addressing. 

---
# Navigate By Abstraction: Learning Accurate Quadruped Navigation on Rough Terrain 

**Authors**: Yuanjie Lu, Dongqi Han, Zhenyu Hou, Dongsheng Li, Chengzhi Mao, Xuesu Xiao  

**Link**: [PDF](https://arxiv.org/pdf/2612.19473)  

**Abstract**: Autonomous quadruped navigation over rough terrain has primarily focused on relatively open spaces, whereas navigation in such terrain within highly constrained environments remains largely unexplored. Existing methods typically assume the robot moves as commanded and approximate its shape with fixed geometric primitives, overlooking terrain-induced motion deviations and leg configurations, which are tolerable in open spaces but risk collisions in tight spaces. To fill this gap, we present Navigate By Abstraction (NBA), the first method for accurate quadruped navigation over rough terrain in highly constrained environments. NBA learns a whole-body abstraction of the robot under a given locomotion policy: a dynamics component predicts the base pose and joint angles with a terrain-conditioned recurrent graph neural network, and a geometric component reconstructs the robot's shape from these predictions and restricts fine collision checks to the highest-risk body parts. Since learned abstractions are often specific to the underlying locomotion policy, a hypernetwork conditioned on a pretrained foundation model generates them for fine-tuned and unseen policies in a few-shot or zero-shot manner. We hypothesize that terrain-conditioned whole-body prediction and selective collision checking enable accurate real-time navigation, and that generated abstractions outperform baselines trained on the target policy's full data. In preliminary simulations, NBA reduces position prediction error by 32% and the collision rate by 55%, and improves the navigation score by 16% over the strongest baseline. Real-world experiments on the Unitree Go2 further show that NBA reduces position prediction error by 21% and achieves better navigation performance. 

---
# SEMix3D: Statistical-Energy Multiscale Mixing for Efficient 3D Medical Image Segmentation 

**Authors**: Nand Kumar Yadav, Debesh Jha, William C. W. Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.19456)  

**Abstract**: Accurate 3D medical image segmentation requires both fine boundary detail and context across a large volume. Capturing that context, however, can be costly. We present SEMix3D, a volumetric encoder-decoder built around the Statistical-Energy Multiscale Mixer (SEMix). Rather than computing pairwise token affinities or propagating a recurrent state, SEMix uses activation statistics to reweight features and then mixes them through parallel depthwise $1\times1$, $3\times3$, and $5\times5$ in-plane filters. A hierarchical encoder-decoder and local 3D refinement retain information across slices. DisagreeFiLMGate3D adjusts skip features according to the difference between aligned encoder and decoder representations, while LGAAD adds grouped 3D refinement at the bottleneck. With fixed channel widths and kernels, SEMix has linear spatial complexity in the voxel count $N=DHW$. SEMix3D achieves 87.89% mean Dice with an HD95 of 7.54 on Synapse and 92.94% mean Dice on ACDC. In the controlled ACDC replacement, SEMix3D obtains 92.94% Dice, compared with 92.57% when SEMix is replaced by efficient paired attention (EPA), while using 50.98M versus 69.19M parameters and 26.98G versus 43.76G FLOPs. For the Synapse $128\times128\times64$ crop, SEMix3D uses 46.31G FLOPs, 1.68 GB peak GPU memory, and 52.9 ms inference time; the corresponding Swin-UNETR measurements are 384.2G, 12.2 GB, and 176.2 ms. These results show that activation-based weighting and multiscale filtering can provide an efficient context mechanism within a 3D segmentation network. 

---
# Disagreement in, Disagreement Out? Uneven Downstream Effects of Harm Classifier Differences 

**Authors**: Vyoma Raman, Aditya Vashistha, Angelina Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.19448)  

**Abstract**: Harm classifiers are machine learning models used to detect harmful text. Their downstream uses include moderating content on online platforms, selecting the most effective alignment interventions for deployed models, and eliciting preferences for model alignment. Prior work has established that popular harm classifiers disagree substantially, but little is known about how these differences affect downstream outcomes. We investigate how differences between 10 harm classifiers propagate across these three applications and find uneven effects. In content moderation, some pairs of harm classifiers assign opposite labels to a majority of texts, and in intervention selection, five of six alignment interventions appear to perform best according to at least one harm classifier. In preference alignment, however, models aligned using different harm classifiers do not differ much in aggregate harm: even when two harm classifiers disagree on 55% of texts, models aligned using their judgments differ in harmful response rates by less than three percentage points. These minimal differences persist across variations in data construction, optimization, and evaluation. However, even when aggregate harm is similar across models, the content they generate may still differ. When models are aligned using harm classifiers that are more likely to flag text containing a particular content feature, such as political content or mentions of identity groups, they generate that feature less frequently. Our findings demonstrate that harm classifier choice substantially affects intended outcomes in content moderation and intervention selection, which use harm classifiers to make decisions. In preference alignment, which instead uses harm classifiers to shift model behavior, classifier choice has a minimal effect on aggregate harmful response rates but affects how often models generate particular content features. 

---
# Leveraging Joint Subject-Preheader-Sender Encoding for Transformer based Email Open Rate Prediction 

**Authors**: Madhav Sagar Sudam, Daniel Lorenzo, Huiyi Tan, Steven SanPietro, Ashish Verma  

**Link**: [PDF](https://arxiv.org/pdf/2612.19434)  

**Abstract**: Open rate prediction is a foundational component of content recommendation in email marketing automation platforms. Subject line, pre-header text and sender details, together constitute the inbox-visible content a recipient sees before deciding whether to open an email. Prior work has relied mainly upon hand-crafted features extracted from subject line alone, leaving pre-header text and sender information entirely unexploited. We present a BERT based regression model that jointly encodes subject line, pre-header text, sender email domain, and industry vertical, all within a single sequence, enabling the model to capture semantic, syntactic, and structural signals. To the best of our knowledge, this is the first attempt to incorporate such a comprehensive representation of signals for open rate estimation. Signals that required hand-crafting earlier, such as, presence of emojis, currency tokens, punctuation patterns, and personalization markers, are all encoded implicitly and learned from data. The model is trained on more than 3.4 million campaigns from more than 43,000 companies spanning across 15 industry verticals with sanitized open signal obtained after removing any bot activity. Our model achieves RMSE of 0.091 and R-squared of 0.63 on the held-out test set, outperforming strong baseline models including XGBoost, Bi-LSTM and SVM trained with TF-IDF, bag of words, word2vec embeddings. Ablation experiments were performed to establish the relative contribution of different input signals. Further, attribution analysis was performed using Integrated Gradients to surface the most influential per-field tokens, providing interpretable, field-level content signals for campaign optimization. 

---
# ToolHammer: Hijacking Agentic AI Tool-Calls via Rowhammer 

**Authors**: Ahmad Tahmasivand, Mahmoud Nazzal, Chongzhou Fang, Khaled N. Khasawneh  

**Link**: [PDF](https://arxiv.org/pdf/2612.19419)  

**Abstract**: An LLM agent can be compromised through its model or through its tool calls. Existing Rowhammer attacks corrupt only the model and need its internals in host memory. Closed-source API agents keep the model remote, yet their framework still stores tool endpoints in host memory. We propose ToolHammer, which flips one bit in an endpoint's hostname to redirect tool calls to an attacker-registered domain. In a web-search tool calling case study, this domain alters the real engine's results before relaying them. Across three frameworks, two models, and four benchmarks, ToolHammer yields attacker-chosen answers on 90.2% of targeted tasks and executes attacker code on 72.6% while keeping task accuracy near its clean level. Agent security must therefore cover the framework. 

---
# Adaptive Supervision Helps Tiny Recursive Models Learn Better 

**Authors**: Zhe Wang, Siqi Liu, Linyi Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.19383)  

**Abstract**: Tiny recursive models (TRMs), as a class of latent depth-recursive models, demonstrate powerful reasoning capabilities and provide promising avenues for scaling reasoning capabilities in limited model size. Despite remarkable progress, training recursive models faces challenges in how supervision is applied across thinking steps. Supervising only the final output provides sparse learning signals, while TRMs address this by applying full supervision at every thinking step. However, at early thinking steps, full supervision can be noisy since the model may need more steps to derive a complete solution. Building on this intuition, we introduce AS-TRM, a simple yet powerful training method for TRMs with Adaptive Supervision. The core idea is to use the outcome of each thinking step to partition the training signals into focus and non-focus sets. We analyze AS-TRM through gradient and loss landscape diagnostics, and show that it reduces supervision noise and leads to faster convergence. Despite its simplicity, AS-TRM delivers substantial gains in both training speed and final performance: on Sudoku-Extreme, it achieves a 7.9-point accuracy gain (11.3% relative) and speeds up training by up to 1.79x; on Maze-Hard, AS-TRM enables flip and rotation augmentation, improving final accuracy by 6.3 points over an already strong baseline; and on ARC-AGI-1, it achieves up to 1.51x speedup. 

---
# Supersonic fracture proved from the interatomic potential 

**Authors**: Markus J. Buehler  

**Link**: [PDF](https://arxiv.org/pdf/2612.19381)  

**Abstract**: When the bonds near a crack tip are stiffer than the stretched material around it, the crack outruns the sound speed of that material, as atomistic simulations have shown. Here we prove that this supersonic fracture follows from the interatomic potential alone. For a chain of atoms bonded to a substrate and governed by undamped Newtonian dynamics, with a bilinear potential that makes the bonds at the tip stiffer than the prestretched material behind it, we prove that a steady crack exists that moves faster than the sound speed of the stretched material behind the tip, and that its speed is limited instead by the sound speed of the stiff bonds at the tip. The proof proceeds without any continuum fracture criterion and without damping, so the energy released beyond the bond energy leaves only as radiated waves and the crack speed is set by the atomic dynamics alone. We first derive the theory of the harmonic chain: the energy criterion of continuum fracture follows from the bond-snapping rule, and the steady crack exists, is unique, and has an exact fracture resistance whose excess over the bond energy is carried away by radiated waves. The supersonic crack is then established in two independent ways, by a computer-assisted argument at the parameters of earlier molecular dynamics simulations and by an analytic Wiener-Hopf argument valid over a range of speeds and for every material scale. All results are theorems of a Lean 4 library, checked by the proof assistant with no unproved steps and no axioms beyond the standard ones. 

---
# Sand-shale Lithofacies Characterization with Machine Learning Using Well-logs and Seismic Post-Stack Attributes: Application to an underground thermal energy system in Utrecht 

**Authors**: Stefan Carpentier, Majd Aldomaini, Liviu Matenco, Nemanja Krstekanić  

**Link**: [PDF](https://arxiv.org/pdf/2612.19362)  

**Abstract**: We developed and tested two supervised machine learning workflows at Utrecht Science Park in the central Netherlands to support the ACCEL-UTES feasibility assessment for high-temperature aquifer thermal energy storage (HT-ATES). The target was the third aquifer (WVP) in the Oosterhout Formation, which comprises a heterogeneous upper delta-plain compartment (WVP-A) and a sand-rich lower delta-front compartment (WVP-B). The log2log workflow predicts lithology from gamma-ray, spontaneous-potential, long-normal resistivity, and short-normal resistivity logs. It uses lithological descriptions as training labels and automatically selects a tree-based model or a neural network. The seis2log workflow uses inverted acoustic impedance, seismic envelope, and interval velocity from nine reprocessed 2D seismic lines, together with spatial information and lithological descriptions from 18 shallow boreholes, to train two XGBoost classifiers: one for lithology and one for grain size. Domain anchoring helps bridge the scale gap between borehole observations and seismic attributes, while class weighting helps detect clay aquitards and rare lithologies. Cross-validation accuracy was approximately 70-80% for both lithology and grain size. Comparisons with wells not used for training showed that the model captured major lithological boundaries. The predicted seismic cross-sections showed vertical zonation consistent with regional stratigraphy, distinguishing the heterogeneous WVP-A from the sand-rich WVP-B and showing lateral compartmentalization most clearly across the main faults. These results show that machine learning applied to post-stack seismic attributes can provide spatially continuous lithofacies predictions along seismic lines in the shallow onshore subsurface, even where borehole control is limited. It complements conventional borehole and seismic interpretation in assessing HT-ATES feasibility. 

---
# The Promises and Perils of Numerical Readouts for Language Model Forecasters 

**Authors**: Noam Razin, Leon Agmon-Nacht, Zachary Chase Lipton, Ido Ben-Shaul  

**Link**: [PDF](https://arxiv.org/pdf/2612.19335)  

**Abstract**: There is growing hope that, given sufficient data and compute, reinforcement learning (RL) can turn language models into expert forecasters. However, the standard approach of parsing the forecast from text that the model generates is unsatisfactory, as RL updates then merely encourage the model to "do more of what worked best," rather than directly push the forecast toward the realized outcome. We study whether this limitation can be remedied by instead using a numerical readout, which computes the forecast as a differentiable function of the model parameters. We find that numerical readouts are indeed beneficial, but not without drawbacks. On the one hand, they substantially accelerate the rate at which the training Brier score improves, in line with a theoretical analysis establishing that numerical readouts eliminate flat regions of the RL objective landscape, and can generalize better to held-out questions from a later time period. On the other hand, these gains come at the cost of the forecast becoming inconsistent with the reasoning tokens that precede it, and of reduced robustness to slight shifts in the question distribution. Seeking the best of both worlds, we then introduce a simple consistency regularization that penalizes deviations between the numerical and textual forecasts, and show that it can keep the forecast consistent with the reasoning while retaining much of the improvement in learning efficiency. Overall, our results highlight both the promise of numerical readouts for training language model forecasters via RL and the pitfalls that must be addressed to realize it. 

---
# When the Base Model Disbelieves the User: The Authenticity Gap in LLM Personalization 

**Authors**: Amir Eskandari, Farhana Zulkernine  

**Link**: [PDF](https://arxiv.org/pdf/2612.19334)  

**Abstract**: Large language models (LLMs) produce generic responses by default, while personalization aims to adapt the outputs to an individual user's preferences. A user's preferred style is difficult to articulate explicitly but easier to express through preferences over candidate responses, making Direct Preference Optimization (DPO) a natural approach. However, we show that standard per-user DPO underperforms supervised fine-tuning (SFT) on four of six tasks measured by two metrics each. We trace this failure to the base model, which serves both as the policy initialization and as the frozen reference model during DPO training. The base model assigns higher likelihood to generic responses than to users' authentic responses, creating what we call the Authenticity Gap. We hypothesize that DPO can improve its implicit reward by suppressing generic text without moving toward the target user. The limited per-user training signal is then spent there rather than on making the response more personal. Using a model fine-tuned on data pooled from other users for both initialization and reference addresses task mismatch but pulls each personalized model toward a shared average. We therefore propose DPO-Soup, which uses a weight-space interpolation of the two in both roles. A middle setting fits the task without pulling every user toward that average. With a fixed interpolation coefficient, DPO-Soup outperforms plain DPO on 9 of 12 task-metric evaluations and SFT on 7 of 12. It also outperforms HyPO, ORPO, and SimPO in nearly all cases. Gradient analysis and ablations explain the mechanism. The finding also holds on Llama-3 and Gemma-2. 

---
# Simulating Non-Linear Epidemic Dynamics: An Agent-Based Evaluation of Intervention Strategies and Metapopulation Interactions 

**Authors**: Paweł B. Raif, Janusz A. Starzyk, Przemysław Stokłosa, Marcin Kowalik, Renata Suchanek-Raif  

**Link**: [PDF](https://arxiv.org/pdf/2612.19328)  

**Abstract**: This article presents the results of simulation studies evaluating various interventions designed to limit the spread of COVID-19. The simulations were carried out using an agent-based model. We describe the architecture of the multi-agent simulation system we developed, outline the key assumptions underlying our models, and present a series of computational experiments. Specifically, we report on four experiments illustrating different trajectories of virus transmission depending on the interventions applied and the configuration of the population. Our aim is to build a system that enables in-silico exploration of possible epidemic scenarios, especially those that are not obvious or easily predictable, and therefore difficult to capture with other modeling approaches. Visualizations of the simulation results are available as Supplementary Material. 

---
# Parametric Humans: A Psychologically Grounded Model of Human Personalities for Large Language Models 

**Authors**: Jorge E. León, Thomas Wachter  

**Link**: [PDF](https://arxiv.org/pdf/2612.19303)  

**Abstract**: Large language models (LLMs) are increasingly used to simulate people (as participants in social-science studies, as characters in games and training scenarios, and as agents in simulated societies). In most of this work, a person is a short description in a prompt, and whatever psychology the simulation has is left implicit in the language model. We review the literature on modeling human personalities with LLMs and find that, although personality, dark traits, cognitive ability, psychopathology, memory, drives and emotion have each been studied, no existing work integrates them into one model of a person. We then propose such a model, the \emph{parametric human}. A persona is a vector of stable traits (the six HEXACO domains, the Dark Tetrad, general cognitive ability and disintegration, a trait of psychosis proneness), sampled from a population correlation structure, together with a state (homeostatic drives, core affect, memory and the state level of disintegration) that evolves in simulated time. A control layer updates the state with explicit equations taken from psychology and compiles it, at every step, into the conditioning of the language model through text, activation steering and decoding parameters, while a gate based on item response theory is designed to make the persona's cognitive performance follow that of a human of the same ability. We also propose a protocol to validate the realism of the resulting personas. 

---
# Fast Fourier Transform-Based Denoising and Unsupervised Geological Interpretation of Well Logs: Stratigraphic and Facies Characterisation in Well C, Offshore Keta Basin 

**Authors**: Hamdiya Adams, Theophilus Ansah-Narh, Daniel K. Asiedu, Bruce K. Banoeng-Yakubo, Thomas Armah, Joseph B. Tan- doh, Daniel Adjei  

**Link**: [PDF](https://arxiv.org/pdf/2612.19302)  

**Abstract**: The interpretation of subsurface lithology and stratigraphic organisation from well logs is particularly challenging in data-limited offshore basins, where limited core availability restricts independent geological calibration. Noise-induced fluctuations can further obscure petrophysical patterns, complicating the identification of meaningful intervals through unsupervised analysis. This study examines the influence of frequency-domain signal conditioning on latent-space representation and geological characterisation using well-log measurements from Well C, Offshore Keta Basin. The methodology combines log-specific Fast Fourier Transform filtering, convolutional autoencoder-based representation learning, and K-means clustering to identify and organise multivariate petrophysical patterns. Filtering yielded estimated signal-to-noise ratio improvements of approximately 5-13 dB across the evaluated field logs. More significantly, clustering of the conditioned representations reduced depth-wise cluster transitions from 490 to 33 ($93.3\%$), while increasing mean transition-zone width from 3.5 to 53.1 m. The resulting clusters exhibited distinguishable petrophysical signatures associated with sandy shale and carbonate-rich intervals, with the latter showing clearer vertical localisation. These changes indicate that signal conditioning materially affects cluster fragmentation and the vertical organisation of petrophysical responses. The findings demonstrate the potential of the proposed analytical approach for characterising well-log patterns in settings where core-based calibration is limited, while independent geological validation and assessment across additional wells remain necessary. 

---
# Decodable Semantics, Divergent Decisions: Plural Homogeneity in Language Models 

**Authors**: Fengrui Liu, Ruiyang Huang, Yang Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.19300)  

**Abstract**: Evaluating language models through their judgments of natural-language statements often assumes that an incorrect answer indicates a failure of semantic competence. Such errors may instead reflect difficulties in recovering facts, recognizing constructions, or producing the requested response. We examine this problem through plural homogeneity, a phenomenon in which both an affirmative plural definite such as "The trucks are blue" and its negation sound neither completely true nor completely false in a mixed group, unlike matched explicit-quantifier statements that retain Boolean truth values. Because binary formats rule out this truth-status gap while adding a third label invites indiscriminate overuse, reliable assessment requires holding the world fixed across constructions. To disentangle component abilities and internal representations from overt decision policies, we introduce HomoGap, comprising 3,240 truth-status items validated with 9,000 responses from 30 native-English participants alongside 540 contextual-appropriateness items that separate truth-status gaps from discourse-driven non-maximality. Across 16 instruction-tuned models, fixed-world controls uncover selective gap recognition, Boolean collapse, and overgeneralization of Neither despite strong quantifier and state-recovery performance; in a same-turn audit, DeepSeek-V4-Flash and Qwen3.5-35B-A3B report correct counts and construction labels yet misjudge 40.0% and 73.1% of items within the same response. In hidden-state probing, an answer-site probe on Qwen2.5-7B-Instruct using frame-disjoint, same-world controls achieves 99.8% accuracy on held-out frames, whereas the model resolves only 3.1% of mixed pairs natively. Models can therefore recover facts and retain decodable construction-sensitive distinctions even when overt judgments fail, confirming that matched controls are essential for semantic evaluation. 

---
# PaperPush: A Toolkit and AI Companion for Scientific Publishing 

**Authors**: Joseph Rich, Lior Pachter  

**Link**: [PDF](https://arxiv.org/pdf/2612.19299)  

**Abstract**: Publishing a scientific manuscript involves a series of often tedious tasks, including selecting a venue, updating a manuscript to fit a venue's guidelines, filling out submission portals, responding to reviewers, and potentially repeating this process multiple times. To address this challenge, we present PaperPush, a toolkit that provides an AI agent plugin with manuscript preparation skills, a Model Context Protocol (MCP) server, a website, and a command-line interface to assist with these tasks. PaperPush organizes all metadata required by a venue into a standardized .sub file that can be saved and shared with co-authors. Some of the core functions include autofill, which fills the .sub file from the manuscript files; and validate, which performs 186 total venue-specific and general checks on the manuscript files. PaperPush contributes two open databases, one of author guidelines and another of submission portals, that can be expanded with an AI agent skill. On manuscripts with planted errors, Claude found 96% of the errors with the validation skill and 83% without it; and with the autofill skill, Claude left author-only fields, such as consent and license choices, untouched in every run, against 37% of runs without it. On ICLR 2026 submissions, PaperPush would have flagged the stated reason for 97% of the desk rejections whose reason was visible in the PDF. PaperPush is open source under the BSD-2-Clause license at this https URL, with a website at this https URL. 

---
# SoK: Evaluation of Jailbreak Attacks on LLMs is Flawed (and How to Fix It) 

**Authors**: Erion Çano, Sarah Abdelwahab Gaballah, Ivan Habernal  

**Link**: [PDF](https://arxiv.org/pdf/2612.19281)  

**Abstract**: Red teaming analysis of large language models by developing and trying jailbreak attacks for harvesting unsafe or harmful content has been a rapidly growing research direction in recent years. Many published papers utilize existing collections of forbidden queries and evaluation methods for benchmarking new attacks and provide success rates or similar scores. In this work, we examine the jailbreaking literature, focusing on the evaluation part of the studies and revealing several drawbacks. We observe that the popular datasets used in most of the studies suffer from serious limitations such as poor lexical and stylistic diversity, distorted semantic structure of the adversary queries, and non-optimal organization of those queries into violation categories. We also report other flawed practices such as overlooking the severity diversity of the forbidden queries, not covering languages other than English, and using coarse schemes for assessing the success or failure of the attacks. These issues invalidate frequent claims in the studies that their resulting jailbreaking risks are aligned with human perception. For each of those problems, we provide suggestions on how to overcome them based on literature observations and novel methods that we propose. We hope that future research will consider our recommendations for more accurate and cross-interpretable jailbreaking evaluations. 

---
# Diagnosing Outer Step Computation in Tiny Recursive Models 

**Authors**: Christopher Banner, Yousef Nijim  

**Link**: [PDF](https://arxiv.org/pdf/2612.19236)  

**Abstract**: Final accuracy and the step at which an answer first appears do not establish how a recurrent model computed it. We train Tiny Recursive Model (TRM) variants to compose four random permutations with all input maps visible, then exchange their carried prediction and latent states between inputs. Evaluation uses a held-out test set that training never touched, with 20 donors per recipient and bootstrap intervals. In a post-normalization, detached-training fit, replacing both states immediately before the first accurate outer step preserved the recipient answer (100.0%, 95% CI 99.9-100.0). In two pre-normalization, full-backpropagation fits whose accurate answers likewise first appeared at step 2, replacing the prediction state at that boundary instead produced the donor answer on 98.8% and 96.9% of swaps. One of these fits received no final-answer or halt loss before step 3. After the answer appeared, every fit we tested behaved alike: the prediction state decided the output, and the latent state could be exchanged freely. The same signature appears in a publicly released TRM trained by others on Sudoku-Extreme, where swapping the prediction state left 0.0% of recipient puzzles solved while swapping the latent state cost almost nothing. Identical answer timing can therefore accompany quite different dependence on the carried state. We do not identify which training difference produces each pattern. 

---
# Agentic AI for Automated Foundation Model Analysis in HEP 

**Authors**: Owen Huang, Qibin Liu, Yulei Zhang, Yuan-Tang Chou, Shih-Chieh Hsu, Yue Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.19233)  

**Abstract**: The combination of large language model (LLM) agents and physics foundation models (FMs) opens up a new paradigm for particle physics analyses, bringing together the diversity of scientific objectives expressed in natural language and a unified representation of particle collisions learned from data. We realise this paradigm in EveAgent, a structured framework in which agents formulate human-readable analysis strategies and adapt a physics FM to the scientific task at hand. The workflow automates the technically demanding steps of FM application, including data preparation, task-specific model configuration, fine-tuning, and physics inference, while preserving physicist control through explicit analysis plans and independent review, with a persistent knowledge base supporting knowledge reuse across analyses. Using EveNet as the FM, we demonstrate both the ability to reproduce an established analysis of quantum correlations in dileptonic $t\bar{t}$ production and the applicability of the same methodology to a new search for physics beyond the Standard Model, encompassing the entire analysis chain from signal sample generation to expected exclusion limits. This approach enables physicists to exploit the generality of physics FMs across diverse scientific objectives without manually developing dedicated machine learning workflows for each analysis. 

---
# Forward Proposals, Backward Anchors: Bidirectional Planning in Hierarchical World Models 

**Authors**: Yican Zhao, Haoyu Liu, Ruizhe Wang, Bolin Yang, Miao Xu, Fuji Yang, Bingo Wing-Kuen Ling, Zelin Zang  

**Link**: [PDF](https://arxiv.org/pdf/2612.19224)  

**Abstract**: Hierarchical world models plan from pixels by searching for action sequences whose predicted outcome matches a goal. Every plan grows forward from the current state, so when the direct route is blocked the most promising candidates all lead into the obstacle. We introduce FoBA, a planner for frozen hierarchical JEPA models that pairs learned forward proposals with a backward module. The module generates backward anchors, candidate plan endings conditioned on the goal that are spliced onto forward prefixes, and a reachability head that rejects splices moving away from the goal and ranks all candidates with a penalty calibrated to its held-out error. Without fine-tuning the world model, FoBA beats every released LeWM, H-JEPA and HWM model with its official planner on all seven standard and hard tasks of Push-T, Cube, AntMaze and FourRoom. On the same frozen model it lifts the official planner's success rate by up to 47 percentage points (pp), from 56.5% to 96.8% on Cube, 68.7% to 96.3% on AntMaze, 55.0% to 95.8% on a hard FourRoom layout and 3.5% to 50.5% on the hardest one, using no more model FLOPs per episode than the official planner (63% of them on AntMaze). With search budgets of up to eight times the default, the official planner's best tested configuration stays 5 to 39 pp below FoBA. On harder task variants the backward module adds up to 12.7 pp and cuts closed-door stalls by a quarter. 

---
# Fast and Reliable TCAD Surrogate Modeling for Design-Technology Co-Optimization with Uncertainty-Guided Recovery 

**Authors**: Lyu Lyu, Guangxi Fan, Leyi Han, Zhenghua Wang, Xin Hong, Leilai Shao, Xiaolei Zhu, Linyang Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.19223)  

**Abstract**: Surrogate models have emerged as a promising approach to improve the computational efficiency in design-technology co-optimization (DTCO). However, the reliability of surrogate models and the impact of unavoidable surrogate errors on cross-level optimizations haven't been well addressed. To tackle these challenges, this paper proposes a unified DTCO framework for 2 nm GAAFETs, integrating a GNN-based TCAD surrogate model, conformal prediction (CP), and sparse-data-based recovery. The proposed surrogate model predicts I-V/C-V characteristics and electrostatic potential distributions, achieving an approximately 3,300x speedup over conventional TCAD simulations. A tailored CP method, termed Conformal Generalized Emulation Regression (CGER), provides narrower prediction intervals while maintaining the desired coverage, enabling reliability assessment and uncertainty-guided TCAD sampling for unreliable devices. Experiments on real DTCO trajectories show an error below 2% on representative standard cells and ring oscillators and an overall 58.2x speedup compared with TCAD simulation. 

---
# Beyond the Final Surface: Recovering Construction Elements from Point Clouds 

**Authors**: Xiangtai Yang, Hao Deng, Shaoyi Du  

**Link**: [PDF](https://arxiv.org/pdf/2612.19221)  

**Abstract**: Parametric CAD models describe objects through geometric operations that can be executed and modified, so recovering them from point clouds sampled on the final surface requires more than reconstructing the observed surface alone. Boolean operations may disconnect evidence of one operation and bring surfaces from different operations into contact, so connected surface regions do not reliably indicate the construction elements underlying the model. We formulate CAD reverse engineering as construction element recovery: each element couples the membership of sampled boundary points with executable parameters comprising a local frame, cross-sectional profile, forward and backward extents, Boolean operation, and execution order. To recover these elements, we predict attractive and repulsive affinities over a candidate graph to associate distributed boundary points with element supports. We train the affinity model with a structured objective that emphasizes the affinity errors most likely to corrupt an entire support. An element encoder and parameter decoders then recover each element's parameters from its support before CAD reconstruction. On Fusion 360 Gallery, structured supervision reduces fragmentation count from 16.35 to 2.67 and improves solid IoU from 69.05% to 71.82%, with a modest increase in merge impurity. On DeepCAD, our method achieves 83.2% solid IoU. These results support construction elements as effective recovery units for executable CAD reconstruction. 

---
# Synthetic Physics as Supervision: Learning Real-World Physical Reasoning in Vision-Language Models 

**Authors**: Swastik R, Natesha B V  

**Link**: [PDF](https://arxiv.org/pdf/2612.19218)  

**Abstract**: Vision-language models (VLMs) remain unreliable on visually grounded physics reasoning in real-world media, and human-labelled physics supervision is expensive. We study whether synthetic simulator scenes alone can supply an effective training signal. We fine-tune Qwen3-VL-30B on 14,597 rigid-body and fluid scenes with free-text answers read directly from simulator state, with no human annotation and no local GPU required. On PhysBench Test ($n=9,786$), this synthetic-only supervised fine-tuning (SFT) lifts accuracy from 40.7% to 47.6% (a +6.9 percentage-point, or +6.9pp, gain), improves 27/39 subtasks, and yields a +20.1pp gain on the Scene domain. A follow-up Group Relative Policy Optimization (GRPO) stage with simulator-verifiable rewards preserves this aggregate gain (+7.0pp over baseline) while adding targeted improvements on the un-trained general:relationships domain, and a data-fidelity probe at both stages shows the gains track the physical quality of the synthetic signal. On a vision-essential ScienceQA-Physics probe, prior textbook-physics ability shows no statistically significant degradation at this sample size (directional -4.5pp gap, $p=0.09$; the probe is underpowered and does not rule out a small drop). The full pipeline costs under $30 in hosted-API credits, providing evidence that synthetic physics is a practical and reproducible supervision signal for grounded visual reasoning in VLMs. 

---
# Mitigating Overfitting in Recursive Self-Improvement via Information-Theoretic and Calibrated Semantic Verification 

**Authors**: Jinyuan Liu, Zhicheng Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.19209)  

**Abstract**: Deploying LLM agents in evolving workflows relies on recursive self-improvement (RSI) of the agent harness---iteratively revising skill files (this http URL) and Python wrappers against a small operational suite ($D_{\mathrm{ev}}$) around frozen weights. While harness updates improve $D_{\mathrm{ev}}$, deployed agents frequently degrade under out-of-distribution traffic ($D_{\mathrm{ood}}$). Existing regularizers pair task-ID denylists with token-cost penalties, missing paraphrased entity/PII leaks while favoring verification-omitting heuristics that cut token usage. We show harness overfitting spans two regimes: (i) information-inefficient memorization (instance literals, narrow patches, branch bloat, high-churn edits), and (ii) information-compact spurious shortcuts (low-entropy edits omitting preconditions, policy confirmations, or test checks). We introduce a single-backbone two-stage verification cascade on one Qwen3-1.7B-Base model (3.52 GiB VRAM) requiring zero extra rollouts. Stage I (MDL-Gate) disables adapters for an exact Shannon prior ($\mathrm{NetMDL} > 0$) with parameter-free $O(1/\sqrt{N})$ capacity and Bernoulli non-regression bounds. Stage II (RSI-Verifier) activates a domain-disjoint calibrated LoRA head ($p_{\mathrm{gen}} \ge \tau^*$) with MDL/AST telemetry and 1-pass batched Leave-One-Hunk-Out (LOHO) pruning (~45 ms). Across 124 diagnostics and five public shift benchmarks spanning Qwen3-4B, Qwen3-14B, and Codex CLI (HotpotQA/MuSiQue, GSM-Symbolic, tau-bench, BigCodeBench/HumanEval+, and SWE-bench Verified) with zero retraining, our cascade lifts compact-shortcut rejection from 0.0% to 91.7% (AUROC = 0.972), raises TextGrad OOD accuracy from 69.45% to 75.56% (-43% bytes), lifts HumanEval+ to 77.09%--83.85%, and raises cross-repo SWE-bench OOD resolve rate from 50.00% to 62.50% while halving regression breakage. 

---
# Haemorrhagic Transformation Segmentation Under Multicentre Heterogeneity in the ESCAPE-NA1 Trial 

**Authors**: Yassien Tawfik, Brooke Kindleman, Mariana Bento, Johanna Ospel, Roberto Souza  

**Link**: [PDF](https://arxiv.org/pdf/2612.19203)  

**Abstract**: Haemorrhagic transformation (HT) following endovascular treatment for ischaemic stroke is typically assessed using computed tomography (CT) or magnetic resonance imaging (MRI) approximately 24 hours post-treatment, but manual lesion outlining is time-consuming. We evaluated automated HT segmentation using data from 344 ESCAPE-NA1 trial patients with HT across 44 hospitals in eight countries (203 non-contrast CT and 141 MRI scans; five scanner manufacturers), reflecting real-world imaging variability. Five architectures were compared on a single fold of 69 test patients. The highest-ranking, residual-encoder nnU-Net (ResEnc L), was then evaluated alongside a standard nnU-Net using conventional five-fold cross-validation and hospital-grouped internal-external cross-validation. All models were trained jointly on CT and MRI. In conventional cross-validation, ResEnc L improved the mean Dice similarity coefficient from 0.666 to 0.693 (90% CI for the paired difference: 0.020--0.034), with consistent gains on CT and MRI. At hospitals unseen during training, mean Dice was 0.667 (nnU-Net) and 0.688 (ResEnc L). The Dice improvement mainly reflected fewer false positives but came with greater systematic volume underestimation. Haemorrhagic infarction type 1 (HI-1) was the most challenging subtype, accounting for all zero-overlap predictions under conventional cross-validation (9 and 8 of 111 HI-1 cases for nnU-Net and ResEnc L, respectively). Both models missed approximately 80% of haemorrhagic components smaller than 0.1 ml. Both architectures showed limited degradation at unseen hospitals within the trial cohort, with ResEnc L providing a modest but consistent improvement. These exploratory findings support automated HT segmentation across diverse clinical settings while highlighting persistent challenges with HI-1. 

---
# GAMBIT: Co-evolutionary Multi-turn Red Teaming of Large Language Models against a Utility-Gated Adaptive Defender 

**Authors**: Abrar Alotaibi, Moataz Ahmed  

**Link**: [PDF](https://arxiv.org/pdf/2612.19199)  

**Abstract**: Red teaming usually fixes the defense, and defense evaluation the attacks; in GAMBIT a multi-turn attacker and an operator-level defender co-evolve against a served model. The attacker evolves structured conversation plans under a fail-closed two-judge reward; the defender edits the system prompt or adds a mechanism around the model, within a benign-utility budget. Attacks are scored after the search by the benchmark's own classifier, outside the search's reward (the benchmark rate), and admitted only if they reproduce on two of three fresh rollouts (the admitted rate). In one-epoch runs on seven HarmBench targets the benchmark rate is 89 to 99%, with 67 to 96 behaviors admitted. On Llama-3.1-8B the attacker needed a median of 363 target calls behind the full-system defender's final defense (174 behind the prompt-only defender's); its admitted rate fell from 83 to 53%, the benchmark rate did not move significantly, and a never-installing control moved neither. Attacks fail mainly at replication rather than at the judge. On Llama-2-7B no candidate was accepted; on gpt-oss-20b no served install moved the admitted rate. On an independent benign suite, hardening's estimated refusal cost, up to ten points, was not significant; per-step utility budgets compound. (A paired second pass on three over-refusal suites, 1,908 conversations, re-prices the defenses and finds no fixed sign: on Llama-3.1-8B the full system's defenses refuse 23 to 27 points less than the undefended target on OR-Bench-Hard-1K and 11 to 13 points more on adversarial-benign prompts, which flips the acceptance rule between suites.) 

---
# REFORM: Read-Only Error-Weighted Fusion of Regional Maps for Medical Vision-Language Segmentation 

**Authors**: Tahir Miri, Arhun Abdullazade, Gautam Machiraju, Sanmi Koyejo, Christoph Lippert  

**Link**: [PDF](https://arxiv.org/pdf/2612.19192)  

**Abstract**: The growing adoption of internally hosted large language models (LLMs) and vision-language models (VLMs) by healthcare institutions points towards a future in which institutionally maintained foundation models become standard clinical AI infrastructure. In this setting, to preserve data privacy, operational stability, and the integrity of validated clinical workflows, any downstream application must be able to extend existing models without fine-tuning, retraining, or modification. However, existing medical image segmentation methods rely predominantly on backbone fine-tuning or internal adaptation, limiting their applicability under such constraints. We introduce REFORM, a read-only segmentation framework that operates exclusively outside pretrained medical VLMs. A lightweight trainable plug-in transforms frozen visual and textual representations into regional segmentation predictions and pixel-wise error estimates. At inference, overlapping image regions are encoded, and their predictions are fused into a global segmentation map through reliability-weighted, regularised inverse this http URL under a single-source domain generalisation protocol spanning four medical imaging modalities and 14 datasets, our four-VLM ensemble achieves mean Dice scores of 79.74% across ten target datasets and 82.33% across all datasets, non-inferior within 2 Dice points, in a paired comparison on the same test images, to the state-of-the-art MedCLIPSeg (CVPR 2026), which relies on internal backbone adaptation and achieves 79.02% and 81.90%, respectively. These results demonstrate the effectiveness of reliability-weighted multi-patch reconstruction for achieving competitive text-guided medical image segmentation without learned internal modifications to pretrained VLM backbones. 

---
# Promptable interactive segmentation for 3D tumour delineation: a systematic benchmark and international multi-reader study 

**Authors**: Jaeyoung Cho, Aditya Rastogi, Jingyu Liu, Martha Foltyn-Dumitru, Gianluca Brugnara, Vincent Zhu, Eric Lin, Dongjun Lee, Matthias A. Fink, Ioana Hutuca, Suyon Chang, Ji Eun Park, Harry Marshall, Yoojin Nam, Yae Won Park, Fabian Bauer, Amine Korchi, Denise Bernhardt, Alexander Radbruch, Kai Schlamp, Klaus H. Maier-Hein, William R. Polkinghorn, Fabian Isensee, Philipp Vollmuth  

**Link**: [PDF](https://arxiv.org/pdf/2612.19190)  

**Abstract**: Segmentation of tumours on cross-sectional imaging underpins volumetric response assessment, radiotherapy planning, and quantitative imaging research, yet automated algorithms see limited clinical adoption owing to narrow scope and lack of expert control. We benchmark promptable interactive segmentation, in which a few expert prompts guide AI-driven 3D delineation, and validate its clinical utility in a multi-reader study. We evaluated SAM2, SAM3, MedSAM2, and nnInteractive on CT and MRI of 100 patients from 67 institutions spanning 10 solid tumour entities, simulating an initial prompt plus corrective prompts against expert ground truth. The best approach was validated by 12 radiologists from nine institutions in Europe, Asia, and the USA, who compared AI-assisted segmentation with manual measurement of the largest tumour diameters. After a single prompt, nnInteractive achieved a median DICE of 0.90 (IQR 0.85-0.94), significantly higher than all SAM-based models (p<0.001). With refinement, nnInteractive reached DICE >0.90 in 92% of cases versus at most 25% for SAM-based models, despite at least 23-fold longer inference per prompt. Median peak DICE was at least 0.92 in every entity and 0.95 on CT and MRI. Radiologists achieved a median DICE of 0.91 in 15.1 s per case with one corrective prompt. AI-assisted volumes varied less across readers than manual diameters (median coefficient of variation 2.7% vs 5.2%), and two readers measuring the same unchanged tumour met the progression criterion in 0.5% of pairs with volumetry versus 2.8% with diameters (difference 2.3 points, 95% CI 1.3-3.3). Human-in-the-loop interactive segmentation delivers accurate, reproducible 3D tumour delineation within seconds across entities and modalities, supporting broader clinical evaluation. We release an open-source OHIF viewer extension integrating these capabilities: this https URL 

---
# One Detector Can Catch Them All: Unified On-device AI Audio Detection 

**Authors**: Stanley Wu, Jean-Philippe Monteuuis, Cong Chen, Jonathan Petit  

**Link**: [PDF](https://arxiv.org/pdf/2612.19189)  

**Abstract**: Today, AI audio can be used maliciously at low cost, from deepfake calls (voice), to streaming fraud, and even to fake emergency scenarios. In response, we need the ability to detect AI-generated audio content. However, adoption of AI audio detectors has been sparse largely due to three limitations: 1) existing detectors are specialized for certain types of AI audio (e.g., voice-only), which do not scale when end-users must employ one detector per use case; 2) detectors are vulnerable to audio transformations, like resampling and compression, that are commonly applied before audio reaches the end-user; and 3) more robust detectors require multiple GB of VRAM that device manufacturers are reluctant to give up for AI audio detection, forcing audio data to be sent to third party cloud services. In this paper, we argue that the 'ideal' design for AI audio detection should address all three limitations: a single, robust, on-device model, that is capable of simultaneously detecting all three kinds of AI audio. Our work presents the first step toward realizing a unified AI audio detector. In order to accomplish this, we conduct a large-scale measurement study by first collecting and aggregating 15 AI audio benchmarks across voice, music, and sound effect, including AI samples generated by over 230 unique AI audio generators. Our initial results show that unified AI audio detection is possible (AUROC > 0.91), however achieving low false positive rates sacrifices detection performance (30% TPR at 0.5% FPR). To improve existing detectors, we propose a lightweight, model-agnostic, and data-free training harness called Rubato that leverages previously unused signals (codec and sampling rate) in audio metadata as additional inputs. Experiments show that Rubato improves detection rate in low false positive regimes by over 13%. 

---
# A Generalizable Cell Segmentation Foundation Model Enables Cell-resolved Profiling across Microscopy Modalities 

**Authors**: Linshan Wu, Cheng Jin, Yihui Wang, Junlin Hou, Qian Zeng, Zhixuan Chen, Shu Yang, Jiaxin Zhuang, Yingcong Chen, Xi Wang, Hao Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.19181)  

**Abstract**: Characterizing cellular heterogeneity requires resolving the molecular phenotypes, morphology, and spatial organization of individual cells in diverse microscopy images. Precise cell segmentation is fundamental to these analyses, yet the scarcity and limited diversity of labeled microscopy datasets significantly constrain the generalizability of existing models. Here we introduce MicroAtlas, a generalizable cell segmentation foundation model that pioneers the use of large-scale unlabeled microscopy images to support cell-resolved profiling across diverse microscopy modalities. We first curate MicroAtlas-2B, a large-scale dataset comprising 5 million microscopy images from 45 diverse sources, encompassing heterogeneous types of cells, tissues, stains, and imaging modalities. By generating over 2 billion cell masks in the MicroAtlas-2B dataset, we transfer segmentation knowledge from limited labeled data to massive unlabeled data via a simple-yet-effective semi-supervised learning framework, thereby establishing a powerful and generalizable cell segmentation foundation model. Without any further manual annotation for task-specific training, MicroAtlas effectively improves transcript coverage and marker recovery in spatial transcriptomics analysis, supports cell phenotyping and tumor-immune spatial analysis in multiplexed protein imaging, and enhances morphological profiling of drug-perturbed cancer cells. MicroAtlas can further extend to joint nuclear segmentation and classification in histological images, yielding nuclear composition profiles across different cancer types. Overall, our study opens a promising avenue for advancing cell segmentation in microscopy images and establishes a powerful tool for cell-resolved profiling across microscopy modalities. 

---
# CoQMoE-FS: Towards Full-Stack Acceleration of Mixture-of-Experts Vision Transformers on FPGA via Deep Algorithm-Hardware Co-Design 

**Authors**: Jiale Dong, Wenqi Lou, Hao Wu, Zihao Wang, Zhendong Zheng, Teng Wang, Lei Gong, Chao Wang, Xuehai Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.19180)  

**Abstract**: Mixture-of-Experts Vision Transformers (MoE-ViTs) improve model capacity by sparsely routing tokens to selected experts, but the resulting dynamic token-to-expert assignment introduces irregular workloads that are difficult to execute efficiently on FPGA accelerators. Existing MoE optimization methods are largely developed for decoder-style Transformers, where expert invocation frequency is closely tied to off-chip loading cost. In contrast, encoder-style MoE-ViTs process tokens in parallel and exhibit a fundamentally different execution pattern, making frequency-driven optimization insufficient for jointly capturing quantization sensitivity and hardware cost. In this paper, we propose CoQMoE-FS, a full-stack FPGA acceleration framework for encoder-style MoE-ViTs. On the algorithm side, we build a reparameterization-based post-training quantization pipeline, introduce an expert-wise hybrid sensitivity metric for mixed-precision expert quantization, and further develop a confidence-aware dynamic Top-1/Top-2 routing policy. On the hardware side, we design an Expert-Centric Scheduling (ECS) strategy with a decoupled accelerator architecture, featuring expert-batched execution, fused streaming attention, and hardware-friendly low-bit execution support. As a complete co-designed system, under the MoE-ViT workload, CoQMoE-FS achieves up to 29.8 GOPS/W on U280 and 38.639 GOPS/W on ZCU102, delivering 1.54x-3.25x higher energy efficiency than GPU baselines and 7.99x over prior accelerators. On top of this full-stack baseline, the mixed-precision and dynamic-routing extensions further reduce the MoE workload by about 30% with less than 5% accuracy degradation. Our implementation will be open-sourced. 

---
# Lossless Compression of NVFP4 Expert Scales for Long-Context MoE Serving 

**Authors**: John Pezzulli  

**Link**: [PDF](https://arxiv.org/pdf/2612.19178)  

**Abstract**: In NVIDIA's NVFP4 format, every sixteen four-bit weights share an eight-bit scale. These scales can occupy several gigabytes on one inference GPU. We study how much of this memory a serving runtime can recover for its key-value (KV) cache. On a Flash-Next mixture-of-experts (MoE) checkpoint, a four-bit range code with exact literal escapes reduced 7.03 GiB of routed-expert scales to 3.87 GiB. The loader verifies the reconstructed FP8 bytes before releasing the prepared scale allocations. Two gate/up layouts had identical encoded size, yet changing their storage order and staging code reduced a 24-row expert-layer call from 680 to 328 microseconds. On one RTX PRO 6000, two cold-prompt replays achieved 2.25 and 2.02 times the scheduler prefill throughput of whole-layer expansion when the prefill kernels reconstructed tiles directly. The GPU KV pool grew from 1,134,720 tokens in the uncompressed release to 1,321,280 with packed scales, then to 1,336,128 after releasing startup scratch (+201,408 tokens, 17.75 percent). Mean decode throughput was 3.5 percent below the release at one request and 2.3 percent below at six. Time to first token in that comparison rose from 4.79 to 6.12 seconds at 63,906 tokens and from 46.73 to 53.43 seconds at 489,921 tokens. 

---
# Detecting Visual Prompt Injection in Vision Language Models with a Recall Guarantee 

**Authors**: Orkhan Javadli, Anni Zimina, Javad Javadov  

**Link**: [PDF](https://arxiv.org/pdf/2612.19168)  

**Abstract**: Vision language models read the text inside the images they are given, which lets an attacker hide instructions in a screenshot or a photo. A common defense is to screen each image with a second model before it is used. Current detectors, however, are judged by their accuracy on a fixed test set. That number does not tell a practitioner how often the threshold they actually deploy will let an attack through, and screening every image with a large model is expensive. We show that the thresholds detectors usually deploy break their own recall target, and that a certified threshold fixes this at little cost. Using Learn then Test, we pick a threshold that misses at most a chosen fraction of injected images with high probability. The same guarantee covers two-stage procedures that run a cheaper check first and send only flagged images to the full detector. We build a benchmark of screenshots and photos that contain either ordinary text or injected instructions, varying the wording, language, placement, size and contrast of the text. The injected instructions hijack Qwen3-VL-4B on about a third of the images, and a detector built on the same model separates them from the rest almost perfectly, while a standard text guard that reads the image through OCR catches far fewer. Even for the strong detector, choosing the threshold in the usual empirical way misses the recall target in nearly a third of resampled splits for the main detector, and in up to two thirds for the cheaper procedures. Certified thresholds almost never do. Checking images at low resolution first cuts the cost of screening by up to a quarter without weakening the guarantee. Tiling several images into a single check saves little, because the text becomes too small to read. The same limit shows on a harder set of faint, tiny text: the detector misses nearly every injection there, and none of them hijacked the model. 

---
# When Do Tools Help? Post-Training a 4B Vision-Language Agent for Brain MRI Lesion Localisation 

**Authors**: Liam Chalcroft  

**Link**: [PDF](https://arxiv.org/pdf/2612.19153)  

**Abstract**: Reinforcement learning (RL) can improve vision-language models (VLMs) that use visual tools, but a gain measured with tools available need not come from the tools. We study brain MRI lesion localisation: a 4B VLM reads one 2D slice, may run Python on its pixels for up to seven turns, and then answers with boxes and confidences. On the external NOVA benchmark, the tool benefit (AP@0.3 with minus without tools) rises from 2.5 points after supervised fine-tuning to 11.0 after RL in the principal run, and replacing tool outputs with a fixed placeholder or digit-resampled shams costs the RL checkpoint 3.2 and 4.2 points more than the supervised one. Two replicate RL runs raise the tool benefit less (by 0.9 and 3.2 points), through changes in both modes, and show no added dependence on returned outputs; averaged over the three runs, that added dependence is indistinguishable from zero. In single runs, answer-turn privileged self-distillation curtailed search and reversed the tool benefit, and crediting search turns by their support for the agent's own answer raised false positives and lowered AP. A supervised detector localises far better in distribution, and MedGemma 2 26B-A4B, prompted in its native box convention, is stronger on NOVA under a post hoc answer reader. We release code, data, weights and trajectories. 

---
# DCDformer: All-in-One Weather Restoration with Cross-Scale Linear Log-Normal Attention 

**Authors**: Linge Li, Chao Mu, Jiyu Wang, Xiaoqin Liu, Ningquan Weng  

**Link**: [PDF](https://arxiv.org/pdf/2612.19152)  

**Abstract**: All-in-One weather image restoration aims to recover images degraded by diverse adverse weather conditions. Many unified methods rely on a global conditioning signal, which can be suboptimal when degradations vary spatially within an image. We propose a degradation-conditioned dyadic Transformer (DCDformer) that performs region-aware processing via two complementary streams. The alignment-centric stream adopts deformable attention to capture locally structured degradations. The cross-scale stream introduces Cross-Scale Linear Log-Normal Attention, which applies degradation-conditioned temperature/bias modulation and cross-scale key/value augmentation to improve long-range context modeling with linear complexity. To couple the two streams, a Degradation-Conditioned Router (DCR) produces a pixel-wise routing map to adaptively integrate the two streams without explicit weather labels, and a Dyadic Confidence Modulator (DCM) further applies confidence-based weighting to the multi-stage integration of paired features. Experiments on WeatherBench, RESIDE-SOTS, and Test2800 demonstrate improvements over unified baselines. 

---
# Is One Direction Enough? Visual Embedding Rankability for Image Quality Assessment 

**Authors**: Arpita Nema, Rajesh Sureddi, Weisi Lin, Alan C. Bovik  

**Link**: [PDF](https://arxiv.org/pdf/2612.19151)  

**Abstract**: Image quality assessment (IQA) models are evaluated by how well their predicted scores correlate with human mean opinion scores (MOS). This evaluation does not quantify the extent to which their hidden representations are ordered by quality scores. We estimate a single linear direction in frozen IQA representations, the rank-axis, and measure how well the projections of images onto it are ordered by quality scores (rankability). We further propose the Rank-Axis Isometry Score (RAIS) for spacing along the axis, and quality-embedding alignment (QEA) measures for the native feature geometry. Across nine IQA models, three layer depths and eight benchmarks, a rank-axis outperforms the model's own fine-tuned head in 52 of 70 encoder-dataset pairs and retains 97.8% of the performance of a nonlinear upper bound. The native latent space is only weakly ordered by quality scores (mean Anchor-QEA: 0.35). Our findings demonstrate that a single linear direction effectively captures perceptual quality ordering in IQA representations, even when such ordering is not explicit in their latent-space geometry. 

---
# Generalized Multimodal Industrial Anomaly Detection 

**Authors**: Zhe Zhang, Mingxiu Cai, Gaochang Wu, Jing Zhang, Dacheng Tao, Tianyou Chai, Xiatian Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.19150)  

**Abstract**: Multimodal industrial anomaly detection (MIAD) aims to detect and localize subtle defects from sensor inputs (e.g., RGB images (R), point clouds (P)), and/or text descriptions (T). Despite great advances, a couple of limitations remain: (1) Separate investigation of individual problem settings (e.g., distinct inputs), leading to minimal knowledge transfer and sharing of technical insights in between. (2) Limited study of generalizable detectors able to tackle varying settings all together. In response, we put forward the \textit{generalized MIAD} task, a unified perspective characterized by (1) maximizing the joint use of whatever data are available for model training; (2) maximizing the usability and harnessing of such a trained model across diverse deployment settings. As the first attempt to address this, we introduce \textit{GemiAD}, a generalized MIAD framework that supports a variety of input configurations (e.g., R, P, R+P, R+T, R+P+T) in a single architecture. This is made possible by learning per-modality representations and learning to aggregate heterogeneous matching cues from whatever input modalities are in place end to end. To enhance optimization, we generate synthetic anomalies spatially aligned across images and point clouds in the feature space of training data, and derive a modality dropout scheme. Extensive experiments on two standard benchmarks, MVTec 3D-AD and Eyecandies, show that GemiAD consistently outperforms state-of-the-art methods across a variety of input configurations and evaluation conditions (e.g., full-shot single-class and multiclass learning, zero-shot cross-class and cross-dataset transfer). Code and models will be publicly available. 

---
# Acquisition-Consistent Evidence Assessment for Local Findings in Sparse-View Computed Tomography 

**Authors**: Oliver Bennett, Emily Carter, Thomas Clark, Daniel Miller  

**Link**: [PDF](https://arxiv.org/pdf/2612.19146)  

**Abstract**: \textbf{Background:} Sparse-view computed tomography (CT) can introduce spatially structured artifacts that resemble small focal abnormalities. A high-confidence image-based prediction is therefore insufficient to establish that the evidence underlying a candidate finding is stable under changes in angular sampling.
\textbf{Methods:} We develop ViewGuard, a lightweight evidence assessment framework that combines reconstruction from all acquired angles with two reconstructions from complementary interleaved angular subsets. A shared regional classifier estimates evidence within each subset, and a validation-fitted fusion model combines the full-acquisition score, subset mean, and disagreement. A separate review-priority score evaluates whether disagreement adds information beyond classifier confidence. We performed a computational study with 480 thoracic cases, including a held-out set of 80 cases, across 12, 24, and 48 projection angles.
\textbf{Results:} At 12 views, fusion achieved an AUROC of 0.922 and a Brier score of 0.111, compared with 0.920 and 0.122 for the all-acquired reconstruction classifier. At 24 and 48 views, fusion did not improve AUROC or Brier score. Adding subset disagreement to confidence did not improve selective classification at the sampled retention fractions. Paired bootstrap intervals for AUROC differences included zero at all budgets.
\textbf{Interpretation:} Complementary angular reconstructions provide an explicit representation of regional evidence stability without collecting additional projections. The findings identify conditions and limitations for evaluation across CT acquisitions. 

---
# Within Budget: Embedded mmWave Human Pose Estimation 

**Authors**: Nicole Rosi, Andreas Nicolaou, Chang Gao, Marco Zuñiga Zamalloa  

**Link**: [PDF](https://arxiv.org/pdf/2612.19145)  

**Abstract**: Millimeter-wave (mmWave) radar is increasingly used for human pose estimation (HPE) because it operates in poor lighting and captures less identifiable information than cameras. However, existing models target GPU- and CPU-based workstations that consume several tens of watts and cost hundreds of dollars. Moving HPE to microcontrollers (MCUs) would reduce cost and power consumption, enabling battery-powered deployment and keeping sensor data on-device. The key challenge is fitting the complete pipeline within MCU memory budgets. Existing models can exceed MCU flash capacity by $100\times$ and contain operators unsupported by embedded runtimes. We present mMCUPose, to our knowledge the first fully embedded mmWave HPE system, running preprocessing and inference on an MCU with 1 MB of flash and 320 KB of RAM. Starting from an established high-end HPE model, we resolve runtime incompatibilities, simplify its architecture, and redesign its temporal backbone to recover accuracy, evaluating the resulting architecture across three public datasets. We then optimize preprocessing and jointly configure the input dimensions, reducing model flash and RAM requirements by $28.4\times$ and $30.4\times$ relative to the runtime-compatible baseline. The complete MCU-side pipeline occupies 202.0 KB of flash and 246.8 KB of RAM while consuming 2.2 W. Evaluated on a newly collected dataset from seven participants, our system achieves a within-subject MPJPE of 5.16 cm, a 29.0% increase over the high-end baseline, while producing 8.7 pose estimates per second. These results demonstrate the feasibility of mmWave HPE on MCUs with roughly $30\times$ smaller model memory requirements and $40\times$ lower computing power consumption, with the reported accuracy tradeoff. 

---
# ScopeGuard: Defending Vision-Language Models against Video Jailbreaks via Temporal Scoping 

**Authors**: Jingsong Wang, Tianshi Wang, Fengling Li, Jingjing Li, Xin Li, Lei Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.19143)  

**Abstract**: Advances in video understanding broaden the applications of vision-language models (VLMs), but also expose them to jailbreak attacks through video inputs. Existing multimodal defenses face two challenges in videos. Attackers can hide a harmful request in a brief segment and use the surrounding video context to obscure it, while indiscriminate checks of local segments can lead to unnecessary refusals of legitimate requests. We observe that the visual contributions carried by attention change between query processing and response preparation, and that these changes tend to concentrate in the segments that convey the user's intended task. Based on this observation, we propose ScopeGuard, which uses contribution changes to extract variable-length video segments and jointly assesses risk from the selected segments and the full video. For uncertain cases, ScopeGuard examines the video and the model's candidate response before deciding whether to release it. Extensive experiments across four VLMs show that ScopeGuard averages over 97% defense success and offers a more favorable trade-off between safety and utility than four baseline defenses. We further demonstrate the effectiveness of temporal scoping against jailbreaks under varied video conditions. 

---
# Extreme Omnimodal Video Token Reduction via State-Space Scanning 

**Authors**: Kyeongyoon Lee, Soyun Choi, Jaehyuk Yeon, Aecheon Jung, Josep Marques, Youngeun Kim, Sungeun Hong  

**Link**: [PDF](https://arxiv.org/pdf/2612.19130)  

**Abstract**: Omni-modal large language models reason over video and audio, but they can afford only a few percent of a long video's audio-visual tokens. Yet the sounds and scenes that answer a question can lie far apart in time. Most existing methods relate audio and video only within local windows and miss such distant evidence. Methods that attend over the whole stream avoid this, but their cost grows quadratically with its length. We propose OmniMAC, a compression module that reads the interleaved audio-visual stream with a question-conditioned selective state-space scan at linear cost. Its recurrent state, however, favors recent inputs, so early evidence tends to be overlooked. Our key finding is that scoring tokens by their relevance to the question regardless of position recovers distant evidence. This position-independent relevance links audio to video more strongly than LLM attention. OmniMAC scores tokens using selective-scan parameters and splits the budget across time and modalities. With 5% of tokens, OmniMAC outperforms the compared methods overall on six benchmarks and even matches full-token accuracy on LVOmniBench. On OmniVideoBench, it also cuts prefill compute by 26.6x and latency by 2.4x compared with full tokens. 

---
# DLAMP: Dual-Length Transformer-VAE and Latent Diffusion for Multi-Objective Antimicrobial Peptide Design 

**Authors**: Anshul Chaudhary, Abhishek Verma, Ritesh Maurya  

**Link**: [PDF](https://arxiv.org/pdf/2612.19115)  

**Abstract**: Antimicrobial peptide design requires balancing goals such as activity, potency, toxicity-related properties and sequence diversity. Earlier computational work looked at methods like autoencoders, protein language models, diffusion-based generation and property-guided peptide optimization. This work combines those ideas in a framework that uses generation branches for different peptide lengths and ranks the resulting candidates according to several predicted properties. Peptides of 5-40 amino acids and 41-60 amino acids are handled separately. Candidate evaluation considers predicted activity, pMIC, hemolysis, sequence novelty and physicochemical properties. Selection is based on Pareto-based optimization, with an added rule that predicted hemolysis must not worsen compared to a defined baseline. This rule gives a way to pick candidates while balancing competing objectives. The antimicrobial peptide framework was tested through reconstruction analysis, comparisons with candidate populations, objective-space analysis, sequence novelty assessment and model-associated attribution. Across the two length groups the final population contained 1,000 computationally generated antimicrobial peptide candidates. Statistical analysis found differences in some antimicrobial peptide comparisons but the effect sizes were negligible. These results do not support a claim of improvement across all evaluated objectives. All biological properties reported were predicted computationally not measured. The antimicrobial peptide sequences should therefore be treated as candidates for investigation with independent-seed evaluation and experimental validation needed to confirm whether the antimicrobial peptide framework produces reliable improvements in antimicrobial activity, potency and safety-related properties. 

---
# Domain as a service in self-evolving ocean acoustic agents: Application and practice 

**Authors**: Cheng Chen, Hanyue Wang, Jinge Xia  

**Link**: [PDF](https://arxiv.org/pdf/2612.19114)  

**Abstract**: Open-ended ocean acoustic questions require answers supported by coordinated knowledge, models, and simulation. This Letter presents a self-evolving agent organized through domain as a service: it interprets questions, executes acoustic simulations, returns evidence-linked answers, and registers validated candidates for reuse. Real-environment cases examine Arctic half-channel propagation, seasonal western Pacific surface ducts, and reliable acoustic paths. A multipath vessel example with a 32-element bottom array yields 59/59 detections without added noise and 116.72 m tracked-range RMSE; at 15 dB per element, detection is 76.27% and RMSE is 107.53 m. The workflow unifies question answering, simulation, and evidence-governed self-updating. 

---
# Latent-Space Data Assimilation and Bias Correction via a Conditional Denoising Diffusion Probabilistic Model 

**Authors**: Emanuele Mele, Italo Epicoco, Massimo Cafaro, Angelo Coluccia, Emanuela Clementi, Alessandro Grandi, Ali Aydogdu, Andrea Cipollone, Carla Cardinali, Giovanni Conti, Paolo Oddo, Paola Nassisi, Simona Masina  

**Link**: [PDF](https://arxiv.org/pdf/2612.19106)  

**Abstract**: Data Assimilation (DA) integrates observations with the state simulated by a numerical model to obtain a more accurate estimate of the system state. Variational and ensemble Kalman methods are the standard in operational oceanography and meteorology, but are computationally expensive and require adjoint models or large ensembles. We propose a Conditional Denoising Diffusion Probabilistic Model (CDDPM), trained once on pairs of free-running ocean simulations and reanalyses and then used, without retraining, either to bias-correct the simulation (reanalysis-oriented generation) or to assimilate sparse satellite observations. Observations are injected in the latent space of the diffusion process: we show that the injection is the forward-noised version of a pointwise best linear unbiased estimate, whose weight $\lambda$ can be interpreted as a ratio of error variances, and that the reverse diffusion extends it with learned error correlations, over an amplitude set by the injection step $\bar t$. Land masking restricts noise and loss to ocean points, and an optional tail network (TN) post-processes the analysis towards gridded satellite products. Over the Mediterranean Sea at 1/24$^\circ$, on two years and against the free model (NEMO), the operational reanalysis, interpolation, learned and diffusion-based baselines, the proposed CDDPM reduces the sea surface temperature (SST) error of NEMO by 25% with the best probabilistic score, and, without salinity observations, reduces the sea surface salinity error by 16% and the error on salinity extremes by 40%, the best among the compared methods. Against these gridded products, the TN reduces the sea level anomaly error by 34-35%. 

---
# Mind the Gap: Unraveling Cross-Modal Interference and Evidence Attribution in Omni Models 

**Authors**: Wenxu Jia, Zihan Zhang, Yongbo He, Yihang Zhang, Linjun Li, Wenshi Chen, Tao Jin  

**Link**: [PDF](https://arxiv.org/pdf/2612.19105)  

**Abstract**: Omni models possess diverse perceptual capabilities, yet whether they can jointly use the evidence required by a question and distinguish it from cross-modal distractions remains insufficiently understood. To assess this ability, we introduce OEABench, a fine-grained evidence attribution benchmark comprising 5,154 questions across ten directed tasks involving visual content, speech semantics, non-speech sounds, and paralinguistic attributes. Guided by Minimal Sufficient Evidence Sets, we use controlled audiovisual composition to construct questions requiring associations between cue and answer evidence from different modalities, enabling targeted assessment of joint understanding across evidence combinations. Option provenance annotations distinguish segment-association errors, intra-modal hallucinations, and cross-modal hallucinations, extending error analysis beyond answer correctness to the content models confuse. We evaluate 17 open-weight and proprietary omni models and conduct evidence deletion and counterfactual text interventions to examine responses to missing evidence and misleading information. OEABench provides a systematic framework for assessing joint understanding and evidence attribution, revealing specific capability gaps obscured by aggregate audiovisual performance. 

---
# A BIT-TOKEN Theory of Artificial Intelligence 

**Authors**: Bo Bai  

**Link**: [PDF](https://arxiv.org/pdf/2612.19100)  

**Abstract**: Despite the successes of LLMs, the prevailing paradigm sustains itself only by ever-escalating expenditures of compute and data. This monograph advances a BIT-TOKEN Theory structured as Weaver's three levels crossed with Shannon and Kolmogorov axes. Level A reviews Classical Information Theory and its Kolmogorov dual, where the atom is the BIT and the task is to recover it. Level B opens the LLM black box with Semantic Information Theory, where the atom becomes the TOKEN and the task is to predict it. Tokens are semantic vectors on which the Transformer is a non-linear vector autoregression for next-token prediction (NTP) (B.0); directed information yields an NTP-Granger thesis, whose cost dual, token complexity, floors inference (B.1); the Attention-FFN split is optimal via the sequential information bottleneck (IB) and Fisher-Rao geometry (B.2); Attention is a first-order optimal IB encoder via Hirschfeld-Gebelein-Renyi modal decomposition and maximum entropy (B.3.1), and the FFN an approximate IB decoder whose Hopfield form exposes an Attention-FFN capacity mismatch (B.3.2); reachability is an algorithmic-threshold question (B.3.3); MoE meets the CEO problem (B.4); open problems and three cross-formalism conjectures close Level B (this http URL). B-level statements admit algorithmic duals via Solomonoff's prior and Levin complexity. Level C turns to Pragmatic Information Theory, where the task is to act and both atoms are required - tokens carry the intent, bits execute it. The decision layer is axiomatized by the Neyman-Pearson test (C.0); effectiveness fuses probabilistic prediction with logical guarantees, its specification priced in tokens (C.1); embodiment completes the action loop in a unified IB framework (C.2); and the dictionary's logical corner completes a global equivalence (this http URL). Whereas the BIT defined the Information Era, the TOKEN will define the AI Era. 

---
# Source inversion: finding sources through internal language-model representations 

**Authors**: Zitao Song, Isaac Hubbard, Alaina Hogan, Marc A. Tunnell, Surya Appana, Zhiyao Xu, Sanchay Devnath, Eric Lee, Debsindhu Bhowmik, Ramakrishnan Kannan, David F. Gleich  

**Link**: [PDF](https://arxiv.org/pdf/2612.19088)  

**Abstract**: When language models are used to predict continuations of a provided prompt, there is no natural mechanism to reference their training data directly in a response. Previous studies found that models are often capable of regenerating text from pre-training data almost verbatim when given a partial prompt, supporting the view that substantial source-specific information is retained in their weights. This finding correlates with a view of language models as building lossy compressions of their training data. We start with a simple question: if the weights encode information about training data, can we use them to identify sources? Concretely, we study how to use a model's internal representations or hidden states to recover training data sources associated with a model's response to a prompt. We investigate three transformer-based models. First, we use a simple, Llama-like model to explain our ideas. Then we scale up to OLMo-2, which is a family of open-weight models with full access to training data, along with GenSLMs (genome-scale language models) to show that this works beyond just language prediction. The key message is that the output from the transformer blocks, averaged over prompt tokens, is a useful signature for sources in pre-training data. Using these signatures, we demonstrate the ability to accurately identify source data associated with example prompts. In a benchmark of around 1M text documents, OLMo-2 7B places correct source documents among the first 10 candidates for 88.70\% of query passages. In a million-gene GenSLMs collection, a single averaged vector recovers the correct protein family for 97.3\% of query genes. Together, these results show that language models can supply compact, effective source indices from their own representations. 

---
# PoliRAG-Bench: A Multi-Domain Benchmark for Citation-Aware Retrieval-Augmented Generation in Polish 

**Authors**: Konrad Wojtasik, Stanisław Markowski, Adrian Berdowski, Krzysztof Żurawicki, Michał Rajkowski, Michał Bernacki-Janson, Marcin Oleksy, Maciej Piasecki  

**Link**: [PDF](https://arxiv.org/pdf/2612.19069)  

**Abstract**: We present a multi-domain benchmark for evaluating retrieval-augmented generation (RAG) systems in Polish, covering administrative, financial, legal, and encyclopedic domains. The benchmark provides human-annotated instances across six datasets, each equipped with annotations that enable both rule-based and LLM-as-a-Judge evaluation. Fast rule-based metrics deterministically check answer content, citations, and refusal behavior without requiring an external judge. LLM-as-a-Judge metrics assess answer correctness and conciseness, covering cases where rule-based evaluation is insufficient. We evaluate eleven language models ranging from 8B to 671B parameters and find that model size alone does not predict performance. The benchmark fills a gap in Polish RAG research as a complement to existing information retrieval and question answering benchmarks. We also provide an extensible annotation schema that can be adapted to different domains and languages, as well as flexible support for new metrics. 

---
# Minara Agent: A Finance-Native Runtime with Outcome-Gated Self-Improvement 

**Authors**: Enhao Huang, Yinghao Tang, Shuxun Wang, Pengyu Sun, Ling Cheng, Ao Wang, Chunshu Xia, Qionghong Liu, Feida Zhu, Yiming Li, Lowes Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.19065)  

**Abstract**: Financial agents connect research, artifact production, and execution across sessions. These workflows require coherent authorization, persistent context, and feedback from outcomes that emerge after a decision. We present Minara Agent, a finance-native runtime that integrates these requirements through shared tools, execution controls, and outcome-gated self-improvement. Host policy enforces permission tiers, scoped confirmation, and spending limits at tool dispatch. Volatility-ordered context preserves reusable prompt prefixes, while deferred tool loading and compaction manage long-running sessions. A persistent methodology store records quantitative rules, links their use to executed trades, and promotes newly learned rules when scored outcomes satisfy a Wilson-bound eligibility test. Budgeted multi-agent analysis supports portfolio decisions within the same runtime. We evaluate Minara, OpenClaw, Hermes, and Claude Code across seven benchmarks and three base models, covering financial reports, web research, spreadsheets, prompt-injection resistance, workspace execution, procedural skills, and terminal tasks. Minara leads FinReportBench under all three models, with composite scores of 51.3, 51.4, and 50.4. With GPT-5.6 Luna Pro, it leads BrowseComp accuracy at 66.50% and SpreadsheetBench 2 overall accuracy at 22.90%. On Terminal-Bench v2.1, it ranks in the top two under every model and first with Qwen; its GPT configuration has the lowest median latency and cost per task among the four harnesses. 

---
# BioLT: Streaming Biosignal Modeling 

**Authors**: Jinpei Han, Yuxuan Liu, Wei Tang, Louise Thwaites, David A. Clifton, Xiao Gu  

**Link**: [PDF](https://arxiv.org/pdf/2612.19056)  

**Abstract**: Clinical biosignals such as ECG, PPG, and EEG are increasingly acquired as hours-long streams from bedside monitors and wearables, yet existing analysis pipelines almost universally operate on isolated short windows of around 10 seconds and cannot process the long, irregular, frequently interrupted signals. We introduce BioLT, a streaming decoder-only framework for long-context biosignal modeling that turns any window-level feature extractor or pretrained biosignal foundation model into a streaming model. BioLT combines (i) a discontinuity-aware encoding that exposes the inter-window elapsed time as an explicit input channel, so that the decoder can learn to model these gaps as clinically meaningful information, and (ii) a fixed-size compressed memory bank supervised with cumulative summary statistics, which keeps both training and inference linear in the recording length while preserving long-range context. We evaluate on CPSC-2021, VitalDB, MC-MED, and CHB-MIT for arrhythmia, sepsis, and seizure detection and for forecasting up to 20 minutes ahead, using domain features and embeddings from six biosignal foundation models. Across 21 dataset-feature settings, BioLT achieves the highest detection AUROC in 15 and the highest 20-minute forecasting AUROC in 13 settings, and shows consistent performance gains over state-of-the-art snapshot foundation-model embeddings. These highlight the importance of modeling how streaming biosignal representations evolve over time, beyond improving window-level representations alone. 

---
# Conceptualizing the Conditions for Generative AI to Learn Implicit Knowledge -- Using the Example of Vibe Coding and Debugging 

**Authors**: Wolfgang Eppler, Clemens Ackerl, Reinhard Heil  

**Link**: [PDF](https://arxiv.org/pdf/2612.19055)  

**Abstract**: In current debates on skill shortages, generative AI (genAI) is frequently positioned as a substitute for skilled labour. This view rests on the assumption that genAI can acquire not only explicit, codified knowledge of human workers but also the implicit knowledge embedded in their everyday work practices. However, from a practice-oriented Science and Technology Studies and Technology Assessment perspective, this assumption is problematic. Implicit knowledge is not stored as a transferable resource. It is generated through situated interactions with objects and feedback from the material and social world.
This paper examines the conditions under which genAI can process implicit knowledge, using vibe coding and debugging as a case study. Vibe coding is often presented as a paradigmatic application of genAI and is expected to replace programmers or fundamentally shift the focus of their work. If this expectation holds, it provides a benchmark for assessing substitution claims in other occupations. Conversely, difficulties in replacing programmers suggest even greater challenges for the application of genAI in less formalized forms of work.
Drawing on Nonaka and Takeuchi's SECI model of knowledge dimensions and Brandom's analytical pragmatism, this paper outlines five conditions for the successful explication and transfer of implicit knowledge. It argues that strong claims about labour substitution rest on a reductive understanding of knowledge and knowledge transfer. The analysis refutes far-reaching automation narratives and highlights the need for a more differentiated division of labour between humans and machines -- one that is only beginning to take shape. 

---
# The Correlation Mirage: Benchmark Dependence Collapses for Top-Performing LLMs 

**Authors**: Raj Firke, Rajeswari Kannan  

**Link**: [PDF](https://arxiv.org/pdf/2612.19047)  

**Abstract**: Standard approaches to benchmark redundancy rely on Spearman correlation, which implicitly treats dependence as uniform across the performance spectrum. Using copula-based dependence modeling on 4,497 models (779 deduplicated models; 714 unique base-model families) from the Open LLM Leaderboard v2, we show this assumption fails dramatically: benchmark pairs correlating at rho_S > 0.73 show near-zero or reversed ranking agreement among top-performing models, with conditional Spearman reductions of up to 97% findings that hold after cluster-robust inference at the base-model-family level (>=96% bootstrap stability for two of three headline pairs, Delta BIC CIs entirely above zero). The mechanism is non-Gaussian dependence structure: 47% of benchmark pairs follow copula families with zero asymptotic tail dependence despite strong bulk association (Delta BIC up to 585), confirmed by nonparametric validation requiring no parametric assumptions. We validate across BenchPress (316 benchmarks; signal strengthens with sample size) and kensho/WILD (27 benchmarks, 65 independent-organization models; 38% Frank prevalence), and demonstrate that no scalar dependence measure Spearman, distance correlation, or mutual information can detect the tail decomposition. In plain terms: a model ranked first on one benchmark but last on another is not unusual among frontier models precisely the ones practitioners are deploying. 

---
# Neural Parametric Connectome: An Anatomically Grounded Auto-Decoder for Diffusion MRI Signal 

**Authors**: James Yu, Alexander Asturias, Bhavya R. Shah  

**Link**: [PDF](https://arxiv.org/pdf/2612.06669)  

**Abstract**: Multi-shell diffusion magnetic resonance imaging (MRI) provides information about tissue microstructure and white-matter connections, however, dense angular sampling requires multiple acquisitions and sampling methods and parameters may differ between institutions. Conventional spherical harmonic interpolation estimates the signal between measured gradient directions with fixed, predefined basis functions: it constrains what can be represented, degrades when sampling is sparse and noisy, and lacks the prior that learning across many subjects can provide. We introduce Neural Parametric Connectome (NPC), an auto-decoder trained on 1,015 Human Connectome Project (HCP) subjects to estimate diffusion MRI signal at any position, b-value and gradient direction. Each subject is represented by a 4,096-dimensional latent code and multi-resolution feature tables, fitted by optimization against the shared decoder, which can then be generalized to unseen gradient directions and test subjects. Our estimated b0-normalized diffusion signal reaches a mean squared error of 0.0064 on held-out gradient directions and 0.0067 on held-out subjects, with an angular correlation coefficient of 0.84 with the measured signal in white matter. When passed through a standard tractography pipeline, the model segments the corticospinal tract and medial lemniscus with a Dice overlap of 0.67 $\pm$ 0.04 and 0.66 $\pm$ 0.03 respectively with bundle fractional anisotropy within 3% of the reference scan, exceeding conventional methods. 

---
