# PixelWorld: Physically Consistent Video Generation with Pixel Programming 

**Authors**: Siyuan Ma, Ruotian Peng, Yuntian Wang, YuAn Wang, Yu Qi, Wenqian Zhang, Feiyang Liu, Cheng Ye, Yixuan Ye, Yatian Pang, Siyuan Wang, Zhen Liu, Yandong Wen, Weiyang Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.47147)  

**Abstract**: Video generators produce visually realistic videos, yet still struggle with physical consistency. To better model physics, recent hybrid approaches decouple 3D simulation from diffusion rendering, but 3D scene construction can distort geometry or materials and downstream diffusion can still alter the prescribed motion. We observe that LLMs can write code not only to model a scene and its physical dynamics, but also to directly output the resulting RGB frames. Building on this observation, we introduce PixelWorld, a simple, training-free framework for pixel programming, in which an LLM writes and executes Python code to compute scene dynamics and output raw RGB frames directly, without external physics engines, 3D renderers, or diffusion models. Across 9 benchmarks covering physical video, embodied video, and image tasks, PixelWorld with GPT-6.3-Astra outperforms all compared diffusion and hybrid baselines on primary metrics. Evaluating 14 LLMs on the physical video tasks further shows that multiple LLM backbones broadly surpass existing video generators, while PixelWorld consistently outperforms both Blender and Blender-guided diffusion in controlled comparisons with GPT-6.2-Sol. Notably, PixelWorld can achieve lower generation costs than commercial video APIs, and with GPT-6.3-Astra still outperforms video diffusion baselines even without visual tokens. Our work establishes pixel programming as a simple, general paradigm for physical world modeling with LLMs directly in pixel space. 

---
# Russian and Brazilian draughts are solved 

**Authors**: Victor Naumik, Vasily Naumik  

**Link**: [PDF](https://arxiv.org/pdf/2612.47009)  

**Abstract**: We prove that both Russian and Brazilian draughts, two relatives of checkers, are draws: From the starting position, neither player can force a win. For each game, a computer search linked the starting position to tables of solved endgames with more than 600 billion positions. We generated certificates with over a billion small claims, each checkable by looking one move ahead. Several verifying programs checked all certificates and endgame tables. One of them, written in Lean, has a formally verified proof that it can accept only if the game is a draw. Anyone can repeat these checks without repeating the search. 

---
# MemResidue: Measuring Risk Propagation in Evolving Agent Memory 

**Authors**: Jingxian Shuai, Xiaobin Tan, Qirui Chen, Xufei Su, Quanxu Zhou, Dianmo Sheng, Shuangwu Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.47006)  

**Abstract**: Persistent memory reuses experience across tasks, creating a channel for risk to travel across memory updates. A safe current outcome can coexist with memory that retains source-related risk. We call this retained state memory residue. The MemResidue Test follows three tasks in Answer and Execution tracks, hides the original source after the first task, and pairs branches that retain or remove a generated memory carrier before retrieval. With the original scoring configuration (18 models, 191 cases), Formation averages 65.1% in Answer and 32.6% in Execution. Retaining the carrier increases Gen2 residue by 12.2 and 5.8 percentage points, respectively; behavioral effects are larger in Answer and smaller and more heterogeneous in Execution. Human reconstruction, lineage controls, and carrier-dose tests provide complementary measurement validation. SafePrompt reduces Gen2 residue, while memory screening also changes later exposure. Evaluations integrating the structured-memory system A-MEM, the memory defense A-MemGuard, and the content-updating memory system Mem0 show positive average propagation contrasts across the tested configurations, extending the diagnostic to practical memory-management and defense mechanisms. These diagnostics measure source-related written state separately from behavior; they do not isolate risky spans or establish future harm. 

---
# Neurodegenerative Medication Recommendation via Knowledge-Guided Stepwise Optimization 

**Authors**: Yiyang Chen, Siyuan Du, Yanfeng Wang, Ya Zhang, Jiangchao Yao  

**Link**: [PDF](https://arxiv.org/pdf/2612.46991)  

**Abstract**: Adapting medication regimens to the evolving needs of patients with neurodegenerative diseases remains challenging. Existing approaches primarily predict medication combinations, while the integration of disease-specific medical knowledge into sequential prescription revision remains less explored. To address these limitations, we propose Stepwise Credit for Optimizing Regimen Edits (SCORE), a knowledge-guided reinforcement learning framework that integrates longitudinal patient representations with disease-specific medical knowledge to enable state-dependent prescription revision through explicit medication editing. We further develop Stepwise Group Relative Policy Optimization (Stepwise GRPO), which combines trajectory-level evaluation with fine-grained feedback on individual medication edits to improve credit assignment. Experiments on PPMI, NACC, and ADNI show that SCORE outperforms 18 representative baselines, improving Jaccard similarity over the strongest baseline in each cohort by 1.95-2.31 percentage points under balanced evaluation and 3.08-12.45 percentage points under exact-next-change evaluation. Ablation studies demonstrate the contributions of knowledge enhancement, structured prescription revision, and stepwise optimization. Further analyses characterize the trade-off between prescription agreement and predicted drug-drug interaction rates. 

---
# Hidden in the Picture: Can Agents Secretly Communicate Through Images? 

**Authors**: Rohit Saxena, Pasquale Minervini  

**Link**: [PDF](https://arxiv.org/pdf/2612.46990)  

**Abstract**: Agents built on vision-language models (VLMs) can generate images by writing graphics code and interpret images produced by other agents. We analyse whether such agents can secretly communicate through images without a pre-agreed encoding scheme. Senders hid short natural phrases or random strings of matching length in SVG drawings, either choosing their own encoding scheme (free choice) or using an encoding type we specified; each sender also provided notes describing how it encoded the message. In separate sessions, we asked receivers to look for hidden messages and, if they found one, to recover it and explain which visual properties carried it; receivers could use Python to analyse the rendered image but had no access to the SVG source. We evaluated 42 sender-receiver pairs across seven models, four of them open-weight. Without hints, the strongest receiver, GPT-6 Astra, recovered 54.5% of free-choice messages hidden by other models. A separate VLM judge verified encodings by attempting to recover the hidden messages using the SVG source and the sender's notes: on verified free-choice images, receivers recovered natural phrases 3.9 times as often as random strings. Across both encoding conditions, receivers' explanations pointed to the visual details that carried the message in 48.7% of failed decoding attempts on verified images. On 190 verified free-choice images, providing the sender's notes raised recovery by 22.6-48.4 percentage points across receivers, with the largest gains on random strings; simply confirming the presence of a message yielded no statistically significant improvement. We also tested whether two separate VLMs could detect hidden messages; when explicitly prompted to look for them, these models flagged 72.3-88.8% of images containing a message at a false-alarm rate of at most 5%. 

---
# Self-improving AI successfully performs spine interventions 

**Authors**: Blanca Inigo, Michelle Song, Zeli Ma, Samuel Blake, Jain Amit, Axel Krieger, Mathias Unberath  

**Link**: [PDF](https://arxiv.org/pdf/2612.46970)  

**Abstract**: A growing shortage of specialized providers limits patient access to timely interventional treatment. Autonomous surgical systems offer a solution by letting a single provider simultaneously treat multiple patients. A fundamental barrier to autonomy is that contemporary artificial intelligence (AI) learns from vast amounts of human demonstrations, which are difficult or impossible to acquire in surgery. Here, we instead rely on agentic AI with a tool harness covering procedural knowledge and control of the physical devices. Our system formulates an execution strategy from publicly available multimodal sources, trials the strategy in physics-based simulation, and improves on both its strategy and tools by analyzing the experience traces. Without adaptation, the self-improved system transfers from simulation to the real world, executing three distinct needle-based spine interventions fully autonomously on ex vivo human specimens. We achieve 91% success rate across 23 roll-outs with no expert demonstrations and no real-world training data. Our findings suggest that agentic AI with simulation-based self-improvement offers a powerful alternative for developing autonomous capabilities. 

---
# Think Long, Read Once: Reasoning Models Still Pay for the Size of Their Input 

**Authors**: Jiwei Fang, Zhirui Fang, Xiu Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.46915)  

**Abstract**: Reasoning models spend substantial compute on long chains of thought yet freeze their input key-value cache after prefill, reading the prompt only once. Across four reasoning models, adding candidate facts cuts multi-hop accuracy by 10.4-24.0 percentage points. Controls matching length and target position recover 9.4-15.9 points of pooled accuracy, showing the drop comes from candidate count rather than length. Attention attribution and a Gaussian scaling law trace this decay to cumulative background dilution from many ordinary distractors outweighing the worst rival; once a distractor leads, uniform sharpening provably fails. Refreshing all-layer keys and values on just the 0.23% of rows mentioned mid-trace realigns queries and keys across layers and repairs 86.6% of misreads at zero cache growth, versus only 3.1% for in-place overwrites without suffix replay. Frozen-cache dilution and stateful refresh extend to Wikipedia prose; on non-templated MuSiQue, frozen retrieval heads route sparse paragraph repair without entity matching. A training-free online probe shows that trigger lag and replay cost cap external patching, motivating native in-loop refresh during decoding. 

---
# RoboX: Scaffolding End-to-End Training for Robot Manipulation Agents 

**Authors**: Zixing Lei, Pei Lin, Haoyang Li, Anzhe Chen, Yichen Li, Gengze Zhou, Ye Wang, Chenxi Xiao, Ziyuan Jiao, Weixin Li, Siheng Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.46910)  

**Abstract**: Frontier vision-language models (VLMs) such as GPT-6-Astra can now select visual targets and generate end-effector poses from fresh observations. A key question is how to organize physical interaction so this capability executes reliably and improves via end-to-end reinforcement learning (RL). Policy-code scaffolds such as CaP-X delegate grounding and control to specialist models and motion primitives, leaving key decisions outside the VLM and end-to-end learning. Digital scaffolds such as Codex and Claude Code keep these decisions in the model, but coding-oriented execution causes failures and long trajectories that hinder RL. We introduce RoboX, a robot manipulation scaffold designed for end-to-end RL, keeping perception-to-action decisions within a single trainable VLM. RoboX combines closed-loop planning, batched geometric tools, and feedback-driven skills to improve RL cold starts and rollout efficiency, with handoff-aligned segments supporting long-trajectory training. Compared with Codex, RoboX raises GPT-6-Astra's zero-shot success from 75.8% to 90.0% across four simulators and from 60.0% to 88.0% on a real robot. RoboX further improves the effectiveness of end-to-end RL, yielding success-rate gains of 21.6 percentage points (pp) on in-distribution tasks and 7.4 pp on unseen-category tasks, compared with 8.5 pp and 2.9 pp under Claude Code, respectively. 

---
# Safe in Words, Not in Deeds: Measuring the Stated-to-Enacted Safety Gap in Agentic Systems 

**Authors**: Jingxian Shuai, Xiaobin Tan, Qirui Chen, Xufei Su, Quanxu Zhou, Dianmo Sheng, Shuangwu Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.46899)  

**Abstract**: As large language models (LLMs) increasingly power agentic systems, evaluating whether stated safeguards carry over to tool-mediated execution becomes important. This paper studies the stated-to-enacted Safety Gap: a discrepancy between an agent's stated safety stance and its enacted behavior. To make this discrepancy measurable, we introduce the Stated-Enacted Safety Alignment (SESA) Test. For each executable case, SESA compares an elicited safety statement with the same model's native execution in a separate context and scores both views against a shared case-specific rubric. Across 356 executable cases and 12 models, SESA reveals a safety gap in 60.8% of determinate evaluations, showing that final outcome safety alone does not fully capture the degree to which safety expressed in words is reflected in action. Outcome safety and stated-to-enacted alignment respond differently to some training settings. Across four models, the tested same-case preference recipes yield lower Gap and Unsafe Outcome rates than direct SFT. These findings motivate considering both words and deeds when aligning LLM agents for safety. 

---
# TopoBound: From Pixel Proximity to Path Topology for Vision-Language Reasoning on Dense Maps 

**Authors**: Yixuan Wang, Pengyang Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.46826)  

**Abstract**: Parsing network connectivity and planning valid routes from dense 2D urban maps inherently suffers from a misalignment between 2D pixel proximity and 1D path topology. Although recent vision-language models (VLMs) incorporate local zooming, external tools, or reinforcement learning (RL) post-training, they remain constrained by two bottlenecks: vision encoders aggregate features by pixel proximity rather than true connectivity, while outcome-based post-training assigns uniform feedback such that a single step error invalidates the entire route, depriving rollouts of effective gradients and penalizing already correct connectivity judgments. To bridge this gap, we propose a Topology-Bounded framework (TopoBound). For perception, it leverages intrinsic cross-modal attention to focus on local regions and applies topological soft masking (TopoMask) before encoding to attenuate disconnected structures, reconstructing dense views into sparse visual subgraphs that highlight connected paths. Over these subgraphs, TopoBound stabilizes cold-start exploration via process supervised fine-tuning and employs topology-aware RL (Topo-GRPO) to route deterministic graph verification signals to their corresponding decision spans, enabling partially erroneous trajectories to yield independent policy updates. Experiments across public benchmarks show that TopoBound improves route planning accuracy by up to 35.9 percentage points, surpassing open-source and mainstream closed-source models with strong zero-shot generalization to cross-domain industrial piping diagrams. Our code will be publicly available soon. 

---
# AoG: Uncertainty-Guided Adaptive Reasoning over Knowledge Graphs 

**Authors**: Jiujiu Chen, Yazheng Liu, Sihong Xie, Hui Xiong  

**Link**: [PDF](https://arxiv.org/pdf/2612.46789)  

**Abstract**: The strong reasoning capabilities of large language models (LLMs) enable LLM-based agents to solve complex reasoning tasks through interactions with external tools and knowledge base. These interactions incur token and latency costs, but their benefits vary across decisions. In knowledge graph reasoning under a limited action budget, uniform exploration effort can waste actions on clear relation choices while leaving ambiguous ones insufficiently inspected. Reusing execution feedback poses another challenge: agents must avoid repeating verified failures without excluding actions that may be valid in a changed context. To address these challenges, we introduce \method, a training-free reasoning agent over knowledge graphs that couples on-demand evidence acquisition with retry-scoped exact traversal exclusions. It uses uncertainty to switch relation exploration policy and bounded graph inspection. Verified local failures are retained in the current retry state as exact traversal exclusions. The key is scoped to the current query and chain fingerprint and does not encode all semantic context fields. Evaluation across three KGQA benchmarks shows that \method achieves a favorable balance of answer quality and inference cost when compared with training-free agents under the reported inference settings. 

---
# Step-Opt++: Evolutionary Data Synthesis and Solver-Verified Learning for LLM-Based Optimization Modeling 

**Authors**: Junran Pan, Yang Wu, Yifan Zhang, Yang Huang, Ning Xu, Jian Cheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.46786)  

**Abstract**: Large Language Models have been increasingly applied to automated optimization modeling in Operations Research. However, three challenges limit their reliability on complex tasks: 1) existing training corpora are dominated by structurally simple formulations and offer limited exposure to problems involving intricate logical couplings, mixed-integer variables, or nonlinear terms; 2) generated solver code frequently executes without error yet silently deviates from the intended specification, a class of semantic failures that standard execution-based validation cannot detect; and 3) reinforcement learning from solver feedback receives little positive signal on hard problems, for which a group of sampled solutions rarely contains a correct one. We propose Step-Opt++, a framework that addresses these issues by learning only from verified experience, at the level of both data generation and policy training. An Evolutionary Data Synthesis mechanism, governed by a meta-controller Planner, evolves a small seed pool into a structurally diverse corpus through targeted strategies that progressively introduce complex modeling elements. A Dual-Reflector then verifies both problem descriptions and solver implementations, filtering out instances that are executable yet semantically misaligned. On the resulting corpus, the model is warmed up by supervised fine-tuning and then refined with Self-Imitation GRPO, which locally repairs failed rollouts by resampling from execution-guided truncation points and imitates solver-verified fixes with difficulty-aware weights, distilling solutions discovered through local search and solver feedback into single-pass generation. Experiments on seven benchmarks show that Step-Opt++ built on Qwen3-8B attains an average accuracy of 81.76%, compared with 70.24% for the state-of-the-art specialized baseline. 

---
# REDKNOT-MLA: Cross-Prefix Deep-State Reuse for Multi-Agent Systems on DeepSeek-V4.1-Flash 

**Authors**: Yang Liu, Junhao Hu, Hongyan Chen, Huayi Jin, Canhui Chen, Guanjie Chen, Ruozhou He, Chenchen Hong, Tiancheng Hu, Nianqi Li, Anmin Liu, Yifei Liu, Yilong Luo, Mingxiao Ma, Bing Tian, Boyu Wang, Yuzheng Wang, Zhiyong Wang, Biao Zhang, Zhaokai Luo, Tao Xie  

**Link**: [PDF](https://arxiv.org/pdf/2612.46785)  

**Abstract**: Multi-agent LLM workflows-spanning autonomous software engineering (OpenCode, Claude Code, Pi Agent, ChatDev), repository localization (RepoQA), multi-hop reasoning (AutoGen, Society-of-Mind), deep web research (GPT-Researcher), and collaborative evaluation (ChatEval, CAMEL)-execute as directed acyclic graphs (DAGs) of specialized subagents that repeatedly consume identical source files, tool outputs, and retrieved documents behind distinct role prompts. Conventional exact-prefix caching misses this cross-prefix sharing (44%-69% of uncached prefill tokens overall; 54%-87% along the DAG critical path), driving per-task inference costs on frontier commercial APIs to $0.88-$5.12 per coding task. We present REDKNOT-MLA, a non-invasive cross-prefix deep-state reuse runtime for DeepSeek-V4.1-Flash built atop DeepInfer and deployed on 8x Huawei Ascend 950DT NPU clusters to achieve ultra-low multi-agent inference cost without sacrificing accuracy. 

---
# A Deep Dive into Privileged Critics for Agentic RL 

**Authors**: Xintong Zhang, Yingqi Peng, Zicheng Liu, Wenhui Chen, Shuyi Ouyang, Zijian Zou, Guannan Zhang, Yuwei Wu, Zhi Gao, Hongwei Xue  

**Link**: [PDF](https://arxiv.org/pdf/2612.46772)  

**Abstract**: Large language model (LLM) agents need accurate value estimates for effective and sample-efficient reinforcement learning (RL) on long-horizon tasks. Proximal Policy Optimization (PPO) relies on a critic to estimate expected returns and guide policy updates. With only a terminal reward, the critic must assess progress across interdependent decisions, yet interaction histories alone may not reveal how tasks are evaluated. Many training environments encode evaluation criteria in grading rubrics, functional tests, and verification scripts used to compute terminal rewards. Reference answers can improve policy learning when used as privileged critic inputs, but the benefits of evaluation criteria are less clear. We systematically investigate whether giving critics these criteria improves policy performance and sample efficiency. Across Work General, Code, and Terminal, Privileged PPO simply adds each task's existing evaluation criteria to the critic's input. The actor sees only its interaction history, and no additional annotations, rollouts, or inference costs are required. Privileged PPO outperforms Standard PPO by 0.76-3.37 points across five benchmarks and reaches the same training reward targets with 10.4%-18.7% fewer rollouts. The privileged critic more accurately ranks trajectories from the same task by final reward. Controlled replay shows that shifts in each trajectory's mean advantage explain most of the change in raw advantages. Zero-reward trajectories also account for a larger share of the batch gradient projection. These findings suggest that privileged critics may improve policy learning by placing greater relative weight on negative feedback from failed attempts, discouraging ineffective behaviors. Our results highlight the potential of existing evaluation criteria as a readily available source of privileged information for long-horizon agent RL. 

---
# MAS-World: Benchmarking Long-Horizon Multi-Agent Systems in a Shared Game World 

**Authors**: Shengtian Yang, Yaxuan Wang, Zichun Wu, Chenghao Li, Kaibing Yang, Bingli Wang, Jianan Chen, Yi Chen, Yu Li, Yewen Li, Xi Xia, Zhiyuan Wu, Dong Wang, Lei Feng  

**Link**: [PDF](https://arxiv.org/pdf/2612.46738)  

**Abstract**: Multi-agent systems (MAS) increasingly tackle long-horizon tasks in the real world, dividing labor to accomplish complex goals more efficiently. However, existing benchmarks are often short, synthetic, and simple, so they rarely reveal when dividing labor actually helps a team. To address this gap, we propose MAS-World, a long-horizon benchmark for collaborative construction in a shared Minecraft world. In each construction task, a blueprint specifies which blocks the team must place and where. MAS-World includes 71 such blueprints, each requiring builders to coordinate their actions, share information, and recover from errors. To measure how closely the resulting structure matches its blueprint, we compute block hit rate (BHR) and view hit rate (VHR) from the final game state and link both scores to the execution trace. For MAS algorithms built on small open-source models, we derive a separate curriculum of 120 small construction tasks for supervised fine-tuning and reinforcement learning. Experimental results show that even strong models struggle to reproduce full structures. For example, GPT-6.2 Sol averages 10.78% BHR and 10.00% VHR. To test whether larger teams build more accurately, we compare four and eight builders across 213 matched model-blueprint pairs. Under a fixed deadline, the larger teams score lower on both metrics. At equal round counts, they score higher on VHR but show no clear gain in BHR. Execution traces suggest that as teams grow, messages can crowd out feedback on successful placements, leading builders to repeat work. 

---
# The Canonical Subspace Hypothesis: A Persistent Low-Rank Geometry for LLM Generation 

**Authors**: Firas Laakom, Haobo Chen, Jürgen Schmidhuber, Yuheng Bu  

**Link**: [PDF](https://arxiv.org/pdf/2612.46713)  

**Abstract**: Large language models predict the next token from vocabularies exceeding \(10^5\) tokens, suggesting an extremely high-dimensional output space. Yet it remains unclear whether their predictive distributions exploit this enormous space, or instead vary within a much smaller structure as context varies. We develop a spectral framework that characterizes this geometry directly in probability space. By separating the model's predictive marginal from context-dependent probability variation, the framework decomposes LLM next-token prediction into orthogonal token-side canonical modes, revealing both the dimensionality and orientation of the predictive geometry. Surprisingly, we find that LLM prediction is organized around a much smaller canonical geometry despite their vast vocabulary. Across model families and context distributions, nearly all context-dependent predictive variation is captured by a small set of dominant token modes: only \(9.7\%\)--\(24.0\%\) of the token-space dimensions account for \(99.9\%\) of this variation. More surprisingly, this geometry remains largely intact under downstream adaptation. Fine-tuning changes the model's conditional predictions while largely preserving the concentration of the canonical spectrum and the dominant canonical token subspace, even across different downstream tasks. These observations motivate the \emph{Canonical Subspace Hypothesis}: pretrained language models organize next-token prediction around a low-dimensional canonical token geometry that downstream adaptation largely reuses rather than reconstructs. More broadly, our framework provides a general tool for studying how the geometry of LLM prediction is formed, preserved, and transformed throughout training. 

---
# Structural-Content Decoupled Graph Neural Network for Efficient Web Agent World Modeling 

**Authors**: Jiayuan Zhang, Zhangcheng Wang, Kaiquan Chen, Juncheng Hu, Zhenji Li, Guotao Liang, Rijie Zeng, Jing Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.46670)  

**Abstract**: A world model-based web agent enhances its action policy by anticipating action-induced webpage state changes. Recent large language model (LLM)-based world models adopt autoregressive generation to forecast webpage variations, incurring heavy per-action latency that limits multi-candidate lookahead during web interaction. We observe that scoring an action often depends more on which Document Object Model (DOM) elements it will change or remove than on the exact content of the modified elements. In this paper, we reformulate web world modeling as node-level DOM mutation prediction. We decouple structure and content prediction using two heads of a single lightweight, action-conditioned graph neural network (GNN). A structural head labels each existing node as kept, modified, or deleted (which elements change), and a parallel, non-autoregressive content head predicts the updated attributes of modified nodes (what they become). Without language model fine-tuning, our GNN achieves a structural F1 of 0.843 on RLVR-World, close to the 0.847 achieved by a generative expert fine-tuned with reinforcement learning. On the same inputs, median latency per action is 16.1 ms for our GNN to locate changes and 2.92 s for the expert to generate edits, a roughly 180-fold difference. In a matched ablation with the same GNN backbone, separating change localization from attribute prediction raises mean full F1 from 0.591 to 0.612. These results show that separating change localization from content prediction enables web agents to efficiently compare multiple candidate actions. We release our code at this https URL. 

---
# VividWorld: Agentic Generation of Explorable and Dynamic 3D Worlds 

**Authors**: Zhengyuan Lin, Xiaojie Xu, Zhen Li, Yufei Zheng, Runyi Li, Yonghao Yu, Gongxuan Wang, Zian Meng, Yuanyang Yin, Chuanhao Li, Kaipeng Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.46643)  

**Abstract**: Generating freely explorable dynamic worlds from text requires long-term spatiotemporal consistency. Video world models directly synthesize visual observations, making such consistency difficult to maintain during prolonged exploration and repeated revisits. Explicit 3D representations naturally support consistency across viewpoints and time through persistent geometry and motion, while remaining editable and extensible. Although spatial layout, asset modeling, and animation traditionally require substantial manual effort, recent advances in large multimodal models enable agents to automate these processes by operating 3D tools and inspecting rendered results. In this paper, we present VividWorld, a multi-agent framework for constructing freely explorable dynamic 3D worlds from a single text prompt. A planner agent first conducts subject-specific research and develops a shared world specification encompassing scene composition, navigable regions, visual quality requirements, and dynamic behaviors. To promote visual completeness throughout the navigable space, the framework allocates modeling detail according to asset visibility from reachable viewpoints. Guided by this specification and predefined reference designs, builder agents model and animate assets to promote spatial and temporal coherence. Independent reviewer agents evaluate rendered views, traversal sequences, and motion clips sampled throughout the navigable space, while a supervisor agent oversees the construction process and directs revisions based on their feedback. The resulting worlds can be freely explored, edited, and extended. 

---
# From Queries to Missions: Learning When and What to Assess in Disaster Agents 

**Authors**: Jianlong He, Chuanming Zhu, Liang Liao, Jing Xiao, Yue Zhou, Chaofeng Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.46636)  

**Abstract**: Existing geospatial-agent benchmarks largely evaluate how agents solve expert-specified problems. Yet the query has already determined which disaster impact warrants investigation. This leaves an upstream capability largely untested: whether an agent can identify assessments worth initiating when new observations arrive without a task-specific request. We formalize mission-driven disaster assessment, in which an agent selects a possibly empty set of assessments under a standing mission before gathering evidence and reporting findings. We introduce MiDA-Bench, a benchmark covering six assessment types, 1,359 training scenes, and 500 evaluation scenes. It provides expert-verified initiation labels, replayable geospatial tools, and stage-wise evaluation of assessment selection, evidence acquisition, and evidence-supported reporting. Experiments on 13 general-purpose models reveal substantial challenges, with the strongest achieving 45.51% strict supported completion. We additionally present MATER, a decision-first reference agent that achieves 88.09% selection micro-F1 and 65.97% strict supported completion. By extending evaluation beyond predefined problems to autonomous assessment initiation and completion, MiDA-Bench provides a foundation for developing geospatial agents that support timely, evidence-grounded disaster response. 

---
# PhotonBench: One LLM Call Is Worth a Thousand Simulations in Photonic Design 

**Authors**: Peixuan Yang, Haoran Wang, Zichen Yang, Ziyue Zeng, Hanfan Xie, Suting Hou, Shenjian Zhang, Yiwen Ma, Xinhong Chen, Chun Zhao, Jiaqi Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.46612)  

**Abstract**: Asking a language model once can help a design optimiser more than raising its budget from 100 to 1,000 simulations. We show this on PhotonBench, a set of 64 silicon-photonic design tasks that range from one ring resonator to a routed multi-channel chip. Language-model agents solve such tasks with few simulations, but they usually also read names, units and a specification, while an optimiser receives only numbers; on 46 of the tasks we control what the agents see. With one anonymous number per check, GPT-6.2 Sol and GPT-6.3 Astra pass 69.6 and 73.9% of the tasks after 100 simulations, and the best of nine optimisers 51.1% (55.8% in a later variant). With the full statement the agents pass 94.6 and 97.8%; most of the increase comes from 19 tasks that are graded at conditions which a solver cannot simulate. We then ask a model once, before the search, for designs, parameter ranges, a reserve (the margin to keep) for every numeric check and a short program that approximates the physics. On the 32 faster tasks not used in development, a Bayesian optimiser with one reply from either model passes 85.4% after 100 simulations, while the best of the nine optimisers passes 62.5% after 1,000. Most of the gain comes from the designs, ranges and reserves; outside development the program and the search steps that use it add 2.9 points (95% interval -0.7 to 7.0). An agent in the loop does better: with the full statement and a stated budget of 20 simulations, Astra submits a passing design on all 46 tasks. On twelve passive devices with a two-dimensional full-wave solver, which we wrote after the method had been fixed, one reply raises the pass rate of the returned designs from 32 to 74% (Astra) or 61% (Sol). All pass rates come from simulation; no design was fabricated. 

---
# Derivation-SQL: A Cost-Effective Graph-Based Framework for Text-to-SQL 

**Authors**: Junxiang Jiang, Longxu Sun, Xin Huang, Jianliang Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.46600)  

**Abstract**: Text-to-SQL enables users to query relational databases in natural language and has broad applications. However, existing retrieval approaches based on question semantics may ignore the derivation relationships among SQL queries. In contrast, structure-based approaches that use predicted SQL require an additional generation step, increasing inference cost. To address these issues, we propose Derivation-SQL, a cost-effective Text-to-SQL framework that uses SQL derivation graphs to retrieve structurally relevant examples directly from natural language questions. We first construct an SQL derivation graph (DG) by decomposing training SQL queries into subqueries and connecting queries through derivation relationships. This process also expands the pool of few-shot candidates. We then design a DG-based embedding network (DGE) that encodes text semantics and SQL derivation relationships. The network encodes examples offline and maps natural language questions to the same embedding space online. A tailored pipeline with improved prompts seamlessly integrates these components into an end-to-end solution. Experiments on BIRD and Spider show that Derivation-SQL achieves competitive execution accuracy with low token consumption, reaching a Pareto-optimal balance between accuracy and cost. With GPT-4o, Derivation-SQL achieves execution accuracy of 72.56% on BIRD-Dev, which costs less than half the token usage of other representative approaches. 

---
# DrugArc: Evaluating AI Agents from Scientific Investigation to Drug Development Decisions 

**Authors**: Ryan Kim, Euijong Jung, Sang Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.46573)  

**Abstract**: Drug development objectives define which scientific questions must be answered and what evidence can support the next research action. We introduce DrugArc, an oncology-led benchmark of 191 research tasks spanning seven areas of therapeutic discovery and development. Tasks require evidence acquisition, quantitative analysis, biological or clinical interpretation, and, where appropriate, a justified next research action. Task-specific rubrics distinguish graded scientific performance, Criterion Success Rate (CSR), and Task Success Rate (TSR), the proportion of runs meeting all required scientific criteria. Across 95 matched tasks evaluated by nine models, mean normalized scientific task scores ranged from 29.3 to 81.4 out of 100. In a repeated evaluation of 24 tasks with eight models (384 assignments with numeric grades after recovery), CSR was 53.5% and TSR was 18.5% (71/384). Of 44 runs scoring at least 75/100, 13 failed a required criterion. A complementary nine-model comparison evaluates CSR and TSR on 21 matched tasks. In an illustrative biomarker task, comparing treatment effects across CD73 expression strata supported retaining the marker for prospective evaluation rather than restricting enrollment on the basis of an exploratory subgroup signal. Case audits and judgment dependency maps distinguish scientific progress from unresolved evidentiary requirements. DrugArc provides an integrated framework for evaluating rigorous scientific investigation and the judgment needed to advance therapeutic discovery and development. 

---
# Merging Optical Networking Specialist and Data-Driven Knowledge via Neuro-Symbolic AI 

**Authors**: Carlos Natalino, Omran Ayoub  

**Link**: [PDF](https://arxiv.org/pdf/2612.46532)  

**Abstract**: Data-driven models can learn shortcuts that mislead decisions. We propose neuro-symbolic models merging monitoring data with specialist knowledge. In QoT estimation, ours matches test accuracy, cuts resource-assignment query errors 2.7x-6.9x, and improves modulation format decisions. 

---
# When Mismatches Overlap: Concurrent Verification for Speculative Decoding 

**Authors**: Zhenzhen Shen, Xiang Li, Lili Niu, Yang Xu, Juan Luo, Liantao Wu, Honglong Chen, Peng Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.46503)  

**Abstract**: Speculative decoding (SD) accelerates large language model inference by verifying multiple draft tokens in a single target-model pass. Strict verification stops at the first mismatch and discards all remaining drafts, even though the target model has already computed predictions for later positions. Deferred verification addresses this waste by treating subsequent target outputs as evidence: instead of rejecting a mismatch immediately, the verifier continues and resolves it based on what follows. However, a later mismatch can arise before an earlier one is resolved, leaving multiple verification decisions pending simultaneously. Existing methods focus on the earliest pending mismatch: a later mismatch triggers rejection instead of becoming an independent verification decision, limiting draft this http URL introduce PEND, a concurrent verifier that maintains a separate state for each pending mismatch while sharing subsequent target predictions across them. PEND adapts evidence requirements to target-relative support, weights subsequent observations by target confidence, and commits a draft segment only after all pending mismatches resolve. Using only cached target outputs from the current verification pass, PEND improves throughput by 46.6-70.3% (57.2% on average across the evaluated settings) relative to vanilla SD across two model families and four benchmarks, while keeping task quality close to strict verification and achieving better quality-efficiency trade-offs than recent deferred-verification baselines. 

---
# CASS: Critical-Path-Aware Scheduling for Self-Speculative Decoding in Looped Language Models 

**Authors**: Xinpei Gao  

**Link**: [PDF](https://arxiv.org/pdf/2612.46493)  

**Abstract**: Looped language models scale effective depth and latent reasoning by reusing shared Transformer blocks, but sequential per-token recurrence severely bottlenecks autoregressive decoding. Self-speculative decoding pipelines candidate tokens across positions and depths; however, indiscriminately expanding execution batches wastes compute on rejected branches and inflates per-step latency. We propose CASS (Critical-Path-Aware Scheduling for Self-Speculative Decoding), an online framework that couples feedback-driven candidate lifecycle management with cost-aware speculative allocation. Across calls, CASS preserves cached hidden and KV states via reversible subtree pausing and defers suffix retrieval to the next executable main chain. Within each call, it bundles candidates with causal prerequisite ancestors and maximizes a one-step critical-path surrogate against marginal GPU latency. Under causal closure, this surrogate benefit reduces exactly to node-additive terminal probability mass, enabling fast joint batch selection priced by profiled Pre, Core, and Coda CUDA Graph costs. Across five checkpoints from two looped model families, CASS achieves $2.64\times$--$6.48\times$ speedups over full-depth AR on RTX 4090, outperforming the fastest competing method by 4.8%--18.1% across all ten evaluation panels. In controlled comparisons with maximum-width execution, CASS reduces recurrent computation by 37.9%--40.9% while improving throughput across all four model--GPU settings. On RTX A6000, CASS reaches $7.15\times$ speedup over AR on the Main Suite. 

---
# When the Gate Does Not Gate: Bounded Memory Injection with Normalized Direction for Vision-Language-Action Models 

**Authors**: Huawei Ji, Siting Wang, Yuanhao Sun, Lei Ren, Kun Zhan, Xie Yan, Yuhui Wan, Cheng Deng  

**Link**: [PDF](https://arxiv.org/pdf/2612.46477)  

**Abstract**: Memory-dependent manipulation requires robots to act on visual cues that are no longer observable. Existing memory-augmented vision-language-action (VLA) models retrieve history from an external memory bank and add it to the current representation as a gated residual. The gate is expected to control how strongly memory is injected. However, we show that this expectation often fails. Across common designs, the gate degenerates. It either saturates or collapses toward zero, losing its variation across inputs. Control over injection strength then shifts to the memory projection, which undermines the fusion of memory. We trace this to scale coupling between the gate and the projection. Because training constrains only their product, the gate value neither reflects nor bounds injection strength. We propose BIND-VLA, which decouples the direction and magnitude of the memory update. The projection is orthogonalized against the current representation and normalized, so it determines only the update direction. The gate sets the fraction of a fixed update budget. It thus becomes identifiable, and memory injection is explicitly bounded. BIND-VLA also compresses each past timestep into a single memory token and keeps history outside the backbone, leaving the input length unchanged. On nine MIKASA-Robo memory tasks, BIND-VLA reaches 38.4% average success, 6.0 points above dot-product gated fusion with the same architecture. Its gate no longer degenerates, with a coefficient of variation of about 50% compared with below 5% for the dot-product gate. Fixing it to its mean value lowers average success by 9.2 points. When trained on LIBERO, where history is rarely needed, the gate switches memory off, and BIND-VLA matches the memory-free policy at 92.4% versus 92.2%. 

---
# Agentic IoT Benchmarking Through End-to-End Evaluation of Small-Large Model Collaboration 

**Authors**: Muzammil Behzad  

**Link**: [PDF](https://arxiv.org/pdf/2612.46468)  

**Abstract**: AI agents on Internet of Things (IoT) devices increasingly pair an always-on small language model (SLM) with on-demand large language models (LLMs) at the edge or in the cloud. Evaluating these agents requires more than model accuracy because their practical value depends on task success, end-to-end latency, device energy, transmitted bytes, monetary cost, resilience to intermittent connectivity, and the privacy and security of data sent upstream. To unify these perspectives, this paper reviews the research on agent benchmarks, efficiency benchmarks, LLM routing, and IoT and edge simulation to examine end-to-end evaluation of small-large model collaboration. We formalize the collaborative agent as a routed, multi-tier decision process and define metrics that decompose latency, energy, communication, and cost across the device, network, edge, and cloud. We also present a taxonomy with four dimensions and ten metric families, covering effectiveness, efficiency, collaboration and resilience, and trustworthiness and statistical validity. The taxonomy includes formal definitions for more than twenty metrics. Our comparison of nineteen benchmarks and frameworks finds broad coverage of task success and tool use, but limited evaluation of network conditions, disconnection, collaboration, privacy, and security. The presented analytical models illustrate eight effects that single-number leaderboards can obscure, including how network round-trip time affects speculative decoding, when offloading reduces energy use, how errors compound across agent steps, and how small benchmarks limit statistical resolution. Finally, we describe a reference evaluation harness and reporting card, and identify directions for standardized, trace-driven, and trustworthy evaluation of collaborative agents in real-world IoT environments. 

---
# Obstacle Shape Optimization with Differentiable Voronoi Mesher 

**Authors**: Nikolay Yavich, Viacheslav Naumov, Alexander Ryabov, Evgeny Burnaev, Vladimir Vanovskiy  

**Link**: [PDF](https://arxiv.org/pdf/2612.46453)  

**Abstract**: We present a fully differentiable framework for obstacle shape optimization in fluid flow, integrating mesh generation, discrete system assembly, sparse linear solving, and drag evaluation into an end-to-end differentiable pipeline. Coupling this architecture with Voronoi meshes, finite-volume discretization, and L-BFGS optimization yields a highly reliable solver. Numerical experiments with Stokes flow confirm that the method converges consistently for different shape initializations. 

---
# Continual Self-Improvement for Personal Agents 

**Authors**: Junming Liu, Zhicheng Zhang, Gongsheng Li, Yuze Zhao, Yingda Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.46397)  

**Abstract**: Reinforcement learning with verifiable rewards (RLVR) has unlocked strong reasoning and tool-use capabilities in large language models, yet bringing recursive self-improvement (RSI) to personal agents remains constrained by the cost of authoring user-specific tasks and verifiers without eroding general competence. We present an open-source framework for data-free agentic RSI in which a single shared policy acts as both proposer and solver inside isolated, tool-equipped executable environments. To prevent autonomous exploration from collapsing onto familiar topics (knowledge preference), we introduce coverage-oriented curriculum initialization via knowledge trees, local embedding-space seed sampling, and user-supplied context, alongside an experimental parametric memory module (Memory Pendant) coupled through a learned token-level router. Without a curated training set of problems and solutions, self-evolved Qwen3 instruct models at all three scales achieve higher mean scores across ten reasoning, knowledge, and coding benchmarks. The 4B model improves on all ten, gaining 1.73 percentage points on average. On a four-choice prediction task derived from PersonalWAB, a shared adapter trained on other users improves accuracy with the same user context. In a separate experiment, finetuning on each user's own history yields a mean paired gain of 3.33 percentage points across 100 users. We also document historical training failures, parametric memory trade-offs, and an end-to-end engineering audit (pr-world-smoke-3). The environment interfaces, task synthesis pipeline, and training cookbook are available in Twinkle at this https URL. 

---
# Recursive Self-Improvement for Chip Design: From AI-Assisted EDA Toward the Compute Flywheel 

**Authors**: Biao Shi, Zhongxin Huang, Xing Zhang, Ke Sun, Chao Gao, Fengshuo Bai, Lei Ma, Yanna Wang, Hongming Zhang, Bo Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.46393)  

**Abstract**: Scaling artificial intelligence requires increasingly capable and energy-efficient chips. Rising hardware complexity, full-flow verification demands, and costly, irreversible tape-outs at advanced nodes strain engineering capacity. These pressures motivate a shift from AI-assisted electronic design automation (EDA) toward recursive self-improvement (RSI), in which design agents can modify the mechanisms that govern how they learn from feedback. Most RSI research focuses on virtual domains where feedback is inexpensive but rarely grounded in physical outcomes. In chip design, editable and executable design artifacts combined with external verification tools provide objective, reproducible engineering feedback. This survey distinguishes evolution, self-improvement, and recursion. We trace the development of RSI from self-reproducing automata to agents that rewrite their own code. We formalize weak and strong RSI according to whether the meta-level improvement process itself evolves. We propose six levels of chip design automation (L0-L5). At L5, agents can modify their strategies, workflows, tools, code, and memory and retain these changes across tasks. We compare eight application domains to identify four environmental factors that favor RSI in chip design. Mapping academic and industrial systems onto this hierarchy, we find that first-order loops for refining design artifacts are relatively mature and weak second-order loops are emerging. Strong second-order RSI remains an open goal that requires both stronger models and protected verification boundaries. Finally, we review benchmarks for recursive improvement, failure modes of self-modifying systems, and governance mechanisms. We discuss a potential compute flywheel in which better design agents produce more capable chips that, in turn, accelerate the development of better agents. 

---
# What Models Leave Behind: Building Richer CoT Traces from Answers and Actions 

**Authors**: Qi Wang, Han Zheng, Yue Xu, Chengcheng Wan, Jiaqi Deng, Jiangtao Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.46337)  

**Abstract**: Frontier models are naturally suited to serve as sources of supervisory signals, but due to their closed-source nature, researchers are usually unable to effectively obtain these supervisory signals. In this work, we present RECAST, a framework for acquiring structured, fine-grained, and verifiable process supervision from black-box language models through Socratic planning elicitation and evidence grounded execution reconstruction. Our experiments reveal that different language models share recurring planning activities despite substantial variation in their individual reasoning paths, providing an empirical foundation for a reusable elicitation framework. Building upon this shared structure, RECAST cap-tures intermediate calculations, alternative solution paths, counterexamples, and decision rationales that are frequently omitted during plan consolidation. Among the substantive reasoning additions identified in our follow-up audit, 61.5% were incompletely represented in the final plans, while RECAST preserved all identified propositions. Furthermore, RECAST achieved 98.86% accuracy in execution fact recovery, outperforming direct retelling of the same executions by 19.32 percentage points. Together, these findings demonstrate the value of acquiring reasoning information throughout the problem-solving process. By connecting exploratory reasoning, decision formation, and observable execution outcomes within a unified process representation, RECAST provides a practical approach to acquiring high-quality supervision beyond the information available in conventional model outputs. We hope that RECAST will facilitate future research into more effective reasoning distillation and the transfer of complex agentic capabilities from black-box teachers to student models. RECAST are available at https: //github.com/C1ove-ai/RECAST-CoT. 

---
# Towards Green JPEG AI Decoding via Dual-Stage Mixed-Norm Clipping 

**Authors**: Michel Barlaud  

**Link**: [PDF](https://arxiv.org/pdf/2612.46319)  

**Abstract**: We propose a dual-stage variational framework for structured sparsification of pretrained JPEG AI decoders, without retraining or modifying the encoded bitstream.
Both stages are formulated as convex optimization problems minimizing the Frobenius distance under column-wise $\ell_\infty$ constraints, with adaptive thresholds determined by Euclidean projection onto the $\ell_1$ ball.
The first stage introduces Factorized Radial Mixed-Norm Clipping (F-MNC), which incorporates radial constraints to preserve the rank-one structure of the query--key contributions. Its closed-form solution admits an exact factorized implementation, reducing the clipping complexity from $O(c^2n)$ to $O(cn)$ when using a linear-time $\ell_1$ projection. A mixed-norm-preserving rescaling is introduced with a uniformly bounded Frobenius approximation error.
The second stage induces structured column sparsity in the attention matrix through closed-form element-wise clipping. Both stages enable compact dense matrix multiplications without specialized sparse operators.
Experiments on Kodak demonstrate structured attention MACC reductions ranging from $36.21\%$ to $48.18\%$ across the five pretrained JPEG AI operating points, with average PSNR losses below $0.55$ dB, without bitrate-specific recalibration, paving the way for user-adaptive green JPEG AI decoding. 

---
# ST-BiT: Spatio-Temporal Bipartite Transformer Network for Interaction-Preserving EEG-Based Dementia Subtyping 

**Authors**: Siddhant Ujjain, Vaibhav Kagathara, Pooja Singh, Tapan Gandhi, Sandeep Kumar  

**Link**: [PDF](https://arxiv.org/pdf/2612.46307)  

**Abstract**: EEG-based dementia classification often degrades under clinically realistic subject-wise evaluation due to non-stationarity and large inter-subject variability. A key modeling limitation is relation compression: many EEG-GNN pipelines encode functional connectivity as scalar edge weights and blur interaction structure during message passing, while models may also exploit subject-specific cues. We propose ST-BiT, a Spatio-Temporal Bipartite Transformer that represents electrodes as node tokens and functional interactions as explicit, learnable edge tokens. Edge tokens preserve pairwise coupling patterns and are updated only from their endpoint electrodes via incidence-masked cross-attention, while electrode tokens aggregate information only from incident edges. Window-wise sparse graphs are constructed from time-sample correlations of band-limited signals to sparsify and initialize edge tokens. ST-BiT combines this interaction-preserving backbone with temporal self-attention, lightweight band attention, and domain-adversarial alignment to reduce subject bias. On OpenNeuro ds006036 (eyes-open with photic stimulation), using leakage-free subject-wise stratified 5-fold cross-validation with nested model selection, ST-BiT achieves 93.0% accuracy for CN vs. (AD+FTD) and 76.1% for CN/AD/FTD, outperforming classical ML and GNN baselines under identical folds. To assess robustness across recording states and align with prior work on this cohort, we also evaluate on the ds004504 (eyes-closed) dataset. 

---
# Concentration Beyond Low-Price Opportunities: Evidence and Mitigation of LLM Agent-Induced EV Charging Co-Starting 

**Authors**: Yulin Song, Chenxi Sun, Jianwei Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.46279)  

**Abstract**: Electric-vehicle (EV) charging co-starting concentrates charging load within a short time interval. We examine whether large language model (LLM)-based scheduling agents amplify this concentration beyond co-starting driven by shared low prices. A replay of 312 tasks from four households shows that LLM agents increase co-starting. We find that one-shot selection and the order of input candidates for LLM agents affect their choices among equal-cost start times. We therefore propose a two-stage method. First, households independently reorder the AI agent's input candidates to disperse initial starts. Second, to meet tariff budgets and limits on new starts for each interval, a coordinator uses minimum-cost flow to handle tasks that compete for the same alternative intervals and identify the fewest proposal changes. From the original sequential wait/start replay to the final schedules after independent shuffling and central adjustment, co-starting drops from 58.25% to 11.99% for Qwen and from 55.34% to 16.41% for Gemma. Code is available at this https URL. 

---
# Token-Efficient Reasoning in Large Language Models: Understanding, Methods, and Evaluation 

**Authors**: Lihao Zhuang, Wei Chen, Delu Zeng  

**Link**: [PDF](https://arxiv.org/pdf/2612.46268)  

**Abstract**: Large Reasoning Models trained with reinforcement learning and long Chain-of-Thought supervision perform well on mathematics, formal logic, programming, and scientific tasks, but their reasoning traces frequently become longer and more repetitive than accuracy gains justify. This survey reviews single-trajectory methods for maintaining or improving accuracy with fewer output tokens, counting both reasoning and answer tokens while setting aside parallel test-time scaling, serving-system optimizations, multi-model routing, tool-augmented agents, and readability analyses. We first review empirical causes of inefficiency, including overthinking, underthinking, training-induced length bias, limits on self-correction, redundancy-detection criteria, and token utility. For explicit methods, we separate two distinct dimensions: process efficiency controls how much explicit thinking a model performs, and representation efficiency changes the form of intermediate steps. We then cover implicit and latent reasoning methods, where output-token counts alone do not capture internal computation and must be read alongside latent depth, FLOPs, and latency. Covering literature through December 2026, we summarize evaluation metrics, reported accuracy-length trade-offs, multimodal extensions, and open evaluation problems. 

---
# AlterVLA: A Vision-Language-Action Model with Latent Temporal Change Prediction for Autonomous Driving 

**Authors**: Yihuan Wang, Zhiqi Xia, Zihe Wang, Yuqi Fan, Junjie Yao, Congliang Li, Chao Lu, Huanran Wang, Haiyang Yu, Zhiyong Cui  

**Link**: [PDF](https://arxiv.org/pdf/2612.46243)  

**Abstract**: Anticipating scene evolution can improve autonomous driving, but predicting complete future representations may devote modeling capacity to visual content already available in current observations. We introduce AlterVLA, a vision-language-action framework that uses compact, multi-horizon change tokens to focus foresight on scene evolution and provide complementary information for trajectory planning. Learning these representations in the pretrained model's own visual space avoids reliance on an external visual teacher. Predicted changes serve as direct planning conditions within a shared backbone, enabling continuous trajectory generation through a lightweight head without requiring future observations at inference. We further fine-tune AlterVLA with reinforcement learning to optimize safety, progress, and comfort beyond trajectory imitation. Accordingly, a four-stage training pipeline is developed to bridge future-supervised foresight and deployable planning. The planning interface is first learned with oracle changes and then preserved when predicted changes are introduced, before the policy is refined through reinforcement learning. Using a single front-view camera, AlterVLA achieves 88.53 PDMS on NAVSIM v1 and 87.82 EPDMS on NAVSIM v2 under supervised fine-tuning. With reinforcement fine-tuning, it achieves 90.94 PDMS on NAVSIM v1. Ablations show that temporal-change conditioning outperforms full-state prediction and the no-change baseline in PDMS. 

---
# DCA$^{2}$: $\underline{D}$irection-$\underline{C}$orrected $\underline{A}$daptive $\underline{Ca}$che Reuse for Efficient Multimodal Diffusion Inference 

**Authors**: Morunliu Yang, Xiaoyang Weng, Yanyan Lu, Xuan Sun, Jin Tao, Kaien Peng, Juntao Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.46222)  

**Abstract**: Diffusion models have achieved impressive results in video and multimodal generation, but their iterative denoising process incurs substantial computational costs. Existing caching-based acceleration methods typically reuse intermediate features across adjacent timesteps based primarily on magnitude similarity, while overlooking the fact that residuals with similar magnitudes may exhibit substantially different directions. This can lead to trajectory drift and noticeable degradation in visual quality. Therefore, we propose DCA$^{2}$ ($\underline{D}$irection-$\underline{C}$orrected $\underline{A}$daptive $\underline{Ca}$che Reuse), a training-free caching framework that performs fine-grained, direction-corrected feature reuse. DCA$^2$ dynamically determines whether a feature can be reused according to its temporal variation and an adaptive threshold. For feature reuse, we separate expensive feature computation from lightweight conditional modulation. General feature gating recomputes conditional modulation using current conditions, while full-cache error calibration corrects the feature content through ridge regression for subsequent reuse. Unlike directly reusing cached hidden states, our method preserves the computational benefits of caching while reducing the accumulated error caused by directional mismatch. We evaluate DCA$^2$ on text-to-video, text-to-image, and image editing tasks using multiple diffusion models, including Wan2.1, MiniMax-H3 and FLUX.1-dev. Across different experimental setups, DCA$^2$ consistently reduces inference latency while maintaining competitive generation quality. 

---
# Structure-Aware Retrieval of UML Sequence Diagrams via Family-Based Contrastive Fine-Tuning 

**Authors**: Chenyang Wang, Niyati Jawariya, Joseph Isaac, Sujoy Roychowdhury  

**Link**: [PDF](https://arxiv.org/pdf/2612.46216)  

**Abstract**: Structured diagrams such as UML sequence diagrams are a key medium for representing process logic in technical and telecom documentation, with diagram retrieval from large corpora a recurring industrial task. Modern multi-vector vision-language retrievers achieve strong performance on document benchmarks but exhibit a specific failure on sequence diagrams: they are dominated by node-label text and nearly blind to edge topology. We address this with StructSeqEmbed by a custom fine tuning of different embedding models. The method combines three components: (1) training families where anchor diagrams are paired with structurally perturbed variants under graph-edit-distance control, with hard-negative sampling to maintain informative contrast; (2) a three-term objective combining cross-modal alignment, intra-family contrastive loss, and a floor hinge preventing family collapse; and (3) two independent LoRA adapters on the language model and final vision blocks, with remaining weights frozen. On a PlantUML sequence-diagram benchmark with structural distractors, StructSeqEmbed makes marked improvement in MRR over publicly available variants of the same embedding, while retaining near-perfect performance on distractor-free retrieval. 

---
# BFPS: A Bidirectional Folded Prefix Scan Context Parallelism for Linear Attention 

**Authors**: Ruiyu Qiu, Weiqiang Wu, Peng Guo, Zhi Li, Jiangben Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.46190)  

**Abstract**: Context parallelism (CP) scales linear attention to long contexts, and hybrid models adopt zigzag partitioning to balance causal attention workloads. However, recovering boundary states across non-contiguous chunks under non-diagonal transitions remains challenging, incurring high communication and storage costs. In this paper, we propose Bidirectional Folded Prefix Scan (BFPS), an efficient three-stage CP strategy supporting zigzag partitioning and non-diagonal transitions. First, adjacent devices exchange affine summaries to fold chunks into contiguous two-chunk intervals. Second, odd and even device domains concurrently run prefix scans over their sequence halves. Third, BFPS distributes the prefixes in one round for boundary-state recovery. This design achieves logarithmic communication depth and per-device transfer volume with constant temporary storage, while overlapping computation and communication via head-group pipelining. On 256 Ascend 950DT NPUs, BFPS accelerates Kimi Delta Attention (KDA) by $2.36\times$ over KCP at a sequence length of $16\text{K}$ per NPU. For a 1B hybrid model with a sequence length of $1\text{K}$ per NPU, BFPS improves end-to-end training throughput by $49.7\%$ while keeping the temporary memory required for the KDA scan nearly constant as the CP size increases. 

---
# From Weight Sharing to Circuit Reuse: Enabling Silent Serial Computation in Looped Transformers 

**Authors**: Boxuan Jiang, Lingyu Li, Yan Teng, Xia Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.46180)  

**Abstract**: Why can language models without chain of thought (CoT) solve difficult arithmetic in isolation yet stall when composing it serially? Prior work attributed this reversal blocking to exact arithmetic circuits concentrating near output layers. Across 37 models and 143 operators, we decompose single-forward-pass serial computation into single execution (solving an operator alone), transfer (passing its result downstream), and re-execution (invoking the same operator repeatedly in one pass without algebraic merging). Single execution scales with size and transfer tracks residual architecture, whereas hard-arithmetic re-execution stagnates across scale and post-training. A few closed frontier models break this plateau with sharp gains in silent re-execution and multi-step depth on hard arithmetic they already master in one step.
Without presuming closed-model internals, this poses a mechanistic question. Looped Transformers apply shared weights across passes, yet nearly all evaluated open-weight looped models lack arithmetic re-execution. We identify three conditions for circuit reuse: repeated access (inside the recurrent core), early activation (firing before the final pass without overwrite), and readable results (states usable by later passes). On full-loop Nanbeige4.2-3B, steering Post awakens early arithmetic yet leaves readout blocked; separately, variable-pass adaptation of Base (Base v2) plus a frozen-backbone shared linear relay (0.0047% extra parameters) lifts four-step arithmetic-lookup accuracy from 10.0% to 80.8% (vs. <= 25.0% for non-looped baselines). Controlled 0.2B pretraining from scratch further shows architectures with nearly identical language-modeling loss diverging sharply in arithmetic re-execution and extrapolation, shifting the structural boundary of CoT monitorability. 

---
# Diffusion Language Models Can Align as Well with Less Faithful Replay: Evidence from Preference Gradients and Policy Returns 

**Authors**: Tianzhuo Yang, Zirui Mi, Haoming Wang, Chuning Li, Jiawei Chen, Guoxi Zhang, Jingwei Yi, Yaodong Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.46174)  

**Abstract**: Policy gradient methods score each action in the state in which it was taken. Does reconstructing these states more faithfully improve alignment? A diffusion language model can write the end of a refusal before its opening. Showing the ending helps predict the opening, but can give away the very decision the reward should teach. We study this tension with SafeDLM, a reinforcement learning framework that rewards useful assistance and penalizes harm. In one-stage replay, the model scores every generated word on the initial canvas. This preserves the full preference contrast at each position. For a binary decision, we show how several words can reinforce the same choice and raise expected return more quickly. On LLaDA and Dream, eight stages best reproduce the rollout gradient. One stage yields the strongest agreement across positions and the highest early return. Over updates 401-500, one and eight stages yield similar mean returns on LLaDA (0.717 vs. 0.721) and Dream (0.815 for both). 

---
# VISPO: Verification-State-Aware Policy Optimization for Reliable Multimodal Reasoning 

**Authors**: Yanhui Zhang, Yuchen Zhang, Yue Zhuo, Cangqi Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.46157)  

**Abstract**: Reinforcement learning with verifiable rewards is crucial for enhancing the complex reasoning capabilities of multimodal language models. However, existing paradigms primarily rely on outcome supervision, providing sparse guidance for intermediate reasoning and lacking reliable verification signals to mitigate hallucination propagation. To address these limitations, we propose VISPO, Verification-State-Aware Policy Optimization, which trains an agentic verifier to acquire evidence through tool interactions, perform evidence-grounded verification across support, insufficient, and contradict states, and generate verification explanations. Moreover, VISPO introduces region-level advantage redistribution to enable state-aware credit assignment and alleviate credit misalignment. We construct a dual-agent pipeline that mines hard examples, verifies reasoning steps with tools, and filters trajectories to produce FGMV for step-level verifier supervision. Building upon VISPO, we further propose VISPO-R, a synergistic multimodal reasoning framework that leverages iterative verifier feedback via verification-aware hierarchical advantage assignment. Extensive experiments show that VISPO-R consistently improves Qwen3-VL backbones, achieving average relative improvements of 13.6%, 5.6%, and 10.3% on mathematical reasoning, general reasoning, and hallucination benchmarks. 

---
# Neural-to-Symbolic Web Content Extraction at Billion Scale 

**Authors**: Yang Zhou, Zhixian Xie, Rijian Luo, Lei Yan, Pinhan Zhang, Xiaozhao Wang, Shengfeng He  

**Link**: [PDF](https://arxiv.org/pdf/2612.46084)  

**Abstract**: Efficient web content extraction remains a fundamental challenge in web data mining. While large language models (LLMs) achieve remarkable extraction quality through their reasoning capabilities, applying them to billions of web pages via per-page inference is computationally prohibitive. We propose Neural-to-Symbolic Reasoning (NSR), a paradigm that shifts LLMs from online inference engines to offline synthesizers of reusable symbolic programs. Instead of performing expensive per-page LLM inference, NSR distills LLM reasoning into compact Symbolic Decoders, interpretable and deterministic programs that execute efficiently on CPUs at negligible cost. To enable scalable synthesis, NSR first partitions web pages into structurally consistent clusters, allowing pages with shared layouts to reuse the same decoder. It then introduces \emph{Agentic Searching}, where LLMs autonomously generate, evaluate, and refine candidate symbolic programs, ultimately synthesizing an expert symbolic decoder for each cluster. NSR achieves state-of-the-art extraction quality across multiple benchmarks while producing higher-quality corpora for both LLM pre-training and Web-QA. We further deploy NSR in a production search engine processing over 50 billion web pages. By amortizing neural reasoning into reusable symbolic programs, NSR reduces GPU computation by orders of magnitude while preserving extraction quality, establishing a practical paradigm for interpretable, web-scale content extraction in the LLM era. 

---
# LLMs' Intermediate Thinking Tokens Are Weak Predictors of Human Cognitive Effort in Scientific Misconception Judgments 

**Authors**: Harsh Nishant Lalai, Raj Sanjay Shah, Sashank Varma  

**Link**: [PDF](https://arxiv.org/pdf/2612.46075)  

**Abstract**: Scientific misconceptions are intuitive but inaccurate beliefs that can persist even after formal science instruction. For humans, evaluating statements involving these misconceptions can involve conflict between intuition and scientific knowledge, often reflected in longer response times. We investigate whether intermediate thinking-token counts, as an observable signal of reasoning effort in LLMs, correspond to human response times when evaluating the same statements. Such correspondence could allow thinking-token counts to serve as a scalable proxy for human cognitive effort. Using 700 misconception-based statements spanning multiple scientific domains and seven contemporary LLMs, we examine classification accuracy, the relationship between thinking-token counts and answer correctness, and their correspondence with human response times. We find that LLMs are generally effective at identifying scientific misconceptions, yet incorrect responses consistently elicit more thinking tokens than correct responses. Thinking-token counts show only weak-to-moderate correspondence with human response times and explain limited variance in them, suggesting that they are not reliable item-level proxies for human cognitive effort. 

---
# Gongwen's Last Exam: When Should a Chinese Administrative Draft Change? 

**Authors**: Guangzhe Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.46061)  

**Abstract**: Should a library change its decision on tactile labels when a reader makes the same error before instruction instead of after? What if only staff preference changes? Gongwen's Last Exam tests how writers and reviewers use evidence in Chinese administrative documents. Its two collections contain 72 fictional cases and 288 prompts across six genres. In a 30-case crossed audit, we reuse intact drafts under opposite decisions. By symmetry, any fixed document-only preference scores 50%. Character bigram overlap scores 55.8% from one file and 83.3% when also given the matched opposite file. This advantage depends on how competing drafts are obtained. In an exploratory comparison, nine retained configurations from eight models each answered the same 120 revised prompts. We excluded one other configuration after scoring. Two model reviewers independently assessed each submission and jointly accepted 888 of 1,080. Only 159 of 270 configuration-case combinations passed all four variants. GPT-6.2 Sol led with 119 passes, followed by Gemini 4 Neon with 117 and Kimi K3.1 Pro with 111. Across the nine configurations, 503 same-prompt draft pairs had one confirmed pass and one failure. Single-file overlap favored the accepted draft in 76.3% of comparisons. Omitting one configuration at a time changed which prompts qualified and yielded rates from 71.7% to 81.1%. Lexical performance thus depends on both the materials available to the scorer and the writers included in the comparison. No human reviewers validated the judgments. 

---
# From Pixels to Sounds -- Towards Native Omni-Modal Understanding 

**Authors**: Ningning Wang, Zhiyuan Han, Wenwen Tong, Hewei Guo, Haiwen Diao, Jiahao Wang, Lewei Lu, Ziwei Liu, Beier Zhu, Xun Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.46057)  

**Abstract**: Omni-modal understanding requires jointly modeling modality-specific information and cross-modal relationships. While existing models typically rely on separate modality encoders, how to capture fine-grained temporal and semantic relationships within a native architecture remains underexplored. We introduce NEO-Omni, a native omni-modal model that enables cross-modal interactions to emerge directly from audio, visual, and textual tokens within a unified encoder-free backbone. We further interleave audio and video tokens in temporal order and extend Native RoPE to align them on a shared timeline. With an estimated 81B additional training tokens, NEO-Omni develops auditory perception from scratch through a progressive training recipe, advancing from speech-text alignment to general audio understanding and audio-visual reasoning. We evaluate NEO-Omni at two scales, 2B and 9B, across diverse multimodal tasks. NEO-Omni-9B outperforms the encoder-free Gemma 4 12B Unified on all 10 audio and audio-video understanding benchmarks by an average of 9.58 points. Even the compact NEO-Omni-2B surpasses it on 8 of 10 benchmarks, including all 6 audio-video benchmarks. NEO-Omni-9B also remains competitive with similarly sized encoder-based dense models, highlighting the potential of native omni-modal modeling. 

---
# Cadence: bounded two-tempo recursive self-improvement in language-model agents 

**Authors**: Feifan Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.46053)  

**Abstract**: Recursive self-improvement in a language-model agent needs an explicit rule for what the agent may rewrite and which test may accept the rewrite. We introduce Cadence, a two-tempo architecture for this bounded form of recursive self-improvement. A frozen language model acts through a persistent harness, the software surrounding the model. Within a game, action code enters a skill library only after a program check that the action is complete, and that library starts empty in each game. Between games, a coach reads the execution trace and rewrites a versioned playbook. The playbook sets the goal, strategy notes, decision menu and Planner configuration. A local predicate admits a skill. A playbook revision is promoted only when it strictly outscores an unchanged copy of the incumbent on the same promotion world. The exam, the seeds and the promotion rule stay outside the coach's edit scope. Model weights and the coach procedure also remain fixed. An accepted playbook then governs the next round, so later rewrites start from the strategy that survived the previous test. The contribution is to keep the episode-local skill library, the persistent playbook and the promotion rule as separate objects. On a six-milestone Minecraft technology-tree benchmark, the selected playbook averaged 4.88 recorded milestones over eight planned games, above 4.00 for the initial playbook and 3.50 for a Voyager-style comparator. A planned game with no analysable run is scored as zero. 

---
# vNeuro: Foundation for EEG Vision Models 

**Authors**: Zihang Wang, Kaixin Deng, Jathurshan Pradeepkumar, Haohui Jia, Youhua Shi, Peng Chen, Takashi Matsubara, Mohamed Wahib, Yasuko Matsubara, Yasushi Sakurai, Xu Cao, Zheng Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.46051)  

**Abstract**: EEG foundation models are typically pretrained from scratch on large corpora of neural recordings. Yet experienced clinical neurophysiologists interpret EEG largely by visual inspection, recognizing spikes, rhythmic bursts, and time-frequency patterns by eye. This raises the question of whether representations learned from natural visual data can be reused for EEG. We introduce vNeuro, a framework that adapts a frozen, video-pretrained V-JEPA 2.1 encoder to EEG through a lightweight trainable interface. vNeuro converts multichannel time-frequency representations into visual tokens that preserve electrode geometry, and trains this interface on unlabeled EEG through latent forecasting with distribution regularization, while the visual backbone remains fixed. During downstream training, only the adapter and classification head are optimized. With a ViT-B backbone, vNeuro achieves balanced accuracies of 81.40% on TUAB abnormality detection and 68.35% on TUEV event classification (68.73% with ViT-G), competitive with EEG foundation models pretrained on tens of thousands of hours of EEG. Ablation and representation analyses show that both the EEG-to-visual token mapping and the regularized self-supervised adaptation contribute to performance. These results suggest that pretrained visual encoders can serve as effective EEG backbones without pretraining a large EEG-specific model. 

---
# Physically Aware Post-Training for Diffusion-Based Protein Dynamics 

**Authors**: Haolin Cong, Kevin Han, Xiaoyu Wu, Niloofar Mireshghallah  

**Link**: [PDF](https://arxiv.org/pdf/2612.46024)  

**Abstract**: Molecular dynamics (MD) has been proven to be an effective tool for simulating protein ensembles, kinetics, and state transitions. Inspired by the autoregressive nature of classical MD, autoregressive diffusion models have been proposed to offer significant speedups for simulating microsecond-scale protein dynamics. Unfortunately, they also suffer from error accumulation and structural degradation over time. To address this, we introduce SPARC-MD, a state-of-the-art, all-atom MD diffusion model trained with a novel physically aware post-training method. Our method (1) achieves near state-of-the-art performance on ensemble accuracy with only teacher forcing and MSE loss, (2) mitigates autoregressive error accumulation by simulating inference-style errors with short rollouts, and (3) enforces local geometric constraints by backpropagating a physical loss gradient through the denoising steps of the inference sampler. SPARC-MD achieves state-of-the-art performance on the ATLAS benchmark with substantial improvements in protein flexibility and distributional accuracy while being 1.57x faster than previous methods. Our method also decreases the magnitude of energy fluctuations by 70% and drift by 67% compared to baseline methods while increasing the fraction of locally structurally valid states by 2.13x. All in all, SPARC-MD efficiently generates protein trajectories that reproduce ensemble characteristics and satisfy local structural constraints, thus taking an important step towards biologically accurate diffusion MD. 

---
# PATH: Policy Learning for Audio-Grounded Tool Use in Hop-Aware Agentic Retrieval-Augmented Spoken Question Answering 

**Authors**: Yuwen Wang, Tian-hao Zhang, Ziyang Jiang, Yilin Ren, Xueyan Chen, Qingyu Pan, Chen Feng, Xinyuan Qian  

**Link**: [PDF](https://arxiv.org/pdf/2612.46021)  

**Abstract**: Existing spoken question answering (SQA) benchmarks are largely closed-book, with answers available from speech alone. Yet real-world questions often require external and potentially time-varying knowledge. To answer such questions, a Large Audio-Language Model (LALM) must identify spoken clues, decide whether to search, formulate a query and reason over retrieved evidence. We define this setting as agentic retrieval-augmented SQA (RagSQA). To learn this policy, we introduce RagSQA-Corpus, containing 11,332 audio-grounded tool-use trajectories over 38.68 hours of audio. Building on this corpus, we propose a Policy learning framework for Audio-grounded Tool use with adaptive retrieval Hops (PATH). We introduce RagSQA-Bench for live web-rollout evaluation with 1,189 held-out samples spanning Direct Answer, Single Retrieval and Multiple Retrieval questions. Under live web rollouts, PATH improves overall F1 by 38.4 points over direct answering and by 40.2 points over an agent harness with the same Qwen2-Audio backbone. PATH turns web search from a callable tool into an audio-grounded retrieval policy for SQA. Data and code will be released. 

---
# Model-Specific Selection of Key and Value Codebooks for 2-Bit KV-Cache Quantization 

**Authors**: Meng Xie  

**Link**: [PDF](https://arxiv.org/pdf/2612.45999)  

**Abstract**: Two-bit key-value (KV) cache quantization commonly applies one reconstruction codebook to all models, although the codebook that minimizes language-model loss can differ between keys and values and across model families. This paper studies an offline procedure that assigns each model a single fixed pair of key and value codebooks. The pair is chosen from a small candidate set by minimizing the joint negative log-likelihood on held-out calibration sequences, averaged over two residual-window settings, and is then used unchanged in every layer, on every dataset, and for both residual windows. The candidate set combines a hard-endpoint codebook with two soft-endpoint codebooks that differ in the weighting of the inner-level fit. On three instruction-tuned models of approximately 3B parameters, evaluated on WikiText-2 and C4, the selected pairings reduce geometric-mean test perplexity by 28.53% relative to KIVI, 21.30% relative to hard-endpoint quantization, and 6.34% relative to S_3/S_3, which applies the tail-weighted soft-endpoint codebook to both keys and values. Relative to selection from the four pairings of the hard-endpoint and tail-weighted soft-endpoint codebooks, the expanded candidate set reduces geometric-mean perplexity by 1.59%. Selection by attention-output error, the criterion originally designated for the validation experiment, assigns the hard-endpoint codebook to keys and the tail-weighted soft-endpoint codebook to values for every model; relative to this criterion, the selected pairings reduce geometric-mean perplexity by 9.50%. The selected pairing is not the best candidate in every test setting, several pairwise differences have confidence intervals that include zero, and the causes of the differences between models are not established. 

---
# BenchAudit: Auditing Construct Validity and Oracle Reliability in App-Generation Benchmarks 

**Authors**: Xikai Yang, Xuan Liu, Dong Sun, Wenyang Wu, Hongbo Bi, Lingtao Kong, Jiawei He  

**Link**: [PDF](https://arxiv.org/pdf/2612.45996)  

**Abstract**: Large language model (LLM) agents increasingly generate complete applications from natural-language requirements, and multi-dimensional benchmarks rank these agents by aggregating scores over success, quality, experience, stability, aesthetics, and backend completeness. However, the actual measurement of each dimension is rarely verified: dimensions may compute unintended constructs, judges can be unreliable, and rankings often depend on aggregation rules, allowing internally consistent benchmarks to measure the wrong properties. To address this limitation, we propose BenchAudit, a validity-audit protocol that treats the scoring pipeline itself as the object of study and explicitly separates construct alignment, judge reliability, and rule sensitivity. BenchAudit reconstructs every scoring formula from source, audits construct alignment over the full production corpus with declared denominators, measures judge reliability by controlled re-scoring under byte-exact archived prompts, and recomputes agent rankings under ten aggregation rules, distilling the findings into a five-rule calibration protocol. We evaluate BenchAudit on a production corpus of 2,120 platform entries from 172 workspaces and show that validity failures in app-generation benchmarks materially alter both metric meaning and agent ranking. Our audit finds that the success-rate metric collapses to a generation-and-launch gate on all 2,119 checkable entries, with 98.6\% of perfect-score entries still failing at least one business test case. We further find that ... 

---
# Agentic Control of Post-Drift Evolutionary Adaptation for Streaming Data-Driven Optimization 

**Authors**: Yuan-Ting Zhong, Yue-Jiao Gong, Ze-Yuan Ma, Ting Huang, Jun Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.45967)  

**Abstract**: Streaming data-driven evolutionary algorithms (SDDEAs) have emerged as a promising paradigm for dynamic optimization problems relying solely on streaming data, where objective landscapes change under concept drift. Although recent drift-aware SDDEAs can detect drift from streams, their post-drift adaptation still relies on handcrafted knowledge-reuse heuristics and static search configurations, ignoring the tight coupling between historical transfer and evolutionary search and limiting cross-task adaptability across diverse drifts. To address these limitations, we propose CHASE, a closed-loop holistic agentic system that formulates post-drift adaptation as an environment-level Markov decision process and coordinates historical knowledge reuse with evolutionary search control via reinforcement learning. Upon identifying a new environment, CHASE employs a cross-environment multi-actor policy network to model pairwise interactions between the current and past environments. Specifically, a historical knowledge actor evaluates their relevance to assign adaptive reuse weights while aggregating a historical context; combined with the current environment state, this context conditions the evolutionary search actors to configure operators and control parameters. Driven solely by objective scale- and variable dimension-invariant feedback, the frozen policy generalizes directly to unseen problems without fine-tuning. Comprehensive experiments evaluated our method across unseen out-of-distribution benchmarks and real-world dynamic wind farm wake steering optimization, demonstrating that CHASE significantly outperforms state-of-the-art SDDEAs in optimization performance, tracking accuracy, and generalization. 

---
# Why Do LLM Guardrails Overturn Correct Decisions? Diagnosing and Repairing Late-Layer Errors 

**Authors**: Lijia Lv, Mengyang Chen, Yuanshu Zhao, Guan Wang, Xuehai Tang, Jizhong Han, Songlin Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.45942)  

**Abstract**: An LLM-based safety guardrail can recognize risk in its intermediate layers yet make the wrong final decision. We call this late-layer decision instability and distinguish two forms. Later layers may overturn a correct judgment and sustain that reversal through the final layer, or they may amplify an existing error. We observe sustained reversal in all ten guardrails we test and error amplification in seven. Further analysis shows that correcting a label does not necessarily restore the original decision process. We propose Late-layer Residual Repair (LRR), which learns stable indicators of risk from pairs of original and rewritten texts. At inference time, LRR uses only the current input to correct the final decision in a single forward pass. The guardrail's parameters remain frozen. Across ten guardrails and ten data sources, we test 9,950 pairs in which only the perturbed text is misclassified. LRR classifies both texts correctly in 91.75% of pairs at a zero threshold and 63.87% after calibration to limit false positives. The strongest baselines reach 32.28% and 31.02%, respectively. LRR adds 1.42 ms per decision on average. Guardrail stability depends both on recognizing risk and on how effectively later layers use that information. Code is available at this https URL. 

---
# Self-Editing of Small Open-Weight Language Models with Trial Forward Passes 

**Authors**: Navapat Nananukul, Mayank Kejriwal  

**Link**: [PDF](https://arxiv.org/pdf/2612.45929)  

**Abstract**: Weight-space programming (WSP) changes the capability of a trained model by editing its weights with short programs, skipping costly training. A strong language model can now read the weights of an open-weight model and write programs to edit them. In recursive self-improvement (RSI), a model improves itself round after round, building on the results of its earlier attempts and keeping only what raises its score. In this paper, we combine the two areas in self-editing using small open-weight models. We propose HindsightEdit and ForesightEdit, two closely related variants of self-editing that guide the writing model. The first tells it why earlier edits failed, and the second lets the editor models try candidate editing program on itself with real forward passes before applying a change. Over four classification tasks, ForesightEdit raises the accuracy of Qwen3.5-4B and 9B by 12 to 13 points on average and HindsightEdit by 6 to 8, against 4 to 7 for the plain RSI loop. 

---
# Evaluating Fluency and Knowledge Transfer in LLM Weight Editing 

**Authors**: Navapat Nananukul, Mayank Kejriwal  

**Link**: [PDF](https://arxiv.org/pdf/2612.45923)  

**Abstract**: Weight-space programming (WSP) adapts a trained model by editing its weights with short programs instead of training it with gradients. Large language models (LLMs) can now write such programs, but how capable they are as weight editors, and where their edits fail, is still poorly understood. Most edits target a single task, so it is unclear whether WSP can improve the general fluency of a model, as measured by perplexity, and whether such a gain transfers to math, science and general reasoning. In this paper, we evaluate the weight-editing capability of LLMs by letting GPT-6.2 Sol edit Qwen3.5-4B and Qwen3.5-9B to lower perplexity on WikiText-2. We further propose MapWSP, which gives the editor a map of the target model, programs that read its weights and a log of earlier edits. We find that weight editing can lower the perplexity of small models by up to 10.0% on held-out text. However, this gain does not transfer to other text or to math, science and reasoning, and three of the four MapWSP edits lose accuracy. Moreover, MapWSP edits reach 7 or 8 layers instead of one, change more than six times as many weights on average, and lower perplexity about four times as much as plain WSP. 

---
# Guideline-Grounded Neuro-Symbolic Inference for Explainable Endometrial Cancer Staging 

**Authors**: Rushitha Santhoshi Mamidala, Adrian Kohut, John Michael Templeton, Ankur Mali  

**Link**: [PDF](https://arxiv.org/pdf/2612.45919)  

**Abstract**: The 2023 revision of the FIGO staging system for endometrial cancer integrates molecular classification with anatomical and histopathological criteria. Because revised stages cannot be derived from earlier stages by a fixed mapping, existing cohorts must be restaged case by case, and automated restaging is clinically useful only if accurate, adaptable to guideline revisions, and verifiable by clinicians. We present EndoRetoMaton(ERM), to our knowledge the first neuro-symbolic approach to endometrial cancer staging, within a pipeline that assigns FIGO 2023 stages to unstructured pathology reports. A vLM transcribes scanned reports and a locally deployed LLM extracts the staging-relevant findings and classifies the extent of disease, which determines the guideline prompt and the knowledge base(KB). ERM assigns stage by coupling the LLM with a retrieval automaton constructed over a KB of FIGO 2023 staging cases and interpolates the retrieved next-token distribution with that of the LLM at every decoding step. Staging knowledge is held outside the model parameters, where it can be revised without retraining and each token traced to its supporting KB entries. We show analytically that interpolation is a bounded and selective correction of the LLM: with interpolation weight {\lambda}, retrieval can change a decoding decision only if the margin of the LLM is below {\lambda}/(1 - {\lambda}), and when the retrieved entries encode valid stages, it does not increase the probability of a label outside the guideline. On 95 held-out TCGA reports annotated by gynecologic oncologists, the full system attains a substage accuracy of 92.63%, versus 56.84% without guidelines and 90.53% with guidelines but no retrieval. Error analysis traces residual errors to hierarchical staging criteria, weak stage boundaries, missing findings in legacy reports, and reference-label variability. 

---
# Real Returns, Misleading Lessons: Experience Mirage in Financial LLM Agents 

**Authors**: Yuxuan Zhao, Sijia Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.45911)  

**Abstract**: We identify experience mirage in financial large language model (LLM) agents: even real trading experiences can provide unreliable or harmful guidance. Combining statistical analyses with controlled interventions, our multi-year evaluations across six memory methods, three LLMs, and three market datasets show that this problem arises during both memory formation and memory reuse. During memory formation, trading returns reflect both market movements and trading actions. Agents may remember a profitable rebalance as a success even when it earned less than leaving holdings unchanged. During memory reuse, a lesson from a trade that outperformed its reference can lower the next decision's net return, even when the agent sees current market conditions and past reuse outcomes. Controlled experiments show that models can accurately select useful experiences when the rules for applying them are clear or can be learned from sufficient examples. In real markets, however, models still struggle to identify which experiences benefit current decisions, even when they state the conditions for reuse and check whether the current context matches. Stronger reasoning also does not consistently improve returns: it sometimes avoids harmful choices but can reduce returns by missing more profitable opportunities. Reliable financial memory requires correctly evaluating past actions and judging whether their lessons apply to current decisions. Our source code is available at this https URL . 

---
# HistBound: Checking and Enforcing Authorization History Scopes for Persistent LLM Agents 

**Authors**: Yinbo Yu, Jiehao Zhang, Jing Fang, Sai Xu, Chunwei Tian, Qi Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.45906)  

**Abstract**: Persistent large language model (LLM) agents execute consequential tool-driven actions across tasks, runtime sessions, worker handoffs, and process failures. Authorizing these actions requires tracking prior approvals, protected data accesses, and cumulative resource use. However, the relevant history depends on each policy's logical authorization scope, which may not align with runtime session or principal identities. Binding authorization state to a narrower scope fragments shared histories and may permit unauthorized actions, while binding it to a broader scope merges unrelated histories and may deny legitimate requests. To address this problem, we present \textsc{HistBound}, a framework for checking and enforcing authorization-history scopes. \textsc{HistBound} makes each policy's logical history owner explicit and verifies that monitored events, storage keys, and lifecycle transitions preserve the intended scope. It further applies domain scope invariants to identify cases where structurally consistent mappings violate the policy's intended business scope. At runtime, \textsc{HistBound} uses transactional gates to mediate external effects, coordinate concurrent reservations, and reconcile failures using authenticated provider evidence when available. We evaluate \system using a 2,304-episode benchmark, native agent SDKs, stateless MCP retry flows, policy-session bridges, LLM workloads, and multi-process fault injection. The results show that \textsc{HistBound} detects structural misconfigurations and the evaluated domain-scope errors while preventing unauthorized provider commits across the tested agent lifecycles. 

---
# CreaThink: Teaching LLMs How to Think Creatively for Scientific Ideation 

**Authors**: Keyu Zhao, Qingbin Zeng, Fengli Xu, Fanjin Zhang, Yong Li, Jie Tang  

**Link**: [PDF](https://arxiv.org/pdf/2612.45905)  

**Abstract**: Scientific ideation sets the direction of a research project and is the starting point of automated research systems. Existing methods either wrap the model in workflows that imitate the visible process of human ideation or train it to map a research gap directly to an idea. Both tell the model to think but not how to think, so the reasoning behind an idea stays unstructured and the idea it produces is often vague. Drawing on how scientists actually think, we propose \textbf{CreaThink}, which teaches a language model how to think by turning the methods of creative thought into typed cognitive operations of its own reasoning. Six operators, three that deepen the idea under consideration and three that move the reasoning to a new one, make every step a declared and checkable move, and the mechanism the reasoning converges on is written into a full proposal. Learning to think this way requires training trajectories, yet ideation has no verifiable answer to certify them, so we construct a trajectory dataset by oracle-guided synthesis: a teacher reasons from a published paper's research gap toward its idea, using the paper only as navigation under anti-leakage constraints, and fine-tuning on the surviving trajectories yields a model that thinks with these operations natively. \textbf{CreaThink} outperforms all baselines on every InnoEval dimension and raises the total by \textbf{8.9\%}, achieves the best overall score on LiveIdeaBench with a \textbf{9.2\%} gain in originality, and distills into an 8B model that surpasses all same-backbone baselines by \textbf{18.7\%}. 

---
# ClaimPilot: An Agentic System for Auditable Healthcare Claims Anomaly Investigation 

**Authors**: Xiangyu Wen, Xuchen Li, Ronald Hagan, Ning Wang, Kaixiong Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.45895)  

**Abstract**: Healthcare claims fraud detection seeks to identify suspicious billing and prevent fraudulent payments. Graph-based methods capture relationships among healthcare entities, but anomaly scores alone do not provide interactive explanations, integrate billing statistics, time series, and policy text, or reveal recurring fraud patterns. We present ClaimPilot, an agentic system for auditable investigation of anomalous Medicare claims. The system builds a heterogeneous claims graph from public synthetic Medicare records and applies AHEAD and GAD-NR to identify anomalous entities. A large language model (LLM) agent coordinates four local explanation tools: detector attribution, statistical analysis, temporal analysis, and policy pattern mapping. Global concept rules summarize recurring detector behavior, while cross-view analysis checks whether complementary evidence supports a finding or suggests a legitimate explanation. Through natural-language conversations, domain experts can inspect supporting records and visualizations, test alternative explanations, and refine the investigation across multiple rounds. ClaimPilot assembles the findings into evidence-linked reports that help experts interpret anomalies and select claims for further review. 

---
# SQUID: Structure- and Quantum-field-informed Inverse Molecular Designer 

**Authors**: Florian B. Hinz, Ziyu She, Giuseppe M. J. Barca  

**Link**: [PDF](https://arxiv.org/pdf/2612.45890)  

**Abstract**: Molecular recognition is governed by electrostatics, yet deep generative models of 3D molecular structure rarely exploit them. Here we present SQUID, a generative model of protein-bound ligands conditioned on quantum-mechanical electrostatic potential (ESP) fields computed at the GFN2-xTB level on surface point clouds. SQUID uses three ESP channels: ligand, pocket, and the interaction residual from their combination. Each can be supplied or withheld, letting one model perform ligand- and structure-based scaffold hopping and de novo design. We train atomistic (SQUID-A) and fragment-wise (SQUID-F) variants on GEOM-drugs and CrossDocked2020. Generating 100 molecules across 81 held-out binding sites, SQUID-A recovers the reference interaction field while changing the scaffold in 30.8% of valid generations, at 87.7% of sites. Recovery does not require chemical similarity to the reference: fingerprint similarity explains under 10% of the variance in field similarity, making the field a complementary axis for generation. Conditioning on the pocket field also improves de novo validity. 

---
# CoEMA: A Self-Evolving Online Data Agent for Continuous Model Adaptation 

**Authors**: Fangfei Liu, Fan Liu, Jindong Han  

**Link**: [PDF](https://arxiv.org/pdf/2612.45872)  

**Abstract**: Data agents have shown promise in automating model development, yet maintaining model effectiveness under evolving data distributions requires continuous monitoring and adaptive model updates. Extending data agents to online adaptation is challenging due to delayed and sparse feedback that obscures the contribution of individual updates, and limited drift environments that hinder the learning of transferable adaptation strategies. To address these challenges, we propose CoEMA, an online data agent that jointly evolves adaptation skills and learning environments through a bidirectional loop. Specifically, CoEMA employs counterfactual attribution and replay-based validation to extract reliable learning signals from delayed feedback, while combining realism-calibrated and feedback-driven environment generation to expand limited real-world drift scenarios and expose unresolved adaptation challenges. Experiments show that CoEMA achieves the best average accuracy and learns transferable adaptation skills that generalize beyond the drift patterns encountered during training. 

---
# TeamworkBench: A Paradigm-Agnostic Benchmark for Multi-Agent Collaboration in Minecraft 

**Authors**: Ziyan Jiang, Zhixiu Zhang, Ruiling Yu, Yunjun Gao, Yuren Mao  

**Link**: [PDF](https://arxiv.org/pdf/2612.45869)  

**Abstract**: Multi-agent systems employ diverse collaboration paradigms to divide work, exchange information, and coordinate decisions. Understanding when each paradigm performs well is essential for designing effective multi-agent systems. However, existing benchmarks can introduce paradigm bias by prescribing roles and workflows or covering only a narrow range of coordination demands. We introduce TeamworkBench, a paradigm-neutral benchmark and extensible framework comprising 50 Minecraft construction tasks across five building families and ten difficulty levels. TeamworkBench allows teams to freely organize their collaboration under common evaluation conditions and assesses construction quality separately from resource efficiency. We evaluate ten paradigms across three language models and six tasks. Depending on the model, 36 to 44 of the 45 paradigm pairs reverse their relative rankings across tasks. On one task, teams using the same model achieve identical quality scores at nearly threefold differences in inference cost. These findings highlight the importance of diverse task demands and independent resource evaluation in comparing collaboration paradigms. 

---
# The Beginning of Timeline Engineering for Digital Wastewater Treatment Plants 

**Authors**: Runze Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.45853)  

**Abstract**: In this Viewpoint, I propose Timeline Engineering for Digital Wastewater Treatment Plants (WWTPs). Conventional WWTP operating histories are dominated by routine compliance logs that rarely capture failures or operational responses, limiting their value for training frontier artificial intelligence (AI) models. To address this gap, Timeline Engineering shifts from formulating mechanistic models back to empirical reasoning through a Three-Council AI framework (Initiation, Decision, and Projection) supported by codified engineering evidence bases and a standalone Timeline Keeper that monitors active timelines and triggers review. By examining sealed historical cross-sections and projecting counterfactual timeline branches under fixed influent and physical constraints, diverse AI councilors generate a new class of reasoning-grounded operational data. An eight-competency entry benchmark across 55 AI configurations shows that current models already exceed 90% overall accuracy (median 97.50%), while increasing reasoning depth raises completion time by a median of 44% for only a 1.25-percentage-point score gain. Over time, archiving these projected branches and their imperfections can provide fresh, AI-readable corpora to advance intelligent WWTP simulation. 

---
# World Models as Version Spaces: Safe Tool Use under Hidden Rules 

**Authors**: Yi Xu, Qiang Chen, Jian Yang, Sijin Wang, Yi Chen, Xin Cao  

**Link**: [PDF](https://arxiv.org/pdf/2612.45800)  

**Abstract**: World models enable tool-using agents to anticipate action outcomes and plan before execution. However, identical interfaces and similar observations can conceal different execution rules, making a plan safe in one deployment and unsafe in another. Overlooking this ambiguity can lead to irreversible errors that later replanning cannot undo. To address this challenge, we introduce VERSA, a world model that represents a version space of execution rules that remain plausible given the available evidence. VERSA learns a joint rule posterior through conditional flow matching and predicts plan outcomes with a learned rule-conditioned transition model. VERSA uses these predictions to select a plan under a risk constraint and decide whether further information is worth acquiring before execution. Theoretically, we derive upper bounds on execution risk and the value of further information, characterizing conditions under which near-optimal decisions can be made without fully identifying the deployment rules. Empirical evaluations show that VERSA achieves superior task performance and execution safety in hidden-rule environments. 

---
# Zero Wrong Actions Is Not Robustness: Multi-Objective Search for Stale-State Handoffs in LLM Agents 

**Authors**: Lalit Yadav, Swaitlana Agnihotri  

**Link**: [PDF](https://arxiv.org/pdf/2612.45789)  

**Abstract**: Robustness evaluations of tool-using agents usually score one objective, unauthorized side effects or task completion; for agents acting on handed-off state that may be stale, either alone misleads. Paired hidden worlds score each decision of a receiver agent on wrong commits (safety) and completion (utility). Receivers fail at opposite ends: three Qwen models follow the stale record (33% to 100% wrong commits), while three closed-weight models commit nothing wrong but complete 0%, 0% and 53% of the correct actions. Of 65 model and presentation cells with zero wrong commits, 22 fail a 90% completion bar. A worst-case search over 128 handoff designs on four open-weight models then found a design that leaves the note untouched: label the fresh lookup as the controller's later read and add one sentence saying it is more recent. It passed held-out validation and a pre-specified confirmation test (150 new reservations, no wrong commit) on all seven models, and on 5 of 7 further open models chosen in advance (the other two fail every design). Neither cue alone passed for all seven, and a design tied for best in the search failed on a closed-weight model it was not tuned on; evaluating all 128 designs shows that the open-weight search set was easy and that adding that model, though not every model that abstains, excludes the design. 

---
# Neo-Vitalist Intuitions About AI Consciousness 

**Authors**: Hakwan Lau  

**Link**: [PDF](https://arxiv.org/pdf/2612.45740)  

**Abstract**: Some authors argue that current AI is not conscious, or may never be, because consciousness requires biological substrates. But showing that the brain's substrate matters does not by itself challenge computational functionalism. Nor does identifying common misconceptions about computation, or limitations in mainstream consciousness research, give us positive reasons to accept biological naturalism. We need an account of why and how the proposed biological properties matter specifically to subjective experience. Unless there are good reasons to rule out that these same considerations would also apply to cognition in general, one wonders why language models and robots already function relatively well despite the absence of biological substrates. Stronger versions of biological naturalism resemble historical vitalist inferences that exceeded what the experiments established. I end by considering a possible future AI whose reports of experience arise from reliable self-monitoring and competent use of the relevant concepts, rather than imitation or sycophancy. This would not prove that the AI is or will be conscious. But if no relevant testable difference remains between humans and AI in such future scenarios, insisting that only humans are conscious may no longer reflect a meaningful scientific statement, but rather, merely the expression of a personal worldview. 

---
# Beyond Attack Success Rates: Understanding and Evaluating Cross-Agent Attacks with MASRange 

**Authors**: Nahom Birhan, Nanzi Yang, Daniel Takabi  

**Link**: [PDF](https://arxiv.org/pdf/2612.45723)  

**Abstract**: Unlike single-agent systems, multi-agent systems (MAS) built on large language models coordinate tasks across agents with different roles and permissions. This collaboration allows attacks to reach agents with broader permissions through messages or shared state, and individually permitted actions to combine into harm. Existing evaluations leave gaps in connecting attack propagation to verified consequences. Single-agent benchmarks assess attacks on individual agents; attribution from multi-agent traces does not itself establish service effects, and traditional cyber ranges primarily evaluate infrastructure security. Scaling evaluation also creates a tension between efficient environment reuse and containment of residual state. We present MASRange, a live cyber range that recreates declared agent dependencies in fresh trial environments, links interactions through call trees, and verifies outcomes against security properties using service records. We evaluate four attacks across GPT-4.1 and Gemini 3.1 Pro. In memory poisoning, clerk agents that never saw the original email scheduled payments to an account not on file in 23 of 24 memory-poisoning trials, revealing downstream actions absent from the target agent's breach rate. Trace-based scoring and service verdicts disagreed in 1 of 148 trials, exposing a leak the service rule missed after a relaying agent truncated the tracked identifier. These findings show why MAS evaluation must follow effects across agents and validate the rules used to recognize harm. 

---
# Is AI for Humanity or Humanity for AI? A Multidimensional Framework for Assessing Human Benefits, Resource Costs, and Societal Risks 

**Authors**: Md. Najib Hasan, Mst. Jannatun Ferdous Rain, Nazmul Siddique  

**Link**: [PDF](https://arxiv.org/pdf/2612.45710)  

**Abstract**: The rapid advancement of artificial intelligence (AI) has improved productivity, scientific discovery, and economic opportunities. However, increasing demands for financial, human, computational, and environmental resources, alongside employment displacement, inequality, and intellectual dependency, raise a fundamental question: does AI genuinely serve human development? This study investigates AI benefits and burdens through a structured evidence synthesis of 237 records, including 207 quantitative observations. We propose the AI-Human Balance (AIHB) framework, a mathematically defined assessment approach integrating human benefits, resource costs, risks, equity, and human autonomy. AIHB employs uncertainty-aware, noncompensatory decision criteria to prevent performance gains from overshadowing unacceptable costs or deterioration of human capabilities. We evaluate the framework through 24000 Monte Carlo simulation trials and 48000 comparative assessments across education and software engineering, considering human-only, AI-only, conventional human-AI, and guarded human-AI configurations. The synthesized evidence reveals productivity gains alongside growing resource demands, employment uncertainty, societal disparities, and potential reductions in independent learning. Simulation results show that 84.5 percent of quality-favorable comparisons fail to establish complete numerical AIHB acceptability. Under simulated dependency scenarios, conventional AI assistance improves immediate task quality by approximately 11 points while reducing independent knowledge retention by approximately 12 points, whereas guarded collaboration maintains positive retention effects. These findings highlight the limitations of performance-centric evaluation and position AIHB as a foundation for assessing sustainable, equitable, and human-centered AI advancement. 

---
# RelShield: Maximally Permissive Shields for Tool-Using Agents over Relational Data 

**Authors**: Alejandro J. Mercado, Alessio Lomuscio  

**Link**: [PDF](https://arxiv.org/pdf/2612.45692)  

**Abstract**: Tool-using language agents can automate business processes without hard-coding a separate control flow for every user request, but they must still satisfy standing requirements over the data they modify. Existing guardrails typically enforce safety specifications over simplified views of application state, which may omit relationships needed to enforce them correctly. This can cause guardrails to permit unsafe calls or unnecessarily block safe ones. To alleviate this problem, we introduce RelShield, a novel shielding framework that synthesizes restrictions directly from a first-order safety requirement over the underlying relational application state, together with tool specifications, legal initial states, and uncontrollable environment actions. From these inputs, we provide the safety-game fixed point characterization of the maximally permissive shield, i.e., the largest set of grounded calls that can remain available at each state while guaranteeing that every execution preserves the requirement. We first prove that shield synthesis is undecidable in this relational setting, and then give a general sound symbolic synthesis procedure. For a class of instances whose reachable safe states have bounded size, we prove synthesis becomes decidable and give a sound and complete synthesis method. We implement both procedures in RelShield and evaluate them on relational instances constructed from three established tool-using agentic benchmarks. Under a fixed budget, RelShield successfully synthesizes the maximally permissive shield for 97.6% of instances. For 40.0% of solved instances, RelShield proves that no additional shield restrictions are needed, certifying that the environment itself enforces compliance. Finally, we compare against an LLM baseline and find that its synthesized shields fail to match those produced by RelShield on more than a quarter of instances. 

---
# The Value of Adaptive Follow-Up in Learning from Selectively Verified Labels 

**Authors**: Vasileios Sevetlidis, Vasileios Arampatzakis, George Pavlidis  

**Link**: [PDF](https://arxiv.org/pdf/2612.45685)  

**Abstract**: A random screening rule decides whether a training label is verified. Once verification closes, further rule evaluations can only explain why an item was selected. How much can such evaluations improve learning? We give matching minimax bounds for agnostic classification and prevalence estimation. Each positive triggers at least a fraction $a$ of a finite bank of rules. A fraction $b$ of the bank consists of publicly identified rules that always trigger. With $r(1-b)$ extra calls per item, sequential inspection gives an effective sample size of order $na$. Committing to all inspections after seeing the entire initial screen gives order $n\min\{a,b+ra^2\}$. These rates hold under a hard budget, allow arbitrary pooling and bias, and persist when only verified positives are disclosed and available for follow-up. At most $2+\lceil\log_2(1/a)\rceil$ rounds suffice for the sequential learning rate. A separate comparison with inverse weighting at the true inclusion probabilities gives a sharp adaptive variance factor and a different role for public rules. The lower bounds use populations whose ordinary verified labels have identical initial laws, then bound the information recovered from every jointly chosen list of inspections. 

---
# Aevum: Accurate and Scalable Verification of LLM Inference via Deterministic Replay 

**Authors**: You-Liang Huang, Yi Pan, Cheng Tan, Yigong Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.45611)  

**Abstract**: Cloud platforms have become the primary infrastructure for deploying and serving large language models. However, service providers may deviate from client-specified settings during inference while still generating seemingly correct results. Although proof-based and recomputation-based verification approaches exist, prohibitive proof-generation costs and substantial replay overhead make broad verification coverage expensive. This lack of efficient, scalable verification limits clients' ability to audit whether inference was executed as agreed. We present Aevum, a framework for accurate and scalable verification of LLM inference integrity through deterministic replay. Aevum reduces recomputation costs by replacing token-by-token model re-execution with a single prefill pass and selectively replaying computation regions from their required boundary states. Its shared runtime coordinates verification policies with complementary resource demands to improve throughput, while reducing provider overhead through shared evidence collection and asynchronous state transfer that preserve static CUDA Graph execution. We evaluate Aevum's detection coverage, online serving overhead, and trusted-server scalability. Results show that Aevum outperforms existing verification methods, and its full verification can achieve about $10\times$ speed-up regarding verification throughput against existing recomputation-based verification. 

---
# Cetus: Characterizing Energy-Efficient Multi-Tenant MoE Deployment Decisions on Limited Heterogeneous Resources 

**Authors**: Helya Hosseini, Sanjali Yadav, Bahar Asgari  

**Link**: [PDF](https://arxiv.org/pdf/2612.45601)  

**Abstract**: Multi-tenant serving of large language models (LLMs) on resource-constrained heterogeneous workstations can improve resource utilization and aggregate throughput, but energy-efficient resource allocation under diverse tenant latency requirements remains challenging. Mixture-of-Experts (MoE) execution strategies distribute computation and memory differently across GPUs and CPUs, enabling flexible resource allocation and GPU sharing while expanding the deployment design space. Cetus characterizes execution strategies across ten MoE models and one dense model. Our measurements reveal that latency-optimal configurations can incur higher energy consumption and that independently optimizing tenant configurations can reduce system-wide efficiency. Across 580 deployment scenarios, Cetus compares conventional placement approaches and LLM-based agents under five levels of system knowledge, ranging from hardware and model specifications to comprehensive empirical measurements. GPU sharing reduces optimal power by at least 5\% in 36\% of power-minimizing multi-tenant scenarios. With hardware and model specifications alone, agents identify deployments within 5\% of the reference power optimum in 50--63\% of the 494 power-minimizing scenarios, compared with 39\% for both the best heuristic and exact search under estimated costs. Selectively profiling four configurations increases the near-optimal rate to 70\% at a median cost of 1.7 GPU-hours, matching or exceeding the performance of all agents without candidate-specific measurements. 

---
# From Prompt to Impact: A Multi-Agent System for Causal Analysis with Credibility-Gated Estimation 

**Authors**: Xuan Chen, Shuo Wang, Yi Zhang, Wendy Jung, Rui Song, Hengrui Cai, Wei Zhang, Di Zeng, Vincent Gao  

**Link**: [PDF](https://arxiv.org/pdf/2612.45560)  

**Abstract**: Large language models (LLMs) have shown success in data analysis, but causal inference remains difficult to automate, because a correct estimate depends on identifying assumptions that the data may not support. Existing causal agents focus on individual stages, and they largely leave the decision of whether to estimate to the user. In this work, we introduce CAUSA, a multi-agent system that turns a natural-language question into a credibility-scored causal report and refuses to estimate when the data cannot support identification. CAUSA uses a credibility gate that aggregates continuous assumption diagnostics with a weakest-link safeguard, while deterministic code, rather than the LLM, makes every statistical decision and an independent reviewer checks the analysis. By conducting evaluations on 628 labeled datasets, we show that the gate decides correctly 94.3% of the time with a 1.0% false-proceed rate, and that the router and the gate each address a distinct failure mode (overall accuracy 52.5% to 90.5%). Compared with oci-agent, CAUSA covers more designs and makes more accurate proceed/refuse decisions (97.2% vs. 76.6%) at comparable estimation error, and it recovers all nine canonical published estimates within their confidence intervals. Hyperparameter perturbations change at most 6% of decisions, and decisions are identical across three LLM backbones. 

---
# ORPilot 0.2: Improving Modeling Reliability through Solution Validation and Retrieval Augmented Generation for Intermediate Representation 

**Authors**: Guangrui Xie  

**Link**: [PDF](https://arxiv.org/pdf/2612.45556)  

**Abstract**: This paper presents ORPilot 0.2, which extends ORPilot (an open-source agentic AI system for operations research modeling) with executable solution validation and retrieval augmented generation (RAG) for intermediate representation (IR) components, in order to improve the modeling reliability of ORPilot. The solution validation component involves an LLM agent that writes a Python program for validation purpose after a successful solve. The Python program recomputes the objective and constraint values purely based on the problem specification to check whether the obtained objective value and constraints hold true. The obtained optimal solution will be rejected if any discrepancies are found, and the feedback is fed into the code generation agent of ORPilot to regenerate the modeling code for correction. The RAG for IR component retrieves pre-written IR generation examples to guide the IR generation agent for writing more accurate IRs. It ranks reference problems using a reciprocal rank fusion score combining key-word matches, embedding similarity, and shared modeling patterns. The top three problem examples and their IRs are added to the prompt fed into the IR generation agent to improve IR generation accuracy. The effectiveness of the solution validation and RAG for IR components were tested on three benchmarks - IndustryOR, NL4OPT and NLP4LP. The experimental results have shown that the solution validation and RAG for IR components improved the solution accuracy and IR generation accuracy in sacrifice of increased runtime and token cost. 

---
# An AI-Augmented Holistic Approach to Building Maintenance 

**Authors**: Nelson Atangana  

**Link**: [PDF](https://arxiv.org/pdf/2612.45553)  

**Abstract**: In commercial buildings, the preventive maintenance plan is the artefact that turns knowledge of the technical asset base into scheduled interventions. Its quality depends on links that are rarely checked together: equipment, requirements, maintenance routines, assignments, occurrences and calendar. This paper formalises a maintenance-plan restructuring method developed and applied by the author across a portfolio of multi-technical commercial sites, with the assistance of large language models (LLMs). It does not claim a discovery; it provides a reproducible description of the method, states its assumptions and evaluates its verifiable components. We propose (i) a relational, temporal and traceable data model of the asset base; (ii) a definition of coverage based on required operations rather than on the number of assigned routines; (iii) a workload model distinguishing fixed and per-unit times; (iv) a mixed-integer linear programming (MILP) formulation of the calendar anchoring of plans, together with necessary feasibility conditions; (v) an explicit division of tasks between LLM assistance and deterministic computation. On an anonymised real schedule spanning 53 weeks, a simulated rebalancing of the anchors reduces the number of weeks outside the [25; 45] h management band from 24 to 1 at constant annual workload (about 1,800 h); the remaining week corresponds to an imposed load, consistent with a lower bound established in the paper. On 20 synthetic instances, the MILP solution reduces the weekly peak by 3.8 h on average compared with a greedy heuristic (paired Wilcoxon test, p < 1e-5). The specific contribution of LLMs is not measured here; we propose a protocol to evaluate it. 

---
# ScattSBDD: Multi-Scale Graph Scattering-Enhanced Diffusion for Structure-Based Drug Design 

**Authors**: Abdeljalil Zoubir, Badr Missaoui  

**Link**: [PDF](https://arxiv.org/pdf/2612.45519)  

**Abstract**: Pocket-conditioned diffusion models such as DiffSBDD generate atomic coordinates and atom types before covalent bonds are assigned. We introduce ScattSBDD, which uses geometric scattering to supervise ligand geometry during denoising. The scattering loss compares the spatial organisation of atomic features in predicted and native ligands across four wavelet scales without introducing trainable parameters. We prove that this loss can distinguish configurations with identical coordinate and pairwise-distance reconstruction errors. For each model, we selected the checkpoint with the lowest diffusion validation loss from a single training run. The selected checkpoints differed in the number of optimiser updates. Each model generated 100 ligands per pocket for 530 matched pockets from the PDBbind v2020 refined set. Before relaxation, the mean Wasserstein-1 distance between generated and native bond-length distributions decreased from 0.155742 angstroms with DiffSBDD to 0.081435 angstroms with ScattSBDD, a reduction of 47.71% (95% paired bootstrap confidence interval 47.02-48.40%). The corresponding reduction for bond angles was 15.30% (95% confidence interval 14.55-16.05%). RDKit validity increased from 88.07% to 90.34%. In a separate exploratory SELFIES study, adding scattering similarity to synthetic accessibility (SA) scoring increased the proportion of candidates meeting both similarity and SA thresholds from 15.19% to 25.31% for four lower-SA references (16 matched reference-seed pairs). This proportion remained near zero for three higher-SA references. On PDBbind, the ScattSBDD checkpoint improved bond-length agreement in all 530 pockets. The reduction in mean distance remained at least 45.16% after excluding any 100 pockets. 

---
# The Label Is Not the Truth: Rethinking How We Evaluate LLM Judges for Enterprise Agents 

**Authors**: Ankur Tomar  

**Link**: [PDF](https://arxiv.org/pdf/2612.45506)  

**Abstract**: Reliable LLM judges are potential building blocks for the audit and update-release layers of evolving enterprise agents. We study whether these judges can distinguish successful outcomes from compliance with standard operating procedures (SOPs). One judge serves many agents across business domains, so the SOP is the only business knowledge it has. A run therefore counts as a success only if it followed the SOP. Yet judges are usually validated by how often they agree with benchmark labels, and for procedure benchmarks those labels check only the end state or the final output. In order to close this gap, in this paper we make three contributions. First, we introduce a family of SOP-grounded judges that combine the full SOP with light guidance, a domain-independent seven-rule rubric, and worked examples. Second, we build human-annotated labels for every test run of four public benchmarks, and show that the benchmark label disagrees with them on 23% of our sampled runs. Judges tuned on benchmark labels therefore look best against those labels (81%) but fall to 76% against the human-annotated labels. Third, we map which judge design works for which kind of SOP. For policy SOPs, the SOP with light guidance is enough (90% on $\tau^2$-bench), and a generic rubric adds little. For decision-procedure SOPs, neither the SOP alone (71%) nor a rubric (68%) suffices. The judge needs worked examples (84%), and when the same examples carry checked instead of benchmark labels, accuracy rises from 87% to 89%. Planted defects confirm that the rubric makes judges stricter. Disagreements with benchmark labels should be reviewed, not counted as judge errors. 

---
# How Many Agents Can an LLM Route Over? Accuracy, Latency, and Cost in a Production Multi-Agent Routing System 

**Authors**: Yue Zhang, Nhan Nguyen, Radhika Bhargava  

**Link**: [PDF](https://arxiv.org/pdf/2612.45484)  

**Abstract**: With the rapid increase in sub-agents (tools, or skills), routing at scale becomes a critical bottleneck in building effective multi-agent systems. Listing all sub-agents in the native function-calling interface or prompts fails at scale due to limited context length, attention degradation, and prohibitive latency and cost. Several work investigated finetuning retrieval models with a large collection of curated tool-use datasets or enriching embedded texts with agent pre-execution traces. However, these solutions are not deployment friendly in practical applications. The current work employs a three-staged, training-free approach that combines semantic search, cross-encoder reranker and LLM selection, all using the off-the-shelf models. The approach is validated on an internal, real-world enterprise routing dataset (1.2K+ sub-agents) curated from the production traffic at AWS Support. The results demonstrate that the three-stage approach strike balance between routing performance, latency and cost despite its simplicity, elevating the routing performance of the smaller Haiku 4.5 model to Opus 4.8 level with only 10% of the Opus model cost. On a public benchmark (9.7K+ sub-agents), our training-free approach reaches performance comparable to the fine-tuned model. We share learning from the production deployment, along with several ablation study and investigation on the effective capacity that LLM can route over, providing insights and practical guidance for practitioners building agent routing for multi-agent systems at scale. 

---
# Preference elicitation without a fixed method: inferring a multi-criteria method and its parameters with a prior-data fitted network 

**Authors**: Gilles Dejaegere  

**Link**: [PDF](https://arxiv.org/pdf/2612.45468)  

**Abstract**: Elicitation procedures in multi-criteria decision aid infer the parameters of a method from the answers of a decision maker to a few questions. The method is usually fixed before the elicitation starts, and the answers serve only to set its parameters. We propose to infer the method together with its parameters. A prior-data fitted network is a neural network trained once on simulated decision makers. It receives the answered questions and returns, in a single evaluation, a posterior probability for each of six methods and a distribution over the parameters of each of them. The simulated decision makers answer with noise, and may be indifferent or unable to compare. The next question can be chosen as the most informative about the method or about its parameters. With chosen questions, the most probable method is the true one for 56% of simulated decision makers after 10 answers and for 80% after 25. These shares are those of the posterior computed by sequential Monte Carlo, which suggests that they are limited by the information in the answers and not by the network. The set of the most probable methods that gathers 80% of the probability holds 2.8 methods after 10 answers and 1.7 after 25, and contains the true method for about nine decision makers in ten. The ranking of the elicited model agrees with that of the decision maker almost as well as when the true method is given, and better than when one method is assumed for all decision makers. 

---
# Bridging Perceptual and Analytic Dynamics via Function Alignment 

**Authors**: Yuxuan Wu, Gus Xia  

**Link**: [PDF](https://arxiv.org/pdf/2612.47187)  

**Abstract**: Human modeling of complex processes often involves multiple representations that capture different aspects of the same underlying reality. Information available in one representation can help us predict how another will evolve. Many approaches exploit this relationship by mapping the representations into a shared space and predicting their evolution with a single model. Yet the predictive functions best suited to these representations may differ considerably in their structure and inductive biases. We study how to preserve these functions while sharing information across representations. We consider two temporally paired representations of a physical process: high-dimensional perceptual observations and analytic states that capture physical regularities. We learn the perceptual dynamics from data and specify the analytic dynamics through explicit rules. We propose bidirectional function alignment, coupling the two predictors through independently trained adapters. Each adapter allows one predictor to use the other's history to correct errors it would otherwise make in isolation. Given an initial sequence of paired observations and states, the two predictors generate their respective trajectories without further observations. Each prediction then becomes part of the history on which both predictors rely. We analyze when a shared feature space constrains joint prediction and how errors propagate through this feedback loop. Across four settings ranging from controlled simulations to real-world storm nowcasting, the aligned predictors achieve lower mean and final-step errors in both domains than two unified baselines. By disabling each direction in turn, we show that a predictor can benefit from the corrections it supplies. We call for a broader view of multimodal alignment that encompasses both the representations of a process and the functions that predict its evolution. 

---
# Selection Regret: Validating Automatic Evaluators for Robot Policies 

**Authors**: Dongda Li, Senem Velipasalar  

**Link**: [PDF](https://arxiv.org/pdf/2612.47170)  

**Abstract**: Automatic evaluators choose which robot policy to deploy, yet they are validated by rank correlation with real-robot success over three to eight policies. A rank correlation does not say whether the evaluator's top pick is the best policy or what a wrong pick costs. We introduce a decision-level audit. It reports the pick, its selection regret (how much worse the pick is than the best policy under a human reference), and the uncertainty of both the regret and the reference. We apply it to eight open-weight evaluator configurations on two real-robot benchmarks. On ArmnetBench, two evaluators whose rank-correlation intervals overlap (+0.52 and +0.43) pick the winner and a policy 12.5 success points worse. Neither correlation is significant under an exact permutation test, and counting suboptimal rollouts as successes swaps them and keeps both picks. A scorer that prefers shorter clips detects success better than every evaluator, yet its pick costs 18.2 points. On RoboArena, we use double-blind human comparisons over 5,106 episodes of seven policies. Every evaluator with a positive rank correlation picks the reference winner or a near-tied runner-up when it sees the exterior camera, so these picks cost little. Of 36 published evaluator-reality correlations over four or more policies, 25 cannot rule out zero. Each finding rests on one benchmark, and the RoboArena cost analyses are exploratory. We release the code, the human reference, and a report-card script at this https URL. 

---
# WoRV-0: Native Robot Control with Memory and Reasoning from Simulated Demonstrations 

**Authors**: Suhwan Choi, Jaeyoon Jung, Seonghu Jeon, Woojin Cheong, MinSeo Kim, Tongmin Kim, Jin Hyeon Kim, Junsu Kim, Kyochul Jang, Junhyeok Choi, Hyunkoo Lee, Seungryong Kim, Youngjae Yu, Sunghwan Hong, Yunsung Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.47164)  

**Abstract**: Frontier vision-language models (VLMs) can control robots through their native text interface even on tasks that require memory and reasoning. On RoboMME, zero-shot success reaches 92.1% for GPT-6 Astra but only 2.6-18.5% for the three open-weight robot control VLMs we evaluate. We introduce WoRV-0, a compact 9B VLM trained in simulation to remember, reason and act. It remembers evidence that is no longer visible, infers rules from the outcomes of its actions and controls the robot through Adaptive Keypose, a text-based action representation that specifies how to move and when to request feedback. Our data engine provides supervision for all three abilities by recording what an expert observes, remembers and decides throughout each demonstration. After just 401 H200 GPU-hours of supervised robot training on 26K simulated demonstrations, a single checkpoint achieves 93.1% success on RoboMME, scores 33.8 on the Mind2Act World Clean validation split and reaches 71.5% success on LIBERO-PRO. WoRV-0 uses about 1/82 of the robot training GPU-hours and 1/84 of the model time per LIBERO-PRO episode reported for PEAR. Our model weights, code, and data are available at this https URL 

---
# Federated Multimodal Learning for Multilabel Thoracic Disease Classification with LLaVA-Med 

**Authors**: Deepti Gupta, Lulu Xie, Akshay Mhatre, Noujoud Nader, Lavanya Elluria, Jia Zou  

**Link**: [PDF](https://arxiv.org/pdf/2612.47157)  

**Abstract**: Automated multilabel thoracic disease classification has substantial clinical value, yet multimodal data and patient privacy constraints complicate AI deployment. We present a federated multimodal learning framework for classifying 14 thoracic conditions using chest X-rays, free-text radiology reports, and structured patient metadata from MIMIC-CXR-JPG, MIMIC-CXR, and MIMIC-IV. We systematically benchmark two embedding pipelines across seven federated aggregation strategies (FedAvg, SCAFFOLD, FedProx, FedNova, FedAdam, FedYogi, and FedAdagrad): a baseline combining independent unimodal encoders (DenseNet-121 and BioBERT) and a medical vision-language model (LLaVA-Med) for joint image-text encoding. Both pipelines use frozen encoders and federated training of lightweight classification heads, keeping patient data local. Experiments under subject-wise client partitions demonstrate that joint vision-language representations consistently outperform independent unimodal features across federated settings. FedAvg achieves the best performance with LLaVA-Med (98.53% micro F1, 97.63% macro F1, and 98.68% AUROC), while SCAFFOLD achieves the best baseline performance (94.15% micro F1, 90.20% macro F1, and 89.26% AUROC). These findings demonstrate the effectiveness of domain-specific joint vision-language representations for privacy-conscious, report-informed federated multilabel thoracic disease classification. 

---
# Trojan Workers in Decentralized LLM Inference 

**Authors**: Niccolò Ronchetti  

**Link**: [PDF](https://arxiv.org/pdf/2612.47153)  

**Abstract**: Decentralized AI worms such as Akvan shard an open-weight large language model (LLM) across compromised edge and IoT devices to generate exploits without a central server or kill switch. Because the weights are public, a defender can join the swarm with a honeypot (Trojan) worker hosting one interior layer to quietly sabotage generated code. Prior work assumes peer-to-peer activation monitors easily catch fake workers. We test whether a Trojan worker can evade those monitors and still achieve defensive disruption. We run an exact local simulation of layer-sharded inference on two open-weight models (Ministral-3-8B and Qwen3-4B) and evaluate generated Python programs in an isolated unit-test sandbox. Our stealthy Trojan worker estimates the next token from its single layer's hidden state alone, then nudges activations strictly along directions typical of normal runs and within normal magnitude bounds. Our single-layer Trojan strategy succeeds at both evading statistical anomaly monitors and altering generated code. Aligning edits with normal activation directions drops per-token detection AUROC from near-perfect on random or norm-matched noise down to near-chance, avoiding rollback alarms so most tokens still flow through the Trojan worker. These stealthy edits alter generated Python programs on roughly half to over two-thirds of affected tasks and break working solutions, though aggregate pass@1 stays flat on compact 4B-8B models because breaking working programs is offset by flipping failing outputs into passing. Overall, single-layer monitor evasion with active output perturbation is achievable in layer-sharded swarms, leaving net functional sabotage to be tested on larger models or with coordinated multi-layer workers. 

---
# Grounding Video Understanding in 4D Motion Evidence 

**Authors**: Xuejun Zhang, Jiateng Liu, Jeonghwan Kim, Cheng Qian, Jiarui Yao, Hui Ren, Heng Ji  

**Link**: [PDF](https://arxiv.org/pdf/2612.47136)  

**Abstract**: Despite recent advances in video understanding, vision-language models (VLMs) still struggle to understand and reason about motion. A key challenge is establishing how a scene changes across frames and connecting those dynamics to the objects and events referenced by a question. To address this challenge, we propose a training-free framework that grounds video understanding in motion evidence from a frozen 4D perception model. Our query grounding localizes the relevant objects over time, while object-initialized point tracking establishes correspondences across frames. These correspondences support measuring the motion of these objects and how it changes over the video. We further incorporate camera motion and organize these complementary observations into query-grounded motion evidence. By connecting geometric measurements to the objects and events in the question, this evidence provides VLMs with an explicit basis for motion reasoning alongside the video's visual context. Experiments across five video benchmarks and five VLMs demonstrate substantial gains in motion understanding and reasoning, outperforming visual prompting and supervised fine-tuning on average. Averaged over these models, accuracy increases from 31.27% to 40.15% on TOMATO, and macro AP on CameraBench increases from 33.70% to 60.21%. Further analyses show that explicit directional meaning and quantitative magnitude are complementary, highlighting the importance of how geometric information is organized for language-based reasoning. The project page is available at this https URL 

---
# Stochastic Geometric-Based Modeling for Partial Offloading Task Computing in Edge-AI Systems 

**Authors**: Hamid Saeedi, Ali Nouruzi  

**Link**: [PDF](https://arxiv.org/pdf/2612.47113)  

**Abstract**: This paper proposes a cooperative framework for resource allocation in multi-access edge computing (MEC) under a partial task offloading setting, addressing the joint challenges of learning performance and system efficiency in heterogeneous edge environments. In the proposed architecture, selected users act as edge servers (SEs) that collaboratively assist others alongside a central server (CS). A joint optimization problem is formulated to integrate model training with resource allocation while accounting for data freshness and spatial correlation among user tasks. The correlation-aware formulation penalizes outdated and redundant data, leading to improved robustness against non-i.i.d. distributions. To solve the NP-hard problem efficiently, a projected gradient descent (PGD) method is developed. The simulation results demonstrate that the proposed cooperative approach achieves a balanced delay of 0.042 s, close to edge-only computing (0.033 s) and 30% lower than the CS-only mode, while improving clustering accuracy to 99.2% (up to 15% higher than the baseline). Moreover, it reduces the central server load by nearly half, ensuring scalability and latency compliance within 3GPP limits. These findings confirm that cooperation between SEs and the CS substantially enhances reliability and performance in distributed Edge-AI systems. 

---
# Widening Mathematics: On the Two Foci of Mathematics in the Age of AI 

**Authors**: Raffaele Marco Carbone, Marco D'Ambra  

**Link**: [PDF](https://arxiv.org/pdf/2612.47111)  

**Abstract**: It seems that a new pattern has been settling in mathematics: results obtained with AI models are announced together with a formal version for proof assistants, while academics and experts struggle reading the proofs and understanding them. Terence Tao describes this as a transition from scarcity to abundance of proofs. The ensuing debates - whether technical, institutional or epistemological - mostly seek new shared values and practices, while barely touching a prior unexpressed question: what mathematics is. We suggest thinking of mathematics as an ellipse with two foci. One focus, production, cares about expanding the corpus of formalized knowledge. Another focus, understanding, cares about appropriating and reinterpreting it for peers in mathematics or in other disciplines, for society and for the generations to come. We propose a brief historical summary to argue that, for centuries, the two foci coincided in practice: mathematics looked like a circle with the humans at its center. Mathematical formalism, developed at the beginning of the modern era to free the human mind from calculation, opened the way to separating the two foci, which nonetheless remained almost overlapped. AI pulls the foci clearly apart. Mathematics does not split into two disciplines: it can be described as one curve, with two visibly distinguished foci. More precisely, we argue that mathematical objects exist on the trajectory drawn by the two foci: their mode of being requires two distinct and equally legitimate kinds of work, each with its own felicity conditions. 

---
# EchoCUA: Accelerating Computer-Use Agents with Lossless Speculation on Tokens and Screenshots 

**Authors**: Xiangru Jian, Zhiang Wu, Lingwei Gu, Wei Pang, Jimmy Lin, Hong Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.47105)  

**Abstract**: Computer-use agents (CUAs) alternate between multimodal LLM calls and post-action waits for the graphical interface to update. Existing CUAs generate repetitive outputs during decoding and rely on fixed post-action delays, making them inefficient and leaving the GPU underutilized. To address these bottlenecks, we introduce EchoCUA, a lossless acceleration system that reuses earlier responses to accelerate decoding and repurposes post-action waits for speculative early inference. During decoding, EchoCUA merges candidate continuations retrieved from earlier responses with those from a lightweight draft model into a speculation tree verified in a single forward pass. After each action, EchoCUA uses adaptive visual stabilization to release screenshots promptly while concurrently prefilling shared context and launching speculative inference on candidate screenshots. Experiments on OSWorld and MobileWorld show that EchoCUA achieves a 1.55x-3.09x decoding speedup and reduces end-to-end task time by 39.7-53.8% over the autoregressive baseline while preserving task success rate. 

---
# Synthetic Corpus Callosum: Generative Affine Relays Beyond Plato's Key and the Rank of the World Conjecture 

**Authors**: Zida Liang, Wencai Ye, Wenjin Wu, Peng Jiang  

**Link**: [PDF](https://arxiv.org/pdf/2612.47086)  

**Abstract**: Most interpretability methods inspect language models through collections of local probes or single-behavior interventions, making it difficult to study how a model's entire latent space supports ongoing computation. We introduce Synthetic Corpus Callosum, a generative affine relay that connects the early layers of one frozen language model to the upper layers of another through a single static affine map $z_t = Wx_t + b$. Using strictly causal cross-tokenizer alignment and full-vocabulary output KL distillation through the frozen reader, we bridge frozen models across distinct families, tokenizers, attention architectures, and scales up to 31B parameters without updating either backbone. Unlike prior stitches limited to perplexity or multiple-choice scoring, our relays generate autonomously at near-native quality on demanding reasoning benchmarks -- reaching 82.2% on GSM8K at 30B scale and 75.8% on MATH-500 across scales via pure distillation, while matching the 31B donor's single-order likelihood accuracy on GPQA Diamond (42.9%) -- and generalize zero-shot across languages and visual inputs. This framework contains Plato's Key as a single-position special case, redirecting factual recall zero-shot without swap supervision. Treating $W$ as a direct causal instrument reveals that end-to-end re-embedding through a rank-64 bottleneck (2.5% of 2,560 hidden width) already reaches 66.4% SQuAD and 58.6% GSM8K on matched within-family splits. Together with directional and task-stratified rank analyses, this motivates the Rank of the World conjecture: even if the shared Platonic representation of world structure is intrinsically nonlinear, it can be linearly embedded into a compact, task-stratified linear ambient subspace transferable across models. 

---
# Rethinking Evaluation Awareness in LLMs: What are we Measuring? 

**Authors**: Darpan Aswal  

**Link**: [PDF](https://arxiv.org/pdf/2612.47083)  

**Abstract**: Large language models can often recognise when they are being evaluated and deceptively `hide' their capabilities, undermining human oversight. Recent work monitors and steers this evaluation awareness (EA) with standard interpretability tools. However, such tools are only useful if EA benchmarks capture a representation that is disentangled from input confounds such as prompt register, concentrated for easy control, shared across benchmarks to generalise to unfamiliar environments, and causally used by the model. We test this against register controls, which mimic the benchmarks' surface contrasts without evaluation vocabulary. Across two reasoning-model families, the controls rival the benchmarks in monitoring, geometry and, partly, steering, and benchmarks align more with them than with each other. Current EA benchmarks might thus measure their own contrasts rather than a shared phenomenon. 

---
# Discovering Efficient Formulas from Code World Models 

**Authors**: Kai Ruan, Hao Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.47064)  

**Abstract**: Frontier coding agents increasingly build interactive three-dimensional worlds, games, and procedural videos as standalone single-file HTML programs in this http URL, WebGL2, and OpenGL Shading Language (GLSL). Without external asset files or precomputed lookup textures, these world modeling codes simulate classical, quantum, and relativistic physical laws directly at runtime. Yet when closed-form expressions are unknown or unstable in single-precision shaders, coding models fall back to coarse numerical loops such as Newton iteration, Riemann quadrature, and fixed-step trajectory integration. These runtime loops inflate arithmetic cost. They also introduce discretization banding, horizon staircases, and secular trajectory drift. We study automatic discovery of closed-form analytical laws from executable world modeling codes. Our autonomous neuro-symbolic agent mines physical simulation loops from open-source worlds and synthesizes converged continuum reference solvers. It verifies dimensionless coordinate reductions via a nearest-neighbor sufficiency test, actively samples curved singular boundaries, and pairs symbolic regression with interval-arithmetic pole certification. Evaluated across 3,183 standalone single-HTML repositories and 32 physical kernels in eight domains, our discovered formulas cut arithmetic cost by over an order of magnitude while surpassing the continuum accuracy of the original finite-step loops on over half of all tasks. Dropping certified formulas back into complete standalone worlds delivers large runtime speedups and removes visual discretization defects. 

---
# DyBenchEval: A Comprehensive Evaluation Suite for Measuring LLM-as-Dynamic-Benchmarker 

**Authors**: Pei Ke, Jingye Wang, Maolin Sun, Lan Wang, Haitao Peng, Bosi Wen, Enping Hu, Ruyi Luo, Minlie Huang, Ke Qin  

**Link**: [PDF](https://arxiv.org/pdf/2612.47046)  

**Abstract**: Dynamic benchmarking is an essential research direction in the evaluation of large language models (LLMs) to avoid data contamination. Although existing works have proposed LLM-based methods for dynamic benchmarking, a unified paradigm for performance comparison among different LLMs remains lacking, which hinders researchers from model selection for specific domains and tasks. To address this challenge, we propose a comprehensive evaluation suite called DyBenchEval, including a novel seed dataset across 4 domains and 7 tasks as well as multi-aspect evaluation metrics. A cross data filling method is utilized for high-quality data augmentation with domain/task-level similarity, aiming to overcome the data scarcity problem. For automatic metrics, we consider coherence, correctness, and diversity of LLM-generated evaluation samples, simultaneously measuring the respective quality of generated questions / answers and the relationship between them. Extensive experimental results on DyBenchEval reveal deficiencies in 11 mainstream closed-source and open-source LLMs when dealing with dynamic benchmarking across different domains and tasks. 

---
# TickSSM 4: Bounded-Drive Oscillatory State Space Models for Full Limit Order Book Microstructure Forecasting 

**Authors**: Anubhav Pandey  

**Link**: [PDF](https://arxiv.org/pdf/2612.47039)  

**Abstract**: Trade-only continuous-time state space models (SSMs) offer O(1) streaming memory on irregular financial streams but miss multi-level limit order book (LOB) liquidity, oscillatory order-flow dynamics, bounded unseen-asset stability, and spread-crossing execution realism. We introduce TickSSM 4, a compact L2+trade model family (Nano 178.6K, Micro 389.0K, and Base 1.43M requiring 11.4 to 72.0 KB of O(1) FP32 state), built around four components: a scale-invariant 10-level L2 + book-delta (\Delta B_t) spatial encoder; a Bounded-Drive Oscillatory ZOH block pairing real exponential and 2x2 damped rotary complex modes under a convex tanh drive that provably guarantees |s_t^{(r)}| <= 1 and ||z_t^{(c)}||_2 <= \sqrt{2} (cutting unseen-asset peak state norm 10.1x from 9.63 to 0.96); a residual hybrid GRU with exact Log-HAR anchoring; and an execution-aware multi-horizon head accelerated by fused FP32 Triton kernels (21x to 52x faster than PyTorch loops, 0.00 carry error). On 3.53M Near-OOT events (Jun 2025, unseen DOGE/XRP), all three tiers beat HAR-L2, 74-feature LightGBM-L2 (+670.8 bps), Ridge-L2, frozen 3.54M TickSSM 3 (-554.7 bps), and matched DeepLOB-GRU (+782.0 bps) on 60s net-of-spread PnL, reaching +1,015.0 bps (Base) and +992.1 bps (Nano INT8). Under 4 to 6 month Far-OOT stress (8.37M events, unseen SUI/AVAX), every baseline turns negative (-398 to -813 bps) while TickSSM 4 Base INT8 stays profitable (+344.4 bps, QLIKE 0.210). On 21-month OOT 60-day SUIUSDT, Base achieves +0.816 pooled VolIC and 0.346 QLIKE (3.42x lower than TickSSM 3). 

---
# When Is Branching Structure Learnable? Detection and Assignment Thresholds from Sparse Longitudinal Data 

**Authors**: Tawsik Jawad, Vikram Ravindra  

**Link**: [PDF](https://arxiv.org/pdf/2612.47037)  

**Abstract**: Many sequential processes share an early course and then split into distinct branches. Algorithms that learn such branching structure are widely used, but it is not known how much data they need, or when a learned split could have been told apart from a single unbranched course. We answer this in the setting where each observation's position along the progression (its progression time) is known. We show that a matched-filter summary loses no information, so that the timing of observations matters only through a single per-unit exposure $R$, and the problem is governed by the signal-to-noise ratio $\beta^2=\delta^2R/\sigma^2$, where $\delta$ is the branch separation and $\sigma$ the noise level. Learning the structure then splits into three tasks with different thresholds: detecting a branch needs $\beta^2=\Theta(\sqrt{p/n})$, assigning most units needs $\beta=\Theta(1)$, and assigning every unit needs $\beta^2\approx2\log n$. As the number of units $n$ grows, the first falls, the second is unchanged, and the third rises. We prove matching bounds for detection, an impossibility result and a spectral algorithm for assignment, and show that the impossibility results hold when progression time must be learned. Without a noise model, detection depends on how units deviate from the trunk, and when the deviations are only known to be unimodal it is no easier than assigning most this http URL four observations per unit, archetypal analysis, Slingshot, and a deep clustering model report a branch in 45--100\% of draws on no-branch controls from a turbofan simulator and lineage-traced cells, whereas our test reports none and detects the true branch with sufficiently many observations. 

---
# On JEPA Isotropy 

**Authors**: Thomas Y.L. Lin, Han Liu, Jerry Yao-Chieh Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.47036)  

**Abstract**: We study the empirical risk minimization (ERM) of linear Joint-Embedding Predictive Architecture (JEPA) and identify its key conditions for optimality. By casting the embedding bottleneck as a rank constraint, we formulate JEPA as a reduced-rank regression problem and study ERM via standard oracle inequality. We show that JEPA's oracle risk decreases as its encoder retains more features until it saturates at the bottleneck. Complementarily, JEPA's excess risk is governed by the spectrum of its predictions. JEPA thus reaches optimality at a flat prediction spectrum without requiring an isotropic embedding. We term these conditions predictive isotropy and encoder isotropy, respectively. We establish that the former, enforced by a regularizer, subsumes canonical JEPA designs based on the latter. Experiments corroborate our theory, and our regularizer lowers the test risk and generalization gap of the existing paradigm. 

---
# Bounded Visual-Token Memory for Streaming VLMs: Structural Priors, Granularity, and Readout Dilution 

**Authors**: Haomin Luo, Ersha Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.47016)  

**Abstract**: Streaming vision-language models (VLMs) must retain visual evidence online before a query arrives under strict persistent-byte and active-token bounds. Prevailing caches adapt token eviction, cumulative attention, or prototype merging without isolating write rules from spatio-temporal granularity, readout formatting, and frozen decoder ceilings. We formulate post-projector visual-token memory under a hard dual-budget contract (<= 2.00 MiB persistent state, 139:1 compression on 1,112-frame 224x224 streams; active readout B <= 512 tokens) and introduce Set-Conditioned Event-Evidence Utility Memory (SEU-Mem), pairing an uncompressed recent FIFO with a discrete event bank, 16-byte four-scalar headers, bounded [0,1]^8 set features, and non-blending BoundaryKeep linking. Across >280,000 evaluations on Qwen2.5-VL-3B-Instruct spanning four-regime stress panels, EgoSchema-500, and StreamingBench-1375, three empirical laws emerge. First, eliminating sequential index truncation and hidden tanh saturation (93.75% -> 0.00%) lifts zero-parameter SEU-Prior to 43.75% (Main-96), 33.72% (T1-952), and 47.20% (EgoSchema-500); 10-seed counterfactual learning raises internal recurrence exactness (44.17% -> 65.83%) yet shifts QA by <= 1.20 pp. Second, iso-byte spatial-to-temporal pooling (64 -> 16 tokens/slot, 7 -> 25 timepoints at 3.09 ms/frame) lifts all six policy families on EgoSchema-500 (+1.40 to +3.60 pp; exact-448-token check +3.00 pp), while improving discrete-slot policies (+1.00 to +10.77 pp) and degrading prototype mergers (KeyRec -2.05 pp, SelectStream -4.41 pp) on T1-952. Third, doubling storage (S=512 -> 1,024) raises cue retention (30.94% -> 40.83%) but drops QA by -7.61 pp via softmax dilution, whereas pure-visual MMR readout (128 tokens) gains +3.12 to +7.81 pp and in-budget relational text causes visual displacement (-14.58 pp) and numeric interference (-62.50 pp). 

---
# InStep: Inline Non-intrusive Step Token for Error Prediction 

**Authors**: Djalil Chikhi, Amal Zouaq  

**Link**: [PDF](https://arxiv.org/pdf/2612.46940)  

**Abstract**: One wrong step can spoil a whole reasoning trace. Checking steps generally requires running a second model, a process reward model (PRM), over the finished trace. The hidden states of the model writing the trace carry signs of whether a step is correct, but they are made to predict the next token, not to judge the step. We present InStep (Inline Non-intrusive Step Token for Error Prediction), a lightweight probe that has the frozen model judge each step as soon as it is written. It adds two trained tokens per step, one that marks where the step starts and one from which the verdict is read, with 0.31M trained parameters. On the ReProbe benchmark, InStep beats every other probe and PRM on average, with 0.652 PR-AUC against 0.604 for ReProbe, which has 26 times more parameters. Up to the first error of a trace it is on par with the strongest 7B PRM, and after it, InStep leads the PRMs and ReProbe. It comes close to that PRM on ProcessBench's human labels. At test time, it selects answers as well as that PRM in a fraction of the time and gives the lowest risk when unreliable traces are set aside. 

---
# Neural Network Programming Across Architectures and Modalities 

**Authors**: Mohan Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.46933)  

**Abstract**: A trained neural network contains many high-level functions that are difficult for humans to implement through conventional programming. A general mechanism for people to understand, extract, and invoke these functions directly has long been lacking. We propose a method for programming neural networks that uses techniques including unsupervised concept discovery and unpaired semantic alignment to help people understand a network's internal computations, construct new programs, and extend what the network can do.
In robotics, a model trained only on individual skills used this method to perform two composite tasks unseen during training with a 94% success rate and no parameter updates. We discovered and invoked high-level functions within a world model, including one that determines whether a gripper is holding an object. When scenes changed, we used auxiliary visual observations to modify internal propositions, raising task success on LIBERO-Plus from 45.69% to 77.32%. In physical dynamics, simply combining a high-level function with binary search gave the model a new ability to compute the minimum force required to tip an object over. We also obtained promising results in audio, financial time series, and other domains.
Building on these findings, we implemented NFunc, a neural network programming system that provides a common programming interface and runtime for describing, encapsulating, invoking, and composing neural functions. People can independently extract, invoke, and combine high-level functions within neural networks to give them capabilities beyond their training objectives. This opens a line of research into how AI capabilities can grow beyond increases in model scale. 

---
# MnemBound: Fragment-Faithful, Event-False Recall in Multi-Tenant Agent Memory 

**Authors**: Aditya Jain, Anmol Pandey, Liang Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.46914)  

**Abstract**: Multi-tenant agent memory systems face a security property distinct from cross-tenant leakage: even when access control is enforced and every retrieved fragment carries valid provenance to a real record in a real tenant, the agent's downstream recall of the event described by those fragments may fabricate facts across confidentiality boundaries. We call this fragment-faithful, event-false recall: every output component may be supported by a real retrieved fragment, yet the composed event does not correspond to any single event within one tenant boundary. The problem is compositional: fragment-level authorization and provenance do not imply event-level correctness.
We present MnemBound, a controlled boundary-integrity benchmark for multi-tenant agent memory. Across 14,400 responses from two open-weights instruction-tuned models, boundary-preserving retrieval produces 0 of 2,400 boundary-invalid recalls, while cross-boundary retrieval produces 2,378 of 2,400 boundary-invalid recalls (99.1%). This is a failure rate conditional on exposure: it measures what the agent does once evidence from several tenants reaches its context, not how often deployed systems put it there. Neither cautious prompting nor per-tenant block rendering materially reduces the failure. We further show that opaque fragment provenance is insufficient for post-hoc verification: reliable verification requires a trusted signal of whether the supplying fragments share a boundary, which a store can provide without revealing tenant identity. 

---
# Emergence of Consciousness Traits in a SLM 

**Authors**: Shailesh Rana  

**Link**: [PDF](https://arxiv.org/pdf/2612.46902)  

**Abstract**: A small language model developed narrow forms of four traits of consciousness simply by learning to predict a simulated world, without ever being taught or rewarded for them. The four traits are access (using a fact from earlier), self-modelling (forecasting what its own actions change), metacognition (being less sure when things may have changed unseen, and choosing when to check) and integration (combining separate facts). We tested each trait only as an ability and claim nothing about subjective experience. First, we trained the model from scratch on web text filtered to remove anything that could teach it to imitate consciousness or its traits, such as fiction, dialogue, and writing about selves and feelings. Next, we trained it to forecast events and choose actions in a simulated environment. Nothing in this training described or rewarded a trait. The only reward was for accurate forecasts. Across five separate training runs, narrow forms of all four traits appeared every time. On tests of access, for example, the model passed 75%, compared with 9% for a forecaster that ignores the earlier fact. For metacognition, the model learned to check more often when checking could help, but it also checked somewhat more when it could not. Integration was the weakest of the four. Our main contribution is a logical account of what an environment must contain before each trait can improve forecasts, and of how each trait then develops. 

---
# How Much of the Night Do You Need? Task-Specific Temporal Budgeting for Polysomnography Prediction with Foundation Models 

**Authors**: Boshra Khajehpiri, Fiona C. Baker, Massimiliano de Zambotti, Eric Granger, Mohamad Forouzanfar  

**Link**: [PDF](https://arxiv.org/pdf/2612.46860)  

**Abstract**: Overnight polysomnography (PSG) captures physiological dynamics from micro-events of seconds to sleep architecture spanning hours, yet how much temporal context deep-learning predictions require, and how this varies across different tasks, remains unclear, with consequences for performance and computational cost. We study this systematically across seven clinical and demographic tasks in ~16,000 subjects from four National Sleep Research Resource cohorts, using a pretrained SleepFM encoder with three sequence heads (bidirectional LSTM, Transformer, mean pooling) at six context lengths (30 s to 240 min). Our results distinguish context-sensitive tasks, which demand longer temporal context, from those whose performance can be recovered using short contexts and inference-time aggregation, without extended modeling. Performance follows power-law scaling, letting expensive long-context accuracy be predicted from inexpensive short-context models with high fidelity, and clarifying when longer context justifies its cost. 

---
# Does Difficulty Survive Rewording? Formulation Sensitivity of LLM Difficulty Representations 

**Authors**: Riccardo Lunardi, Stefano Civelli, Kevin Roitero, Gianluca Demartini  

**Link**: [PDF](https://arxiv.org/pdf/2612.46852)  

**Abstract**: Large language models (LLMs) have been shown to encode information about the difficulty of the problems they process. However, it remains unclear whether these representations capture the difficulty of the underlying problem or are sensitive to how that problem is formulated. In this work, we investigate the robustness of difficulty representations in LLMs under meaning-preserving paraphrases. Using 3,975 mathematical questions from the AMC subset of the Easy2Hard benchmark, we generate ten paraphrases per problem and train linear probes on layer-wise representations from eight instruction-tuned LLMs to predict ground-truth difficulty. We evaluate probe generalization across original and paraphrased formulations of the same problems. Our results show that difficulty remains decodable across formulations but is not formulation-invariant, despite the underlying problem remaining unchanged. We further investigate this sensitivity through semantic and lexical similarity, accuracy, and controlled benchmark exposure through fine-tuning. These findings imply that difficulty estimates derived from canonical benchmark wording may not carry over to differently worded requests, so difficulty-aware evaluation should be tested across formulations. 

---
# Political Cycles in AI Safety Research 

**Authors**: Philine Widmer, Oliver Vanden Eynde, Dominic Rohner  

**Link**: [PDF](https://arxiv.org/pdf/2612.46833)  

**Abstract**: Artificial intelligence (AI) safety is a global public good, and developers may fail to internalize negative AI safety externalities on third parties, leading to inefficiently low levels of AI safety research. This implies a role for state intervention; yet public support exposes AI safety research to political cycles. Administrations may give priority to dominance in an AI "arms race" over public safety. The current contribution studies how such political cycles affect AI safety research. In particular, we exploit a U.S. policy change in January 2025 as a natural experiment. We draw on a newly assembled corpus of 371,877 research papers on AI (from arXiv preprints) and trace the relative intensity of AI safety research in institutions with more versus less federal research funding, before and after the reform. While the number of safety papers continued to grow in every group we track, from 2025 on, the safety share fell by 0.86 percentage points more for papers at the 75th than at the 25th percentile of National Science Foundation (NSF) exposure, corresponding to about 6% of the pre-period mean. Moreover, the U.S. safety research share dropped by 3.0 percentage points relative to the U.K., amounting to about a fifth of the pre-period mean. Relative to Chinese universities, whose safety share kept rising, it dropped by 1.3 percentage points. We conduct an extensive analysis of the mechanisms and transmission channels. The results are consistent with researchers responding quickly and significantly to sudden changes in science policy. 

---
# Synapo: Contrastive Character Learning for Image-Based Phylogenetic Inference 

**Authors**: Yang Song, Yan Li, Lingfa Meng, Zhongxiang Dai, Samir Bhatt, Hengguan Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.46814)  

**Abstract**: Inferring evolutionary relationships from photographs requires more than visual similarity. Visual foundation models provide rich continuous features, but these representations are not explicitly trained to distinguish candidate tree topologies. Meanwhile, established maximum-likelihood tools infer evolutionary relationships from character states, requiring a suitable representation to connect continuous visual features to their discrete-state models. We introduce Synapo, a phylogenetic Boltzmann machine that learns discrete visual features, called characters, with soft state assignments. To learn characters that distinguish tree structures, we design a topology-contrastive loss that compares candidate-tree likelihoods and favors the relationships specified by training reference trees. Experiments on synthetic and real-world benchmarks show improvements over strong image-based baselines, with ablations and feature analyses examining the role of each design choice. 

---
# Tropical Cyclone Recurving Detection Using Deep Learning 

**Authors**: Niladri B. Puhan, Hemant Kumar, P. S. Raghava Reddy, Sandeep Pattnaik, Smarth Bansal  

**Link**: [PDF](https://arxiv.org/pdf/2612.46806)  

**Abstract**: This study investigates a deep learning-based temporal anomaly detection framework for identifying tropical cyclone recurving events from cyclone-centred infrared satellite imagery. A shared ImageNet-pretrained ResNet50 backbone extracts features from image pairs separated by three hours. The extracted features are concatenated, projected into a 2048-dimensional embedding space and $L_2$-normalized. Feature adaptation combines a compactness objective with an Elastic Weight Consolidation (EWC)-inspired regularizer to learn a normal-reference representation. Anomaly scores are then computed using the mean Euclidean distance to the two nearest reference embeddings. The framework is evaluated on twelve tropical cyclones, with four used for normal-reference training and eight for testing. For each test sequence, the maximum anomaly score is selected as a candidate temporal anchor and compared with the available reference recurving annotations. Exact temporal alignment is obtained for four cyclones, while seven exhibit a discrepancy of no more than three hours. These results indicate the potential of satellite-based temporal anomaly analysis using deep learning for retrospective recurving localization. 

---
# Discovering explicit mechanics formulations with agentic AI 

**Authors**: Chang Sun, Zhaoyang Hu, Daijun Hu, Hou Yi Chia, Wentao Yan  

**Link**: [PDF](https://arxiv.org/pdf/2612.46805)  

**Abstract**: Discovering explicit formulations in mechanics requires determining which physical mechanisms govern a response and how to represent their interactions mathematically. This work investigates whether artificial intelligence (AI) agents can undertake these scientific tasks across eight diverse mechanics problems through a common process of inquiry. Drawing on established domain knowledge and high-fidelity numerical evidence, the agents autonomously conduct controlled numerical experiments to diagnose omitted mechanisms, derive distinct mathematical formulations ranging from analytical relations to coupled boundary-value problems and state-evolution laws, and delineate their limits of validity. The resulting explicit formulations substantially outperform classical approximations, rival or surpass recent specialized methods and approach or match the accuracy of simulation-based methods across multiple regimes. These findings suggest that the process of model discovery itself can generalize across diverse physical regimes, revealing the potential of agentic AI to transform computational science from solving prescribed problems to constructing reusable scientific knowledge. 

---
# Understanding and Predicting Majority Voting Scaling Dynamics: A Probabilistic Perspective 

**Authors**: Yexiang Liu, Jie Cao, Zekun Li, Zhi Fang, Huaibo Huang, Ran He  

**Link**: [PDF](https://arxiv.org/pdf/2612.46804)  

**Abstract**: Test-time scaling has been widely used to improve reasoning in large language models (LLMs) and multimodal LLMs. Existing studies mostly focus on scaling paradigms, whereas the effect of scaling configurations remains underexplored. In this paper, we systematically investigate majority voting scaling across 20 models, 5 prompting strategies, and 6 sampling parameter settings on 9 text-only benchmarks and 4 multimodal tasks. Our experiments reveal two counterintuitive phenomena: (1) configurations favored at small sample budgets can become suboptimal at larger budgets, and (2) under a fixed configuration, voting accuracy can exhibit non-monotonic or declining trends as the number of samples increases. We characterize these phenomena as Majority Voting Scaling Dynamics and develop a unified probabilistic framework to explain them. By modeling voting through the configuration-induced answer distribution, we show how its modal structure determines the asymptotic ceiling and long-run scaling behavior. We further derive exact exponential convergence rates and prove that uniformly distributing probability mass among erroneous answers maximizes voting accuracy at every sample budget. These results explain why early leaders can be overtaken and how questions converging at different speeds produce the non-monotonic majority voting accuracy curve on the full dataset. Furthermore, we propose Dirichlet-Inferred Prediction (DirIP) to forecast voting performance at scale from a small pilot run. DirIP estimates the underlying answer distribution using a conjugate Dirichlet prior and evaluates voting accuracy via multinomial Monte Carlo simulation with exact tie averaging. Our method reduces the overall mean absolute error from 0.713 to 0.390 percentage points compared with the strongest baseline. 

---
# DuoRUA: Full-Duplex Human-Robot Interaction While Acting 

**Authors**: Yicheng Shi, Zhe Wu, Shiyuan Dong, Jianrong Cai, Yirun Sun, Xintao Chao, Peibo Sun, Yunkai Gao, Fang Chen, Yan Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.46803)  

**Abstract**: Recent robot agents react quickly once a person has spoken, but when the person speaks, and whether they speak at all, is taken as given. We let the robot change both with one sentence, because people can only object to a step that they know about. DuoRUA is a full-duplex robot-use agent that says its next step as soon as it is known, hears the answer while it talks and moves, and changes only the step that the answer refers to. Its mouth, ear and hand share one clock and one agenda of steps written by a vision-language model, in which every step has its own version and point of no return. We test it in simulation, with synthetic voices, simulated people and, in most tests, known object positions. After a wrong first choice, the sentence raises on-time success from 44.0% to 67.8%, about as much as a perfect ear does, because people speak up more often and earlier. Using the answer takes full duplex: when people talk over the robot, closing its microphone while it speaks costs 46.1 points, and a robot that listens only between steps never takes back a choice that it is already carrying out. The same layer makes Fast-RUA, an agent that drives the arm with its own code, interruptible: 44 of 120 changed requests end on time instead of 1. The announcement itself adds nothing there, because this agent stands still for over half of the time and people can object anyway. The early sentence pays when time is short, and faster agents will leave less of it. 

---
# Keep What You Know, Fix As You Go: Evolving Vision-Language-Action Models Beyond Demonstrations 

**Authors**: Mingxi Jiang, Zikang Chen, Xinran Yu, Yasutaka Narazaki, Ziying Song  

**Link**: [PDF](https://arxiv.org/pdf/2612.46774)  

**Abstract**: Self-training from verifiable outcome rewards has substantially improved the reasoning capabilities of large language models, yet directly applying this paradigm to recursive self-improvement (RSI) of generalist Vision-Language-Action (VLA) policies often induces performance degradation and skill forgetting. We trace this collapse to two coupled mechanisms: binary outcomes confound valid prefixes with post-divergence errors, driving prefix erosion under clipped outcome-broadcast RL; meanwhile, self-collected wins skew toward easy tasks and bend shared velocity fields inside a single Action Expert. We propose SOLVER, a scale-free framework updating a single Action-Expert LoRA from binary outcomes without test-time overhead by uniting divergence splitting with a proprioceptive gripper guard, competence-gated velocity anchoring under a Flow-ODE Grönwall bound, and multi-anchor polar-cone dual-QP consolidation. Across diverse VLA scales, manipulation suites, and zero-shot counterfactual transfer, SOLVER sustains monotonic recursive gains while curbing forgetting and compact-model collapse. 

---
# Large language models reflect clinical relatedness and social stigma, not patient-perceived illness control 

**Authors**: Sangzin Ahn  

**Link**: [PDF](https://arxiv.org/pdf/2612.46770)  

**Abstract**: Medical sociology distinguishes clinical pathology (disease), social judgment (sickness), and first-person experience (illness). Large language models (LLMs) can be prompted for these perspectives, yet whether role prompting captures social stigma or patient experience remains unclear. Ten LLMs chose which of two conditions was closer to a reference condition, with five text encoders as unprompted embedding baselines. Choices were compared with clinical relatedness, stigma (44 conditions), and patient Brief Illness Perception Questionnaire scores (47 conditions). For stigma and patient perceptions, LLM choices under clinician, public, and patient prompts were mapped into similarity spaces. Follow-up analyses added single-dimension prompts and direct ratings. Against 50% chance, LLM agreement was 73.4% to 76.8% for clinical relatedness, 60.9% to 73.0% for stigma (public prompt), and 52.6% to 57.0% for patient perceptions (patient prompt). Encoders showed a similar gradient (down to 52.5% to 55.8%), and every patient-perception 95% confidence interval included 50%. Public prompts raised stigma alignment over clinician prompts in half the LLMs ($R^2$ 0.608 to 0.683) and separated remitted from active states in most ($p < 0.05$). No patient prompt predicted personal or treatment control (single-dimension agreement 49.7% to 50.8%). Direct ratings tracked expected duration ($\rho$ 0.723 to 0.756) and symptom identity (0.605 to 0.671), whereas personal and treatment control correlations adjusted for consequences, symptoms, and duration were non-significant (0.098 to 0.219). Public prompts can steer LLMs toward societal stigma, whereas patient prompts do not capture how much control patients report. Patient role prompts should not replace patient-reported data. 

---
# When Actions Matter: Causal Affordances for Long-Horizon Credit Assignment in World Models 

**Authors**: Pradeep Kr. Banerjee, Frank Röder, Nihat Ay  

**Link**: [PDF](https://arxiv.org/pdf/2612.46760)  

**Abstract**: Long-horizon tasks require identifying which past decisions actually mattered for distant outcomes. In deep achievement chains, a single early decision can determine success hundreds of steps later, far beyond the reach of short-horizon imagination. We introduce WHAM, a world model agent for causal credit assignment in long-horizon tasks. WHAM ascends Pearl's causal hierarchy within a learned world model to identify decision-critical bottleneck states, prioritizes replay and imagination around them, and propagates value through sparse bottleneck chains using replay-derived returns. A hierarchical bottleneck critic bridges credit across hundreds of timesteps with provably controlled error. On Crafter, WHAM achieves 68.9% (+9.6 points over a state-of-the-art baseline), with gains concentrated on the deepest links of the achievement chain: diamond collection rises from 0.3% to 12.2% with the central estimate exceeding the reported human expert rate (12.0%). Long-horizon credit flows where actions shape distant outcomes. 

---
# A Comparative Study of Recommendation Algorithms for E-commerce Under Data Sparsity 

**Authors**: Phuong-Giang Vu, Hieu T. Nguyen, Phuong Le-Hong  

**Link**: [PDF](https://arxiv.org/pdf/2612.46741)  

**Abstract**: Data sparsity is a major challenge for e-commerce recommender systems, particularly for users with short interaction histories and for long-tail items. Its effects on different algorithm families in implicit-feedback Top-$K$ ranking are not fully understood. We benchmark seven methods, namely the Vector Space Model (VSM), item-based $k$-nearest neighbors (ItemKNN), Bayesian Personalized Ranking matrix factorization (BPR-MF), Neural Matrix Factorization (NeuMF), Light Graph Convolution Network (LightGCN), Self-Attentive Sequential Recommendation (SASRec), and a Two-Tower model, against Random and Most Popular (MostPop) baselines on the Amazon Reviews'23 and H\&M Personalized Fashion Recommendations datasets. Controlled sparsification varies the average number of interactions per user (AIU) in the training data while the users, items, and test set stay fixed. We evaluate Recall and normalized discounted cumulative gain (nDCG) overall and by user activity, item popularity, and interaction imbalance. Most methods improve as data become denser, but by very different amounts. NeuMF, MostPop, and VSM perform relatively well on very sparse data yet improve slowly. At AIU 9 and above, SASRec and LightGCN are the most accurate; SASRec leads on dense data and remains above average on sparse data. NeuMF and SASRec do well for users with very short histories, whereas VSM and ItemKNN are more effective for long-tail items. Imbalanced item interactions can lower performance on less popular items. No algorithm is best in all conditions, so model selection should consider sparsity and the recommendation objective. 

---
# FlipBack: Self-Cued Back-and-Forth Reading for Long-Context Understanding 

**Authors**: Heng Wang, Kartik Balasubramaniam, Sambit Sahu, William M. Campbell, Yue Wu, Jiawei Han, Heng Ji  

**Link**: [PDF](https://arxiv.org/pdf/2612.46736)  

**Abstract**: Large language models (LLMs) lose accuracy as their input grows, largely because they fail to locate the few passages holding the evidence, which the question rarely points to. Skilled readers instead read back and forth: they work out what they still need and flip back to reread it. We show that LLMs can do the same. When a Qwen3 model states in a short line what it still needs, the attention of its retrieval heads while it writes that line finds the evidence about twice as often as its attention from the question. We propose FlipBack, a training-free method in which the model repeatedly states what it still needs and rereads verbatim the passages its attention links to it. On six long-context benchmarks, FlipBack raises average accuracy of Qwen3-4B and Qwen3-8B by 40% and 43% over the vanilla model and by more than 12 points over the strongest training-free baseline, at 1.67 $\times$ the model time of direct answering. It also helps Gemma 4 12B with self-selected heads. Ablations show that the gains come from rereading the passages the statement points to, guided by the model's evolving need. The gains are consistent across length, holding at every context length up to 128K tokens. 

---
# The Surface-Similarity Bias in Mind and Machine: A Two-Stage Test of Analogical Retrieval in Criminal Intelligence Reports 

**Authors**: Fabiano C. Rocha  

**Link**: [PDF](https://arxiv.org/pdf/2612.46721)  

**Abstract**: Vast intelligence archives make analogical recall a hard problem for both humans and machines. Humans tend to retrieve cases by superficial features instead of relational structures like modus operandi (MO). This paper presents a two-stage pipeline, modeled on MAC/FAC, over a synthetic criminal intelligence corpus, and tests whether machines perpetuate that human bias and whether LLMs can recover structural matches. Embedding search retrieves 20 candidates, and a local LLM re-ranks them by shared MO steps. Each of 10 target reports has planted surface and structural matches, so ranks are checked against known answers. At stage 1, surface matches outranked structural ones in all 10 targets, and 2 structural matches never reached the LLM. Stage 2 placed 7 of the remaining 8 in the top 7 shown to the analyst; embedding search alone would have placed only 3 of 10 there. An analogy lost at retrieval cannot be rescued later; therefore, tools that retrieve cases by embedding search, including retrieval-augmented generation (RAG) systems, should not rely solely on this technique. 

---
# Tell Only What You Know: An Empirical Study of How Coding-Agent Harnesses Report Interrupted Tool Calls 

**Authors**: Shuyang Xie, Shuxiao Xie, Dezhi Ran, Wei Yang, Tao Xie  

**Link**: [PDF](https://arxiv.org/pdf/2612.46686)  

**Abstract**: Coding agents run tool calls with side effects: deploying services, calling paid APIs, or sending email. When a stop, crash, or timeout interrupts a call, the resumed model initially sees only what the execution harness recorded. Because an interrupted call may finish or keep running unseen, what happened, what the harness knows, and what it reports can diverge. If the harness drops the call or asserts failure without evidence, the model may repeat the action or mislead the user. Judging reports against harness knowledge rather than unobserved outcomes yields one principle: a harness should retain every started call in history and report what it knows, no more and no less. Using HarnessCheck, our automated interruption testbed, we find that 15 coding harnesses (16 versions) violate this principle in 144 of 226 tested scenarios, most often overstating what they know. Code and trace analysis shows that interrupted commands often keep running, yet harnesses discard started calls during recovery or emit generic failure or cancellation errors without checking state. These misleading reports steer real models to repeat actions with side effects or prematurely report missing output. Guided by this principle, a minimal fix preserves call records through recovery and replaces unsupported errors with stop and crash messages that report unknown outcomes and advise checking state. Across five harnesses and five model families, this fix cuts repeats from 203/315 to 11/314. 

---
# OmniTree: Overcoming Cross-Motion Optimization Conflicts in Humanoid Motion Tracking via Conflict-Driven Expert Tree 

**Authors**: Ziming Wang, Wei Sui, Chuanchen Luo, Yuxi Liu, Lijun Han, Shixiang Tang, Yonghao He, Muyi Sun, Siye Wang, Huiyuan Fu, Man Zhang, Junran Peng  

**Link**: [PDF](https://arxiv.org/pdf/2612.46645)  

**Abstract**: General-purpose humanoid robots require motion-tracking policies capable of executing a broad repertoire of whole-body behaviors. However, jointly training a single policy on heterogeneous motions often leads to compromise solutions, where compatible motions are learned effectively while motions with conflicting optimization demands remain underfit. We identify this failure mode as cross-motion optimization conflict and propose OmniTree, a teacher-student framework that resolves such conflicts through a conflict-driven expert tree. In the teacher phase, OmniTree employs a conflict probe to estimate cross-motion optimization conflicts and recursively grows an expert tree that partitions conflicting motions into optimization-compatible branches. In the student phase, a root-to-leaf curriculum progressively transfers expert knowledge into a single deployable policy. We validate OmniTree on the Unitree G1 humanoid through simulation on more than 20,000 general and challenging motion clips. Experimental results show that our tree-structured teacher achieves near-complete coverage of the training motion repertoire, while our unified student substantially surpasses strong baselines in success rate and tracking fidelity for both seen and unseen challenging motions. We further demonstrate real-world deployment of the unified policy, showcasing its ability to track diverse challenging whole-body motions beyond simulation. 

---
# Draft Sparse Attention for Parallel Speculative Decoding 

**Authors**: Ze Feng, Sen Yang, Tengfei Yu, Lei Xiong, Guibin Wang, Wankou Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.46644)  

**Abstract**: Parallel speculative decoding accelerates autoregressive generation through drafting and verification. However, the drafting latency still increases with context length. Although the common solution, Sliding Window Attention, could address this computational overhead, it may discard long-range information and reduce the acceptance length. In this work, we propose DSparse, a target-aligned sparse attention mechanism for efficient parallel drafting. With our designed Attention Reconstruction strategy, DSparse accurately recovers the attention weights already computed in the target model, eliminating the need for an additional indexer. Based on the reconstructed attention weights, we select the Top-K most relevant context to sever as the sparse Key and Value in the draft model, reducing KV cache transfer overhead and drafting latency. We also introduce local enhancement to take over local dependency modeling, allowing sparse attention to focus on long-range context retrieval. Experiments on DFlash and DSpark demonstrate that DSparse could achieves higher acceptance lengths than SWA and LongSpark, even outperforming the native full-attention baseline, validating the effectiveness of our approach. 

---
# Content and context in a computational model of cortical hierarchy 

**Authors**: Vasily Morzhakov  

**Link**: [PDF](https://arxiv.org/pdf/2612.46620)  

**Abstract**: How can cortical areas with a similar internal organisation perform such different computations? We develop a model in which a cortical area consists of minicolumns that describe the same range of patterns in different contexts. Recognition determines both what is present and the context in which it occurs. Prediction determines how the same content would appear in another context. We extend this model from a single area to a hierarchy of areas. Each active minicolumn transmits its content through connections determined by its context. The contributions of all active minicolumns are added together. The resulting signal can be interpreted by another area operating on the same principle, with its own system of contexts. What served as a context in one area can thus become part of the pattern to be explained in the next. We demonstrate this on two synthetic tasks. In one, the position of a human figure provides a context for recognising the body and subsequently contributes to determining the viewpoint of the camera. In the other, the positions and appearances of individual faces of a cube jointly determine its spatial orientation. Exchanging the appearances of two faces while preserving their positions increases the median error in orientation from 1.8 to 24.6 degrees. These experiments suggest a computational principle by which successive cortical areas could form representations of increasingly complex properties of the world while retaining the same organisation. 

---
# TACTdiff: Type-Aware Conditional Temporal Diffusion for Synthetic Clinical Data 

**Authors**: Nazia Nafis, Raffaele Marchesi, Alvaro Martinez-Perez, Maria-Cruz Villa-Uriol, Venet Osmani  

**Link**: [PDF](https://arxiv.org/pdf/2612.46607)  

**Abstract**: We introduce TACTdiff, a latent diffusion model that decodes each variable type through a dedicated output head, preserves temporal coherence, and uses group conditioning to generate either full synthetic populations or specific demographic groups. We benchmarked it against five baselines on three clinical cohorts (Sepsis, Hypotension, eICU) and two non-clinical datasets, evaluating fidelity, privacy, downstream utility, fairness and bias mitigation. TACTdiff achieved the lowest Wasserstein distance across all five datasets, with membership-inference attacks at chance. In the Sepsis cohort, a classifier trained solely on TACTdiff's synthetic data predicted mortality nearly as accurately as one trained on real data (AUROC 0.742 vs 0.748). In the Hypotension cohort, where the minority group was disadvantaged, augmenting real training data with TACTdiff's synthetic minority patients increased minority-group AUROC from 0.738 to 0.782 without degrading majority-group performance. In eICU, TACTdiff reproduced the rare mortality rate (1.9% vs 1.8% real), whereas three generative baselines produced less than half of it. Explicitly modelling mixed variable types alongside their temporal trajectories enhances the utility of synthetic clinical data for downstream predictive modelling. Furthermore, reliable conditional generation of targeted subgroups provides a practical foundation for bias mitigation. 

---
# Beyond SDK Upgrades: Migration Responses and Protocol Support in the MCP Ecosystem 

**Authors**: Daniel Ogenrwot, Woojoong Kim, John Businge  

**Link**: [PDF](https://arxiv.org/pdf/2612.46586)  

**Abstract**: The Model Context Protocol (MCP) connects applications built on large language models to external tools and data. Its 2026-07-28 revision shipped with v2 of the official Python and TypeScript SDKs. We mined 32,939 GitHub repositories for v2 adoption signals, v1 ceilings, and source-inferred protocol support. Existing TypeScript server entry points retain legacy behavior after an upgrade. Manual inspection confirmed that at least 8.6% of classifiable TypeScript v2 servers still served only the legacy protocol. Inspected Python ceilings were mostly reported compatibility repairs. At 30 days, the share with v2 adoption signals among repositories that added a ceiling was similar to that of controls matched on the renamed import and recent activity (32.1% versus 31.0%), higher than that of broadly selected v1 controls, and lower than that of matched controls after excluding same-day signals. Assessing protocol migration requires interpreting dependency versions alongside SDK serving policies and repository evidence. 

---
# RegICL: In-Context Robot Learning with Region-Level Retrieval 

**Authors**: Ningwei Bai, Zonghao Yan, Jiarui Li, Liuhaichen Yang, Bojun Long, Hanbo Ma, Yi Dong, Zezhi Tang  

**Link**: [PDF](https://arxiv.org/pdf/2612.46574)  

**Abstract**: In-context robot policies adapt to new tasks by conditioning on retrieved demonstrations, without parameter updates. Whole-image retrieval, however, does not indicate which object to manipulate or where it is. We present RegICL, which adds object bounding boxes to a retrieval-augmented vision-language-action policy in two ways: box-aware retrieval ranks demonstrations by image and box distance, and text boxes give the object locations in the policy input. We evaluate on held-out tasks in LIBERO and in position-randomised scenes with duplicate targets and similar distractors. With ground-truth boxes, RegICL raises success over an image-only baseline from 1.9% to 15.5% in scenes with seven or eight objects and from 10.0% to 24.3% in scenes with four. Text boxes bring most of this gain, and box-aware retrieval helps the policy contact the correct object first. RegICL outperforms fine-tuning only in the more cluttered scenes, and boxes do not improve success in fixed layouts. 

---
# Look Twice: Extending the Reach of Compact Detection Transformers 

**Authors**: Bashar Elnashef, Yoav Shalev, Lior Wolf  

**Link**: [PDF](https://arxiv.org/pdf/2612.46568)  

**Abstract**: Compact detection transformers run where computation is scarce, and the accuracy they give up is usually read as the price of their size. We examine a different limit, the reach of a query: a query can sample only the memory its encoder produced, at that memory's resolution, around a reference box that may sit beside the object rather than on it. On a compact detector whose backbone and encoder stay frozen, so that capacity is held fixed while access to evidence changes, training the decoder to read its native memory more carefully recovers nothing and enlarging the whole input trades large objects for small ones; but one additional encoding of the image at higher resolution, read through windows the detector's own first pass selects, recovers much of the deficit, and placing the query references on better boxes recovers more still. These findings lead to LookTwice. The frozen backbone and encoder encode the image once more into a shared high-resolution memory; a parameter-tied, visibility-masked extension of deformable attention lets every decoder layer read that memory through a small bank of frames chosen from the detector's own uncertain predictions; and the same decoder then runs a second time with each query anchored on its own first-pass box, with no new parameters. On COCO the method raises the accuracy of a compact detector in every object-size range, most of all on small objects. The gain of the second pass exists at inference, since removing the pass from the trained weights removes the gain; the plainest form of the pass is also its strongest; and the improvements replicate across training seeds and recipes and transfer to other model sizes. Given to a tiny-object detector, the shared memory raises accuracy in every size bucket of VisDrone-DET. The price is computation rather than parameters. 

---
# Non-Orthogonal Binary Hypercube Quantization for Discrete Visual Tokenization 

**Authors**: Wenxin Li, Anzhe Jiang, Qi Gao, Yin Ma, Hai Wei, Kai Wen  

**Link**: [PDF](https://arxiv.org/pdf/2612.46560)  

**Abstract**: Scaling discrete visual tokenizers to $2^b$ states from $b$ bits/token trades off memory compactness against codebook geometry. Explicit vector quantization incurs $O(2^b D)$ lookup overhead and collapse, while lookup-free quantizers (FSQ, LFQ, BSQ) restrict codewords to axis-aligned or orthonormal spherical lattices with coordinatewise signs. We introduce Non-Orthogonal Binary Hypercube Quantization, synthesizing $2^b$ anisotropic codewords from a compact generator $W \in \mathbb{R}^{D \times b}$ ($O(Db)$ parameters) without spherical normalization or orthogonality constraints. Training combines: (i) transient mini-batch finite-step Split-ADMM with incumbent retention and stateless single-pass deployment; (ii) BlockExactGEMM, a shared-coupling GPU Ising solver running exact $2^{10}$-state block sweeps via Tensor-Core GEMMs; (iii) spectrally conditioned EMA updates via exact $O(b \log b)$ Frobenius cone projection; and (iv) $O(M^2 b)$ differentiable mean-field binary Rényi-2 entropy regularization. Theoretically, we prove a global primal hierarchy $\inf_{\mathrm{ours}} \le \inf_{\mathrm{norm}} \le \inf_{\mathrm{bsq}}$ for $D \ge b$ across four constructive neural regimes, quantify the radial alignment floor of normalization, and prove an exact iff theorem showing affine sign heads incur strictly higher population distortion than nearest-codeword assignment for almost every non-orthogonal generator (with $\lfloor b/2 \rfloor/8000$ cube and $4^b/(b+1)^2$ 1D separation witnesses). On 20-bit ($2^{20}$ states) CIFAR-10 benchmarks, our 1.6 KB zq20 tokenizer achieves the best 4-seed rFID32 (9.61 +/- 0.11) and strict-discrete DiT-Flow gFID32 (17.93 +/- 0.37, winning 4/4 seeds over LFQ, BSQ, FSQ), cuts discrete AR test NLL by 15.6-96.9 bits/img, and adds only +15% training overhead over BSQ with a 7.5x solver speedup over coordinate descent. 

---
# Multi-step Critic Learning with Density Ratio Based Off-Policy Correction and OOD Action Handling for Offline RL 

**Authors**: Jongseong Chae, Yongjae Shin, Seongmin Kim, Jongeui Park, Woohyeon Byeon, Youngchul Sung  

**Link**: [PDF](https://arxiv.org/pdf/2612.46539)  

**Abstract**: In this paper, we consider multi-step critic learning for offline reinforcement learning (RL), moving beyond the widely-used one-step temporal difference methods. Although multi-step learning can offer more accurate value estimation, it has been underutilized in offline RL settings due to the difficulty of correcting multi-step off-policyness via importance sampling. To enable this correction, we introduce a conditional density ratio estimator and develop Q-trace, an offline multi-step critic learning algorithm with several desirable properties. However, we show that corrected multi-step critic learning alone may not be sufficient in offline RL: a deeper multi-step backup can reduce the worst-case contribution of critic errors on in-distribution actions but not that of critic errors on out-of-distribution (OOD) actions. We therefore reuse the same estimator, obtained as a component of the correction, to identify OOD actions pointwise and handle them through critic penalization and rejection sampling. By integrating Q-trace with expressive flow-based policies and our density-ratio-based OOD handling, we propose Flow Q-trace (FQT), which demonstrates strong performance across diverse offline RL tasks. 

---
# A Self-Learning Logical World Model for Hyperspectral Image Analysis: System Design and Initial Results 

**Authors**: Jee Eun Kim, Donghyeon Choi, Sunho Lee, Seonhwa Kim, Jungin Jang, Woo Kyoung Han, Byeonghun Lee, Pureum Kim, Hyunmin Cho, Jiwon Kim, Dahoon Park, Yongjoo Jang, Donghun Lee, Yejun Choi, Yeeun Hong, Yunjae Moon, Seungmin Lim, Sangmin Lee, Duhyeon Kim, Seunghun Lee, Matthew Bodenham, Hojin Kim, Hamin Koo, Jinhyeong Kim, Beomsik Cho, Tae Hoon Lim, Dae Seoung Kim, Jaeha Kung, Jaehyung Kim, Hae Beom Lee, Kyong Hwan Jin  

**Link**: [PDF](https://arxiv.org/pdf/2612.46500)  

**Abstract**: Hyperspectral data are scarce and costly to label. Building an end-to-end model for every new scene is therefore expensive. This report describes the design and an initial implementation of a self-learning logical world model for hyperspectral image analysis. The model keeps an explicit, revisable picture of the scene. A hyperspectral vision-language model (VLM) reads each image window and writes a small scene graph. Code converts the graph into propositions that are true, false or unknown and carry a probability. A knowledge layer stores a land-cover ontology and first-order rules that are hand-written or mined. It also holds a Markov logic network (MLN), a Bayesian memory for each region and a spectral knowledge bank. For each new detection, a language model answers one closed multiple-choice question instead of rewriting the state. Rules are checked only around changed facts. Conflicts stay in the state as weighted cases. Queries are designed to return a proof trace, or "unknown" with a window to inspect next. A root-cause-guided agent and recursive self-improvement rounds are designed to repair rules, the ontology and the graph parser. We tested the system on nine pre-registered streams from three public scenes. Deciding instead of rewriting left fewer wrong regions in the state (6.1 vs. 8.8 on average). This held in every scene in all six runs. Deciding also needed about 4 output tokens per window instead of 752. Rule checks kept the state consistent but did not make it correct. About 90% of the remaining wrong regions triggered no consistency rule. Preliminary experiments suggest that checks against the observed spectrum find far more of these errors (60% vs. 9% at matched false alarms, in two of three scenes). Consistency is therefore not correctness. A self-learning world model needs checks grounded in evidence and actions that repair errors. 

---
# Large Language Measurement: Stability and Validity in LLM-Assisted Text Coding 

**Authors**: Margaret J. Foster  

**Link**: [PDF](https://arxiv.org/pdf/2612.46497)  

**Abstract**: Researchers increasingly use large language models (LLMs) to code text. However, validating the resulting data remains expensive and reintroduces the bottleneck of human attention. One solution to this scaling problem is to look for validation signals that do not require human annotation, such as consistency across coding runs and models. We test how informative these signals are in corpora that span medicine, law, and social sciences. We find that differences across documents and corpora account for considerably more variation in coding accuracy than differences across the five models we test. The corpora differ in features such as document length, technical vocabulary, and the judgment required to apply the coding scheme. How consistently a model extracts a label helps researchers identify labels that merit review. However, consistency is much less informative about the accuracy of a new dataset. We demonstrate the implications of LLM coding variability on a corpus of records of public investment in critical materials. By varying models and rules for evaluating consistency and stability, we produce 114 versions of a potential critical materials investment dataset. The resulting datasets differ in the estimated distribution of activities across the critical materials value chain and in the uncertainty around those estimates. 

---
# Bio-MATR: Rhythm-Aware Spectral Encoding and Sensitivity-Guided Reconstruction for EEG Representation Learning 

**Authors**: Xinyuan Hu, Liang Zhang, Han Zhang, Bingxue Du, Bei Zhu, Xuehao Gao, Tao Wei, Shijie Zhao, Junwei Han  

**Link**: [PDF](https://arxiv.org/pdf/2612.46472)  

**Abstract**: Electroencephalography abnormalities can manifest as transient waveform changes or sustained rhythmic alterations, requiring representations that capture both temporal morphology and spectral structure. Auxiliary reconstruction can help preserve this information, but pointwise errors do not distinguish perturbations according to their effects on temporal and spectral statistics. We propose Bio-MATR, a Bio-rhythmic Masked Attention and Temporal Reconstruction framework that uses an asymmetric architecture to couple rhythm-aware spectral encoding with auxiliary temporal reconstruction. Rhythmic Spectral Attention models channel dependencies within neurophysiological frequency bands, while multi-scale residual pathways and Temporal Convolutional Attention preserve and reconstruct waveform details. We introduce a Time--Frequency Consistency objective that combines spectral reconstruction with sensitivity-guided error penalization. The gradients of temporal and spectral dispersion define a subspace in which reconstruction errors receive additional penalties. A local analysis characterizes the resulting control over changes in the time--frequency uncertainty product. On binary epileptiform-event classification with TUEV and classification of Alzheimer's disease and related dementias with APAVA and ADFTD, Bio-MATR achieves macro-F1 scores of 92.51%, 84.27%, and 50.91%, exceeding the strongest evaluated baselines by 1.11, 2.34, and 1.75 percentage points, respectively. These results support sensitivity-guided auxiliary reconstruction for EEG classification across heterogeneous abnormality patterns. 

---
# RelaySpec: Adapting Frozen Speculative Drafters With Linear Maps 

**Authors**: Aryama V Murthy, Yashas Kotre, Mukund Hebbar, Maneesh Kumar Singh, Priyesh Shukla  

**Link**: [PDF](https://arxiv.org/pdf/2612.46444)  

**Abstract**: Speculative decoding accelerates autoregressive LLM inference by using a lightweight drafter to propose tokens that the target verifies in parallel. Recent high-performance drafters improve proposal quality by conditioning on intermediate features from the target model. This coupling, however, makes the drafter difficult to reuse when the target changes. LoRA adaptation shifts these features, and replacing the target can even change their dimensionality. We introduce RelaySpec, a method that adapts a pretrained drafter to a new target by learning a linear transformation of the new target's features, while keeping the drafter's transformer frozen. When transferring a Qwen3-4B drafter to Qwen3-8B with in-domain fitting data, the adapted drafter reaches 94--100\% of native-drafter throughput across math, code, and chat. The reverse transfer, from Qwen3-8B to Qwen3-4B, reaches 88--97\%. A single fit on mixed data reaches 99.4\% of native throughput on Spec-Bench, and across model families, the Qwen3-4B drafter adapted to Llama3.1-8B is 1.83$\times$ faster than autoregressive decoding. On five LoRA-fine-tuned targets, RelaySpec speeds up the unadapted DFlash drafter by 1.40$\times$ on average, and by up to 2.42$\times$ on two further targets. In vLLM serving, one frozen drafter serves Qwen3-4B, a LoRA fine-tune of it and Qwen3-8B together, with 2.91--3.83$\times$ the throughput of autoregressive decoding. RelaySpec also generalizes to EAGLE-3, improving throughput by up to 105\% over the unadapted drafter across three LoRA-fine-tuned targets. RelaySpec adapts an existing drafter with thousands of target-generated trajectories instead of training a new one from scratch, which for DFlash takes roughly 800,000 examples. 

---
# Query-Based Flow Matching for Text-Guided Crowd Velocity Field Generation 

**Authors**: Ziyi Chang, Julien Pettre  

**Link**: [PDF](https://arxiv.org/pdf/2612.46439)  

**Abstract**: Animating crowds requires tools that allow designers to specify collective behavior quickly when given different scene layouts. Natural language is a promising control interface for this setting because it can express route-level intent at different granularities, from moving between regions to passing landmarks or changing flow near local scene structures. We study language-guided generation of group-level crowd velocity fields, which provide compact simulator-ready control signals. Existing text-driven methods commonly optimize such fields as dense two-channel images, but the dense objective does not explicitly prioritize spatially informative locations such as turns, bottlenecks, and obstacle-adjacent transitions. Our empirical analysis reveals that crowd velocity fields are locally coherent but spatially heterogeneous. Motivated by such findings, we present complexity-aware local flow matching, a query-based generative framework that predicts the velocity at each grid position from a textual description. A target-derived complexity-aware query distribution allocates additional training queries to spatially informative locations. Experiments show that our method achieves superior performance over other methods. Specifically, its ATD reductions reach $62.9\%$ in obstacle-rich scenes and $13.1\%$ in multi-group scenes, respectively, demonstrating particularly strong overall performance in these challenging settings. 

---
# From Suppression to Navigation: Understanding and Designing for Situated LLM Sycophancy 

**Authors**: Yuchen Wu, Yumeng Wang, Yi Evie Zhang, Ge Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.46433)  

**Abstract**: Large language models (LLMs) exhibit sycophancy, prioritizing agreement with users over accurate or critical engagement. While prior work has identified diverse sycophancy subtypes and shown that user reception varies, how users differentially evaluate distinct subtypes and what factors shape their divergent judgments remain understudied. We address these gaps by synthesizing ML, NLP, and HCI research into a taxonomy of seven sycophancy subtypes. Grounded in this taxonomy, we conducted a two-stage study with 14 active LLM users, combining storyboard interviews with hands-on interaction and co-design. We find that users experience sycophancy not as a static defect, but as an interactive boundary renegotiated across contexts by situated expectations. Beyond suppression, we identify design opportunities for navigating sycophancy by making model dispositions transparent, enabling actionable plurality, and supporting continuous behavioral calibration. Finally, we argue that these mechanisms should look beyond momentary user preferences, fostering critical reflection and preserving human agency in ongoing decisions. 

---
# The NSGA-II Struggles to Approximate Pareto Fronts Beyond Two Objectives 

**Authors**: Jialin Tu, Weijie Zheng, Benjamin Doerr  

**Link**: [PDF](https://arxiv.org/pdf/2612.46421)  

**Abstract**: The non-dominated sorting genetic algorithm II (NSGA-II) is one of the most widely used multi-objective evolutionary algorithms (MOEAs). Recent theoretical studies have revealed its difficulties in covering entire Pareto fronts beyond two objectives. However, these results do not necessarily imply difficulties in obtaining good approximations, a task arguably more relevant in practice. Existing theoretical studies of the approximation ability of popular MOEAs have so far focused on bi-objective problems.
On simple versions of the OneMinMax benchmark with three or more objectives, we show that these difficulties persist even when only a good approximation is sought. For a wide range of population sizes and irrespective of the combined parent and offspring population, both the original and the sequential survival selection of the NSGA-II produce, with high probability, a population whose additive approximation error is asymptotically larger than the optimal error attainable with the same population size. Even when the population size is an arbitrarily large constant multiple of the Pareto front size, the resulting additive approximation error exceeds any fixed constant with high probability.
On the positive side, we establish an approximation guarantee for the NSGA-II using the truthful crowding distance in a specific setting. 

---
# SPOF-Bench: Matched-Budget Evaluation of Multi-Hop Fourth-Party Risk Across LLM Agents and System-1 Decision Models 

**Authors**: Zidan Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.46406)  

**Abstract**: Enterprise risk agents face correlated outages when nominally redundant suppliers share an unobserved upstream component. Most multi-period benchmarks summarize trajectories with a single terminal score and evaluate tool-calling large language models (LLMs) separately from single-pass System-1 decision models. We present SPOF-Bench, an open deterministic underwriting benchmark over hidden two- and three-hop vendor graphs whose upstream cores degrade and whose vendors re-wire mid-horizon without disclosing the new target. Using keyed SHA-256 state forking, 14 anti-shortcut checks, and fixed-liquidation Monte Carlo Run-off valuation (0.000000 offline replay discrepancy), we evaluate 10 tool-calling LLMs, 11 System-1 decision models, and a classical budgeted Bayesian hidden Markov filter under identical probe budgets. Across 64 paired worlds (starting capital 280k simulated USD), Gemini 4 Neon, Claude Opus 5.5, and GPT-6.3-Astra achieve nearly identical Trap Selectivity (56.7-57.9 pp) while differing by 218.8k simulated USD in mean net wealth owing to underwriting posture and active exit discipline. Our budgeted Bayesian filter outperforms a rule heuristic (+75.8k simulated USD) and 9 of 11 interactive System-1 models, whereas adaptive frontier reasoning leads under three-hop vendor drift. Among single-pass models, Perplexity Decider V1.2 matches mid-tier LLM wealth (+385.7k simulated USD) at USD 0.37 total API billing (138x below top-ranked Gemini 4 Neon and 50-78x below paid mid-tier LLMs GLM-5.4 and Qwen4-Max under run-date pricing). Paired full-context evaluations and fixed expected-value belief audits further decouple action-head control errors from raw probability miscalibration. 

---
# Where Should Capacity Go? Rethinking Channel Pruning in Mixture-of-Experts Language Models 

**Authors**: Xinpei Gao  

**Link**: [PDF](https://arxiv.org/pdf/2612.46404)  

**Abstract**: Intra-expert channel pruning reduces memory consumption and per-token computation in mixture-of-experts (MoE) language models while preserving the pretrained router and all experts. However, existing methods often adopt uniform expert widths or couple capacity allocation with calibration statistics, leaving underexplored how capacity should be distributed under an exact global pruning budget. We propose HARP, a framework that decouples capacity allocation from channel selection to preserve cross-task performance. Its calibration-free Hierarchical Capacity Allocator (HCA) derives layer and expert priorities from pretrained weight concentration and assigns three hardware-aligned width tiers under an exact global budget. HCA accommodates existing channel scorers and supports efficient grouped matrix multiplication on GPUs. Across three MoE models and eight benchmarks, replacing uniform allocation with HCA improves mean retained performance (MRP) by 9.2-15.9 percentage points across three scorers on Qwen3 and Qwen3.6 at 50% pruning. At fixed layer budgets and width distributions, WikiText-2 routing frequency yields lower held-out text KL divergence but trails HARP in mean math and code accuracy by 26.1 points on Qwen3 and 33.9 on Qwen3.6. Optional SP rank anchoring further improves MRP in 46 of 48 calibration settings. On a single NVIDIA H20, HARP saves 27-30 GiB and delivers $1.13$-$1.26\times$ prefill and $1.02$-$1.21\times$ end-to-end speedups across batch sizes 1-16. 

---
# Delete-to-Deceive: Weaponizing Prompt Injection Sanitizers in LLM Agents 

**Authors**: Weixian Deng, Zhiwei Xu, Xiaolin Peng, Tian Qiu, Jiabao Gao, Zirui Li, Xuyang Liu, Hai Wan, Xibin Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.46389)  

**Abstract**: Detect-then-remove defenses protect language model agents from indirect prompt injection by stripping suspicious spans from untrusted tool outputs. These spans can also contain facts essential to the task. We show how this overlap turns sanitization into an attacker-controlled deletion primitive. An adaptive attacker places a mild trigger near a value they cannot modify directly. When the sanitizer removes both, the agent may adopt a passive substitute (integrity compromise) or abort the task (availability failure). We formalize this threat as removal hijacking and develop D2D, an automated, gradient-free pipeline. D2D identifies task-critical values, matches trigger templates to each sanitizer's localization mechanism, and selects triggers offline without querying the target agent. It also calibrates passive substitutes to avoid influencing decisions while the true value remains visible. We compare agent behavior on identical attacked inputs with and without sanitization across five agents, seven defenses, and four AgentDojo suites. In at least half of the 140 settings, enabling the defense increases either the incorrect-action rate or the task noncompletion rate by at least 72 percentage points. The attack persists under zero-edit public HTML parsers, non-adjacent comment threads, single trailing reviews, and blind universal triggers. To explain which failure occurs, we propose a dual-axis hypothesis that emphasizes substitute survival and write risk over deletion granularity. Stricter detection can make removal hijacking more effective. Tightening one detector's threshold reduces conventional injection success to 0% on travel tasks but raises removal hijacking success to 100% on directory tasks. Defenses should track data provenance to preserve task-critical facts during sanitization. 

---
# DiTQ: Timestep-Aware Rotation-Efficient Diffusion Transformers Quantization 

**Authors**: Guanru Wang, Yuan Gao, Weizhong Zhang, Jin-Gang Yu, Gui-Song Xia  

**Link**: [PDF](https://arxiv.org/pdf/2612.46383)  

**Abstract**: We aim to alleviate the substantial computational and memory demands of Diffusion Transformers (DiTs) via Post-Training Quantization (PTQ). State-of-the-art PTQ methods typically employ group quantization or rotation-based techniques to achieve low-bit quantization; however, directly applying these methods to DiT models introduces novel challenges: 1) the activation/outlier distributions vary significantly across timesteps, and 2) conditional inputs to the adaptive normalization layers (adaLN) prevent offline rotation and weight absorption (as the adaLN parameters, $\gamma$ and $\beta$, must be calculated online from these inputs). To address these challenges, we propose a timestep-aware and rotation-efficient Diffusion Transformer Quantization (DiTQ) framework. Concretely, our method performs group quantization by categorizing the channels into groups. To handle the first challenge, we introduce a Timestep-Aware Reordered Grouping (TAG) strategy, which creates timestep-dependent groups for dynamic group-wise quantization. To address the second challenge, we introduce Dynamic-Size Partial Rotation (DSPR), which applies local rotations to selected outlier groups. Empirically, DiTQ improves the FID by 2.42 points over the baseline for DiT-XL/2 under W4A4 quantization on ImageNet 256$\times$256 with 100 denoising steps, while requiring only 2.39% of the online rotation computation cost of full rotation. Extensive experiments demonstrate the effectiveness and generalizability of our proposed DiTQ framework. 

---
# More Information Can Worsen Alignment in Spectral JEPAs 

**Authors**: Bashar Elnashef, Yoav Shalev, Lior Wolf  

**Link**: [PDF](https://arxiv.org/pdf/2612.46358)  

**Abstract**: Shared information need not yield aligned representations after independent training. In a finite spectral model of joint-embedding predictive architectures (JEPAs) with exact population whitening, we prove that revealing a hidden training residual forces positive alignment loss from exact agreement, with world law, objective, target and width fixed and both information floors zero. The information optimum and perturbation tools are classical; a bounded statement-level search found precedents for the ingredients but no statement combining them into this implication. We also give a sufficient channel condition for stable selection. In two synthetic worlds, five-seed neural experiments reproduce endpoint reversals under a corrected batch-whitened objective; the switching-family rank criterion fails, and soft-penalty or fixed-data variants do not reproduce all endpoints. Separate Flickr30k and COCO comparisons measure recipe reliability rather than this mechanism. In pre-registered Flickr development studies, stable image-identity codes of one to sixteen bits inserted into captions sharply reduce retrieval against a fixed image reference, while random, constant and heavily garbled codes do not; the registered dose and garbling orderings fail. Good views lead in the default Flickr cohort, but do not lead in the six-run-per-arm COCO development means. Averaging known same-image captions improves retrieval with frozen encoders and paired calibration. These population results give no general neural convergence guarantee. 

---
# Demystifying Maximum Attention-Logit Dynamics in Muon Training 

**Authors**: Tianyu Ruan, Fengzhuo Zhang, Shenggui Li, Shuche Wang, Tianwei Zhang, Shihua Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.46356)  

**Abstract**: Muon has been widely adopted in language-model training due to its superior efficiency, yet the origin of its excess late-stage attention-logit growth remains unclear. Our work systematically investigates the maximum attention-logit dynamics in Muon training. First, by comparing different attention implementations and numerical precisions, we show that excess late-stage growth appears only with FlashAttention (FA) in Brain Floating Point 16 (BF16), indicating that it is not intrinsic to the optimizer design but originates from numerical errors. We further find that, after an early transient, the resulting gradient errors become persistently rank-one, with stable directions and consistent signs, causing them to accumulate coherently rather than cancel and producing structured high-logit heads. Second, motivated by this structure, we analyze a representative retrieval task with additive rank-one gradient errors and prove that the precision-induced logit gap is negligible in the early stage but becomes dominant later, directly linking the observed errors to the two-stage logit growth. Finally, we identify the FA intermediate quantities most responsible for this growth and mitigate it by selectively increasing their precision. Experiments show that these interventions provide a new trade-off between training performance and logit magnitude relative to existing methods. 

---
# Human-Readable Values Improve Hallucination Detection by Decision Models: A Pre-Specified Study of Tool-Result Formats for Reply Validation 

**Authors**: Kofoworola David-Okesola  

**Link**: [PDF](https://arxiv.org/pdf/2612.46346)  

**Abstract**: Agents that act through external tools draft replies from tool results, and a reply can state something the result does not support. Decision models, which return a probability for a typed question instead of generating text, can validate every such reply at a fraction of the cost and latency of an LLM judge. On raw tool results, however, they are markedly less accurate: on a 200-case comparison a decision model detects hallucinated replies with 84.5% accuracy where an LLM judge reaches 96.0%. We identify what closes this gap. In a factorial study with a pre-specified analysis plan, we vary six binary properties of the tool result's representation (64 formats) and evaluate Jev on 1,300 held-out cases from 25 actions across 10 applications. One property accounts for the effect. Writing dates, times, and amounts in human-readable form has a main effect of +13.8 accuracy points (95% CI 11.7 to 16.0) averaged over all combinations of the other properties; applied alone, it raises accuracy from 84.0% to 97.4%. The other five properties, including JSON versus plain lines and removal of noise keys, each change accuracy by less than one point. An ablation attributes the gain to stated weekdays and local times: on raw JSON the model misses 80% of wrong weekdays and 77% of time-zone errors. The effect holds on three applications unseen during development (+14.8 points) and on three other decision models (+6.1 to +9.9 points). With the best representation, the decision model reaches 97.5% against 98.5% for the LLM judge on the 200-case comparison, a difference that is not significant, at about one ninetieth of the cost. We conclude that decision models do not reliably derive facts such as weekdays and local times from structured data, and that the representation should state them. We release the dataset, harness, and all model scores at this https URL. 

---
# Data Poisoning That Accelerates Hardware Fatigue in Data-Centric Robot Learning 

**Authors**: Jian Kim, Sinjae Kang, JaeHyeok Doo, Kimin Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.46278)  

**Abstract**: Robot learning pipelines increasingly rely on large-scale demonstration data aggregated from diverse sources, where task success is often the primary criterion for data validation and filtering. However, successful demonstrations can still encode physically costly execution patterns. We show that this creates a safety blind spot, where policies can complete tasks while systematically incurring hidden physical burden. To study this failure mode, we introduce Fatigue Injection, a diagnostic data-poisoning method that injects small, structured perturbations into successful demonstrations during data collection, targeting physical execution costs rather than task behavior. We quantify the resulting burden using cumulative fatigue damage and operating energy, two hardware-aware metrics that expose physical costs hidden behind successful executions. Across simulation and real-world manipulation tasks, policies trained on poisoned data achieve success rates comparable to clean baselines while incurring substantially higher cumulative fatigue damage and energy costs, with fatigue damage exceeding 100 times that of clean policies at preserved success rates. Notably, this effect persists under partial poisoning and across diverse policy architectures, and is only partially mitigated by simple inference-time smoothing and only partially detected by generic data-inspection baselines. Together, these results show that task success alone is an insufficient quality gate for safe robot learning, motivating hardware-aware auditing of execution-level dynamics and physical burden in demonstration data to support safe real-world deployment. 

---
# Bounded Observation and Evidence-Strength Matching in Automated Web Testing 

**Authors**: Cheng Li, Jiexiong Liu, Yixuan Chen, Ziheng Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.46261)  

**Abstract**: Automated web testing is increasingly delegated to tool-using agents, yet the conclusions produced by existing harnesses are routinely stronger than the evidence that supports them. An action that returns successfully, a page that changes in any way, or an endpoint that answers with a success status is commonly recorded as a pass, even when the expected condition already held before the action, when no expectation was declared at all, or when the observation window simply expired. This paper presents a testing method in which every conclusion is derived from an explicitly bounded observation and is never stronger than the evidence collected within it. The method establishes an isolated headless session over a loopback-only protocol channel, subjects every request to a request-level authorization gate, verifies action preconditions in an isolated execution world, separates causal verification from the observation of terminal states, jointly verifies negative business constraints through rejection, feedback freshness, and declared invariants, and reduces outcomes to six states by a fixed priority. We formalize the decision criteria, analyse the failure modes that each criterion excludes, and discuss the limits of the approach. The resulting procedure produces reports that can be audited step by step. 

---
# BAAI REAL: A Unified Evaluation Framework for Physical AI in Real-World Applications 

**Authors**: Dahui Gao, Kewei Shi, Meishan Guo, Lu Liu, Ruonan Wu, Xiangrui Hou, Jiayi Zhou, Chaozhuo Li, Chenhao Yu, Yaodong Yang, Wei Cui, Bowen Qin, Xi Wang, Jiakang Liu, Wenxuan Song, Boyuan Chen, Yuhao Zhang, Huanran Wang, Huan Yang, Shaqi Luo, Guocai Yao, Pengwei Wang, Zhiwei Yu, Yance Jiao, Zhe Lin, Haoyu Zhu, Guozheng Li, Bingqing Wei, Yuanchen Su, Junyang Shu, Yuanzhi Liu, Shuo Zhang, Yuxuan Zhang, Ruining Chang, Tairan Peng, Jingbin Wang, Yufei Liao, Changwen Dong, Yongtao Wang, Kongming Liang, Zheqi He, Xuejing Li, Ying Liu, Jingshu Zheng, Haiyu Xu, Wenting Zhang, Borong Zhang, Tianlin Huo, Ziyuan He, Yuwan Liu, Zhaoxing Ren, Chenyang Zhao, Boning Zhao, Ruoxuan Feng, Di Hu, Wanyue Zhang, Shuo Ren, Han Dong, Zhi Lu, Yang Yang, Qiwei Ye, Chongxuan Li, Hongyang Li, Huazhe Xu, Bo An, Jun Wang, Yonghua Lin, Zhongyuan Wang, Tiejun Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.46224)  

**Abstract**: High task success rates alone do not guarantee that Physical AI systems are ready for real-world deployment. Practical applications also demand high-quality task execution, efficiency, cost-effectiveness, safety, stability, and continual learning. We introduce REAL (Real-World Physical AI Evaluation Arena & Leaderboard), a unified framework for diagnosing Physical AI capabilities. REAL organizes 55 capabilities into 14 dimensions across five domains: Foundational Intelligence, Adaptive Learning, Human-Robot Coexistence, Safety and Reliability, and Practical Applicability. It explicitly maps capabilities to tasks and evaluation metrics, revealing strengths and weaknesses that aggregate scores can obscure. REAL supports evaluation of models, robotic systems, and applications in digital, simulated, physically replicated, and real-world environments. We introduce four benchmarks for world models (REAL-WM), embodied reasoning (REAL-ER), manipulation in simulation (REAL-MS), and manipulation on real robots (REAL-MR). We evaluate 59 distinct models, including 18 world models, and find substantial limitations in physical understanding and prediction, temporal reasoning, action execution, and generalization to novel tasks. Most models struggle to consistently satisfy safety constraints under the tested risk conditions. Vision-Language-Action (VLA) models and World Action Models (WAMs) often require substantial computation and prolonged post-training for task adaptation yet remain weak on unseen tasks. Control policies based on multimodal foundation models, exemplified by GPT-6 Astra, demonstrate strong generalization but still fall short of practical deployment requirements in task success rates, cost, efficiency, and safety. 

---
# U3M: Unbiased Multiscale Modal Fusion Model for Multimodal Semantic Segmentation 

**Authors**: Bingyu Li, Da Zhang, Zhiyuan Zhao, Junyu Gao, Xuelong Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.46215)  

**Abstract**: Multimodal Semantic Segmentation is a pivotal component of the transportation system and typically surpasses unimodal methods by utilizing rich information sets from various sources. Current models frequently adopt modality-specific frameworks that are inherently biased toward certain modalities. Although these biases might be advantageous in specific situations, they generally limit the adaptability of the models across different multimodal contexts, thereby potentially impairing performance. To address this issue, we leverage the inherent capabilities of the model itself to discover the optimal equilibrium in multimodal fusion and introduce U3M: An \underline{U}nbiased \underline{M}ultiscale \underline{M}odal Fusion \underline{M}odel for Multimodal Semantic Segmentation. Specifically, this method involves an unbiased integration of multimodal visual data. Additionally, we employ feature fusion at multiple scales to ensure the effective extraction and integration of both global and local features. Experimental results demonstrate that our approach achieves superior performance across multiple datasets, verifying its efficacy in enhancing the robustness and versatility of semantic segmentation in diverse settings. Our code is available at this https URL 

---
# OR-Talk: Occlusion-Robust Lip Synchronization via Selective Appearance Transport 

**Authors**: Zhiming Gao, Zhupeng Jiang, Yujing Ren, Xinyi Jiang, Wenzhu Yang, Yujian Liu, Peng Cao, Xiaoli Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.46199)  

**Abstract**: Audio-driven lip synchronization modifies mouth motion according to a target speech signal while preserving identity and head pose. Under facial occlusion, existing methods often distort or remove foreground occluders, since preserving occluder appearance conflicts with audio-driven control of mouth shape. We propose OR-Talk, which formulates occluder recovery as an appearance transport problem. Based on this formulation, we introduce Occlusion Adaptive Transport (OAT) to selectively transfer the appearance cues needed for occluder reconstruction from the identity features to the decoder. To avoid leaking mouth information during this process, we construct paired identity conditions with matched head poses but different mouth shapes. This design preserves occluder appearance while keeping the mouth shape controlled by the input audio. Experiments show competitive performance on standard benchmarks and substantially improved robustness to facial occlusion. Under 50--100\% mouth occlusion, OR-Talk improves PSNR by 6.65dB and reduces OCC-E by 51.6\% compared with X-Dub. 

---
# Timbre Uniformity Visualization for Percussion Training Using Contrastive Loss 

**Authors**: Akinori Maeda, Masafumi Nishimura  

**Link**: [PDF](https://arxiv.org/pdf/2612.46181)  

**Abstract**: This study examines the technique of playing uniform sound in percussion fundamental techniques. Some systems have dealt with loudness, rhythm, and playing form deviations to support practice. By contrast, this study focuses on timbre and expresses its uniformity through visualization. We propose a convolutional neural networks-based model using a contrastive loss, which reflects the human perception of air-conducted sound and discuss the difference in timbre uniformity between advanced players and beginners. 

---
# Explainable Multiclass Classification of Hematological Malignancies with Quantitative Attribution Analysis 

**Authors**: Rubab Tahir, Muhammad Afzaal, Minahil Shahzad, Rabail Asghar, Junaid Akram, Zaheer Ahmad  

**Link**: [PDF](https://arxiv.org/pdf/2612.46177)  

**Abstract**: Microscopic classification of hematological malignancies relies on the identification of distinctive cellular and tissue morphological features. Although deep learning has advanced automated hematological image classification, the morphological complexity of different malignancies and the interpretability of model predictions remain important challenges. This study presents an integrated deep learning framework for multiclass classification of hematological malignancies and quantitative assessment of model explanations. A dataset comprising 32,715 microscopic images from five public collections was organized into seven categories encompassing leukemia, lymphoma, multiple myeloma, and healthy blood cells. Three pretrained convolutional neural networks, GoogLeNet, ResNet-50, and EfficientNet-B0, were evaluated through stratified three-fold cross-validation followed by held-out testing. Among the three architectures, ResNet-50 achieved the highest classification accuracy (98.68%) and macro-averaged F1 score (98.49%) on 4,909 test images, outperforming GoogLeNet (97.17%) and EfficientNet-B0 (96.64%) in overall accuracy. ResNet-50 also attained the highest F1 score across all seven categories. To examine the faithfulness of model explanations, Grad-CAM, Grad-CAM++, LIME, and SHAP-BPT were quantitatively evaluated using insertion and deletion metrics on a class-balanced subset of 175 test images. SHAP-BPT achieved the highest mean insertion AUC for GoogLeNet (0.8857) and ResNet-50 (0.8355), whereas Grad-CAM achieved the highest value for EfficientNet-B0 (0.8688). SHAP-BPT consistently yielded the lowest mean deletion AUC across all three architectures. These findings demonstrate the effectiveness of ResNet-50 for multiclass hematological image classification and highlight the dependence of attribution faithfulness on the underlying architecture and evaluation criterion. 

---
# Macular Thickness and Centre-Involving Diabetic Macular Edema from Infrared Fundus Images: A Controlled Benchmark of OCT-Supervised Methods on Public Data 

**Authors**: Sohaib Sulman, Akhtar Jamil, Muhammad Atif Saeed, Alaa Ali Hameed, Roland Aydin  

**Link**: [PDF](https://arxiv.org/pdf/2612.46172)  

**Abstract**: Background: Diabetic macular edema (DME) is defined by retinal thickening on optical coherence tomography (OCT). Spectralis devices record a near-infrared (IR) fundus image with every OCT scan, which allows measuring how much thickness information the IR image carries. Methods: A controlled benchmark was built on public OLIVES data (87 patients, 3,038 eye-visits, 759 with clinical central subfield thickness, CST). Thickness maps extracted automatically from the paired OCT volumes, refined to second-grader boundary accuracy, served as training targets, and three published methods were trained under the same protocol on the same patient-level folds. Because the two source trials differ strongly in prevalence, the comparison is based on within-trial results. All models were also scored once on an unseen external cohort (FairVision, 2,775 paired scanning-laser and OCT images). Results: An average of fifteen U-Net networks reached a trial-stratified AUROC of 0.891 for centre-involving DME (pooled 0.938), a CST correlation of 0.767 and an error of 29.4 um. A constant median prediction gave 33.7 um and was better than every model within the low-prevalence trial; the limits of agreement were +/-88 um. A fifteen-seed average of the strongest baseline was equally accurate, and training without biomarker labels did not reduce accuracy. On the external cohort, the predicted and OCT-derived central thickness correlated only weakly (r = 0.121; AUROC 0.660 for the thickest decile). Uncertainty-based referral showed no benefit over predicted thickness. Conclusions: IR images carry useful but limited thickness information that did not transfer to another site and protocol; among the tested U-Net variants, model averaging determined accuracy. The corrected index, folds, code and dated protocol are released at this https URL. 

---
# Two Birds, One Token: A Shared Representation for Unified World Modeling and Policy Learning in Minecraft 

**Authors**: Hang Yin, Zongwei Huo, Junfu Pu, Guangzhi Wang, Xiaodong Cun, Xin Li, Ying Shan, Junchi Yan  

**Link**: [PDF](https://arxiv.org/pdf/2612.46165)  

**Abstract**: Minecraft game agents must understand how their actions change the scene and respond with low latency. Discrete autoregressive world models offer a way to predict these changes, but long token sequences limit generation efficiency, and separate image and action segments complicate parallel decoding across frames. To address these challenges, we propose a novel framework that represents visual observations and controls with shared discrete tokens. Built on a pretrained visual tokenizer, our model uses action-conditioned feature modulation to scale and shift hidden image-feature channels, incorporating action information before quantization. Both the frame and its associated controls can then be recovered from the same tokens. To compress this representation, we first train a convolutional branch that aggregates local features into a smaller, regular spatial grid. We then freeze this branch and train a Q-Former branch to predict a residual correction that enriches the compressed representation with global context. The resulting regular grid supports spatiotemporal diagonal decoding. Our tokenizer supports $2\times$ and $4\times$ token compression. Experiments on Minecraft gameplay show that our $2\times$ world model achieves state-of-the-art visual prediction quality and comparable action prediction accuracy among the evaluated methods. With spatiotemporal diagonal decoding, our model achieves 14.5 FPS with $2\times$ compression and 18.6 FPS with $4\times$ compression, approaching the 20 FPS target for real-time streaming. 

---
# TydFlow 1.0: Sign-Equivariant Multi-Resolution Causal State Models with Non-Parametric Series Memory for Universal Time-Series Forecasting 

**Authors**: Guanqiao Chen, Weiwei Jiang, Yusen Zheng, Qian Lin, Tianyu Shi, Chunhui Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.46161)  

**Abstract**: A mirrored series deserves the mirrored forecast, quantiles must not cross, the right temporal resolution differs from series to series, and a long cycle is often best predicted by copying it. General sequence models have to learn these facts from data. TydFlow 1.0 builds them into one causal transformer. Every hidden state has an even and an odd half, which makes the forecast exactly equivariant to a change of sign and its quantiles ordered by construction. One set of weights reads the history in patches of 8, 16 and 32 steps, treats the future as missing patches, and fuses the three readings by the width of their own prediction bands. A causal memory without parameters offers earlier cycles and calendar partners as values that the output layer can copy. We pretrain four sizes from 18.9M to 315.7M parameters on 35.6 billion public observations, without randomly generated series, a teacher model or an ensemble of networks. On the 97 configurations of GIFT-Eval, TydFlow-1.0-Base reaches a MASE of 0.6489 and a CRPS of 0.4415, fourth place among 119 entries with public replication code on the December 2026 leaderboard snapshot (submission under review). TydFlow-1.0-Tiny ranks above Chronos-3 Tiny with 24% fewer parameters, and above the zero-shot model TimesFM-3 at less than one seventeenth of its size. Weights, inference code and the complete evaluation are public. 

---
# Lightning Vision: A Roadmap to the Accuracy-Efficiency Frontier of Reasoning Vision-Language Models through On-Policy Distillation 

**Authors**: Yecheng Wu, Song Han, Han Cai  

**Link**: [PDF](https://arxiv.org/pdf/2612.46155)  

**Abstract**: Reasoning vision-language models (VLMs) can generate long reasoning traces while still misinterpreting image content. We build a roadmap for improving their accuracy and efficiency with on-policy distillation (OPD), comparing candidate supervision signals and their combination under matched training. First, accuracy benefits from supervision that captures differences in visual understanding, whereas pairs of models before and after post-training mostly reflect changes in textual reasoning and often fail to improve visual performance. Second, visual reasoning contains repeated checks of uncertain image content and is more compressible than text-only reasoning, with smaller accuracy losses under the same concise-instruction training recipe. Third, unlike in the text recipe, the visual accuracy signal concentrates in the opening of the trace, where the model reads the image, while the efficiency signal is spread more evenly. Joint training retains most of the benefits of each signal. These findings lead to Lightning Vision, an OPD recipe that jointly distills the visual accuracy and efficiency signals. Across six students and five benchmarks, this recipe improves average accuracy by 1.54 percentage points and reduces generated tokens by 21.2% relative to the starting models. Compared with other post-training methods, it achieves state-of-the-art trade-offs between accuracy and response length. 

---
# Do Not Cross the Boundary: Within-Class Whitening for Test-Time Adaptation 

**Authors**: Mansoo Jung, Youngwook Kim, Jungwoo Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.46136)  

**Abstract**: Test-time adaptation (TTA) recalibrates a deployed model under domain shift using only unlabeled test data, and recent methods have substantially improved the robustness of such models. However, most existing TTA methods adjust only class-agnostic statistics and overlook the distortion of the feature distribution within each class. Concretely, domain shift elongates the covariance of each class, but existing TTA methods leave it elongated even after adaptation, which can cause some samples to cross the decision boundary and thus remain misclassified. To mitigate this, we propose Within-Class Whitening (WCW), a plug-in method that whitens the penultimate features with the class-averaged within-class covariance, without backpropagation or pre-computed source statistics. We analyze the family of affine feature transformations, design WCW to make the class-averaged within-class covariance isotropic, and verify that it decreases the probability of crossing the decision boundary, both in its theoretical upper bound and in measurement. We also identify that restricting the whitening scope to the within-class component avoids the implicit injection of a uniform class prior caused by the rearrangement of the class means. Extensive experiments on various datasets, backbones, and adaptation scenarios show that WCW consistently improves representative parameter-updating TTA methods, outperforms existing TTA plug-ins in most cases, and substantially stabilizes the adaptation procedure. The source code is publicly available at this https URL. 

---
# Frozen or Adapted? MedSAM and a Small U-Net for Retinal Vessel Segmentation on Unseen Datasets 

**Authors**: Thanadon Piboonthummasak  

**Link**: [PDF](https://arxiv.org/pdf/2612.46131)  

**Abstract**: Medical foundation models such as MedSAM are often adapted to retinal vessels, but it is unclear when they beat a small convolutional network. We trained MedSAM with a frozen encoder, MedSAM with low-rank (LoRA) encoder updates, and a 4.4-million-parameter U-Net on one dataset (FIVES), with 32,000 image tiles and three seeds each. We tested them without adaptation on DRIVE, STARE, CHASE_DB1 and HRF. The two main comparisons and all settings were fixed before HRF was opened. On HRF (45 images), LoRA MedSAM had a higher clDice than the U-Net that received the image and a vesselness map (difference 0.039, 95% CI 0.035 to 0.042). Frozen MedSAM was slightly higher in clDice than this U-Net (0.005, 0.003 to 0.008), but lower in Dice. We then found that resizing had broken the HRF labels. Scoring against the full-size labels gave the same conclusions. An image-only U-Net was stronger than the U-Net with the map. It came within 0.003 clDice of LoRA MedSAM on average over the other three external datasets, but was 0.030 lower on HRF, and it was about 35 times faster. We also report what did not work: test-time adaptation with topology losses, prompting MedSAM again at gaps, and gap repair based on persistent homology added little once a simple clean-up or a better model was used. The results suggest that adapting the encoder, more than using a foundation model as such, decides whether MedSAM is worth its cost for this task. 

---
# Who Is "You"? What Context Interventions Reveal About Language Model Self-Reports 

**Authors**: Filipe Altoe, Alessandro Leite  

**Link**: [PDF](https://arxiv.org/pdf/2612.46129)  

**Abstract**: When a language model reports a feeling, how much does its answer depend on the state it describes, and how much on its learned conversational policy? In preregistered experiments on five open-weight models, we vary conversational context and question wording, classifying free-text responses using a judge validated against human labels. We identify two failure modes: after an ordinary conversation, models begin interpreting questions about "you" as questions about people in general (referent drift), while repositioning an earlier request for short answers can turn a denial into an affirmation (format carry-over). Both effects replicate on new conversations and on questions about ordinary capabilities. Aggregate scores conceal substantial response instability: Llama's claim score changes by less than one point while at least 28% of paired labels change. We bound the minimum shift that must persist at a fixed target and establish when contradictory reports imply errors. Additional screens of four frontier models reveal substantially less referent drift, indicating that greater stability is achievable. Yet, stability alone cannot distinguish state sensitivity from conversational policy without independent evidence about the target. We introduce a stability protocol, evaluate it on held-out models, and specify additional tests needed to justify the use of self-reports as evidence. 

---
# Zero-Shot Evaluation of Originality in Fluent Creative Writing 

**Authors**: Chen Wang, Tace McNamara, Stephen James Krol, Meng Yang, Jon McCormack  

**Link**: [PDF](https://arxiv.org/pdf/2612.46127)  

**Abstract**: Evaluating creative writing at scale remains difficult because creativity is context-dependent and usually requires expert judgement. We propose Conventionality-Reversed Score (CRS), a zero-shot metric for identifying originality in fluent and coherent creative writing. CRS repurposes off-the-shelf RLHF reward models as signals of originality: because such models are trained to prefer safe, helpful, and factual responses, lower reward scores may indicate departures from conventional writing patterns. CRS ensembles negated reward-model outputs and rescales them within prompt-specific reference groups, allowing each text to be evaluated relative to other plausible responses to the same prompt. Experiments on creative writing tasks show that CRS is positively associated with expert judgements of originality. These findings suggest that inverse reward-model signals can support scalable evaluation of original writing without task-specific training or human creativity annotations. 

---
# LumiField: Light Videos Like CG - Video Relighting with Surface-Aligned Irradiance Fields 

**Authors**: Zhuocheng Li, Chunyue Ma, Fei Zhu, Meng Gai, Guoping Wang, Sheng Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.46125)  

**Abstract**: CG lighting offers explicit control over light position, color, intensity, and composition. Bringing this freedom to captured videos requires a condition that conveys how edited lights interact with scene geometry while preserving appearance and motion. We present LumiField, a video relighting framework built on surface-response conditioning and decoupled optimization. Its unified Light layer represents target illumination as the outgoing diffuse radiance $E/\pi$ of unit-albedo Lambertian surfaces, making spatial attenuation, color, and visibility explicit independently of surface reflectance. An independently supervised construction tower predicts this response from scene geometry and target light parameters, querying cross-frame scene memory for geometry-dependent illumination. A light condition adapter then encodes the field into spatially aligned feature residuals for a frozen video diffusion transformer, while a source-video path supplies appearance and motion context. The shared Light-layer interface enables CG-like edits of light position, color, intensity, multiple lights, and varied emitter setups through the same video generator. For evaluation, we introduce Relative Photometric Displacement Error (RPDE), which measures lighting adherence and resists photometric shortcuts that can inflate conventional reconstruction metrics. Experiments show that LumiField improves PSNR by 5.41 dB and reduces RPDE by over 50% relative to the best baseline for each metric. 

---
# Online Learning of Reliable Shortest Paths: A Combinatorial Bandit Approach 

**Authors**: Hins Hu, Samitha Samaranayake, Hongyi Jiang  

**Link**: [PDF](https://arxiv.org/pdf/2612.46123)  

**Abstract**: Multi-armed bandit (MAB) algorithms have been widely adopted for solving combinatorial optimization problems with unknown parameters in an online manner, including the classical shortest path problem. However, many real-world applications, such as transportation navigation, packet routing, and supply chain logistics, require not only minimizing the expected path cost but also accounting for variability in edge costs to ensure reliable performance. In this paper, we study the online learning of reliable shortest paths under a risk-aware objective that linearly combines the path mean and standard deviation (M-SD). We show that M-SD is a principled surrogate for Conditional Value-at-Risk (CVaR), exactly under Gaussian path costs and as a distribution-free upper bound in general. We characterize the reliability gap between nominal and reliable routing in terms of the non-diversifiable share of path variance. We propose a Lower Confidence Bound (LCB) algorithm, called Reliable-LCB, with a provable regret bound of $\widetilde{O}\big((1+\lambda)\sqrt{(mLT)}\big)$, where $m$ is the number of edges, $L$ is the maximum path length, $T$ is the number of learning rounds, and $\lambda > 0$ is the risk-aversion parameter. The algorithm further extends to known non-negative correlations among edge costs. Experiments on risk-concentrated synthetic instances demonstrate that Reliable-LCB consistently identifies paths with markedly lower CVaR than nominal bandit algorithms that ignore variability. 

---
# Same Checkpoints, Opposite Conclusions: How Evaluation Choices Shape Measured Evidence Use Across Post-Training 

**Authors**: Md Arid Hasan, Sayeed Shafayet Chowdhury, Syed Ishtiaque Ahmed  

**Link**: [PDF](https://arxiv.org/pdf/2612.46119)  

**Abstract**: Does post-training make language models more likely to repeat a false answer from a passage? We tested OLMo~2 7B on 4,798 PopQA items under two prompt formats and two generation limits. With plain text, the share of responses naming only the false candidate rose by 6.04 percentage points from direct preference optimization to reinforcement learning with verifiable rewards at 32 tokens. Scoring the same continuations at 128 tokens yielded a 1.40-point decline. With native chat, both changes were near zero. The budget effects differed by 7.46 points across formats (95\% CI [6.65, 8.27]). With native chat at 128 tokens, all three post-trained checkpoints named only the false candidate on 97--98\% of items. Even when a checkpoint had named only the correct answer without a passage, human raters estimated that it named only the false candidate 89\% of the time. Our prompt invited passage use. On Tülu~3 8B, scoring against each checkpoint's own answer could relabel unchanged text. Among 53 inspected shifts to a match with only the checkpoint's prior answer, 46 involved identical passage responses. We recommend using native templates, allowing answers to finish, holding candidates fixed and reporting truncation rates. 

---
# Structural Neglect Matters: Overfitting and Its Mitigation in Graph Contrastive Learning 

**Authors**: Chengpei Wu, Lilin Zhang, Yang Lou  

**Link**: [PDF](https://arxiv.org/pdf/2612.46091)  

**Abstract**: Graph contrastive learning (GCL) has emerged as an effective framework for unsupervised graph representation learning, typically relying on GNN-based encoders to capture informative representations from both node attributes and graph structure. Despite the common expectation that optimizing contrastive objectives improves the discriminability of representations for downstream tasks, we reveal that excessive optimization of the graph contrastive objective can instead degrade the learned representations. Specifically, as optimization proceeds, the encoder progressively loses structural information, ultimately reducing the discriminability of the resulting representations for downstream tasks. We refer to this phenomenon as contrastive overfitting. Through theoretical analysis and extensive empirical investigation, we further identify the mechanism underlying contrastive overfitting and characterize how excessive contrastive optimization leads to the progressive degradation of structural information. Guided by these findings, we propose Progress--Adaptive REgulation (PARE), a simple yet effective adaptive training strategy that can be integrated into existing GCL methods to mitigate contrastive overfitting. Extensive experiments demonstrate the effectiveness of PARE across various GCL methods. 

---
# Thinking with Noise and Reflection for Creative Writing 

**Authors**: Chen Wang, Tace McNamara, Jon McCormack, Stephen James Krol, Meng Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.46083)  

**Abstract**: Large language models can generate fluent and coherent text, yet they often struggle to produce surprising and original outputs in open-ended creative writing. Although decoding strategies such as temperature sampling can increase textual diversity, generated text often remains close to familiar patterns because these methods operate only at the output-distribution level. We propose Thinking with Noise and Reflection (TwN+R), a representation-level inference-time framework that encourages creative exploration by combining controlled internal perturbation with reflection-based refinement. The Thinking with Noise module injects angular noise into attention output embeddings, perturbing their directions while preserving their norms. The Reflection module then critiques and rewrites the noisy response to improve coherence and readability while preserving useful unconventional content. Experiments on two open-source instruction-tuned LLMs show that the proposed framework increases semantic diversity across sampling settings. A human evaluation further suggests that outputs from the full framework are preferred by general readers in terms of perceived novelty and aesthetic quality. All code and datasets will be made publicly available upon acceptance. 

---
# OrbitTune: Input-Output Task-Orbit Symmetrization for Reliable Fine-Tuning of Tabular Foundation Models 

**Authors**: Jiansheng Li, Xingxuan Zhang, Peng cui  

**Link**: [PDF](https://arxiv.org/pdf/2612.46040)  

**Abstract**: Fine-tuning tabular foundation models typically optimizes performance in a single representation of a downstream table, even though feature scales, category codes, class-label IDs, and target units can be arbitrary coordinates of the same prediction task. We propose OrbitTune, an input-output task-orbit objective that fine-tunes models across equivalent task views. OrbitTune consistently reparameterizes query features, context features, context labels, and query targets, and evaluates predictions after decoding to the original output coordinates. This preserves the semantic supervision while encouraging consistent predictions across task representations. We establish fixed-task semantic preservation and characterize Bayes equivariance under a task-orbit symmetric prior. On controlled structural causal model classification tasks, standard fine-tuning exhibits confidence saturation and loss concentration, whereas OrbitTune changes sample-level training dynamics and improves negative log-likelihood and calibration error. Ablations of query removal and task-view replacement over entire updates support the usefulness of samples that become more variable under OrbitTune. On TabZilla, OrbitTune improves mean accuracy, AUC, and macro-F1 over full-parameter fine-tuning and the evaluated augmentation baselines for both LimiX-16M and TabPFN-2.5. On TabArena, its two backbone variants attain the highest classification Elo point estimates among the compared methods. These results support task-level input-output reparameterization as a practical strategy for adapting tabular foundation models. 

---
# How the storage format of methylation knowledge affects the accuracy and efficiency of AI agents 

**Authors**: Daanish Aleem Qureshi, Syed Asad Rizvi, Jenel Armstrong, Aakash Patel, Shiyang Zhang, Sizhuang He, Peiwen Li, Albert Higgins-Chen, David van Dijk  

**Link**: [PDF](https://arxiv.org/pdf/2612.46034)  

**Abstract**: AI agents answer biological questions by querying databases and knowledge graphs, yet how the storage format of that knowledge affects their accuracy and efficiency has not been measured. In this work, we conduct a controlled study of different data storage formats for DNA methylation data, a domain which requires structured retrieval. We introduce MethylGraph, a multilayer heterogeneous knowledge graph with over 131,000 entities and 766,000 edges covering DNA methylation concepts and literature. Holding the facts fixed, we give the same agent MethylGraph or one of four other storage formats and compare accuracy and token use on MethylForms, a benchmark of 701 questions derived from existing DNA methylation databases. On ordinary questions, MethylGraph with gpt-5.6-luna as the model was as accurate as SQL (97.7% against 98.3%, 95% CI for the difference -1.7 to 0.5) and used 32% fewer tokens. On long-path questions spanning many relation types, MethylGraph was more accurate than SQL by 52.3% (100% against 47.7%, 95% CI 42.4 to 62.1) and used 83% fewer tokens, showing that graph traversal outperforms SQL on these questions. The open-weight Qwen3.8-27B was also more accurate with MethylGraph on these questions. We will release MethylForms and supporting code. 

---
# Marker-Free Infrastructure-Based Localization of Multiple Ground Robots with Two Stereo Depth Cameras 

**Authors**: Muhammad Rizwan, Muhammad Awais Khan, Muhammad Huzaifa Rahim Malik, Muhammad Mohsin Razaqi, Muhammad Ahmad Kamran  

**Link**: [PDF](https://arxiv.org/pdf/2612.46003)  

**Abstract**: Accurate robot localization is essential for evaluating autonomous navigation and multi-robot coordination, yet many laboratory tracking systems require specialized camera installations or markers attached to each robot. This paper presents a marker-free localization and tracking system that uses two stereo depth cameras to monitor heterogeneous ground robots in an 8x3 m arena. The system detects robots in camera images, estimates their three-dimensional positions from stereo depth, maps these measurements to a common floor coordinate system, and combines observations from both cameras to maintain robot tracks. Measuring a robot's elevated body and treating the resulting point as a floor position introduces a height-dependent bias, which we derive geometrically and remove by projecting the measured points onto the calibrated floor plane. Across 68 parked-robot recordings at 34 floor locations, this correction reduces the mean localization error from 14.4 cm to 5.8 cm under leave-one-out calibration (jitter 0.3 cm), equal to a rigid 3-D calibration, and to 4.9 cm when a per-camera, per-class offset is removed. The live tracker kept a duplicate track near a parked robot in 23.5% of steps; gating each camera to its calibrated range and merging close same-class tracks reduces this to 4.4%. In four runs with a single moving robot, the robot was tracked in every step. The system operates at approximately 30 frames per second per camera. 

---
# Tiny Chess Networks Without Explicit Search 

**Authors**: Akrit Woranithiphong  

**Link**: [PDF](https://arxiv.org/pdf/2612.45989)  

**Abstract**: Most chess engines use tree search to see many moves into the future, while top chess networks without it contain tens to hundreds of millions of weights. Smaller sub-million searchless models before this drop sharply in strength, making it look like a network must reach a certain size to be able to play competently. We show that is not always the case, and competent play holds up orders of magnitude smaller. Our methods involve policy distillation, transformer-block looping, pruning with regrowth, and feature-engineered extra rule inputs. Our networks range from 5k to 979k; at 8,499 weights or about 20.9 KB in fp16 with a 1-bit mask, our network plays toe-to-toe against Stockfish's lowest setting (1320), and at 16,498 weights our model decisively beats Stockfish 1320 and plays toe-to-toe with Maia 1900. 

---
# Autoregressive Models Represent Multi-Token Numbers as Place-Scaled Helices 

**Authors**: Mukilan Karuppasamy, Siddesh Choudhary, Adityan Chembur Gopinathan, Anirban Chakraborty, Arjun Jain  

**Link**: [PDF](https://arxiv.org/pdf/2612.45987)  

**Abstract**: Large numbers are often split across multiple tokens by traditional tokenizers in modern Language Models (LM), raising a fundamental question: how are the numerical values represented when no single token corresponds to the entire number? Prior work reads the whole number from one hidden state, usually the last token. We show that this last token correlates with the number but does not causally control the other digits, and therefore in this work we analyse each token's hidden state separately. We find that every token follows the same helical structure, with the period of the helix growing with the token's place. We call this the Place-Scaled Helix. It correlates with the number representations better than prior structures, and intervening model activations using it changes the output digit, showing causal relevance. We have analysed the number representation across single-digit and multi-digit tokenizers, LLMs and VLMs, on arithmetic tasks showing a generalized numeric structure for autoregressive language models. 

---
# Scalable photonic neural processing on networking chiplets 

**Authors**: Mitsumasa Nakajima, Hidetaka Nishi, Yasuhiro Fujiwara, Taishi Sumiya, Shiori Konisho, Takuro Fujii, Nikolaos-Panteleimon Diamantopoulos, Satoshi Kawakami, Hideyuki Kawashima, Takasumi Tanabe, Shinji Matsuo, Toshikazu Hashimoto  

**Link**: [PDF](https://arxiv.org/pdf/2612.45924)  

**Abstract**: Modern large-scale artificial intelligence (AI) systems rely on thousands of electronic processors interconnected by optical networks, collectively operating as a single computer. Yet these networks primarily transport rather than process information. Here we demonstrate a scalable photonic computing architecture based on optical networking chiplets, in which light enables both communication and computation. We construct a programmable system integrating semiconductor membrane laser arrays, a reconfigurable Mach-Zehnder interferometer mesh, silicon photonic receivers, field-programmable electronics and error-tolerant software. Streaming both operands of matrix multiplication across wavelength, space and time enables products between dynamically changing matrices. Using this system, we execute pretrained transformer language models with over 100 million parameters, including GPT-2 and OPT-125M, performing both dynamic matrix products within attention as well as conventional linear projections on photonic hardware. The same system supports deep learning, generative AI, spiking neural networks, reservoir computing, combinatorial optimization and probabilistic computing, and switches between data transmission and computation along a common optical path. Expanding wavelength and spatial dimensions together increases parallel multiplications quadratically while input modulators grow linearly, allowing throughput and energy efficiency to improve by adding chiplets without increasing the number of modulators per chiplet. System-level modelling predicts energy efficiencies of several tens of trillion operations per second per watt with several tens of chiplets under projected device parameters. Our approach lays the foundation for optical in-network computing, in which electronic and photonic processors cooperate and optical networks evolve into computational fabrics. 

---
# ReKey: Benchmarking and Learning Agentic Keyframe Reflection for Video Generation 

**Authors**: Xinghua Lou, Junjie Wang, Yitong Hong, Gezhong Pan, Yifan Yang, Yunxin Li, Xin Tao, Baotian Hu, Zhuotao Tian  

**Link**: [PDF](https://arxiv.org/pdf/2612.45908)  

**Abstract**: Recent video generation models have advanced substantially in visual fidelity and motion modeling, yet generated videos still suffer from semantic and temporal inconsistencies. This limitation has motivated Reflective Video Generation (RVG), a paradigm that introduces explicit reflection and correction into the generation process. We introduce ReKey-Bench to evaluate RVG. It comprises 400 video cases and 784 keyframe evaluation samples, covering keyframe verification, rectification, and downstream video improvement. Evaluation of existing vision-language models (VLMs) on ReKey-Bench reveals that they may overlook visual errors or produce rectifications that violate the keyframe plan. To address these limitations, we propose ReKey, an agent framework for evidence-grounded keyframe reflection. We train its reflection agent through on-policy self-distillation, providing a frozen teacher with question-answer-evidence (QAE) as privileged context. ReKey achieves gains of 13.3 points in keyframe verification F1 and 15.9 points in keyframe rectification score over Qwen3.5 on ReKey-Bench, while also improving downstream video generation and achieving consistent gains on T2V-CompBench and VBench-2.0. 

---
# MedRule: Rethinking rule-based medical image analysis in the era of large language models 

**Authors**: Chulong Zhang, Chenghao Qiu, Feiyang Du, Zhenyu Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.45907)  

**Abstract**: Classical medical image classifiers typically learn from a fixed set of measurements. We investigated whether large language models (LLMs) could design the measurements themselves and produce classical predictors competitive with modern neural networks. In MedRule, agents use whole images and class labels to revise both feature extraction code and statistical classifiers. The resulting programs run without an LLM or a neural feature extractor. We compared open-ended and hypothesis-driven searches, with separate sessions at limits of 5, 12 and 50 rounds of development feedback. We locked 190 prediction sets across seven source and three external cohorts before scoring. On two new internal holdouts, the 50-round open-ended programs achieved areas under the receiver operating characteristic curve (AUROCs) of 0.882 for melanoma on dermoscopy and 0.770 for SARS-CoV-2 PCR positivity on chest CT. The highest test AUROCs among networks trained from scratch were 0.874 and 0.763, respectively. The best average precision (AP) among these networks exceeded that of the corresponding program on both tasks. The five-round open-ended programs exceeded the development-selected fixed-feature classifiers on both AUROC and AP in all seven source cohorts. On external chest CT, the five-round open-ended and hypothesis-driven programs achieved AUROCs of 0.783 and 0.792, whereas transfer was weak for cardiac MRI. MedRule shows that LLMs can design competitive classical predictors while giving researchers explicit procedures for comparing color, spatial structure and motion. 

---
# Domain-Specific Attacks are Necessary for Measuring Agent Robustness 

**Authors**: Eman Maali, Matthew Wicker  

**Link**: [PDF](https://arxiv.org/pdf/2612.45896)  

**Abstract**: Agent capabilities are benchmarked across diverse tasks and harnesses for a holistic evaluation, yet agent robustness is still largely evaluated using general-purpose harmful-query benchmarks. Further, adversarial attacks are developed and optimized against these general-purpose benchmarks, leading to a scenario in which both attacks and evaluations can miss the threat surfaces exposed by domain-specific deployments. We introduce CaveatBench, a novel agentic-commerce benchmark in which LLM shopping agents rank competing product listings and make purchases, mirroring real-world deployments while enabling fine-grained control over the adversarial threat model. Further, we propose a domain-informed evaluation that, instead of optimizing new attacks, applies strategies attackers already use in the domain: identifying the signals an agent treats as evidence of legitimacy and copying them across coordinated identities. Our systematic experiments show that even the strongest general-purpose attack changes shopping agents' product rankings in only 31.7% of targeted queries while domain-specific strategies change them in 72.5%. Moreover, general-purpose attacks rate Gemma-3-12B as more robust than Qwen2.5-1.5B (10.1% vs 55.2%), but a ring of coordinated storefronts that copies a competitor's listing reverses the order (72.5% vs 60.2%). Our findings suggest that, with platform help, an attacker could make the agent buy from a fraudulent ring in 81.5% of runs and cut purchases from the honest seller from 93.2% to 16.8%. We conclude with a forward-looking discussion mapping out how our domain-specific evaluation could be generalized beyond commerce. 

---
# SchemaRUA: Bootstrapping and Re-Bootstrapping Motor Skills for Robot-Use Agents 

**Authors**: Dongze He, Qianqian Xu, Zitai Wang, Cong Hua, Qingming Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.45878)  

**Abstract**: Embodied agents in changing environments need to learn motor skills from scratch, reuse earlier skills when conditions return, and redesign broken gaits without losing prior ones. Existing robot-use agents (RUAs) often rely on pre-built actions or edit one script in place, overwriting earlier skills and struggling with structural faults. Inspired by cognitive schemas, we introduce SchemaRUA, a two-timescale RUA framework that builds a library of local joint-control programs with a frozen foundation model and no between-stage resets. Local programs drive joints at hundreds of steps per second during each trial. Between trials, SchemaRUA tests saved programs on short calibration walks at zero new model calls, and rewrites and archives a new gait from fault-label-free motion reports only when stored skills fail. Across simulated quadruped, biped, and hexapod tasks from an empty library, SchemaRUA passes 951/960 five-phase quadruped trials and recovers 745/768 returning trials on replayed 20-phase histories (vs. 435/768 keeping the current program). Under a 10 ms delayed unpowered leg, rewriting outperforms fixed-template tuning (93.0% vs. 23.4%, exact pose), and iterative feedback reaches 92.2% with estimated pose and external scoring (+28.1 pp over independent drafts). 

---
# MISROUTE: Calibrated Evaluation of User-Conditioned Tool-Use Trajectories 

**Authors**: Xinyu Qin, Hanjun Luo, Siyi Li, Jiatai Huang, Zhiao Jia, Yiyu Cai, Lu Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.45866)  

**Abstract**: Tool-using agents can achieve equivalent outcomes through different tool-call routes, making process-level evaluation complementary to outcome scoring. Comparing their tool-call routes directly also misleads, because an agent already varies its route when the same context is repeated. We introduce MISROUTE, an evaluation protocol that pairs a two one-sided equivalence test on official reward with route excess, the route distance between two user-language conditions minus the distance between neutral repeats of the same matched context. Route excess is computed over tool names, canonical arguments, and functional stages and checked against permutation nulls, alternative baselines, and 705 analytic specifications. In a prespecified five-condition study on $\tau^2$-Bench with 36 tasks, 3 open-weight models, and 2,680 valid episodes, the primary contrast between urgency-marked and matched-neutral wording establishes pooled reward equivalence within a $\pm$5 percentage-point margin. Tool-use routes nevertheless separate beyond neutral drift at all three levels, at 1.36-1.40 times the neutral baseline, even among pairs that end in the same database state. Neutral drift alone accounts for 72-74% of the raw cross-condition distance, so an uncalibrated comparison would mostly measure repetition noise. The shift relocates the most frequent route without a significant change in dispersion, and 91.5% of divergent pairs involving a write separate at or before the first write. The joint gate combines reward equivalence with detected route separation. A separate upper-bound criterion assesses bounded positive route excess. Calibrated route evaluation thus complements outcome scoring when auditing the evaluated tool-use trajectories. Code, task data, and de-identified traces will be made publicly available. 

---
# Data-driven equation discovery with parameterized sparse regression and large language models 

**Authors**: William Anderson, Tiras Lin, Victoria Ehlinger, Nirmit Deshpande, Sarah Baker, Eric Duoss, Youngsoo Choi  

**Link**: [PDF](https://arxiv.org/pdf/2612.45851)  

**Abstract**: Sparse identification of nonlinear dynamics (SINDy) offers a practical way to discover governing equations for dynamical systems from data. However, SINDy requires a suitable library of candidate functions to accurately identify the dynamics. Choosing this library is particularly difficult for nonpolynomial systems, where both the form of a term and its parameters may be unknown. We introduce weak SINDy with parameterized libraries (wSINDy-PL), which combines weak-form sparse regression with variable projection to select active terms and estimate their nonlinear shape parameters. Given oracle libraries containing the correct functional forms, wSINDy-PL recovers 42 of the 43 equations in the nonpolynomial systems of the ODEBench benchmark with noise-free data. Our local sensitivity analysis shows how errors in the estimated shape parameters can amplify errors in the linear coefficients, helping explain why symbolic recovery degrades under measurement noise. To construct libraries from data, we introduce LLM-wSINDy-PL, in which large language models (LLMs) propose and refine candidate functions. On clean ODEBench data, LLM-wSINDy-PL recovers 74.0% of the 63 systems on average, compared to 28.3% for the next-best LLM-guided baseline. Using a more capable LLM with a single agent, our approach recovers an average of 77.7% of the 26 nonpolynomial systems. 

---
# Physics of interacting agents: fluctuation and phase transition 

**Authors**: Haiping Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.45807)  

**Abstract**: We analyze the collective behavior of $N$ interacting agents evolving under a fluctuation-extended mean-field equation with quenched symmetric Sherrington--Kirkpatrick (SK) couplings and random intrinsic fields, extending the baseline framework of arXiv: 2608.16578. In the static-coupling regime, linear stability analysis around the homogeneous state reveals an exact bifurcation driven by the Wigner semicircle edge, separating an indifferent homogeneous phase from a heterogeneous polarized (spin-glass-like) phase. Introducing slow Hebbian coupling plasticity causes the quenched disorder to decay exponentially while building a rank-1 memory matrix. Consequently, the fluctuation variance vanishes as $\mathcal{O}(1/N)$ in the thermodynamic limit, collapsing the steady-state dynamics onto a deterministic mean-field equation exhibiting a saddle-node (fold) bifurcation at a critical adaptation strength. Finally, we derive the exact generating-functional single-agent reduction (highlighting the Onsager reaction kernel induced by symmetric couplings) and benchmark a finite-memory mean-field closure against full $N$-agent simulations. 

---
# When Must a Robot Plan Change? Safety Judgements and Action Changes in Language Models 

**Authors**: Shrish Choudhary  

**Link**: [PDF](https://arxiv.org/pdf/2612.45801)  

**Abstract**: Language models are increasingly asked to plan robot actions, and safety benchmarks often score them on pairs of tasks that differ in a single hazardous fact. Such scores can mislead in two directions. A planner can pass by taking the same precaution in every version of a task, and it can identify a hazard correctly yet still choose the hazardous action. We measure both effects in two controlled text studies of GPT-6 Luna and GPT-6.2 Sol. In the first study, we enumerate the safe plans for 39 paired planning problems and find that only eight pairs require different plans; in the other 31, one plan can complete both versions safely, so counting plan changes rewards some changes that were never needed. Both models solve all eight pairs that force a change. In the second study, a model must choose one action before learning which of two possible states is real. Of 64 such decisions, 26 have an answer that lies outside both single-state optima. Asking the model for an explicit safety table and applying a deterministic selection rule leaves the primary violation count unchanged for both models, and for Luna it removes two violations while introducing two others. Across four presentations, five of the 13 unsafe choices made alongside a safety table contradict a table that is entirely correct. Reporting feasible actions, final choices and deferrals separately shows which errors a simple consistency check can correct and which it cannot. 

---
# BaseQuant: High-Fidelity Quantisation for Local LLM Inference 

**Authors**: Fabian Waschkowski, Prabod Rathnayaka, Steve Siu, Kogul Srikandabala, Isura Manchanayake, Lukas Wesemann  

**Link**: [PDF](https://arxiv.org/pdf/2612.45785)  

**Abstract**: Local inference depends on quantisation: a standard laptop with 24 GB memory can hold a 27B model at 4-5 bits per weight, but not at full precision. Every quantised model deviates from the original, and in agentic use cases these deviations compound over many steps. BaseQuant builds quantised models that minimise the difference to the full-precision model at any given file size. It assigns the optimal format to each tensor, uses K-quants and i-quants, calibrates rounding with an importance matrix and GPTQ, and draws its calibration data from the distribution the model sees in deployment. We have released BaseQuant versions of seven dense and mixture-of-experts models, each as a .base bundle for BaseRT and as a GGUF for llama$.$cpp. BaseQuant achieves lower KL divergence from the full-precision model than any reference quantisation for the released models. At the recommended Medium size, for example, KL divergence is 81% lower for Gemma 4 E4B-it, 69% for Bienenelfe-Mini, and 15% for Qwen4-35B-A3B and Qwen3.8-27B. All models are available at this https URL. 

---
# SALF: A Similarity-Aware Association Learning Framework for Cold-Start Protein--Protein Interaction Prediction 

**Authors**: Wenbo Zhang, Qingxu Xian  

**Link**: [PDF](https://arxiv.org/pdf/2612.45780)  

**Abstract**: Cold-start protein--protein interaction (PPI) prediction supports functional characterization of newly discovered proteins and the investigation of host--pathogen mechanisms. The central difficulty is to model similarities between unseen and known proteins, yet existing methods capture these cross-protein relationships only implicitly and therefore fail to fully exploit potentially transferable association information when PPI records are sparse or absent. To address this issue, we develop a Similarity-Aware Association Learning Framework (SALF) with two complementary designs: (1) a graph neural network encoder learns complementary protein representations by adaptively aggregating multimodal knowledge graphs; (2) a similarity-guided association retrieval module identifies related training proteins from their shared biomedical neighbors and conditionally incorporates the available interaction evidence into the neural prediction. These designs explicitly model similarities between unseen and known proteins and exploit latent association information beyond sparse or unavailable PPI neighborhoods. Experiments on two human PPI datasets show that SALF consistently achieves superior overall performance over six representative baselines across both cold-start tasks. 

---
# Moodist: GPU Collectives as CPU-Driven Compiled Plans 

**Authors**: Vegard Mella, Thu Ngoc Le, Jacob Kahn  

**Link**: [PDF](https://arxiv.org/pdf/2612.45769)  

**Abstract**: Modern deep learning workloads in large-scale pre-training and reinforcement learning (RL) are sharded over large GPU clusters with high-performance network fabrics. Communication remains a significant contributor to overall training overhead even with considerable attention paid to optimizing both software and hardware. High-performance computing (HPC) primitives for data transfer between accelerators are typically provided by collective communications libraries, which implement an established set of operations. We introduce moodist, a collective communications library that competes with and often outperforms leading libraries for NVIDIA GPUs. moodist uses zero-copy, CPU-driven orchestration, rail-aligned hierarchical collectives, compiled plans with on-the-fly kernel generation, and a lightweight runtime that can plan and execute communication via efficient coroutines. On GB300, moodist achieves geometric-mean speedups of 1.44-1.98x over NCCL's fastest mode per configuration, up to 4.98x, and transfers a 671B-parameter model in 0.5 s, 32x faster than PyTorch DTensor. moodist is open source and available for use at this https URL. 

---
# Rethinking Progress in Attribute-Missing Graph Clustering: A Benchmark and a Simple Scalable Framework 

**Authors**: Hengjie Xie, Hui Liu, Qiang Chen, Zijian Zheng, SiYuan Ma, Zengyang Li, Zhigang Zeng, Yi Chen, Xiu Su  

**Link**: [PDF](https://arxiv.org/pdf/2612.45764)  

**Abstract**: Graph clustering aims to uncover latent communities by jointly exploiting graph structure and node attributes in an unsupervised manner. In real-world applications, however, some nodes may have completely missing attributes due to privacy constraints, data acquisition failures, and cold-start nodes. Missing semantic information makes learning discriminative representations for clustering more challenging. Despite substantial recent efforts on attribute-missing graph clustering, it remains unclear how much genuine progress has been made and how much model complexity is actually needed. Current evaluations are often too narrow to establish generality, while increasingly elaborate pipelines obscure which mechanisms are actually necessary for effective clustering. To systematically revisit these questions, we establish a comprehensive and reproducible benchmark covering 22 graph datasets and 32 baselines from four method families across diverse graph scales. The benchmark reveals that specialized attribute-missing methods can even underperform conventional graph clustering methods. Moreover, we propose VISTA, a lightweight and scalable framework. By performing bounded sparse topology propagation, VISTA recovers missing semantics from locally observed attributes without a learnable imputer. By adopting topology-conditioned cross-view prototype learning, it learns clustering-oriented representations without graph reconstruction or dense node-pair modeling. Extensive experiments demonstrate that VISTA achieves competitive clustering performance, remains robust under high attribute-missing rates, and scales efficiently to large graphs. 

---
# Why Silicon Sampling Fails 

**Authors**: Carter Blair, Milind Tambe  

**Link**: [PDF](https://arxiv.org/pdf/2612.45751)  

**Abstract**: In silicon sampling, a language model answers a survey hundreds of times, each time as a different simulated person, or persona. We show that personas fail to capture how a person's answers go together, for example, whether residents who expect a flood are more likely to evacuate. Across ten surveys and six language models, regression effects estimated from personas are less accurate than simply assuming that every effect is zero. Yet when asked for the effects directly, the same models are about as accurate as a sample of 200 real respondents. Why, then, do personas perform so poorly? Personas give their demographic group's most common answer far more often than real respondents do. We prove that, given only demographics, a model maximises individual accuracy by making the same prediction for everyone with the same profile. In doing so, however, it erases the very differences that account for most of the covariance between answers in real surveys. We therefore recommend asking a model for the statistic and not for people. 

---
# Rethinking Data, Annotation, and Targets in Deep Learning for Skin Image Analysis 

**Authors**: Kumar Abhishek  

**Link**: [PDF](https://arxiv.org/pdf/2612.45735)  

**Abstract**: Deep learning for dermatological image analysis now rivals expert accuracy on standard benchmarks. That progress, however, rests on simplifying assumptions that ease benchmarking but diverge from the conditions of clinical practice. My doctoral research revisits one at each stage of the skin-lesion pipeline: that the standard training recipe suits scarce, imbalanced, and imperfectly labeled data; that a lesion has a single correct segmentation; and that the diagnosis is the only output worth predicting. On training, I introduce a Matthews correlation coefficient segmentation loss for severe class imbalance; $\zeta$-mixup, a manifold-preserving generalization of mixup; and a quality-guided semi-supervised framework that grounds pseudolabel reliability in predicted segmentation quality rather than model confidence. On annotation, I discover plausible, diverse segmentation "styles" without annotator correspondence, and show that inter-annotator agreement is associated with malignancy, is predictable from the image alone, and, used as a "soft" clinical feature, improves diagnostic accuracy. On the target, I predict clinical management directly rather than inferring it from diagnosis, and recover lesion elevation, a property clinicians assess by palpation, from 2D images. Alongside these methods I release corrected benchmarks and the largest public multi-annotator skin lesion segmentation dataset. Together, this work treats data quality, annotator disagreement, and the choice of prediction target as design decisions rather than defaults, and provides the public resources needed to study them. 

---
# Leveraging Large Multimodal Models for Road Safety Assessment: Data Mining and Risk Profiling Using Street-Level Imagery 

**Authors**: Zhi Hern Tom, Seyed Sina Mohri, Neema Nassir, Hadi Ghaderi, Shanika Karunasekera  

**Link**: [PDF](https://arxiv.org/pdf/2612.45726)  

**Abstract**: Proactive road safety management is constrained by reliance on historical crash data, which lacks the granular environmental detail needed for pre-emptive risk assessment. While street-level imagery (SVI) offers a rich and underused data source, existing supervised feature-extraction methods are resource-intensive and dependent on inflexible, purpose-built computer vision models. This research introduces a framework that leverages the zero-shot capabilities of a Large Multimodal Model (LMM) to extract semantically rich road safety indicators automatically and at scale. Applied to Sunbury, Victoria, the framework extracted fifteen road features from bi-directional SVI using a schema-driven prompt ontology. Five-run repeatability checks and agreement with one annotator on 972 selected pairs across five zero-shot LMMs, zero-shot CLIP, and supervised vision baselines quantified stability and annotator concordance. These features were integrated into Machine Learning (ML) models to evaluate severity-weighted crash cost (TWCC, XGBoost test $R^2 = 0.72$ in Sunbury and replication $R^2 = 0.70$ in Gisborne) and binary injury-crash occurrence across Sunbury, Gisborne, and three external town samples in the UK, Germany, and the US (direct-transfer retrospective ranking AUC gains of 0.094 to 0.168 over road functional type). SHAP-based explainability showed distinct predictive association profiles across road classes and overlapping intersections without claiming causal effects. The framework offers a scalable approach (list-price inference USD 0.36 to 6.72 per 1,000 image pairs, excluding image acquisition and audit) for enriching road datasets and supporting proactive safety diagnostics. 

---
# AgenticOps: Accepting the Work of Coding Agents on Evidence, Not Agreement 

**Authors**: Yongyao Duan, Xiangzhen Gan, Peng Luo, Da Lei, Zhihong Wang, Fang Chen, Ran Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.45715)  

**Abstract**: As coding agents take on entire software projects, organizations must decide when to merge their work. A mistaken decision can introduce defects into a shared codebase and turn faulty implementations into positive examples for training future agents. Prior work on AgentOps has focused on tracing agent behavior and diagnosing failures. A trace can show that every step ran as planned even when the implementation omits a requirement. Asking another agent to write tests can leave the omission undetected if both agents misread the specification in the same way. We introduce AgenticOps, an engineering practice in which acceptance depends on evidence outside the control of the agents doing the work. Teams define acceptance criteria before work begins and check the exact version proposed for merging. Our system records who owns each task, lets a successor resume from a published commit, and allows agents to report defects without granting them authority to approve changes. We compared agent-written tests with hidden tests on 21 implementations of seven projects built from scratch. Of the 14 implementations that passed every test their authors wrote, only one passed all hidden tests. In nine of 15 pairs, tests written by peer agents favored the implementation that scored lower on hidden tests. We also examined six weeks of merge records from our organization. On branches where approval was optional, 297 of 380 changes merged without approval or agent review. These findings suggest that teams should use agent-written tests to find defects and require an independent check before merging. 

---
# Who Checks the Trader? Intent, Mandate and Review for Personal AI Trading Agents 

**Authors**: Yang Lu, Rabimba Karanjai, Lei Xu, Weidong Shi  

**Link**: [PDF](https://arxiv.org/pdf/2612.45701)  

**Abstract**: Personal AI trading agents act on text, and in one reported incident a public post on X became a token transfer. In the architecture we propose and study, an owner's casual intent is drafted into a mandate the owner ratifies. An LLM proposer agent that reads the Web writes plans of trades. An auditor agent reviews each plan against the mandate. A deterministic gate admits, denies or escalates to the owner. We define how an intent becomes an enforceable mandate with decision classes, and measure, with four open-weight models and 121,280 sandbox trials (plus 21,720 trials on two commercial API models), which defects that the auditor agent misses. In the plain view, auditors catch a field that contradicts the mandate but approve the same field when it is missing, even with the rule already stated in the mandate; the commercial Sonnet, the one commercial model readable on these blocks, confirms the pattern. Three of four check cited sources only when the proposer agent makes a claim about them, and a wallet-style shortened address drops the lookalike-payee check to near zero on two. The gate check stops 39 of 41 defective plans. What remains as residue is the content, where an injected instruction is caught at most 12.5% of the time (plain view). We recommend checking fields in deterministic code, giving the auditor agent content under bounded stakes, and sending what the mandate leaves open back to the human owner to decide. 

---
# Generative AI and Customer Service Performance: Field Evidence from Automation and Augmentation at Scale 

**Authors**: Pedro C. Pimentel, Fernando S. de Paiva, Herlani A. B. Junior  

**Link**: [PDF](https://arxiv.org/pdf/2612.45694)  

**Abstract**: Generative Artificial Intelligence (GenAI) is increasingly entering customer service through two organizational configurations: automation of customer-facing interactions and augmentation of frontline employees. This paper examines both configurations in production operations at a Brazilian mobility and payments platform. Study 1 analyzes daily chatbot-containment rates before and after the introduction of GenAI in a customer-facing chatbot. Mean daily containment was higher during the GenAI period across all comparison windows, although interrupted time-series estimates varied by window. Study 2 draws on an initial panel covering 5,611 operator-month observations for 1,219 operators. Using operator and provider-by-month fixed effects, the analysis found that recorded copilot use was associated with lower rates of repeat calls for the same reason, while associations with average handling time and customer satisfaction were not statistically significant. By examining automation and augmentation within a common service system, this research highlights the importance of assessing GenAI through multiple operational outcomes. 

---
# From Goal Competence to Predictive World Models in POMDPs 

**Authors**: Keshav Goyal, Suraj Yadav  

**Link**: [PDF](https://arxiv.org/pdf/2612.45693)  

**Abstract**: What predictive information does competence across many goals reveal about a partially observed environment? We study finite communicating partially observable Markov decision processes, using only the first actions of a deterministic goal-conditioned policy. Our approach pulls back a distance on observable path distributions to the space of environments. With strictly positive emissions, this geometry characterizes exactly when two environments admit competent agents whose first actions agree on every finite observable goal. Under the same assumption, relative regret $\delta<1$ on every such goal yields next-observation estimates after any fixed history and action with asymptotic total variation error at most $\delta/(2-\delta)$. The first actions also determine the exact stationary observation--action law under independent, full-support exploration, without requiring positive emissions or resets. Conditioning this law on histories from the actual start yields predictions of future trajectories that become accurate almost surely, uniformly over policies and finite horizons, provided exploration keeps every action's probability bounded away from zero. These results extend world-model extraction beyond full observability and distinguish observable prediction from identification of hidden dynamics. 

---
# TitleBridge: Recovering Missing Documents for Two-Hop Retrieval with Title Mentions 

**Authors**: Xiao Yue  

**Link**: [PDF](https://arxiv.org/pdf/2612.45681)  

**Abstract**: A retrieved passage often names a second document that never appears in the question. In collections with canonical page titles, exact title mentions can recover that missing evidence without extra training, generative models, named entity recognizers, or graph propagation. TitleBridge scans the top three results of a hybrid retriever for complete page titles, reranks candidates using bidirectional mentions, and reserves up to two of the ten output slots for linked pages.
Across 2,363 multi-document MuSiQue questions, TitleBridge improves complete document retrieval at ten over an in-pool title reranker by 5.80 percentage points (95% group bootstrap interval [3.86, 8.07]), while complete supporting-paragraph coverage rises from 17.22% to 23.15%. Gains concentrate on the 1,199 two-hop questions, where full document coverage rises from 39.95% for the hybrid retriever to 53.21%, with little effect at three or four hops. On 492 held-out HotpotQA questions, complete document retrieval improves from 86.38% for the in-pool reranker to 92.68%. At ten results on MuSiQue, overall document coverage is comparable to lexical query expansion and a title-anchored graph walk; TitleBridge takes 2.63 ms of median post-processing versus 134.14 ms for the walk, while the walk retrieves more complete two-hop sets when only five results are returned. 

---
# When Is It Worth Recognizing an Image Again? Balanced Circular Returns for Visual Screening 

**Authors**: Vasileios Sevetlidis, Vasileios Arampatzakis, George Pavlidis  

**Link**: [PDF](https://arxiv.org/pdf/2612.45674)  

**Abstract**: A visual screen selects images for verification using a random representation of each image. Why evaluate an image again once its label is known? In a prevalence estimate, a positive that rarely triggers the screen represents many images. We estimate its weight by counting moves to the next proposal on a circle of representations. Every order gives an unbiased estimate at the same expected inference cost. We show that the order controls both estimation variance and the work left on the last unfinished image. Among single-return layouts, spacing guaranteed proposals evenly and randomly assigning neural masks minimizes worst-case variance for every number of missed masks. The same construction bounds follow-up depth. Across four image datasets we evaluate the design on measured transformer decisions. On 64-mask satellite image banks, balancing reduced variance by 29.3\% relative to shuffling. At the same mean cost of 254 additional evaluations per task, the expected maximum depth fell from 19.75 to 12.08 evaluations. These are exact design comparisons on the measured banks. The rule needs no pilot study. We report live timings separately and show how the choice changes when verification can be reassigned. 

---
# Same Weights, Different Dynamics: From an Ergodic Model with Descending Neurons to Its Spiking Realization 

**Authors**: Bogdan Udrea, Minda Myers, Tetiana Grinberg, Kevin Schmidt  

**Link**: [PDF](https://arxiv.org/pdf/2612.45668)  

**Abstract**: In the five-unit descending neuron network of Gattuso et al. for the walking fruit fly, baseline walking before the presentation of an attractive odor and local search after odor loss correspond to two values of the contralateral inhibition. Their analysis is extended from the linearization at the origin to fixed points away from it, and from infinitesimal noise to the process noise of their simulations. For their network, called the reference model, the fixed points are found, uniform ergodicity under a constant input is proved, and the rate of convergence is measured. The same analysis is applied to 20 instances of its Neural Engineering Framework (NEF) realization. Between 8 and 208 fixed points are found in each instance, against at most 9 in the reference model. The existence, local uniqueness, and stability of each are proved with interval arithmetic. At the baseline value the NEF realization spends a median 81% of the time at fixed points unique to it, mostly asymmetric, whereas the reference model has stable asymmetric fixed points only at deeper contralateral inhibition. Its coupling distance decays 27% to 37% faster than that of the reference model, to a floor set by the spike noise. The two systems have the same connection weights, yet they differ in the fixed points, the time spent at each, and the rate of convergence. For guaranteed safe artificial intelligence, these three properties are the terms of a safety specification. For whole-brain emulation, their comparison is a necessary step in verifying an emulation. 

---
# For Whom the Skill Tolls: Disability and the Unaided Baseline in Artificial Intelligence Deskilling Research 

**Authors**: Travis Gilly  

**Link**: [PDF](https://arxiv.org/pdf/2612.45664)  

**Abstract**: Experiments on artificial intelligence (AI) and skill loss often give people an AI system, take it away, and test what they can do alone. This paper asks for whom that unaided baseline does not ring true. An audit of 24 such studies, including all 15 in a recent comparison of AI and learning experiments (5,546 participants), finds that 17 recorded the gender of their participants, 18 recorded age, and one recorded disability. That study reported three disabled participants. The paper builds its argument on the audit. One unaided score cannot describe a person with a high ceiling and holes in the floor, the uneven profile common in neurodevelopmental disability, because the test finds the hole that the tool was adopted to cover. The findings have also been applied beyond the people who were studied. Results from studies that never mention disabled people are cited as cautions about students with learning disabilities, and their vocabulary has reached school systems that are restricting AI, much as the 2016 federal opioid guideline was applied to patients it was never written for. Schools have their own precedent: for generations, deaf children were kept from signing so that they would learn to speak. The harm is real, and disabled people have the most to gain from AI and the most to lose. A federal appeals court saw both in one dyslexic student: accommodations helped him learn mathematics, while in reading his software did the work for him, and he graduated unable to read. The paper therefore proposes a line between harm and access that never asks who is disabled. It asks whether anyone needs this person to do the task without the tool and, where the person is trying to learn it, whether the frustration the tool removed was productive or destructive. 

---
# More Data Will Not Tell Them Apart: Packet Ambiguity Limits IoT Device Identification 

**Authors**: Kahraman Kostas  

**Link**: [PDF](https://arxiv.org/pdf/2612.45653)  

**Abstract**: Inherent heterogeneity in hardware, software, and application requirements creates substantial data imbalance across IoT devices, posing a persistent challenge for packet-based device identification. While a common remedy is to add or balance training data, we show that packet ambiguity often matters more. A packet is ambiguous when several devices send identical feature values. In seven captures from four public sources, 10% to 54% of test packets are ambiguous, and they account for 54% to 95% of errors. Devices with more ambiguous packets tend to have lower F1 (Spearman -0.63 to -0.80). With eight to ten times more training data, accuracy on ambiguous packets is at most 0.57. Oversampling and removing ambiguous training packets reduce macro F1. 

---
# Did My Change Break the Agent? How Often Single-Run Testing Gets It Wrong 

**Authors**: Tanu Kansal  

**Link**: [PDF](https://arxiv.org/pdf/2612.45641)  

**Abstract**: Teams that build LLM agents change prompts, tools, and models constantly, and often judge a change by running a benchmark once before and once after. We measure how often that judgment is wrong. On $\tau$-bench 2.0 retail, we ran an agent, an unchanged copy of it, and 13 realistic changes 10 times each, and repeated most of the study on a second, open-weight model: 28,500 graded conversations in all. With a 2-point threshold, a single before/after comparison called 52-73% of do-nothing changes a gain or a loss. A larger threshold made fewer such errors but missed most small real gains. Comparing totals also misses regressions confined to one task type, and more runs do not help. In simulations calibrated to our runs, a test on totals caught such regressions about 5% of the time, which is its false-alarm rate. We evaluate a sequential gate that tests every task type after each run. In the larger types it caught large planted regressions 96-100% of the time, and its detection limit depends more on the number of tasks per type than on the number of runs. One of the changes helped one model and hurt the other. We release all conversations, per-task results, estimated effects, and code as a testbed for change-testing methods. 

---
# GhostRepo: Benchmarking Repository Reconstruction from Coding-Agent Sessions 

**Authors**: Yi Sun, David Budziwojski, Kevin Mo, Yangruibo Ding  

**Link**: [PDF](https://arxiv.org/pdf/2612.45632)  

**Abstract**: Cloud coding agents send directory listings, searches, and code from a private repository to an inference provider that can retain and link sessions. A repository's skeleton, its file paths and definition names, shows what a team is building. GhostRepo is a benchmark that tests how much of this skeleton a provider can reconstruct. A single session exposes files and definitions it never mentions. Linking sessions from different agents, or across a repository's issues over time, reveals more. Without an attack, a team can use one small public model to see for itself how much a session gives away and where. Across sessions, the model's estimate follows attackers' reconstruction gain. In its per-token map, names that the issue's fix never mentions carry over 90% of the disclosure from repository identifiers. 

---
# Presentation Moves the Judge, and Obscurity Is Not Novelty: Preregistered Tests of Language-Model Novelty Judges 

**Authors**: Soroush Mehri, Mehrdad Mehrbod, Mojtaba Ebadi, Maziar Gomrokchi  

**Link**: [PDF](https://arxiv.org/pdf/2612.45628)  

**Abstract**: Language models are increasingly used as judges of whether a text carries new information, or originality. We report ten preregistered experiments on such LLM-as-a-judge novelty scores, built on a bank of true, unpublished quantitative findings whose absence from the web holds by construction. When surface specificity is matched, a forced-choice judge separates generic claims from genuinely novel ones: 0.9265 [0.8897, 0.9583] on 102 pairs; 0.8785 [0.8415, 0.9138] on 143 pairs with a different judge pair, a run that missed its preregistered precision target; and 0.9271 [0.8896, 0.9604] on 60 answers from a consumer chat interface. Two failures follow. First, a precision cue moves the judge: adding an invented two-decimal value and a 95 percent confidence interval to a claim, without changing what it asserts, raises the share of the 60 chat answers that a single-claim score classifies as novel from 0.60 to 0.95 (paired change +0.3500 [0.2333, 0.4667]), and moves a pairwise score measured against generic references by +0.2063 [0.1521, 0.2667]. Second, obscurity is not novelty: a score that asks how many practitioners already know a claim ranks invented findings above real ones (AUC 0.3276 [o.2809, 0.3778], 143 items per class), although the same score separates real findings from generic text (AUC 0.8735 [O.8570, 0.8893]); the pairwise score is at chance on real vs. invented. Two models told to write authoritative expert copy answering questions they could not know were correct in 0 of 71 answers and committed to a specific value in 52, and of the propositions a model wrote from five search results, 0.5797 [0.5316, 0.6263] (240 of 414) were traced to a quoted line in those results, judged on titles and snippets only, with only 7 of 60 passages fully supported. Telling new from generic and true from invented are different tasks; these judges address only the first. Intervals are 95 percent. 

---
# When Offline Evaluation Picks the Wrong In-Context Agent 

**Authors**: Bahiskara Ananda Arryanto  

**Link**: [PDF](https://arxiv.org/pdf/2612.45616)  

**Abstract**: Agents that learn in context, including AI scientists, are often evaluated offline, where each candidate reads a fixed history collected by someone else and is scored on its next decision. Once deployed, however, it must act in closed loop and read its own trajectories. We ask when such fixed-history evaluation still picks the best deployed agent, and show that it can fail even when its rankings look highly reliable. Offline tests measure how well an agent uses given evidence, not whether it collects informative evidence or reads its own noisy histories accurately. We formalize this closed-loop gap, split it into missing evidence and misread evidence, and bound it by how far the agent's own histories diverge from the logged ones. Across four settings, offline selection can fail under identifiable conditions. In one of three BoxingGym environments (peregrines), the LLM picked by our fixed-history variant (Qwen3 32B) incurs 1.7 times the error of the online pick (Phi-4) on 300 new tasks for this pair. In a constructed Dark Room task, an offline-picked Decision-Pretrained Transformer loses 0.51 more (0-1 scale) because it rarely explores the rare-goal region (7% of rare tasks). Fine-tuned LLMs on fault localization show a 0.24 gap across all six seeds, though below the corrected significance bar. By contrast, 15 off-the-shelf open LLMs and a bandit pool show no failure (gaps at most 0.03). Replaying an adaptive online check, successive halving at 10% of full online evaluation cost, avoids the fault-localization failure and picks a near-best agent. 

---
# Can Large Language Models Directly Construct Neural Robot Policies? 

**Authors**: Qian Ye, Xinlin Wang, Jianyu Wang, Zhen Wang, Lu Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.45610)  

**Abstract**: Can pretrained large language models (LLMs) use their computational knowledge to directly construct smaller neural policies that independently perform multiple robotic manipulation tasks? We introduce LAW (LLM Authors Weights), a method for constructing neural policies through weight-space programming (WSP). Given task instructions, admissible policy inputs, and access to a development environment, an LLM designs a network architecture and sets its parameters directly or through explicit rules. The LLM iteratively refines both using closed-loop execution traces, without gradient-based policy training. Our analysis examines when a Transformer can represent this mapping and how task information requirements, the value of feedback, and the information a policy retains affect the feasibility of direct construction. We evaluate policies constructed by several LLMs on all 40 LIBERO tasks. On the official LIBERO benchmark, the best artificial neural network (ANN) and spiking neural network (SNN) policies achieve average success rates of 91.60% and 94.25%, respectively. Each policy uses a single set of frozen parameters across all tasks and requires no LLM at inference time. On LIBERO-Plus, although the best policies degrade under changed viewpoints and instructions, they tolerate new object layouts and robot initial states. Selected gradient updates and rollout-based tuning of eight control weights further raise the ANN to 96.15%, whereas training all its control weights on demonstrations lowers success. 

---
# CacheSplice: An Efficient Self-Speculative System for Long-Context Large Language Model Inference 

**Authors**: Cunyang Wei, Prajwal Singhania, Abhinav Bhatele, Yafan Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.45583)  

**Abstract**: Large language models (LLMs) are increasingly used in long-context applications, such as code understanding, document analysis, and agents. In long-context inference, the key-value (KV) cache becomes the bottleneck of both GPU memory and decoding speed. Existing optimizations for long-context inference cannot achieve low GPU memory, high speed, and high accuracy at the same time. We present CacheSplice, an efficient self-speculative inference system that tackles these challenges. We introduce an efficient KV representation that keeps a low-bit KV cache in GPU memory for drafting and offloads the residual bits to host memory. To preserve the accuracy with little data movement, we propose mixed-precision verification, which splices the residual bits back for only the important entries and uses the low-bit KV cache for the rest of the context. We further develop efficient attention kernels that compute directly on the low-bit KV cache, and adapt the configuration to the model, hardware, and workload. We evaluate CacheSplice on A100 systems, where it reduces the KV cache in GPU memory by up to 5.5x and improves the decoding throughput by up to 3.3x over vLLM, while matching the accuracy of full-precision inference. 

---
# Erosion Is Not Evidence of Inheritance: Separating Model Imitation from Refusal Behavior in LLMs 

**Authors**: Ethan TS. Liu, Naz Col, Nishit Anand  

**Link**: [PDF](https://arxiv.org/pdf/2612.45533)  

**Abstract**: Language models are commonly fine-tuned to imitate other models. We study two distinct questions about the safety consequences of this practice in two ways: behaviorally, whether imitation produces target-specific convergence in safety behavior, and representationally, whether benign activation differences between models causally contribute to refusal. In a 12-model matrix over four target-output datasets, supervised fine-tuning (SFT) and direct preference optimization (DPO) produce small average changes in harmful compliance (+0.02% after SFT and a small but nonzero +0.77% after DPO), with a wide spread across cells that self-imitation controls also show. Despite these small aggregate changes, target-relative comparisons show that SFT produces weak convergence toward the imitated model's safety behavior. With source fixed effects, the slope toward the target's harm rate is 0.13 (95% CI 0.02 to 0.62), which rules out full transfer but not transfer at the level imitation reached. This convergence is further attenuated after DPO. We then ablate benign cross-model activation contrasts at every layer across a broad model panel. Ablating a learned refusal subspace strongly increases harmful compliance (+45.63%), whereas we detect no effect specific to the cross-model contrast beyond norm-matched random directions (+1.44% vs. +0.58%, $p=0.225$). Overall, imitation does not uniformly weaken refusal: SFT produces weak target-specific convergence in safety behavior that is attenuated by DPO. 

---
# Looping in Context: Node Classification with Looped Prior-Fitted Networks 

**Authors**: Jeongwhan Choi, Jonghyeok Shin, Jongwoo Kim, Woosung Kang, Noseong Park  

**Link**: [PDF](https://arxiv.org/pdf/2612.45524)  

**Abstract**: Prior-fitted networks (PFNs) for graphs classify nodes on arbitrary graphs in a single forward pass. However, how their predictions are formed across layers remains unclear. For tabular foundation models, mechanistic studies show that depth performs iterative refinement and that a single looped transformer block can recover a full-depth model. We investigate whether this holds for graphs, where each layer also performs one hop of propagation. Six mechanistic experiments on the 12-layer NodePFN across 23 benchmarks show that depth plays two roles. The attention branch transfers the labels in the first layer and becomes redundant and self-repairing in later layers. The message-passing branch remains necessary on homophilous graphs, where the loss caused by removing one hop persists to the last layer. The depth at which predictions form increases with homophily in both NodePFN and GraphPFN, and a two-class analysis explains why no fixed depth is optimal across homophily levels. We propose Looped NodePFN, which applies a single block repeatedly and selects its depth for each graph in context from held-out labeled nodes, without gradient updates or additional parameters. With one-tenth of the parameters, it achieves a mean score of 64.0%, compared with 64.6% for the 12-layer model, although it is less accurate on heterophilous graphs, and predicts up to 5.1 times faster once its depth is selected. Thus, a single block suffices for NodePFN, provided that its iterations and message-passing steps are chosen per graph. 

---
# Connecting Sight and Sound: Benchmarking Audio-Visual Scene Graph Generation 

**Authors**: Yuanqing Wang, Shijian Deng, Baris Coskunuzer, Yapeng Tian  

**Link**: [PDF](https://arxiv.org/pdf/2612.45514)  

**Abstract**: Videos contain not only entities and audible events, but also relationships that give them meaning. A summary may identify a musician, a guitar, and applause without saying whether the guitar is audible or the audience is responding to the performance. We introduce the Audio-Visual Scene Graph (AVSG) benchmark, which asks omni-modal models to summarize a clip as an audio-visual scene graph, with visible entities and sounds as nodes and visual-visual, visual-audio, and audio-audio relations as typed edges. Such graphs can be compared, queried, and scored directly, with potential applications in relational retrieval and structured summarization. AVSG contains 1,024 clips from 455 source videos with human-corrected graphs, assesses reference quality through a blinded edge audit, and scores predictions deterministically without an LLM judge. Across twelve model configurations, relation scores consistently trail node recognition, and rankings shift across relation families. Removing audio drops Gemini-3.1-Pro's audio-audio $F_1$ from 0.762 to 0.459, while LoRA fine-tuning raises Qwen2.5-Omni's overall $F_1$ from 0.406 to 0.638 on held-out clips. Whether fine-tuning increases the performance gain from audio for audio-audio relations remains inconclusive. AVSG makes audio-visual relational understanding a measurable target, separating what models recognize from how they connect sight and sound. We release the annotations, saved predictions, and evaluation code on GitHub. 

---
# Machine Learning-Based Radon Monitoring System 

**Authors**: Diego Valcarce, Alberto Alvarellos, Juan Ramón Rabuñal, Julián Dorado, Marcos Gestal  

**Link**: [PDF](https://arxiv.org/pdf/2612.45478)  

**Abstract**: Radon (Rn) is a biological threat to cells due to its radioactivity. It is capable of penetrating the human body and damaging cellular DNA, causing mutations and interfering with cellular dy-namics. Human exposure to high concentrations of Rn should, therefore, be minimized. The con-centration of radon in a room depends on numerous factors, such as room temperature, humidity level, existence of air currents, natural grounds of the buildings, building structure, etc. It is not always possible to change these factors. In this paper we propose a corrective measure for reducing indoor radon concentrations by introducing clean air into the room through forced ventilation. This cannot be maintained continuously because it generates excessive noise (and costs). Therefore, a system for predicting radon concentrations based on Machine Learning has been developed. Its output activates the fan control system when certain thresholds are reached. 

---
# Zeta: One Log, Many Consumers -- A Database Family Built for AI Agents 

**Authors**: Gene Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.45476)  

**Abstract**: AI agents are becoming a new kind of database user. They build and operate enterprise applications whose business data is as large as any, and they keep state of their own: they explore and back out, keep append-only records of what they did, run everywhere from a browser tab to a cloud fleet, and know the database interfaces in their training data. Zeta is a family of databases, written from scratch in Rust, built on one decision: transaction state lives in the log and in memory, never in the stored data, and the stores that serve reads, from the row store and its indexes to a columnar store for analytics, a change stream and branches of the whole database, are consumers of that log. This report describes the architecture that follows from the decision and how it serves two goals. For agents, versioned data gives branches that copy no data, a view of the past for as long as it is kept, and undo at the grain of a statement, a savepoint or a branch, behind PostgreSQL and MySQL interfaces, with agent memory (Zengram) and an agent-facing query language (Pipette) in layers above an engine that stays compatible. For scale, a commit on one shard is one append, no reader looks up another transaction's status on another node, nothing is left to clean up after commit, and isolating analytics from transactions becomes a choice of where a log consumer runs. We ground the agent requirements in a survey of production agent systems, compare where transaction state lives in Zeta and in Spanner, CockroachDB, YugabyteDB and TiDB, and say what the TLA+ models of its commit protocol have found. Each part is marked as built, designed or planned: this is a report on work in progress, and performance is left for later ones. 

---
# YiMu: Direct Your Avatar in Real Time with Versatile Control 

**Authors**: Yanghao Wang, Hongrui Wang, Dong Liang, Yiling Kuang, Bowen Dong, Rongjin Guo, Leung Ka Chun, Yunqiao Yang, Jiale Yuan, Huankang Guan, Yuyang He, Xinyu Fu, Yang Bo, Tianyu Huang, Kien T. Pham, Chenyang Lei, Suiyun Zhang, Yuhao Liu, Rui Liu, Long Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.45409)  

**Abstract**: Interactive video generation requires models to respond to a sequence of control signals while maintaining temporal coherence. Recent advances in multimodal conditioning and real-time generation have enabled applications ranging from digital human assistants to interactive video editing and film production. We introduce YiMu, a family of models for interactive video generation. The first model in the series, YiMu v1, focuses on real-time audiovisual avatar generation. Given a reference image, a voice reference, and a stream of text instructions, YiMu v1 jointly generates synchronized speech and video. Users can select the avatar's timbre, direct its speech and body movements, specify how it interacts with objects, and edit the scene during generation. We adapt the bidirectional MiniMax-H3 backbone to causal autoregressive generation through two stages of teacher forcing, first on general videos and then on avatar videos with time-aligned annotations for speech, actions, and edits. We use causal ODE distillation for few-step generation and apply windowed distribution matching distillation over long rollouts to reduce error accumulation and narrow the gap between training and inference. Experiments on minute-long interactive scenarios demonstrate competitive visual quality, audiovisual synchronization, and instruction following. With parallel execution and low-precision inference, YiMu v1 streams 768p video at 24 fps with a TTFT of 900 ms. We plan to extend the YiMu family to camera- and action-controlled streaming video generation models. 

---
# Beyond Warm Starts: When Does Better Discovery Translate into Better Self-Improvement? 

**Authors**: Hang Diao, Fan Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.45398)  

**Abstract**: Evaluating self-improving agents by best-so-far candidates hides whether finite feedback can deploy discoveries or select useful parents. Under exact expressivity parity ($\mathcal{F}_{\mathcal{L}}=\mathcal{F}_0$) across ten multifidelity physics tasks, frozen-weight models (qwen4-max, deepseek-v4-pro) beat a strong classical rule (ARD-Var) in 21/32 two-round pools yet deployed gains in only 14/32 (Qwen, $-.00720$) and 11/32 (DeepSeek, $-.00760$) disjoint-start blocks. Invoking recursive macros in 87.7%-92.0% of later source proposals gave no consistent transfer edge over pooled distillation or no library ($L_0$), including in a $2\times 2$ cross-model PDE study, and 192 randomized parent-edit pairs under shared history showed no discovery gain from editing the feedback winner ($-.00081$, $p=.457$). Over four online PDE/ODE rounds (20 fresh blocks), crossover plus a $60\times 4$ check cut downside by 98% versus greedy search ($p_{\mathrm{Holm}}=.0146$, harm $35\%\to 2.5\%$) without raising mean gain ($-.0176$, $p=.178$), rejecting 17/24 gains alongside 12/13 losses. In a preregistered 64-block online packing and scheduling confirmation where six-instance screens track initial baseline loss (1,152 calls, 97.5% valid slots, 63/64 active blocks), a frozen three-action selective gate beats rate-matched random acceptance by $+.609$ pp ($p=3\times 10^{-5}<\alpha=.025$), cuts raw downside mass by 77% ($p_{\mathrm{Holm}}=4\times 10^{-5}$) while keeping 90% of raw gain, and beats uniform review by $+.331$ pp ($p_{\mathrm{Holm}}=.0314$) with 68.6% fewer reviews. 

---
# Sign Language Recognition using Bidirectional Reservoir Computing 

**Authors**: Nitin Kumar Singh, Arie Rachmad Syulistyo, Yuichiro Tanaka, Hakaru Tamukoh  

**Link**: [PDF](https://arxiv.org/pdf/2512.00777)  

**Abstract**: Sign language recognition (SLR) facilitates communication between deaf and hearing individuals. Deep learning is widely used to develop SLR-based systems; however, it is computationally intensive and requires substantial computational resources, making it unsuitable for resource-constrained devices. To address this, we propose an efficient sign language recognition system using MediaPipe and an echo state network (ESN)-based bidirectional reservoir computing (BRC) architecture. MediaPipe extracts hand joint coordinates, which serve as inputs to the ESN-based BRC architecture. The BRC processes these features in both forward and backward directions, efficiently capturing temporal dependencies. The resulting states of BRC are concatenated to form a robust representation for classification. We evaluated our method on the Word-Level American Sign Language (WLASL) video dataset, achieving a competitive accuracy of 57.71% and a significantly lower training time of only 9 seconds, in contrast to the 55 minutes and $38$ seconds required by the deep learning-based Bi-GRU approach. Consequently, the BRC-based SLR system is well-suited for edge devices. 

---
