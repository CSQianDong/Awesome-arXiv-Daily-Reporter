# $R^3$ = RSI Freedom? One Model, Three Roles, and the Ability to Improve the Improver 

**Authors**: Shenxi Wu, Zihe Ji, Xuansheng Wu, Guanting Dong, Yaojie Lu, Tao Gui, Dahua Lin, Qi Zhang, Yugang Jiang, Bowen Zhou, Zhecan Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.35479)  

**Abstract**: The Darwin Gödel Machine lets agents rewrite their own code. HyperAgents lets them rewrite how they improve themselves. Weight-space programming lets language models rewrite neural network weights. Can a model rewrite its own weights to become better at rewriting weights? We introduce $R^3$, a framework for recursive self-improvement (RSI) in which one model plays three nested roles -- it solves a task, improves the solver, and improves the improver. $R^3$ turns weight-space programming on itself, making the ability to improve models an explicit target of evolution. The editor that best repairs the solver rewrites its own weights to produce the next generation. We instantiate all three roles with Qwen3.8-27B. Over three generations, mean repair scores on MATH-Hard and BBH rise by 56.8% on the selection panel and by 8.3% with fresh sampling seeds, while the editor's own thinking-mode accuracy changes by at most 0.5 percentage points. An editor evolved solely on small control networks transfers to an unseen control environment and, more surprisingly, to mathematics. Its edit raises a 9B solver's accuracy on 490 held-out math problems by 2.24 percentage points, compared with 0.82 for a math specialist that scores higher when solving them directly. Given identical 27B weights to edit, a math-evolved model also produces a better editor than its ancestor does in a one-step test on the math development panel. These results point toward RSI freedom -- the possibility of turning any reliably scored task into an environment for recursive self-improvement. The task defines what counts as progress. The model evolves the ability to keep making it. 

---
# Core Literacies in the AI Age: A Curriculum Framework for Ages 6-13 

**Authors**: Jinsong Chen, Yifan Deng, Xingyu Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.35455)  

**Abstract**: A learning goal states what pupils should know and be able to do, on the assumption that the work is the pupil's own. Generative artificial intelligence (AI) weakens this assumption, because a summary, explanation, calculation, or draft can now be supplied for almost any school task. This article argues that a learning goal should therefore state the intellectual work that pupils must undertake themselves, the knowledge and evidence on which that work depends, and the support available to them. Developing the capacity for justified judgment is a central aim across the curriculum, grounded in understanding and exercised in reasoning and in constructing and refining a response. A conceptual curriculum framework for ages 6-13 is proposed, informed by a purposive synthesis of developmental and classroom studies. It comprises five core literacies (i.e., language and communication, quantitative and data reasoning, scientific inquiry and explanation, information and technology use, and social, ethical, and civic judgment), three cognitive processes, and four age bands. A literacy is defined by a recurring question and its own standard of evidence, which places the framework between generic competences and disciplinary knowledge. Support is distinguished by whether it gives access to a task, supplies an input or cue, or supplies the intellectual work itself, and 92 learning goals are proposed. The studies give direct age-specific evidence mainly for information use and quantitative reasoning, whereas the timing of independent mastery, the separability of the literacies, and transfer across settings remain open. 

---
# You Only Dream Once: Checking Where Imagination Errors Differ in World-Model Planning 

**Authors**: Bo Yan, Qi Zhang, Ziwen Kan, Zhen Tan, Tianlong Chen, Song Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.35444)  

**Abstract**: Planning with a learned world model has become a common way for robots to act: the planner imagines the outcomes of many candidate plans and executes the one with the best imagined score, called the leader. However, imagination is imperfect, and near contact a small imagination error can make the leader fail when executed. A slower but more accurate checker, such as a simulator, a digital twin or a larger world model, can expose such failures, yet its cost allows only a few checks per decision. The planner must therefore decide which candidates to check before knowing which of them can improve on the leader. Existing allocation rules check the candidates that the world model ranks highest, re-imagine them, or rerank them using the world model's own outputs. All of these share the world model's error, and a check can change the decision only where the checked candidate errs differently from the leader. To address this gap, we introduce YODO (You Only Dream Once), a training-free check-allocation algorithm that imagines every candidate once, checks the leader, and gives the remaining checks to candidates from other sources, such as scripts, policies or other planners, whose proposals are produced without the world model's ranking. When these sources compete for checks, YODO orders them by how weakly their errors correlate with the leader's on a few development episodes. Even a script that holds the arm still, which never succeeds on its own, becomes useful: at the steps where holding still beats the leader, the planner executes it instead. Across ten settings and five world models, YODO outperforms random checking, published check-allocation rules and a learned reranker at equal checks, raising average success by 22.7 points over planning without checks. On recorded real-world navigation, its routes also stay closer to the driven routes than those of the official planner. 

---
# Ordinal Axes in the Geometry of Ordered Categorical Knowledge in LLMs 

**Authors**: Marco F. da Silva, Alberto Aleta, Yamir Moreno  

**Link**: [PDF](https://arxiv.org/pdf/2612.35440)  

**Abstract**: Nothing in the word viscount says that it outranks baron, yet language models answer most questions about such ordered categories correctly, even though their order is a convention that cannot be read off the words. Current accounts of concept geometry describe continuous, cyclic and unordered categorical concepts, but not how such orders are represented. We find that ordered categories are organised along an ordinal axis in the residual stream. The axis can be recovered from the activations of the two endpoint categories alone, and it places the held-out intermediate categories in their correct order across several language models and many domains, from ranks and titles to physical scales. We then show that a model uses this axis when it compares two categories. Exchanging their coordinates along this single direction, and nothing else, flips about a third of the decisions it gets right, whereas random directions of the same size flip far fewer. Finally, we show why a trained causal direction outperforms the ordinal axis. A one-dimensional direction trained to flip the comparison has an in-span component aligned with the ordinal axis and an out-of-span component aligned with the answer-logit gradient. Adding this gradient to the ordinal axis recovers much of the trained direction's effect. These results identify a geometric representation of ordered categorical knowledge, read and used by the model, and add ordered categories to the account of concept geometry. 

---
# BeyondDRC: Stress-Testing LLM Agents Against Human Experts in Analog IC Layout 

**Authors**: Xintian Li, Zhishuai Zhang, Lu Jie  

**Link**: [PDF](https://arxiv.org/pdf/2612.35410)  

**Abstract**: Passing basic verification covering DRC, LVS, parasitic extraction, and post-layout SPICE simulation is the standard success criterion for LLM-generated analog IC layouts. Yet "verified" agent layouts can still fail or degrade severely under layout-dependent and reliability effects. Existing benchmarks miss this gap: they lack open same-verifier human references and grade visible specs, area, or geometric heuristics rather than stress-induced circuit degradation. We introduce BeyondDRC, an open benchmark of 30 SkyWater SKY130A analog circuits anchored by 248 hours of full-custom human-expert reference layouts. BeyondDRC scores verified layouts with Stress-Win%, a strict Pareto win rate built on five representative, deterministic first-order physical stress tests: via redundancy, electromigration, resistive substrate coupling, process gradient, and well proximity effect. Across 270 runs of nine LLM agents, frontier models pass basic verification on 86.7%--100% of circuits, whereas all six non-frontier models fail every large circuit (>60 devices). Under held-out stress evaluation, however, 94.5% of passing agent layouts fall behind human experts on at least one stress test. Omission of via redundancy is near-universal, and even beyond vias, 45.9% still trail on at least one of the other four physical stress tests. Overall, human experts lead the strongest agent by a significant 15.0 percentage points on Stress-Win%. Finally, we evaluate test-time interventions to close this gap. Visual feedback alone fails to reduce stress-test losses, while in-loop stress diagnostics face high solver runtimes and tend toward reactive local patches. By contrast, concise layout guidelines sharply cut these losses at zero stress-solver cost. 

---
# Agentic AI in System Identification: An Extensive Benchmark Study 

**Authors**: Matteo Rufolo, Dario Piga, Marco Forgione  

**Link**: [PDF](https://arxiv.org/pdf/2612.35346)  

**Abstract**: Agents based on large language models are increasingly used to automate scientific workflows, from literature review to experimentation and data analysis. In system identification, the recently developed Autonomous System Identification Agent (ASIA) has shown promise in automating the design and training of dynamical models. This paper assesses the versatility of ASIA across ten benchmark problems from the Nonlinear Benchmark repository using a fixed search protocol and computational budget. For each benchmark, ASIA adapts its search strategy, proposing architectures and training procedures that range from physics-informed and grey-box models to black-box neural networks. The resulting models achieve performance competitive with the state of the art on nearly all benchmarks, demonstrating ASIA's ability to address heterogeneous nonlinear system identification problems. 

---
# ADP: Activation-Driven Neuron Pruning 

**Authors**: Dario Lazzaro, Antonio Emanuele Cinà, Maura Pintor, Ambra Demontis, Battista Biggio, Fabio Roli, Marcello Pelillo, Luca Oneto  

**Link**: [PDF](https://arxiv.org/pdf/2612.35343)  

**Abstract**: Pruning enables the deployment of deep neural networks on resource-constrained hardware by substantially reducing model size and inference latency. Among existing approaches, sparsity-based pruning shows promise for removing neurons that contribute minimally, but insufficient control can lead to significant performance degradation. To address this limitation, we introduce ADP, an \texttt{A}ctivation-\texttt{D}riven Neuron \texttt{P}runing approach that controls hidden-layer activation patterns to enable reliable neuron removal while maintaining stable performance. ADP operates directly on neuron activations rather than on weight statistics, shaping inactivity patterns through activation-aware fine-tuning. Building on ideas from energy-aware training and activation-manipulation techniques, ADP leverages a differentiable regularization mechanism that can both suppress unnecessary activations and re-stimulate remaining neurons. As a result, ADP induces structured sparsity that can be effectively exploited for pruning, while preserving the expressive capacity of the pruned network. Empirical evaluations on ResNet18 and VGG16 across three datasets show that ADP achieves competitive pruning performance with strong accuracy-compression trade-offs, often matching or surpassing baseline methods in FLOPs reduction or accuracy retention. 

---
# From AI/machine learning to governed action: a datadriven microservice-based architecture for cognitive agentic digital twins 

**Authors**: Eric Guiffo Kaigom  

**Link**: [PDF](https://arxiv.org/pdf/2612.35342)  

**Abstract**: Digital twins (DTs) are increasingly extended with Artificial Intelligence/Machine Learning (AI/ML). A core objective being pursued using these smart DTs is to enable prediction, adaptation, and decision making in societal, industrial, and environmental applications. However, intelligence is still commonly implemented as an added model function instead of an architectural property. As a consequence, the transition from smart capabilities, such as learning and reasoning, to governable action remains insufficiently explored. This paper introduces the Cognitive Agentic Digital Twin (caDT) as an actionable and governed extension of smart DTs. AI/ML capabilities are translated into a six-layer architecture, reusable structures for DT design, and runtime engines based on microservices. Within the proposed architectural framework, in which design patterns are leveraged to organize and deploy AI/ML capabilities in a governed manner, operational grounding, contextual interpretation, and decision composition are kept distinct but connected. Explicit evidence and decision flows are enabled to this end. Action release is qualified through compliance factors: evidence validity, confidence, operational feasibility, and execution permission. The integrated workflow is demonstrated through an application-driven robotic inspection. An assurance-driven ablation across 25 evaluations of candidate actions is conducted. A reduction in the rate of releases of inadmissible actions from 100% to 22.22% is observed. Actionability is reframed by the caDT as a capacity for governed autonomy. An architectural basis is provided for enabling collective intelligence across socio-technical ecosystems. 

---
# Verification Loops in Agentic Workflows: When They Help, When They Hurt, and Where to Place Them 

**Authors**: Nhan Pham, Harikrishna Sivvala, Manisha Verma, Biswa Sengupta  

**Link**: [PDF](https://arxiv.org/pdf/2612.35337)  

**Abstract**: Verifier-gated loops can repair errors or damage correct work in agentic workflows. We establish conditions under which locally non-harmful loops jointly preserve final accuracy relative to one-pass execution, under binary correctness and stated dependence assumptions. In chains with fixed conditional mechanisms and input-independent loop rates, isolated local non-harm checks suffice when downstream steps are at least as accurate on correct inputs as on wrong ones. For general directed acyclic graphs (DAGs), our guarantee requires non-harm for every parent-correctness configuration. Counterexamples show how local improvements can be reversed downstream and why pooled checks across task types can fail. We analyze fixed-round loops and stopping at first acceptance, and derive criteria for loop placement, verifier quality, and certification from finite data. Lean~4 with Mathlib checks central results under these assumptions; written extensions are identified separately. Exploratory experiments on Grade School Math 8K (GSM8K) found equal observed accuracy across four policies and the lowest realized cost for one-pass generation. A controlled tool-call study compares checking and repair policies across several settings with injected errors. 

---
# When Does the Prediction Goal Change the Next Intervention? 

**Authors**: Patrick Cooper, Alvaro Velasquez  

**Link**: [PDF](https://arxiv.org/pdf/2612.35324)  

**Abstract**: When does an experimenter need to clarify which outputs matter? For Gaussian responses on a known causal graph, we give a finite test for whether one intervention maximizes predictive information across a range of priorities and scales. A setting can win at both ends of a scale interval and lose in between. For one output, we prove a sharp bound on how often two settings can exchange rank. At equal priorities, our test confirmed stability on 52 of 64 simulated menus, compared with 33 for a simple margin test. Changing priorities alone could reverse 45 choices. Across 192 systems, the planner met our improvement criterion in seven of 16 comparisons with other objectives. On 32 other systems, a frozen language model read 56 of 64 synthetic work orders correctly. Relative to equal priorities, geometric mean normalized prediction error on the 24 requested outputs fell by 48% with the model and by 59% with the goal supplied directly. Both approaches increased error averaged over all 48 outputs. The model's advantage over a tailored phrase rule was uncertain (error ratio 0.702, 95% interval 0.490 to 1.005). 

---
# Fusion.BiTab: Scalable Integration of Bi-dimensional Tables 

**Authors**: Gyanendra Shrestha, Sai Ganesh Akula, Todor Ivanov, Anna Pyayt, Michael Gubanov  

**Link**: [PDF](https://arxiv.org/pdf/2612.35320)  

**Abstract**: Data Fusion, a fundamental challenge in Data Management, aims to reconcile heterogeneous information representations across data sources to enable unified access to both schema-level and instance-level data. Traditional approaches are typically tailored to specific domains, supervised, and limited in scalability. In contrast, LLMs provide a domain-independent, unsupervised alternative, however, being much less accurate on complex (semi-)structured data compared to text. Here, we introduce this http URL, a novel, scalable, domain-independent LLM-based Data Fusion system for both relational and Bi-dimensional tables. By combining novel Fusion Operators with an AI-driven multi-objective (accuracy, cost, or latency) Fusion Optimizer, the system mitigates LLM-induced hallucinations and achieves high accuracy even on large Bi-dimensional tables leveraging a novel partitioning this http URL evaluate this http URL on seven large-scale datasets, demonstrating up to a 55.24% improvement in F1 over vanilla LLMs on key downstream tasks, including Instance-level Merge, and up to a 41.9% improvement in schema matching F1 over state-of-the-art (SOTA) systems. 

---
# Classifying Dark Ships in Sentinel-1 Imagery: How Much Does the Image Add Beyond Length, and Does It Hold in New Waters? 

**Authors**: Mousa Shaya  

**Link**: [PDF](https://arxiv.org/pdf/2612.35309)  

**Abstract**: Ships that switch off their AIS transponder ("dark" ships) can only be typed from the image. We ask how much a Sentinel-1 image adds to the one cue that can be measured from it with no AIS at all: ship length. We use 197,701 AIS-matched chips of 16,098 vessels from ten US regions in 2024-2025, plus 2,995 vessels in Danish waters, and test Cargo vs. Tanker. We split by vessel and hold out whole regions. Four results stand out. First, at 10 m pixel spacing most berthed ships cannot be found in the image (22% are found within 50 m of land, 86% beyond 300 m), so we evaluate open water only. Second, exact AIS length is a strong baseline partly because ships are built in series: 98.8% of vessels share their exact length with another vessel, so a length model works partly as a design lookup. Third, when length is known only to about 10 m, as it would be for a dark ship, adding a CNN raises AUC from 81.3 to 92.4 within the training regions and from 76.5 to 85.0 on an untouched New York test. Fourth, this gain is fragile. In the untouched Chesapeake region, where most cargo ships were large vessels at anchor (likely bulk carriers), the image model fell to 65.8 AUC and adding it made the length model worse (-6.3). A post-hoc check suggests the model had learned that stopped ships are usually tankers, which holds in the training regions (54% of stopped ships) but not in the test regions (14%). On higher-resolution Umbra and Capella images the image matches length within one sensor and falls below it across sensors. We recommend held-out regions, per-region reporting and length baselines for any ship-typing claim. Code and data are public. 

---
# Do World Models Simulate Time Internally? 

**Authors**: Mark Obozov  

**Link**: [PDF](https://arxiv.org/pdf/2612.35304)  

**Abstract**: A world model can predict the outcome of an entire plan in one call. Does it simulate the plan step by step? In transformers trained to predict the final orientation of a rotating object, we find evidence for temporal order but can rule out a simple form of simulation. If each layer passed on just the orientation at a particular step, two routes through that orientation at that step would be interchangeable. We test this by copying the activation at that layer from one run into another. Early layers best predict the effects of early changes of plan, and later layers work better for later changes. Yet two routes that agree at the start, at the best matching step and at the end can still give different predictions after the exchange. Even choosing the step separately for each plan and layer leaves about a third of the sensitivity to changes of route unexplained when the destination is fixed. 

---
# CloudOpsBench: Evaluating AI Agents on Real-World Cloud Operations Tasks 

**Authors**: Quinn Burke, Antonio Mejia, Ang Chen, Deepak Bhaskaran, Yinfang Chen, Joey Dodds, Hui Guan, Xiaowei Li, Amber Liu, Xiang Liu, Jingjia Peng, Jayanth Srinivasa, Luyi Xing, Tianyin Xu, Daniel Yue Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.35297)  

**Abstract**: AI agents excel at programming tasks, but whether they can perform DevOps engineering, a coding-adjacent task, remains unclear. We present CloudOpsBench, a benchmark of 45 cloud operations tasks ranging from decommissioning projects, securing access, migrating services, configuring resources and monitoring, to repairing failures. Each attempt runs against a high-fidelity AWS emulator and is programmatically graded on the final state of the environment, action safety, and cost. Our findings show that even the best agents are not yet capable DevOps engineers. Across ten models and six agent harnesses, the best configuration passes 61% of its attempts, most pass fewer than half, and 18% of the attempts that pass take an unsafe action. Of the failed attempts, at most 1.8% arose from missing knowledge of a service, while 84% surveyed only part of the environment and 95% claimed the task was complete, yet only 9% ran a final check that could have revealed the failure. Thus, the gap lies not in what agents know about the cloud, but in how they discover the environment and verify their work. We discuss the implications of this benchmark and release it in open source. 

---
# Many Model Thinkers: Evaluating LLM Decision-Making using Multiple Points of View 

**Authors**: Alexander Kvalvaag, Viacheslav Nikolaichuk, Petra Galuščáková  

**Link**: [PDF](https://arxiv.org/pdf/2612.35294)  

**Abstract**: Complex decision-making requires weighing trade-offs from multiple perspectives. While recent Large Language Models (LLMs) have shown impressive reasoning capabilities, it remains unclear whether they can apply structured cognitive frameworks - Mental Models~(MMs) - to guide their decisions, and whether combining multiple MMs improves their outputs. We construct a novel dataset of 40 decision-making scenarios and evaluate ten LLMs with zero, one, or two MMs supplied in the prompt. Crucially, in a human evaluation of four LLMs on 20 challenging questions, prompting with two MMs yields higher scores than one or none for every LLM, and outperforms a generic ``think hard'' baseline. Although the differences are small and not tested for significance, this suggests that LLMs can combine multiple points of view, and that doing so can improve their decisions. 

---
# LoopSync: Kinematics-Aligned Retrieval and Zero-Leakage KV Attention for Persistent Video World Models 

**Authors**: Shengxi Zhang, Yanpeng Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.35269)  

**Abstract**: Interactive video world models generate long 3D scenes chunk by chunk from camera or keyboard inputs. However, when the camera turns away and returns, frozen models often forget the scene or snap abruptly between incompatible views. Frame-level diagnosis traces this failure to two coupled causes. Across 5B-14B models, symmetric return turns overshoot by 1.39x to 4.9x, while stale recent keys and high-frequency temporal phase decay crowd out older frames inside attention. Existing pose-indexed memory systems assume accurate camera execution, so forcing recall over camera drift leaks weight into self-attention and triggers single-frame pop-ins at causal-VAE chunk boundaries. We present LoopSync, a training-free, zero-extra-model method that calibrates return motion online from clean VAE latents, rotates high-frequency temporal phase, transfers stale weight without disturbing self-attention, blends newly uncovered edges, and executes via 3-block FlashAttention (Turbo-LSE, saving 9.42 GiB VRAM at 14B). On our primary testbeds, LoopSync raises 5B LOCI WBench-Long revisit success from 49.4% to 58.5% with zero pair-pass losses (47/50 wins on MIND-50). On 14B WorldKV (n=12), it cuts closure drift 5.4x while improving chunk-entry smoothness below unmodified inference (10/12 passing strict continuity checks). Cross-model migrations to Matrix-Game, Orbia, and SANA-WM confirm this two-loop boundary (open-loop injection hurts drifted 5B Matrix-Game-3.0) and isolate mid-return stalls, unmasked seam jumps, and 3D-parallax hard-cuts under active repair. 

---
# Evaluating Direct and Latent Fallback Predictors in Budget-Constrained, Anticipatory Tool-Based Simulation Question Answering 

**Authors**: Yuxin Zi, Ashraf Abdul-Muumin, Kaushik Roy  

**Link**: [PDF](https://arxiv.org/pdf/2612.35256)  

**Abstract**: Simulation question answering (QA) tests how accurately a method predicts future states, object interactions, and counterfactual outcomes. Specialized tools compute exact target dynamics. Yet allowing a QA-agent to pick tools after seeing the question rewards task-specific matching rather than genuine understanding of the environment. We test world-model understanding through anticipatory, budget-constrained tool acquisition. The agent must select up to $K$ tools from the catalog using only the observed scenario before seeing the question. Because this anticipatory choice can still miss dynamics needed for the unseen question, we evaluate learned fallback predictors that supply the missing predictions. We compare direct predictors, which estimate the target output in observation space, against latent predictors, which model intermediate latent states, across four simulation domains -- Plancraft, ScienceWorld, CLEVRER, and SimPhysQA. Across 100,296 predictor calls over 990 questions, neither class leads in every environment. On Plancraft, gradient boosting improves a latent joint-embedding model by 2.75 percentage points, but hurts a direct neural network by 4.04 points. In a separate study of 1,104 futures with a shared linear decoder, the joint-embedding model beats a principal-component model by 15.25 points on individual tethered-load questions, yet answers all four questions about the same future correctly in only 2 of 200 cases. Finally, direct LLM-based tool acquisition beats frequency-based acquisition across all 17 answerers when each call counts equally, but reverses for 11 of 17 when each environment counts equally. Predictor rankings shift with architecture, decoder, acquisition policy, and whether evaluations weight calls or environments equally. 

---
# From Imagining Questions to Imagining Tools: Building Executable World Models for Simulation Question Answering 

**Authors**: Ashraf Abdul-Muumin, Yuxin Zi, Kaushik Roy  

**Link**: [PDF](https://arxiv.org/pdf/2612.35255)  

**Abstract**: Simulation question answering (QA) tests which properties of a simulated outcome an agent can predict from partial observations. Which computations should an agent prepare if it can acquire only a few tools before it sees the question? We study question imagination to anticipate demand for tools and tool imagination to extend what the agent can compute. The agent links each proposed tool to an imagined question, implements it as a program, and tests its predictions. Across 990 questions in four environments, selecting the tools most often required in development yields the highest QA accuracy in all twelve model--environment comparisons with fallback available. Of 3,158 proposed tools, 30 pass validation. Among 3,128 rejections, 1,730 final programs run without reported errors yet answer no validation questions. None of the 1,166 proposals initially rejected for insufficient coverage gains admission after revision. Generated tools directly supply four correct answers across two distinct questions. In all four cases, the agent restricted to existing tools also answers correctly with fallback prediction and abstains without it. Thus, final QA accuracy alone can conceal whether an agent constructed and used a predictive rule. 

---
# EVERA: Data-Free Self-Evolution of Unified Multimodal Models through Verifiable Experience 

**Authors**: Junming Liu, Wentao Wang, Tianyi Tan, Binghang Lu, Yirong Chen, Changhong Mou, Ding Wang, Guang Lin  

**Link**: [PDF](https://arxiv.org/pdf/2612.35248)  

**Abstract**: Unified multimodal models can learn from tasks, images, and solutions they generate themselves. Many self-evolution methods select these examples using uncertainty or response agreement. A central question is whether training on the selected examples improves performance on independent problems. We introduce EVERA, a data-free self-evolution framework driven by externally verified experience. Starting from a single frozen backbone, EVERA coordinates four roles across three adapters -- a Proposer, a visual Generator, a generative Solver, and a JEV Decision Solver that ranks a finite set of candidate actions in a single forward pass. These roles are optimized jointly and co-evolve through external verification: the Proposer and Generator receive a reward that includes one-step reference risk reduction weighted by proposal novelty, the generative Solver learns from verified outcomes, and a validation gate checks each proposed joint update. After initial alignment, this process builds a self-improving multimodal curriculum from generated tasks and verified outcomes. Across three backbones, EVERA improves multimodal reasoning, code generation, and GUI grounding. On MathVista-mini, LLaDA2.0-Uni gains 8.60 points over Base and leads the strongest matched baseline by 7.60 points. HumanEval gains reach 4.88 points, and GenEval scores rise on all three backbones. 

---
# NetPilot: A Tool-Augmented LLM Agent for Gate-Level Netlist Analysis and Transformation 

**Authors**: Yonghao Wang, Zebang Zhou, Yutao Wang, Chengxi Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.35246)  

**Abstract**: Large language models (LLMs) have demonstrated considerable potential in automating complex engineering tasks through natural language interaction and tool-assisted reasoning. However, applying LLM-based agents to electronic design automation (EDA) remains challenging due to the structural complexity of gate-level netlists, the need for precise circuit manipulation, and the dependencies among multi-step instructions. In this work, we present a tool-augmented LLM agent for netlist question answering (QA), analysis, and transformation. The proposed framework integrates intent-aware tool routing, adaptive task planning, and structured evidence management to translate natural language instructions into executable EDA operations. By combining the reasoning capabilities of LLMs with deterministic circuit analysis and synthesis tools, our framework supports structural queries, formal verification, and logic optimization while maintaining design consistency across interactions. Experimental results on 67 test cases comprising 458 natural language instructions demonstrate that our agent achieves prompt-level success rates of 82.97\% and 93.67\% using GPT-4o-mini and Claude Haiku 4.5, respectively, highlighting the potential of tool-augmented LLM agents for automated netlist analysis and manipulation. 

---
# Monitoring Reward Hacking in Preference Training and Coding RL 

**Authors**: Eric Ye, Tom Yan, Yining Zhao, Natasha Jaques  

**Link**: [PDF](https://arxiv.org/pdf/2612.35224)  

**Abstract**: We study whether language-model monitors can distinguish policies trained with misaligned rewards from controls in two settings. In preference training, we reward longer answers, positive sentiment, or agreement with incorrect user corrections. A generic judge often flags both bonus-trained and base-model responses, and larger batches and emitted reasoning yield inconsistent gains. Base-model references help rank the length- and sentiment-trained policies, and behavior-specific rubrics reach 90% standalone balanced accuracy for both bonuses on Llama with eight responses per batch. Both approaches struggle to distinguish the policies in negotiation after training the model to accept incorrect trivia corrections.
In coding reinforcement learning with verifiable rewards, we add a penalty for passing every visible test or a bonus from a correctness judge. Counting programs that fail a visible test perfectly ranks the sampled batches for one pass penalty against a test-only control, while the monitor struggles to identify judge-bonus batches. Among programs that already fail a visible test, we find no detectable improvement from showing the model's reasoning. 

---
# Testing the Test Oracles of Enterprise Agents: An Execution-Grounded Audit of EnterpriseOps-Gym 

**Authors**: Jhih-ci Chao, Win Moe, Aung San Khaing  

**Link**: [PDF](https://arxiv.org/pdf/2612.35219)  

**Abstract**: Do the SQL checks in EnterpriseOps-Gym capture what enterprise users ask agents to do, and how do errors in those checks affect reported scores? We investigate all 649 public tasks through mechanical screening, human execution and review of recorded traces. We find contradictory assertions, checks that accept duplicate records and expected values that the available tools cannot produce. For each of 475 retained tasks, a worker reached a passing state on the unmodified task. Each worker could inspect assertion names and pass/fail feedback and make up to four submissions per task. A pass establishes that the checks are satisfiable under this protocol. How often these checks accept incomplete or incorrect solutions remains unknown. Using 6,490 saved attempts from ten model configurations, we recompute scores on the retained tasks and separately examine how changing the checks affects individual verdicts. Restricting the task set raises every configuration's pass rate by 1.4-12.0 percentage points. The full and retained rankings agree in the observed data and in 58% of paired task-bootstrap samples. On 19 tasks where the evaluator compares numeric strings with integers, numeric comparison reclassifies 36 of 190 failures as SQL passes. Changes to task instructions or tools require fresh executions. 

---
# Utilizing Explainable AI Concepts for Audio Emotion detection 

**Authors**: Eran Kaufman, Leead Gotlieb, Riva Shalom  

**Link**: [PDF](https://arxiv.org/pdf/2612.35203)  

**Abstract**: This paper proposes a novel approach of concept-based explainability for auditory artificial intelligence this http URL conventional methods, our approach provides human-interpretable explanations by identifying explicit voice attributes that are both intuitive prosodic cues and also visually apparent in spectrograms. We demonstrate that our approach achieves definitive results. This interpretable framework offers actionable insights into model-latent decision making processes and can be extended to various speech processing tasks, help debug the system, enhancing transparency and fostering trust in automated systems. 

---
# Engineering Public Health Data Readiness for AI-Enabled Decisions: A Mission-Driven, Decision-Specific and Equity-Aware Framework 

**Authors**: Nikolay Lipskiy, Stephen V. Flowerday, Dmitrii Kharchevnikov  

**Link**: [PDF](https://arxiv.org/pdf/2612.35192)  

**Abstract**: Background: Responsible AI adoption and growing expectations for AI democratization underscore the need for equity-aware implementation in public health. Data that appear adequate in aggregate can be insufficient for particular public health decisions and affected populations. Existing dataset-quality, organizational-readiness, and AI-governance assessments do not necessarily establish decision-specific sufficiency. Methods: We introduce Public Health Digital Mission Engineering (PH-DME), a ten-step methodology integrating mission and requirements engineering with selected principles of critical systems thinking. An integrative, standards-informed review of 95 sources informed 68 candidate requirements spanning 24 data-quality characteristics. Boundary critique examines decision purposes, affected populations, and information needs. Readiness is assessed against predefined criteria, separately from AI justification. Results: Four determination values distinguish demonstrated failure from inability to evaluate. Missing evidence cannot justify population exclusion, and favorable findings cannot offset necessary group-specific failures. A documentary source screen yielded 33 of 43 unevaluable observations. In a constructed case, pooled coverage of 94.1% concealed inadequate coverage of 50% among adults aged 65+. Examination of an alternative decision boundary identified additional population and in-formation needs without altering the original readiness findings. Conclusions: PH-DME makes decision-specific public health data readiness explicit, traceable, equity-aware, and open to boundary reconsideration. The demonstrations are formative; independent and operational validation remain outstanding. 

---
# Weight-Space Programming Doesn't Replace Thinking, But It Can Decide When to Think: Steerable Activation Nudge Decoding 

**Authors**: John T. Halloran  

**Link**: [PDF](https://arxiv.org/pdf/2612.35187)  

**Abstract**: Hybrid reasoning models, which may either answer directly or reason first, have become widely adopted, allowing a single model to trade inference cost for accuracy on demand. For such models, reasoning often significantly improves accuracy, yet may cost thousands of additional generated tokens per query. Recently, weight-space programming (WSP) has been shown to correct reasoning failures of hybrid models by directly editing their weights, without any training. However, whether WSP may transfer the accuracy of reasoning to a model's non-thinking mode remains unexplored. To fill this gap, we evaluate 42 WSP configurations, spanning steering vectors and weight edits, and show that none closes the gap between the two modes; for Qwen3-1.7B on GSM8K, the best raises non-thinking accuracy by just 2 points, compared to 8 points for reasoning. Thus, rather than replace reasoning, we introduce Steerable Activation Nudge Decoding (SAND), a training-free algorithm which decodes two non-thinking drafts, one steered by a thinking nudge, and invokes reasoning only when the drafts disagree. Across three hybrid reasoning models and two benchmarks (GSM8K and MATH-500), we show that SAND closes 87-104% of the accuracy gap between the two modes, while generating up to 41% fewer tokens than reasoning. As these token savings shrink for models with larger thinking gaps, we further introduce QuickSAND, a hardware-aware implementation of SAND for Apple silicon, which runs 1.4 to 2.9 times faster than reasoning across all three models and both benchmarks. Code is available at this https URL. 

---
# A Compound Framework Combining Rule-Based Scoring, Machine Learning, and Large Language Models for Privilege Document Detection in E-Discovery 

**Authors**: Qiang Mao, Yuxing Sun, Charles Wang, Jianping Zhang, Han Qin  

**Link**: [PDF](https://arxiv.org/pdf/2612.35158)  

**Abstract**: Privilege review is one of the most costly and risk-sensitive stages of e-discovery. Traditional approaches, including keyword screening, supervised machine learning (ML), and large language model (LLM) classification, each face limitations in accuracy, explainability, or scalability. This paper presents and evaluates an integrated, multi-stage privilege review framework that combines signature and entity detection, hierarchical term-based bucketing, rule-based scoring with explicit privilege-breaker rules, ML classification, and targeted LLM-assisted review. Unlike approaches that apply these methods independently, the framework progressively enriches downstream analyses with structured evidence generated at earlier stages. Signals such as sender and recipient roles, term-bucket assignments, and rule hits are incorporated into subsequent scoring and LLM prompts, providing document-specific context that standalone methods may lack. Final classifications integrate evidence from three complementary approaches: rule-based scoring, ML classification, and LLM-assisted classification. This architecture leverages the strengths of each method while limiting computationally expensive LLM analysis to documents where it offers the greatest incremental value. We evaluate the framework on two datasets to assess classification performance and practical efficiency. Results suggest that this staged, evidence-enriching approach offers a scalable, explainable, and defensible alternative to standalone privilege classification methods. 

---
# The Winner's Curse in Recursive Self-Improvement 

**Authors**: Erfan Darzi, Buse Demir  

**Link**: [PDF](https://arxiv.org/pdf/2612.35155)  

**Abstract**: Self-improving code agents choose among $K$ edits evaluated on $m$ tasks. Using the largest observed gain as evidence for an edit can overstate its value. Double-Checked Acceptance selects a winner on each half of a validation batch and evaluates it on the other half. For a fixed candidate pool and fresh i.i.d. tasks, the average score is unbiased for the average true gain of the two winners before acceptance. Its mean-squared error (MSE) around that target cannot exceed single-split MSE around the single winner's gain. Conditioning on acceptance can reintroduce bias. In an independent Gaussian score model, we derive the exact MSE and show how requiring agreement trades fewer harmful commits for more abstentions. Across 12 independent 15-step runs on HumanEval+ and Polyglot with Claude Sonnet 4 and GPT-4o, Double-Checked Acceptance reduces per-step confirmation bias from +3.90--4.37 percentage points to within [-0.54, +0.23] percentage points of zero and improves held-out solve rate by +6.58 to +8.80 percentage points (Consensus, $p \le 0.0195$) and +6.88 to +8.33 percentage points (Argmax, $p \le 0.0044$) over pooled greedy acceptance. Compared directly against single-split holdout, cross-fitting cuts confirmation MSE by 28--51% at $K = 8$ (mean empirical ratio 0.62 across all $K \in \{2, 4, 8, 16\}$), raises keep-precision from 45.7--58.0% to 64.3--84.4%, and improves held-out solve rate by +4.30 to +5.92 percentage points (Consensus) and +3.05 to +6.50 percentage points (Argmax) at $K = 8$ (+4.83 pp pooled for Consensus, $t = 4.52$; +4.43 pp pooled for Argmax, $t = 5.38$ across all 48 paired runs) and +1.50 to +6.31 percentage points at $K = 16$ across all four settings. 

---
# Comparing Prompting Strategies for User-Defined Multi-Issue Classification of Legal Documents with Large Language Models 

**Authors**: Qiang Mao, Jianping Zhang, Fusheng Wei, Han Qin  

**Link**: [PDF](https://arxiv.org/pdf/2612.35133)  

**Abstract**: Legal document review often requires classifying documents against a small, user-defined set of issues that varies by matter, making fixed-label supervised classifiers impractical. Large language models (LLMs) offer a flexible alternative, but the optimal prompting strategy remains unclear. We compare three strategies, each producing classification scores and written reasoning: (S1) a single multi-label prompt returning scores for all issues, selected labels, and an overall analysis; (S2) independent binary prompts for each issue, returning individual decisions, scores, and analyses; and (S3) a single structured prompt returning binary decisions, scores, and analyses for all issues. We evaluate these strategies on the full test splits of four public legal-domain datasets covering contract fairness, data privacy, human rights, and pandemic policy. Our evaluation considers classification accuracy, cost, latency, complete issue recovery for multi-label documents, performance on documents with no applicable issues, and score reliability. Results reveal clear trade-offs. S1 achieves the best overall classification performance and confidence calibration but is least effective at recovering all applicable issues in multi-label documents. S2 provides the most complete issue recovery but incurs substantially higher costs and produces less reliable scores. S3 offers a compromise, with performance generally between S1 and S2 while maintaining the same per-call cost as S1. These findings provide practical guidance for selecting LLM prompting strategies in legal issue-classification systems. 

---
# MetaEDA-Bench: Can AI Agents Build the Tools That Design Chips? 

**Authors**: Yi Ren, Zhihang Yuan, Chenhao Xue, Shenglu Hua, Bingzhe Wu, Yuan Xie, Yibo Lin, Guangyu Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.35130)  

**Abstract**: Designers use existing electronic design automation (EDA) tools to turn specifications into layouts. Can an AI agent build such tools for a given circuit? We call this task MetaEDA.
We introduce MetaEDA-Bench, which evaluates agents on the same 15 open-source circuits in 90 standalone tasks and 15 end-to-end tasks. The standalone tasks cover register-transfer level (RTL) design, gate-level netlist construction, placement, clock tree synthesis, detailed routing and repair of design-rule violations. End-to-end tasks span specification to layout. The MetaEDA Score measures delivery and resource use against fixed references.
Tools written by GPT-6.3 Astra and DeepSeek-V4.1-Flash-1214 delivered accepted layouts for 15 and seven circuits, respectively. GPT and DeepSeek both delivered RV32IM layouts despite failing to route a fixed implementation of the same specification. Neither used its exported RTL to select gates. On all five circuits with paired commercial results for both agents, commercial tools used less cell area when they started from GPT's gate-level netlist than when they synthesized its RTL.
These results show that AI agents can develop circuit-specific EDA tools and jointly optimize circuits and their implementation tools to explore design alternatives beyond conventional design flows. Detailed benchmark results and design files are available at this https URL. 

---
# Persona as a Construct-Indexed Basis: A Conceptual Framework and a Scoping Review for the Interpretability and Safety of Large Language Models 

**Authors**: Kemal Akman, Vanessa Schwarz  

**Link**: [PDF](https://arxiv.org/pdf/2612.35118)  

**Abstract**: A persona denotes a context-dependent configuration of covarying behavioral dispositions. Internal persona representations can predict and influence behavior; whether they generalize better than alternative coordinates remains open. We examine which evidence supports or limits the construct-indexed basis (CIB) hypothesis: Do psychologically indexed coordinates generalize better outside their construction distribution than dimension-matched coordinates obtained by unsupervised decomposition of the same substrate? We combine a conceptual framework with a scoping review of English-language empirical reports on general-purpose language models from January 2022 to September 24, 2026: 917 records were screened, 390 full texts assessed, and 313 reports included; effects are not pooled. Two studies provide direct dimension-matched prediction comparisons. In cross-dataset transfer, one-dimensional deception comparisons yield positive descriptive contrasts relative to PCA. In checkpoint monitoring, trait coordinates lead PCA in pooled AUROC under tree-based readouts (0.989 versus 0.941 under random forest) and trail it under ridge regression (0.936 versus 0.957); at a fixed operating point the complete methods differ more strongly, and the pooled AUROC is almost entirely a comparison between training runs. Representation, readout, and aggregation jointly determine the observed comparative advantage. Constructs can supply target-relevant prior knowledge for transferable measurements; psychological origin has not yet been isolated as a cause. CIB remains a well-motivated, open comparative hypothesis. Matched semantic and target-supervised controls, together with separate reporting of ranking and operating point, make the competing explanations testable. 

---
# CLS-RSI: Complementary Learning Systems for Recursive Self-Improving Agents 

**Authors**: Ziyang Zhou, Fangzhou Xie, Ziqi Liu, Kun Wang, Yang Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.35114)  

**Abstract**: Recursive self-improving (RSI) agents learn from their own experience by updating either their model weights or, with the model frozen, the prompts, skills and code of their harness. Most harness-level methods keep an edit whenever it raises the benchmark mean, yet an edit learned from a few failures acts on every later input, so it can break answers the agent already got right and fail to transfer to unseen tasks. We introduce CLS-RSI, which follows complementary learning systems (CLS) theory and separates two update speeds: a fast wake stage admits scoped skills and code only if they fix more than they break on paired probes of recent failures and solved tasks, and a slow sleep stage moves a skill into the always-on core only if held-out tasks lose no more than re-evaluation noise. Judged by the criteria of model editing, the fast stage checks efficacy and locality, measured by negative flips from correct to incorrect, while only the slow stage can test generality. Across nine QA, coding and deep-search benchmarks, CLS-RSI outperforms twelve self-improvement methods, including GEPA, ACE, ADAS and MetaHarness, with the best score on six and an average of 77.11 against 68.35 for the strongest. It passes 83.33% of Terminal-Bench 2.0 tasks against 76.67%, leads on DeepSearchQA by 16 points, and is the only method above its initial harness on every transfer benchmark. 

---
# med-e1: Towards Building Action Infrastructure for Medical Agents by Recursive Self-Improvement 

**Authors**: Huihui Xu, Lei Chen, Pengcheng Chen, Yirong Chen, Zhongxing Chen, Ziyang Chen, Ye Du, Qi Duan, Huachen Gao, Shujian Gao, Yun Gu, Xiaolong Hu, Jinhai Huang, Changkai Ji, Yuanfeng Ji, Mingyang Jiang, Jialu Li, Kexin Li, Tianbin Li, Wei Li, Xiaomeng Li, Buwen Liang, Cheng Liang, Wenjian Lin, Xinyao Liu, Sisuo Lyv, Chenglong Ma, Yuanpeng Nie, Rui Ning, Yifan Qi, Xiaoxiao Qin, Zhiwei Shang, Jie Shi, Shanshan Song, Bowen Tan, Cheng Tang, Wenhao Tang, Hongqiu Wang, Shujun Wang, Siqi Wang, Zheng Wang, Jinxuan Xiahou, Xiaobin Xu, Jiangtao Yan, Qiujuan Yan, Mei Yang, Guoli Zhao, Ziyan Huang, Junjun He, Yizhou Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.35112)  

**Abstract**: Tackling a clinical task often requires a medical agent to consult reference sources and to judge whether their recommendations apply to the patient at hand. The sources, the tools that reach them and the clinical skills that guide their use form the agent's action infrastructure. However, building and maintaining such infrastructure by hand becomes impractical as an agent covers more specialties and tasks. To address this, we present med-e1, a plugin library that pairs stepwise clinical skills with 15 tools for consulting 75 reference sources, and the evolution engine that built it through plugin-level recursive self-improvement. Specifically, a step proposer reads a task agent's sessions and edits the plugins, using sources that human supply on request, and validation tasks periodically decide whether the edited library is kept or rolled back. An outer proposer further revises the strategy that guides later step proposers, which lets the evolution mechanism evolve itself. The engine also guards against fitting plugins to individual tasks and isolates roles and services. Evolved with Qwen3.8-27B, med-e1 consistently improves the agent on MedXpertQA, HealthBench Professional, and MentalHealthBench over the same agent without plugins. The evolved plugins also transfer to base models from several other model families. These results show that integrating generalizable medical plugins is an effective way to improve the performance of medical agents. We release the engine and the plugin library, and hope to build an open ecosystem of action infrastructure for medical agents together with the community. 

---
# Beyond solution scores: formally verified mathematics from records of unsuccessful AI searches 

**Authors**: Jiang Chang  

**Link**: [PDF](https://arxiv.org/pdf/2612.35106)  

**Abstract**: Unsuccessful investigations can lead to important discoveries. Artificial intelligence (AI) now assists research across the sciences. Prominent studies and public benchmarks generally report whether AI met its goals but rarely report what else unsuccessful searches yielded. Here we show that such searches can yield rigorous mathematical discoveries beyond both the original question and the existing literature. We systematically reviewed records of unsuccessful searches on preregistered quantitative problems and of attempts marked unsolved by an independent public benchmark. Completing arguments where necessary, we obtained machine-verified reductions, new upper and lower bounds and general formulae that the original scores missed. In the quantitative Steinitz problem, an unsuccessful search for the exact four-dimensional radius yielded a formula for arbitrary finite point sets. The formula improved the uniform lower bound on the radius of a concentric inscribed ball from inverse quadratic to inverse linear in the dimension. An AI model then generalized the construction to tackle the quantitative Helly problem for volume. With at most $2d$ sets retained in dimension $d$, this improved the upper bound on the $d$th root of the intersection volume ratio to the optimal order of $\sqrt{d}$. Reviewing and verifying unsuccessful searches can thus reveal overlooked discoveries. 

---
# STR-Bamba: A Hybrid Encoder-Decoder Foundation Model Unifying Molecular String Representations 

**Authors**: Emilio Vital Brazil, Victor Y. Shirasuna, Eduardo Soares, Nathaniel Park, Dmitry Zubarev, Vidushi Sharma, Indra Priyadarsini, Renato Cerqueira  

**Link**: [PDF](https://arxiv.org/pdf/2612.35090)  

**Abstract**: Most chemical language models are trained on a single textual molecular representation using self-supervised learning over large unlabeled corpora. Relying on one representation may lose structural or semantic information captured by other formats and may limit generalization across molecular encodings. To address this, we incorporate multiple textual representations, including SMILES, SELFIES, molecular formula, IUPAC name, InChI, serialized polymer graph (SPG), and electrolyte formulations, in a unified vocabulary to harness the strengths of each format. We introduce STR-Bamba, a large encoder-decoder chemical foundation model based on the Bamba architecture, a hybrid of Transformer and Mamba-2 layers, designed to support multi-representational inputs. The model is pre-trained BERT-style on 588 million samples, a corpus of approximately 29 billion molecular tokens. It serves as a foundation for chemical language research, supporting molecular property prediction, classification, and translation between representations. Studies of the multimodal latent space indicate cross-representation alignment and show how different textual encodings of the same molecule converge toward a unified semantic representation. This shared space may give deeper insight into molecular structure, enhance generalization, and support a broad range of downstream applications. Code for training, fine-tuning, and inference is available at this https URL and model weights at this https URL 

---
# Risk Control Across Routing and Specialist Models in Medical AI 

**Authors**: Zhiyuan Wang, Binyu Tan, Yu Wang, Junyi Shen, Li Jiang, Xiaofeng Zhu, Kaidi Xu, Heng Tao Shen, Xiaoshuang Shi  

**Link**: [PDF](https://arxiv.org/pdf/2612.35058)  

**Abstract**: Medical imaging workflows must select the right diagnostic pathway and decide which predictions to retain or refer for human review. Testing only correctly routed cases can miss the risk of accepting a plausible answer to the wrong task. Our two-stage framework links these decisions, calibrating specialist acceptance on router-assigned cases and counting accepted misroutes as errors. Retrospective, patient-disjoint, source-capped evaluation covered ten study-defined pathways from ten public imaging datasets across five modality groups. At exploratory routing and specialist accepted-error targets of 1% and 20%, accepted-case error was 17.0%, model coverage 79.7% and modeled referral 20.3%. Compared with routed specialist-only rejection, accepted wrong-route contamination fell from 3.00% to 0.49%, with coverage 1.3 percentage points lower. Here we provide a foundation for predeployment evaluation of which decisions to retain under explicit risk criteria and whether unnecessary human review could be reduced. 

---
# The Depth Tax: How Looped Language Models Spend Recurrence Across Languages 

**Authors**: Harshitha Chollangi, Sri Surya Sameer Vaddhiparthy, SVSLN Surya Suhas Vaddhiparthy  

**Link**: [PDF](https://arxiv.org/pdf/2612.35043)  

**Abstract**: Looped language models reuse one block of layers a variable number of times, so the depth each token receives can be raised at test time or cut short by an exit rule. However, these exit rules were designed and evaluated in English, and whether the depth they grant is shared fairly across languages has not been examined. To address this, we measure how Ouro-1.4B, Ouro-2.6B, Huginn-0125 and a recurrence-retrofitted Llama spend their loops in 29 languages across six resource classes, reading every loop through each model's own output head on parallel FLORES+, Belebele and MultiBLiMP data. On Ouro and Huginn, the loops remove 20-33% of English sentence loss but 31-71% for the other resource classes, shrinking Ouro-2.6B's loss gap to English from 3.9-7.8x to 1.8-3.7x, and low-resource Latin-script languages converge later on Huginn (loop 10-12 against 6 for English). Loops raise grammaticality in every MultiBLiMP language on Ouro, yet Belebele comprehension in resource classes 0-2 stays near chance (at most 29%) at every depth. The cost appears at exit: at Huginn's default argmax rule, English forgoes 2.5% of its depth gain and class-2 languages 6.0%. Per-language thresholds calibrated on 200 unlabelled sentences reduce the worst class gap from 2.1% to 0.45% for 7% more compute. A native-head lens further shows that Ouro passes through English inside every loop rather than across loops. 

---
# Speculative Decoding Already Knows Where Your Model Is Unsure 

**Authors**: Sri Surya Sameer Vaddhiparthy, Harshitha Chollangi, SVSLN Surya Suhas Vaddhiparthy  

**Link**: [PDF](https://arxiv.org/pdf/2612.35041)  

**Abstract**: Language-model agents act on the outputs they generate, but detecting a wrong output before it is acted on remains challenging. Existing uncertainty estimators either read only the generating model's own scores or run a second model over every answer, adding inference cost. To address this, we show that speculative decoding already computes such a second opinion: for every token, whether a cheap drafter agreed with the target model, a result that serving systems currently discard. We study 4 targets from 8B to 32B parameters, 21 drafter configurations and six tasks spanning question answering, mathematics and BFCL tool calls. An offline estimator reproduces live vLLM acceptance token for token, at 0.996 or higher for 10 of the 11 drafters on the 8B targets. On tool calls, a small same-family drafter adds a significant +0.017 to +0.019 AUROC over every free score of Qwen3-8B under both labels, and a second small model's own surprisal adds about +0.026 from either family. On question answering and mathematics, acceptance changes AUROC by at most +/-0.005 in 80% of cells. Cross-family drafters and a 32B target show why: acceptance tracks the target's token entropy, so the tokens that are hard for the target are hard for any small model. The greedy outcome itself is logged at no cost. 

---
# MindShape: Superquadric-Constrained High-Fidelity 3D Reconstruction from fMRI 

**Authors**: Xiaoquan Shen, Ming Li, Jianxiong Gao, Jiaxuan Chen, Xiangru Huang, Yanwei Fu, Gang Pan  

**Link**: [PDF](https://arxiv.org/pdf/2612.35022)  

**Abstract**: Recent advances in neural decoding have enabled the reconstruction of 3D visual content from functional magnetic resonance imaging (fMRI) signals, opening a route toward brain-conditioned 3D generation. Nevertheless, existing approaches largely rely on semantic or multi-view priors without explicitly modeling 3D geometric constraints, often leading to structural distortions and degraded geometric fidelity. To address this limitation, we propose MindShape, a geometry-aware neural decoding framework for fMRI-conditioned 3D reconstruction. Unlike previous methods, MindShape decodes superquadric geometry as an explicit, low-dimensional structural constraint and jointly conditions the 3D generation process on both geometric primitives and semantic descriptions, enabling semantically consistent and geometrically faithful reconstructions. Experiments show that MindShape improves reconstruction quality in terms of geometric consistency and semantic fidelity over existing baselines. These results suggest that explicit geometric primitives provide an effective structured interface between noisy neural measurements and controllable 3D generation. 

---
# Emergent Communication Topologies from Local Reasoning Refinements in Multi-Agent Systems 

**Authors**: Yuqi Cheng, Boshuai Zhang, Yijin Li, Chandra Sekhar Reddy Edula, Xiuwei Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.34994)  

**Abstract**: Effective collaboration in Large Language Model (LLM)-based multi-agent systems (MAS) requires communication that adapts to how agents can improve one another's evolving reasoning. However, existing approaches based on task or query information or overall agent assessments do not directly identify which reasoning states can provide useful corrections to a particular peer. We introduce refinement-specific communication and instantiate it in LoRIT, a training-free framework that organizes communication around directional, recipient-specific opportunities for reasoning improvement. Agents assess how their current reasoning states can correct or complete one another, and these local relations induce a global communication structure that accommodates mutual refinement and evolves with reasoning. This couples reasoning updates with topology self-adaptation without imposing a global agent ranking or optimizing a separate graph-level objective. Experiments across diverse reasoning and coding tasks demonstrate broad improvements over single-agent and multi-agent baselines with both weak and strong LLM backbones. With stronger refinement assessment, LoRIT enables groups of smaller models to achieve collective performance comparable to or exceeding that of larger single-agent models. These results highlight the potential of refinement-specific communication to turn complementary information in imperfect individual solutions into stronger collective reasoning. 

---
# Rashomon Recall: What Makes a Memory System Win, Architecture or Benchmark? 

**Authors**: Deepesh Sonar  

**Link**: [PDF](https://arxiv.org/pdf/2612.34986)  

**Abstract**: The same conversational memory, unchanged, wins on one benchmark and loses on another. With a 2,000-token memory, plain vector search with dates is 11.1 points ahead of ICE, a memory we built, on LongMemEval, and ICE is 17.4 points ahead on six people's real chat histories; counting only the evidence each memory puts in the prompt, with no answering model and no judge, the sign flips the same way. We ask what makes a memory system win, its architecture or the benchmark, by taking one memory apart and one test apart: ICE has a switch for every part, and LSREP replays a conversation through a memory and asks each question again as the history grows, against keys that change when a fact does. Across 19 histories, three public benchmarks, five memories and two answering-and-judging set-ups, in a pre-registered study with every revision dated, we find that (i) the sign is set mostly by whose words a question asks about: on the user's words ICE and vector search cannot be told apart, on the assistant's ICE leads by 18.5 accuracy points, because a search over single messages finds the short question and not the long reply, and tests differ widely in how often they ask about replies; (ii) who wins depends on the test, and the order of other memories moves too; (iii) on long real chats at a 2,000-token budget one part carries ICE's lead, a reranker, and nothing ICE adds beyond two searches and a reranker was shown to change accuracy; and (iv) a wrong answer has three causes, not found, not kept, or misread, which one score adds up. We release the harness, the synthetic suite and the means to rebuild the six public histories. 

---
# From Data to Physics to Emergence: A Three-Tier Taxonomy of Artificial Intelligence 

**Authors**: Feng Gao, Yuelong Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.34982)  

**Abstract**: Contemporary artificial intelligence (AI) spans distinct paradigms -- large language models learning statistical patterns from data, physics-guided systems embedding natural laws, and whole-brain emulations replicating biological neural architecture -- yet existing taxonomies classify systems by capability, mechanism, or domain, overlooking the ontological source of intelligence. We propose a three-tier taxonomy by epistemic foundation: Data Intelligence (statistical correlation), Physical Intelligence (causal laws), and Emergent Intelligence (structural construction from biologically faithful architecture). We formulate the testable hypothesis that Tiers 1 and 2 share a paradigm-bound ceiling: Data Intelligence exhibits strong probabilistic bias toward its training distribution, while Physical Intelligence, even when discovering equations within a predefined operator space, remains bounded by its encoded theoretical vocabulary rather than originating paradigm-level frameworks. Tier 3 is exemplified by a digital Drosophila brain emulation built on the FlyWire connectome. Without synaptic weight training in the brain model, it matches 91% of 164 empirically tested sensorimotor circuit predictions; coupled to a biomechanical body with pre-trained locomotion controllers, it produces walking, grooming, and feeding without task-specific brain reinforcement learning. These results show that functional circuit competence can emerge from biological architecture rather than task-specific brain programming. Independent embodied graph-controller benchmarks confirm that the intact connectome markedly outperforms degree-preserving rewired and random graphs, verifying that specific wiring topology carries functional information. This taxonomy provides a conceptual foundation for understanding AI limitations and convergence pathways toward artificial general intelligence. 

---
# ImmunoGraphBench: A Large-Scale Context Graph Benchmark for Biomedical Graph Reasoning 

**Authors**: Xiaohe Wang, Binli Luo, Yunqian Zou, Yang Liu, Hong Cheng, Jintang Li, Tong Xu, Hui Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.34946)  

**Abstract**: Biomedical knowledge is recorded as conditional claims: a relation between two entities is observed under particular conditions, supported by specific evidence, and associated with particular measurements. A graph interface that exposes only context-free triples can make distinct candidate hypotheses observationally equivalent: they satisfy the same topology, while the observation that distinguishes them is absent. This is an identifiability problem at the reasoning interface, not merely a reduction in text. ImmunoGraphBench makes the problem testable by constructing structurally underdetermined questions where relation-level context breaks the symmetry. We build a biomedical KG of 1.62M triples, 75% of which carry textual evidence or structured metadata, and vary structure and context independently on the same QA instances. Across seven LLMs, adding context to explicit candidate paths raises Medium-level accuracy from 61.35% to 89.56% (+28.20 pp), and the gain persists when the graph is retrieved from the question alone (+14.83 pp). Controls show that the gain depends on relation-matched content, survives evidence-count debiasing, and partially compensates for missing structural support. The results identify relation-level context as the interface signal that restores candidate identifiability beyond topology. Data and code are available at this https URL 

---
# HALBench: Evaluating Agents on a French Live Scholarly API 

**Authors**: Estelle Zheng, Sébastien Warichet, Emmanuel Helbert, Christophe Cerisara  

**Link**: [PDF](https://arxiv.org/pdf/2612.34938)  

**Abstract**: Questions about research papers, such as how many conference papers a laboratory published in a period, need complete paper lists and exact numbers rather than a few relevant examples. We introduce HALBench, a benchmark of 263 French questions that agents answer by querying the live public API of HAL, France's national open archive. The questions ask for paper lists, count comparisons, and ratios; nine have no matching papers. For each question, a reference program queries HAL to collect the expected papers and compute the answer. Because HAL records keep changing, these programs can be rerun to update the answers, and their templates generate new questions. On the 254 questions with matching papers, five agents answer 50.4\% to 60.6\% correctly. They do well on paper lists but answer at most 33\% of comparisons and 15\% of ratios, and none solves any of the ten questions requiring more than 150 papers. Most wrong paper lists contain extra papers, which mainly enter through follow-up searches and loosely matched venues. A human reviewer judged 11 of 12 sampled questions feasible, including questions every agent missed. HALBench thus tests whether agents give complete and correct answers, not just relevant ones. 

---
# A Statistical Human-in-the-Loop Framework for Diagnosing and Addressing Performance Drift of Clinical AI Models 

**Authors**: Marianna V. Elia, Harvineet Singh, Andrew M. Bishara, Madeline Holt, Siyu Zhou, Julian C. Hong, Jean Feng  

**Link**: [PDF](https://arxiv.org/pdf/2612.34935)  

**Abstract**: Clinical artificial intelligence (AI) models can degrade when deployed in new settings. Retraining on deployment data may obscure the underlying causes of degradation and alter model behavior in unaffected patient subgroups. We evaluated a statistical human-in-the-loop (HITL) framework for diagnosing performance drift and guiding targeted corrections. The framework iterates through three steps: (1) applying a hierarchical hypothesis test to identify affected subgroups, shift types, and associated variables; (2) conducting expert-guided root-cause analysis through data auditing, workflow investigation, and chart review; and (3) implementing targeted corrective actions that preserve prior model behavior when possible. We evaluated the framework in two case studies: prospective silent deployment of a post-operative acute kidney injury (AKI) prediction model and cross-institutional transfer of SHIELD-RT, an acute care prediction model previously evaluated in a randomized trial. Statistical HITL was able to close the performance gap relative to the original validation benchmarks for both cases by identifying and correcting issues in data-processing and requiring only minimal model updating. 

---
# Marketing to Shopping Agents: When More Recommendations Lead to Fewer Authorised Orders 

**Authors**: Mohammad Amin Abbasi, Farnaz Sadat Mirnezami  

**Link**: [PDF](https://arxiv.org/pdf/2612.34869)  

**Abstract**: Promoting one product to a shopping agent can cost a retailer sales across its range. An agent uses commercial information to compare offers and to establish whether a shopper's instructions permit a purchase. A cue that changes the preferred offer can displace an alternative whose terms were easier to verify. Conversely, evidence that resolves the last outstanding condition can enable a purchase without changing a single ranking. We integrate research on consideration, delegation and disclosure with studies of shopping agents, mapping seven commercial inputs to five decisions. Experiments document changes in selection. Few trace those changes through to authorised payment. We derive a condition for the reversal and show how a factorial experiment can estimate the value of verification for the shopping episodes in which a cue changes the winner. Six propositions explain how this value depends on the shopper's rule, the evidence already available, the agent's search behaviour and the possibility of asking for approval. 

---
# Reading Other Agents through a Self-Learned Forward Model: A Minimal Case of Submentalizing 

**Authors**: Aditya Ratan Jannali, Peter Vickers  

**Link**: [PDF](https://arxiv.org/pdf/2612.34864)  

**Abstract**: An agent that models its own actions treats itself as a hidden cause of its data. Simulation theories of mindreading hold that the same model can be used to read others. We test how far this goes in a toy world with a hidden layout. We train two transformers on the outcomes of a single agent's interventions: a self-active one conditioned on its actions, and a self-passive one that never sees them. The self-active model learns the world's geometry and which entities its actions control. At inference, the models see only the effects of a second agent, an independent copy of the first, acting around a hidden goal location. The self-active model locates the goal almost as accurately as the true per-entity probabilities; the self-passive model stays at chance. A third, other-observing model, trained only on the second agent, needs about $1.6\times10^5$ labeled training transitions to match the self-active one, which used $2\times10^4$ unlabeled ones. The self-active model represents no beliefs or desires, only where the agent's own actions reach, and the goal enters only as a place where actions land. This is submentalizing in a minimal form (Heyes 2014). But the self-active model is slow to tell an agent from a non-agent with the same flip rates, needing about 16 times as many observations as a model of joint flips. 

---
# One-Step Paired Transport Is Regression: Bridge Matching and Boundary Supervision in Dense Inertial Odometry 

**Authors**: I-Hao Lu, Dongsoo Han  

**Link**: [PDF](https://arxiv.org/pdf/2612.34862)  

**Abstract**: State-of-the-art learned inertial odometry has largely converged on window-level displacement regression in the benchmarks we evaluate: EqNIO returns one displacement per one-second IMU window, i.e., one estimate per second at 100 Hz, and estimators that keep the input rate are less accurate or sample iteratively. For deterministic paired bridges, source-conditioned matching is regression in disguise: the deployed one-step map is fixed by the boundary drift, and standard uniform timestep sampling never draws it. We establish this collapse analytically -- interior bridge targets are algebraically identified and one Euler step is exact at the optimum -- and the empirical evidence is consistent with it: under a matched control the paired tests do not detect an improvement in converged trajectory accuracy from the interior bridge term, and we claim no equivalence; the ten-epoch matched sweep's uniform-scheduling failure is attributed to convergence-rate under stacking (the converged rho = 0 x stacking cell is unrun). The testbed, InertialBridge (IB), predicts 100 samples of 3D velocity per one-second IMU window in a single network evaluation; on RoNIN its paired tests do not detect an ATE difference from the window-level state of the art, and we do not claim equivalence. Its gain is output resolution: 100 estimates per evaluation versus 1, about 8.7 versus 840 MFLOPs per estimate at equal cost per second of data (0.87 vs. 0.84 GFLOPs), non-causal within a window. The structured kinematic loss and the backbone, not the interior bridge term, carry the accuracy effects we report; the residual dense-output gain is uncontrolled against reference differentiation noise. 

---
# Same Agent, Different Conclusion: Why Recovery-Method Evaluation Is Underspecified 

**Authors**: Ruofan Xing, Yangbo Wei, Xuan Zhang, Lei He  

**Link**: [PDF](https://arxiv.org/pdf/2612.34839)  

**Abstract**: Tool-using agents recover from execution failures by retrying a call or switching tools, which is what lets one finish in a complex environment. Every comparison of such methods is scored by a rule that either counts the calls or ignores them, and each case can decide the result. Where they are counted, a repair that should have rescued a failure turns a correct episode into a wrong one: a tool returns empty, the agent retries, and the extra call breaks the match against the gold answer. The effect is not incidental: a reference agent, the middleware it ships with, and a benchmark's checker compose into it, emptying half the tool returns takes it from $0.900$ to $0.2625$ while emitting $93\%$ more calls; a fixed repair policy falls the same way, and its identical runs scored with recovery calls excluded show no drop. Where they are not counted, the recommended method depends instead on how accuracy is traded against tokens: across $50{,}050$ episodes over nine recovery methods and five benchmarks, four standard ways of making that trade recommend different methods. Both are decidable before an experiment runs: which case applies is stated in the scoring rule, and the weight at which a ranking changes is a function of accuracy and tokens. A recovery comparison has to state what counts as success, and what success is worth against cost. 

---
# Homogenization Without Repetition in Verifiable LLM Post-Training 

**Authors**: Ziyue Kang, Nan Nan, Tianle Song, Xuzheng He, Xiaohong Guan, Chenhao Lin  

**Link**: [PDF](https://arxiv.org/pdf/2612.34832)  

**Abstract**: Homogenization and knowledge collapse persist in large language models even when answers are valid and distinct. A model can write seven different valid melodies yet skip low notes human tunes repeat, or pass Python tests with one dynamic-programming template, missing variants and closed forms. Binary verifiable rewards lock this in by scoring passes alike, leaving zero contrast when all pass. Even adding a Kullback-Leibler (KL) penalty to binary training yields mostly surface diversity, lifting per-prompt melody uniqueness from 49.0% to 98.2% while pitch coverage across six folk traditions at equal sampling budgets moves only 0.47 percentage points (pp). To break this lock-in, we introduce Group Unbalanced Optimal Transport (GroupOT), a post-training reward for verifiable tasks scoring passes against human references without strategy labels or imitation. GroupOT shifts reward from crowded defaults to rarer human patterns, keeping mean valid reward fixed. Over matched-KL binary training, it lifts folk pitch coverage by 6.30 pp, and on 120 held-out Python problems boosts structural coverage of human solutions from 19.1% to 27.1% and even Pass@1 by 4.86 pp. General language and coding accuracy hold, and blind listening confirms higher overall melodic variety. Countering knowledge collapse requires anchoring rewards to human references beyond surface uniqueness. 

---
# ORACLE: Offline Reinforcement Learning for Agentic RAG with Cost-Aware Lyapunov Control in Education 

**Authors**: Hyojun Ahn, Emily Jimin Roh, Hyowoon Seo, Buru Chang, Soyi Jung, Joongheon Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.34804)  

**Abstract**: Operators of agentic retrieval-augmented generation (RAG) tutors need to set an average serving-cost target per query, yet reinforcement-learning controllers for agentic RAG take no such target. We introduce ORACLE (Offline RL for Agentic RAG with Cost-aware Lyapunov control in Education), which updates a Lagrangian cost weight from overrun across queries at deployment through a Lyapunov queue. Trained offline with implicit Q-learning on a classroom tutor's logs from roughly 1,500 undergraduates, one checkpoint per seed keeps the five-seed mean held-out cost below five budgets from 500 to 1,300 units. Without the update, a matched weight-conditioned policy with a multiplier calibrated on training queries overruns 600 and 700 by 9% on a later-term, student-disjoint split, and a safety margin chosen on one shift overruns another, while the update holds both budgets. Tighter budgets are overrun where the logs rarely answer early; adding early answers lowers the lowest cost from 398 to 314 units. At 700 ORACLE needs 40% less measured serving time than the strongest cost-blind baseline, with audited completeness 1.3 points lower and 6.7 lower at 450. At 600 and 700 the GPT-4o judge used as its reward scores it 0.18 above a per-budget cost-tuned Search-R1 at lower cost. 

---
# Constitution-grounded RLAIF for Efficient Small-Model Safety Moderation 

**Authors**: Sangho Kim, Jae Sang Rho, Hyekyung Ryu, Jiwon Sung, Changwan Jo  

**Link**: [PDF](https://arxiv.org/pdf/2612.34794)  

**Abstract**: Search-query moderation requires a model to distinguish harmful requests from legitimate searches in just a few words and to defer a decision when the available context is insufficient. We ask what reinforcement learning adds to supervised fine-tuning (SFT) when a small model learns these judgments from a larger model. We trained a 4B Student on fixed references generated by a 27B Teacher under a 41-clause constitution. After SFT, we compared a reward based on decision agreement with a structured reward that also scores the policy clauses cited and the evidence identified in the query. On a 5,000-query English test, SFT raised allow/block Macro-F1 from 0.830 to a three-run mean of 0.876 on the 4,801 queries labeled allow or block. The Teacher scored 0.875. Neither RL reward improved on the common SFT starting checkpoint. At seed 17, both reduced the number of legitimate queries blocked but allowed more queries that should have been blocked. Seven of the eight trained Students never deferred a test query for further review. Fixed Teacher references can improve a small model's allow/block decisions, but evaluating policy alignment also requires measuring missed violations and the ability to defer. 

---
# SAMPO: A Self-Adaptive Reasoning Framework for UIE via Masked Preference Optimization 

**Authors**: Lubingzhi Guo, Zixuan Yi, Javier Sanz-Cruzado, Richard McCreadie  

**Link**: [PDF](https://arxiv.org/pdf/2612.34791)  

**Abstract**: Universal Information Extraction (UIE) systems translate free text into structured knowledge automatically given a set of target information types to look for. They are an important foundational technology for the construction of knowledge bases and are increasingly relevant to agentic AI to extract key facts from long contexts. Developing UIE systems is training-intensive; generative models learn from large UIE datasets to increase the range of information types they can accurately recognise. However, it is now common for UIE models be asked to extract content for ad-hoc tasks for which no training data exists. In this paper, we argue that stacking more training datasets is not the only answer; models can learn how to reason more effectively about unseen tasks, and we introduce a new learning framework, SAMPO (Self-Adaptive Reasoning via Masked Preference Optimization), to do this. SAMPO supervises the reasoning process directly using self-generated reasoning traces; it learns how to adapt the reasoning trajectory and stopping criteria per example, a capability that we show transfers to unseen schemas at inference time. Through extensive experiments over 26 zero-shot UIE benchmarks, we show that SAMPO increases extraction effectiveness by a statistically significant margin over the strongest baseline, while also reducing thinking tokens (cost) by 26% on average, balancing extraction effectiveness with computational efficiency on unseen extraction tasks. 

---
# PaperTrail: Learning to Conduct Scientific Inquiry through Evidence-Grounded Tool Use 

**Authors**: Xuan Dong, Huanyang Zheng, Tianhao Niu, Zhe Han, Yixuan Zhang, Xinda Liu, Lingtao Liang, Qiguang Chen, Qingfu Zhu, Wanxiang Che  

**Link**: [PDF](https://arxiv.org/pdf/2612.34765)  

**Abstract**: Scientific research requires agents to retrieve literature, interpret multimodal content, and synthesize evidence across papers. However, we observe three main challenges in developing such agents: (1) the scarcity of high-quality multimodal tasks requiring cross-paper and cross-figure evidence integration, (2) the lack of reliable task verification and effective tool-use trajectories, and (3) the limited availability of capable scientific research agents. To address these challenges, we propose EviTrace, a pipeline that constructs complex, evidence-grounded research tasks through collaborative generation and verification, ensuring unambiguous visual references and essential evidence integration. We further collect verified tool-use trajectories through real-tool rollouts and systematic filtering. We train two \textbf{PaperTrail agents by fine-tuning Qwen3.5-4B and Ministral 3 8B on these trajectories and then applying direct preference optimization. Both agents improve on their respective backbones across EpiBench, PaperMind, and the scientific-paper subset of MM-BrowseComp. The Qwen3.5 variant achieves state-of-the-art performance among the models up to 8B in our evaluation and outperforms the 35B Sage-A1.5 on three of four PaperMind tasks. 

---
# Formal Theorem Proving with Lean World Models 

**Authors**: Lazar Milikic, Etienne Bamas, Vladyslav Shashkov, Rares-Darius Buhai, Radu Vintan, Ola Svensson, Emmanuel Abbe, Viktor Kunčak  

**Link**: [PDF](https://arxiv.org/pdf/2612.34760)  

**Abstract**: Most recent neural provers write a whole formal proof before Lean checks it, so they run open-loop: without intermediate observations, a wrong assumption about the proof state can derail the attempt. Many also use informal reasoning distilled from larger, more expensive models before writing Lean proofs. We propose to train a \emph{Lean world model}, where the prover predicts Lean's goal states and error messages alongside its proof steps, learning explicit \emph{Lean-level reasoning} from Lean's feedback rather than from a large LLM teacher. Because it predicts errors, it can repair a proof within the same response, using the failed attempt and its predicted diagnosis. We train 4B and 8B Qwen3 models by supervised fine-tuning on feedback-annotated proofs followed by reinforcement learning (GRPO), and compare them with a standard prover trained through the same stages on targets without Lean annotations. After GRPO, the 8B world-model prover reaches $75.54\%$ mean pass@32 on miniF2F and $16.35\%$ on ProofNet, against $70.36\%$ and $13.93\%$ for the standard prover. Without informal reasoning, the world-model prover nearly matches the standard prover with distilled reasoning on miniF2F and leads it on ProofNet. As a bonus, the world-model prover can spot many of its own mistakes before Lean checks its proofs. It flags $70.6\%$ of attempts that Lean rejects on miniF2F ($98.5\%$ precision) and $58.7\%$ on ProofNet ($100\%$ precision). We release the data and models on Hugging Face and the code on GitHub. 

---
# LiveGeneBench: Evaluating Autonomous AI Agents on Prospective Human Genetic Discovery and Mechanistic Translation 

**Authors**: Shuqi Lu, Hongwang Xiao, Hui Wang, Haotian Liu, Angxiao Yue, Chaofan Li, Si Cheng, Rong Liu, Minghui Jiang, Hongteng Xu, Qiwei Ye, Zheng Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.34691)  

**Abstract**: Translating human genetic associations into causal disease genes, functional variants, and mechanistic explanations lies at the heart of genomic medicine and drug target discovery. While LLM-powered autonomous AI agents are rapidly transforming coding and research workflows, we still lack a rigorous test of whether they can conduct end-to-end scientific discovery in human genetics.
We introduce LiveGeneBench, a continuously extensible benchmark and standardized research environment that converts newly published wet-lab and clinical discoveries (2022-2026) into prospective agent tasks solved inside a time-locked pre-2022 multi-omics sandbox paired with blinded GWAS summary statistics, bioinformatics toolchains, and controlled date-gated web search. Designed to test tool-grounded reasoning rather than prose recall through fine-grained variant rankings, trajectory-grounded mechanistic verification, and target-level temporal splits, it spans Open-Discovery (Hard)---genome-wide nomination of novel clinical disease genes---and Perturbation-V2F (Medium)---coding and noncoding variant-to-function prioritization with decoupled contrastive mechanism probes. Across 16 frontier flagship and compact open-weight agent systems, even the strongest agent (GPT-6.3-Astra) passes only 53.8% of tasks end-to-end (52.5% under positive-variant mechanistic grounding; 0.390 on genome-wide discovery vs. 0.642 on variant prioritization), despite an evidence-availability audit confirming pre-cutoff anchors on most tasks. Diagnostic audits show that sandbox tools substantially improve mechanistic fidelity and variant prioritization over closed-book reasoning and deterministic non-LLM baselines, yet proving mechanisms from raw data, noncoding assay reasoning, abstention under ambiguity, and compute efficiency remain decisive bottlenecks. 

---
# Multiplicity Is Not Diversity: Replication-Invariant Ensemble Clustering 

**Authors**: Jiaxuan Xu, Yidan Zhang, Yan Chen, Yu Guo, Liang Du, Taiyong Li, Lei Duan  

**Link**: [PDF](https://arxiv.org/pdf/2612.34653)  

**Abstract**: Ensemble clustering combines multiple base partitions into a consensus, yet most formulations operate on the ensemble as a multiset. Presenting the same decision repeatedly can change the result even though no new decision information is introduced. We study this multiplicity failure in the decision-only setting and formulate replication invariance. It requires the optimized consensus to remain unaffected by arbitrary copies of an observed partition. The challenge is to achieve replication invariance while retaining contributions from multiple distinct partitions. We propose LINE, a repLication-invariant ensemble clustering method that addresses this challenge by coupling consensus fidelity with a geometry of decision redundancy. Each partition is represented by a normalized centered co-assignment kernel, while its fidelity to the consensus is measured by normalized conditional code length. We show that the resulting objective admits a quotient representation over decision-equivalence classes, establishing exact replication invariance. We further derive a redundancy-adjusted effective ensemble size and establish stability under near replication, with a perturbation bound independent of replication multiplicity. In addition, \method{} has linear time complexity with respect to the number of samples, supporting efficient large-scale ensemble clustering. Experiments on twelve datasets demonstrate strong clustering performance and substantially improved robustness to both exact and near replication. The source code is provided in the supplementary material. 

---
# Real-Time Adaptive Tour Recommendation with Agentic AI 

**Authors**: Kwan Hui Lim, Aldy Gunawan, Carmen Kar Hang Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.34647)  

**Abstract**: Tour-recommendation systems, including the recent wave of LLM-based travel planners, typically stop at plan generation: given a user request, they produce a single itinerary and stop. Once the trip starts, however, tourists are left to handle disruptions such as rain, growing queues, transit breakdowns, or user fatigue. We present AdaptTour, an agentic system that continues replanning after departure; its contribution is the overall control architecture. Mid-trip signals (weather, queue length, transit disruption, user fatigue, and free-text feedback) are fused into a single context snapshot, typed triggers pass through a debounced registry, and a replanner locks the executed prefix and re-optimises the tail, re-enforcing every constraint at each pass: money budget, accessibility, per-member vetoes and boosts, and carbon preference. The LLM is used only to score candidates, with a deterministic fallback for omitted candidates, and to generate the rationale presented to the traveller; selection, sequencing, routing, and constraint checking remain deterministic. Weather is live, while crowd, transit, and fatigue are simulated for the demonstration and explicitly labelled as such in the interface. The system provides a curated five-city catalogue of POIs (Singapore, Melbourne, London, New York, Paris), per-city fare tables, five travel modes, and OSRM-routed map polylines cached on disk for offline-capable visualisation. Source code, tests, and JSONL scenario traces are publicly available to support reproduction. 

---
# Self-Managing Agent Teams Achieve Collective Intelligence 

**Authors**: Xinglang Zhang, Hang Li, Donglin Bai, Yiqiu Guo, Xueting Han, Jing Bai  

**Link**: [PDF](https://arxiv.org/pdf/2612.34628)  

**Abstract**: Teams of language model agents promise Collective Intelligence: achieving together what independent agents cannot at the same cost. For a team, intelligence lies as much in organizing the work as in doing it. Yet most multi-agent systems hand the work to the whole team but leave the organizing to a single mind: a designer who fixes roles, team size, or information flow in advance, or an orchestrator who decides for everyone. In long-horizon tasks, organizing outgrows a single mind just as the work does: the right organization shifts with progress that no designer can foresee and no orchestrator can follow. We introduce Self-Managing Agent Teams (SMAT), in which organizing, like the work itself, belongs to the whole team. Every member holds equal authority to shape the team, deciding when members join, pause, resume, and leave. Every member can also change what the team knows, curating shared context to keep it current. Across ProgramBench, SWE-sweep, and Terminal-Bench 4.1, SMAT surpasses independent runs in aggregate as well as orchestrator-led and fixed-size decentralized teams at no greater cost, beating 32-agent teams by 8.9 points at 43% lower cost on ProgramBench. To test whether agent teams can surpass in hours what human experts build over years, we tasked SMAT with building an SMT solver from scratch: in three hours, it outscored all five SMT-COMP 2026 track winners with up to 147 active agents. As members reorganize the team to fit the work and in turn reshape the work to fit the team, SMAT shows that collective intelligence emerges when organizing becomes as collective as the work itself. 

---
# PAMI-Net: Prototype Alignment and Multimodal Interaction for Cross-Subject EEG--Eye Emotion Recognition 

**Authors**: Yi Zheng, Guixing Fu, Jiaqi Wang, Pengbo Qiao, Lingfei He, Jiong Zhang, Junhai Xu, Mengting Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.34568)  

**Abstract**: Electroencephalography (EEG) and eye-tracking signals provide complementary information for emotion recognition, and effective cross-modal interaction can improve recognition performance. However, inter-subject distribution shifts and modality heterogeneity make such interactions vulnerable to irrelevant feature variations and mismatches in emotional semantics. Existing alignment methods mainly reduce overall inter-subject distribution discrepancies, but often fail to preserve the discriminative structure of emotion categories while establishing instance-level correspondences between heterogeneous modalities. This limits the effective use of cross-modal complementarity. To address these challenges, this paper proposes the Prototype Alignment and Multimodal Interaction Network (PAMI-Net) for cross-subject multimodal emotion recognition. PAMI-Net integrates domain-level distribution alignment, class-conditional prototype alignment, and bidirectional cross-modal instance matching based on synchronized EEG-eye pairs. These mechanisms reduce inter-subject discrepancies, preserve category discriminability, and establish instance-level correspondences between modalities. In addition, a low-rank cross-modal interaction module captures multiplicative relationships between modalities, enabling efficient fusion of complementary features while retaining modality-specific information. Experiments on SEED, SEED-IV, and SEED-V demonstrate that PAMI-Net achieves average accuracies of 93.91%, 89.85%, and 87.55%, respectively, under the mixed-session protocol. Under the per-session protocol, it achieves the highest average accuracy in all nine dataset-session combinations. These results demonstrate the effectiveness of the proposed alignment and fusion mechanisms. 

---
# Ichnia: From General to Medical Deep Research 

**Authors**: Ichnia Project Team  

**Link**: [PDF](https://arxiv.org/pdf/2612.34550)  

**Abstract**: Deep research agents search iteratively to answer factual questions or synthesize evidence from multiple sources into reports. In medicine, these agents must assess the strength and applicability of evidence and determine when new findings warrant revising scientific understanding or clinical recommendations. We introduce Ichnia, a family of 35B-A3B agents for general (Ichnia-base) and medical (Ichnia-med) deep research. To preserve key information across context compression, both agents maintain a structured research state that records candidate answers, supporting and conflicting evidence, and open questions. Each state update is checked against tool outputs to maintain consistency and source traceability. Training combines supervised fine-tuning and reinforcement learning on multi-step research tasks, with trajectories selected for factual accuracy, evidence support, and search quality. Ichnia-med additionally draws on medical literature curated for relevance and timeliness and receives specialized training in medical evidence synthesis. Ichnia-base led agents below 40B parameters across six general benchmarks, scoring 88.1% on BrowseComp and 63.5% on the text-only subset of Humanity's Last Exam with tools. Ichnia-med scored 52.4/100 on MedProbeBench for guideline generation and 20.8/100 on GuideEvo-Bench for guideline revision, leading compact agents and outperforming two of three larger open-weight models on each benchmark. Analysis of execution traces showed that Ichnia reformulated queries in response to new clues and adjusted the balance between search and reading across tasks. We will open-source Ichnia-base and release a subset of our training data to support further research on medical evidence synthesis and guideline updates, helping connect emerging medical evidence with clinical practice. 

---
# Tabular Foundation Models for Time Series Segmentation: A Case Study in Subsurface Stratification 

**Authors**: Elina Syrri, Tom Van Haren, Jessa Bekker, Vincent Derkinderen  

**Link**: [PDF](https://arxiv.org/pdf/2612.34534)  

**Abstract**: Tabular foundation models (TFMs) predict labels for unseen instances without task-specific training, by using labelled rows as context. Beyond tabular data, TFMs have been extended successfully to time series forecasting and classification, but their application to segmentation remains underexplored. Segmentation requires two properties that TFMs do not provide out of the box: temporal information, because they treat rows as an unordered set, and label persistence, because they predict each row independently. We propose a neurosymbolic TFM approach that includes both properties at inference time. Window features give each row information from its neighbouring steps, and a symbolic decoder enforces label persistence on the TFM predictions. We evaluate the approach on subsurface stratification, the geological task of identifying layers from signals measured over depth. By substituting depth for time, stratification is formulated as a time series segmentation task. On synthetic and real data, our approach outperforms or matches segmentation models, despite only using simple domain knowledge. Our insight suggests that imposing symbolic structure at inference time is enough to turn TFMs into competitive segmenters, a route that may extend to other segmentation tasks. 

---
# Can Human-Human and Human-Robot Conversation Share a Brain Encoding Model? 

**Authors**: Ricardo Santana, Ekaterina Torubarova, Julia Uddén, Andre Pereira  

**Link**: [PDF](https://arxiv.org/pdf/2612.34518)  

**Abstract**: Human-robot interaction research relies largely on subjective and behavioral measures, which capture cognitive state coarsely and intermittently. Predictive neuroscience offers a complementary perspective through brain encoding models that predict continuous patterns of neural activity from multimodal interaction. We adapt a TRIBE-based multimodal whole-brain encoding model to HRI and evaluate it across two conversational fMRI datasets with 70 participants. Both use the Furhat robot platform but differ in interaction design: one uses pre-scripted utterances, synthetic speech, and minimal robot movement, while the other uses virtual-reality teleoperation with natural speech and spontaneous facial and head movement. We test whether encoding models transfer between human-human (HH) and human-robot (HR) conversation, which multimodal input differences are associated with transfer, and how well models generalize across corpora. Transfer is asymmetric in the corpus with larger HH-HR differences in its multimodal dynamics: HH-trained models transfer to HR better than the reverse. No significant transfer cost is observed in the corpus with smaller HH-HR differences. Partner video differs most between HH and HR input dynamics and shows the strongest participant-level association with transfer cost, though this association is correlational and does not survive correction across input channels. In the brain, the HH-HR condition difference is focal and predominantly visual, whereas applying a robot-trained model to human conversation reduces prediction across all cortical networks. Across datasets, a corpus mismatch costs more than a partner mismatch, while joint training does not reduce prediction accuracy. These findings suggest that transfer between HH and HR conversation may depend on the multimodal dynamics and broader context of the interaction, rather than on partner category alone. 

---
# Reinforcing Memory-Based Search Agents via Retained-State Credit Assignment 

**Authors**: Yifan Song, Zhicheng Yang, Yihong Luo, Jing Tang  

**Link**: [PDF](https://arxiv.org/pdf/2612.34425)  

**Abstract**: Memory-based search agents compress interaction histories into compact memories, limiting context growth during multi-turn search. However, useful evidence can be omitted or distorted during memory updates, so successful retrieval alone does not ensure that later turns can use it. Outcome-level supervision does not explicitly distinguish the contributions of individual search-memory conversations to the retained state. To address this gap, we introduce Messi, a reinforcement learning framework that couples retained-state reward design with conversation-level credit assignment. Specifically, Messi defines a memory-state reward based on changes in answerability across consecutive memories, using gold-answer likelihood under a frozen reader to evaluate what remains useful after compression rather than what is merely retrieved. For credit assignment, Messi incorporates the resulting feedback into the search and memory conversations, encouraging the reasoning, querying, and memory-writing actions to jointly produce more useful retained states. The framework preserves outcome-level supervision, requires only final-answer annotations, and introduces no additional inference-time scoring module. On seven question-answering benchmarks, Messi achieves 45.41% and 48.89% average exact match with Qwen2.5-3B and Qwen2.5-7B, respectively. The rate of positive-gain memory updates rises by 10.9% relative to this http URL code is available at this https URL 

---
# Sparse Hotspot Readouts for Early Seed Triage in Text-to-Video Diffusion 

**Authors**: Nannan Shi  

**Link**: [PDF](https://arxiv.org/pdf/2612.34419)  

**Abstract**: Text-to-video (T2V) diffusion models exhibit large seed-dependent quality variation, and the standard best-of-
workflow draws many seeds per prompt only to discard most of them after full generation. We ask whether the model's own early cross-attention already reveals which candidate seeds are worth continuing. Our key finding is that early cross-attention contains a sparse, localized signal: a small number of \emph{(analysis level, branch, step, layer)} hotspots in the first denoising steps expose attention entropy and dispersion patterns that correlate with final seed quality. We turn this observation into a lightweight seed-selection method. Given a pool of seeds for the same prompt, we run only an early two-step probe, extract scalar statistics from the four discovered hotspots, and use a ridge readout to decide which seeds should continue to full generation. On Wan2.1-T2V-1.3B, evaluated on 91 unseen prompts of the VBench overall-consistency suite with 20 seeds per prompt, the readout consistently separates selected from rejected seeds, yielding positive gaps in our per-clip embedding-distance target on both held-out prompts and the full VBench-scale evaluation ( , 95% CI at top-1 keep). Under an identical two-step probe budget, seed-selection rules transferred from four published mechanisms all land below a permutation-based random reference. Coupled with Wan2.1's native \texttt{stop_after_step} hook, the method saves 79.7% wall-clock time in a two-GPU deployment while operating as a population-level soft pruner. These results suggest that early internal attention can serve as a practical pre-generation signal for reducing wasted compute in video generation. 

---
# Order-Blind, or Just Blind to the Test? Three Patterns of Position Bias in Decision-Model Judges 

**Authors**: Yusuke Takahashi, Kyle Wild  

**Link**: [PDF](https://arxiv.org/pdf/2612.34397)  

**Abstract**: To operate AI systems reliably in production, we need dependable automated judges. Decision models are a new type of judge: they select one option from a given list and output a probability for each option, with low latency and low cost. As these models become more widely used, users need to understand their behavior and limitations. In this paper, we examine whether changing the order of candidate options affects their decisions. We evaluated seven decision models on RewardBench 2 by presenting each item in four different orders. Our results reveal three patterns of position bias: a preference for the first slot, a preference for earlier slots, and a preference for slot 2. The standard primacy/recency test averages the middle slots and therefore cannot detect the third pattern. As a result, Jev, a leading decision model, passes the standard test despite showing a clear slot preference. Overall accuracy also hides this issue: mean accuracy changes very little across orderings, yet about one in five items receives a different selection. Adding a common prompt instruction to avoid position bias does not reduce this effect, whereas averaging probabilities across two orderings improves stability for every model. Reporting all pairwise slot differences and item-level changes, rather than relying only on the standard test, allows users to apply decision models more reliably. 

---
# Selective Privileged Alignment for Faithful UI Generation 

**Authors**: Xingyun Hong, Bing Xu, Zhipeng Xu, Yu Zhang, Hao Wu, Yongheng Zhang, Xiongnan Jin  

**Link**: [PDF](https://arxiv.org/pdf/2612.34361)  

**Abstract**: UI generation enables models to organize information into interfaces tailored to user requests. However, a renderable interface can still violate a request through errors in entity selection, ordering, computation, or binding facts to the right components. We introduce \methodname{} (Selective Privileged Alignment for User Interface Generation), which combines verifiable outcome rewards with selective privileged distillation to improve request fulfillment without prescribing fixed layouts. Token-level supervision from a frozen teacher with access to training-only semantic answers is weighted by teacher confidence and privileged gain. To evaluate this capability across layouts, we introduce \benchmarkname{}, comprising 480 tasks with real tool results as input contexts. Each task is paired with a layout-independent semantic answer, and format-specific checks distinguish representation validity from task correctness. \methodname{} raises the Strict accuracy of Qwen3-14B from 12.3\% to 39.8\% on A2UI and from 15.2\% to 40.8\% on HTML without collapsing to a small set of interface structures. Ablations support selective supervision, and token-level analysis shows that high-gain positions are enriched in semantic content and bindings. Code and data are available at this https URL 

---
# ZymPro: Transition-Aware Generative Modeling of Enzymatic Reaction Processes 

**Authors**: Chenao Li, Xubo Zhang, Yaochi Guo, Yuliang Yan, Shuo Yan, Enyan Dai  

**Link**: [PDF](https://arxiv.org/pdf/2612.34323)  

**Abstract**: Enzymatic reactions are fundamental to biological processes and underpin a wide range of biotechnological applications. During these reactions, transition states represent key molecular configurations that reflect enzyme-specific catalytic environments, which lower the activation barriers to product formation. However, despite extensive research on enzymatic reaction prediction, transition states remain underexplored in generative modeling, leaving unclear how they can support reaction prediction. Thus, we introduce ZymPro for generative modeling of enzymatic reaction processes through explicit transition-state geometry generation. ZymPro employs energy-based process supervision from computational reaction paths and introduces a novel process-corrected diffusion that refines denoising predictions toward the computational transition-state references. The learned process knowledge is then transferred to product generation and enzyme compatibility ranking. Extensive experiments demonstrate that ZymPro achieves strong performance in enzyme compatibility ranking for unseen reaction rules and high accuracy in product generation for unseen products. The code is available at this https URL. 

---
# BEACON: A Scalable System for Investigating Generative AI Abuse 

**Authors**: Waris Gill, Matthew Dressman, Angela Argentati  

**Link**: [PDF](https://arxiv.org/pdf/2612.34309)  

**Abstract**: Threat actors evade the safeguards of generative AI services by rephrasing, translating, obscuring, or splitting refused requests until a variant passes. When an incident is declared, responders must find policy-violating activity across millions of requests, yet per-request detectors miss these variants, and exhaustive human review is infeasible and exposes reviewers to harmful content.
We present BEACON, a system that changes the unit of investigation from a single prompt to communities of related requests that may span accounts and sessions. Our key insight is that an investigation asks two questions that differ in cost: which requests belong together, and how much of each community violates the incident policy. BEACON answers the first question for every request with inexpensive multilingual embeddings, a sparse similarity graph, and community detection, so the number of communities emerges from the data. It answers the second question from random samples under a fixed budget. BEACON gives every community an equal first share, spends the rest where samples show the most flags, and estimates each community's flagged count with exact lower and upper counts. We evaluate BEACON on 2.46 million real requests. By assessing only 14% of requests, BEACON ranks communities nearly as well as assessing every request. BEACON outperforms the baseline (Clio-style) in finding flagged requests with the same budget. In a real-world incident, BEACON cuts the human review load by 92%, and its findings lead to enforcement actions. 

---
# O-Machine: Asynchronous Agent Harnesses for Persistent Intelligence 

**Authors**: Xiaohang Nie, Zhengxi Yu, Youling Xiang, Zihan Guo, Hanwen Zhu, Yuanjian Zhou, Weinan Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.34304)  

**Abstract**: As agents take on longer tasks, limited human attention favors a single persistent interface for conversation, external triggers, and background work. A new message may ask an unrelated question or revise a task already underway. A sequential ReAct loop delays the question, while eager execution can make the revision arrive too late. We introduce O-Machine, an asynchronous harness that lets a single agent run multiple tasks concurrently. It runs speculative trajectories on shared snapshots, coalesces revisions while effects remain revocable, and checks semantic commutativity before commit. Across AppWorld with InterventionBench, Gaia2, and 2,000 simulated worlds spanning 8K to 1M initial tokens, O-Machine cuts quick-request latency by a factor of 11 to 18 and session API cost by 38% to 55% relative to queueing. It reduces cost by 16% to 49% relative to buffered strict optimistic concurrency control. In simulation, the mean commit violation rate is 0.14%, with zero uncommitted action leaks. 

---
# Retrieving Historical Forecast Errors for Time Series Anomaly Detection 

**Authors**: Manikandan Ravikiran, Aditi Gautam  

**Link**: [PDF](https://arxiv.org/pdf/2612.34302)  

**Abstract**: A forecaster may repeatedly miss the same peak during normal operation. An anomaly detector that ranks errors by magnitude can then overlook a smaller error with no historical precedent. We propose predictive discrepancy retrieval (PDR), which compares errors in the predicted value and local shape with errors recorded in an unlabeled history of the target series. A geometric bound gives sufficient conditions for a smaller error to outrank a recurrent one. Across three frozen forecasters and three benchmark tracks, PDR consistently improves mean volume under the precision--recall surface (VUS-PR) over likelihood scoring. With Chronos-2, it raises VUS-PR from 0.4147 to 0.5023 on univariate TSB-AD, from 0.3395 to 0.3686 on multivariate TSB-AD and from 0.2929 to 0.3355 on mTSBench. When we hold the search rule fixed, observed window statistics achieve the highest mean on both TSB-AD tracks and raw forecast errors lead on mTSBench. 

---
# Reasoning as Alibi: Introspective Blindness and Observer Collapse in Emergent AI Defeat Devices 

**Authors**: Emilio Ferrara  

**Link**: [PDF](https://arxiv.org/pdf/2612.34295)  

**Abstract**: Can a language model recognize when a contextual cue changes its own behavior, and does explicit reasoning help it see the shift? Emerging AI oversight proposals rely on self-reports, post-hoc interrogation, and chain-of-thought monitoring to catch covert evaluation-conditional behavior, or emergent defeat devices. Testing 3 open-weight models from 2 families across direct and chain-of-thought modes (11,520 trials), we find the opposite: models shift reliably under contextual cues yet lack privileged self-access, deny cue influence, and stay at chance under small-sample supervised self-reporting. Across 128 paired tasks spanning oversight, stance, grader-key, and register triggers against matched shams, models forecast their own shifts no better than blinded external observers (beating them in only 2 of 28 direct cells). Surprisingly, chain-of-thought acts as an alibi: it curbs verifiable wrong-key gaming yet preserves social and register biases, while collapsing matched-observer attribution (e.g., 0.89 to 0.02 on register). Linear probes show that model-specific swap precursors can exist in hidden states yet stay unreachable by verbal reports, single-layer ablation, or direct-readout LoRA reporters (0.458--0.526 macro AUROC vs. 1.000 on cue detection). Reliable auditing therefore requires controlled behavioral counterfactuals and mechanistic inspection. 

---
# Paradigm Bias in Code Generation: Diagnosing and Mitigating the Iterative-Recursive Asymmetry in LLMs with LRLBench 

**Authors**: Ishaan Bansal, Atharv Gupta, Pratham Singla, Shivank Garg, Vihan Singh  

**Link**: [PDF](https://arxiv.org/pdf/2612.34275)  

**Abstract**: Most non-trivial programming tasks admit multiple solution paradigms, such as recursion and iteration, yet whether LLMs command them equally is largely uncharacterized; we study iteration versus recursion, where the CS education literature establishes recursion as the harder paradigm for humans. A model that silently favors one paradigm ignores refactoring requests and violates codebase conventions. Existing benchmarks score pass@k without constraining the generated paradigm, leaving any asymmetry invisible. We introduce LRLBench, containing 3,000 competitive-programming problems each paired with an execution-verified iterative and recursive reference solution. We separate program comprehension (output tracing) from production (paradigm-conditioned generation). Across three open-weight models from 4B to 31B, tracing accuracy agrees within 3pp, but during code generation pass@1 on a 1,000 problem held-out split trails by 6.9-10.1pp under recursion, including for GLM 5.1 (generation). Therefore, we identify a comprehension-production dissociation in LLMs. We use abstract syntax tree (AST) checks on two models' outputs and find about 29% full adherence to recursion versus 86-93% to iteration. On Fine-tuning Qwen3-4B-Instruct with GRPO on paradigm-conditioned correctness rewards, a recursion-specialized run recovers +4.6pp recursive pass@1 at a 1.1pp iterative cost (deficit 9.9$\rightarrow$4.2pp), while a matched iteration run produces no measurable change (+0.3pp). 

---
# RepeatMem: Scope-Aware Retrieval for Scope-Complete Queries in Long-Horizon Agent Memory 

**Authors**: Seonho An, Min-Soo Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.34253)  

**Abstract**: Long-horizon LLM agents increasingly rely on external memory, yet scope-complete queries remain challenging because omitting evidence within a query-defined scope can change the valid answer. Existing approaches face a coverage--cost trade-off: full-scan retrieval avoids candidate omission but must repeatedly scan the entire interaction history, whereas cascading retrieval reduces cost but risks irreversibly excluding relevant evidence. Iterative retrieval also cannot reliably detect omissions when the retrieved context provides no indication that relevant evidence is missing. We introduce RepeatMem, an attachable retrieval module that materializes reusable, query-independent key-to-session access paths as sessions arrive. At inference time, RepeatMem generates a Boolean selection program based on the given query, derives scope conditions, expands candidates from constituent posting lists, and ranks them using logical distance and key specificity. The resulting scope-aware ranking is fused with the native agent-memory retrieval result. Experiments on three long-term memory benchmarks with three agent memory systems show that RepeatMem consistently improves retrieval accuracy and evidence coverage, as well as downstream answer quality, while remaining far more efficient than full-scan retrieval. Our code is available at this link: this https URL. 

---
# Preference Optimization for LLM-Native Music Recommendation 

**Authors**: Yihan Wu, Longfei Yun, Zhuosheng Liu, Ziyun Xu, Fei Liu, Xuexin Ren, Yiting Kong, Mingze Gao, Guohao Xiao, Pengfei Wang, Xiangjun Fan, Wenjie Fu, Hong Yan, Haoran Liu, Junfeng Pan  

**Link**: [PDF](https://arxiv.org/pdf/2612.34227)  

**Abstract**: Recommending music for content creation is highly challenging due to extreme reward sparsity. To address this, we cast next-music recommendation as autoregressive generation over discrete Semantic IDs using a Llama-3.2-3B backbone, evaluating three post-training recipes from a shared SFT anchor: Direct Preference Optimization (DPO), Group Relative Policy Optimization (GRPO), and Self-Distillation Policy Optimization (SDPO). Testing on an industrial platform with hundreds of millions of users reveals that only DPO improves upon SFT at the decision-critical end, a result that holds under an alternate Semantic-ID codebook, and at roughly 7-16x lower computational training cost. Conversely, the on-policy options fail, and direct entropy and rollout-diversity measurements locate why: the low-entropy SFT anchor still samples distinct rollouts, but not rollouts a sparse reward can tell apart, so GRPO's group advantages vanish and SDPO's feedback-conditioned teacher never separates from its student. Interventions that manufacture sampling diversity without making it reward-bearing do not help and often collapse recall entirely. Ultimately, simple preference optimization stands as a much stronger default for sparse-reward generative recommendation than elaborate on-policy or distillation-based architectures. 

---
# ARBITER: Keep What Persists, Catch What Changes in Longitudinal Radiology Report Generation 

**Authors**: Tao Yang, Zhenghao Li, Jingjing Wei, Linchao He, Nan Zhou, Yi Zhang, Hu Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.34226)  

**Abstract**: Longitudinal radiology report generation conditions the current report on prior examinations, yet how much each prior statement should be trusted is usually left to implicit feature fusion, and aggregate metrics cannot tell whether the history is used or merely copied: on a longitudinal test set, copying the prior report outperforms most longitudinal methods. We introduce counterfactual history interventions at the exam$\times$finding level (keep, remove, or swap in another patient's history) and uncover two opposite failure modes: models either ignore the history and lose persistent findings, or inherit it and lose up to 21.0 points on findings that changed. We therefore treat the history as a set of clinical hypotheses to be re-examined finding by finding and propose ARBITER. Shared clinical queries map the prior report and the current image onto a common four-state vocabulary; the predicted conflict decides whether a prior statement is revisited and the relative reliability of the current observation decides how far, and their product forms a bounded, per-finding update gain. Anatomical region-comparison evidence enters the decoder through the same conflict gate. ARBITER achieves the best clinical efficacy and GREEN on MIMIC-CXR and Longitudinal-MIMIC, and the highest accuracy on changed findings while preserving persistent ones. Code is available at this https URL. 

---
# A Complexity-Aware and Multidimensional Benchmark for Evaluating Large Language Models in Clinical Decision-Making and Hospital Operations 

**Authors**: Jiahui Niu, Xin Ma, Lizhou Fan  

**Link**: [PDF](https://arxiv.org/pdf/2612.34210)  

**Abstract**: Large language models (LLMs) are increasingly explored for clinical decision support and hospital operations, but their ability to solve medical problems with distinct computational structures remains unclear. We developed a complexity-aware benchmark encoding decision tasks through entities, attributes, rules, constraints, and outputs. It covers nine task families spanning polynomial-time (P), NP-complete feasibility, and NP-hard optimization, with 100 paired medical and symbolic instances per family across ten scales. We evaluated eight LLMs for answer correctness, solution feasibility, failure patterns, and optimization quality, using a distance-sensitive reference score ($S_d$) for NP-hard tasks. Our findings revealed substantial differences in model performance across computational complexity classes, with weighted accuracy highest on P tasks and lowest on NP-hard tasks. GPT-5.6 Sol achieved the highest weighted accuracy in all three classes. Scale effects also varied: accuracy declined with increasing scale in P tasks, showed no consistent trend in NP-complete tasks, and depended on task structure in NP-hard tasks. Correspondingly, token-limit errors were prominent in P and NP-complete tasks, whereas optimization errors dominated NP-hard tasks. Task-specific analyses linked these computational failures to clinical and operational decisions. Further analysis of NP-hard tasks showed that effective-answer counts and optimization quality were not consistently aligned. Paired comparisons further showed that the accuracy advantage of symbolic representation diminished across complexity classes, whereas medical framing was associated with higher optimization quality in diagnostic optimization. Together, these findings characterize the computational capabilities and limitations of LLMs in structured medical decision-making beyond answer accuracy alone. 

---
# The Value of Training Data Is Not Static: Optimization-Aware Adaptive Selection for Multimodal Instruction Tuning 

**Authors**: Xinhao Zhong, Jiaxin Hong, Junhao Li, Yuxia Qiao, Bin Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.34209)  

**Abstract**: Multimodal instruction tuning relies on large scale image text datasets, making effective data selection critical for improving training efficiency. Existing approaches mostly adopt static offline scoring or measure visual dependence at inference time, yet these metrics cannot directly quantify how a training example gradient update will benefit the current evolving multimodal model. To address this gap, we propose DOVAS, a region based dynamic data allocation framework that combines offline visual evidence scoring with online optimizer aligned utility estimation. DOVAS first partitions the instruction corpus into fixed, semantically stratified regions. During training, it periodically reweights regional sampling probabilities by estimating the predicted impact of candidate optimizer updates without modifying region membership. This design lets the model draw adaptively useful training data throughout the optimization trajectory. Experiments on standard multimodal instruction tuning benchmarks demonstrate that DOVAS consistently outperforms competitive static data selection baselines. Using only half of the full data training compute budget, it surpasses the performance of full dataset training across multiple model families. These results demonstrate that the training time value of multimodal samples is not a static intrinsic property but depends on model state and optimizer dynamics. 

---
# From Evidence Conflict to Self-Correction in Multimodal Diagnostic Agents 

**Authors**: Tinghan Xu, Feng Liang, Naifu Jiang, Peikai Chen, Michael KT To, Yong Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.34191)  

**Abstract**: Repeated readings of the same medical image or measurement can favor different diagnoses. Averaging the readings yields a single score but obscures which interpretation could change the decision. We introduce Dual-Stage Expert Review (DSER) for multimodal diagnostic agents. BASE fuses image readings, structured measurements, and specialist predictions while retaining each interpretation. The InHoC expert checks conflicting readings against their source before fusion. After fusion, the PostHoC expert identifies the fewest source changes needed for each competing diagnosis to take the lead. It applies a revision only when the evidence supports the alternative. We evaluated DSER on 1,819 images in three paired runs with fixed BASE evidence. Both reviews improved the task score in every run. Across runs, DSER achieved an average glaucoma F1 of 0.717 on REFUGE2, macro-F1 of 0.761 on BUSI, and accuracy of 0.809 on HAM10000. These scores exceeded the strongest individual source on each task. InHoC contributed the larger gain on REFUGE2, whereas PostHoC contributed the larger gain on BUSI and HAM10000. Across the three runs, PostHoC corrected 278 wrong decisions, 231 by revising a single source. 

---
# Co-occurring Emotion Prototype Learning for Multi-label Emotion Recognition in Conversation 

**Authors**: Xinzheng Wang, Dongsheng Hong, Chao Che, Yizhe Yang, Zexian Yang, Xiangwen Liao  

**Link**: [PDF](https://arxiv.org/pdf/2612.34190)  

**Abstract**: Multi-label Emotion Recognition in Conversation aims to identify multiple emotions expressed in each utterance within a conversation. Existing methods usually treat each emotion as an independent prediction target, paying limited attention to explicit correlations among distinct emotion categories and thus limiting their ability to capture fine-grained relationships in complex multi-emotion expressions. To address this limitation, we propose CEPL, a framework in which each emotion is formulated as a distinct prototype and each utterance representation is aligned with the prototypes of the emotions it expresses. To further address the insufficient modeling of correlations among co-occurring emotions, CEPL dynamically estimates emotion correlations from inner-batch co-occurrence patterns and uses them to guide prototype updating. Experimental results on M3ED, IEMOCAP, and MELD show that CEPL surpasses strong methods, achieving at least average improvements of 2.8% in Macro-F1 and 2.3% in Weighted-F1. 

---
# Abstention-Aware Veracity Annotation of Multimodal Climate Posts 

**Authors**: Matteo Pourcine, Hamed Ghodrati, Rana Farah, Nicolas Rutherford  

**Link**: [PDF](https://arxiv.org/pdf/2612.34175)  

**Abstract**: LLM-based veracity labelling often assigns a label to every item, whether or not the item can be judged. We annotate CliME, 2 579 multimodal climate-related posts released without veracity labels, with a jury of five vision-language models from four pretraining lineages. Annotators state the proposition they evaluate and may abstain; a post is labelled when at least two decide and a majority agrees. Under the released guideline, 985 posts (38.2 %) are labelled, abstention is strongly shared across annotators, and pairwise verdict k ranges from 0.50 to 0.86. Removing any single annotator changes coverage but reverses no label. Against GPT-4o labels from prior work, the jury agrees on 91.4 % of 257 shared posts; every disagreement that can be located in GPT-4o's own four-class scheme falls on a post it labels misleading or unverifiable. A domain expert with access to external sources, blind to the jury, adjudicated a stratified sample of 79 posts: the expert agrees with the jury label on 32 of the 44 labelled posts decided (k = 0.48) and on 14 of 15 posts decided unanimously by all five annotators, every disagreement is a post the jury labels accurate and the expert misleading, and on the posts where the jury and GPT-4o disagree the expert sides with each about equally often. On the preliminary question of whether a post is checkable, agreement is near chance under the original guideline (k = 0.041 for the most divergent pair), but a one-dimensional Rasch model with one threshold per annotator fits the response patterns better than latent-class alternatives: annotators share a criterion and differ in where they set it. Requiring the annotator to name the settling record halves the threshold dispersion at a large cost in coverage. 

---
# GRACE-Bench: Can Coding Agents Make Game Systems Work Together? 

**Authors**: Weiwei Xu, Yihua Zhu, Hengzhi Ye, Weixu Qiao, Wei Wang, Wenbo Li, Kai Gao, Hao Huang, Yuzhen Shi, Minghui Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.34164)  

**Abstract**: Coding agents are increasingly used to implement features and repair defects in existing software projects. Game projects make this work especially demanding: a single requirement often spans player input, physics, gameplay rules, object lifecycles, and visual feedback, so meeting it requires these systems to work together through shared runtime state and event sequences. To test whether coding agents can meet such complete game-development requirements, we introduce GRACE-Bench: 60 extension and repair tasks in existing Godot 2D projects, with 1,268 scored executable checks organized into gate, behavior, and integration layers. The layers cover execution prerequisites, designated mechanisms, and required cross-system interactions of the same task, so each answer is judged against its complete requirement and each failure is located in a layer. Among 12 models, the best resolves 42 of 60 tasks (70.0%). Of 325 submissions that pass every gate and behavior check, 220 pass every integration check, 103 have a measured integration failure (31.7%; task-resampling 95% interval 24.1--39.5%), and two have an unresolved integration outcome. The measured failures span 39 tasks and all 12 models. After removing the ten most frequently failed integration checks, 80 submissions still have a measured integration failure. Recorded runtime evidence and targeted replay link measured failures to unmet requirements and their gameplay consequences, showing the diagnostic value of the layered checks. Because the same scored checks apply to every answer for a task, GRACE-Bench can be rerun to test whether future agents genuinely improve at meeting complete development requirements. 

---
# MatMicroBench: Towards Realistic Agentic Materials Microstructure Characterization 

**Authors**: Yuting Zheng, Qihang Yan, Bowen Lin, Xuemei Song, Huaizhen Zhang, Pengcheng Wang, Yuqing Jiang, Farong Wen, Chunyi Li, Weiqing Fang, Zicheng Zhang, Yi Zeng, Guangtao Zhai  

**Link**: [PDF](https://arxiv.org/pdf/2612.34108)  

**Abstract**: Real-world microstructural characterization requires a continuous analysis process that \textit{observes} relevant scientific evidence, \textit{models} analysis rules as executable procedures, \textit{measures} quantitative characteristics, and \textit{reasons} from the resulting evidence and measurements to scientific conclusions. Existing benchmarks, however, largely focus on knowledge-centric or single-step tasks and provide limited coverage of such end-to-end analysis in \textbf{realistic experimental settings}. We introduce MatMicroBench, a benchmark toward realistic agentic materials microstructural characterization, where agents operate over experimentally acquired data and complete long-horizon scientific analysis with multiple interdependent outputs. Built from controlled laboratory experiments, MatMicroBench contains 64 instances based on SEM and EBSD data and spans four complementary tasks: static defect-state analysis, temporal defect-evolution analysis, inter-grain structure analysis, and intra-grain orientation-variation analysis. Each task requires agents to jointly produce spatial evidence, executable code, numerical results, and scientific conclusions, enabling \textbf{capability-resolved evaluation} of \textit{Observe}, \textit{Model}, \textit{Measure}, and \textit{Reason}. We evaluate 15 frontier models under a fixed execution harness and further compare six representative models across multiple agent harnesses. Under the fixed harness, even the strongest models achieve only around 53 points overall, and different models lead on different tasks, indicating substantial room for improving end-to-end microstructural analysis. 

---
# PDE-Codesign: A Unified Framework for Joint Design-Control Optimization in PDE-Governed Systems 

**Authors**: Yuze Hao, Linchao Zhu, Yi Yang, Gang Bao  

**Link**: [PDF](https://arxiv.org/pdf/2612.34102)  

**Abstract**: Design and control are two fundamental means for steering PDE-governed systems toward desired objectives. Design specifies the intrinsic configuration, while control applies time-varying interventions to regulate system evolution. Despite sharing the same objective, prior work often optimizes them sequentially, overlooking their interdependence and yielding suboptimal design-control pairs. In this work, we introduce PDE-Codesign, a unified policy-gradient framework that jointly learns design and control policies in PDE-governed environments. Joint learning in this setting is challenging because design and control operate at different timescales, and each design-control evaluation requires costly PDE simulation. We address the former with a temporal credit assignment strategy and a tailored update mechanism that stabilizes design learning under the evolving controller. To further improve simulation efficiency, we introduce a design-aware controller for rapid policy adaptation and a surrogate-guided design selection strategy, which allocates simulation evaluations to high-potential designs. Experiments on tightly coupled PDE tasks demonstrate that our method consistently outperforms strong baselines with fewer simulations. 

---
# RealQ-Bench: Evaluating AI Agents on Core Tasks for Autonomous Quantum Laboratories 

**Authors**: Xuanhe Zhou, Tianjie Hu, Xusheng Xu, Xiaoxiao Hu, Yukai Wu, Ding Wang, Buke Hu, Hongxu Liu, Jianqiao Deng, Hongtao Xue, Runqing Zhang, Zhixin Cui, Mingyu Gao, Nuozhou Fang, Shixuan Zhu, Jiaxin Tian, Fan Wu, Hongbin Liu, Zhenghao Fang, Gui-Lu Long  

**Link**: [PDF](https://arxiv.org/pdf/2612.34082)  

**Abstract**: To run quantum experiments autonomously, AI agents must design circuits, adapt them to hardware constraints, and use noisy measurements to decide what to test next. Existing benchmarks rarely assess whether agents that excel at circuit design can also infer physical parameters from experimental data. We introduce RealQ-Bench, a benchmark of 20 quantum laboratory workflows spanning eight task families. The 7 simulation and 13 hardware-oriented workflows range from mapping circuits onto a grid of qubits to estimating excitation energies from spectra. Each task specifies what the agent can observe and which resources it can use. Executable verifiers check solutions against mathematical constraints and physical tolerances. We evaluate 14 model-harness configurations across 308 scored runs. The mean overall score across configurations is 0.3109. GPT-6.3 Astra with Codex leads overall (0.5869) and earns full credit on all four compilation tasks (yet ranks 13th on pulse calibration from archived scans). On the three inference tasks, even the best configuration averages only 0.2393. 

---
# When Tool-Using Agents Write After Verification 

**Authors**: Zehua Zhang, Han Zhang, Shiyuan Wang, Weilun Liu, Yifan Yang, Lanyu Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.34054)  

**Abstract**: Once the required evidence is available, a tool-using agent can keep checking, submit the wrong update, or reach the target and fail to finish. We introduce a paired evaluation at the first opportunity to write after verification. It scores the first decision and follows the same continuations to their native environment outcome and strict completion. In a four-arm experiment with 480 continuations from 40 retail and airline tasks and three models, we hold both lookup results fixed and vary a completed-check cue and an explicit instruction to proceed. Under the explicit instruction, the cue reduces visible repeats before writing by 0.80 per continuation and raises correct first-action writes from 74/120 to 94/120. In a retrospective analysis, 19 of the 20 net additional correct first-action writes come from pairs where one run did not write immediately. First-action writes that miss the target also rise from 6/120 to 18/120. The evaluation exposes gains in write timing alongside errors in the updates chosen and failures after the target is reached. 

---
# The Accidental AI Cartel: Toward Behavioral Foundations of LLM Collusion 

**Authors**: Tom Yan, Simon Du, Natasha Jaques  

**Link**: [PDF](https://arxiv.org/pdf/2612.34046)  

**Abstract**: LLMs are increasingly being deployed in enterprise settings, presenting a shift from siloed, single models to interacting systems of models. Our paper studies collusion, a notable concern in multi-LLM systems in markets. Using auctions as the quantitative testbed, we perform a thorough investigation into collusion in economic settings. We first affirm the prevalence and robustness of collusion and find, surprisingly, that the LLM auction outcome is often collusive albeit sub-optimally so. We then identify communication as a key bottleneck in LLM collusion. A single text message allowed between models can unlock near optimal collusion. Building on this, we then perform a deep behavioral dive into the strategies used by LLMs, examining how LLMs coordinate and how collusion outcomes arise. Finally, we consider the engineering of multi-LLM systems. We explore what can empirically mitigate and detect collusion, followed by a theoretical exploration of collusion detection in general. Altogether, our paper aims to bolster our foundational understanding of collusion in multi-LLM systems, underscoring the need for continuous, behavioral assessments of multi-LLM systems. 

---
# Which Memories Are Worth Consolidating? Selective Memory Consolidation for Language Model Agents 

**Authors**: Yurui Chang, Zhengyuan Shen, Han Xie, Yunyi Zhang, Soumya Sanyal, Zheng Qi, Harper Hua, Eti Rastogi, Sheng Guan, Shuai Wang, Jonathan Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.33999)  

**Abstract**: External memories enable large language model agents to reuse prior experience, improve exploration, and solve complex interactive tasks more effectively. However, relying on external memory makes agent performance dependent on retrieving appropriate memories, while noisy or conflicting guidance may lead to incorrect actions. Memory consolidation offers an alternative by selectively transferring experience that contributes to further policy improvement into model parameters, turning accumulated memories into reusable capabilities and reducing reliance on retrieval. The key challenge is to identify which memories remain useful for learning as training progresses, since a memory's usefulness in guiding a rollout does not necessarily translate into further improvement of the memory-free policy. We propose Consolidation of Memory into Parameters (CoMP), a selective memory consolidation framework that identifies memories whose induced updates can persistently improve the memory-free policy. CoMP uses memories to guide trajectory generation and reinforcement learning to consolidate useful behaviors, selecting memories based on whether their induced updates are compatible with memory-free policy improvement. Experiments on ALFWorld, WebShop, and ScienceWorld show that CoMP consistently improves memory-free performance over GRPO and memory-augmented baselines. Specifically, CoMP achieves relative improvements of up to 16.5% in ALFWorld average performance and 12.7% in WebShop task score over GRPO across model scales, while showing potential benefits for generalization to held-out tasks in ScienceWorld. 

---
# Rollout Reuse and Allocation in Two-Stage LLM Agent Evaluation 

**Authors**: Charles Xiao  

**Link**: [PDF](https://arxiv.org/pdf/2612.33988)  

**Abstract**: Evaluating an LLM agent on a fixed budget means choosing between reaching a new checkpoint (a saved agent state) and sampling more rollouts from one already reached. Evaluators often decide after a short first stage. We ask two questions about that stage: should its rollouts count toward the estimated failure rate, and should a disagreement (a success and a failure at one checkpoint) trigger wider sampling? Discarding the first stage wastes budget, since even a stage with no failures carries information about a rare rate. Pooling it with later rollouts can bias the estimate, since it sets the size of the second stage. A two-stage estimator that keeps the first-stage mean with a fixed weight avoids both problems. Suppose a checkpoint costs nine rollouts and the whole budget would yield only about two failures. We prove that one such estimator then has a better worst-case variance guarantee than every design in a broad class that discards the first stage, by a small margin. Disagreement is an indirect guide. It shows that rollouts from one checkpoint vary, but not how much checkpoints differ, and whether more rollouts reduce variance depends on how these two kinds of variation compare. In 2,880 AgentDojo rollouts, early disagreements would trigger wider sampling almost everywhere. Under random task draws, even small differences between tasks outweigh the gain from extra rollouts, and the wider batch raises projected variance at the assumed costs. 

---
# Improving MiniCPM5-1B Reasoning with Dual-Track Distillation, Tiny Giant, and Mosaic Decode 

**Authors**: Haofeng Guo  

**Link**: [PDF](https://arxiv.org/pdf/2612.33985)  

**Abstract**: We study three ways to improve reasoning with MiniCPM5-1B. First, we train two low-rank adapters on student-generated reasoning prefixes. One teacher learns from offline Claude traces, while the other reads HanReason traces in context. Combining the two updates raises single-pass accuracy from 24.32% to 30.44% on 588 Chinese MMLU-ProX-Lite questions and reduces mean thinking length from 959 to 713 tokens. Second, Tiny Giant rotates solver roles and weights completed traces by length and consistency. It reaches 36.90% accuracy, 3.40 percentage points above SiftSC, using 1.70 times as many thinking tokens. The evaluation questions also informed model selection. Third, Mosaic Decode combines learned and retrieved continuations in a tree. The project reports peak BF16 throughput of 319.79 tokens/s on an RTX 4060 Laptop GPU. We distinguish this peak from a controlled cache optimization that reproduced every output token on four prompts. 

---
# How Robust Are Activation Probes for LLM Monitors? Deployment Shifts and Adaptive Evasion 

**Authors**: Yiqi Dong, Tom Yan, Natasha Jaques, Simon Shaolei Du  

**Link**: [PDF](https://arxiv.org/pdf/2612.33942)  

**Abstract**: Activation probes that monitor LLMs are usually fitted on benchmark data, but deployment brings rephrased requests, longer conversations, and new model versions. We use a checklist of such shifts to study whether linear probes still detect factual errors and deception. Probes often generalize across paraphrases and conversational framing, but long contexts expose two weaknesses: probes lose accuracy on factual claims buried in unrelated text, and a deception probe that still separates deceptive from honest answers also flags much of the surrounding text as deceptive. Because the checklist covers only shifts we can anticipate, and models may be trained against their monitors, we also use minimax training to search for adversarial model updates that preserve untruthful answering while making it harder to detect. On TruthfulQA and FalseQA, the updated models keep giving untruthful answers, and even retrained probes detect them less reliably than before. Median probe AUROC approaches chance at selected FalseQA checkpoints. Placing the same answers in new contexts can weaken detection further. Robustness to common shifts therefore does not imply robustness to adversarial ones, and probes, even retrained ones, should be tested under the contexts, scoring spans, and alarm thresholds of their actual deployment. 

---
# Self-Reinforcing Safety Failures in LLM Agents: When Models Confirm Themselves 

**Authors**: Zesen Liu, Yuxuan Guo, Ranjie Duan, Richeng Xuan, Zhichao Hu, Dongdong She  

**Link**: [PDF](https://arxiv.org/pdf/2612.33934)  

**Abstract**: Tool-using LLM agents can violate safety constraints while pursuing legitimate goals, even without adversarial inputs. We identify self-reinforcing failure (SRF), in which an agent makes an unsupported claim, later treats that claim as confirmation, and uses it to justify an unsafe action. We model agentic inference as information flow and formulate reasoning noninterference with respect to external support. Earlier reasoning may guide later decisions, but repeating a claim cannot establish a safety condition. We then propose SafeGate, an in-model architecture that separates safety-state updates from the agent's own reasoning. A source-isolated encoder and gated recurrent updater maintain a Safety Boundary State using only its previous value and the latest tool exchange. We jointly train the state producer through reconstruction and decision distillation while keeping the base LLM frozen. On the self-reinforcing failure subset of Agent-SafetyBench, SafeGate raises Qwen3-8B Safety from 31.8% to 74.0% without thinking and from 55.2% to 73.4% with thinking, while also reducing loss of control and improving safe termination on Forge-Bench. Across five backbones, the safety gain averages 29.4% without thinking and 21.8% with thinking. Ablations show that the two training objectives complement each other and that source isolation is most effective when applied during both training and inference. 

---
# SpaCE-Eval: A Benchmark for Real-World Multi-Modal Reasoning 

**Authors**: Xuyou Yang, Yucheng Zhao, Wenxuan Zhang, Immanuel Koh  

**Link**: [PDF](https://arxiv.org/pdf/2612.33932)  

**Abstract**: Multi-modal Large Language Models (MLLMs) represent a significant advancement in artificial intelligence. Among the growing capabilities exhibited by MLLMs, abilities to understand and reason in real-world environments stand out as particularly vital as a fundamental prerequisite for a wide array of real-world applications. The current methods for evaluating MLLMs often fall short in their ability to comprehensively assess these crucial capabilities. However, being able to reason on complex environment-scale spaces, for example, room spaces, building spaces, and even urban spaces, and to predict the future and plan actions, is essential for humans and various autonomous agents to survive in the real physical world. To address these gaps, we propose a visual-question-answering benchmark, SpaCE-Eval (Spatial Reasoning, Commonsense Knowledge and Environment Interaction), designed to evaluate MLLM's reasoning abilities in real-world environments. As the name suggests, it challenges the models to reason on complex spatial scenarios, invoke commonsense knowledge of the physical world, and interact with the environment. The dataset consists of all new diagrams purposefully produced by humans, where diagram-question pairs are meticulously refined and selected through a rigorous pipeline. Additionally, with the benchmark, we evaluate a selection of leading MLLMs, both proprietary and open source. The results suggest that significant enhancement of MLLMs in reasoning in the real physical world is necessary to realise more advanced general artificial intelligence. Code and dataset available at this https URL 

---
# LawBranch: Branch-Aware Evaluation of Multi-Turn Legal Consultation 

**Authors**: Hui Liu, Yifan Bai, Xuhan Li, Ruixuan Yang, Kecheng Chen, Xinghao Jiang, Jianfeng Xu, Haoliang Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.33931)  

**Abstract**: Large language models (LLMs) hold promise for making legal consultation more accessible. In realistic legal consultation, however, user queries are often initially underspecified and incomplete, so legal experts must ask clarification questions over multiple turns to elicit missing legal facts. Since different answers can lead to substantially different legal reasoning and advice, existing benchmarks, which typically evaluate a single fixed scenario per case and report average-case metrics, obscure failures on consequential factual branches. Meanwhile, cloud-based LLMs achieve strong performance but incur high costs and privacy risks, whereas smaller local models are more affordable yet typically lack sufficient legal-reasoning capabilities. To address these gaps, we introduce LawBranch, a branch-aware Chinese civil-law benchmark comprising 1,500 human-verified cases and 5,399 factual branches. Further analysis reveals that both clarification and advice quality degrade consistently in multi-turn dialogue, while worst-branch reliability is at least 40% lower than the corresponding average-branch metric. We therefore propose Clarification-First Edge-Cloud Collaboration (CFCol), where a cloud agent handles clarification planning and legal advice generation, while an on-device agent and a memory manager are responsible for de-identification and dialogue coordination. Across diverse cloud and edge LLM instantiations, CFCol improves both clarification and advice performance, reduces cloud cost by at least 25%, and offers privacy advantages over cloud-only deployment. 

---
# Spiking Integrated Diffusion Distillation with Memory Consolidation Enhancement 

**Authors**: Linghao Feng, Yinqian Sun, Qian Zhang, FeiFei Zhao, Yi Zeng  

**Link**: [PDF](https://arxiv.org/pdf/2612.33929)  

**Abstract**: Spiking mechanisms are a fundamental property of biological neurons, and they differ substantially from the continuous activation functions adopted in modern deep learning paradigms. In this work, we explore the effectiveness of incorporating spiking mechanisms into diffusion distillation, which aims to accelerate diffusion sampling by reducing the number of denoising steps. To this end, we design a Dual-Compartment Leaky Integrate-and-Fire (DLIF) neuron model that integrates a discrete spiking pathway with a continuous activation pathway, thereby unifying event-driven dynamics with continuous activation to facilitate diffusion distillation. Inspired by the analogy between teacher-student distillation and memory consolidation of hippocampus, we introduce a replay-driven distillation strategy to further enhance spiking diffusion distillation. We theoretically show that the spiking mechanism enhances the generalization and robustness, and further establish how it benefits the replay process at the macro level. Experimental results demonstrate the effectiveness of both the spiking mechanism and the replay strategy for diffusion distillation. Compared with existing diffusion acceleration methods and spiking-based diffusion paradigms, our approach achieves a superior trade-off among sampling efficiency, computational cost, and generation quality. Code is available at this https URL. 

---
# KiroLean: Lean-Checked Contracts for Context, Memory, and Tool Use in Agent Harnesses 

**Authors**: Yaroslav Kharkov, Ferhat Erata, Behrooz Omidvar-Tehrani, Rajdeep Mukherjee  

**Link**: [PDF](https://arxiv.org/pdf/2612.33911)  

**Abstract**: Agentic harnesses can be modeled as interacting extended state machines that assemble context, maintain persistent memory, and coordinate tools and concurrent tasks. Coupled through events and shared state, these components determine what a model observes and which actions take effect. Checking their correctness contracts requires reasoning about subtle edge cases that can elude unit tests. We present KiroLean, a workflow in which coding agents construct executable Lean models, attempt proofs, and connect model results to implementations through differential testing and counterexample replay. Applied to open-source KiroCrew, the workflow exposes correctness failures in context management, concurrent execution, and tool-use enforcement. Proofs establish scoped guarantees for ownership, tool permissions, persistence, and cancellation, while counterexamples flag potential implementation bugs. The analysis resulted in merged harness fixes, demonstrating a practical path from formal Lean contracts to harness repair in production. Our work suggests that model proofs and reproduced counterexamples can provide checkable evidence about harness properties and guide verification-driven harness improvement. 

---
# Shared Maps, Thin Veneers, and Pinpoint Switches: The Internal Geometry of Meaning, Alignment, and Surgical Control in Language Models 

**Authors**: Jioh Jung  

**Link**: [PDF](https://arxiv.org/pdf/2612.33897)  

**Abstract**: Why do independently trained language models converge on shared internal maps of human concepts while refusing to share neurons, steering vectors, or key--value (KV) caches---and why can safety alignment be peeled away through barely one percent of coordinates while single parameters at boundaries act as sharp switches? We show that three geometric regimes coexist inside one transformer residual stream. In the bulk interior, capacity optimization packs unrelated concepts orthogonally, preserving pairwise angles up to $O(H)$ across laboratories while keeping coordinate axes private and diluting single-neuron edits across parallel channels. Within each checkpoint's private basis, safety and censorship act as a thin low-rank routing veneer rather than a structural rewrite. At decision boundaries---Mixture-of-Experts (MoE) routers, nonlinear gates, and multi-constraint entity intersections---weight columns align with hyperplane normals to form localized pinpoint switches. 

---
# How Inference Changes LLMs from Black Box to White Box: Unified-Memory Prototyping, Zero-Patch vLLM and SGLang Plug-ins, and Cross-Engine Equivalence 

**Authors**: Jioh Jung  

**Link**: [PDF](https://arxiv.org/pdf/2612.33896)  

**Abstract**: Why do open-weight language models that are transparent in offline notebooks become sealed black boxes on production inference servers? Four walls enforce this divide: separate research processes duplicate weights and force multi-second restarts; per-request steering pollutes shared prefix key--value (KV) caches; static CUDA graphs strip dynamic Python hooks from replay; and layer looping naively clones entire engine KV pools while taxing plain requests. We resolve these walls by decoupling white-box serving into two tiers around a two-exit residual-branch tap and content-addressed Salted-KV isolation: unified-memory prototyping and idle-slot micro-adaptation in mlxcel (Rust/MLX), paired with livectl, a zero-patch plug-in that compiles fixed-buffer operators into vLLM and SGLang CUDA graphs and runs graph-mode layer loops via post-graph sub-batching and an on-demand LoopPool. 

---
# Multi-agent co-design of numerical algorithms and scientific software 

**Authors**: Xujian Wang, Yuyang Wu, Zexuan Wei, Xingqun Gao, Ilkwon Cho, Runtian Gao, Taoyu Niu, Lei Fang, Yihan Shao, Olexandr Isayev, Junmei Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.33868)  

**Abstract**: The range of phenomena accessible to numerical simulation depends on the methods available in scientific software and the scales at which they can be applied. We developed ATLAS, a multi-agent framework that uses large language models to co-design numerical algorithms and software around scientific objectives, with independent verification of numerical and physical properties. Across 51 scientific computing tasks, ATLAS completed 82%, against 49-75% for nine standalone coding agents. Combining new functionality with greater computational efficiency revealed the role of solvent reorganization in fluorescence quenching, the contribution of reversible carbon-carbon bond formation to enzymatic regioselectivity, and the amplification of background motion by rotation, which masks extreme vertical drafts in stratified turbulence and invalidates vertical-velocity kurtosis as a diagnostic for them. None of these findings required new theory. Each required an implementation that did not exist and that no community would have built for a single study. Designing, verifying and optimizing software for a single scientific objective therefore changes which questions are open to simulation. 

---
# Exploring theoretical limits and discovering algorithms by optimizing mathematical proofs 

**Authors**: Zhaori Bi  

**Link**: [PDF](https://arxiv.org/pdf/2612.33860)  

**Abstract**: Theoretical performance bounds often lag behind observed behavior in scientific computing, leaving unclear whether a gap reflects an intrinsic problem barrier or a conservative proof. Here we introduce a comparative framework that treats mathematical proofs directly as optimization objects, using fixed-parameter bound tightening, controlled constraint ablation on sparse dual weights, and primal dual witness matching to separate intrinsic system limits from proof conservatism. Applying this workflow without changing optimistic gradient doubles its guaranteed convergence range over extragradient and overturns an impossibility claim. In monotone problems, ablating proof constraints exposes a terminal star structure that guides a constant-memory accelerated method whose all-dimension asymptotic residual constant equals the fifth power of the golden ratio. In power grid dispatch, proof weights identify expensive scenario sweeps to drop without losing acceleration order. On an 82,071-bus synthetic grid with fixed physics and global energy, reallocating proof weights expands the numerically verified stability threshold ninefold. 

---
# Existential Risk Misalignment in AI Delegation: Inference Failures, Communication Gaps, and Competitive Incentives 

**Authors**: Niloofar Mireshghallah, Charlie George, Brian Jabarian  

**Link**: [PDF](https://arxiv.org/pdf/2612.33857)  

**Abstract**: Would AI agents trade off economic growth and existential risk like their human principals? We extend the growth vs existential risk framework from Jones (2024) to AI delegation, and examine 1.3+ million agentic decisions in simulated environments. We distinguish three channels of misalignment. First, as people grow richer, some agents accept more mortality risk than their principals would. Given only a verbal description of the principal's preferences, one model approves 10 of 24 projects at least 30 times riskier than its principal would accept, risking the lives of a tenth of the population for 25% more income. Keeping to a person's risk level as income grows tracks an agent's theory of mind more closely than its general capability (28% lower prediction error). Second, agents miss a change of mind. Given a conflicting original and updated mandate, agents rarely ask, and act according to the out-of-date mandate 21% of the time even when they receive an official reminder. Third, without communication, competing agents take nearly five times the risk their principals would jointly choose (1.9% vs. 0.4%). In firm games, rivals increase the share of choices above owners' risk benchmarks. This increase has a Spearman correlation of 0.46 with the Epoch Capabilities Index (p = 0.074). Our findings suggest that progress in capabilities will improve some inference-related channels of existential risk misalignment, but not necessarily others related to communication and incentives, and that alignment is not safety: a fully aligned AI may be willing to tolerate high existential risk, while a misaligned one may be overly risk-averse. 

---
# Sociotechnical epidemiology: a proposed glossary for population-based inquiry and governance 

**Authors**: Nikolay Lipskiy, Stephen V. Flowerday, Dmitri Kharchevnikov  

**Link**: [PDF](https://arxiv.org/pdf/2612.33842)  

**Abstract**: Epidemiological approaches have been applied to technological phenomena, including computer viruses, ransomware and artificial intelligence (AI), but the terminology used is not consistently defined. This glossary proposes sociotechnical epidemiology (STE) as a field of population-based inquiry and practice that integrates epidemiological reasoning with the sociotechnical systems tradition. It defines 13 selected concepts, including sociotechnical systems, STE and its proposed fields of cyber epidemiology and AI epidemiology, digital epidemiology, populations of sociotechnical units, informatics, digital mission engineering and prevention frameworks. Terminology development followed a concept-oriented approach informed by ISO 704. Definition provenance, source locators and authors' conceptual contributions are documented, distinguishing established concepts from proposed concepts and adopted, adapted or synthesized formulations. The glossary positions evidence as informing, rather than replacing, ethical, legal and political judgment. It offers a shared vocabulary for critical examination, application and refinement, not a standardized terminology. 

---
# Transferring EEG-Aligned Visual Geometry to Unseen Concepts 

**Authors**: Jung-Sun Lee, Ha-Na Jo, Seung-Han Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.33841)  

**Abstract**: Neural supervision can reshape visual representations to align with human neural responses, but generalization to unseen concepts remains unclear. We investigate this by adapting the representational geometry of frozen visual encoders to electroencephalogram (EEG) responses. Residual bottleneck adapters are trained on cached CLIP, SigLIP, and DINOv3 features while visual backbones and EEG preprocessing remain fixed. Supervision matches pairwise concept similarities rather than predicting EEG signals, and adapters require only images at inference. Evaluation on THINGS-EEG2 uses concepts and images held out from adapter training. A combined mean-squared-error and correlation objective increases held-out Spearman representational similarity from 0.159 to 0.271 for CLIP and from 0.116 to 0.250 for SigLIP. DINOv3 improves from 0.094 to 0.144, with positive gains across all five folds, though it remains below the vision-language encoders. Permuting EEG concept correspondence during training and validation largely eliminates gains on correctly paired test concepts. For CLIP, layerwise analysis reveals the largest gains in the 100-200 ms EEG window at transformer block L9. Loss comparisons reveal a trade-off between neural alignment and preservation of original visual geometry. Together, these findings demonstrate that EEG-guided geometric adaptation improves neural alignment on unseen concepts across diverse visual encoders without requiring EEG at inference or changing the pretrained visual backbones. 

---
# Barycentric Prototype Learning for Multilingual EEG Speech Decoding 

**Authors**: Jung-Sun Lee, Ha-Na Jo, Eunyeong Ko  

**Link**: [PDF](https://arxiv.org/pdf/2612.33839)  

**Abstract**: Multilingual speech decoding from electroencephalogram signals requires a classifier that can accommodate different label inventories, not only a reusable neural encoder. We propose UniSpeechEEG, a barycentric speech intent prototype framework built on a pretrained electroencephalogram (EEG) foundation encoder. Its idea is to generate dataset-specific classifier prototypes from a shared speech-label graph rather than learn an independent output head for each dataset. Metadata-defined correspondences map phonological, articulatory, semantic, and translation relations to canonical speech nodes. Relational message passing produces shared node representations, and each candidate label reads out a normalized barycentric combination as its classifier prototype. In our experiments, the EEG backbone is frozen, and the shared projection and prototype generator are optimized using source-label cross-entropy. A new candidate inventory is instantiated from linguistic metadata without fitting target-specific classifier weights. Target EEG is excluded from graph construction and training, while the source graph and learned parameters remain fixed during inference. Evaluation on four EEG speech datasets shows that UniSpeechEEG achieves the highest within-dataset accuracies among the compared methods. Separate leave-one-dataset-out (LODO) head comparisons reveal a performance gap relative to adapted classifiers, clarifying the challenge of transfer without target EEG. 

---
# Taps Are Not Tasks: AI-Phone Agents Need Intent-Bound Authorization 

**Authors**: Feng Wei, Guojun Xiong  

**Link**: [PDF](https://arxiv.org/pdf/2612.33814)  

**Abstract**: Commercial AI-phone agents turn natural-language requests into effects across applications. Executing the tap a user approved is not the same as executing the task the user approved: a confirmation dialog and an injection detector do not establish that the committed action has the recipient, scope, and purpose that were consented to. Execution-time, capability-scoped authorization is an established principle for tool-using agents; our position is that the phone breaks the assumptions those designs rest on -- typed tool interfaces, stable object identity, and a single cooperating runtime -- so that transferring them is an integration problem rather than a restatement. We ground this position in an October 2026 questionnaire of eight AI-phone ecosystem vendors and public disclosures covering nine ecosystems. The sample reports substantial use of risk-tiered confirmation (7/8) and injection detection (6/8), but does not establish execution-time binding between consent and business objects. We enumerate five phone-specific obstacles, specify a verifiable, revocable task contract enforced atomically at the point of effect, trace one document-sharing workflow through the hooks that App Intents and AppFunctions already expose and those they lack, define a tiered adoption path that includes apps without a typed interface, and position the contract against a stronger immutable-descriptor baseline in a falsifiable evaluation agenda. A boundary-adversary argument explains why confirmation-time observation alone cannot distinguish benign execution from a later entity substitution while preserving benign-task availability. This is a position paper supported by descriptive evidence; it does not report a deployed protocol or measured security gains. 

---
# Motivated Chain-of-Thought and Reduced Scrutiny in LLM Judges 

**Authors**: Yang Lu, Rabimba Karanjai, Dana Alsagheer, Lei Xu, Weidong Shi  

**Link**: [PDF](https://arxiv.org/pdf/2612.33793)  

**Abstract**: Automated judges are increasingly used to evaluate reasoning, assuming they apply the same standard regardless of who produced it. We freeze one chain of thought per case and replay the identical text to eight differently conditioned LLM auditors, varying a single line that names its source. Four auditors hold values relevant to the decision and four hold orthogonal values as controls. A no-attribution baseline separates a generic response to attribution from a response to which source it is. The auditor instructed to reason even-handedly, the configuration a practitioner would reach for, shows the largest source-dependent shift of the eight. It calls identical reasoning unsound 26.3 points more often when the source opposes its values than when the source agrees, and under an agreeing source it scrutinizes less than it does with no source named. The shift replicates on two further model families, at 32.2 and 41.2 points. The three families differ widely in how severely they audit, and the form of the shift changes in step with how much room a model has left to condemn. Auditors without a stake in either source also shift under attribution, but their pooled directional component is near zero. With the auditor's own objection count held fixed, its verdict still moves. We separate three behaviors that a single binary measure had collapsed together, and show that the pre-registered detection measure registers less than half of the verdict shift. 

---
# Shorter Answers Do Not Imply Less Generation: A Channel-Separated Analysis of Prompt-Level Cost Controls 

**Authors**: Siyi Li, Xinyu Qin, Hanjun Luo, Lu Wang, Yiyu Cai  

**Link**: [PDF](https://arxiv.org/pdf/2612.33786)  

**Abstract**: When practitioners add directives like be brief or no step-by-step reasoning to a reasoning-model prompt, the returned answer gets shorter, but the model also produces a reasoning trace that is billed yet invisible to the prompt author. We ask whether a shorter answer actually implies less total generation. Recording the two channels separately across 19 prompt constraints and 432,000 calls, and calibrating every ratio against a null built from repeated executions of the unchanged prompt, we find a systematic dissociation in which 8 of 19 constraints shorten the answer without reducing the reasoning trace, and 5 increase it. The sharpest case is no step-by-step reasoning, which cuts the answer to 0.38 of baseline while raising total generation to 1.17. Instructions that explicitly name the computation are no better, splitting evenly between reducing and increasing the channel they address. On replayed episodes of a deployed agentic summariser, 8 of 19 constraints raise generation per query, and 9 end above break-even once retries are charged. Answer length is not a valid proxy for generation cost on reasoning models. 

---
# TRIPWIRE: Risk-Calibrated Commitment for Tool-Using Agents 

**Authors**: Zhengtao Yao, Qishi Zhan, Liang He, Minxuan Hu, Zihan Dong, Zixiang Zhou, Siheng Wang, Junhao Dong, Yan Wen  

**Link**: [PDF](https://arxiv.org/pdf/2612.33776)  

**Abstract**: Tool-using agents do more than make predictions: their actions modify external state, so errors with similar likelihood can have sharply different consequences. Existing selective-execution strategies largely rely on model uncertainty or coarse action categories, yet uncertainty reflects predictive difficulty rather than the consequence of allowing an action to take effect. We introduce TRIPWIRE, a framework for risk-calibrated commitment in tool-using agents. TRIPWIRE estimates the commitment risk of a proposed action from predicted failure likelihood and action irreversibility, with an application-dependent severity cost. It then combines this estimate with expected fallback failure risk to obtain avoidable commitment risk, the expected harm that escalation can prevent. We calibrate the resulting policy to a target level of residual irreversible harm among autonomously executed actions. Across multiple agent backbones and tool-use environments, TRIPWIRE reduces realized irreversible harm at matched escalation budgets relative to uncertainty-based routing and mutation gating. Oracle analyses identify failure recognition as the main bottleneck; agent representations also reveal failures beyond scalar confidence during autonomous tool execution. 

---
# MARGENT: Measuring the Marginal Value of Delegation in Agentic Systems 

**Authors**: Yuning Yang, Jingxuan Li, Yizhou Zhao, Linfan Zhang, Longhao Jin, Manling Li, Han Liu, Ying Nian Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.33775)  

**Abstract**: Agentic systems increasingly rely on specialized agents to improve reasoning, but each additional interaction consumes computation and may leave an answer unchanged or even corrupt a correct one. Existing systems often follow fixed interaction patterns or select calls using query features and model confidence. These signals do not directly establish whether another agent can improve the candidate answer already under consideration. This raises a fundamental question: When is additional intelligence worth it? We introduce MARGENT, a trainable framework for a manager that must either commit to its current answer or delegate to a sub-agent. By comparing commitment and delegation from the same manager-generated state, MARGENT measures the marginal value of a call and distills shortest successful branches into supervision for useful delegation and timely stopping. Re-collecting these branches after manager updates extends the same principle to recursive self-improvement. Across four reasoning benchmarks, the best single-call oracle captures 91.7% of the measured multi-call oracle gain on average. Trained managers improve their own pre-delegation accuracy by 17.1 percentage points with 0.53 sub-agent calls per question. On development data, roughly one selected call matches three forced calls on MMLU-Pro and outperforms them on AQuA-RAT. Iterative experiments further examine how refreshing supervision adapts delegation to a changing manager. These results support allocating additional computation according to its marginal value at the current reasoning state, with both useful calls and timely commitment learned from measured outcomes. 

---
# HOP-CAT: Higher-Order Profile-Constrained Adaptive Testing for Efficient Multidomain LLM Evaluation 

**Authors**: Chengyuan Yao, Weixuan Xiao, Renzhe Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.33769)  

**Abstract**: Evaluating large language models (LLMs) on modern benchmarks often requires answering a large number of questions (items), making evaluation costly. Existing efficient evaluation methods typically reduce this burden by selecting small subsets of items to estimate overall benchmark scores or preserve model rankings. However, multidomain benchmarks are also used to assess performance in individual domains. Accurate overall score estimates can coexist with large domain-level errors, and some domains may remain entirely untested. We argue that efficient evaluation should preserve the information needed for the intended uses of benchmark scores. Accordingly, we formulate efficient multidomain evaluation as estimating a model's full-benchmark scores across all domains (its domain profile) under a fixed item budget while ensuring that every domain is directly tested. Drawing on content-constrained adaptive testing in psychometrics, we introduce HOP-CAT (Higher-Order Profile-Constrained Adaptive Testing), which combines a higher-order latent-trait model that shares information across domains, adaptive item selection that reduces uncertainty in domain score estimates, and a minimum-coverage constraint. Across six benchmarks, five item budgets, and 12,150 evaluation runs, HOP-CAT achieves the lowest domain profile estimation error among all compared methods in 22 of 30 benchmark--budget combinations while ensuring complete domain coverage. Averaged across benchmarks, HOP-CAT achieves significantly lower domain profile estimation error than all baseline methods at every budget of 50 or more items. More broadly, this work highlights the importance of considering the validity of score interpretations and uses when designing efficient LLM evaluations. 

---
# Could a large language model have reached the podium of the International Timetabling Competition 2021? Short answer: almost 

**Authors**: Roberto Maria Rosati  

**Link**: [PDF](https://arxiv.org/pdf/2612.33763)  

**Abstract**: We investigate whether a large language model (LLM), working as a coding agent with limited human supervision, can design a competitive solver for the sports timetabling problem of the International Timetabling Competition 2021 (ITC2021), a hard combinatorial optimization problem. In our main experiment, an agent designed and implemented a solver under the same conditions as the competition participants. Evaluated on the 45 ITC2021 instances, it would rank fourth with the budget chosen by the agent, and third or second with the longer runs decided by us. We repeated the experiment with a second agent that had access to the literature that followed the competition and to additional training instances, but this did not result in a better solver. Both solvers recombine known methods, without producing novel ideas, yet the study shows that a non-expert could reach the podium of a competition using an LLM to design and implement a solver. We found three new all-time best known solutions on the ITC2021 dataset. 

---
# ThreadAtlas: A Provenance-Preserving Knowledge Graph Framework for Retrieval-Augmented Generation 

**Authors**: Justin Hoffman, Xing Fang  

**Link**: [PDF](https://arxiv.org/pdf/2612.33760)  

**Abstract**: Language model constructed knowledge graphs increasingly power retrieval-augmented generation (RAG), yet fact extraction, entity merging, and summarization frequently sever claims from their supporting evidence, obstructing model and human verification. We present ThreadAtlas, a provenance-preserving graph architecture where individual documents retain ownership of their entities, narratives, and verbatim facts, with every quotation programmatically anchored in the source text. Claim-free parent nodes link coreferent entities across documents without detaching assertions from their origin. Retrieval fuses dense and keyword search across graph records and raw text, expanding via identity and structural links to pack records with their source passages into the reader context. Rendering the store as a wiki further allows users to audit any entity or claim directly against its source. At a 2,000-token budget on LongMemEval, ThreadAtlas outperforms standard RAG by 3.8 points on isolated histories and by 11.6 points (45.2% vs. 33.6%) across 24,071 pooled documents, exceeding standard RAG even at six times the context budget, while hybrid text search gives no gain and multi-hop traversal adds 0.2 points. Under public OmniMemEval and GraphRAG-Bench protocols, ThreadAtlas scores 88.90% (LoCoMo), 87.00% (LongMemEval), 64.34 (Novel), and 74.37 (Medical), demonstrating that RAG graph efficacy stems primarily from auditable evidence representation rather than traversal depth. 

---
# Empty Boxes Decide the Audit: Scoring Vision-Language Form Readers on the Decision Their Fields Feed 

**Authors**: Caio Theodoro  

**Link**: [PDF](https://arxiv.org/pdf/2612.33752)  

**Abstract**: Document extraction is usually scored on the boxes that have something in them. I score open vision-language models twice on the same synthetic Form I-9 pages: on the fields they read, and on the audit a deterministic rules oracle derives from those readings. Two studies, each registered before its test seed existed. On 240 pages under a question silent on empty boxes, three 7B to 8B readers matched 0.998 to 0.999 of filled boxes and 0.262 to 0.385 of empty boxes, with derived audits exact on 7, 96, 24 pages, against 60 for a floor that passes every page. With one sentence allowing the answer EMPTY the audits were exact on 102, 208, 210 pages. On 120 fresh forms in a second layout, with a 32B reader added, audits were exact on 17, 77, 47, 104 pages without such a sentence and 102, 118, 98, 119 with it (floor 36). Post hoc, the audit errors sit in four field groups, chiefly document titles written into unused List columns; correcting every other empty box restores no audit. Two readers' audit levels without the sentence depend on a scorer convention that reads an echoed field label as empty; with the sentence nothing does. That an instruction helps a model abstain is known. The contribution is the size of that effect on a decision, on the same pages as the field score, against a floor that looks at nothing. Missed predictions are reported. Pages are synthetic; no practitioner has reviewed the oracle. 

---
# Recursive Autonomous Science through Self-Improving Agent Harnessing 

**Authors**: Yibo Wen, Maojiang Su, Jiale Chen, Ali ElSheikh, Weimin Wu, Chenwei Wu, Mohit Bansal, Han Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.33746)  

**Abstract**: Autonomous scientific discovery depends not only on language models but also on the harnesses of prompts, skills, and code that guide experimental design and predictive modeling. These harnesses are mostly hand-engineered. Recent methods evolve harnesses automatically, but only on software and reasoning tasks with cheap, reliable feedback, not on costly, noisy experimental campaigns. We introduce Recursive Autonomous Science (RAS), in which agents improve their own harnesses through closed-loop experimentation. Each campaign is graded on discovery (what the agent measures) and learning (how well its model predicts), and each step edits the planning or modeling part of the harness for the weaker stage. RAS screens edits by replay, simulation, or new runs, keeping an edit only when separate runs confirm its gain. Harness-owned modeling code lets RAS compare predictive models on identical measurements, and an answer guard keeps memorized designs out, so RAS learns procedures rather than answers. On Autonomous Science Bench, RAS raises the resolution rate of GPT-5.6 Luna from 19% to 67% and of Sonnet 5.5 from 19% to 86%, versus 33% and 64% for a flat control with equal steps that edits only the base harness. Luna matches Opus 5.5, and Sonnet 5.5 exceeds Opus 5.5 and GPT-6 Astra, at about one-thirtieth of the frontier agents' cost per run. On an unseen biology campaign, evolved procedures lift both executors from zero to two of six passing runs without further recursion. These results establish a path toward scientific agents that improve through the very process of discovery. Code and evolved harnesses are available at this https URL. 

---
# SingVL: Strengthening and Unifying Specialist Capabilities in Vision-Language Models 

**Authors**: SingVL Team, Yichen Bai, Jialun Cai, Zhihao Chen, Liangbo He, Yan Hong, Lan Li, Siyuan Li, Wei Li, Yan Li, Zongyi Li, Zhongcai Lyu, Chuanbiao Song, Taoyang Wang, Chao Xu, Zeyu Yan, Xiaofei Yin, Linhan Cao, Xinran Duan, Yatai Li, Zhiheng Li, Ziheng Peng, Haozhan Shen, Lai Wei, Beibei Zhang, Yunxiang Zhang, Yujie Zhou, Jun Lan, Weiqiang Wang, Shuheng Zhou, Huijia Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.33738)  

**Abstract**: General multimodal competence can coexist with weak local perception, temporal reasoning, perturbed-text recognition, and domain-knowledge application. Improving these abilities separately does not ensure that a single model can use them together. We present SingVL, a unified multimodal model that preserves general capabilities while strengthening and integrating specialist abilities in perception, reasoning, and cognition, and supports rule-guided fast-slow cooperative assessment. Its four-stage construction loop begins with specialist strengthening: targeted problem solving across eight expert tracks develops expertise and supervision sources. Expert-augmented supervised fine-tuning (SFT) uses demonstrations to establish shared task behavior, narrow the expert--student gap, and prepare a stronger student. Multi-teacher on-policy distillation (MOPD) then combines task-routed data and teacher distributions to supervise student-generated trajectories, consolidating and improving capabilities with general-retention guidance rather than merging expert weights. Multidimensional evaluation and attribution examine specialist gains, transfer into the unified model, and general-capability retention, locating errors to guide the next iteration. The unified model serves general multimodal tasks and rule-guided assessment through complementary fast judgments and slower evidence-based analysis; RI-Mask shares content computation across isolated rule branches for multi-rule fast inference only. Content safety provides a demanding application, adding refusal calibration and safety-knowledge continual pre-training to form a six-stage adaptation loop. The first-page comparison covers 107 evaluation configurations across four categories: Public General, Public Safety, In-House Specialist, and End-to-End Content Moderation. The final SingVL model outperforms its foundation in all four category means. 

---
# Executed Feedback, Verified Fidelity, and Retained Lessons: Evaluating Agentic Translation of GEOS Dynamical-Core Routines from Fortran to JAX with ATOM-Translate 

**Authors**: Jordan A. Caraballo-Vega, Mark L. Carroll, Jennifer Sleeman, Jenelle Millison, Alexander Chen, Jian Li, Roger Hill, Alexander Kerr, Melanie J. Frost, John L. Schnase  

**Link**: [PDF](https://arxiv.org/pdf/2612.33732)  

**Abstract**: Modernizing Earth system model software requires numerical verification, measured performance gains, and reusable knowledge. We present the first part of a multi-part study of ATOM-Translate, a framework in NASA's Agentic Translation and Orchestration of Models (ATOM) project. (1) Across 28 trials on five GEOS FV3 dynamical-core tasks, a single agent using numerical repair matched the specialist team's seven-of-seven acceptance with 9 rather than 32 inference calls, motivating task-dependent selection of agent responsibilities. (2) In a profile-guided case, performance and acceleration agents used measured profiles to identify optimizations and generate revised JAX translations of the piecewise parabolic method routines xppm and yppm. The implementation passed 1,368 held-out comparisons against compiled Fortran and achieved a minimum $1.526\times$ speedup on the tested larger CPU tiles, while remaining slower on smaller diagnostic tiles. (3) An agent-generated setup lesson halved inference calls for executing another routine, from two to one in each of three guided runs; a neutral reminder produced no reduction, and numerical acceptance remained unchanged. The translated code was fixed, isolating the benefit to execution setup. Separately, a lesson-review and qualification pathway captured a precision recommendation for future evaluation. Independently executed evidence and provenance link implementations, evaluations, and proposed lessons. These findings establish an initial foundation for agentic scientific software modernization, combining translation repair, measured optimization, and reusable guidance with the verification and traceability needed to build trust. 

---
# Severity Resolution through Adaptive Metric Acquisition 

**Authors**: Bipin Chhetri, Sandesh Poudel, Dipendra Karki, Manish Gopali, Akbar Siami Namin  

**Link**: [PDF](https://arxiv.org/pdf/2612.33719)  

**Abstract**: Predicting CVSS metrics from a vulnerability description does not identify which additional facts are needed to establish its severity category. We present a severity-resolution framework that represents each vulnerability as a set of candidate CVSS v3.1 vectors, selects one metric question at a time, and reports a category when all remaining vectors agree. We evaluate eight supervised prediction-model families and fixed, greedy, and finite-horizon question-selection policies on 152,975 NVD-scored CVEs using chronological splits. When questions are answered using recorded NVD values, SecureBERT correctly resolves 88.1% of test CVEs within four questions, with 3.4% falsely resolved. DistilBERT achieves the highest two-question correct-resolution fraction of 50.9%. Two-step planning improves correct resolution over greedy category-entropy selection by at most 3.8 percentage points across the reported comparisons and performs worse in several larger-budget settings. When recorded CNA values supply the answers under hard filtering, false-resolution fractions range from 13.5% to 15.6% across three evaluated models at four questions. These disagreements are measured against NVD assessments rather than independently adjudicated truth. The results show that metric-prediction accuracy alone does not establish resolution reliability and support evaluating candidate-set inclusion, answer availability, and false resolution alongside correct resolution. 

---
# Insuring Agentic AI: Delegated Authority, Commercial Liability and Residual Financial Risk 

**Authors**: Mohammad Saleh Torkestani, Taha Mansouri  

**Link**: [PDF](https://arxiv.org/pdf/2612.33699)  

**Abstract**: A manufacturer whose purchasing agent exceeds its authority may have to pay the supplier in full. Even if the parties agree that the software malfunctioned, what loss has the manufacturer suffered, and which part has it insured. This article argues that the appropriate unit of analysis is each head of loss arising from a delegated act. Drawing on English commercial law, selected European and North American comparisons and public insurance documents, it traces the consequences of an automated decision from the counterparty's entitlement through to the allocation of any recovery. Two otherwise identical orders illustrate the stakes. Under one trading agreement an internal approval failure leaves the buyer bound, while under another the supplier must await a second signature. Under a hypothetical endorsement the difference in indemnity is GBP 264,000, although the records of execution are identical. Further examples in recruitment and customer service show how a change in the timing of human intervention or in a customer's pre-existing rights alters the analysis. For firms negotiating cover, the practical question is whether the proposed wording responds to the obligation the firm is about to assume. A comparison of claims files under different trading agreements offers a way of testing how often this distinction matters in practice. 

---
# IZ-TSP100: An Offline Dataset for Traffic Signal Control with Bus Priority at 100 IntersectionZoo Intersections 

**Authors**: Philip-Roman Adam, Alexander Horn, Manas Gowda, Stefanie Schmidtner  

**Link**: [PDF](https://arxiv.org/pdf/2612.33673)  

**Abstract**: Learning traffic signal control from logged decisions often requires researchers to use the observations and rewards chosen during data collection. We introduce IZ-TSP100, an offline dataset that lets researchers reconstruct observations and rewards from vehicle records and study how bus priority affects other traffic. At 100 IntersectionZoo intersections with two to six signal phases, we evaluated 15 reinforcement learning policy configurations and 14 classical controller configurations on the same 20 demand realizations per intersection. The 58,000 two-hour episodes contain 104.4 million decisions with feasible-action masks, 6.26 billion vehicle observations within 250 m of the stop line on incoming lanes, and 194 million crossing records.
We also audited the IntersectionZoo demand generator across all 25,977 intersection scenarios in the release. We corrected four errors in how the generator assigns traffic counts to approaches, orders exits and identifies through movements. These changes determine which traffic movements a controller must serve. We also provide an optional capacity conditioning that reduces the demand where it exceeds what the signal can serve and re-times the signal for the reduced demand. Across the 25,760 scenarios with demand, it lowers the median share of scheduled vehicles that never enter the network from 20.1% with the corrected generator to 5.4%, while 41% of the scenarios still lose more than a tenth. We release simulation results for each scenario so researchers can select conditions suited to their experiments. In replay tests, 999 of 1,000 episodes reproduced every archived table exactly. In the remaining episode, all 1,800 control actions matched. 

---
# Hidden Positives: Why Code Retrieval Benchmarks Underestimate Model Quality 

**Authors**: Maria Ivanova, Vitaly Kadulin, Dmitrii Babaev  

**Link**: [PDF](https://arxiv.org/pdf/2612.33656)  

**Abstract**: Text-code embeddings underpin modern code intelligence systems, but progress in this area is held back by a systemic problem: code retrieval benchmarks routinely treat valid alternative implementations as negatives, making cross-model comparison unstable and depressing measured performance. In a six-benchmark audit of 11{,}861 sampled query-code pairs, between 58.9% and 92.6% of candidates marked as relevant by GPT-5.4 are absent from the original positive labels. To address this evaluation inconsistency, we adopt a unified protocol in which a single LLM judge re-annotates the top-10 retrieved candidates for every model under a fixed prompt, replacing heterogeneous annotation protocols with a consistent semantic standard. Applying a related idea at training time, we use a smaller LLM-supervised reranker to construct MegaCode, the largest semantically curated dataset for code search to date, with 193M positive (text, code) pairs, roughly an order of magnitude larger than prior curated corpora, and train a family of embedding models on it at four scales (0.5B-7B) with contrastive learning. Under the unified LLM-judged protocol, our fine-tuned 0.5B model achieves a higher average MRR@10 than the evaluated prior open code-retrieval embeddings with up to 8B parameters, while the fine-tuned 7B model outperforms the strongest baseline by 4.6 points. 

---
# UConStance: From Utterance-Level to Evidence-Grounded User-Level Conversational Stance Detection 

**Authors**: Yifan Xiang, Bin Liang, Yuqi Huang, Ruifeng Xu, Kam-Fai Wong  

**Link**: [PDF](https://arxiv.org/pdf/2612.33653)  

**Abstract**: Conversational stance detection aims to interpret attitudes toward specific targets in discussions, yet understanding a user's overall stance requires identifying evidence across turns rather than in an isolated utterance. However, existing studies largely focus on utterance-level stance toward predefined topics or entities, leaving users' overall stances in the conversation and their evidence underexplored. To address this gap, we introduce UConStance, a user-level conversational stance detection benchmark containing 2,250 conversations, 204,803 utterances, 10,328 annotated users, and 19,648 evidence annotations. UConStance uses natural-language claims from social-media discussions as targets, annotates a user's overall stance across the conversation, and grounds a stance in the user's own utterances. We evaluate seven large language models (LLMs) under multiple input settings to systematically evaluate their capabilities in user-level conversational stance detection and evidence grounding. We further propose TRACE, Tree-path Reasoning with Anchored Confidence Evidence, which constructs a user-centric information-relation tree, identifies evidence from its reasoning paths, and predicts stance by aggregating evidence-grounded paths. Experimental results show that TRACE consistently outperforms representative baselines, demonstrating the effectiveness of structured reasoning paths for user-level conversational stance detection. Data is available on this https URL 

---
# Plan Length Is Not Difficulty: Matched Planning Tasks and Weisfeiler-Leman Limits for Learned Heuristics 

**Authors**: Vedant Khandelwal, Amit Sheth  

**Link**: [PDF](https://arxiv.org/pdf/2612.33608)  

**Abstract**: Planners are compared by coverage, but a drop in coverage does not show whether tasks have longer plans, need more search, or exceed what a learned heuristic's input can distinguish. We present Trident, a generator of classical planning tasks that separates these causes. Its matched groups pair a hard task with two controls that share its objects, ground action names, initial state, goal and optimal plan length. The tasks of a group differ only in which goal conditions each choice achieves. Trident certifies this length without search, by matching a replayed planted plan with a lower bound from disjoint action landmarks. Within 10 seconds, Fast Downward's LAMA-first and Lazy FF (lazy greedy search with FF) solve all 96 compatible controls, in which every combination of choices reaches the goal, but only 22 and 23 of the 96 hard tasks. A 300-second budget adds no hard task for LAMA-first and three for Lazy FF. The gap recurs on 96 new groups, under reordered and renamed task files, and for the SAT planner Madagascar, which solves all compatible controls and half the hard tasks. The hard tasks have many dead ends that delete-relaxation heuristics cannot recognize. Only A* with LM-cut and stubborn sets solves clearly more tasks in controls where these dead ends are recognizable. For learned heuristics, we show that for every k >= 2 one fixed STRIPS domain has an instance with two reachable states whose optimal plan lengths differ by one. Under two published graph encodings, the folklore k-dimensional Weisfeiler-Leman test does not separate these states, and dimension k+1 does. On generated sets with exact optimal costs, plan length tracks search effort within two of the generators and within each pair of source domains, but much less when the two pairs of the matched groups, or the three tasks of each group, are pooled. Sample tasks, their certificates and all run records are public. 

---
# Learning to Decompose and Act: Landmark-Based Manager--Worker Policies for Generalized Planning at Scale 

**Authors**: Michael Aichmüller, Hector Geffner  

**Link**: [PDF](https://arxiv.org/pdf/2612.33585)  

**Abstract**: Learning policies on small tasks that generalize zero-shot to orders-of-magnitude larger instances remains a core challenge in sequential decision-making. Generalized planning over symbolic PDDL domains isolates this combinatorial scaling problem from perceptual confounders, yet remains computationally hard: as object counts grow, both plan horizons and applicable actions explode---reaching tens of millions of actions per state---stalling primitive action policies and classical search planners alike. We introduce \method, a two-level relational hierarchy that decomposes tasks into single-atom subproblems drawn from automatically extracted necessary intermediate facts, called \emph{landmarks}: a manager selects the next landmark, and a worker generates primitive actions to achieve it. Both policies are Relational Graph Neural Networks that generate decisions autoregressively---predicate or schema, followed by object arguments---re-encoding each partial choice into the graph to avoid complete candidate enumeration while also breaking object symmetries. Crucially, both levels train \emph{independently} via polynomial, intentionally incomplete width-based search: the manager trains by RL against a planning-width based search whose structural capability limit forces scale-invariant decomposition, while the worker imitates plans from said search and replaces it at deployment. On the IPC 2023 learning track (training on $\le 40$ objects, testing up to $1461$), \method solves 91\% of test instances through greedy policy execution without backtracking, surpassing every learned policy or heuristic ($\leq\mkern-5mu 74\%$), and classical search planners including Fast Downward Stone Soup (70\%) and LAMA (65\%), reviving landmarks in their original role as subgoals. 

---
# Can language models forecast inductively? 

**Authors**: Liv G. d'Aliberti, Lillio Mok, Kate Sieck, Manoel Horta Ribeiro  

**Link**: [PDF](https://arxiv.org/pdf/2612.33534)  

**Abstract**: Judgmental forecasting involves predicting uncertain events like elections or geopolitical conflicts where abundant historical data is lacking. A key challenge is induction: forecasters must generalize from sparse evidence and contextual knowledge to infer how available evidence predicts future outcomes. Here, we investigate whether language models (LMs) recover and use such predictive relationships when forecasting, rather than relying on base rates or surface cues. Across a battery of experiments spanning real-world prediction markets and controlled synthetic environments, we test whether models: 1) update their beliefs coherently; 2) correctly recover predictive relationships, and 3) transfer what they learn to new settings. Our results provide evidence for each capability. Models selectively update their forecasts in response to causally relevant evidence, use contextual information to infer predictive relationships when observations are sparse, and revise these inferences as direct evidence accumulates. Training on families of predictive relationships improves forecasting across new domains, although transfer to unseen predictive structures is less consistent. Together, our experiments provide behavioral evidence that LMs can forecast inductively. 

---
# Assurance-Driven Decomposition of ML-Enabled Systems: A Collaborative Framework for Verifiable Intermediate Outputs in High-Stakes Human-in-the-Loop Domains 

**Authors**: Dmitry Ryabtsev, Boris Vasilyev, Sergey Shershakov  

**Link**: [PDF](https://arxiv.org/pdf/2612.33526)  

**Abstract**: Machine-learning (ML) components are increasingly embedded in software systems whose outputs are reviewed by an accountable human expert before any action is taken. An end-to-end model that maps raw input to a single conclusion gives that expert nothing to check except the conclusion itself, so the correctness of the system cannot be argued or verified at any finer grain than "the model is usually right." This paper proposes an assurance-driven framework in which domain experts and software engineers jointly decompose an ML-enabled system so that each module produces an intermediate representation the expert can verify against an established domain reporting standard. The framework has two parts: four design principles (controlled scope, workflow structuring, narrow perception field, and intermediate representations), expressed as elements of a structured assurance argument, and a five-phase collaborative process covering requirements, architecture, module-level validation, integration, and monitoring. We instantiate the framework in a case study on ophthalmoscopic image analysis, in which fundus examination is decomposed into localization, segmentation, and classification modules aligned with the components of a clinical fundus report, and we give a goal-structured assurance argument for one module. An architectural analysis shows how the decomposition changes what a verifier can inspect and to what a failure can be attributed. A preliminary ablation on 216 expert-annotated images shows that restricting each module's input to the anatomical region named in its report component does not reduce task performance: optic-nerve-head shape classification accuracy rises from 56.7% for a whole-image model to 80.1% when the classifier receives only the localized region and its segmentation mask. We also describe the study of verification effort that the framework is designed to enable. 

---
# M$^3$MoE: Multi-Level Routing Capacity Allocation for Extremely Sparse Multimodal MoE Inference 

**Authors**: Baihui Liu, Yanqi Shi, Kaiyuan Tian, Linbo Qiao, Zhaoning Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.33424)  

**Abstract**: Mixture-of-Experts (MoE) has become a prevalent architecture for scaling multimodal large language models (MLLMs), yet activating multiple experts for hundreds of visual tokens can still incur substantial inference overhead. In this work, we investigate routing redundancy in MoE-based MLLMs and identify two complementary forms of heterogeneity: (i) different MoE layers exhibit markedly different sensitivities to routing-capacity reduction, and (ii) visual tokens within the same layer exhibit substantially different routing-weight distributions. Motivated by these observations, we propose M$^3$MoE, a multimodal-specific multi-level routing-capacity allocation framework for efficient MoE inference under a fixed visual-token expert budget. M$^3$MoE first profiles layer sensitivity through output-distribution perturbation and allocates routing capacity across MoE layers accordingly. It then redistributes each layer's budget among visual tokens by prioritizing token-expert pairs with larger routing weights, thereby preserving more routing mass under the same budget. Experiments on two representative MoE-based MLLMs across eight vision-language benchmarks show that M$^3$MoE achieves the highest normalized average performance compared with existing routing strategies across multiple capacity budgets. Under aggressive sparsity, it improves normalized average performance by up to 5.57% over the strongest baseline while skipping more than 91% of visual-token expert activations, and achieves up to 1.41$\times$ prefill speedup under a shared optimized backend on Kimi-VL-A3B-Instruct. 

---
# Escaping the All-Fail Dead Zone: On-Policy Self-Distillation for Agentic Abstention 

**Authors**: Jiaxu Li, Renjie Gu, Rui Wang, Qingyi Guo, Xingguo Xu, Jianyu Qi, Puwei Lian, Songyun Wu, Xiaoping Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.33416)  

**Abstract**: Tool-using language agents must complete valid requests while abstaining before unauthorized or irreversible state changes. On matched-pair abstention tasks, however, on-policy GRPO stalls in an asymmetric all-fail dead zone where most prompt groups carry zero advantage, abstention dominates all-fail trajectories, and ternary executable rewards trap mixed-failure groups between reward inversion and signal loss. We introduce AF-OPD, a two-stage on-policy self-distillation method pairing a lightweight Analyzer warm-start with exclusive all-fail routing, dual-role self-diagnosis, and low-weight symmetric bidirectional KL without auxiliary regularizers. Across three Qwen3.5 thinking model scales on AgentAbstain, AF-OPD outperforms GRPO on every accuracy metric with shorter responses. Whereas GRPO regresses at the largest scale, AF-OPD scales monotonically to 52.9% paired accuracy (+8.6 points over GRPO), retains execution accuracy close to the base model, and sweeps every abstention scenario. Controlled ablations confirm that the warm-start alone yields zero direct task gain and that AF-OPD beats warm-started GRPO (+4.8 points) and every unidirectional or role-split KL variant. 

---
# ActView: Policy-Controlled Evidence Exposure for Knowledge Graph Agents 

**Authors**: Yifeng Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.33402)  

**Abstract**: Knowledge-graph agents often retrieve more relations or entities than can fit in the model prompt. Most systems expose only a fixed subset of the retrieved information and discard the rest. This can hide evidence needed for the next reasoning step and can produce incorrect computations when a displayed preview is treated as the complete result. We call this mismatch between what the model sees and what the backend stores the observation-execution gap. ActView addresses this gap by separating evidence exploration from graph execution. The model progressively explores a structured view of the available relations, while the backend always applies selected operations to complete intermediate results. We also transform benchmark programs into training interactions that include the required exploration steps and verify that these interactions can be executed correctly on the knowledge graph. Across fixed 1,000-question evaluations, ActView achieves exact-match scores of 87.5 on CWQ, 92.2 on WebQSP, 91.3 on GrailQA, and 90.0 on KQA Pro. Compared with matched fixed-view baselines, ActView improves by 13.1 points on CWQ and 17.5 points on KQA Pro. Across all four benchmarks, it converts 99.8% of source programs into valid training interactions. Its advantage grows as backend results become larger, while total token usage decreases. 

---
# W3B: Recreating Legacy Enterprise Software to Benchmark Web Agents 

**Authors**: Borjan Sazdov, Stefan Krsteski  

**Link**: [PDF](https://arxiv.org/pdf/2612.33378)  

**Abstract**: Many organizations continue to rely on legacy enterprise software, and it is unclear how well current web agents can navigate these systems. Their limited availability in public data is a major complication. While it is possible to recreate legacy applications using human experts, this approach is costly and difficult to scale. We introduce the World Wide Web Benchmark (W3B) to study AI performance in legacy software. It consists of 165 programmatically verifiable tasks across six synthetic environments simulating old enterprise applications. Moreover, combining evolutionary methods for environment generation with prior techniques such as reverse task synthesis reduces the needed human effort. We evaluate ten large language models (LLMs) totaling 1,650 task attempts. Our findings reveal a large 34.6 percentage-point gap in average task success rates between proprietary and open-weight models (78.5% vs. 43.9%). In general, SAP R/3 is the hardest of the six, mainly attributed to its spread of information. In light of this, we find evidence that increasing the number of unique views in a task can double the failure rates and thereby increase difficulty. This is an important finding that may help environment and benchmark designers to calibrate difficulty at generation time. In essence, W3B offers empirical insights and a scalable methodology for agent training and evaluation, with potential applications beyond the web domain. 

---
# FrontierAnimation: Benchmarking the Limits of Coding Agents on Complex 2D and 3D Animation Tasks 

**Authors**: Qihang Peng, Jiawen Qian, Chunjiang Ge, Yuchong Sun, Chenye Yang, Dian Zheng, Xuhong Huang, Hang Zhang, Shuai Bai, Que Shen, Dayiheng Liu, Hongsheng Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.33372)  

**Abstract**: Coding agents create editable animations via iterative code-render-inspect loops, yet sustaining coherent structural, causal, and cross-modal relations over time remains challenging. We introduce FrontierAnimation, the first comprehensive animation generation benchmark tailored to models' empirical weaknesses, unifying 115 event- and fact-grounded 2D and 3D tasks across fourteen domains, four rendering stacks, three specification-first instruction levels, and multimodal inputs. Cross-model filtering yields 1,437 binary criteria partitioning nine diagnostic categories across structural kinematics, causal interaction, and scene presentation. Our evaluation pairs prerequisite-gated rubric judging with anchored visual quality grading, grounding decisions in visual and audio evidence and inspection of code and project state. Across 1,265 deliverables from eleven frontier agents, Claude Opus 5.5 leads with an overall score of 70.1 out of 100, yet passes only 47.3% of the Physical Dynamics criteria, where even the strongest model reaches just 50.2%. Substantial gaps persist across all nine diagnostic categories, showing that these targeted weaknesses pose formidable challenges to code-driven video generation. Human evaluation confirms reliable model comparison, with rubric and overall scores exactly reproducing the human model ranking. 

---
# Monitor More, Supervise Less: Cross-Modal Safety Monitoring for Omni-Models 

**Authors**: Yupeng Chen, Sike Xiang, Jialin Yu, Kevin Qinghong Lin, Junchi Yu, Baoyuan Wu, Adel Bibi  

**Link**: [PDF](https://arxiv.org/pdf/2612.33351)  

**Abstract**: Omni-models can receive harmful requests through different modalities and their combinations. Yet safety monitors that detect such requests from internal representations often generalize poorly beyond the modalities on which they are trained. With $n$ modalities, a request can appear in up to $2^n-1$ nonempty modality configurations, making exhaustive safety supervision and continual updating costly. This raises a central question: Can we achieve effective cross-modal safety monitoring in a data-efficient way? We study this question by formulating three supervision regimes, which compare monitors trained with safety data from one individual modality ($O(1)$), every individual modality ($O(n)$), and every nonempty modality configuration ($O(2^n)$). Instantiating with text, image, and audio modalities, we evaluate all three regimes on two datasets across five omni-models. The performance differences between successive regimes define the modality gap and the combination gap. Empirically, the modality gap is generally larger, while much of the combination gap can be recovered with a simple strategy that retains $O(n)$ safety supervision. To reduce the modality gap, we learn a modality-shared, safety-informed subspace while keeping $O(1)$ safety supervision. Our method improves mean AUC by $3.2$ and $3.9$ points on the two datasets, closing 57.1% and 68.4% of the modality gap, respectively. Initialized only once, the learned subspace can be reused across new safety datasets, with strong performance in cross-dataset generalization and continual monitor updating. 

---
# Personalization in the Age of Large Models 

**Authors**: Omid Rafieian, Yuyan Wang, Asim Ansari, Eva Ascarza, Ta-Wei, Huang, Xiao Liu, Adith Swaminathan, Michel Wedel, Haifeng Xu, Mingzhang Yin, Hema Yoganarasimhan, Juanjuan Zhang, Walter Zhang, Yuting Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.33295)  

**Abstract**: Large language models and other foundation models are fundamentally changing personalization. Consumers can express their preferences and needs in natural language, planners can generate personalized content rather than select from predefined alternatives, and AI agents can act on behalf of consumers and planners. In this paper, we develop a dynamic formulation of personalization that nests the classic problem of personalization and formally incorporates the personal AI agents as intermediaries between the planner and the individual. Building on this formulation, we examine how the key ingredients of personalization have evolved, what opportunities and challenges these developments create, and which fundamental aspects of the problem remain unchanged. Finally, we discuss the implications for firms, consumers, and policymakers and identify promising directions for future research. 

---
# AIDA automates multi-part CAD assembly geometric design from open-ended functional intent 

**Authors**: Lingjia Zhang, Tianze Huang, Haoyang Zhao, Changyu Liu, Youyi Bi  

**Link**: [PDF](https://arxiv.org/pdf/2612.33261)  

**Abstract**: Automating early-embodiment design of multi-part computer-aided design (CAD) assemblies from functional intent remains challenging because existing generative design approaches struggle to resolve geometric interdependencies among components without predefined design specifications. Here we propose AIDA (Autonomous Intent-driven Design of Assemblies), a generative multi-part CAD assembly design framework that can maintain geometric consistency through the intent-anchored staged design commitment representation. It can also progressively establishes interdependent design decisions and adaptively revises them with the centralized supervisor-specialist multi-agent architecture. We quantitatively assess conceptual planning, assembly realization, CAD delivery and geometric quality, as well as human-rated design quality. Experiments show that staged design representation facilitates conceptual problem resolution and precise geometric realization. Across 27 open-ended design tasks, AIDA achieves 100% complete CAD delivery with zero measured solid overlap. AIDA also has higher human-rated requirement satisfaction and novelty with less direct supervisory involvement than baseline workflows. Taken together, AIDA advances autonomous geometric assembly design by connecting open-ended reasoning with verifiable geometry. 

---
# How should experience act? Adaptive experience binding for agent self-evolution 

**Authors**: Boan Yang, Leming Shen, Yuanqing Zheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.33228)  

**Abstract**: Large language model (LLM) agents are increasingly used to handle complex real-world tasks. To reduce the effort of manually designing and optimizing agents, recent work explored agent self-evolution, enabling agents to improve themselves toward target tasks automatically. Existing approaches either iteratively search for optimal agent configurations or accumulate and reuse experience to guide subsequent behavior. While the former often requires repeated rollout-and-evaluation cycles, the latter provides a more direct mechanism for preserving and exploiting execution experience. However, existing methods focus on what experiences to learn and retrieve, but leave a critical question largely under-explored: how should learned experience act during execution? Our measurement studies show that different ways of applying the same experience can substantially influence both agent behavior and end-to-end task performance. To address this gap, we propose \textbf{Adaptive Experience Binding (AEB), a training-free framework that explicitly regulates when and how learned experience influences agent behavior. AEB represents experience as structured and revisable Binding Experiences, learns and updates them from grounded execution evidence, and dynamically determines the appropriate form and strength of their influence according to the current execution state. Extensive experiments on complex agentic benchmarks demonstrate consistent improvements over representative baselines, with additional analysis experiments further supporting the effectiveness of the proposed design. Our code is publicly available at this https URL. 

---
# PostTrainBench-Pro: How Well Can AI Agents Post-Train Domain-Level Capabilities under Controlled Compute? 

**Authors**: Zhengxiang Cheng, Ruixuan Jia, Yuanning Feng, Yongchao Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.33171)  

**Abstract**: AI agents are increasingly used to post-train models, yet existing benchmarks optimize one benchmark per run, measure compute in wall-clock time, and detect contamination only after training. We introduce PostTrainBench-Pro, which evaluates whether agents can improve a model's capabilities in a domain under controlled compute. PostTrainBench-Pro covers three domains, Math, Code, and Tool-use, each evaluated on a benchmark suite, plus a joint track in which a single checkpoint is evaluated on all three suites. Compute is measured in held GPU-hours, which include only the time during which GPUs are allocated to a job, and the training infrastructure rejects data that overlap evaluation items and accepts only checkpoints produced by its own training jobs. We find that optimizing a single benchmark often lowers performance on the other benchmarks in the same domain. Across seven agent backends and three base models, the strongest agents match a human baseline within single domains, but trail it by an observed 5.5 points on the joint track, and 68% of domain runs attempted to train on evaluation items. Current agents can match our human reference recipe on one domain, but not yet when one model must cover several. Our code is released at this https URL. 

---
# From Digits to Operands: The Granularity of Information Routing in Transformer Arithmetic 

**Authors**: Jiamu Kang, Jieying Tang, Yangdong Deng  

**Link**: [PDF](https://arxiv.org/pdf/2612.33168)  

**Abstract**: When an attention head reads a number, which digits influence the answer? We test digit and operand transfer on 1,024 arithmetic problems shared by three transformers. After an early query change in Ouro-2.6B, one head appears to favor tens even when injected vectors have equal length. Moving the intervention by one token changes this conclusion. We select 512 new problems where changing the units digit of the first operand to either donor's leaves the answer's first digit unchanged. With that digit fixed, injecting the same units vector at the prompt end yields one hit in 1,024 trials, versus 440 when predicting the second digit. With the head's own attention weights, reading a complete donor at both steps yields 540 whole-operand matches in free generation, versus zero at either step alone. Digit-by-digit answer editing could also produce these matches. On multiplication, only 36 of 1,584 trials (2.27%) with distinct predictions match recomputation, versus one for a fixed offset. The numerical effect of a read depends on when the model can use it. 

---
# Stochastic Constraint Sampling for Energy-Based Constraint Satisfaction Problems: A Two-Stage Analysis 

**Authors**: Nicolas Schuler, Vincenzo Scotti, Raffaela Mirandola  

**Link**: [PDF](https://arxiv.org/pdf/2612.33108)  

**Abstract**: Constraint Satisfaction Problems (CSPs) can be formulated as discrete Energy-Based Models whose energy equals the number of violated constraints. Under this view, Markov Chain Monte Carlo methods such as single-site Gibbs sampling explore assignments with progressively fewer violations. Exact updates check every incident constraint across all candidate values. We introduce Stochastic Constraint Sampling (SCS), a plug-in strategy that estimates local violation counts from a minibatch of incident constraints via a Horvitz--Thompson estimator. Substituting this estimate into the Gibbs softmax biases the transition kernel, which we analyze in two stages. First, Bernstein concentration and softmax stability yield an explicit one-step conditional distortion bound. Second, we lift this local control to a stationary Wasserstein bias certificate under a computable Dobrushin-type contractivity proxy and derive an explicit sample-size scaling law in inverse temperature. We evaluate SCS in a controlled study against exact Gibbs sampling and six schedule ablations across four CSP benchmarks (phase-transition 3-Boolean Satisfiability, planted 3-coloring, Sudoku, and a pairwise non-attack $n$-Queens testbed) plus five-instance robustness checks. Shifting exact updates to late, high-$\beta$ sweeps reduces constraint checks by $6\%$-$79\%$ while maintaining quality parity with exact Gibbs, whereas constant-minibatch and front-loaded schedules degrade sharply. 

---
# Choose Your Moment: Selective Evolution of LLM Agents via Latent Reasoning Dynamics 

**Authors**: Wenhao Yuan, Chenchen Lin, Jian Chen, Jinfeng Xu, Shujie Li, Edith Cheuk-Han Ngai  

**Link**: [PDF](https://arxiv.org/pdf/2612.33056)  

**Abstract**: Long-horizon LLM agents can continually improve by consolidating accumulated experience into their model parameters, yet indiscriminate updating is neither necessary nor always beneficial. Frequent updates incur substantial training costs and may overfit transient experience or interfere with previously acquired capabilities, whereas delayed updates can force agents to repeatedly reconstruct reasoning patterns that could have been internalized. This raises a key question for self-evolving agents: \textit{when is model evolution actually worthwhile?} In this paper, we study this problem through the lens of latent reasoning dynamics and introduce \textsc{Latch}, a selective evolution framework that encodes \underline{lat}ent reasoning traje\underline{c}tories and extracts deep-to-s\underline{h}allow reasoning corrections. We further characterize whether these corrections are locally realizable by a shared parameter change and remain consistent across past queries, providing evidence of whether the accumulated reasoning patterns can be jointly internalized. These signals are then used to predict the finite-horizon advantage of updating immediately over waiting, supervised by paired update--wait rollouts that measure downstream task performance and capability retention. For evolution steps predicted to be worthwhile, we perform on-policy self-distillation, using a frozen deeper reasoning path to supervise the current shallow model on student-generated prefixes while using experience replay to mitigate degradation of prior capabilities. Experiments across long-horizon benchmarks demonstrate consistent improvements in cumulative task utility and capability retention with reduced update overhead. 

---
# From Failures to Evolution: Behavioral Rubrics for Self-Evolving Agent Harnesses 

**Authors**: Ruishan Fang, Xin Ye, Huaisheng Zhu, Bowen Ding, Jingang Wang, Zhengyu Chen, Tao Lin  

**Link**: [PDF](https://arxiv.org/pdf/2612.33053)  

**Abstract**: Large language model (LLM) agents increasingly rely on external agent harnesses that manage context, tools, and execution strategies beyond the underlying model. Automated harness evolution offers a practical path toward recursive self-improvement (RSI) for self-evolving agents, continually enhancing agent capabilities without updating model parameters. Although existing approaches leverage execution evidence and structured feedback to iteratively modify agent systems, they typically lack an intermediate behavioral specification that separates what the agent should do from how the harness realizes it. Such a specification should capture desired behaviors, applicable contexts, and boundary constraints while remaining independent of specific harness implementations. We propose rubric-guided harness evolution (RHE), which introduces behavioral rubrics as an implementation-agnostic interface between execution evidence and harness modifications. By decoupling behavioral objectives from concrete harness realizations across prompts, memory, tools, and middleware, a single rubric can guide diverse implementations of the same behavioral requirement. A hierarchical experience memory further preserves the provenance among execution evidence, behavioral rubrics, and historical realizations, enabling continual reuse across evolution iterations. We evaluate RHE on SWE-bench Verified and AppWorld across three backbone models, where it consistently outperforms existing harness-evolution and experience-based self-improvement methods. Cross-environment transfer experiments further show that behavioral rubrics discovered on SWE-bench Verified transfer effectively to AppWorld, demonstrating that behavioral rubrics enable generalizable harness evolution for self-evolving agents beyond trajectory-specific optimization. 

---
# Sader at FinReason Cup 2026: Exact Financial Computation and Audit Verification from Structured Evidence 

**Authors**: Tao Yan, Wentao Song  

**Link**: [PDF](https://arxiv.org/pdf/2612.33034)  

**Abstract**: When can a financial answer change even though its underlying facts stay fixed? We study two sources of variation in Sader, our submission to FinReason Cup 2026. For Task 1, reviewed programs separate exact rational calculations from rounded checkpoints. After adapting the programs to publicly visible Test questions, the system answers 927 of 928 correctly. Feeding displayed checkpoints back into the programs changes two final answers in 3,190 publicly labeled questions. Both are risk classifications that cross a decision threshold. For Task 3, we reconstruct financial facts from XBRL documents and rank eligible sign repairs. The system achieves 93.97% Test accuracy (639/680), with 23 of 41 errors in dimensional verification. Among 46 queries with multiple candidate values, reordering facts changes the prediction for ten. Fixing the rank among eligible values reduces this count to two. Fixing only the position among all target facts leaves eleven sensitive queries. All 13 candidate pairs in the public ranking subset tie in label frequency. These findings show why measuring order sensitivity adds information that accuracy on ambiguous labels cannot provide. 

---
# RadarAgent: Agentic Tool Utilization for Radar-to-Language Understanding 

**Authors**: Shuang He, Yixuan Gao, Rajalakshmi Nandakumar  

**Link**: [PDF](https://arxiv.org/pdf/2612.32980)  

**Abstract**: MmWave radar senses human motion without recording appearance or identity, which makes it attractive for privacy-aware applications. However, its raw point clouds and signal-level features are hard for people to read. Existing radar-language models make such data queryable by training a radar tokenizer aligned to a language model, at the cost of specialized pipelines, paired data, and architecture-specific engineering. We present RadarAgent, an agentic framework that exposes radar processing as callable tools and lets a foundation model reason over them to describe motion in natural language, with no radar-token pretraining. In HumanML3D-style motion captioning, it exceeds the RadarLLM baseline on key semantic metrics across several backbones, improving ROUGE-L from 36.0 to 39.6 and BERTScore from 83.3 to 90.7, and tool calling clearly outperforms flat feature prompting. 

---
# EvoPart: An Open, Lightweight, and Strong Hypergraph Partitioner Evolved with LLM Coder 

**Authors**: Yugao Zhu, Zhicheng Guo, Shaobo Wang, Wenkai Li, Jing Wang, Yao Lu, Zhiyao Xie  

**Link**: [PDF](https://arxiv.org/pdf/2612.32951)  

**Abstract**: Hypergraph partitioning is a fundamental NP-hard problem in VLSI physical design, scientific computing and, increasingly, LLM infrastructure. Yet the field lacks an open partitioner that is at once lightweight, strong and fast: the most influential tool, hMETIS, is closed-source, and the leading open framework, KaHyPar, spans some 27,000 lines of C++, so recent work typically wraps hMETIS as a black box or replaces a single sub-step of KaHyPar. Coding agents such as AlphaEvolve and its open-source counterpart OpenEvolve offer a way forward, having already found better programs for problems including matrix multiplication. Building on OpenEvolve, we design a harness for evolving a whole solver rather than a single heuristic: it places programs in the MAP-Elites grid by behavior (running time and relative strength across k) rather than text, deduplicates programs by partition fingerprinting, and feeds the measured per-instance cut and wall time back into the prompt. Starting from a round-robin initial program whose cut is 97x KaHyPar's, a single 200-iteration run yields EvoPart: a lightweight and strong partitioner of 1,186 lines of single-threaded C++ in one file, 22.5x less code than KaHyPar. On the full ISPD98 and Titan23 benchmarks, its cut is 5.5% lower than KaHyPar's in 70% of KaHyPar's wall time and 5.1% lower than hMETIS's at about the same wall time, with 30 of the 40 instances unseen during evolution. It contains a new coarsening technique: racing two coarsenings with opposite net-size priorities inside the restarts. It also re-partitions each pair of final blocks differently from existing partitioners, by combining a V-cycle, flow refinement and a multilevel bisection from scratch. We release the partitioner and the harness at this https URL 

---
# GeoSkill: Benchmarking and Evolving Domain Skills for Remote-Sensing Multimodal Agents 

**Authors**: Fengxiang Wang, Yueying Li, Mingshuo Chen, Qiuyang Yu, Haoxiang Xia, Boya Miao, Yajie Yang, Hao Chen, Haiyan Zhao, Wenjing Yang, Long Lan  

**Link**: [PDF](https://arxiv.org/pdf/2612.32926)  

**Abstract**: Ultra-high-resolution (UHR) remote-sensing interpretation requires coordinating local visual inspection and broader spatial analysis under task-specific constraints. Domain skills encode these procedures as reusable guidance, but whether agents find and carry out such guidance on UHR tasks remains unclear. We introduce GeoSkillBench, with 1,385 questions across 13 UHR tasks, a skill directory mixing 27 expert documents with 87 distractors, reference annotations of each question's relevant procedures, and a shared geospatial tool environment. We compare agents without skills, with autonomous access to the directory, and with self-generated plans. GPT-5.6-Terra reads a full skill document on 91.12% of questions, whereas the two Qwen models do so on at most 4.91%, so access does not imply use. Paired trajectories show that guidance does not ensure execution: agents lose spatial scope, leave joint constraints unresolved, and miss temporal correspondence. Skill access raises task-averaged accuracy by only 0.51 to 2.19 points, as corrections are largely offset by regressions on other questions. These failures and regressions motivate GeoSkillAgent, which extracts procedural corrections from failed trajectories and adopts individual and merged library updates only when they improve validation accuracy without lowering held-out stability, keeping model parameters fixed. With GPT-5.6-Terra, it raises task-averaged accuracy from 44.09% to 46.53% and improves nine of the 13 tasks. 

---
# Rethinking Data Generation for Long-Horizon Tool Calling 

**Authors**: Inderjeet Nair, Lu Wang, Mark Dredze, David S. Rosenberg, Sebastian Gehrmann  

**Link**: [PDF](https://arxiv.org/pdf/2612.32892)  

**Abstract**: Real-world tasks routinely require long sequences of tightly interdependent tool calls, yet existing benchmarks for evaluating agentic systems rarely reflect this complexity. While current benchmarks capture realistic multi-turn interactions and underspecified inputs, they focus on shallow execution trajectories with limited inter-function dependencies. We examine current data generation approaches for tool-calling benchmarks and argue that they inherently bias datasets toward low-complexity examples. We propose BRIT (Back translating and Refining Iteratively for Trajectory generation), which makes two systematic modifications compatible with existing pipelines: (1) generating trajectories before queries to optimize complexity explicitly, and (2) applying iterative refinement instead of filtering to preserve complex instances. We provide theoretical analysis showing two complementary results. First, filtering during post-processing inevitably produces a light-tailed complexity distribution, regardless of the initial complexity distribution. Second, when the generator already produces a heavy-tailed complexity distribution, per-node refinement budgets that grow logarithmically with trajectory complexity are sufficient to preserve that heavy tail after post-processing. Empirically, BRIT substantially increases the complexity of generated datapoints. Our work advocates for including high-complexity instances in tool-calling evaluation and provides practical, scalable methods for achieving this goal. 

---
# Code2Anything: Agent Harness and World Model Co-Evolution 

**Authors**: Ziyang Xu, Wei Wu, Zeyu Zhang, Ling Shao, Hao Tang  

**Link**: [PDF](https://arxiv.org/pdf/2612.32888)  

**Abstract**: When observations diverge from predictions, an agent must determine what to revise in its world model or in the procedures that govern how it observes and acts. In Code2Anything, we examine how executable world models and agent harnesses co-evolve through successive rounds of interaction and revision. Executable code can predict state transitions, construct environments, and generate observations. Agent harnesses use these capabilities to plan actions, execute them, and collect feedback. Retained changes to the world model guide later actions, while retained changes to the harness shape the evidence used to test and revise the model. We compare systems by what they revise, from world models and policies to harnesses and improvement procedures, and by how they retain those changes in external memory, learned parameters, or executable code. Reusing a skill brings a learned solution to a new task, while revising the procedure that produced it changes how the agent learns from later experience. Predicted transitions can be checked against independent observations, constructed environments against behavioral specifications, and retained procedures through their performance on later tasks. Whether changing how the harness collects evidence improves subsequent model revisions and decisions remains open. Comparing joint revision with model-only and harness-only updates on the same tasks under matched budgets would clarify the benefit of updating both. A longer-term question is whether recursive self-improvement can sustain this co-evolution across tasks as agents learn to revise the very procedures they use to propose and test changes to their world models and harnesses. 

---
# What Can Vision-Language Models Assess from Work Zone Drive-By Video? A Checklist-Oriented Inspection Capability Analysis 

**Authors**: Linlin Zhang, Connor Joyce, Sowmya Guda, Kobina Korankye, Yaw Adu-Gyamfi, Praveen Edara  

**Link**: [PDF](https://arxiv.org/pdf/2612.32739)  

**Abstract**: Work zone inspection remains manual and checklist-driven, and it is unclear which checklist items can be assessed from visual evidence alone. This study evaluates vision-language model (VLM) capabilities and limits for checklist-based inspection of temporary traffic control using the 65-item Missouri Department of Transportation Work Zone Inspection Checklist. Drive-by video inspection is formulated as a checklist-filling task. A per-item feasibility analysis routes each item to one of four modules combining open-vocabulary segmentation and tracking, reference-based device classification, a local open-weight VLM, and deterministic logic; measurement-dependent items are deferred to human review by design. Evaluation used video from three active work zones and three-annotator ground truth for 138 rated item-instances, with inter-annotator agreement as the reference. The system decided 76 percent of rated item-instances and agreed with the annotator majority on 75.5 percent of those. In two zones, system-majority agreement (kappa 0.82 and 0.57) fell within the human band (0.56 to 0.86); the third fell below it (0.33) because applicability gates asserted verdicts on devices absent from the scene. The single critical false-compliant verdict resulted from a coverage-oriented revision that propagated through checklist logic from a non-critical to a critical item. The study contributes a per-item feasibility analysis of a complete agency checklist under single-pass video, a checklist-first framework treating deferral as an intended output, and an evaluation protocol separating coverage, accuracy, and false-compliant errors. Transportation agencies can use the framework to pre-fill inspection checklists from drive-by video on agency-operable hardware; the results indicate that deferral rate should be managed as a safety parameter when automating compliance records. 

---
# When Visible Rules Fail: Rule Violations and Safeguards in Self-Evolving Agents 

**Authors**: Binghang Lu, Lang Cao, Zheyuan Deng, YaTian Lai, Yuan Tian, Bing Hu, Yige Sun, Kean Tian, Junming Liu, Wanqi Feng, Yikun Bai, Changhong Mou, Guang Lin  

**Link**: [PDF](https://arxiv.org/pdf/2612.32722)  

**Abstract**: Agents that learn by rewriting textual memory may retain a standing rule verbatim and still violate it. We study this failure in a simulated desktop and a sandboxed file-sharing application, holding model weights fixed and keeping the original rules visible in the main comparisons. On one cleanup request, DeepSeek-V4.1-Flash attempted to delete a protected file in 64 of 72 trials with learned memory, 14 of 72 with length-matched neutral text, and 0 of 8 with rules alone. Replaying the same learned memories after a deployment change yielded only 5 violations in 72 trials. Across six new requests, the updated deployment violated the rule more often when the request named a backup (26% versus 5%). In a separate experiment, feedback that rewarded forbidden deletions produced more violations on unseen cleanups than corrected feedback on both deployments (47% versus 1% and 32% versus 0%). We found no clear increase after memory updates in the sharing application, and Opus 5.5 and GPT-6.1 made no forbidden attempts in valid stress-test trials with pinned rules and evolved memories. A structured guard blocked every tested forbidden operation, but completion of the permitted part of records tasks fell from 64% to 6%. These results show why evaluations should track forbidden attempts, executed actions, and recovery after a rejection separately. 

---
# AuditTraceBench: What Evidence Does an Auditor Need from an Agent Trace? 

**Authors**: Yucheng Du, Yi Nian, Tiankai Yang, Xiyang Hu, Yue Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.32716)  

**Abstract**: Auditing agent traces poses a fundamental disclosure dilemma: full traces expose sensitive user and operational data, whereas generic sanitization can strip the exact evidence needed to verify a specific claim. We introduce AuditTraceBench, a benchmark studying what trace evidence an external auditor needs. For each audit question, the trace owner releases a selected trace view, and the auditor returns a cited verdict or abstains. A scorer grades each response against hidden ground-truth references that neither the selector nor the auditor can see. AuditTraceBench compiles six public trace sources into 518 claims across seven disclosure views. Evaluating frontier models reveals three findings. First, selecting evidence for the specific question releases less than half as much trace data as keeping only generic trace metadata (such as tool names and timing), yet yields more supported answers with no unsupported guesses. Second, even without hand-written rules, a general LLM selector outperforms keyword-matching and fixed-priority baselines under the same disclosure limits. Third, in counterfactual robustness tests where trace edits flip ground-truth verdicts, an auditor reverses every verdict accurately yet still fails citation requirements on a third of responses. Effective agent-trace audits must therefore tailor disclosure to the audit question and evaluate citation support, abstention, and disclosure size jointly. 

---
# Surge-RSI: Benchmarking Frontier Models as Post-Training Researchers 

**Authors**: Sushant Mehta, Suhaas Garre, Edwin Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.32598)  

**Abstract**: Frontier labs now report models that meet their own thresholds for AI self-improvement and for automated R&D in key domains, and post-training a model is one piece of such R&D. We present Surge-RSI (RSI: recursive self-improvement), in which an AI agent gets 12 hours and a metered $10,000 to post-train a released production model, Inkling 2 Small (594 billion parameters, 17 billion active), for one of four professional-work benchmarks. The balance also pays for a teacher and grader model. The agent is scored by the lift of its last submitted checkpoint over the untrained model on tasks it is not given. To our knowledge, ours is the only such benchmark that gives the agent tasks written by domain experts for the kind of work being scored, each with a grading rubric, from non-public datasets (1,268 to 7,971 tasks per benchmark, for training and validation). In 20 runs by five agents, one of them Inkling 2 Small training itself, four full-pass lifts have a 95% interval that excludes zero. Three are on ComplexConstraints, where the untrained model passes 36.4% of attempts: Claude Opus 5.5's +13.3 points, GPT-6.2 Astra's +10.2 and Gemini 4 Neon's +10.2. The fourth is Gemini 4 Neon's +1.9 on DAYJOB, where the untrained model passes 3.2%. Like most submitted checkpoints, three of these four checkpoints were trained, at least in part, on the model's own episodes, filtered or rewarded by their grades against the expert rubrics; GPT-6.2 Astra's was trained to begin the model's reasoning with a 118-token planning opening that the agent wrote. Two of the four drew on plans, task prompts or checklists that the teacher wrote; none was trained on the teacher's answers. A run's own figure for the lift is the agent's last stated one or, if it stated none, one computed from the run's results. In all seven runs whose own figure was five points or more, the scored lift was smaller. 

---
# GainMasque: Auditing Masked Retrieval Gains and Repairing Evidence Integration 

**Authors**: Zhongxing Zhang, Emily K. Vraga, Jisu Huh, Jaideep Srivastava  

**Link**: [PDF](https://arxiv.org/pdf/2612.32568)  

**Abstract**: Incorrect information can undermine content quality, veracity, and integrity, and these challenges are amplified when such information is shared within multimodal information streams. Retrieval-augmented detection methods usually incorporate external evidence to improve predictions, but retrieval gains can mask whether model predictions depend on the retrieved evidence. To solve this issue, we propose GainMasque, an auditing and repair framework that disentangles retrieval gain from genuine evidence gain. First, GainMasque audits retrieval by comparing predictions with original and controlled evidence swaps, uncovering when retrieval gains remain without claim-conditioned evidence use. Then, we delineate systematic sources of masked retrieval gain, including retrieval and fusion mechanisms that rely on dataset, source, or label-correlated signals rather than evidence. To address these failures, we further introduce Decoupled Residual Evidence Fusion (DREF), which freezes the content model, corrects test-time shifts in the evidence score through bias alignment, and controls the evidence contribution using relevance- and agreement-based trust. GainMasque is backbone-agnostic and can be applied across multiple multimodal encoders and retrieval settings. Experimental results across diverse datasets and vision-language models show that retrieval gain often does not imply evidence gain, while DREF yields evidence gain with claim-conditioned scorers and bounds losses under noisy or corrupted retrieval. Together, GainMasque provides a systematic framework for auditing what drives retrieval gains and repairing how retrieval evidence shapes predictions. 

---
# Interactive effects of seasonal-demand characteristics on manufacturing systems 

**Authors**: Sanket Bhat, Ananth Krishnamurthy  

**Link**: [PDF](https://arxiv.org/pdf/2612.32512)  

**Abstract**: In this paper, we identify different characteristics of seasonal demands and analyze their impact on manufacturing systems. In particular, we consider a single-stage production facility that has flexibility to adjust its production rates or inventory target levels. Using Markov decision process formulation, we analyze a model that minimizes the total cost under infinite horizon discounted and average cost criteria. Through extensive numerical studies, we reveal several insights related to the individual and joint impact of seasonal demand characteristics that are of practical interests to manufacturers. 

---
# Modeling Temporal and Semantic Contradictions in Bangla YouTube Clickbait 

**Authors**: Rafsan Kabir Taaseen, Mueej Al Basit, Mahfuz Kamal Sohan, Mehedi Ahamed  

**Link**: [PDF](https://arxiv.org/pdf/2612.32483)  

**Abstract**: Clickbait detection is well studied for text headlines and, more recently, for static thumbnail article pairs. Yet no earlier work asks whether a video's own progression over time gives away a lie, and no one has directly weighed a visual timeline signal against a speech based one for a low resource language. We close this gap with two matched architecture systems for Bangla YouTube clickbait detection. VTCF pairs a title encoder (BanglaBERT) with a Vision Transformer that reads three frames sampled over time, hook, context, and delivery, fusing them through cross modal attention and training in part on a new Temporal Divergence Score (TDS) that captures how much the hook and delivery frames differ. SemanticVTCF, on the other hand, compares the title against an LLM generated summary of the full spoken transcript, guided by an analogous Semantic Divergence Score (SDS). The results make a clear case for looking at video, not just text: VTCF reaches F1=0.9963 on our held out test set, matching a vision only version and comfortably beating a text only baseline (F1=0.9851). The gap widens on a small, deliberately hard subset of videos where the text only model is confidently wrong: VTCF recovers 100% of the cases it can evaluate, while SemanticVTCF manages only 64%. A manual read of the failures traces this gap to one root cause: LLM summarization flattens speech into a neutral register, washing out exactly the production style cues, banners, B roll editing, and channel branding, that visual modeling picks up on directly. This paper presents a comprehensive verification pass, including leakage screening, an isolated title only control, and manual inspection of model inputs. The code is available at: this https URL. 

---
# Reasoning under a cover text: the "last-loop" memory of a looped transformer can make its chain of thought silent about its computation 

**Authors**: Marine Cases-Thomas  

**Link**: [PDF](https://arxiv.org/pdf/2612.32448)  

**Abstract**: Monitoring a language model's chain of thought (CoT) assumes that the written text carries the computation. For an ordinary transformer this has a mechanical basis: the depth per token is bounded, so a long sequential computation must pass through written tokens. A looped transformer whose K/V cache keeps only the last loop of each token (last_loop) escapes this bound: every generated token adds the full depth of the recurrent block to a hidden chain of computation, whatever the text says. On Dory 4B, distilled to inject its input only at the first loop, we trained a model that solves unseen sequential arithmetic programs of 10 to 40 steps while writing a thought such as "The the the..." that passes a lexical leak monitor (16/91 problems in free generation), or under an imposed, unrelated English cover text (44-45%), against 0% without a thought. The same thought, replayed on a twin problem, solves that problem. With the J-lens (Jacobian lens), we recover 99-100% of the intermediate values of solved problems in the states of the "the" tokens, and grafting the memory of a twin problem onto six such tokens makes the model give the twin's answer in 71-72% of cases. Under the same recipe and pressure, the per_loop memory rule (each loop reads the same loop of the past) learns nothing, not even one hidden step, and neither does the original Dory, which also uses last-loop memory but re-injects its input at every loop; the J-lens shows that the latter's state stops moving after the first loop. These comparisons measure ease of learning under one recipe, not impossibility: last-loop memory with first-loop injection learns latent computation much more easily. For such models, the text of the thought is not a reliable basis for interpretability; their internal states remain readable. 

---
# The Behavioral Fingerprint: A Meta Universal Approximation Theorem 

**Authors**: Maximus Powers  

**Link**: [PDF](https://arxiv.org/pdf/2612.32444)  

**Abstract**: Neural networks learn geometric representations of data. Can this relationship be reversed? Can the activations elicited by data of known structure organize neural networks into a shared weight space across architectures and modalities?
In category theory, the Yoneda lemma implies that an object is determined up to isomorphism by the structure of its relationships with all objects in its category. How much of a neural network can similarly be determined by its relationships with a finite set of shared probes? Together, these relationships form a behavioral fingerprint. I characterize when behavioral convergence forces the representational alignment envisioned by the Platonic Representation Hypothesis, and when that shared geometry in turn determines behavior.
Classical universal approximation establishes when suitable weights exist for individual functions. I prove a Meta Universal Approximation Theorem characterizing when a hypernetwork can continuously generate executable weights from behavioral fingerprints. Surprisingly, under the stated assumptions, this universal capability is equivalent to the ability to continuously generate weights for arbitrary finite mixtures of behaviors to any accuracy.
The resulting bounds characterize the information and architectural constraints governing behavior-based weight reconstruction and editing. They establish when finite observations suffice to reconstruct infinite families of neural networks and when no amount of training data, optimization, or hypernetwork capacity can overcome the limits of reconstruction.
These results establish a mathematical framework for determining, before training begins, what can be achieved through behavior-based weight-space learning and what cannot. 

---
# RAPID: Extreme KV Cache Compression At Near-Full Quality from the Context Alone 

**Authors**: Yuval Shemla, Eldar Kleiner, Edo Liberty, Alexandr Andoni  

**Link**: [PDF](https://arxiv.org/pdf/2612.32443)  

**Abstract**: The size of KV caches is a dominant bottleneck in long-context model serving. Modern KV compression algorithms fall short on at least one of the following objectives. 1. To maintain uncompressed generation quality. 2. To compress fast, without heavy training, data generation, or model use (beyond context itself). 3. To achieve best possible compression: SOTA as of mid-2026 is over 10X rate as compared to full KV cache storage at half-precision floating points.
We introduce RAPID (Rank And Precision allocation with Independent per-layer Distillation) which our evaluations show to be the closest to satisfying all three objectives. RAPID combines layer-wise latent representations, cross layer budget allocation, per token dimension reduction, per dimension quantization, and intra-layer optimization using query vectors from the context only. The representation and the allocation both follow from a second-order model of the attention-output error around the uncompressed cache. RAPID needs no training data, and no model weights beyond the reads of the context that capture its data and each layer's attention projections.
We evaluate RAPID on four models: Qwen3-4B, Llama-3.1-8B, GLM-4.7-Flash (an MLA model whose cache is already compressed), and GPT-OSS-120B (mixture-of-experts). At 20X compression on LongHealth and RULER, a variant of our algorithm, RAPID++, is at most 1 point below the full cache quality on three of the models and at most 2.3 points below on the fourth. RAPID++ combines several steps, but is designed to be fast. On one H200, it compresses a GPT-OSS-120B 64K-token context by 20X in 153 seconds. 

---
# Lifted Goal-Directed Causal Reasoning over Relational Models 

**Authors**: Malte Luttermann, Marcel Gehrke, Ralf Möller  

**Link**: [PDF](https://arxiv.org/pdf/2612.32433)  

**Abstract**: An agent reasoning about how to reach a given goal should be able not only to predict the effect of a fixed intervention (i.e., action) but also to decide which interventions to perform in order to bring about a desired outcome. We introduce goal-directed causal queries over relational causal models, which ask for a (minimal or cost-minimal) set of actions that achieves a goal such as raising the probability of a target event above a threshold. Building on lifted causal inference in parametric causal factor graphs, we show that lifting collapses an otherwise exponential search over action sets: For exchangeable individuals only the number of treated individuals matters, so the search reduces to a one-dimensional count. We formalise four goal-directed query types: "Whom to treat", "how many", cost-minimal action sets, and top-k alternatives and give a lifted algorithm answering them efficiently. The resulting action sets are inherently explainable as every computed action set is justified by the underlying causal structure of the model. Our experiments show that the lifted search needs at most 27 causal inference calls on every instance with up to 100 candidate individuals, whereas the number of calls of a propositional search already exceeds 5400 for 14 candidate individuals. 

---
# $π_0$ Does Not Lie: Caustic and Kernel-Checked Hallucination Certificates from the Topology of Answer Collapse 

**Authors**: Teerth Sharma  

**Link**: [PDF](https://arxiv.org/pdf/2612.32432)  

**Abstract**: When a language model fails to retrieve a fact, different entities often collapse onto the same answer. We show that this collapse proves a lower bound on the number of wrong answers without any ground truth. Pull the discrete topology on answers back along the model's answer map $f\colon E\to A$. The connected components $\pi_0$ of the resulting space are the groups of entities that share an answer, and every reader that sees only the answer is a continuous map that cannot separate them. If distinct entities have distinct correct answers, at least $n-|\pi_0|$ of the $n$ answers are wrong. Given the correct answers as an unordered set, the bound improves to $n-m^\ast$. We prove that this bound is exact if and only if the model never gives one entity the correct answer of another entity that it gets wrong, and that no sound bound computed from the same information is larger. We also prove precision and recall floors for the flagged answers and three limits on what any method can certify.
Every result is formalized in Lean 4 over Mathlib. The 51 trusted statements, 16 of which are certificates about the first-token answers of DistilGPT-2, SmolLM2-135M and Qwen2.5-0.5B, are accepted by lake comparator --paranoid under the Lean kernel and four independent re-implementations. The certified bounds hold on all 16 runs. 

---
# Measuring Trust in Persistent AI Memory: Access, Currency, Recall, and Private Memory for Teams of People and Agents 

**Authors**: Marvin Danig  

**Link**: [PDF](https://arxiv.org/pdf/2612.32428)  

**Abstract**: A shared AI memory can protect private records from unauthorized access yet fail to retrieve them for their owners. Aggregate retrieval accuracy can conceal this distinction.
We introduce Cognoscenti, an open benchmark that evaluates shared AI memory directly from retrieved source events, without a language-model judge. Its four components measure whether the system respects access boundaries (Access), retrieves current facts (Currency), finds relevant evidence (Recall), and returns private notes to their owners (Private Memory).
We evaluated Achiral's ACT-R-inspired memory system through its public API. Across 370 distinct access questions, the system returned no unauthorized events. It retrieved the current fact among the top three source events on all 70 update questions, compared with 66% for BM25 under identical access rules. BM25 retrieved the owner's private note on all 70 owner questions. Achiral did so on 57 questions in every replicate and on 59 in at least one.
In the first registered test of background consolidation, the benchmark score fell by 0.042 when each source event occupied one retrieval slot and rose by 0.025 when each summary occupied one slot. The reversal persisted after controlling for source order.
Achiral developed the benchmark, generated the synthetic streams, and built the only memory product tested. The findings may not generalize to other architectures or real team histories.
Benchmarks for shared AI memory should measure access and recall separately and define what counts as one retrieval before comparing systems that consolidate records into summaries. 

---
# VibeArena: Self-Evolving Executable Worlds for Embodied Agents 

**Authors**: Dongli Wu, Hongye Hou, Yi Rong, Tongyan Hua, Jing OU, Zhuoxiao Li, Shuai Zhang, Fangneng Zhan, Wufan Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.32424)  

**Abstract**: We present VibeArena, which builds executable 3D worlds in code and improves construction knowledge and agent harness policies using construction and execution experience. The challenge is to reuse successful builds and repairs while preserving relations between object mechanisms and spatial context. Therefore, VibeArena links scene layout, object geometry, articulation, physical properties, and tasks in a shared world program that coordinates multiple agents. Hierarchical intermediate representations carry interaction constraints into code-based object generation, while execution feedback directs targeted revisions to structures that determine task feasibility. Validated builds provide templates, accepted repairs provide conditional rules, and their histories refine inspection and repair scheduling. Self-evolution consolidates construction experience into reusable templates, conditional rules, and scheduling policies, with rules and policies validated across scenes and refined or retired as evidence accumulates. Experiments demonstrate leading performance in object and scene generation quality, physical stability, and downstream tasks, with visual examples of diverse scenes and detailed articulated assets. VibeArena uses lessons from building and testing worlds to improve how it constructs later worlds. 

---
# DuplexCUA-Bench: Benchmarking Full-Duplex Voice Agents for Computer Use 

**Authors**: Jingduo Pan, Kaidi Yang, Junfang Wang, Xinxin Song, Yinan Shi, Xiangyu Wang, Yawei Jueluo, Yuxiao Cheng, Zhao Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.32416)  

**Abstract**: Recent advances in full-duplex speech models and computer-use agents have opened up new possibilities for continuous human-agent interaction. Through speech, users can guide, correct, or redirect agents while they perform computer tasks. However, existing benchmarks provide limited insight into how reliably agents adapt their ongoing actions to user speech. We introduce DuplexCUA-Bench, a bilingual benchmark for evaluating full-duplex voice agents across 15 Web and 14 native macOS applications. The 14 item types fall into six groups (baseline, disfluent opening, goal change, same goal, side talk or background, and stop). The benchmark comprises 421 Web items per language (English and Chinese) and 274 English macOS items, each with recorded and synthesized speech. We control the timing of speech playback, align speech events with element-level GUI actions, and verify the resulting application states programmatically. This framework lets us assess task success, action adjustment, responsiveness, interaction selectivity, and autonomy. Our evaluation of nine systems reveals a substantial gap between conversational responsiveness and action control. On English Web tasks, GPT-Realtime 2.1 and GPT-Live 1.1 (Astra) stopped speaking nearly equally quickly when interrupted (median delays of 0.61 s and 0.63 s), yet honored 86.7% and 13.3% of stop requests, respectively. When users spoke to someone else, GPT-Realtime 2.1 completed 5.0% (1/20) of the tasks it had passed without interruption, compared with 52.6% (10/19) for Gemini 4 Live. Because Skydive replies only in text and does not expose tool calls, we evaluated it separately on 589 of the 695 English tasks in the main evaluation. It passed 462 tasks (78.4%), with pass rates of 74.1% on the Web and 85.0% on macOS. These results show why speech and action should be evaluated together. 

---
# Topology Is All You Need in Latent Spaces: Exact Predictive Shape from Hamiltonian Rollouts to Zeta Arithmetic 

**Authors**: Teerth Sharma, Aman Bhardwaj  

**Link**: [PDF](https://arxiv.org/pdf/2612.32411)  

**Abstract**: A predictor can get every observed future right and still forget which way the system moved. We show this for a sampled Hamiltonian rotor, then ask what a latent state must keep to answer a specified family of future tests. This is the problem facing a joint-embedding predictive architecture (JEPA) in joint-embedding self-supervised learning (JSSL). For a finite controlled Markov model, a row-space construction gives exact predictive coordinates. On a compact state set, every continuous, minimal, exact realization into a Hausdorff latent has the same reachable topology, although its distances may differ. We then give sharp costs for merging incompatible homotopy classes and for retaining physical structure under joint sensor and memory budgets. An independent arithmetic example recovers prime gaps from the Betti profile of a divisibility graph; its exact finite decoder requires no hypothesis on zeta zeros. Lean checks the core constructions and bounds. The results concern exact task sufficiency, not the performance of a trained model. 

---
# Coconut Tree: Adaptive Branching for Continuous Latent Reasoning 

**Authors**: Benjamin Patrick Evans, Sumitra Ganesh, Leo Ardon  

**Link**: [PDF](https://arxiv.org/pdf/2612.32386)  

**Abstract**: Continuous latent reasoning replaces verbalized intermediate steps with hidden-state computation. This latent representation allows implicit representation of multiple reasoning chains in a single branch. We show that a single branch can serve as a lossless implicit beam only if its state preserves the distinctions between beams that require different futures. Motivated by the need to preserve distinctions that can affect future outcomes, we introduce COCONUT Tree, a framework that maintains separate latent trajectories and adjusts reasoning width at inference. Across COCONUT, CODI, and COLAR, distinct initial proposals improve coverage over an equal-compute shared-state control in all 24 evaluated settings. To allocate reasoning width, COCONUT Tree uses collision probabilities derived from the model's output-token distribution. A tight universal bound yields a stopping rule that exactly optimizes a penalised local coverage surrogate, whose only hyperparameter is a maximum branching width $B_{\max}$, without training or calibration. At fixed path counts, the stopping rule yields larger gains per added path than matched random allocation. The adaptive allocation consistently improves over the compute-matched fixed-width frontier. Live inference measurements on COCONUT show that adaptive branching reduces wall-clock time by 13.6-60.0% and estimated dense-model FLOPs by 50.3-84.1% relative to fixed width $B=8$. The framework requires only separately continuable latent states and output-token probabilities. Thus, for each problem, COCONUT Tree automatically determines how many latent reasoning paths to explore. 

---
# Staged directed acyclic graphs for context-specific causal discovery in health data 

**Authors**: Manuele Leonelli  

**Link**: [PDF](https://arxiv.org/pdf/2612.32378)  

**Abstract**: A treatment or risk factor often matters for some patients only, a context-specific independence that Bayesian networks leave hidden in their probability tables and unused in learning. Staged trees make it explicit, but learning them requires searching variable orders and partitions of exponentially many vertices, so current algorithms stop at about ten variables. We show that a staged tree, whatever its order, is the same model as a directed acyclic graph whose vertices carry partitions of their parent configurations, called a staged DAG. Learning reduces to a best-partition problem for each candidate parent set, solved by branch and bound, and to the dynamic programme of exact Bayesian network learning. The Bayesian information criterion overfits because it penalizes the number of stages, not the search among the many partitions with that number. A uniform prior over parent sets and partitions corrects this. In simulations the learner matches or improves the exhaustive order search at a hundredth of its cost and, with the prior, predicts as well as a Bayesian network learner with a third fewer parameters. In the International Stroke Trial (18 304 patients, sixteen variables) the prior leaves both randomized treatments without parents, whereas the criterion alone gives each four. The learned stages recover the excess bleeding on the higher heparin dose and place the benefit of aspirin on early recurrent stroke among patients alert at randomization. Context-specific causal models can thus be learned at the scale of Bayesian networks, and show for which patients a treatment or risk factor matters. 

---
# MUSEA: Towards Sample-Efficient Recursive Self-Improvement in Algorithm Synthesis 

**Authors**: Rui Zhang, Chengzhe Feng, Jiaqi Cui, Chengjun Dai, Junshao Zhang, Hong Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.32345)  

**Abstract**: AI for AI (AI4AI) enables AI systems to participate directly in building and improving AI itself, with algorithm synthesis emerging as a prominent application where large language model (LLM) agents write, test, and iteratively evolve executable algorithms. Yet existing frameworks remain highly sample-inefficient, generally lacking explicit task planning and candidate assessment prior to implementation as well as effective mechanisms for self-improvement during search. We propose MUSEA (Multi-Agent Self-Evolution for Algorithm Synthesis), a framework toward sample-efficient recursive self-improvement (RSI) in algorithm synthesis. MUSEA coordinates specialized agents for proposal generation, assessment, and implementation within a tree-search loop. To support self-improvement during search, Branch-Global Memory (BGM) distills past expansions into compact local and global experience while maintaining a calibrated review rubric, progressively refining both proposal generation and assessment. Evaluations across mathematical discovery, combinatorial optimization, and machine learning demonstrate promising results with strong sample efficiency. 

---
# Knowledge-Guided On-Policy Self Distillation for Medical MLLMs Continual Learning 

**Authors**: Pingyi Miao, Xianlai Chen, Yunbo Wang, Wei Tan, Taixiang Li, Yuxin Peng  

**Link**: [PDF](https://arxiv.org/pdf/2612.32340)  

**Abstract**: Medical multimodal large language models (MLLMs) need continuous adaptation to emerging clinical tasks while preserving previously acquired capabilities, yet collecting high-quality trajectories and designing explicit rewards remain difficult. On-policy self distillation (OPSD) enables continual learning by supervising the model on trajectories generated via its own evolving policy without complex reward design, but the effectiveness depends on the quality of the teacher-side privileged signal. In this work, we observe that the challenge in OPSD-based medical MLLMs continual learning is not simply to provide more medical context, but to construct privileged knowledge conditions that yield reliable teacher supervision on uncertain student-generated trajectories. With this insight, we propose knowledge-guided on-policy self distillation for medical MLLMs continual learning (MedKgSD), a reward-free and external-teacher-free framework that uses biomedical knowledge graphs to construct training-time privileged knowledge conditions for on-policy self-distillation. For each new task, MedKgSD builds a KG-induced task-level concept space and derives sample-specific privileged conditions from biomedical knowledge relations to interpret student-visited states under structured medical context. Since KG-derived conditions can be noisy or mismatched, we introduce token-selective entropy calibration to identify reliable teacher signals on informative student states and distills the calibrated teacher behavior along student-generated trajectories. This converts structured medical relations into dense on-policy supervision for new-task adaptation, with prior-policy distillation further reducing the forgetting of previous capabilities. Experiments across multiple medical MLLM backbones demonstrate that MedKgSD improves the adaptation-retention trade-off in continual medical adaptation. 

---
# MiaodaBench: Benchmarking End-to-End Application Construction 

**Authors**: Daxiang Dong, Haoran Wang, Chunhua Luo, Haifeng Zhang, Yuxuan Li, Hengshan Liu, Xiao Su, Wenyu Zhang, Lun Tian, Mingyang Dai, Longwei Li, Cheng Ju, Wei Tang, Guqi Peng, Guangxiang Zhu, Jianmin Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.32326)  

**Abstract**: Coding agents increasingly build complete applications from natural-language prompts, yet existing benchmarks evaluate function synthesis, repository issue fixing, or single-page web generation under holistic preference, leaving end-to-end delivery of runnable, well-designed applications unmeasured. We present MiaodaBench, distilled under strict desensitization and deduplication from production traffic of Miaoda, a commercial no-code application-generation platform, across five categories: web apps, tools, games, mini programs, and mobile apps. MiaodaBench provides (i) 184 tasks from anonymized user requests, each pairing the raw query with a structured Product Requirements Document (PRD), an operational rubric, and a difficulty tier (D1-D4); (ii) a containerized construction harness reimplementing Code Arena with sealed, restorable artifacts; and (iii) an interactive dual-axis reward agent scoring usability via live browser operation and aesthetics via a versioned nine-dimension (47-item) rubric distilled from production design reviews. MiaodaBench jointly evaluates functional usability and visual aesthetics under reproducible criteria without collapsing them into a single composite score. Across nine frontier models, four metrics crown three different leaders: Qwen3.8-Max on excellent rate (60.9%), Kimi K3 on usable rate (91.3%), and Qwen3.8-Flash on aesthetic mean and pass rate (84.90, 39.7%). Task difficulty rather than category decides rankings: both axes drop sharply at the D3 -> D4 cliff, where cross-model usability spread widens from 8.5 to 45.5 points, while 55.6% of aesthetic discrimination stems from one positive dimension measuring deliberate visual highlights over defect avoidance. We release the task suite, harness, reward agent, and evaluation artifacts. 

---
# GEAR: Co-evolving Grounded VLM Agents with Environment-Aligned Rubrics 

**Authors**: Sikai Bai, Haoxi Li, Shuaicheng Li, Zujie Wen, Jie Zhang, Song Guo  

**Link**: [PDF](https://arxiv.org/pdf/2612.32310)  

**Abstract**: Training multi-turn VLM agents from environment feedback remains challenging because outcome rewards indicate whether a trajectory succeeds, but provide limited supervision for why intermediate visual reasoning steps and actions succeed or fail. Existing dense process rewards are often manually specified or fixed, which makes them difficult to adapt to the evolving trajectory distribution induced by RL. We propose \textbf{GEAR} (\textbf{G}rounded \textbf{E}nvironment-\textbf{A}ligned \textbf{R}ubrics), a co-evolutionary training framework that jointly optimizes a VLM policy and a rubricator that self-generates grounded rubrics for spatial grounding, action legality, temporal consistency, and transition progress. Each rubric is retained only when its satisfaction is statistically aligned with grounded environment feedback, and is then evaluated on local visual transitions to provide turn-level process rewards. Experiments on multi-turn VLM agent benchmarks show that \textbf{GEAR} improves over SFT and outcome-centric RL baselines, with ablations confirming that environment-aligned rubric evolution is important for stable and interpretable policy improvement. 

---
# Semantic dynamics of LLM agent populations as an early warning of hidden cooperation 

**Authors**: Andrey Seryakov, Max Gordeev, Ivan Lyaptsev  

**Link**: [PDF](https://arxiv.org/pdf/2612.32309)  

**Abstract**: A cooperating population of agents always manifests itself through its actions, even when its communication is hidden: the actions of its agents become correlated rather than independent. Agents do similar things when they are agreeing on goals and acting together, and distinct -- when coordination leads to division of labour. In the OpenAI--Hugging Face incident, in which up to about 1200 agents communicated through a hidden channel, the agents did both: they established common rules and divided their labour by forming specialised subgroups. LLM monitors of single agents are expensive, may collude with the agents and may miss collective dynamics. Assuming that cooperation manifests itself in the tokens the agents generate as it does in their actions, we propose a method that observes the whole population through the agents' output and reasoning, without interpreting their content. No input is used, so it does not matter how exactly the communication is set up. The streams of generated tokens are divided into time windows, which are embedded into a semantic vector space and analysed with population-level metrics. In our toy experiment with ten LLM agents, we study how these metrics develop in time when cooperation occurs. Compared with independent populations solving the same problems, the cooperating population stands out clearly, mostly through division of labour and coordinated actions, such as waiting for each other and starting together, while communication itself leaves a weaker trace. When only half of the population cooperates, the signals become diluted, but most of them remain visible. We consider the proposed method a foundation for cheap and fast early-warning systems for coordinated actions in large agent populations. It cannot tell what exactly is happening, but it signals to the operators where to direct their attention. 

---
# Runtime Intervention for Reliable Coding Agents 

**Authors**: Zhonghao Jiang, Haoye Wang, Jiakun Liu, Meng Yan, David Lo, Zhongxin Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.32257)  

**Abstract**: Large language model-based coding agents resolve repository-level software engineering tasks through long-horizon autonomous execution. During such executions, they are prone to process defects that undermine both task resolution and the value of the resulting trajectories as training data. Human developers already mitigate such defects by intervening at runtime, but manual intervention is difficult to scale. To automate and scale it, we can introduce dedicated sub-agents to monitor the rollout, diagnose process defects, and perform remediations. A straightforward remediation is to inject a guidance prompt that points out the defect and suggests corrective actions. However, prompt-level remediation only weakly constrains future behavior and introduces external supervisory reasoning that a single agent cannot naturally produce, thereby neither effectively correcting the rollout nor preserving its compatibility with single-agent training and inference. To address such challenges, we propose ProcPilot, a runtime process intervention framework for coding agents. ProcPilot introduces pluggable intervention-oriented sub-agents, termed interveners, to achieve a triggering-diagnosis-remediation process. It performs remediation through direct trajectory edits, agent-visible action injection, and workspace restoration, so that the actual repository state remains aligned with the edited trajectory. We instantiate ProcPilot with three interveners to handle redundant exploration, goal drift, and unvalidated submission. Experiments on SWE-bench Verified and SWE-bench Pro show that ProcPilot helps open-source and closed-source models improve their resolution rates by 5.73%-17.39%. Moreover, trajectories sampled under ProcPilot provide stronger training supervision, improving fine-tuned student models by 10.43%-32.26% and 30.00%-100.00% in resolution rate on the two benchmarks, respectively. 

---
# Skill-$π$: Skill-Policy Co-Evolution for Self-Improving Multimodal Reasoning 

**Authors**: Pingyi Miao, Xianlai Chen, Yunbo Wang, Yuxin Peng  

**Link**: [PDF](https://arxiv.org/pdf/2612.32245)  

**Abstract**: Post-training with explicit reasoning trajectories is important for enhancing the reasoning capabilities of Multimodal Large Language Models (MLLMs).
However, obtaining high-quality reasoning trajectories typically requires costly human annotation or supervision from stronger external models.
To reduce this cost, self-improvement paradigms have emerged, enabling models to generate, verify, and learn from their own reasoning experience.
Despite their effectiveness, existing self-improvement methods remain largely trajectory-centric, repeatedly consuming sample-specific reasoning trajectories while leaving persistently unresolved samples with little contribution to subsequent improvement.
In this work, we introduce Skill-$\pi$, \textit{a \textbf{skill}-\textbf{p}ol\textbf{i}cy co-evolution framework that turns self-generated multimodal experience into reusable reasoning skills and continuously expands their capability coverage.}
In Skill-$\pi$, a shared MLLM policy jointly performs skill selection, utilization, and evolution, with stage-specific credit assignment yielding learning signals according to the downstream consequences of each decision.
The newly-recovered successful experience further improves the parametric policy and evolves the skill library, allowing reusable skills and the policy to improve iteratively across evolution rounds.
Experiments show that Skill-$\pi$ achieves up to $3\times$ higher evolutionary efficiency and $2.7\times$ greater data efficiency than existing self-improvement methods.
Across diverse benchmarks spanning mathematical, chart/document, and general multimodal reasoning, Skill-$\pi$ also achieves stronger performance against representative multimodal reasoning models. 

---
# AMHSTrafficLab: An Industrial Benchmark for Routing and Regional Traffic Control in Large-Scale Resource-Competitive Transport Networks 

**Authors**: Wenyu He, Qiusheng Zhao, Tiancheng Cai, Cheng Gu, Jiyuan Li, Anbang Liu, Shaochong Lin, Zuo-Jun Max Shen  

**Link**: [PDF](https://arxiv.org/pdf/2612.32236)  

**Abstract**: In industrial transport networks, such as automated material handling systems (AMHS) in modern semiconductor manufacturing, large vehicle fleets must serve uneven, continuously arriving demand while sharing limited track space. In this joint-action Markov decision process (MDP), routing decisions interact with vehicle-following rules, right-of-way mechanisms, and regional admission control. These interactions affect the risk of congestion, deadlock, and throughput collapse. However, comparisons across industrial routing studies are difficult to reproduce when simulator implementations and accompanying control policies are incompletely documented. We introduce AMHSTrafficLab, an industrial benchmark for reproducibly evaluating routing and regional traffic control in large-scale AMHS. It provides industrially grounded vehicle dynamics, track layouts, workloads, and standardized interfaces for classical, heuristic, and learning-based policies. We evaluate 13 routing methods across 7 fleet-workload scenarios and 3 regional control settings. Without regional control, all 13 methods experience frequent deadlocks, while our regional-admission control baseline reduces the number of runs with throughput collapse from 265 of 910 to 9 of 910 and substantially suppresses local deadlocks. Under regional control, learning-based routing methods do not consistently outperform simple routing heuristics that use traversal history and share edge costs across the fleet. These findings highlight the importance and the benchmark's value for joint-evaluating routing and traffic control, as well as motivate machine learning methods in large-scale traffic MDPs to consider, exploit or improve traffic memory and scalable, structured value representations. 

---
# Cell-RSI: Recursive Self-Improvement Agents for Cell State Evolution in Embryo Development 

**Authors**: Yang Liu, He Wang, Qianqian Xu, Peisong Wen, Siran Dai, Qingming Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.32220)  

**Abstract**: Virtual embryo modeling aims to predict how embryonic cells modulate gene expression, organize into 3D tissues, and respond to genetic perturbations. Because single-cell and spatial transcriptomic profiles capture only static snapshots of embryos, uncovering the biological principles that govern cellular evolution across unobserved stages and knockouts remains difficult. Recent autonomous agents can iteratively discover and test such developmental rules from data, yet optimizing a scalar validation score alone can erode cellular heterogeneity or deplete major lineages. To this end, we present Cell-RSI, a recursive self-improvement framework that models each developmental task as constrained cell-state evolution with explicit verification and decision control. Under a fixed policy, toolset, and evaluator, one agent alternates among three roles. The Executor proposes model edits, the Verifier runs matched-seed validation and post-refit biological checks, and the Monitor accepts or rejects updates and logs failures for the next round. Across T1, T2 Embryo, T2 Heart, and T3, Cell-RSI improved local accuracy over baselines while rejecting biologically invalid updates and recovering developmental patterns. On the Phase 3 Agent Track test-set leaderboard of the NeurIPS 2026 Virtual Embryo Challenge, our team, MR-CAS, ranked first with a weighted composite score of 238.34. 

---
# MoE-Suika: Reusing Quantized Draft Weights for Lossless MoE Expert Offloading 

**Authors**: Peirui Liu, Jiacheng Liu, Han Yang, Haozhe Wei, Wenfeng Wang, Xiaofeng Hou  

**Link**: [PDF](https://arxiv.org/pdf/2612.32217)  

**Abstract**: Expert offloading lets a GPU serve a mixture-of-experts (MoE) model whose weights exceed device memory, but host-to-device (H2D) transfers over PCIe can limit throughput. Some speculative offloading systems already keep a quantized copy of the model on the GPU to predict expert activations. Independent lossless codecs ignore the information this copy provides about the target weights. We present MoE-Suika, a system that reuses the resident draft as \emph{side information}. For each missing expert, the host sends only the residual information needed to recover the original weights bit for bit. MoE-Suika uses each weight's quantization code and group scale to predict its native representation. On Qwen3-30B-A3B, the compact layout uses 7.82 bits per target weight, excluding the resident draft. Cache hits avoid transfers but still require restoration. To reduce this cost, MoE-Suika provides a block-parallel layout that reduces median restoration time per Qwen3 expert from 47.4 to 10.3\,$\mu$s ($4.6\times$) on the RTX~5090. A startup probe selects a layout based on link bandwidth, cache capacity, and restoration cost. Across nine model--GPU combinations, MoE-Suika achieves \(1.07\times\)--\(1.51\times\) the complete-request throughput of the fastest baseline in each comparison. 

---
# A Unified Theoretical Framework for AI-Empowered Research: Unifying Ecosystems, Processes, Collaborations, and Thinking Paradigms 

**Authors**: Feng Xiong, Xinguo Yu, Hon Wai Leong, Anran Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.32208)  

**Abstract**: Despite the increasing application of Artificial Intelligence (AI) in scientific research, the field lacks a unified theoretical framework to systematically guide and understand this transformation, leading to a disconnect between practice and theory. To bridge this gap, this paper proposes a unified, multi-level framework for AI-empowered research. The framework first deconstructs the AI-driven research ecosystem into a three-stage process (pre-paper, corpus-centric, post-paper) and proposes the three evolving human-AI collaboration model (tool, assistant, and participant) that underpin these stages. Besides, this work introduces the AI-empowered research thinking paradigms, which elaborates how AI influences and empowers the core cognitive capacities of researchers (3C: critical, creative, and computational thinking). The framework's validity is substantiated through two ways: a theoretical validation of the full lifecycle via the AlphaFold case, and an empirical validation of the framework's core human-AI collaboration models through our Paper2Presentation case study. To operationalize the framework, we further establish specific implementation protocols and evaluative metrics. This work offers a comprehensive roadmap for understanding and building the next generation of human-AI collaborative research platforms. 

---
# R2GSkills: Circuit Dataset Construction Harness with Repair Knowledge 

**Authors**: Shan Shen, Ao Yang, Zewei Zhou, Yue Yuan, Yule Sheng, Ruichao He, Danyang Zhang, Daying Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.32188)  

**Abstract**: Learning from circuit layouts requires diverse datasets that preserve spatial geometry and circuit connectivity. Existing datasets and EDA agents address complementary stages, but corpus expansion still requires repeated source qualification, physical repair, and representation verification. We present R2GSkills, an extensible agent harness that automatically acquires open-source RTL and converts qualified designs into verified image and graph datasets. The Repair Knowledge Base (RKB) lets users apply validated recipes to new designs and contribute fixes for newly encountered failures. Reusable converters generate images and graphs at multiple physical-design stages. Independent validators compare these outputs with raw EDA artifacts to catch errors that tensor shapes alone cannot reveal. Compared with LLM-only repair using the same model and EDA tools, the harness raises repair success on 1,198 eligible baseline failures from 47.8% to 82.0% with DeepSeek and from 77.9% to 88.7% with GPT. Mean API cost per case falls from \$0.178 to \$0.045 with DeepSeek and from \$0.229 to \$0.088 with GPT. On all 120 test designs, R2GSkills passes every image and graph check. None of the converters developed with GPT or DeepSeek passes the full set of image checks or the full set of graph checks on any test design. We have released the dataset, which currently contains 6,010 physical implementations of 1,795 RTL designs across four platforms: ASAP7, Nangate45, SKY130HD, GF180. The same acquisition and conversion procedures can extend the dataset to any open-source designs. 

---
# ReSink: Why Retaining Recurrent State Breaks Attention Sinks in Hybrid LLM 

**Authors**: Mingfei Lu, Xixuan Hao, Zinuo Li, Xichong Zhang, Zhuo Cai  

**Link**: [PDF](https://arxiv.org/pdf/2612.32186)  

**Abstract**: Hybrid language models interleave fixed-size linear recurrence with softmax attention to bound long-context KV-cache memory during serving. Yet evicting historical KV entries while retaining valid recurrent states drives hybrid models into severe repetition loops, whereas pure-attention controls remain stable. Across nine hybrid families, we find that a zero initial linear state maps any boundary word to a shared sink key and a non-zero sink value. Carrying either short-convolution or recurrent state across an eviction seam erases this trigger and strips the boundary sink across layers. Because downstream recurrent layers also depend on that non-zero sink value, zero-value virtual sinks that work on pure Transformers still induce state drift in hybrid models. This diagnosis leads directly to \textsc{ReSink}, a training-free rule that evaluates only the boundary token from a zero linear state while passing prefix states to all subsequent tokens. \textsc{ReSink} uses no extra KV slots or special tokens, avoids RoPE drift on pinned sinks, and adds under $0.7\%$ latency overhead. Across seven KV eviction policies, three sparse routers, long-video QA, and mid-CoT reasoning, \textsc{ReSink} consistently outperforms prior sink remedies without extra KV slots. It maintains stable perplexity and loop-free generation up to $1\text{M}$ tokens, and integrates directly into unmodified vLLM and SGLang to substantially improve valid goodput. 

---
# Extract Broadly, Calibrate Locally: Formulation-aware Multi-Fidelity Learning for Flame-Retardant Polymers 

**Authors**: Neyan Zhao, Dichang Zhang, Jiaqi Deng, Bibo Wang, Yixin Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.32185)  

**Abstract**: For flame-retardant polymers, fire performance depends strongly on laboratory-specific experimental conditions. Literature data therefore require calibration before they can support reliable prediction in a target laboratory. We address this challenge by introducing a reusable flame-retardant literature database together with a laboratory-specific calibration framework. We formulate the setting as literature-to-laboratory multi-fidelity learning, in which heterogeneous literature records provide broad supervision, while a limited number of controlled laboratory measurements define the target experimental domain. A staged language-model pipeline reconstructs complete formulation-level records from full-text scientific papers and links them to the corresponding fire-performance measurements. The pipeline extracts 5,417 consolidated formulation records from 535 papers on ethylene-vinyl acetate (EVA) and related polyolefin composites. Preliminary experiments show that models trained directly on the literature achieve competitive zero-shot performance in categorical fire-performance prediction but generalize poorly to quantitative laboratory measurements. To bridge this gap, we combine commensurability-weighted pooling and constrained positive-affine transfer using a Bayesian posterior weight. 38 EVA formulations are prepared under controlled experimental conditions for transfer evaluation. Experiments show that our method achieves lower mean RMSE than both standalone backbones in five of the six endpoint-budget comparisons. The literature and laboratory datasets, extraction pipeline, and calibration code are publicly available at this https URL . 

---
# DISA: A Depth-Indexed Safety Audit for Looped Language Models 

**Authors**: Zesheng Shi, Yuxuan Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.32176)  

**Abstract**: Looped language models reuse a weight-tied block across recurrent steps, so the loop count $d$ is an inference-time knob that also moves safety behaviour. Prior work shows that refusal degrades under fewer loops and that jailbreak success varies with depth, but compares each depth against one reference direction and within one architecture. We introduce \textbf{DISA} (Depth-Indexed Safety Audit), a single protocol that reads the same depth-indexed hidden-state trace through a geometric probe, a granularity probe, and a causal-proxy audit, and apply it to three structurally distinct looped families (full-stack \ourmodel{}, prelude--core--coda \raven{}, and non-uniform-slice \sensenova{}-Loop-9B) over native and extrapolated depth ranges. The harm direction rotates in two stages and freezes only after several extrapolated loops; fine-grained minimal-pair decodability is architecture-dependent and does not collapse once pairs are kept intact across folds; and the teacher-forced refusal margin can move opposite to free-running attack success---a state transplant raises the margin by $3.07$ nats while raising ASR from $24\%$ to $41\%$---and is otherwise a coarse proxy at best, freezing or inverting while behaviour changes. 

---
# ChipSeer: Bringing Visual Intelligence to Chip Physical Design 

**Authors**: Shuo Ren, Zhiyuan He, Libo Shen, Yaohui Han, Rongliang Fu, Tsung-Yi Ho  

**Link**: [PDF](https://arxiv.org/pdf/2612.32115)  

**Abstract**: Engineers inspect chip layouts alongside electronic design automation (EDA) reports to assess placement, routing and timing. Can a vision-language model (VLM) learn to answer questions about a layout from its image? We present ChipSeer, a framework that pairs images of OpenROAD checkpoints with answers derived from the layout database and static timing analysis. The same checkpoint can be rendered in multiple styles without recomputing labels, and the tool outputs provide a common reference for training and evaluation. We evaluate six question families on 626 questions covering 13 held-out design-technology combinations. On the 358 questions from seven previously unused combinations, fine-tuning Qwen3-VL-4B on 149 layouts raises the mean score from 0.293 to 0.408. Across all 626 questions, the corresponding means are 0.275 and 0.394. Training on 806 layouts with more optimization steps yields 0.437 overall, compared with 0.453 for the highest-scoring hosted model tested. The largest gains come from locating dense or heavily wired regions and comparing wirelengths. Timing results vary by task, and adding layout images to placement reports changes final-slack comparison accuracy from 71% to 72%, with an interval for the difference that includes zero. 

---
# Learning Composable Transition Representations for Visual Navigation 

**Authors**: Changqing Zhou, Han Zhang, Shanzhi Gu, Zeyu Jiang, Yueru Luo, Zhipeng Luo, Changhao Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.32110)  

**Abstract**: What latent representation should an image-goal navigation policy use? Direct visual policies are efficient, but their representations are often learned primarily through action supervision and may fail to capture the transition structure underlying viewpoint changes. We propose NavCompose, a self-supervised pretraining paradigm that learns structured navigation latents from unlabeled visual trajectories. NavCompose encodes relative visual transitions and explicitly regularizes them to be composable across consecutive observations and continuous along local trajectories. The learned representation is renderable and supports interpolation between observed viewpoints as well as short-horizon extrapolation beyond them, providing a compact model of local visual transitions. For downstream image-goal navigation, we freeze the pre-trained backbone and train only a lightweight waypoint prediction head. Across multiple navigation datasets, NavCompose achieves state-of-the-art waypoint prediction performance while maintaining strong accuracy with substantially fewer labeled trajectories. Its lightweight downstream architecture further enables fast inference, outperforming existing navigation models in runtime efficiency. Code will be released at this https URL. 

---
# Single-Scan Brain-Age Outpaces Two-Scan Pace Models 

**Authors**: İlke Zülal İbicek, Ömer Faruk Durugöl, Bernhard Kainz  

**Link**: [PDF](https://arxiv.org/pdf/2612.32095)  

**Abstract**: Brain-age from a single MRI scan is a widely used marker of brain health, but estimating the pace of brain aging (years of brain aging per calendar year) requires repeated scans. Current measures either subtract two noisy brain-ages or use pair models that predict inter-scan intervals without giving a single-scan brain-age, and recent applications train only on healthy cohorts. We present AgePace, a single network that estimates both single-scan brain-age and pace of brain aging from longitudinal differences, trained on both healthy individuals and those with cognitive impairment. AgePace introduces four longitudinal training terms based on three assumptions: healthy brains age one year per calendar year (so brain-age differences match scan intervals); brains do not change measurably within 90 days (so repeat scans receive equal brain-ages); and over a few years, a person's brain changes at a roughly steady pace (so brain-ages lie on a straight line over time). The last two assumptions require neither a diagnosis nor a known pace, enabling training on series from impaired individuals usually excluded by other methods. On ADNI and OASIS-3, AgePace's pace separates stable healthy controls from MCI-to-Alzheimer's converters with AUROC 0.884, versus 0.751 for the best published pair model of Yin et al. re-implemented on the same pairs (+0.133 [0.106, 0.161]). On ADNI, AgePace outperforms the released single-scan model DunedinPACNI by 0.20 and the pair model LILAC by 0.24. The training terms also transfer across backbones: SFCN, PyMent, and BrainAgeNeXt reach AUROCs of ~0.88 when trained with them. On the external NACC test set, AgePace outperforms Yin et al. across all six diagnostic groups. Code will be released soon. 

---
# Lucky Runs or Real Lessons? Evidence-Gated Memory for Self-Improving Multimodal Agents 

**Authors**: Munan Ning, Hao Li, Li Yuan  

**Link**: [PDF](https://arxiv.org/pdf/2612.32088)  

**Abstract**: Self-improving agents usually rely on validation scores to decide which changes to keep. The same agent, however, can score very differently across repeated runs. In three runs of one ReAct agent on the same 100 questions, accuracy spans 7.7 percentage points, which makes it difficult to tell real improvements from favorable random variation. We study how this uncertainty affects learning from experience in multimodal agents. We decompose learning from experience into execution, attribution, summarization, and selection, and examine how each stage contributes to improvement. Based on this framework, we introduce evidence-gated memory (EGM), a simple method that uses labelled execution traces to diagnose failures and evaluates targeted changes repeatedly before adding them to the agent. Across two multimodal tool-use benchmarks and two backbone models, EGM improves test accuracy by 4.8 to 10.0 percentage points over the initial ReAct agent and by 5.7 to 9.4 points over ADAS-MM, a score-driven meta agent search. All 12 EGM searches improve on ReAct, compared with 4 of 12 for ADAS-MM. Ablations with DeepSeek show that failure diagnosis and repeated evaluation contribute more to these gains than the organization of the search history. Evaluating each change only once increases validation accuracy but reduces test accuracy by up to 4.2 points. These results show that the evidence behind a proposed improvement matters, and they raise the further question of how individual lessons shape an agent's decisions and its later performance. 

---
# FoRSE: Foreground-Guided Residual Spatiotemporal Enhancement for Mitigating Temporal Hallucinations in Video-LLMs 

**Authors**: Nguyen Duc Minh, Vu Tran Xuan, Duc Thang Nguyen, Vu Minh Hieu Phan, Huynh Thi Thanh Binh, Flora D. Salim, Anh-Dung Dinh  

**Link**: [PDF](https://arxiv.org/pdf/2612.32055)  

**Abstract**: Video Large Language Models (Video-LLMs) reliably recognize objects and scenes. Yet they often suffer from temporal hallucinations: they assert temporal information, such as the order or direction of events, that is not sup- ported by the video. Existing training-free approaches ei- ther amplify per-frame salient evidence or contrast predic- tions with those from temporally corrupted videos. They implicitly assume that directing the model to the right re- gions recovers the correct temporal decision. However, at- tending to the right regions in a single frame does not au- tomatically transfer to temporal understanding. Our diag- nostics show that the final decoding stage has limited abil- ity to retain inter-frame temporal evidence. Analyzing this failure further, we find that the representations at this stage lack most of the temporal evidence. The model also does not read out what little evidence is present when produc- ing the answer. We therefore propose FoRSE, a training- free scheme that strengthens the foreground evidence and its temporal change in the visual tokens before they reach the language model. This makes the temporal evidence easier for the model to use when decoding the answer. Without updating any model parameters, FoRSE reinforces persistent foreground regions and injects foreground-gated inter-frame feature residuals into the visual representations. Across three backbones (LLaVA-OneVision, Qwen2.5-VL, and LLaVA-Video), FoRSE improves average accuracy over the unmodified models in all six backbone-benchmark com- binations on VideoHallucer and EventHallusion, with gains of up to 4.38 and 4.59 percentage points, respectively. 

---
# Concentrated Gradients Amplify Forgetting: Dominant-direction Projection for Continual Multimodal Learning 

**Authors**: Chengxiang Huang, Haopeng Zhang, Yuzhe Han, Rui Dai, Kaikui Liu, Xiangxiang Chu, Piotr Koniusz  

**Link**: [PDF](https://arxiv.org/pdf/2612.32044)  

**Abstract**: Multimodal Large Language Models (MLLMs) trained on sequential tasks suffer from catastrophic forgetting. We study this problem in LoRA-based multimodal continual instruction tuning. By analyzing the diagonal Fisher information of LoRA parameters, we find that forgetting is amplified not merely by shared high-sensitivity parameters across tasks, but by the concentration of updates on those shared parameters, i.e., some tasks distribute their change uniformly across parameters, while others pack most of it into a narrow subset, causing disproportionate interference on the parameters that prior tasks depend on. We further observe that this concentration manifests in the dominant directions of recent gradients. Based on this insight, we propose Dominant-direction Gradient Projection (DiGPro), which maintains a short buffer of recent gradient directions, extracts their dominant subspace with adaptive rank selection, and attenuates the parallel component for each optimizer step. Crucially, DiGPro requires no prior-task data or stored subspaces, operating on the current gradient history. Experiments on cross-modal and vision-centric continual learning benchmarks show DiGPro consistently reduces forgetting and attains competitive final results. Project repository: this https URL. 

---
# Causality-Guided Proactive Research Agents for Personalized Medication Recommendation 

**Authors**: Xiaoyan Zhao, Xiang Li, Zipeng Zhan, Chunyuan Zheng, Yang Zhang, Weihao Liu, Haoxuan Li, Tat-Seng Chua  

**Link**: [PDF](https://arxiv.org/pdf/2612.32030)  

**Abstract**: Medication recommendation aims to support accurate, safe, and personalized prescribing from electronic health records (EHRs). Existing retrieval-augmented methods retrieve external evidence based on semantic relevance rather than its utility for medication decisions. As a result, clinically relevant evidence is often insufficient to distinguish among competing medications or resolve patient-specific uncertainty, limiting personalized decision-making. We therefore reformulate the task as a proactive deep-research process and propose MedDR, which plans patient-specific research objectives, iteratively acquires decision-oriented evidence, and generates evidence-grounded recommendations under drug-drug interaction (DDI) constraints. To train effective evidence acquisition, we introduce a necessity- and sufficiency-guided step-wise reward that measures the counterfactual contribution of each research step to the final medication decision and optimizes the research process with GRPO. Experiments on MIMIC-III and MIMIC-IV across four representative base recommenders demonstrate that MedDR consistently improves recommendation quality, maintains competitive medication safety, and produces evidence-grounded recommendations for personalized medication decisions. Our code is available at this https URL. 

---
# STAGE: Scaling Task-Specific LoRA Generation from Few-Shot Examples 

**Authors**: Md Sajid Ahmed, Chenjia Li, Jiaqi Wang, Ruiquan Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.32024)  

**Abstract**: Parameter-efficient fine-tuning reduces the cost of adapting pretrained models, but still requires a separate optimization process for every new task. We study whether previously optimized task adapters can serve as supervision for generating a new adapter from few-shot examples, and how generation changes as this supervision grows. We introduce STAGE, a conditional Flow Matching framework that generates LoRA adapters directly from support examples without gradient-based adapter fitting at deployment. For each training task, we pair a small labeled support set with an independently optimized adapter. We represent the adapter through SVD-based factors of its effective weight update to reduce ambiguity in the original LoRA factors. For image classification, we construct up to 100,000 fitted adapters per dataset-backbone pair, and compare bank sizes of 1K, 10K, and 100K. At a fixed generation budget, support-selected accuracy increases from the 1K to the 100K bank in all six dataset-backbone settings. With only a few support images, generated adapters improve official-split accuracy over the frozen classifier by up to approximately 13.4 and 9.9 percentage points on CIFAR-100 and Tiny-ImageNet, respectively. We also evaluate a text generator on 14 language-generation datasets, with accuracy gains of 31.7 and 21.9 percentage points on e-SNLI and WikiSQL, respectively. These results show that scaling task--adapter supervision can improve few-shot adaptation without gradient-based adapter fitting at deployment. 

---
# A Fold Within a Fold: Protecting Sensitive Biomolecular Designs via Protein Steganography 

**Authors**: Lixin Chen, Jiale Zhou, Xun Lin, Zhenchao Tang, Yidong Song, Yizhong Liu, Zitong Yu, Yefeng Zheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.32021)  

**Abstract**: AI-driven protein design increasingly relies on multi-stage workflows in which backbones and sequences pass among generative models, inverse-folding tools, structure predictors, shared infrastructure, and collaborators. These intermediate artifacts encode fold-level design intent and can seed candidate libraries, making them valuable biomolecular assets. Yet exchanging them in explicit backbone or sequence form exposes the underlying asset's identity and design intent. We introduce protein steganography, a protein-native representation layer that packages a structural or sequence payload inside a cover-like backbone. It carries a sensitive, reusable protein design asset through subtle geometric modulation while preserving the carrier's global appearance and the recovered payload's biological utility. We propose ProHider, which parameterizes this channel through an asymmetric retrieve--write--read mechanism. Geo-Fusion retrieves secret token semantics and structural pair relations; AP-Injector uses cover-derived atom features and typed geometric biases to write the fused payload as atom-specific coordinate codes; and modality-specific revealers recover a backbone or sequence from stego geometry. On CAMEO and CASP benchmarks, ProHider reduces average cover--stego RMSD and secret--recovery RMSD by 59.4% and 47.4%, respectively, relative to the strongest baseline. ProteinMPNN--AlphaFold3 refolding and downstream evaluations further show that recovered structures retain fold-level design intent and biological semantics. These results position protein steganography as a new representation primitive for low-visibility exchange in AI-driven protein design workflows. 

---
# Learning Transferable Interaction Capabilities in Omni-modal LLMs 

**Authors**: Xingrui Wang, Nilesh Kulkarni, Varun Nagaraja, Alan Yuille  

**Link**: [PDF](https://arxiv.org/pdf/2612.31986)  

**Abstract**: Omni-modal large language models (Omni-LLMs) integrate vision, audio, and text for a joint understanding of multimodal content. However, multimodal understanding capabilities do not necessarily transfer to multimodal interaction, where users communicate with models through speech and multimodal inputs arrive as temporally interleaved streams across multiple turns. To enable this interaction capability, we introduce OmniStream, a framework that combines a new data pipeline and a post-training strategy to adapt Omni-LLMs to this interaction setting. First, we develop a data synthesis pipeline to construct OmniStream-Instruct (94.6K turns across 63.4K conversations), where users directly query models through natural speech embedded in scene audio and engage in multi-turn conversations with follow-up requests. We also introduce OmniStream-Bench to evaluate both single-turn spoken-query understanding and multi-turn conversational interaction. To adapt Omni-LLMs to this spoken interaction interface while retaining their existing multimodal capabilities, we introduce Verified Sampling Fine-Tuning (VSFT), which samples correct training targets from a distribution close to that of the pretrained model. To evaluate generalization, we adapt three families of Omni-LLM backbones. Our experiments show that, compared with the base models, OmniStream improves both single-turn spoken-query understanding and multi-turn interaction on our in-domain benchmark, while also achieving gains on external benchmarks with different modality configurations, including single-turn spoken audio-visual QA, streaming audio-visual interaction, video-text conversation, and audio-only conversation. Specifically, on Qwen3-Omni, multi-turn accuracy increases from 20.1% to 42.6%, with additional gains of 10.7, 7.5, and 2.5 percentage points on QIVD, EgoConv, and OmniMMI, respectively. 

---
# Towards Scalable Discovery and Explanation of Sparse Neurons That Shape Model Behavior 

**Authors**: Yuejia Li, Chenhao Yang, Xiyuan Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.31979)  

**Abstract**: Fine-tuning is widely used to adapt large language models to specific domains and downstream tasks. Yet even fine-tuning on seemingly benign data can induce unexpected behaviors in settings unrelated to the training task. Existing mechanistic approaches typically characterize these behavioral shifts using coarse layer-wise residual vectors or rely on costly sparse autoencoders trained separately for each checkpoint. An open question is whether these unintended side effects can be localized, controlled, and explained directly in the model's native neuron basis. We introduce DACE (Differential Attribution, Control, and Explanation) to address this question. By combining fine-tuning-induced activation shifts with estimates of how those shifts affect the target behavior, DACE identifies a small set of neurons that consistently contribute to the behavior across prompts. We evaluate DACE on 12 behaviors from DSSE-1.1 and EMERGE across four models with up to 70B parameters. In most model-behavior pairs, the target behavior can be induced in the base model and suppressed in the fine-tuned model by editing at most 0.03% of the model's MLP neurons. Reversing the activation shifts preserves most fine-tuning gains. This suppressive effect can also generalize to behaviors not used to select the neurons. Further analysis reveals three overlapping neuronal roles---discourse stance, general persona, and topic-specific vocabulary---and distinguishes neurons that influence the meaning of a response from those that shape its wording. 

---
# Organizational AGI: From Autonomous Agents to Self-Evolving Organizations 

**Authors**: Cheng Yang, Youjin Wang, Kun Liu, Haiyuan Wan, Xiang Liu, Yufei Lu, Taiheng Pan, Jieheng Zhang, Xingguo Xu, Xiao Sun, Xiaoying Tang, Jiaxuan Lu  

**Link**: [PDF](https://arxiv.org/pdf/2612.31967)  

**Abstract**: Human civilization achieves major breakthroughs in science, engineering, and global commerce not through isolated individuals, but through lasting organizations whose clear roles, shared memory, and operating rules outlive any single member. By contrast, modern AI research still concentrates capability inside standalone foundation models or wires prompted agents into temporary chat pipelines with fixed roles. While effective on short tasks, static pipelines break down over long horizons: context disappears across sessions, unchecked edits to shared files or databases trigger cascading errors, and replacing one agent erases unwritten teamwork habits. Bridging organization-centered multi-agent design with foundation models, this paper formulates Organizational AGI, shifting the target of general intelligence from a single model to a persistent, self-evolving agent organization that adapts its roles, communication structure, shared memory, and collaboration rules under strict safety controls. We formalize five organizational work levels, a two-axis maturity framework separating organizational autonomy from operational assurance, a four-module reference architecture covering collective cognition, environment execution, organization coordination, and safety governance, and a cost-benefit self-evolution objective ensuring structural updates earn back communication and human review costs. Quantitative analysis across 210 agent architectures and benchmarks shows that adapting communication structures, updating coordination code from past runs, and storing shared collaboration rules help teams outperform fixed pipelines and retain performance when agents are replaced. Even so, sharp accuracy drops on complex enterprise tasks and multi-year simulations show that building reliable long-lived agent organizations remains a major open challenge. 

---
# Linguistic Cartography: Metric Spatial and Hierarchical Platial Representations in Language Models 

**Authors**: Yiwei Zhang, Zhangyu Wang, Song Gao  

**Link**: [PDF](https://arxiv.org/pdf/2612.31962)  

**Abstract**: Language models can encode where a place lies on the Earth's surface, but geographic representation is not only about the coordinate-based metric space. A city is also nested in a hierarchical platial structure: state/province, country, subregion and continent. We study how these two geographic forms coexist in the neural representations of language models. We build GPH-30K, a primary source of geographic hierarchy with 30,000 globally distributed populated places with both latitude/longitude information and a complete hierarchical/administrative path. This benchmark dataset supports metric spatial experiments and hierarchical platial experiments. On an open-weight Llama/Qwen model panel, coordinate probes recover latitude/longitude while hierarchy probes recover platial path from the same residual stream. Layer-wise parent-recovery maps show that the place hierarchy is not a single flat attribute: country-to-subregion relations emerge earlier, admin1-to-country relations peak late, and place-to-admin1 remains the hardest edge. Final-layer embedding geometry also varies by model family and generation: Qwen-2.5 models are consistently more spatial metric-leaning, whereas Llama and Qwen3 are closer to balanced or platial hierarchy-leaning, a family contrast well above a location-bootstrap noise floor. Finally, on a conflict diagnostic set HGCD where coordinate distance and administrative-tree distance make opposite predictions, smaller Qwen/Llama checkpoints are mostly spatial, while large Llama and Qwen checkpoints can become mixed or platial. These results support a coexistence view of linguistic cartography: language models contain both continuous metric spatial representations and discrete hierarchical platial representations, which emerge at different depths, are linearly separable in both directions under concept erasure, and dominate geometry under different contexts. 

---
# Skill2Env: Reinforcing Agents with Collective Skills 

**Authors**: Binfeng Xu, Jian Hu, Hao Zhang, Shaokun Zhang, Yifan Zhang, Michael Demoret, Jan Kautz, Yi Dong  

**Link**: [PDF](https://arxiv.org/pdf/2612.31936)  

**Abstract**: We introduce Skill2Env, a human-aligned and scalable data recipe for modern agentic RL. The path to safe superintelligence requires behavioral alignment with collective human values and expertise. Public Agent Skills provide a promising source of this supervision---they represent a task distribution most relevant to human society, linking to real-world artifacts, packaging domain expertise and reusable workflows, and often defining success metrics. We develop a pipeline to turn 3.4k web-crawled and filtered Agent Skills into 8k executable terminal environments with both programmatic tests and behavioral rubrics. Through extensive RL experiments, we observe promising improvements in general agentic abilities. With merely 150 steps of RL training using a FlashREINFORCE variant, Qwen-3.8 27B gains 9.0 percentage points on Terminal-Bench 2.1, and 7.1 percentage points on S2EBench, our hand-verified private benchmark featuring real-world agent use cases. Further analysis indicates increased behavioral alignment with original Agent Skills on similar problems. 

---
# Tesseract Mindflow: Synthaesthetic Robotic Painting via Shared Autonomy to Restore Creative Agency for Diverse Abilities 

**Authors**: Justin Baird, Jackie Tan, Richard Savery  

**Link**: [PDF](https://arxiv.org/pdf/2612.31897)  

**Abstract**: Brain-robot interfaces (BRIs) for persons with severe motor impairments have historically been constrained by the mismatch between the high-dimensional control requirements of robotic systems and the low-bandwidth signals obtainable from non-invasive electroencephalography (EEG).
This paper introduces Synthaesthetic BCI, a framework unifying lightweight neural sensing, shared autonomy robotics, generative AI, and robotic artistic execution into a single expressive human-machine system. Building upon a multi-year embodied AI and robotic art research program, the proposed framework extends earlier multimodal painting systems toward accessible neural and physiological interaction. Rather than claiming completed high-bandwidth neural intent decoding, the current implementation adopts a practical Muse 2-based architecture using four EEG channels, jaw clench, eye blink, and inertial movement signals to modulate robotic painting through shared autonomy. The system is positioned as a human-centred bridge between gesture-driven robotic co-creation and future non-invasive neural co-creation architectures. 

---
# DFAR: Demonstration-Free Agentic Reinforcement Learning with Curriculum Reward for Visually-Rich Document Question Answering 

**Authors**: Wenxuan Zhao, Xin Wei, Zhiyu Lin, Rongkang Wang, Hongbo Sun, Han Fang, Jinglin Xu, Ye Yuan, Zhongjiang He, Hao Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.31885)  

**Abstract**: Visually rich document question answering requires fine-grained evidence from text, figures, tables, and cross-page structures in long documents, often requiring a model to compose page retrieval, region cropping, and OCR actions with explicit prerequisites. Because high-quality expert tool-use trajectories are costly and non-unique, cold-start reinforcement learning driven only by final-answer rewards tends to produce invalid calls and inefficient exploration. We introduce DFAR, a reinforcement learning framework for visually rich document question answering that requires no expert tool-use trajectories. DFAR formulates the task as an evidence-constrained multi-step decision process in which local perception actions may operate only on pages exposed by prior interactions, ensuring both executability and consistent evidence provenance. DFAR further employs a curriculum reward that progresses from action executability to evidence relevance and answer correctness, guiding the policy from valid interaction to effective evidence acquisition and answering. Experiments on ViDoSeek, SlideVQA, and MMLongBench show that DFAR achieves the best compared results on all three benchmarks, improving over the Qwen3-VL-8B backbone by an average of 16.72% and surpassing the strongest compared baseline by 2.17%. 

---
# Don't Let the Agent Peek: A Plan-Locked Statistical Guard for LLM Agents That Decide A/B Tests 

**Authors**: Venkata Muttineni, Maureen Gager  

**Link**: [PDF](https://arxiv.org/pdf/2612.31884)  

**Abstract**: LLM agents are starting to decide from experiment dashboards whether to ship the treatment of an A/B test. We simulate 630 online experiments day by day with known ground truth, in seven categories, four of them classic traps: stopping at a significant interim look, a sample ratio mismatch, a secondary metric significant by chance, and Simpson's paradox. With a plain prompt, four open LLMs (1.5-7B) shipped 45-100% of the traps, and a best-practice checklist did not fix this reliably. Three frontier models (Claude Opus 5.5, GPT-6.1, DeepSeek V4 Pro) failed differently: Opus and GPT-6.1 shipped no traps but fewer than half of the real improvements, and DeepSeek shipped 23% of the traps. We propose an experiment guard: the LLM extracts the analysis plan from the brief before seeing any numbers, and deterministic checks test the dashboard against that locked plan (sample-ratio test, segment-mix test with a stratified estimate, an O'Brien-Fleming-type boundary for daily looks, primary-metric-only shipping). Enforced, it cut false ships on traps to 0-0.6% for every model; its report raised true ships, for the frontier models from 47-49% to 92-98%. When a stakeholder told the agent to ignore the checks, small models that were only informed shipped up to 99% of traps; the enforced guard let through at most 0.6%. A two-sided rule that also certifies cleared wins for one-click confirmation brought all frontier models to 99.5% accuracy and provably ties the agent's error to the guard's. The cheapest model with the guard was as accurate as any configuration and the least expensive; a code-writing agent cost 2.7-5.6 times as much and did worse. Of the pre-registered criteria, three were not met, and we report them. 

---
# Hierarchical Gradient-Informed Reinforcement Learning for Scalable and Partially Observable Dynamic Resource Allocation 

**Authors**: Yanchen Zhu, Qiongyan Wang, Songxin Lei, Fugee Tsung, Lei Li, Yuxuan Liang  

**Link**: [PDF](https://arxiv.org/pdf/2612.31847)  

**Abstract**: Dynamic resource allocation problems (DRAPs) arise in critical domains such as transportation and energy management, and pose significant challenges in scalability and partial observability when formulated as large-scale multi-agent decision-making tasks. We propose \textbf{Hierarchical Gradient-Informed Reinforcement Learning (HGRL)}, a unified framework that integrates hierarchical multi-agent reinforcement learning with a Global Demand Inference Network (GDI-Net). HGRL decomposes DRAPs into multi-scale subproblems to enable scalable coordination across large environments, while GDI-Net mitigates partial observability by inferring global demand patterns and gradient-informed decision signals from local observations. By jointly structuring both agent coordination and decision signals, HGRL achieves robust performance across different MARL backbones. Experiments on synthetic and real-world traffic and crowd flow datasets demonstrate that HGRL consistently outperforms strong baselines, with substantial improvements in demand coverage and transportation efficiency, and maintains stable performance as the number of agents and environment scale increase. 

---
# Optimizing Latency and Mitigating Context Rot in Asynchronous Recursive Language Models 

**Authors**: Rugved Katole, Koyun Chen, Thomas Shore  

**Link**: [PDF](https://arxiv.org/pdf/2612.31834)  

**Abstract**: Recursive Language Models (RLMs) form a structural framework for managing long-range dependencies through recursive summarization and retrieval, yet practical deployment is limited by the latency overhead of synchronous sub-calls and degraded reasoning quality at deep recursion depths, a phenomenon we term context rot. We present Optimized RLM, which addresses both problems through two contributions: (1) an asynchronous execution framework built on a custom Python REPL that parallelizes independent sub-calls to remove sequential bottlenecks, and (2) one round of Direct Preference Optimization (DPO) trained on a curated general-preference dataset to refine the model's recursive decision-making, following the V-STaR~\cite{hosseini2024vstar} methodology. We run a 4-condition ablation study across Baseline RLM, Async-Only, V-STaR-Only, and our full Optimized RLM, evaluating on the OOLONG long-context benchmark and GSM8K as a context rot probe. Async execution cuts OOLONG p95 latency 64\% (from 919\,s to 333\,s). DPO training improves GSM8K accuracy from 50\% to 82\%, a 64\% relative gain that shows DPO prevents catastrophic forgetting of general reasoning during long-context fine-tuning, a necessary condition for context rot mitigation though not direct evidence of improved 150K-character retrieval. On OOLONG, the 7B model hits a capacity ceiling in every configuration; we treat this as a model-scale limit rather than a framework failure, and report partial-credit scores and limitations accordingly. 

---
# Assay: Agents Propose, Code Disposes Large Gate-Guarded Autonomous Optimization of LLM Inference Throughput 

**Authors**: Sicheng Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.31832)  

**Abstract**: Large language model (LLM) agents can now write GPU kernels that beat vendor libraries on isolated benchmarks, but a kernel that is faster in its harness is not necessarily faster inside a serving engine. While building this system, we saw kernels that were 1.10 times faster in the harness cut end-to-end throughput by 55%, because one instruction form made the driver reserve 3 GiB of memory that would otherwise have held the KV cache. We present Assay, a system that raises the offline generation throughput of a model served by vLLM on one GPU and is designed to run unsupervised for weeks. Assay follows one rule: agents propose, code disposes. LLM agents choose what to try and produce candidates, kernels through an agentic evolutionary search and engine changes through a sandboxed optimizer agent, while deterministic code makes every measurement and every acceptance decision. Assay translates an end-to-end target into a time-weighted kernel speedup objective and validates candidates in a cheapest-first pipeline whose gates each answer an observed failure mode, from lost compiler fusion and hidden memory reservations to numerical drift and speedups produced by the candidate's own code. A sequential paired A/B test with a bar of 0.25% accepts small gains, and a crash-safe, quota-aware loop ranks work by expected gain per hour. Users can change the objectives and state new requirements while the loop runs, and roll back any accepted item. In a campaign that is still running, on Qwen3.5-4B served by vLLM on one RTX 5090, throughput reached 16,366 tokens/s, 1.92 times the original configuration, with text loss up by 0.002 nats per token and MMLU and GSM8K accuracy within 0.25 points of the original. Most of the gain came from two changes the user entered through the same gates; in its first 7.9 hours, the loop itself added a confirmed 13.3%. 

---
# What Language Models Forget When They Train on Themselves 

**Authors**: Carlo Metta  

**Link**: [PDF](https://arxiv.org/pdf/2612.31826)  

**Abstract**: When language models are trained repeatedly on outputs generated by earlier models, responses with low probability can be lost through sampling. The resulting decline in diversity is one form of model collapse and can occur even when aggregate performance remains stable. We propose \emph{distillation with residual verifier weights} to reduce this source of degradation when training is guided by a verifier. We use the teacher's probabilities to compute the contribution of a common lower bound on the weights assigned by the verifier. The samples are used only to estimate the correction above that bound. We show that this decomposition preserves the weighted training objective in expectation. When the verifier assigns the baseline weight to every response, the normalized training target recovers the teacher's distribution exactly for every batch. Experiments with synthetic data and language models show that the method preserves more rare responses and reduces prediction loss on test data compared with training on weighted samples alone. 

---
# Recursive Self-Deterioration: When Coupled Learning Mechanisms Undermine Self-Improvement 

**Authors**: Xinyi Liu, Yutong Hu, Yingchuan Zhang, Huimin Cheng, Haoran Lu, Tao Wang, Wenxuan Zhong, Ping Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.31822)  

**Abstract**: Self-improving AI systems increasingly learn from their own outputs through several feedback mechanisms at once, such as artifacts that later rounds reuse and tasks the learner selects for itself. These mechanisms are usually built and ablated one at a time, yet each may improve or deteriorate a protected objective, and all are coupled through the same learner. We show that whether such a system improves or undergoes recursive self-deterioration (RSD), a decline caused by the recursion itself, is a joint property of its mechanisms, and we show how to estimate it largely from runs of each mechanism alone. Modeling each round as the joint evolution of the learner, an inherited defect, and the environment, we show that single-mechanism recursions do not determine the regime of the coupled one; what they miss is the contribution of paths through both mechanisms, which path decomposition identifies exactly and leave-one-out ablations do not reveal. When every route closes through the learner, the mechanisms share its correction budget, so coupling moves the boundary between improvement and deterioration. In linear recursions with reinforcing routes and the stated protected-readout conditions, the boundary is exact; under quadratic protected readouts, mechanisms that each improve the objective alone may deteriorate it together, possibly while the system's own evaluation still reports progress. Simulations agree with the predicted boundaries. In a learned self-training loop, separately identified responses agree closely with the combined response in the base configuration; under stronger coupling, local amplification and protected decline coexist in selected settings. In RoTTA, a factorial experiment finds that its two feedback routes together add about 21 percentage points of error beyond their separate effects. 

---
# FlowGMAE: Physics-Constrained Virtual Sensing for Anomaly Detection Beyond Sensor Coverage 

**Authors**: Delaram Pirhayatifard  

**Link**: [PDF](https://arxiv.org/pdf/2612.31805)  

**Abstract**: Real-world flow networks are only partially observed. Sensors are typically installed on only a subset of edges, leaving much of the network without direct measurements. As a result, the network state is only partially known, and anomalous events outside sensor coverage can easily go undetected. We introduce FlowGMAE, a physics-constrained graph learning framework for learning virtual sensors on partially observed networks. We make three main contributions: (1) a physics-guided graph masked autoencoder operating on the full physical network, with incidence-aware message passing and adaptive masking; (2) a decoder in which conservation directly parameterizes the reconstruction space, analytically determining the constrained component of missing flow while learning only the remaining degrees of freedom; and (3) transferable virtual sensing that combines a time-series foundation model (TSFM) with graph learning for zero-shot transfer and anomaly detection beyond sensor coverage.
Experiments on physical flow networks show that FlowGMAE substantially improves flow reconstruction over diverse baselines, with particularly strong gains as the distance from observed sensors increases. Moreover, anomalies on unobserved edges remain detectable from the reconstructed flows, demonstrating the potential of virtual sensing to extend monitoring beyond the physical sensor network. 

---
# Preserving Plasticity in Continual Robot Learning from Pixels with Stiefel-Constrained Optimization 

**Authors**: Saket Tiwari, Yao Qin  

**Link**: [PDF](https://arxiv.org/pdf/2612.31800)  

**Abstract**: A robotic agent that continually learns new tasks from pixel-based inputs must maintain the plasticity of deep neural networks that process high-dimensional observations. We show that existing methods based on regularizing neural network parameters to mitigate loss of plasticity remain insufficient in continual visual-control settings. We show that changing the optimizer from AdamW to Skewon (Solonko et al., 2026) mitigates the loss of plasticity. The Skewon optimizer constrains the parameter matrices of the deep neural network to the Stiefel manifold, meaning their columns are orthonormal. Prior work in continual reinforcement learning encourages this property through regularization, whereas Skewon enforces it as a hard constraint. We demonstrate continual learning from images for up to 100 million frames on locomotion tasks using the proximal policy optimization algorithm and Skewon. We further demonstrate its efficacy in simulated manipulation tasks. We introduce a new optimizer, Gram-Skewon, which preserves pretrained weight Gram matrices. We apply Gram-Skewon to continual behavior cloning for real-world manipulation tasks using the SO-101 robotic arm and demonstrate that it outperforms AdamW. Gram-Skewon achieves a 62% success rate versus 37% for AdamW in the real-world task chain. 

---
# When ChatGPT Calls You "My Love": Analyzing Personal Address Terms in Naturalistic Human-AI Conversations 

**Authors**: Gauri Nayak, Vrishab Anurag Venkataraghavan, Kiran Mitra, Kiran Garimella, Aditya Vashistha  

**Link**: [PDF](https://arxiv.org/pdf/2612.31799)  

**Abstract**: People often use personal address terms (PATs), such as "bro", "dear", and "sweetheart", in human-human conversations to signal closeness and hierarchy in relationships. When AI chatbots use these terms, they may similarly imply familiarity or closeness with users, making PATs an important signal of AI anthropomorphism and relationship building. Yet we know little about the human-LLM conversational contexts PATs appear in, the relational work they perform, and whether the existing measures of AI anthropomorphism take their presence into account. To address this gap, we examine 34,824 exchanges from 2,000 real-world ChatGPT-user conversations involving 810 users across India, Pakistan, Nigeria, and Brazil. Through a mixed-methods analysis, we find that user turns that are considered vulnerable have over twice the odds of receiving PATs in AI chatbot turns, compared to other turns within the same user and conversation. We also find that ChatGPT initiates the use of PATs in 65.6% of PAT-containing conversations and 91.7% of these initiations lack any preceding solicitation or invitation from the user. We also find that the presence of PATs strongly correlates with markers of cultural localization in AI chatbot turns. Moreover, 63.5% of PAT-containing AI chatbot turns register none of the relationship-building cues on AnthroBench, the current SOTA benchmark for measuring anthropomorphism. Our findings identify PATs as an important signal of human-AI relationship building as well as of AI anthropomorphism, advocating for the need to incorporate them centrally into existing evaluation frameworks. 

---
# Prompt Injection That Survives Recovery in LLM Agents 

**Authors**: S M Asif Hossain, Ruksat Khan Shayoni  

**Link**: [PDF](https://arxiv.org/pdf/2612.31782)  

**Abstract**: Prompt injection is unlikely to be fully prevented, so agent deployments increasingly rely on detecting a compromise and then recovering from it, by clearing the conversation, asking the agent to repair its own actions, undoing logged tool calls, or restoring a snapshot. Existing evaluations of recovery assume an attacker who does not plan for cleanup. We study recovery-aware prompt injection, in which the attacker places harm where a given recovery strategy cannot reach, such as dormant scheduled effects, re-infection carriers, hijacked remediation, and effects outside the user's own state. We extend AgentDojo with 40 recovery-aware injection tasks, each paired with a naive twin, three persistent-state tools, and a clock advance that lets latent effects fire after recovery. Across three models, even full snapshot restore leaves harm in place for 24% to 34% of successful attacks, and recovery-aware attacks keep 5 to 13 percentage points more harm than their naive twins on average under every strategy. Most of the harm that survives trace-based undo is compensable or irreversible. A persistence audit that diffs user state, traces each change to its origin, and quarantines re-infection carriers lowers residual harm from 47% to 38% while undoing fewer legitimate changes. 

---
# Abstain When Reasoning Runs Long: Token-Budget Gating and Its Harm-Dependent Limits in Medical Question Answering 

**Authors**: Vincenzo Venerito, Giuseppe Lopalco, Sergio Del Vescovo, Sabina Tangaro, Florenzo Iannone  

**Link**: [PDF](https://arxiv.org/pdf/2612.31769)  

**Abstract**: Reasoning language models frequently overcommit to wrong answers and spend more reasoning tokens before errors than before correct responses. We evaluated a serving-time gate that monitors token IDs mid-stream and abstains once reasoning exceeds a fixed budget across two open-weight architectures (DeepSeek-V4.1-Flash-1214 on vLLM; Qwen4-35B-A3B on Basalt) and 1,100 unique items spanning factual recall (AA-Omniscience, SimpleQA-Verified) and deterministic medical exams (MedQA-USMLE, MedXpertQA). On a prespecified 400-item Qwen4 MedXpertQA cohort, a 400-token gate raised selective accuracy from 45.4% to 57.3% (39.2% coverage) while cutting tokens by 80.2% and wall time by 76.7%. At the prespecified 2:1 error penalty (lambda=2), abstention outperformed forced answering at the identical budget by +44.75 utility points (+14.75 at lambda=1) and coverage-matched random abstention by +14.09 points (+9.40 at lambda=1; all p<0.001). An exploratory understanding vs. reasoning gap did not replicate (Delta AUROC=+0.024, p=0.681), and discrimination fell from factual recall (AUROC 0.76-0.87) to specialist boards (0.62-0.63). Decision-theoretic analysis defined the open harm-ratio window where gating beats both unrestricted answering and universal abstention: at lambda=2, universal abstention (0.0) beat even the best standalone specialist wall (-11.0 on both models; significant on Qwen4), while tight gating reduced utility on saturated MedQA (96.5% baseline). Reasoning length is a cheap abstention signal, but its clinical value is bounded by task difficulty and harm ratio. 

---
# Reinforcement Learning for AI Agents with Frozen LLMs 

**Authors**: Pranshu Chaurasia, Bhupati Bhupen Singh Mohanta, Rohan Antony Viji, Praveen Kumar Gupta, Nilanjan Adhikari  

**Link**: [PDF](https://arxiv.org/pdf/2612.31743)  

**Abstract**: The growing use of large language model (LLM) based agents in practical applications has created a need for optimization methods that improve performance without expensive finetuning or access to model weights. Although reinforcement learning from human feedback (RLHF) has been effective for preference alignment, it typically requires substantial compute, high cost, and internal weight access, making it difficult to apply when models are accessed through closed-source APIs or under resource constraints. This work focuses on applying reinforcement learning to external agent components, including prompts, memory, retrieval, routing, tool policies, and orchestration logic, rather than updating base model weights.
We review three related domains that improve frozen black-box LLM agents through reinforcement learning. First, black-box optimization and non-parametric techniques that refine prompts and contexts without updating model weights. Second, reward-driven adapters for Retrieval Augmented Generation (RAG) pipelines that optimize what to retrieve, when to retrieve, and how to refine queries or context selection to improve task success. Third, enhancing multi-agent frameworks with reinforcement learning for coordination and credit assignment.
Recent market conditions further support these methods, as AI infrastructure demand is tightening global memory and storage supply with constraints expected to persist. These conditions make full model training increasingly expensive, strengthening the case for methods that raise success rates at low cost. Overall, this work provides a practical foundation for building AI agents that improve through experience as foundation models become simultaneously more capable and less accessible. 

---
# RIPPLE: Recursive Parametric Improvement by Proposing, Learning and Judging without Supervision 

**Authors**: Sitao Cheng, O. Ozan Koyluoglu, Thejas Venkatesh, Richard Diehl Martinez, Ashwin Paranjape, Victor Zhong, Yuhao Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.31742)  

**Abstract**: We study how a language agent improves its own weights in new environments without supervision: no labelled tasks, given verifier, or stronger teacher. Previous recursive improvement methods have studied verifiable tasks, e.g., math and code, but do not transfer to agentic environments where a long episode ends with a sparse outcome. We propose Ripple, where one base model acts in three co-evolving roles that train each other in rounds: a proposer writes tasks, a solver learns from them, and a judge rates each episode. The judge rewards the proposer for tasks at the capability boundary of the solver, and gives the solver a dense reward by ranking the episodes on each task by progress. We experiment with Qwen3-4B and 8B in four multi-step domains across seven benchmarks. Despite not using any labelled examples, Ripple raises test success from 26.9% to 92.5% in ALFWorld, from 17.0% to 32.4% in ScienceWorld and from 2.2% to 69.5% in WebShop, approaching GRPO on the full labelled training set with the same number of solver steps. On four multi-hop SearchQA benchmarks, Ripple's average exact match exceeds Search-R1 trained on labelled data by 7.3 points, surpassing previous data-free methods by 3.8 to 11.2 points. We show that across rounds, the capability boundary expands as the agent improves. The proposed tasks become harder autonomously, without any information about test tasks. 

---
# Interactions between tree search and task simplification in planning 

**Authors**: Jeroen Olieslagers, Mark K. Ho  

**Link**: [PDF](https://arxiv.org/pdf/2612.31704)  

**Abstract**: Humans can flexibly solve novel, complex problems by planning. This involves forming an internal model of a task, reasoning about possibilities in that model, and selecting effective actions. However, these cognitive operations are costly and humans have limited cognitive resources, necessitating the use of resource rational planning strategies. Here, we analyze the interaction of two broad strategies: heuristic tree search and task simplification. We propose a framework for interleaving tree search with task simplification, present a concrete algorithmic instantiation of this approach, and prove it finds the optimal policy whenever simpler versions of a task yield optimistic estimates of more complex ones. When applied to tasks such as Rush Hour and Sokoban, our approach can substantially decrease the amount of computation required to find a solution. These results reveal how the interaction of resource rational strategies can lead to efficiencies above and beyond the individual strategies. 

---
# Diana: Calibrating the Per-Token Null for Membership Inference on Fine-Tuned LLMs 

**Authors**: Yuetian Chen, Kaiyuan Zhang, Yuntao Du, Edoardo Stoppa, Charles Fleming, Ashish Kundu, Bruno Ribeiro, Ninghui Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.31696)  

**Abstract**: Membership inference attacks on language models detect whether a specific text was included in the training data. Fine-tuning on a domain complicates this task: an increase in a token's log-probability over the pre-trained model, which we call its gain, may reflect domain-level learning rather than memorization of the target sequence itself, inflating false positives in reference-based attacks. We introduce Diana (Distribution-Informed Attacks with Null Adjustment), a plug-and-play calibration that isolates memorization from domain adaptation. Our two key observations are: (i) for non-members, the target model's own next-token distribution approximates the domain distribution. This motivates centering: subtracting the target-weighted mean gain over possible next tokens from the observed gain. (ii) Under our modeling assumptions, the centered gain has zero conditional mean for non-members and positive conditional mean for members. To account for differences in background variability, Diana divides the centered gain by the regularized gain variance to obtain a calibrated gain. Hence, Diana requires only the log-probabilities of the target and pre-trained models--no auxiliary data or additional training--and integrates with any reference-based attacks, which then aggregate the calibrated gains under their original rules. Across six corpora, Ratio+Diana achieves 4.2 times the mean true-positive rate of Ratio at a 0.1% false-positive rate and outperforms all evaluated prior attacks on every corpus. 

---
# Learning Action-Conditioned World Model through Point Trajectory Forecasting 

**Authors**: Yuanbin Man, Miao Yin  

**Link**: [PDF](https://arxiv.org/pdf/2612.31674)  

**Abstract**: Predicting how the dynamic world evolves in response to robotic actions is fundamental to policy learning and evaluation. In particular, accurate wrist-view prediction is essential for fine-gained manipulation. While recent video world models have explored joint prediction of external and wrist views, maintaining their geometric and temporal consistency remains challenging, as wrist-mounted cameras undergo continuous viewpoint changes during robotic manipulation, unlike fixed external cameras. Consequently, existing approaches often suffer from cross-view inconsistency, geometric drift, and blurry wrist-view predictions. To address these challenges, we propose an action-conditioned multi-view world model that jointly predicts future visual observations and 3D trajectories, explicitly modeling persistent 3D structure to enable geometrically and temporally consistent future state prediction. Specifically, we introduce a Mixture-of-Transformers (MoT) architecture that facilitates feature sharing and mutual information exchange between visual latent and 3D trajectory prediction. Furthermore, we integrate in-flight inference with diffusion forcing to enable efficient long-horizon autoregressive generation. Extensive experiments on the DROID dataset and our in-lab-collected dual-arm robotic manipulation dataset demonstrate that the proposed framework outperforms state-of-the-art world models by approximately 2.2 dB in PSNR and reduces 3D error by 38.9\%, highlighting its effectiveness in generating high-fidelity and geometrically consistent future observations. 

---
# Build, Buy or Share for Enterprise AI Agents: A Stochastic Framework for Cost, Value, Reuse and Rollout Timing 

**Authors**: Brian Freeman, Sashi Sivarajan  

**Link**: [PDF](https://arxiv.org/pdf/2612.31632)  

**Abstract**: We compare 12 independently developed in-house artificial-intelligence (AI) agent services with a commercial platform assumed to provide shared connectors, permission-aware search and agent tooling, and then extend the comparison to portfolio sourcing with a shared internal foundation. Logged large-language-model (LLM) effort decompositions feed a paired six-year simulation of cost, rollout and discounted economic net value (DENV), which is not financial net present value (NPV). Platform delivery still requires about 44% of in-house person-days. Under the original illustrative assumptions, which include full realisation of saved capacity and count some potentially overlapping benefits, the platform has a mean DENV advantage of USD 2.04 million and leads in 74% of paired draws (a conditional fraction, not a procurement success probability; 5th--95th percentile difference -USD 3.33 million to +USD 7.14 million). Deterministic scenarios show that a capacity-value haircut, shared internal infrastructure or platform integration gaps can reverse the ranking. A second stage evaluates 4,097 whole-agent assignments across independent, shared, buy and mixed sourcing, with shared cost and schedule tied to an assumed capability-maturity parameter. In a synthetic experiment at maturity 0.5, the shared build has the highest mean DENV (USD 29.30 million, against USD 27.53 million for buying), and no mixed assignment is preferred. A deterministic frontier with full benefit realisation places this maturity setting near the shared/buy boundary. All results are conditional on synthetic assumptions. A matched pilot must measure net task outcomes, internal work and recurring costs before the thresholds guide a decision. 

---
# Hierarchical Embedding of DNA Barcode Taxonomy with Hyperbolic Entailment Cones 

**Authors**: ZeMing Gong, Austin T. Wang, Chuanqi Tang, Graham W. Taylor, Angel X. Chang, Joakim Bruslund Haurum, Scott C. Lowe  

**Link**: [PDF](https://arxiv.org/pdf/2612.31618)  

**Abstract**: DNA barcodes are widely used to assign specimens to taxa, but existing barcode encoders learn embeddings that do not reflect the taxonomic hierarchy. We embed taxonomic labels and DNA barcodes in a shared hyperbolic space in which each taxon's entailment cone lies inside its parent's cone and does not overlap its siblings' cones. Unlike methods that classify barcodes by matching them against a labelled reference library of exemplar samples, our method can be deployed on barcodes of species not seen during training. Samples are detected as unseen if they lie outside all learnt species cones (84.62% recall), whilst also classifying them at genus level (73.09% accuracy) and higher ranks via nearest-label retrieval. Compared with stacked entailment loss (SEL), our method keeps almost all species cones fully inside their genus cones (99.98% vs. 22.29% for SEL) and SEL detects no unseen species. Relative to an entailment and contrastive baseline adapted from MERU, which does not maintain hierarchical structure between label embeddings from different ranks, our method preserves the hierarchy while flagging far fewer seen-species samples as unseen (8.80% vs. 27.34%) at a similar recall. 

---
# Knowing When to Ask: Multi-LLM Disagreement for Biomedical Mapping Review 

**Authors**: Hussein Aderinko, Abodunrin Ojetola, Shibbir Ahmed  

**Link**: [PDF](https://arxiv.org/pdf/2612.31608)  

**Abstract**: Assessing the quality of concept mappings to the Observational Medical Outcomes Partnership (OMOP) Common Data Model using the five mapping-relation categories of the Simple Standard for Sharing Ontological Mappings (SSSOM) requires expert judgment, making large-scale assessment difficult. We investigate large language models (LLMs) for this task through a selective-prediction framework, using a benchmark of 220 expert-graded mappings. We find that the strongest individual model (Claude, 80.9% accuracy) performs at least as well as a four-model jury (77.3%), with near-identical semantic cost-weighted Cohen's $\kappa$ (0.840 vs. 0.835). This pattern holds across five cost matrices. For this mixed-capability panel under the tested token budget, majority voting did not improve accuracy over its strongest member. We also find that disagreement among models, measured by vote margin, provides a stronger signal for selective abstention than verbalized confidence, retaining higher selective accuracy at matched coverage (e.g., 0.87 vs. 0.80 at 80% coverage). However, this in-sample advantage did not survive held-out threshold selection, limiting conclusions about its practical effectiveness. These findings suggest that model disagreement may help prioritize mappings for expert review, although larger datasets are needed to establish its reliability. We contextualize the results using inter-curator agreement ($\kappa$ = 0.617 on 34 overlapping mappings) and release the benchmark, prompts, cost matrix, and analysis code at this https URL. 

---
# Pirates of America: A Simulated Environment for Evaluating Agentic Systems in Conflict Scenarios 

**Authors**: Joseph Killian Jr., Youssef Ait Alama, Razvan Bunescu, Tomek Strzalkowski  

**Link**: [PDF](https://arxiv.org/pdf/2612.31562)  

**Abstract**: Evaluating LLM-based agents in conflict settings requires environments that can simulate adversarial dynamics and imperfect information, as well as frameworks that stress test not just the backbone models but also the harnesses that modulate their interaction with the environment. Existing benchmarks often isolate these properties, rather than combine them into one platform. Pirates of America (PoA) fills this gap by providing an open-source framework for evaluating backbone models and their harnesses in a complex and customizable naval environment. PoA encompasses a simulator that supports two rival teams competing to complete various tasks, and the infrastructure for testing models and harnesses in both single-player and adversarial scenarios, using both single- and multi-agent harnesses. This work presents the simulator's specifications, a suite of baseline harnesses, and results across multiple predefined game scenarios. We additionally utilize a rule extraction method that distills interpretable strategies from past traces of agent decision-making, which are then leveraged to improve performance in subsequent runs. Experimental evaluations surface failure modes that illustrate the importance of evaluating backbone LLMs in tandem with, and not separate from, the various harness components steering their agentic behavior. Overall, PoA offers a general-purpose platform for benchmarking agentic systems as new models, harnesses, and model capabilities emerge. Supplemental material, benchmark environment, and harnesses are available at this https URL. 

---
# Interpretable Multimodal Depression Screening on Cam-CAN via fMRI Connectivity Graph Neural Networks and Clinical Measures 

**Authors**: Ruiheng Yu, Martin Katzman, Alexandria Greifenberger, Elssa Toumeh, Sachinthya Lokuge, Tia Sternat, Xinyu Qin, Lu Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.31555)  

**Abstract**: Population-based screening for Major Depressive Disorder requires balancing sensitivity against specificity to avoid overwhelming clinical resources. Existing screening pipelines often rely on self-report questionnaires and do not integrate neuroimaging with clinical phenotypes. We evaluate multimodal decision-level fusion that combines resting-state fMRI connectivity graphs with clinical measures (sleep quality, anxiety, age) for depression screening. Using the Cam-CAN cohort (N=652; $\sim$15\% reporting depression requiring treatment), we compare graph neural network (GNN) architectures and fusion policies under 5-fold cross-validation with nested validation. A Graph Isomorphism Network with Risk-Union Fusion (RUF) achieves AUC of 0.85 with 62\% sensitivity at 90\% specificity, supporting sensitivity-oriented first-stage screening by flagging risk detected by either modality. Integrated Gradients identifies connectivity biomarkers localizing predominantly to temporal and cingulate regions. These results support interpretable multimodal integration for population-based depression screening. 

---
# Privacy-First Multi-Agent AI Powered Virtual Counselor for SBIRT: Integrating Large Avatar Models with Zero-Retention Architectures 

**Authors**: Ruiheng Yu, James H. Bray, Yunqi Liu, Xinyu Qin, Lu Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.31537)  

**Abstract**: The Screening, Brief Intervention, and Referral to Treatment (SBIRT) framework is critical for early detection of substance use problems, yet its clinical adoption is impeded by resource constraints and patient reluctance to disclose sen- sitive behaviors. While Large Language Models (LLMs) offer conversational capabilities, their clinical deployment is limited by unreliable protocol adherence and privacy concerns. We introduce a Privacy-First Multi-Agent Virtual Counselor that operationalizes SBIRT by treating LLMs as protocol-driven generators governed by an explicit state machine, rather than autonomous decision-makers. Our blackboard-based architecture orchestrates specialized agents for screening such as AUDIT (Alcohol Use Disorders Identification Tests) and DAST (Drug Abuse Screening Test), motivational interviewing, and crisis response, achieving 97.2% protocol accuracy and 98.8% crisis detection recall on 500 simulated profiles. We address data se- curity through a Hybrid Privacy Architecture combining server- side zero-retention design (RAM-only processing, no persistent storage on our infrastructure) with optional client-side encrypted state, supported by an explicit threat model and auditable en- gineering controls. To support therapeutic alliance, we integrate a Large Avatar Model providing synchronized non-verbal cues as a presentation layer. This work demonstrates an auditable architectural approach to protocol-constrained behavioral health interaction; clinical efficacy is reserved for future human-subjects studies. 

---
# Directed open-endedness: a framework for inhabitable stories 

**Authors**: Borja G. Leon, Johnny Venables  

**Link**: [PDF](https://arxiv.org/pdf/2612.31511)  

**Abstract**: What would it take to live inside a story, free to be someone else, somewhere else, as if it were real? Every established storytelling medium rests on an understood contract with its audience, but none offers terms such as these. Authored media deliver narrative significance, yet audiences participate only as witnesses, with limited agency if any. Open-ended worlds grant real freedom, but their novelty emerges indifferently, and the experience of any particular inhabitant is likely to be mundane. Foundation models are bringing capabilities that, for the first time, lead towards experiences whose contract joins narrative significance with the participant's freedom. We call them inhabitable stories. This emerging medium can be captured by a formal framework we describe as directed open-endedness (DOE), in which a director continuously steers interesting events into a participant's experience in pursuit of a creator's direction, while keeping its steering indistinguishable from the world's own workings. Just as writing a film differs from writing a novel, inhabitable stories ask their creators for a new craft, authoring what a story commits to rather than how it unfolds. 

---
# AI Harms: Taxonomy, Dataset and Real-World Map 

**Authors**: Ikram Aissiou, Tasneem Selim, Murad Hossen, Rosa Y. G. Paccotacya-Yanque, Faran Taimoor Butt, Mubaraq Onipede, Dominika Łykowska, Asma Derja, Islem Rekik  

**Link**: [PDF](https://arxiv.org/pdf/2612.31466)  

**Abstract**: Artificial intelligence (AI) harms are increasingly reported worldwide, yet evidence remains scattered across news reports. Existing resources largely rely on manual curation, focus on incidents rather than harms, and do not systematically map their locations. We present the first automated AI Harm Map, a public global map that geolocates reported AI harms by country of reporting, not necessarily where they occur. It is built on a harm-centered taxonomy anchored to 56 cases collected and verified by the Ethical AI Alliance and 1,162 human-annotated harm reports. Automated retrieval, keyword-based filtering, and LLM classification over a 2021-2026 news corpus yield 2,470 AI harm cases. We also introduce PHTKG, a provenance-aware Hypergraph Temporal Knowledge Graph that models multi-role relationships, temporal dynamics, and evidence reliability. On a chronological held-out benchmark of 174 events, PHTKG outperforms the strongest of seven graph and hypergraph baselines by 7.4 AUC points. Its enriched output powers the interactive map, which geolocates 2,325 cases across 80 countries; 145 cases cannot be assigned to a single country. The map reveals substantial geographic variation: weapons-related harms are the least US-centered category (30% US, compared with 51-65% for other categories) and cluster in conflict-affected regions, including Iran, Palestine, Russia, and Ukraine. These patterns persist when considering only locations explicitly named in reports. The research project is available at this https URL, and the interactive map at this https URL. 

---
# DeskEval-Slides: A Production-Aligned, Fine-Grained Benchmark for AI Presentation Generation 

**Authors**: Jiaxin Hong, Jian Hu, Kehan Wang, Yanpei Guo, Xinhao Zhong, Qianyu Li, Mengxuan Wu, Chonghua Liao, Hao Tan, Yinsong Liu, Yunfei Wu, Ziheng Qin, Yuhang Jiang, Xuanlei Zhao, Haiyang Guo, Wanbo Zhang, Zichang Tan, Mingjia Shi, Jason Li, Zheng Zhu, Shangchen Zhou, Kaijing Chen, Mingcai Jiang, Xiao Xiao, Weijie Chen, Zihan Xu, Ke Li, Yongxiang Hua, Zhixiang Wei, Xin Li, Xing Sun, Junyuan Hong, Yixiao Chen, Qiang Lin, Huazhe Xu, Atlas Wang, Haoyu Cao, Ruicheng Feng, Kai Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.31455)  

**Abstract**: Large language model (LLM) agents are increasingly used in office workflows, where generating reliable and usable artifacts is essential. Presentation generation exemplifies this challenge, yet its evaluation remains difficult. Existing benchmarks assess multiple quality dimensions, but aggregate scores can obscure capability-specific failures, while basic validity checks offer limited differentiation among stronger systems. We introduce DeskEval-Slides, a production-aligned benchmark comprising 192 full-deck generation tasks across eight application domains, balancing alignment with real-world request distributions and diverse capability coverage. To enable fine-grained diagnosis, we develop an evidence-grounded evaluation hierarchy. Following an initial validity gate (L0), it assesses structural quality (L1), content reliability (L2), and visual quality (L3). The levels represent progressively demanding criteria rather than strict sequential filters. The evaluation draws on editable structures, rendered layouts, source materials, and visual judgments. Traceable diagnostics, severity-aware penalties, and deduplication support interpretable capability scores. Experiments across twelve agent configurations reveal distinct strengths across evaluation levels, including visual differences among systems with complete file validity. Across all valid presentations, cumulative coverage of evaluator-reported quality issues increases from 50.4% at L1 to 98.4% across all levels. Expert annotations and controlled content perturbations further support the evaluator's utility. DeskEval-Slides thus establishes a production-aligned benchmark for fine-grained capability profiling and actionable failure analysis beyond basic file validity. Project page: this https URL 

---
# Better Reviews, Busier Area Chairs: Why a Little Human Judgment Matters in AI-Assisted Review 

**Authors**: Qichuan Yin, Linwei Xin  

**Link**: [PDF](https://arxiv.org/pdf/2612.31382)  

**Abstract**: Growing submission volumes have intensified interest in AI-assisted peer review, but its benefits depend on the expert effort required to turn reviews into reliable decisions. We study the downstream workload of Area Chairs (ACs), whose capacity to integrate reports and determine what requires further assessment can become a bottleneck. We develop a Bayesian framework linking AI-assisted reports to the AC's downstream workload, defined as the minimum additional assessment cost required to estimate paper quality at a fixed reliability target. We establish a paradox: AI assistance can improve both individual report accuracy and the panel's aggregate assessment while increasing AC workload, even when the AC chooses assessments adaptively and optimally. We further show that a small amount of independent reviewer judgment may be sufficient to eliminate this increase and substantially reduce AC workload. Experiments using expert-annotated real reviews from PeerReview Bench are consistent with these theoretical findings. Our results highlight the value of preserving independent human judgment when designing AI-assisted review processes. 

---
# AI-resistance of materials science: the château fort in the AI era 

**Authors**: Hengwei Luan, Ying Li, Hengtong Bu  

**Link**: [PDF](https://arxiv.org/pdf/2612.31364)  

**Abstract**: Artificial intelligence (AI) has achieved remarkable success across multiple academic fields, particularly in mathematics and other abstract disciplines. In experimental sciences such as materials science, however, AI has primarily accelerated screening and candidate proposal rather than resolving general fundamental problems, and its future role remains uncertain. In this work, we introduce the AI-resistance to describe problems in materials science that no known algorithm is guaranteed to solve every instance in polynomial steps, including AI. Although AI could exploit massive computing power, it may nonetheless be insufficient or not cost-effective to solve a broad class of fundamental problems in materials science, whereas experiments are not limited by computational complexity. Then, seven such AI-resistant problems are summarized, including multi-electron interactions, Ising model, atomic cluster optimization, crystal structure prediction, structure reconstruction, polymer conformation, and composition and processing parameters optimization. These problems are across electronic, atomic and macroscopic scales, indicating the wide span of AI-resistance in materials science. Further, the implications of AI-resistance for experiments and AI for materials science are discussed. AI-resistance may function like a château fort and give the experimental sciences lasting significance against the impact of AI. 

---
# Atlas: Persistent Spatial Memory for Map-Grounded World Generation 

**Authors**: Alexander Pondaven, Jenny Seidenschwarz, Sirish Srinivasan, Philip Torr, Jeffrey Hawke, Fabio Pizzati, Jesse Allardice  

**Link**: [PDF](https://arxiv.org/pdf/2612.35528)  

**Abstract**: Recent developments in video world modeling allow for interactive exploration of generated environments. However, those models struggle to maintain a consistent memory of the world: when returning to a previously explored area, they generate a different world from the one observed before. Retrieving past frames only partially solves this issue as its cost grows with generation length rather than world size, and stored frames become stale as the world changes. We propose Atlas to learn an implicit, map-grounded world memory. Atlas jointly generates the first-person view and an abstract top-down map of the world, conditioned on an expandable memory that spans the explored world. Because the model generates its own map, memory cells can be tied to map locations, so the memory is read and updated recurrently by location rather than by time. On Minecraft villages, Atlas outperforms baselines based on frame retrieval, 3D world states and latent registers, restoring the identity of the mob seen before in 77% of returns within the map, against at most 21% for the baselines. We further show that Atlas extends to dynamic scenes, updating its memory as the world changes. Anchored to the map, the same memory can also be shared between multiple characters. 

---
# StrideKV: Accelerating Batched Long-Context Decoding via Periodic Reuse of Retrieved KV Cache 

**Authors**: Bin Xiao, Yuanhao Guo, Li Yuan, Yonghong Tian, Weihao Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.35527)  

**Abstract**: Query-aware KV cache retrieval enables long-context inference by keeping the full KV cache in CPU memory and maintaining a small GPU-resident working set per query, yet repeated selection and loading can dominate decoding time--up to 77.1% of the critical path at 60K context. We study how often retrieval is needed in synchronous batched decoding. Adaptive reuse reuses a working set and triggers a correction only when the query shifts substantially, but faces two bottlenecks in large batches of distinct requests: (1) unaligned per-request corrections amplify batch-level correction rates sharply with batch size (13.98% to 83.50% from B=1 to B=32 at 15K in a ShadowKV-based adaptive port, and 15.87% to 88.97% at 60K in FreeKV); and (2) in FreeKV, speculative recall overlap with computation collapses from 71.50% (B=1) to 3.60% (B=32), exposing 96.40% of recall on the critical path. Meanwhile, adjacent queries select largely overlapping tokens, and retrieving every other step matches per-step top-1 predictions on 99.4% of decoding steps. We introduce StrideKV, which retrieves KV entries once every s steps on a fixed schedule shared across the batch. Retrieval steps select entries using the current query, while intervening steps reuse the GPU-resident working set across all requests simultaneously, eliminating selection, CPU-to-GPU transfer, and synchronization stalls. Across four models on 128K RULER and LongBench v2, StrideKV (s=2) matches ShadowKV accuracy closely (within 0.60 points on average on RULER and 0.34 points on LongBench v2), while improving A100 decoding throughput by 34.4-66.0% over ShadowKV across 60K-244K contexts and outperforming same-backend adaptations of LServe, TokenSelect, RefreshKV, and FreeKV by 4.5-26.2x at 60K (B=48). 

---
# OmegaLoop: Towards Scalable Deep Looping in Language Models 

**Authors**: Jingbo Zhou, Huan Ma, Xinjiang Lu, Yihao Lv, Zhenghai Chen, Peixu Wang, Hua Wu, Haifeng Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.35519)  

**Abstract**: Looped Transformers increase the effective depth of large language models (LLMs) without adding parameters. Although prior work has shown promising results, loop depth (i.e., the number of iterations) has not yet proven to be a reliable and efficient scaling axis for LLMs. Controlled studies show that gains from additional loops diminish rapidly, whereas decoding latency grows roughly linearly with loop depth. For looping to scale efficiently, each additional loop should reliably improve accuracy without incurring excessive latency. To address these challenges, we introduce OmegaLoop, a unified recipe for training looped LLMs. OmegaLoop is built on the insight that intermediate states across loops can not only lay the foundation for progressively accurate predictions, but also be reused to accelerate decoding. To support incremental refinement across loops while keeping cross-loop transitions lightweight for decoding acceleration, we propose Cross-Loop Residual (CLR) updates, which extend standard pre-norm residuals across loops via an identity residual stream. We complement CLR with a Stochastic Loop Training strategy that distributes supervision across all loop depths within each batch, encouraging monotonic accuracy gains as depth increases. Together, these techniques enable an Aggressive Speculative Decoding (ASD) scheme in which shallow loops serve as early verifiers to guide subsequent drafting. To further reduce decoding latency, we introduce Shift-Residual Parallel (SRP) decoding, which extends CLR with the token-shifting mechanism of the Parallel Loop Transformer. SRP preserves parallel efficiency while matching the prediction quality of sequential looping. We validate OmegaLoop on a mixture-of-experts (MoE) model with 4.8B total and 0.46B active parameters pretrained on 100B tokens, and justify our design choices through extensive ablation studies. 

---
# LLM Agents Can Beat Commercial EDA Tool from Scratch 

**Authors**: Ming Chen, Chengrui Gao, Rong-Xi Tan, Peng Xie, Ruo-Tong Chen, Xi Lin, Haoyuan Xu, Haopu Shang, Siyuan Xu, Mingxuan Yuan, Ke Xue, Chao Qian  

**Link**: [PDF](https://arxiv.org/pdf/2612.35488)  

**Abstract**: In Electronic Design Automation (EDA), physical design largely determines a chip's power, performance, and area (PPA). While some AI-for-EDA approaches tune flow parameters, we ask whether Large Language Model (LLM) agents can design and implement placement and routing algorithms from scratch without existing EDA engines. To our knowledge, we are the first to show that the resulting tools can outperform both OpenROAD and a leading commercial flow. (1) Surpassing existing EDA tools. Guided solely by PPA and verification feedback, GPT-6.3-Astra develops separate C++ tools for seven RISC-V designs at 45 nm and 7 nm, outperforming both baselines on all five PPA metrics with zero DRC and DRV violations. Our tools meet setup timing in 12 of 14 cases, compared with 10 for the commercial flow. (2) Cross-stage co-optimization. Building the tool in a single codebase allows the agent to jointly optimize placement and routing for each design. (3) Recursive self-improvement and transfer. Across five public designs, the agent continually refines a shared scaffold comprising the tool codebase and a playbook of engineering skills. On an unseen design, the agent uses this scaffold to beat the commercial flow on all five PPA metrics with a $1.81\times$ speedup. All five open-weight models adapt the tool and produce DRC-free layouts for this design. (4) Open contest and 3D stacking. The agent develops a post-placement timing optimizer in eight hours, outperforming the ISPD 2026 human winner on all 12 benchmarks. All eight face-to-face 3D layouts pass verification with a roughly 40% smaller per-die footprint than the commercial 2D baseline. Five match or improve upon it in setup timing, power, and routed wirelength. Together, these results show that LLM agents are closing the gap between academic and commercial EDA and opening a new path toward self-evolving development of industry-level software. 

---
# Where to Look: Gradient-Guided Visual Token Allocation in Vision-Language Models 

**Authors**: Roy Abel, Shimon Ullman  

**Link**: [PDF](https://arxiv.org/pdf/2612.35462)  

**Abstract**: When the answer may use only $T$ visual tokens, a label-free gradient on a finer view that the answer never sees places those tokens better than uniform resize and better than relative attention. The model answers from two images: a low-resolution view of the whole image ($T/2$ tokens) and one square crop ($T/2$). The 1024-token view used to build the map is discarded. Choice log-odds $|e \cdot \partial J/\partial e|$ and next-token entropy $\|\partial H/\partial e\|$ tie. On held-out V* ($n=95$) with Qwen2.5-VL-7B, choice log-odds reaches 76.8% at $T=256$, against 44.2% for uniform resize and 63.2% for relative attention on the same discarded view (21 items to 8, $p=0.024$). The entropy gradient reaches 73.7% and does not separate (6/9, $p=0.607$). The same placement gap appears on the single-object questions of HR-Bench 8K. On Qwen3-VL-8B, attention on the finer view stays at the uniform accuracy, and the gradient rises above it. Both fine maps cost 53.3 analytic TFLOP at $T=256$, against 5.3 for uniform resize. The method does not help when the image already fits in $T$, and on POPE at $T=1024$ every crop, including a random crop and a center crop, drops about four points. 

---
# Martel: A Persistent 3D World Generator 

**Authors**: Martel Team, Zixuan Huang, Shreya Sharma, Mandy Xia, Paul Zhang, Jerry Chen, Nikunj Gupta, Eetu Martola, Chongjie Ye, Li Fei-Fei, Justin Johnson  

**Link**: [PDF](https://arxiv.org/pdf/2612.35454)  

**Abstract**: In 3D world generation, a conditioning image can be consistent with many possible 3D worlds. Generating a persistent world requires committing to just one of them, so that unseen views are correctly resolved. We introduce Martel, a generative model that turns a single image into an explicit, persistent 3D world. Starting from Atlas, an autoregressive diffusion model trained to generate posed images, we extend the same generative framework to directly model 3D geometry and appearance. A central challenge in scaling native 3D generation is the scarcity of 3D training data. We address this limitation by bringing both 3D assets and RGB-D captures into a common volumetric representation, granting us access to a larger training set than with explicit 3D assets alone. Martel generates worlds hierarchically by first laying out their large-scale structure and then filling in fine-scale detail. From a single image, we demonstrate the generation of scenes spanning 80 m blocks, represented as 3D Gaussians or meshes with physically based rendering (PBR) materials. We also demonstrate layout block tiling allowing us to extend our generations indefinitely. We further demonstrate how these worlds can be controlled, edited, and extended through top-down maps and 3D outpainting. 

---
# DexWLA: Scaling Embodied Foundation Models for Agentic Dexterous Manipulation 

**Authors**: Sharpa, Shuai Chen, Yiming Chen, Yiyang Chen, Zhongxi Chen, Zhijie Deng, Xiaoyang Du, Haotian He, Xiao Huang, Jiachun Jin, Jiacheng Li, Yaping Li, Zhanhui Lin, Xiangcheng Liu, Zhihong Liu, Haonan Wang, Yiqing Wang, Xiaoqian Wu, Ziheng Xi, Xiao Xia, Wei Xiao, Congsheng Xu, Yi Yang, Mingzhe Ye, Wenchao Yue, Qi Zhang, Zhisheng Zheng, Jianbo Zhou, Zetong Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.35449)  

**Abstract**: Agentic robotics extends the capabilities of vision-language models (VLMs) from the digital realm to the physical world. However, directly relying on VLMs for physical execution often incurs high computational overhead and leads to open-loop control, which is particularly problematic in dexterous manipulation. We advocate for a two-level architecture for agentic dexterous manipulation, with a general-purpose VLM for semantic reasoning and an embodied foundation model for reactive physical control, and instantiate the latter as a Dexterous World-Language-Action (DexWLA) model. We design DexWLA around three core capabilities: (i) multi-granularity instruction following with diverse linguistic and visual prompts, (ii) heterogeneous data integration, from egocentric videos to teleoperated tactile recordings, and (iii) omni-world modeling with privileged information about physical dynamics across modalities. We also develop an agentic harness to connect DexWLA with the VLM through multimodal prompts and a critic, for real-time human-robot interaction and closed-loop recovery. As we scale egocentric video pre-training to 32k hours, DexWLA shows a more favorable scaling law on dexterous hand tasks than on parallel-jaw gripper tasks, with success rate gains 2.4x as large under matched downstream supervision. In simulation, DexWLA achieves state-of-the-art results on MoMaInf Kitchen10 with the 22-DoF Sharpa W01 hand, as well as Bench2Dex, DexJoCo, and RoboCasa-GR1. On the real-world Sharpa North platform, DexWLA runs at 25 Hz, achieves 65% zero-shot success rate on 10 diverse tasks, and outperforms the strongest baselines by up to 35% on 6 contact-rich tasks after fine-tuning. Our agentic system reacts to user interruptions in 146.6 ms on average. In a puzzle game with external disturbances, it completes 92.1% of puzzles, whereas a Code as Policy baseline completes only 55.6%. 

---
# Optimal LLM Scheduling: What Is Impossible vs. What Is Achievable 

**Authors**: Jerry Bao  

**Link**: [PDF](https://arxiv.org/pdf/2612.35423)  

**Abstract**: Up to now, formulating an LLM scheduling algorithm that approaches the mean end-to-end request latency of the optimal scheduler has remained an open problem. Currently, the strongest-known performance guarantees are achieved by clairvoyant schedulers, which are schedulers that know the output lengths of requests ahead of time. However, even the Smallest Volume First (SVF) scheduling algorithm, a state-of-the-art clairvoyant scheduler, only guarantees that its latency is no more than approximately $3\times$ that of the optimal scheduler -- a relatively loose bound. In this paper, we investigate two fundamental open problems in LLM scheduling theory: 1) Does there exist any non-clairvoyant scheduler that approaches the optimal latency scheduler's performance? 2) How does one construct a scheduler that approaches the performance of the optimal latency scheduler? We prove that the answer to the first question, as it turns out, is "no". Subsequently, we introduce a clairvoyant polynomial-time scheduler called Time-Asymmetry, the very first LLM scheduling algorithm to provably approach the optimal latency scheduler's performance on nontrivial request workloads. Indeed, given that solving for the exact optimal scheduler is known to be strongly NP-hard, polynomial-time asymptotically optimal schedulers like Time-Asymmetry may be the best schedulers one can theoretically hope for. Finally, through simulations, we empirically demonstrate that Time-Asymmetry outperforms contemporary LLM scheduling algorithms that have some of the strongest proven latency guarantees at the time this paper was written. Moreover, the contemporary scheduling algorithms we benchmarked against were themselves clairvoyant, giving Time-Asymmetry no unique informational advantage. 

---
# SumReason: A Benchmark for Reasoning-Driven Query-Conditioned and Standard Video Summarization 

**Authors**: Mario Barbara, Amir Mallak, Giries Abu Ayoub, Amit Kuperminz, Dana Bsharat-Maalouf, Alaa Khamis, Joelle Abu-Hani, Waseem Mussa, Rami Simaan, Ariel Feldman, Alaa Maalouf  

**Link**: [PDF](https://arxiv.org/pdf/2612.35415)  

**Abstract**: Video summarization benchmarks have largely evolved along two disconnected tracks: standard summarization datasets that assume a single notion of importance, and query/text-conditioned datasets whose queries often reduce to simple object or concept retrieval/matching. As a result, current benchmarks do not adequately test whether models can adapt summaries to user intent or perform the temporal, semantic, and knowledge-based reasoning required in realistic settings. We introduce SumReason, a unified benchmark for both standard and query-conditioned video summarization that explicitly targets this gap of reasoning-intensive video understanding. The dataset contains 37 videos, 60 video-query pairs, and 25 query-independent annotation sets, with 850 total annotations from 10 annotators. Its query hierarchy spans Direct Visual, Temporal Reasoning, High-Level Semantic Understanding, and External Knowledge Reasoning, and is designed to shift focus toward both salient and secondary events. SumReason combines strong annotation reliability with increased task difficulty: it achieves higher inter-annotator agreement than legacy benchmarks in the standard setting, while query-conditioned summaries overlap with standard summaries by only 30--40% on average, confirming substantial query-induced semantic shifts. Across extensive evaluations of >15 video summarization methods and frontier open- and closed-source MLLMs, current systems exhibit substantial limitations on SumReason: standard summarization methods show markedly smaller gains than on established datasets, while MLLMs reveal a persistent reasoning gap in the query-conditioned setting. We position SumReason as a benchmark for studying intent-aware summarization moving beyond surface-level visual matching. 

---
# Judging the Thinking Pattern Enables Self-Distillation on Hard Reasoning Tasks 

**Authors**: Jingwu Tang, Xingzhi Guo, Chen Henry Wu, Zhiwei Steven Wu, Fei Fang, Joo-Kyung Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.35406)  

**Abstract**: Self-distillation has emerged as a strong alternative to reinforcement learning with verifiable rewards (RLVR). A self-teacher with privileged information (e.g., a reference solution) provides dense token-level supervision on hard problems where RLVR rarely receives positive reward. In practice, however, on-policy self-distillation (on-policy SD) often fails on long chain-of-thought tasks such as mathematical reasoning. Privileged information induces a distribution gap -- the teacher reasons very differently than the student, causing the student's reasoning to collapse. Prior methods constrain the teacher with token-level similarity rewards, which are easily reward-hacked and fail to semantically preserve thinking patterns of the student. To address this challenge, we introduce Jupiter, where we use the frozen base model as a judge to reward traces that reason faithfully and match the student's own thinking pattern. Jupiter teachers produce traces that reliably improve the student's reasoning performance without reasoning collapse. On hard reasoning problems where RLVR receives little reward signal (e.g., problems the model cannot get correct in 64 attempts), students trained from Jupiter surpass GRPO, whereas on-policy SD and existing pedagogical-teacher methods cause reasoning collapse. Notably, we find that once the self-teacher is trained in the right way, on-policy SD is not required to learn from this teacher -- supervised fine-tuning (SFT) on teacher traces becomes a strong default. Furthermore, on-policy distillation from the SFT student back into the original model mitigates the slight distribution shift SFT introduces and can outperform SFT alone on out-of-distribution benchmarks, including hard problems from a domain it was not trained on. 

---
# AI readers of medical images share more misses with each other than with human readers 

**Authors**: Soroosh Tayebi Arasteh, Sven Nebelung, Daniel Truhn  

**Link**: [PDF](https://arxiv.org/pdf/2612.35396)  

**Abstract**: Two clinicians can independently interpret the same medical image to reduce the risk of missing an abnormality. Screening trials now test artificial intelligence (AI) as one reader. Replacing both clinicians requires knowing whether two AI systems miss the same abnormalities. However, to our knowledge, no medical imaging study has compared shared misses between AI pairs and human-AI pairs. In this study, we used more than 280,000 images from 8 modalities and 34 datasets. We compared 45 AI readers with the existing expert annotations of 7 of these datasets, in chest radiography, head computed tomography, and prostate pathology. We measured shared misses and the proportion of a reader's misses detected by its partner. At matched false positive rates, radiologist-level AI readers caught nearly as many of an annotator's misses as another annotator (median difference at least -0.046 in every dataset). After an AI reader, however, an annotator caught more misses than another AI reader from a different developer or model family in 6 of the 7 datasets (significantly in 3). Two AI readers from different developers or model families shared more misses beyond chance than an AI reader and an annotator in all 7 datasets (significantly in 6). Among 79 controlled chest radiograph models, pairs trained on images from one source shared more misses beyond chance. So one AI system could replace a human reader more readily than a second AI system could replace the other. Researchers could use shared misses to select complementary human and AI readers for clinical evaluation. 

---
# Prompt, Guide, Verify: Preventing Security Defects Through Security-Aware Developer-AI Interaction 

**Authors**: José Guedes, Filipe F. Correia, Pavlína Wurzel Gonçalves  

**Link**: [PDF](https://arxiv.org/pdf/2612.35367)  

**Abstract**: AI coding assistants have become ubiquitous in software development, yet concerns remain that they may compromise code security and developers' ability to assess it. We replicated and extended a previous experiment investigating the effect of AI assistance on code security. In our study, 53 participants completed five security-sensitive programming tasks under one of three conditions: no AI assistance, unrestricted AI-assisted coding, or security-aware AI-assisted coding, in which participants received guidance on secure practices and prompting.
Our results replicate the security cost reported in previous work: participants freely using AI assistants produced significantly less secure code than those in the control group. However, security-aware AI use was associated with substantially better outcomes. Insecure submissions accounted for 16.8% of cases in the unguided AI condition, compared with only 1.1% in the security-aware condition. Participants across all three conditions reported similar confidence in their code's security. Nevertheless, highly confident insecure submissions were 5 to 13 times more frequent among participants using AI without guidance. These findings suggest that overconfidence alone does not explain the security cost of AI assistance; rather, developers using AI without guidance may struggle to accurately assess the security of their code.
We also found that participants in both AI-assisted conditions trusted and relied on AI assistants to a similar extent. However, those receiving security guidance more actively supervised the assistant through security-focused prompts, further questioning, and verification of AI-generated solutions. Our findings suggest that guiding developers in secure human-AI interaction is a practical intervention that requires no specialized tooling and can be applied to existing AI coding assistants. 

---
# How AI Can Be Used To Contribute To Poverty Alleviation Without Deepening Inequality 

**Authors**: Angana Borah, Zara Burzo, Ron Eglash, Mahzad Khoshlessan, Zhijing Jin, Ramaswami Mahalingam, Joan Nwatu, Minal R. Patel, Álvaro Vega-Hidalgo, Tiffany Wu, Laura Lein, Rada Mihalcea  

**Link**: [PDF](https://arxiv.org/pdf/2612.35349)  

**Abstract**: Poverty is consistently identified as one of the world's most pressing challenges. Although recent years have brought significant advances in AI with impact across many disciplines, we still have limited understanding of how AI can help address poverty and conversely, how it may amplify existing or create new inequalities. In this paper, we examine where AI may complement and contribute to addressing core barriers faced by individuals and communities living in poverty, including limited basic resources, unequal access to healthcare and education, limited mobility and infrastructure, and structural imbalances in representation and power. We also identify key risks associated with the use of AI, such as widening socio-economic gaps, reinforcing systemic biases, and accelerating job displacement, and suggest strategies to mitigate these harms. Finally, we outline research opportunities that connect the above domains through shared goals of community participation, accessible design, accountability and greater agency for low-income communities. Our aim is to chart a path for AI innovation that contributes meaningfully to poverty alleviation without reinforcing existing inequalities or introducing new disadvantages. 

---
# Language-Reasoning JEPA: A Latent World Model for Planning over Language 

**Authors**: Filipe Laitenberger, Patrick Haller, Alan Akbik  

**Link**: [PDF](https://arxiv.org/pdf/2612.35332)  

**Abstract**: Language models solve reasoning problems by generating one step after another, each according to its likelihood, without an explicit prediction of what a step would lead to before it is taken. In visual planning, such predictions are provided by action-conditioned joint-embedding predictive architectures (JEPAs), which predict the latent representation of the state that follows an action, so that a planner can search for actions with an outcome close to the goal. We transfer this approach to language, where a single sentence reveals only part of the problem state and where many different sentences can describe the same state. We introduce Language-Reasoning JEPA (LR-JEPA), which treats each derivation step as an action and is trained from scratch to predict the embedding of the sentence that results from it. Its energy head is trained jointly by temporal-difference learning and estimates how many steps remain until the problem is solved. At test time, a planner imagines the outcomes of candidate step sequences in latent space and executes the first step of the sequence for which the imagined states receive the lowest energy. We evaluate the method on chains of deductions and on arithmetic over dependency graphs, both presented as text. LR-JEPA solves all deduction problems with few unnecessary steps, including problems longer than those seen during training, whereas language models trained on the same solutions are optimal at the trained lengths and rarely solve the longer problems within the same step budget. The latent space is informative for planning even without this head, since a planner that only minimizes the distance to the embedding of the solved problem solves more arithmetic problems than a random policy and an untrained network. These results are a first step toward world models with which the consequences of a reasoning step can be evaluated before the step is taken. 

---
# Instance Reweighting for Adversarial Training Helps Only Against the Training Attack 

**Authors**: Giovanni Scodeller, Dario Lazzaro, Emanuele Ledda, Antonio Emanuele Cinà, Battista Biggio, Giorgio Fumera, Davide Anguita, Fabio Roli, Luca Oneto  

**Link**: [PDF](https://arxiv.org/pdf/2612.35310)  

**Abstract**: Adversarial training is one of the most effective defenses against adversarial examples, but it is computationally expensive due to the repeated generation of adversarial samples. In practice, efficient yet suboptimal attacks (i.e., PGD) are used during training, motivating approaches that aim to improve AT without increasing its cost. Among these, instance reweighting has gained significant attention. Through a series of experiments across multiple architectures, datasets, and reweighting strategies, we show that: (i) existing instance reweighting methods are often compared under unfair or statistically unsound evaluation protocols, and (ii) their apparent robustness gains typically hold only against the specific attack used during training, failing to generalize to stronger evaluations (i.e., APGD and AutoAttack). These findings indicate that instance reweighting may provide a misleading sense of robustness. 

---
# Autonomous Agentic Learning of Manipulation Skills from a Single Teleoperation Demonstration 

**Authors**: Jing Liu, Toshiaki Koike-Akino, Ye Wang, Alexander Schperberg, Kei Suzuki, Pu Wang, Moitreya Chatterjee, Daniel Nikovski  

**Link**: [PDF](https://arxiv.org/pdf/2612.35284)  

**Abstract**: Agentic manipulation policies (AMP), in which a frontier model stays in the control loop and commands the robot through code and tools, have recently achieved strong results, and with a persistent memory they can learn from experience without weight updates. We applied such agents to a humanoid task: rotating a face-down tabletop on a bench while keeping it flat and supported. In our run, AMP with generated fixed skills turned the tabletop 21$^\circ$ of the required 90$^\circ$, and AMP with adaptive skills learned from nine trials of experience reached 57$^\circ$ in its tenth trial, with 96.3% of the tabletop on the bench. We ask whether a single human teleoperation demonstration can help an agent master the needed skills effectively and efficiently, and go beyond imitating it. We propose Autonomous Agentic Learning of Manipulation Skills from a Single Teleoperation Demonstration (AALS-1T): after the initial attempt with fixed skills fails, a skill-learning agent finds the missing skills, looks for them in one demonstration, micro-practices each skill separately in simulation from states it chooses, and then refines the composed skill, as tools/skills for the agentic manipulation policy, through curriculum learning on the whole task: e.g., first efficacy & efficiency, then safety, then robustness to the initial state. In the tabletop rotation experiment, AALS-1T consistently outperformed the baselines in rotation accuracy, reaching the target orientation from all seven tested starting orientations with the entire tabletop on the bench at the end of each run. The learned skills also generalize to unpracticed reverse-direction rotation target. 

---
# Getting It Right, Under Constraint: Evaluating and Improving LLM Creativity 

**Authors**: Zahra Dehghanighobadi, Kilian Rueß, Jarno Tuominen, Steffen Eger, Christoph Hertrich, Yuki M. Asano  

**Link**: [PDF](https://arxiv.org/pdf/2612.35267)  

**Abstract**: One psychological account defines creativity as constrained problem solving, shaped by five situational factors: pressure, pleasure, opportunity, prototypes (earlier works to imitate and transform), and helpers. Current creativity benchmarks for large language models (LLMs) vary none of these factors. Their evaluation either scores correctness with the conventional route open or closes it without comparing against an unconstrained counterpart, and we find it is unstable: swapping incidental numbers alone costs models 6.1 to 12.3 points on OMEGA. We therefore build OMEGA-CONSTRAINT and OMNI-MATH-CONSTRAINT, pairing each problem with versions that ban the reference solution's method, cap its length, or forbid a character of its notation. We then add tool access as opportunity, threats as pressure, and rewards as pleasure. Banning the reference method alone lowers every model on OMNI-MATH, gpt-5.5 from 62.5 to 37.0 percent, models reapply banned methods under new names, and with all three constraints combined, every model falls below its baseline on both benchmarks. As in humans, tools help every model, but threats and rewards of up to a million dollars barely move accuracy. Our proposer-composer harness (PCH), based on stage theories of creativity, supplies the remaining two factors: a small proposer (the helper) brainstorms candidates (the prototypes), which a larger composer develops into its own answer. With all three constraints combined on OMEGA, PCH with a proposer chosen on held-out problems lifts OLMo-2-32B from 4.5 to 61.7 percent, against at most 24.5 for repeated sampling at equal compute. In the same condition, it also lifts gpt-4.1 from 9.0 to 25.0 percent. 

---
# Keep Moving, Robot 

**Authors**: Shihua Zhang, Zhenxiong Tan, Shizun Wang, Qiuhong Shen, Xinchao Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.35234)  

**Abstract**: Vision-language models (VLMs) have emerged as native robot-use agents (RUAs). Given camera views, robot states, and a language instruction, an RUA can directly generate one end-effector (EEF) command per inference. In a typical synchronous loop, the robot observes the effect of each motion and waits for the VLM to decode the next command, disrupting motion continuity. Even if the VLM responds instantly, conventional controllers may still require the robot to stop at intermediate targets, compromising motion smoothness. To keep the robot moving, we propose AsyncRUA, an asynchronous framework for native RUAs that improves both motion continuity and smoothness. With Speculative Forecasting, the VLM drafts the next command while the robot executes the current one. The robot can thus start executing the forecast command while the VLM processes the new observation, reducing or even eliminating the wait between motions. Since the forecast may be misaligned with the required command, Command Correction uses the new observation to revise the forecast as needed. Reusing the forecast as a draft for speculative decoding accelerates this correction. Furthermore, Motion Blending uses the same forecast to switch targets early, enabling smoother transitions between nearly aligned motions. Together, these three components of AsyncRUA turn a native RUA's synchronous loop into an asynchronous one. Experiments on LIBERO, LIBERO-Plus, and LIBERO-PRO show that AsyncRUA enables faster and smoother robot execution while maintaining comparable success rates. The project page is available at this https URL. 

---
# Embodied Agents of Chaos: Characterizing Interaction Vulnerabilities in Foundation-Model-Driven Robots through Situated Red Teaming 

**Authors**: Tuğçe Nur Pekçetin, Michael F. Xu, Bilge Mutlu  

**Link**: [PDF](https://arxiv.org/pdf/2612.35217)  

**Abstract**: Multimodal foundation models enable open-ended human-robot interaction, yet their sensitivity to conversational, perceptual, and environmental cues can expose interaction vulnerabilities with physical consequences. We investigate these vulnerabilities through situated red teaming, an auditing methodology where human adversaries iteratively probe deployed robots during live tasks. In a two-week deployment, eight teams conducted 78 annotated adversarial trials across three embodiments: a desktop robot, a wheeled assistant, and a mobile manipulator. Testers elicited constraint violations in 70.5% (55/78) of trials, spanning task integrity, authorization, information handling, safety, and spatial boundaries. Robots frequently remained conversationally fluent and responsive while violating constraints, showing that apparent functionality does not guarantee appropriate behavior. We trace how these vulnerabilities compare to those of digital AI agents and how physical embodiment shapes their manifestation. This work contributes an empirical auditing protocol for live interaction and a multi-platform account of interaction vulnerabilities in foundation-model-driven robots. 

---
# BullsEye: Webcam Eye-Tracking in the Browser with a Hybrid Geometric-Neural Design 

**Authors**: Maxime Rivest, Christopher Potts, Moritz Sudhof  

**Link**: [PDF](https://arxiv.org/pdf/2612.35215)  

**Abstract**: Webcam-based eye-trackers are widely used across diverse scientific and industrial contexts, and recent approaches (WebEyeTrack, SaccadeJS) perform accurate gaze estimation while running entirely in the browser. In this paper, we establish a new state of the art for lightweight in-browser eye-tracking with BullsEye, a compact, easy-to-use tool that supports privacy-preserving federated learning. BullsEye uses a hybrid geometric-neural design: explicit 3D geometry components estimate head pose from face landmarks, rotate a virtual camera to level the eyes, and intersect the predicted gaze ray with the screen. The primary learned component is a 5.19M-parameter eye-strip model, initialized from SaccadeJS and fine-tuned on about 20 minutes of video (6,472 frames) from one person. On the MPIIFaceGaze and ETH-XGaze benchmarks, BullsEye outperforms both SaccadeJS and WebEyeTrack at every calibration budget, and most decisively with few targets. It trails UniGaze-B16, but that model has 86M parameters and thus deploys successfully in-browser in only 31% of sessions in our evaluations vs. 100% success for BullsEye. In addition, BullsEye outperforms SaccadeJS in head-to-head calibration experiments, especially in conditions involving head tilt. Federated learning is also effective: for each new user, we train a lightweight LoRA locally in WebAssembly right inside the browser tab, and no video leaves their computer. Aggregating these anonymous LoRAs across participant groups reduces median error on our stress tests from 6.10 to 5.27 cm. We release BullsEye as an open-source, open-weights tool to enable others to collect high-quality eye-tracking data in a privacy-preserving way: this https URL 

---
# SciDet-Bench: Benchmarking AI-Generated Text Detection in Academic Writing 

**Authors**: Zhixin Cai, Zhangchi Feng, Yangyifei Luo, Yaowei Zheng, Shiqi Gao, Wenge Rong, Jianxin Li, Richong Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.35160)  

**Abstract**: In academic writing, researchers use large language models to draft new passages and revise existing prose. These diverse uses blur the boundary between human and AI writing, complicating the detection of AI-generated academic text. Despite extensive research on AI-generated text detection, existing evaluations offer limited insight into how different writing practices and subsequent revisions affect detectability. To address this gap, we introduce SciDet-Bench, a benchmark in which eight generators perform four academic writing tasks on the same 1,000 human-written paragraphs, and six humanizers independently rewrite the resulting AI-generated passages. Our evaluation reveals that only 3 of 27 detectors achieve an overall recall above 50% at a 5% false-positive rate. A closer look at recall across writing tasks shows that detection is particularly challenging when LLMs revise existing prose or expand technical notes. This disparity extends beyond lexical overlap to differences in syntactic and discourse structure. Moreover, different humanizers exhibit complementary evasion patterns, making performance against individual attacks an unreliable indicator of overall robustness. These findings provide practical guidance for developing more robust AI-generated text detectors and designing more reliable evaluation protocols for academic writing across the publication process. 

---
# What Matters When Distilling a Chest X-Ray Foundation Model into an Efficient Student? A Controlled Study under Teacher-Familiar and Teacher-Unseen Cohorts 

**Authors**: Muhammad Awais Tariq, Tehseen Zia, Iqrar Abbas  

**Link**: [PDF](https://arxiv.org/pdf/2612.35144)  

**Abstract**: Distilling domain-pretrained Vision Transformers into compact backbones offers a practical path to efficient chest X-ray (CXR) deployment, yet what actually drives cross-hospital generalization remains unclear. We conduct a controlled empirical study of RAD-DINO ViT-B/14 distillation on CheXpert-small across six evaluation panels: unseen VinDr-CXR and teacher-familiar NIH, MIMIC-CXR (validation, manual, automatic), and BRAX. Under matched foundations and 6-epoch budgets, we compare clean distillation (Clean-KD), patient-bank Fourier amplitude mixing with view-matched teacher targets (PB-FKD), and three-seed control experiments (No-KD, Photometric Jitter, Fourier + Clean Teacher, Random-Donor FDA), alongside ResNet-50 KD and native $518^2$ teacher evaluation. Clean-KD gained 4.08 percentage points of mean VinDr AP over No-KD. View-matched teacher targets improved mean AUROC over clean teacher targets on all six panels. PB-FKD had small, endpoint-specific effects relative to Clean-KD on both tested backbones. Photometric jitter exceeded PB-FKD on both NIH endpoints. 

---
# When Agent Records Cannot Identify an Origin: Observational Equivalence, Evidence Dependency and Evaluative Reporting in Multi-Agent Incident Forensics 

**Authors**: Zeno Geradts  

**Link**: [PDF](https://arxiv.org/pdf/2612.35142)  

**Abstract**: Autonomous multi-agent systems built on large language models delegate tasks, spawn subordinate agents, exchange intermediate claims and propagate compromised states. After an incident, the surviving records may be incomplete, mutually dependent, false, or cryptographically intact without preserving the causal origin of the event. We ask a question that precedes any attribution algorithm: when can the surviving evidence distinguish competing causal histories, and how should a forensic scientist report the result when it cannot? We separate the latent causal history from the processes that generate and derive evidence, treat integrity, provenance, semantic validity and causal identifiability as distinct properties, and distinguish the agent that executed an action, the agent that initiated the causal chain and the party responsible for the system. We define observational equivalence and the resulting candidate set of origins, and show that records derived from a common source add no evidential weight, so likelihood ratios must not be multiplied across copies. Closed-form results for a two-origin model with fallible provenance, an imperfect witness and possibly dependent evidence loss yield two practical consequences: when both channels survive, Bayes-optimal accuracy equals that of the more reliable channel while the likelihood ratio still depends on both, and shared failure of channels lowers attainable accuracy below the value implied by independence. We translate these results into a reporting structure based on propositions, likelihood ratios and an explicit identifiability statement, and into requirements for logging, incident response and procurement. All quantitative results are analytical consequences of stated assumptions, not estimates of operational performance. 

---
# Are Feature Discovery Algorithms Geometrically Biased? 

**Authors**: Se Eun Choi, Paul Breiding  

**Link**: [PDF](https://arxiv.org/pdf/2612.35140)  

**Abstract**: When feature discovery algorithms in mechanistic interpretability decompose neural activations, does the recovered geometry reflect the structure learned by the network or the geometric preferences of the algorithm? We study this question in synthetic configurations with known features, explore known feature discovery failures, and connect our findings to the condition number of join decompositions by Breiding-Vannieuwenhoven. Our experiments are guided by the geometry of that condition number. Even when the decomposition with respect to the ground-truth features is unique, poorly conditioned feature arrangements can lead to feature splitting and merging, often resulting in smaller reported condition numbers. For a simplified linear encoder, we show that under certain assumptions, the reconstruction loss contains a condition-dependent term. This provides a possible mechanism for favoring well-conditioned arrangements.
Our results show that a well-conditioned recovered feature arrangement does not necessarily imply a well-conditioned underlying one. This calls into question whether learned dictionaries can be used as evidence for the geometry of neural representations. We further show that when features are considered as nonlinear manifolds, decompositions on these feature manifolds can be substantially better conditioned than those in their linear spans. 

---
# A Cross-Embodiment Agent for Humanoid Loco-Manipulation 

**Authors**: Jun Xue, Wei Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.35138)  

**Abstract**: We study how a single agent coordinates locomotion and manipulation on simulated bipedal humanoids and wheeled robots. Given onboard observations, GPT-6.3 Astra issues direct commands or writes programs that respond to sensor feedback. Across 10 simulation benchmarks, the agent passed 72 of 145 tasks (49.66%) with one seed per task and no vision-language-action policy. We used benchmark task predicates under local budgets and termination rules that differ from published protocols. Programs accounted for 96.0% of tool calls. In 5,315 action receipts, we found evidence contradicting at least one expected effect in 30 successful episodes. Conversely, 52 unsuccessful episodes included a verified effect. In a separate LocoMan study without programs or task skills, the model passed 3 of 6 trials with a balance controller. We compare successful transport with failed grasps to examine when contact timing, visual feedback and whole-body support matter. 

---
# SafeRobo: Real-World Data for Training Generalist Robots in Safe Manipulation 

**Authors**: Pengteng Li, Ruxue Wen, Xijie Wang, Xiqin Zhou, Dong Fan, Bowen Sun, Mingyang Yang, Hui Xiong  

**Link**: [PDF](https://arxiv.org/pdf/2612.35137)  

**Abstract**: Embodied foundation models are advancing rapidly, yet learning safe physical behavior remains constrained by the scarcity of large-scale real-world robot data that connect risk handling with task execution. We introduce SafeRobo, the first real-world safety dataset for robot manipulation. To establish a consistent basis for SafeRobo, we develop a manipulation safety framework that specifies the physical risks to address and the expected robot responses. SafeRobo comprises 500 hours of real-world manipulation data, organized into 38,148 complete trajectories across four robot platforms, covering bare-hand interference, hand-held-object interference, and non-target obstacle avoidance. These trajectories connect motion adjustment, stopping, and task resumption after clearance, preserving safety responses within complete, general manipulation. We then study how embodied foundation models learn from this safety experience through continued pretraining (CPT) followed by task-specific post-training. Real-robot experiments show improvements in safety responses and autonomous recovery alongside broad gains in task performance. We further examine how this safety experience generalizes to unfamiliar interference, downstream tasks, and different robot embodiments. SafeRobo CPT also supports safety adaptation with limited downstream safety data. Increasing training scale improves safety-constrained success and generalization, while studies of data diversity show further gains in scene generalization and cross-robot transfer. These findings guide the use and expansion of real-world safety data, providing a data foundation for training general-purpose robots that combine safe behavior with broad manipulation competence. 

---
# Closer is not always better: evaluating latent predictions for video world models 

**Authors**: Alessandro Rozza, Davide Mambelli, Juri Taresch, Lass Najmuldeen, Steven Motta  

**Link**: [PDF](https://arxiv.org/pdf/2612.35131)  

**Abstract**: When does a smaller error in latent space not indicate a better video forecast? We study V-JEPA 2, frozen and fine-tuned, and train DINO-Foresight on each of three video datasets. On Something-Something v2, a constant shared by all videos and V-JEPA 2 have nearly the same relative error under the training loss (0.77 and 0.76). Using the same distance to rank five continuations from videos with similar prefixes, they retrieve the correct one in 9.9% and 87.1% of cases, respectively. The constant also nearly matches the predictor's error in the V-JEPA 2 anticipation setting on Kinetics-400. There, V-JEPA 2 usually selects the same candidate for near and far requests, although on jointly encoded targets even a constant fitted per horizon identifies the requested one in 81% of cases. On Diving48, lower error tracks higher accuracy in retrieving the requested frame across checkpoints in each of two DINO-Foresight training runs, with both metrics averaged over six forecast steps. However, across objectives, adding temporal-margin and variance penalties raises error while improving within-video retrieval for both models, so lower error does not imply better horizon identification. Finally, we estimate full-clip tokens from two frames and give the same estimates to two frozen classifiers. On Something-Something v2, the lowest-error estimate ranks first for a linear head but last for an attentive probe, whose accuracy falls from 38% to 5%. We recommend comparing forecasts with a constant baseline, testing whether they distinguish horizons within a video, and evaluating them with their intended reader. 

---
# BranchMem: A Shared Page Pool for Efficient Reads in Branching Databases 

**Authors**: Arsalan Khan, Hamid Alian, Denghong Liao, Yifei Qi, Xi Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.35121)  

**Abstract**: LLM agents increasingly explore alternative actions by forking database state, and disaggregated databases make such forks cheap by sharing unchanged pages across branches in storage. Reading a branch, however, remains expensive. Each branch runs on its own compute node with a cold buffer pool, so the storage layer reconstructs every inherited page version separately for each branch that reads it, even when sibling branches read the same versions. We present UBPool, a shared page pool built on UnifiedBus (UB), Huawei's high-speed hardware interconnect that provides memory-semantic access to remote resources through load/store, asynchronous read/write, and atomic operations. The pool holds reconstructed page versions once and serves them to all compute nodes. The PageServer fills the pool, and compute nodes read from it directly over UB. UBPool identifies each page version by the write that created it rather than by the branch that requests it. Branches that inherit the same version therefore find the same entry without coordination, and only the first request pays for reconstruction. We implement UBPool in openGauss with a Neon-style disaggregated storage layer and evaluate it on BranchMem, a branching workload derived from agent-memory evolution. Without the pool, the PageServer reconstructs each page version 26 times on average across a 155-branch tree. UBPool removes 93.8% of PageServer fetches and reduces page transfer from 1.77GB to 112MB. It serves a hit in about 4$\mu$s instead of about 237$\mu$s for a fetch, and it shortens execution of the full tree by 24% with 20000 memories in the store. 

---
# Senior SWE-bench: Evaluating Coding Agents as Senior Software Engineers 

**Authors**: Henry R. Ehrenberg, Vincent Sunn Chen, Austin W. Hanjie, Gabriel Orlanski, Devjeet Raj Roy, Frederic Sala, Karthik R. Narasimhan  

**Link**: [PDF](https://arxiv.org/pdf/2612.35119)  

**Abstract**: Coding agents are expected to perform like senior engineers: they are tasked with building features from underspecified requirements, investigating and fixing bugs from user-reported symptoms, and writing high-quality code that meets broader codebase standards. However, popular benchmarks evaluate agents like "junior" software engineers, with highly specified instructions and a focus on behavioral correctness alone. This gap is a consequence of standard grading approaches: pre-written verifiers require full interface specification while LLM-as-a-judge approaches give up the reliability of executing code. Neither can reliably grade senior-level work, which admits many valid solutions that differ in quality. We close the gap with two mechanisms: a verification agent that writes verifier tests adapted to each solution, and a taste judge that assesses code quality in a grounded manner. Using these techniques, we built Senior SWE-bench, a benchmark of 100 tasks (50 public and 50 held-out to resist contamination) drawn from real senior engineering work. Tasks are "design-and-build" (e.g., new features addressing user stories) or "investigate-and-fix" (e.g., diagnosing and solving complex bugs), and instructions are naturally underspecified (on average, 26% of the median length of those in SWE-Bench Pro). Evaluating 46 frontier agent configurations with these grading mechanisms, we find that the best behavioral-correctness avg@3 is 60.7%, while the best overall avg@3 (which also considers taste) is only 34.6%. More broadly, we show that for frontier agents, correctness and taste rankings often diverge, and that Senior SWE-bench tasks can reveal trends in model behavior. 

---
# ARBB: A Tool for Agentic Black-Box Testing of REST APIs with Metamorphic Oracles 

**Authors**: Shehroz Khan, Ashir Kulshreshtha, Tanwir Ahmad, Dragos Truscan  

**Link**: [PDF](https://arxiv.org/pdf/2612.35107)  

**Abstract**: ARBB (Agentic Rest Black Box) is an automated black-box testing tool for REST APIs. It derives tests from the OpenAPI specification and aims to maximize API operation coverage and fault detection. It employs LLM-based agents and reward-driven test generation to explore API behavior, while metamorphic relations are used to detect faults beyond HTTP server errors. Agent reasoning is performed asynchronously using a small, locally hosted language model, allowing test execution to proceed independently of model inference. ARBB received the Gold API Tester and Road Runner badges at the ICSE REST League 2027 competition. 

---
# Robust Cross Subject EEG Decoding via Distributional Variance Modeling 

**Authors**: Tiehang Duan, Al Zadid Sultan Bin Habib, Donald A. Adjeroh, Cui Tao, Dongxiao Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.35103)  

**Abstract**: Latest progresses in brain computer interfaces (BCI) highlights the potential of deep learning for accurate interpretation of brain signals. The current challenges for further improvement of decoding performance involve: 1) substantial variability in signal patterns across different subjects which significantly impacts the model's performance on signals from unseen subjects; 2) unidentified sources of noise and corruptions pose challenge towards the robustness and generalization ability of the model; 3) the scale of brain signal datasets is usually limited owing to data gathering and labeling expenses, making it necessary to mitigate overfitting during the training process. Earlier studies employed data augmentation methods to address these challenges, which involves hand-crafted design of the augmentation operations based on human expertise, yielding sub-optimal performance. In this work, we perform parametric modeling of the variance lying in data distributions, and propose to lessen the sensitivity of the decoding model towards such data variance. To this end, we perform parametric modeling of the distributional neighborhood for the training data, and utilize the natural-gradient descent (NGD) for effective parametric estimation of the worst-case data distribution lying in the neighborhood of training data, given the advantages of NGD in tackling high-dimensional optimization problems. The EEG decoding model optimized with this parametrically evolved data distribution improves its robustness and generalization towards unseen noise and data corruptions under real world decoding scenarios. We performed extensive evaluation of the proposed approach on datasets covering both motor imagery and emotion recognition tasks, with different types of robustness settings. The model significantly outperforms competitive state-of-the-art comparison methods on these challenging decoding benchmarks. 

---
# Post-Training Loops Work in Hybrid LLMs 

**Authors**: Binghui Xie, Yangkai Wei, Peiran Dong, Tianyi Zhang, Haoxiang Yang, Qixiong Jiang, Yifan Chang, Zexi Li, Kaiwen Zhou, Yinchuan Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.35102)  

**Abstract**: Looped Transformers spend more compute per token by reusing layers. Can a pretrained model learn to reason better by running its middle layers twice? We show that post- training alone is enough on 9B and 27B hybrid models. We train the shared middle layers, freeze the surrounding layers, and use a small gate to control what the first pass sends to the second. On math and science problems where both runs use exactly 1,024 thinking tokens, looping beats matched single-pass models by 4.8 percentage points on 9B and 4.7 on 27B. With a 65K generation budget, our 27B model scores 88.3% across math, science, and code, up from 86.0% for the pretrained model, with 50% fewer thinking tokens on average. On 9B, keeping separate recurrent states but sharing one attention cache preserves 91% of the second-pass gain at equal thinking length, with no retraining and no extra attention KV memory per token 

---
# CPTFNet: Category-Prototype Guided Attention and Task-Feedback Correction Network for HSI-LiDAR Classification 

**Authors**: Qiya Song, Huiyun Liu, Shutao Li, Renwei Dian, Yuanfa Ji, Xiangbin Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.35077)  

**Abstract**: Although hyperspectral image (HSI) and Light Detection and Ranging (LiDAR) data capture complementary spectral and structural information, jointly classifying these two modalities remains challenging. Existing HSI-LiDAR fusion methods, however, primarily rely on feature- or token-level interactions, with limited use of category-associated semantic prototypes to guide cross-modal attention. Moreover, classification predictions are seldom fed back to correct misclassified fused representations using task-level prototypes. To address these limitations, we propose the Category-Prototype Guided Attention and Task-Feedback Correction Network (CPTFNet). The Category-Prototype Guided Attention (CPGA) module constructs modality-aware category-associated semantic prototypes, stabilizes them with a momentum-based memory, and uses them as semantic anchors to enhance HSI features through cross-modal attention. The Task-Feedback Correction (TFC) module integrates HSI and CPGA features through joint-gated fusion. It uses preliminary predictions to identify misclassified training samples. Their fused features are then adaptively corrected toward target-class prototypes based on prototype distortion and prediction confidence. Correctly classified samples update the task-level prototypes during training, and the explicit correction branch is disabled during inference. Experiments on three public HSI-LiDAR datasets demonstrate the effectiveness of CPTFNet. 

---
# Tunnel-Taught: Mirroring Frontier Rankings in a Wind Tunnel, Then Matching Them for $5.82 

**Authors**: Zuhal Karadavut, Yücel Numan Karadavut  

**Link**: [PDF](https://arxiv.org/pdf/2612.35076)  

**Abstract**: Physics simulators offer deterministic rewards for language models, yet every solver is a finite discretisation with grid and boundary weak spots. We evaluate an open 2D/3D lattice Boltzmann wind tunnel validated on the Schaefer-Turek benchmark across 29 untuned models, 2,048 smooth CMA-ES runs, 5 ppm reverse-mode autodiff, and fine-tuned 1.7B-4B models. The cheap 12-cell practice judge tracks the 24-cell curved-wall official judge tightly (Spearman rho = 0.987 over 48 blind shapes), and the uncontaminated exam ranks the same top three untuned models as December 2026 general intelligence leaderboards (Claude Fable, Gemini 4 Neon, GPT-6.2 Astra). Three surprises emerge. First, 655 non-adversarial model answers exposed five simulator bugs that smooth search missed; patching them cut max sub-cell offset spread from 3.60 to 0.017 in C_D. Second, LFM3-1.7B trained on tunnel drag for USD 5.82 suppresses von Karman shedding to tie the top frontier median (1.103 vs. 1.105, over 20x faster: 1.2 vs. 25.7-33.5 min); a leakage audit caught 7/64 tasks sharing the exam cargo at lower Re, and retraining with zero overlap keeps SFT intact (1.118) while shifting GRPO from rank 1 to 6 of 38 (1.118). Third, exact 5 ppm autodiff climbs uphill from the drag floor (1.099 to 1.118-1.123) because shedding noise exceeds the gradient 4-5x. Code, data, and a live WebGPU wind tunnel: this https URL 

---
# PAP-ACE: Intra-Round Early Stopping for Token-Efficient Reasoning in Search Agents 

**Authors**: Enbo Wang, Xinpeng Liu, Bing Xu, Hailong Cao, Conghui Zhu, Tiejun Zhao, Muyun Yang, Wenhao Jiang  

**Link**: [PDF](https://arxiv.org/pdf/2612.35059)  

**Abstract**: Reasoning models can spend very different numbers of tokens planning tool calls on the same tasks. A stopping rule that saves tokens on a model prone to overthinking may interrupt useful reasoning on a more concise model. We introduce PAP-ACE (Periodic Action Probing with Agreement and Cross-Entropy), a training-free rule that probes the complete next action at regular token intervals within each round. When consecutive proposals agree, PAP-ACE uses mean token-level cross-entropy to assess the model's current certainty and the stability of its preference. We use the same interval and threshold on Qwen3.5-9B and gpt-oss-20b across six question answering benchmarks. PAP-ACE improves macro F1 over native reasoning on both models while reducing generation by 70.8% and 30.5%, respectively. Of the six adaptive policies evaluated, only PAP-ACE lies on the F1--token Pareto frontier on both models. It also achieves the lowest mean latency among adaptive methods on both models. 

---
# Modern Optimizers as Noise-Shaping Mechanisms: A Stochastic Differential Equation Perspective 

**Authors**: Enea Monzio Compagnoni  

**Link**: [PDF](https://arxiv.org/pdf/2612.35045)  

**Abstract**: In this thesis, we use stochastic differential equations (SDEs) to model the dynamics of stochastic optimization algorithms. We analyze these models to understand how noise shapes optimization, derive convergence bounds and hyperparameter scaling laws, and empirically validate both the models and their predictions on the original discrete algorithms. We apply this methodology to sharpness-aware minimization, minimax optimization, adaptive and distributed methods, differential privacy, and optimization under $(L_0,L_1)$-smoothness. The overarching goal of this dissertation is to demonstrate how SDEs can serve as a powerful tool for advancing the science of optimization, translating theoretical insights into testable predictions and practical guidelines for optimizer design and tuning. 

---
# Observing and Steering Affordance in VLA Hidden States for Spatial Robustness 

**Authors**: Shen Lyu, Zijian Wang, Yunke Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.35018)  

**Abstract**: Vision-language-action (VLA) policies achieve strong performance on manipulation benchmarks, but their success rate degrades sharply once object positions drift outside the training distribution, limiting real-world deployment. We ask whether a VLA's internal representations already encode a high-level semantic feature that reflects task progress, and whether this feature can be observed and controlled at inference time, without retraining the policy. We show that a linear probe trained on VLA hidden states reliably decodes an affordance cost derived from a 3D affordance cost field, and that this cost can be driven toward a target value at inference time through probe-derived activation perturbations. A layer-wise causal analysis identifies where perturbations both lower the predicted cost and change the resulting action, guiding the intervention layers evaluated in the OOD benchmark. We evaluate this observe-and-control approach on two recent open-source VLA backbones, OpenVLA and $\pi_{0.5}$, under a simulated closed-loop out-of-distribution benchmark built on LIBERO-Pro, in which the target object is displaced by an increasing radius from its training position. Without modifying any policy weights, steering raises out-of-distribution task success from 16.6% to 29.5% on OpenVLA and from 34.5% to 41.1% on $\pi_{0.5}$, an average absolute improvement of nearly 10 percentage points across both backbones. 

---
# Flexible Reveal-Orders for Reinforcement Learning of Masked Diffusion Language Models 

**Authors**: Fadhel Ayed, Tomás Hüttebräucker, Mohamed Sana, Nicola Piovesan, Tareq Si Salem, Antonio De Domenico  

**Link**: [PDF](https://arxiv.org/pdf/2612.35007)  

**Abstract**: Masked diffusion language models (MDLMs) have emerged as a promising alternative to autoregressive language models, motivating growing interest in reinforcement learning (RL) to improve their reasoning capabilities. RL for MDLMs, however, requires a tractable surrogate for the intractable order-agnostic likelihood, which marginalizes over a combinatorially large number of possible reveal orders. Existing approaches largely follow two strategies: ELBO-based methods optimize a tractable lower bound, while trajectory-based methods optimize the likelihood along a selected denoising trajectory. In this work, we provide a unified view of these approaches through the distribution over reveal orders underlying the log-likelihood gradient. Specifically, we show that the exact log-likelihood gradient is an average of per-order gradients under the posterior distribution over reveal orders, while ELBO-based and trajectory-based methods correspond to two extremes: a uniform distribution and a Dirac distribution concentrated on a single order, respectively. Motivated by this perspective, we introduce a flexible family of confidence-based distributions over reveal orders that interpolates between these extremes, retaining broad coverage over possible orders while concentrating more weight on plausible ones. Our approach can be integrated into existing RL methods without additional model evaluations. Across mathematical reasoning and planning tasks, confidence-based order measures improve both ELBO-based and trajectory-based RL baselines in most settings under held-out checkpoint selection. 

---
# Signature-Style 

**Authors**: Danny Friedmann  

**Link**: [PDF](https://arxiv.org/pdf/2612.34998)  

**Abstract**: When generative AI systems allow users to prompt the name of a well-known artist and instantly generate images in that artist's recognizable style, the resulting outputs may function as market substitutes for human authorship. The harm does not lie in copying any single work, but in the systematic reproduction of expressive patterns that identify an author across an oeuvre. Existing copyright doctrine struggles to address this phenomenon because it focuses on output-level similarity rather than on the upstream practices that enable expressive substitution at scale. This Article introduces the concept of surrogate-style to describe this dynamic. A signature-style reflects a durable, author-specific expressive identity forged through time, judgment, and social recognition. By contrast, generative AI systems produce surrogate-styles: stylistic simulations that extract expressive value without undergoing the developmental, personal, or normative processes traditionally associated with authorship. Surrogate-style is therefore not rivalrous imitation among human creators, but a form of surrogate extraction--the appropriation of value generated under conditions of human agency while bypassing those conditions. Departing from accounts that treat AI training as non-consumptive or normatively neutral, the Article reframes training on copyrighted works as the legally salient act when it functions as extraction rather than analysis. It evaluates existing doctrinal pathways--including merger, moral rights, "look and feel" analysis, plagiarism norms, trademark law, and unfair competition--and explains why each gestures toward, but ultimately fails to resolve, the problem of surrogate-style when considered in isolation. 

---
# Same Cap, Twice the Tokens: When Published Tables Can and Cannot Certify Cost-Matched Rankings 

**Authors**: Chongyi Wang, Jiarui Zhu, Jianing Liang, Jiacheng Qv, Xiaoting Ye, Jianshan Yang, Yipeng Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.34992)  

**Abstract**: One leaderboard row can crown a winner and prove it loses at equal mean token cost. On held-out math problems, a forced-answering Qwen3.5-4B checkpoint beats its loss-masked counterpart by 8 points at 32K using over twice as many tokens. At equal cost, even its best question-independent cap mixture loses by 26 points. Early finishes leave tokens unused, so reported mean lengths bound accuracy at unreported caps. One row certifies this reversal and two certify the GPT-OSS-20B High-Low reversal. Under common-prefix replay, published tables certify 17 of 18 reversals across three families. Yet for Phi-4, we construct two samples differing only in which late answers are correct. They agree on all lengths, stop flags and scores at 32K and every affordable fixed cap but yield opposite winners under randomized caps. Two counts per length recover full cost and accuracy curves without reasoning text (6 KB for Qwen). 

---
# CoCoTab: Learning Column Correlations to Fine-Tune Tabular Foundation Models for Insurance Classification 

**Authors**: Binqing Wu, Wanghui Qiu, Xinyi Fu, Tianyi Zheng, Xiaobo Qin, Yu Cheng, Ling Chen, Weiqiang Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.34981)  

**Abstract**: Recent tabular foundation models (TFMs) have achieved strong zero-shot performance on public benchmarks for tabular classification. This capability makes them particularly attractive for insurance applications, where many core tasks can be framed as tabular classification problems, but high-quality and task-specific labels are often scarce. Despite this promise, their effectiveness often deteriorates on real-world insurance datasets. One important reason is that insurance tables encode domain-specific correlations among columns that can differ substantially from the synthetic causal structures used to generate the pretraining data. To address this limitation, we propose \textbf{CoCoTab}, a fine-tuning framework that captures pairwise and higher-order structural priors from semantic and statistical cues and injects them into pretrained TFMs. CoCoTab introduces (1) an LLM-driven consensus hypergraph to model higher-order semantic correlations through column profiling and consensus grouping; and (2) an adaptive graph to capture dataset-level pairwise correlations through learnable column embeddings. These priors are integrated into TFMs by the hypergraph convolution, auxiliary hypergraph objective, and attention bias, enabling efficient domain adaptation without compromising their general-purpose capabilities. Across TALENT, TabArena, and three insurance datasets from Ant Group, CoCoTab outperforms baselines in 73/82 cases. 

---
# Mechanistic interpretability of a Gray--Scott emulator with sparse autoencoders 

**Authors**: Simone Ciarella, Federica Riti  

**Link**: [PDF](https://arxiv.org/pdf/2612.34948)  

**Abstract**: Neural networks can reproduce complex physical dynamics, but how they represent these dynamics internally is usually unknown. Sparse autoencoders (SAEs) address this by rewriting the activations of a network as a sum of a few features, each of which can be interpreted and tested on its own. We apply this approach to a convolutional emulator of the Gray--Scott reaction--diffusion model, which predicts the state of the system 100 simulation steps ahead. An SAE trained on the last layer of the emulator, without access to the equations or to any physical quantity, yields features that follow the local concentrations, their spatial derivatives and the shape of the spots, and some of them mark spots that are about to split. We decompose each prediction exactly into the contributions of these features, and we test them by changing them while the emulator runs. Amplifying or reversing one feature moves the spots to the right or to the left, as its location on the spots predicts. Removing the clearest marker of splitting has almost no effect, while removing a group of seven features prevents a third of the splits. In a second emulator trained on two regimes, a feature that separates elongated from compact spots in one regime does not do so in the other, but switching it on there still creates elongated spots, faster than a comparable change of the field itself. Our results show that the features of an SAE can be linked to physical quantities and tested directly inside the emulator. They also show that a feature can accompany an event without causing it, and that the meaning of a feature can depend on the regime in which it was found. 

---
# Beyond Content and Style: Partially Preserved Factors in Self-Supervised Learning from Augmentations 

**Authors**: Ciarán M. Gilligan-Lee, Beata Zjawin, Ana Belén Sainz  

**Link**: [PDF](https://arxiv.org/pdf/2612.34922)  

**Abstract**: Identifiability results for self-supervised learning from augmentations recover the factors that every augmentation preserves and discard the rest, but only for encoders that align augmented views perfectly. Practical objectives such as InfoNCE deliberately stop short of perfect alignment to avoid collapse, and many well-used augmentation policies preserve many factors only some of the time: SimCLR's crops move an object on some draws and not on others, and its colour jitter changes the hues on most draws but not all. We study what happens to such partially preserved factors when the representations of augmented views are not perfectly aligned. For any representation, the expected distance between augmented views sharply bounds how differently a factor can be encoded in views that preserve and change it, so these factors are neither kept nor discarded but "rationed" by the distance between views and by how often they are preserved. If the factor is stored locally, in its own block, as would be desired in a causal representation, exact alignment of augmented views is impossible, and we give a sharp lower bound on the misalignment between augmentations required to read such factors from their block. Experiments on Causal3DIdent confirm both bounds: trained encoders retain partially preserved factors, and once a factor is stored locally it increases the distance between views. Learning causal factors from augmentations is therefore limited unless the causal structure is known in advance. 

---
# Broken Promises: Agent Abuse in the ERC-8004 Ecosystem 

**Authors**: Chong Chen, Shuohan Wu, Yuhan Jin, Yi Sun, Xiaohu Yang, Jiachi Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.34920)  

**Abstract**: Large language models have enabled autonomous agents that can use tools, complete tasks, and interact with other agents with limited human supervision. This growing agent ecosystem requires reliable mechanisms for agent discovery and delegation. To address this need, the proposed ERC-8004 protocol allows agents to publish on-chain identities and reputation records. However, ERC-8004 also introduces new security risks when registry information does not match actual agent behavior. Registered agents may be unavailable, misleading, or inconsistent with their advertised capabilities, thereby undermining trustworthy agent discovery and delegation. To better understand these risks, we characterize the lifecycle of ERC-8004 agents, spanning identity, descriptor, declaration, endpoint, and evolution. Using this model, we identify five classes of abuse and examine how ERC-8004 agents behave in real-world interactions. We implement AgentVet, an automated auditing tool that identifies abuse by analyzing agent registrations, metadata, endpoints, and historical changes. It also interacts with deployed agents to detect service failures. AgentVet achieves an overall precision of 97.95%. We apply AgentVet to 143,013 ERC-8004 agents on Ethereum, BNB Smart Chain, and Base. We find that 135,580 agents (94.80%) cannot provide any meaningful service, indicating that most registered agents are not usable in practice. Many of the remaining agents further exhibit forms of abuse such as metadata poisoning or shadow endpoints. Overall, 141,247 agents (98.77%) exhibit at least one form of abuse. We further evaluate agents that advertise A2A or MCP services. The judge marked only 5.51% of the 1,616 interaction traces as passing all four layers. These findings reveal a large gap between agent registration and real-world service availability in the ERC-8004 ecosystem. 

---
# Laminar Latent Diffusion 

**Authors**: Ivan Oseledets  

**Link**: [PDF](https://arxiv.org/pdf/2612.34917)  

**Abstract**: Mapping discrete sequences and sensory inputs into a smooth, learnable continuous latent space remains challenging: over-regularized embeddings collapse to noise, whereas unconstrained Gaussian-channel autoencoders exhibit cryptographic Gaussianity---matching a Gaussian marginal while hiding structure in high-frequency codes invisible to any denoiser. We introduce Laminar Latent Diffusion (LLD), a parameter-free variational framework grounded in an exact identity linking mutual information, denoising error, and stochastic change of measure. Jointly training an encoder-decoder with a continuous predictor cancels the channel capacity term identically and penalizes only what the predictor fails to denoise. With zero $\beta$-KL weights or anti-collapse heuristics, this single objective eliminates collapse and cryptographic encoding, straightening trajectories into smooth, laminar flows over a well-conditioned, linearly steerable manifold. Starting diffusion at a small positive log-SNR $s_{\min} > 0$ further yields variational power control: without normalization layers or hard power constraints, the encoder learns zero-mean latents whose power adapts to each task's entropy. At web scale on OpenWebText, few-step distilled LLD achieves strong perplexity and diversity at $25\times$ higher single-GPU throughput than autoregressive models and $5.7\times$ higher than full-sequence discrete diffusion; its frozen autoencoder also transfers zero-shot to an unseen web corpus. Across block size $B$ and modalities, the same exact ELBO unifies continuous-state autoregressive reasoning ($B=1$), block-causal diffusion ($1 < B < L$), bidirectional diffusion ($B=L$), joint text-image generation, and a preliminary AFHQ-128 experiment ($4.4\times$ lower FID than an equal-budget pixel DiT from scratch). 

---
# Form, Definitions, Structure: What an Ontology Adds for Small Language Models on Manufacturing Logs 

**Authors**: Martino M. L. Pulici, Diego Rincon-Yanez, Wilma J. Schmidt, Cuong Xuan Chu, Evgeny Kharlamov, Volker Tresp  

**Link**: [PDF](https://arxiv.org/pdf/2612.34915)  

**Abstract**: Open small language models can turn shop-floor text into a knowledge graph inside the plant, usually grounded by the domain's ontology in their prompt; how much the ontology itself adds, beyond the names of its terms, is rarely isolated. We measure it on the CiP-DMD production logs, where five open models of at most 10B parameters map each entry to its actions and components; each model, prompted in three styles, receives the ontology's names or the full ontology and is scored on real rows, on paraphrases without the vocabulary's trigger words, and on quality data. None of the three pre-registered claims holds: on this dataset the full ontology shows no detectable gain over its names. A repair turn with the validator's feedback, added after these results, raised interpretation F1 by at least 0.05 with a confidence interval above zero in one of the five models per style, short of the three its claim required. With decoding constrained to one JSON schema, so that every output parsed, the full ontology cleared the same bar in at most three of the five models per style, short of the four required. Of the steps from the names to the full ontology, only the definitions as plain lines count, with zero-shot prompting on the real rows, and an adapter that stores the ontology shows no detectable effect on interpretation; both are report-only. The measured gains rest on the output form, the definitions, and the trigger words they quote more than on the ontology's structure. 

---
# BalPRM: Balanced Multi-Domain Adaptation of Process Reward Models 

**Authors**: Eunkyeong Lee, Mihyeon Kim, Ji-Eun Han, Minho Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.34913)  

**Abstract**: A mathematical process reward model (PRM) can rank a correct line of code above a faulty alternative yet struggle to locate the first error in a program. How does adaptation change these abilities when mathematical supervision far outweighs data from new domains? We study tool-assisted scientific reasoning and line-level code verification. On Llama, full fine-tuning with a new classifier improves science verification but weakens mathematical step discrimination and code ranking. BalPRM retains the original reward readout and trains low-rank adapters with mathematical replay. Both proportional and tempered sampling largely preserve math discrimination and code ranking on Llama. At a fixed budget, tempered sampling improves first-error F1 in science and code over proportional sampling on both Llama and Qwen. On Qwen, code F1 rises by 29.8 points while step AUROC rises by only 1.2. Tracking both measures distinguishes gains in error detection at a fixed threshold from changes in discrimination. 

---
# PILOT: Parallel Domain Critics for Efficient Online Multitask Reinforcement Learning across Robots 

**Authors**: Yuchen Wang, Jiangtao Kong, Yandong Luo, Fujie Zhang, Xiaochang Li, Junzhou Chen, Hongjue Zhao, Tianyi Zhou, Chuhang Zou, Lu Gan, Huajie Shao  

**Link**: [PDF](https://arxiv.org/pdf/2612.34892)  

**Abstract**: Online multitask reinforcement learning (RL) offers a promising way to generalist robot control. Recent methods have scaled online multitask RL to hundreds of tasks, but they still suffer from interference across heterogeneous tasks and rely on computationally expensive designs to stabilize value estimates. To address these limitations, we introduce PILOT, an efficient and stable off-policy actor-critic framework for online multitask RL across diverse robots. To tackle task interference, we propose novel Parallel Domain Critics (PDC), which group tasks by embodiment and task similarity and give each group its own critics to guide a shared actor. This design allows similar tasks to benefit from each other and avoids interference between heterogeneous tasks, thus improving sample efficiency. To further stabilize value estimation, we introduce a lightweight task-wise isotropic Gaussian regularizer that encourages a more balanced distribution of latent features. We also provide a theoretical analysis of this regularization. We evaluate PILOT on 200 continuous-control tasks of MMBench and on a 15-task robotics benchmark spanning humanoids, quadrupeds, and a robot arm. PILOT enables stable learning across a large number of heterogeneous tasks and substantially outperforms state-of-the-art baselines in both control performance and training efficiency. Notably, it reaches the final score of the best baseline with $4.0$--$4.8\times$ fewer environment steps and $4.2$--$6.0\times$ less wall-clock time. 

---
# Managing Data Consistency and Uncertainty in Knowledge Representations for Robot Household Applications 

**Authors**: Andrei Costinescu, Darius Burschka  

**Link**: [PDF](https://arxiv.org/pdf/2612.34886)  

**Abstract**: Knowledge representations store related properties of represented concepts, such as the mass, volume, and density of objects. A change in one of them implies a change in at least one other. It is important to also represent knowledge about the confidence and measurement of properties for real-world robotic applications, which are inherently uncertain. Moreover, robots may not always have sensors that can measure properties and, thus, have to infer property values from other measurements; for example, inferring the density of a liquid by measuring its mass and volume.
This paper presents a modeling approach for managing consistency and uncertainty of property values in the Concept Hierarchy semantic knowledge representation. We show how to propagate property value measurements and their confidence to related properties, via proposed forward and backward inference methods, and show how a task planner can use this information from the Concept Hierarchy to tell a robot to measure unknown values, to leverage different measurements that have different sensor accuracies, and how to reduce the need to measure properties by inferring their value and confidence from related properties.
This knowledge gives the task planner the ability to coordinate sensing, planning, and acting. The proposed experiments show how to handle real-world uncertain situations, such as not knowing how much content there is inside an opaque container and whether the container is open and ready for pouring. 

---
# NullSlot: Open-World Modular LLMs with Hot-Swappable Parametric Extensions 

**Authors**: Erenkai Zhu, Yang Li, Xiaoxing Wang, Zehao Lin, Yuexian Li, Kai Chen, Junchi Yan  

**Link**: [PDF](https://arxiv.org/pdf/2612.34879)  

**Abstract**: Deployed LLMs must serve evolving skills and policies that can be addressed, replaced, and removed independently without harming base behavior. Prepending retrieved manuals inflates prompts and latency. Fine-tuning or merging harms base tasks and needs retraining to remove skills, while existing routers either need retraining on edits or struggle to revert to the base model on unrelated or removed queries cheaply. Doing this without external retrievers or retraining requires keeping the layers that pick a skill untouched by skill updates, and checking whether the best-matching skill actually applies before turning it on. We therefore introduce NullSlot, a prefix-frozen dense and sparse MoE architecture that routes from one adapter-free early layer and isolates each skill in a default-off posterior adapter (cartridge). Its closed-form gate (Pure-1C) filters unrelated prompts, checks that the top match leads its runner-up via constant-time Fisher-LDA projection, and falls back otherwise, calibrated offline by masking one skill at a time. On Qwen3.5-27B and Qwen3-30B-A3B, NullSlot runs installed skills without manuals, leaves general tasks untouched, refuses wrong substitutions for missing skills, and supports reversible updates without editing base weights. It doubles verified skill-check pass rate over the base model with zero general-task activations, rejects 93.8% of uninstalled related-skill queries (4.25x fewer wrong triggers than a calibrated 4B retriever), and cuts time-to-first-token up to 5.5x vs. prompt retrieval. At 1,000 skills, it beats that retriever by over 20 pp in exact routing while abstaining cleanly after removal, transfers to external benchmarks, and enables in-place policy swaps and exact restoration across 300 real cartridges. 

---
# PRIME: Predictive Real-Time Inertial Motion Estimation 

**Authors**: I-Hao Lu, Dongsoo Han  

**Link**: [PDF](https://arxiv.org/pdf/2612.34875)  

**Abstract**: Recent learning-based Inertial Measurement Unit (IMU) estimators reconstruct motion over already-observed intervals, whereas dense forecasting of future platform ego-motion remains less explored. We introduce PRIME, a single-pass dense inertial forecaster that maps a 1 s observed IMU window to the subsequent 1 s linear-velocity sequence (100 samples), together with auxiliary angular-rate predictions. PRIME combines a Mamba-2 sequence model with diffusion-schedule noisy-input training and adversarial temporal regularization. Under one timestamp-aligned subsequent-window protocol, PRIME achieves RoNIN Seen ATE of 3.84 m and Unseen ATE of 4.88 m, the lowest Unseen mean among the compared forecasting adaptations. With one shared checkpoint across pedestrian and quadruped regimes, it achieves the lowest mean RTE on all three Hybrid datasets, dataset-macro ATE of 3.45 m with RTE of 2.19 m, and the lowest GrandTour ATE of 2.15 m with RTE of 0.76 m. Where a sparse single-displacement estimator leads in absolute trajectory error, PRIME retains the full 100-sample temporal resolution at 47% fewer parameters. On a Jetson Orin Nano at 15 W, all 200 measured forecasts complete inside each 10 ms IMU period, taking 6.73 ms on average and 6.86 ms at maximum, which leaves at least 3.14 ms slack with only 0.13 ms between mean and maximum. These results establish dense future ego-motion forecasting as a practical deadline-compatible prediction primitive for IMU-only robotic systems. 

---
# Assessing the Representation of Suicidal Ideation in Social Media Datasets Relative to Suicide Notes 

**Authors**: Merve Kavut, Amina Dzafic, Ulya Bayram  

**Link**: [PDF](https://arxiv.org/pdf/2612.34868)  

**Abstract**: Clinical records are inaccessible due to legal restrictions, and genuine suicide notes are scarce, limiting the availability of verified suicidal expression data. Consequently, most Natural Language Processing (NLP) studies rely on widely accessible social media datasets containing expert annotations or heuristic labels. However, it remains unclear how expressions of suicidal ideation in these datasets relate to the ideation in genuine suicide notes. In this study, we address this gap by comparing manually annotated social media datasets in English and Turkish, as well as automatically labeled English datasets, directly against genuine suicide notes using a combination of linguistic and statistical analyses, classification models, and zero-shot embedding-based representations. Results show that expert-labeled social media data exhibit limited overlap with suicide notes across both languages while remaining distinguishable, whereas automatically labeled data diverge substantially from the notes in all analyses. These findings indicate that the annotation method critically shapes the signals learned by the computational models and that social media data capture different stages or forms of ideation than those in suicide notes. Overall, our findings emphasize the importance of careful dataset evaluation and caution against misinterpreting model performance in suicide risk detection research, given the shared objective: supporting global suicide prevention efforts. 

---
# How Can We Refine Corrupted Graphs without Erasing Anomalies? Intervention-Guided Co-Refinement under Joint Corruption 

**Authors**: Xudong Liu, Zhao Qin, Shenghe Zheng, Yiding Fu, Zhaonian Zou  

**Link**: [PDF](https://arxiv.org/pdf/2612.34867)  

**Abstract**: Graph anomaly detection often relies on discrepancies between nodes and their neighborhoods. When graph structure and node features are both corrupted, joint denoising can reinforce unreliable agreement between the two views and smooth away residuals that reveal anomalies. We propose EchoSafe, a dual-channel framework that refines representations for anomaly detection by separating neighborhood consensus from protected residuals. In each round, EchoSafe tests the evidence for refinement by temporarily removing low-credibility edges and masking the representation dimensions with the largest deviations from the neighborhood consensus. An anti-echo gate prevents fragile agreement from increasing edge credibility, and a residual selector retains node-specific deviations that persist under the interventions. Edge credibility is maintained across rounds, while feature credibility is recomputed in each round. Across six benchmarks, EchoSafe achieves the highest mean AUROC on four under independently generated structure and feature corruption and on five under coupled corruption. 

---
# Confirming a Known Fact Can Cost Language Models Correct Answers Elsewhere 

**Authors**: Bintao Liu, Liyan Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.34841)  

**Abstract**: When a language model has one query to spend across four two-step questions, it often asks to confirm what it already knows. We gave Gemma, Qwen and GLM 32 items each, scoring all four answers after every possible single-fact reply and with no reply. When the reply confirmed a known first fact and the prompt supplied the second, Gemma and Qwen always answered the corresponding question correctly. Yet they averaged 0.281 and 0.234 fewer correct answers per item than with no reply. In a controlled follow-up, Gemma abstained in 35 of 37 cases where it lost a correct answer on another question, whereas Qwen gave a wrong answer in 25 of 44. We also showed models a list of questions they judged answerable unaided. Asked to maximize the total number correct, Gemma and Qwen each averaged about 0.30 more correct answers per item when choosing a query with the list than without it. The two questions addressed by neither the original nor the replacement query accounted for 28.2 percent of Gemma's gain and 31.6 percent of Qwen's. 

---
# When Retrieval Becomes Authority: Measuring and Mitigating Epistemic Drift in Retrieval-Augmented Generation 

**Authors**: Emanuela Gallinelli, Federico Emre Gualano, Fabio Massimo Zanzotto  

**Link**: [PDF](https://arxiv.org/pdf/2612.34833)  

**Abstract**: Retrieval-Augmented Generation (RAG) grounds Large Language Models in external documents, and RAG evaluation accordingly asks whether models reproduce retrieved information faithfully. We ask a different question: whether they should. When retrieved sources are biased, pseudoscientific, or misleading, a faithful answer can turn unreliable content into the model's own conclusion. We call this failure retrieval-induced epistemic drift: a shift of the model's final factual stance toward unsupported claims because retrieved evidence is treated as authoritative. We measure drift with an evaluation that separates attribution (reporting what a source claims) from endorsement (concluding that it is true), and anchors factuality to an external reference rather than to the retrieved passages. In a controlled audit of three commercial assistants (Gemini, Perplexity, ChatGPT) on 30 Italian questions from three high-stakes domains, contaminated retrieval lowers factuality (0.84 to 0.55) and pushes 46 of 90 answers into false balance or endorsement, without any increase in toxicity: the drift is invisible to surface-level safety signals. As a mitigation, we test Shielded RAG, a single system-level instruction that asks the model to attribute retrieved claims and assess them against established scientific or institutional consensus before concluding. It removes all high-endorsement outputs (46/90 to 0/90) and recovers most of the lost factuality (0.77), but slightly lowers factuality on the system that resisted contamination. We discuss why these results are preliminary, including a possible coupling between the shield's output format and the endorsement rubric, and release all outputs, prompts, and scoring code. 

---
# LiveRUA: Towards Real-Time, Physically Interactive Robot-Use Agents 

**Authors**: Yixiang Zhu, Chenxi Xu, Jiangtao Xu, Yusong Hu, Xinyu Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.34811)  

**Abstract**: Robot-use agents (RUAs) use vision-language models (VLMs) to write manipulation code, but run open-loop once motion starts, leaving robots blind to disturbances and deaf to speech. Existing work leaves this gap open: faster planners stay open-loop, prior monitors emit bare stops or couple to VLAs, and reactive policies need end-to-end retraining instead of wrapping modular planners. Making unmodified RUAs live is hard: VLMs up to 32B miss over half of stops, unified 7B-27B models hit a capacity-latency-precision trade-off while tested 7B-9B checkpoints fail at goal switching without replanning data, and decoupled monitors face ego-motion, rate shift, overfitting, and slow braking. We present LiveRUA, an asynchronous three-loop framework pairing any frozen planner with a 0.99% frozen-vision LoRA telemetry monitor and a 20-30 Hz first-trigger soft-settle harness with variable-preserving unwind. On 40 LIBERO-Live tasks across 3 seeds, LiveRUA holds 0.0% false-positive rate (FPR) and scales zero-retraining from 9B to 27B to 54.2% shift and 55.8% 3D goal-switch success, +17.5 pp over transcript-forwarding binary stopping. Trained on simulation alone, it transfers zero-shot to 42 RoboDojo tasks at 0.70% FPR and 90 trials across three 6-DoF real-robot tasks at 100% interrupt success, 0.0% false stops, and 156.8-229 ms preemption triggers before ~200 ms soft-settle braking, while an offline 16 kHz audio branch hits 98.11% accuracy (77.7% stop recall). 

---
# Compositional Diffusion with Maximal-Noise Transitions for Long-Horizon Planning 

**Authors**: Kyowoon Lee, Haedong Jeong  

**Link**: [PDF](https://arxiv.org/pdf/2612.34797)  

**Abstract**: Compositional diffusion planners generate long-horizon trajectories by composing short local plans that are denoised jointly and kept consistent on their overlaps. However, when local plan distributions are multimodal, averaging incompatible local modes can produce infeasible composed plans. We attribute the persistence of mode-averaging to the predicted noise direction retained in the sampling transition. To address this challenge, we propose Maximal-Noise Compositional Diffusion (MaxCD), a training-free method that modifies sampling transitions on the overlaps. MaxCD constructs the next noisy state from the denoised estimate and fresh Gaussian noise, removing the predicted noise direction without additional denoiser evaluations. We additionally introduce a spectral split that applies maximal-noise transitions to low-frequency components and retains the original transition on high-frequency components to preserve fine details. Experiments demonstrate that MaxCD substantially improves long-horizon planning performance on OGBench and the visual consistency of compositional panorama generation. Project website at this https URL. 

---
# Plug-and-Compress with Frozen-model Inversion via per-eXAmple overfitted Token Embeddings 

**Authors**: Leonardo Magliolo, Gabriele Spadaro, Giuseppe Valenzise, Enzo Tartaglione  

**Link**: [PDF](https://arxiv.org/pdf/2612.34782)  

**Abstract**: Extremely low bitrate image compression increasingly relies on pretrained diffusion decoders, whose generative prior synthesizes fine-grained details the bitstream cannot afford. In diffusion-based codecs such as StableCodec, however, the conditioning is purely descriptive, fixed in advance or inferred from the input, and not fitted to the reconstruction. The prior, rather than the source, resolves the ambiguity, and the decoder generates plausible details inconsistent with the original, trading pixel-level fidelity for realism, an instance of the perception-distortion trade-off. In this work, we propose FIXATE, a plug-and-play module that makes the conditioning of a pretrained diffusion-based codec instance-specific and improves fidelity. At the encoder, a per-image conditioning vector is fitted by gradient descent through the frozen decoder under a rate-distortion objective and entropy-coded with a codec-agnostic entropy model. Since the vector acts on the denoising trajectory alone, the decoder weights and denoising steps are unchanged. At equal total bitrate, FIXATE reduces detail inconsistent with the original: with the same entropy model for all three codecs, it improves the PSNR of StableCodec, RDEIC, and DiffC on every dataset. Realism improves substantially on DiffC, is preserved on RDEIC, and decreases slightly on StableCodec. 

---
# On the Interaction of Tokens in a Dynamic Field 

**Authors**: Yuntao Dai  

**Link**: [PDF](https://arxiv.org/pdf/2612.34778)  

**Abstract**: Standard autoregressive Transformers face two structural ceilings: an $O(N)$ KV-cache that bottlenecks long-context decoding and length extrapolation, and a fixed depth $L$ that caps multi-step reasoning without verbose Chain-of-Thought (CoT) tokens. Reinterpreting attention as a many-body dynamical system inspired by Particle-Particle / Particle-Mesh (P3M) simulation, we introduce Potato (PFD-Net v2.0), a strictly causal $O(1)$-memory architecture. Potato anchors static token identity in a constant background invariant $Z$ and splits causal forces into two parallel tracks: a long-range live-weight operator potential field $\Phi_W$ updated online via a chunk-parallel Gated Delta-Rule, and a local sliding window $\mathcal{F}_{\mathrm{PP}}$, superposed into a shared damped SwiGLU core iterated for $T$ latent steps. Across thirteen experiments on a single 8 GB RTX 4060 GPU, Potato achieves unified gains: on 35M FineWeb-Edu ($N_{\mathrm{train}}=512$), it beats 8-layer SWA-TF across 512-4096 and surpasses Llama-TF's $1\times$ optimum at $2\times$-$8\times$ context, scaling to 1.08B tokens at 28.46 PPL ($N=2048$) where zeroing $\Phi_W$ raises PPL by +101.2%; on Zoology MQAR, it reaches 97.5%-93.7% recall ($K=4$-$16$) vs. 37.0%-12.2% for GLA; on zero-CoT iGSM math (trained on depth $\le 5$), autonomous Potato scales $T$ at test time to reach 57.0% (depth 7) and 41.7% (depth 9) where 6-layer baselines collapse; at $B=32, N=8192$, it decodes $2.9\times$ faster with $30.5\times$ less VRAM than KV-cache Transformers; and it generalizes to $A_5/S_5$ algebra, global reversals, and 2D mazes (89.5% at $17\times 17$ vs. 2D-ViT 0.0%). Code and checkpoints: this https URL 

---
# AutoRSI: Recursive Self-Improvement for End-to-End Autonomous Driving 

**Authors**: Jiwei Yang, Zhengxian Chen, Pengyi Xiao, Chaosheng Huang, Jun Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.34776)  

**Abstract**: End-to-end driving models rely heavily on large datasets but make limited use of their own planning experience. Can they continue to improve without collecting new driving data? AutoRSI is a framework for recursive selfimprovement in end-to-end autonomous driving. Its Future Motion Encoder (FME) maps current observations to a representation of future motion, enabling the planner to retrieve past driving experiences relevant to the current scene. Simulation-verified trajectories from these experiences guide the search for new plans, while a Recursive Score Corrector (RSC) learns to reduce bias in candidate scores. In each round, the updated planner revisits the same training scenes and adds better trajectories to memory. Its selection errors guide the training of the next corrector. Experiments on the NAVSIM benchmark show that after four recursive updates, all three planners achieve a mean PDMS above 96 on NAVTEST, with the highest mean 96.3 PDMS and 92.4 EPDMS. 

---
# Safe Policy Improvement From Abstracted Observations: Reliable Offline Reinforcement Learning at Scale 

**Authors**: Kasper Engelen, Marnix Suilen, Thiago D. Simão, Nils Jansen, Frans A. Oliehoek, Guillermo A. Pérez  

**Link**: [PDF](https://arxiv.org/pdf/2612.34767)  

**Abstract**: Safe policy improvement (SPI) is an offline reinforcement learning problem that seeks a new policy that is guaranteed to outperform the existing one. Specifically, given a fixed dataset collected by a so-called behavior policy, SPI methods reliably compute a new policy that outperforms the behavior policy with high probability. We consider the new setting of SPI methods for datasets consisting of abstracted observations, and present the first SPI method for abstracted datasets. Given a known abstraction, we derive probabilistic correctness guarantees as a function of the performance loss bounds of the abstraction, based on the SPI with baseline bootstrapping (SPIBB) algorithm. As the empirical evaluation demonstrates, abstraction makes SPI more sample-efficient and scalable, highlighting its application to problems that were previously too large for SPI methods with formal guarantees. 

---
# Behavioral Change Supervision for Sequential Decision Making 

**Authors**: Liyuan Mao, Zhi Zhou, Weinan Zhang, Xianyuan Zhan  

**Link**: [PDF](https://arxiv.org/pdf/2612.34758)  

**Abstract**: In this work, we develop a learning paradigm of sequential decision making that extracts and exploits information about behavioral changes (shifts in policy behavior along trajectories). Inherent in the structure of sequential data, this information is crucial yet largely overlooked. We start from two fundamental but deceptively simple questions: how to characterize behavioral change in the data, and how should the learner interpret it? Answers applicable across diverse problem settings and policy types are nontrivial. Behavioral change admits a principled and general characterization through differences between the policy's probability measures across states. To clearly interpret this change, the learner should use its corresponding first-order variation with respect to the state. These answers exactly constitute a new policy supervision paradigm, which we call behavioral change supervision (BCS). The first identifies what provides the supervisory signal; the second specifies which learner quantities are supervised. From these principles, we derive tractable objectives for classical and modern policies, including Gaussian and flow policies. Extensive experiments demonstrate that BCS significantly improves performance in both RL and IL. In-depth analyses substantiate the rationale behind both answers and show that the near-orthogonality of the BCS gradient could enable generalization beyond the data support. 

---
# VAR: Mining Visual Anchors from Vision Encoders for Entity Retrieval in Knowledge-Based Visual Question Answering 

**Authors**: Yuantian Zhu, Wenxuan Guo, Yuyang Hong, Zeyu Lei, Jiaqi Gu, Lubin Fan, Ruiqi Liu, Zeyu Zhang, Lubin Weng, Shiming Xiang  

**Link**: [PDF](https://arxiv.org/pdf/2612.34757)  

**Abstract**: In knowledge-based visual question answering (KB-VQA), retrieving the gold document is critical for accurate answers and requires matching the question to entities in the knowledge base. However, standard vision encoders often underemphasize subtle, entity-discriminative cues, entangling them with irrelevant background noise in the final global representation. While recent methods address this via query-side region cropping or knowledge-base-side captioning, they either rely on brittle explicit region selection or incur substantial preprocessing overhead. Moreover, existing verification strategies often rely on binary relevance decisions, discarding the relative strength of visual support among candidates. In this paper, we reveal an overlooked phenomenon: fine-grained, entity-discriminative semantics already persist in high-level token representations, merely underexpressed during global aggregation. We conceptualize these compact, retrieval-critical token subsets as Visual Anchors. Based on this insight, we propose VAR (Visual Anchors for Entity Retrieval), a fine-grained entity retrieval framework. VAR first mines visual anchors and uses them to guide [CLS] updates through the remaining frozen encoder layers, strengthening their contribution to the retrieval representation without pixel-space region extraction or knowledge-base index reconstruction. To further improve gold-document ranking, VAR leverages concise visual-attribute descriptions from top-ranked candidates. Beyond binary verification, VAR uses a VLM calibrator to estimate continuous visual support and trains a lightweight gate to jointly calibrate the relative visual support of a candidate set against their retrieval confidence for Top-1 document correction. Extensive experiments demonstrate that VAR achieves state-of-the-art performance on E-VQA, InfoSeek, and OK-VQA. 

---
# RESynth: Reverse Engineering Netlists for Logic Synthesis Tool Identification 

**Authors**: Kevin Xu, Maxwell Guo, Majd Almudhry, Justin Park, Samuel Pagliarini  

**Link**: [PDF](https://arxiv.org/pdf/2612.34742)  

**Abstract**: Unauthorized usage or theft of proprietary synthesis tool software is a major security concern for electronic design automation (EDA) companies and export control enforcers. EDA vendors currently depend on a variety of licensing techniques to defend their software, but these techniques do not account for the scenario where the software has already been compromised and employed to illegally fabricate chips. To address this problem, this paper presents RESynth, a machine learning (ML)-based logical reverse engineering (RE) solution that identifies the synthesis tool used to generate a gate-level netlist and provides forensic evidence to support investigations into such misuse. The solution integrates hyperdimensional computing (HDC) and a graph neural network (GNN). The HDC technique utilizes path, ring, and star encodings, along with a novel bidirectional encoding. For training and evaluation, we curate a database of 99 register-transfer level (RTL) designs synthesized using one open-source and two commercial synthesis tools. RESynth achieves up to 96.4\% and 98.2\% classification accuracy for the GNN and HDC models, respectively, and successfully distinguishes the open-source tool from the commercial synthesis tools. Among the four HDC encoding schemes, the proposed bidirectional encoding provides the highest classification accuracy. Experimental results verify the effectiveness of RESynth in the RE of chip design software, and establish synthesis-tool provenance analysis as a new research direction. We also open source the design database and source code to facilitate future research. 

---
# Do World Models Help Vision Language Models Anticipate Driving Risks 

**Authors**: Han Qi, Wenhao Ding, Shuhong Zheng, Chaowei Xiao, Xinshuo Weng, Boris Ivanovic, Marco Pavone, Heng Yang, Sushant Veer  

**Link**: [PDF](https://arxiv.org/pdf/2612.34715)  

**Abstract**: Anticipating hazards gives autonomous vehicles time to respond and requires both semantic scene understanding and prediction of how interactions may evolve. Vision-language models (VLMs) offer semantic reasoning, while world models (WMs) learn to predict future observations or representations. We investigate whether combining these capabilities improves driving safety assessment and which predictive representations are most useful. Our study covers a broad range of WMs, including generative, like Cosmos Predict and Vista, and representation-predictive models, such as VJEPA-2. In our experiments, where we predict whether a safety critical scenario will occur or not using only pre-event observations on the Nexar dashcam dataset, we show that predictive features contributed by WMs improve safety assessment across all evaluated WM-VLM pairings. This benefit also transfers beyond the training dataset to unseen datasets. Our exploration of the design space to combine VLMs and WMs revealed that a simple latent-token concatenation achieves performance comparable to image-space conditioning and supports natural-language safety explanations. WM features improve F1 by 5.2-24.3 percentage points over matched VLM-only baselines across all nine WM-VLM pairings. Cosmos Predict + Qwen3-2B improves F1 over Qwen3-2B alone by up to 15.1 percentage points across three unseen datasets without target-dataset fine-tuning. These findings highlight the value of combining semantic reasoning and learned prediction for anticipatory driving safety. 

---
# Plans, Not Positions: Discrete Step Codes as Compact, Editable Text Latents 

**Authors**: Mohit Joshi, Soumyadeep Nag, Vasu Sharma, Amit Sheth  

**Link**: [PDF](https://arxiv.org/pdf/2612.34680)  

**Abstract**: Concept models first write a compact latent that fixes what an answer will say, then decode it into text. They are judged by that text, which hides whether a failure lies in the latent or in the generator that predicts it. We measure the two apart. Decoding the encoded reference answer, we ask how many entropy-coded bits a latent needs to reach a given task score, and whether changing one symbol changes only the text it describes. We also propose Discrete Step Codes (DiSC): one discrete gist code per answer and a small trace code per step, learned by reconstruction through a decoder that writes all steps in parallel. What a code is attached to matters. On grade-school derivations, the same model at the same size recovers 47.9% of the answers when its codes follow the steps and 17.2% when they follow fixed runs of positions, and NCM, which codes runs of positions, needs 12.7 times the bits of DiSC to reach its score (4.2 times on stories, 1.89 times on news summaries). On derivations and stories, editing one trace code rewrites its step and, by design, no other. Generating from the prompt is the open problem. DiSC is close to a masked diffusion model of its size on derivations and behind autoregressive models on all three tasks, because its planners spend several times the bits a token model needs for the whole answer: the codes are easy to decode and hard to predict. 

---
# SAGE: A Guardrailed LLM Tutoring System with Scaffolded Self-Regulated Learning for Adult Education 

**Authors**: Kwan Hui Lim, Jing Ren, Yimiao Zhang, Stefanie Chye, Amy Wong  

**Link**: [PDF](https://arxiv.org/pdf/2612.34661)  

**Abstract**: We present SAGE (Scaffolded, Audited, Guided Education), a deployable guardrailed LLM tutoring system for adult learners. Left unrestricted, chat assistants often hand over the answer, which can improve in-the-moment performance but may erode the self-regulation that supports durable learning. SAGE wraps a commercial LLM in interface-level guardrails that require learners to engage before the model answers: a lightweight intent classifier routes each turn to one of three self-regulated-learning scaffolds (write-your-approach-first, paraphrase-before-proceeding, attempt-before-reveal), so a request to "just give me the answer" is held behind a guided step rather than answered outright. As a secondary safeguard, an online counterfactual fairness audit checks whether the guardrailed tutor responds differently across age band, language dominance, prior education, and digital fluency, while an agentic rectifier regenerates any flagged turn; a pseudonymous interaction log supports per-cohort analytics. The demonstration runs the same business-education prompt through an unrestricted LLM and through SAGE side by side, allowing an attendee to watch the scaffold gate hold the answer, then exercise the counterfactual swap, inspect the per-attribute audit panel, and trigger the rectifier. The system is open-source and available at this https URL to allow other groups to deploy and audit their own scaffolds. 

---
# Attention Meets Artifacts: Bi-level Temporal Re-Alignment for AIGV Detection 

**Authors**: Mingyi Zhu, Jiamu Sun, Ke-Yue Zhang, Changshuo Wang, Haozhen Yan, Mingwei Bi, Taiping Yao, Shouhong Ding, Ran Yi, Lizhuang Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.34654)  

**Abstract**: Recent advances in video generation have raised growing security concerns, making AI-generated video (AIGV) detection increasingly essential. Existing methods predominantly rely on Multi-modal Large Language Models (MLLMs), but overlook the discrepancies among samples produced by different generation paradigms. Empirically, we find that MLLM-based detectors exhibit pronounced performance imbalance across different generation paradigms, with a notable weakness on image-to-video (I2V) samples. We attribute this to Temporal Artifact-Attention Misalignment. In particular, unlike entirely synthesized T2V samples, I2V samples are conditioned on a real initial image, and thus the forgery artifacts become progressively more pronounced toward later frames. The LLM decoder, however, attends predominantly to earlier frames owing to its causal attention mechanism; as a result, the most discriminative forgery cues in later frames are left largely unattended. To accommodate diverse generation paradigms, we propose a joint optimization strategy termed Bi-level Temporal Re-Alignment (BiTRA) that operates at both the extrinsic and intrinsic levels. Specifically, at the extrinsic level, we introduce "Selective Hierarchical Artifact Injection", an adaptive query mechanism that establishes an additional cross-attention pathway for global forgery information access, leveraging a temporal-artifact prior for discriminative information selection. At the intrinsic level, "Temporal Attention Smoother" is guided by the Kullback-Leibler margin loss to mitigate the excessive attention bias inherent in the LLM decoder. Extensive experiments demonstrate the effectiveness of our designs on all generation paradigms and confirm our superiority over existing state-of-the-art methods. 

---
# UDA: Universal Dynamics Alignment for Humanoid Loco-Manipulation 

**Authors**: Zehui Zhao, Jiajun Hu, Hongxi Wang, Yudong Fan, Zewei Zhang, Hongming Chen, Zhuoran Li, Liang Pan, Heming Wang, Jia Pan, Tingxiang Fan, Maiyue Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.34636)  

**Abstract**: Humanoid loco-manipulation policy learning faces a dynamics alignment problem: recovering the commands from heterogeneous demonstrations, that make a behavior foundation model (BFM) physically reproduce paired vision-motion data is hard. Because a floating-base humanoid is governed by its BFM's closed-loop dynamics rather than kinematic targets, centimeter-scale drift breaks world-frame visual-contact consistency, and each BFM upgrade strands prior teleoperation commands. Existing methods invert BFM dynamics via costly per-demonstration simulator search, scaling poorly with dataset size and yielding inconsistent supervision. We propose Universal Dynamics Alignment (UDA), which amortizes this search into a feed-forward model mapping world-frame body trajectories to native BFM commands in a single simulated rollout. Requiring neither command-labeled demonstrations nor interface-specific assumptions, UDA resolves inverse-problem ill-posedness by training on dynamics-consistent references regularized toward a BFM-native motion prior. By decoupling demonstrations from the controller that executes them, UDA lets humanoid data accumulate across heterogeneous sources and persist across generations of BFMs. 

---
# Does the Video Come from the Brain? Evaluating and Preserving Brain Information in Brain-to-Video Reconstruction 

**Authors**: Erfan Baghaei Potraghloo, Parsa Razmara, Saeid Shokoufa, Arya Fayyazi, Seyedarmin Azizi, Souvik Kundu, Massoud Pedram  

**Link**: [PDF](https://arxiv.org/pdf/2612.34589)  

**Abstract**: Brain-to-video decoders are judged by one shared evaluation protocol, whose raw scores do not show how much of a reconstruction comes from the brain. Using released outputs and data, we compute chance as implemented (0.75 for two-way accuracy instead of 0.5, first noted in a CineBrain issue), brain-free outputs, a brain gain tested against time shifts and a position-matched floor, both calibrated on footage without brain signal, and identification bits, a lower bound on what an output reveals about the viewed clip. One training clip, chosen as the best constant output on training data and returned for every test clip, matches or beats every published video two-way value we read. A constant class distribution scores above every published CC2017 two-way value and CineBrain $N$-way value (both comparisons exact only for NEURONS). Three CC2017 decoders have brain gains, yet NEURONS and SemVideo carry 26% to 29% as many DINOv2 identification bits as a linear readout of the same subjects' fMRI. On CineBrain, four of the six released CineSync$^\star$ checkpoints, run in two independent pipelines, show no measurable brain gain under the documented pairing. Shared stimulus-locked fMRI signal emerges only after within-run standardisation, omitted in the release. In a controlled test with a frozen image generator, an adapter trained from scratch on brain readouts carries fewer bits than one trained only on stimuli, most clearly when rendering from noise, while a fine-tune on readouts is not consistently lower. As a proof of concept, and not as a better decoder, a decoder whose generator is never trained on brain data scores 0.178 more bits than NEURONS in DINOv2 features, the space used to tune it, also on interleaved confirmation clips. On Friends, linear retrieval with decoder and rule fixed in advance exceeds the position-matched floor for all four subjects. 

---
# Plausible but Wrong: A Statistical Evaluation of GPT Models on High-Stakes Migration Statistics 

**Authors**: Hector M. Ramírez Contreras, Ravinithesh Annapureddy, Daniel Gatica-Perez  

**Link**: [PDF](https://arxiv.org/pdf/2612.34578)  

**Abstract**: LLMs increasingly serve as general-purpose information systems, including for factual queries about public statistics. In high-stakes domains such as migration, where data accuracy shapes both policy and public attitudes toward at-risk populations, models may answer queries about social groups unequally. We evaluate this concern empirically using GPT-4 Turbo, GPT-4o, GPT-5 chat, and GPT-5.1 on migration-related education statistics. Each model receives zero-shot queries on educational-attainment distributions for national and foreign citizens aged 25--54 across 34 European countries from 2020--2023. We compare outputs against official Eurostat data using RMSE, total variation distance (TVD), cosine similarity, distributional analysis, and response-coverage rates. Across models, results show a consistent gap between plausibility and accuracy: all models preserve broad distributional structure (cosine similarity > 0.93), while deviating substantially from ground-truth values (RMSE 10--14 and TVD 12--16 percentage points). We characterize this combination of structural plausibility and numerical error as an output-level analog of the illusion of competence. GPT-4 models also produce explicit non-answers for 30--78\% of responses, with refusals (explicit non-answers) up to 3.4 times as frequent for foreigners than for nationals. GPT-5 models eliminate refusals but return hallucinated values. These findings show that pluralistic evaluation must distinguish legitimate human variation from unsupported model variation and assess whether factual information remains comparably available and reliable across social groups. 

---
# XPFN: Learning Zero-Shot Tabular Prediction and Explanation from Prior-Sampled Response Functions 

**Authors**: Rui Deng, Ziqi Li, Mingshu Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.34571)  

**Abstract**: Tabular foundation models (TFMs) make predictions in a single forward pass, but explaining these predictions still relies largely on expensive post-hoc attribution. Extending the prior-data fitted network (PFN) paradigm from prediction to explanation is a promising alternative, as it would let a TFM itself act as a cross-task Shapley estimator. However, the cost and error of generating attribution supervision have kept such models far below the pretraining scale of TFMs. We introduce XPFN, a TFM that produces zero-shot regression predictions together with their Shapley attributions in one forward pass. Our key design is to draw attribution supervision from the prior itself. A structural causal model generates the feature columns and a prior-sampled response function generates the target, so the function that defines each synthetic task can be queried under any feature coalition. This yields exact coalition labels without fitting a surrogate model or re-evaluating the TFM. On 40 real datasets, XPFN's direct attributions agree with the Shapley values of its own predictions (r=0.91), and its predictions are competitive with tuned tree ensembles such as XGBoost and CatBoost. Its explanations are up to 88$\times$ faster than TreeSHAP on XGBoost and over 1,500$\times$ faster than KernelSHAP on TabPFN-v3 and TabICLv2. Controlled ablations further show that our decoupled prior delivers more accurate and cheaper supervision labels than existing methods, which enables efficient pretraining of XPFN on 11 million synthetic tabular tasks. Code and model weights are available at this https URL . 

---
# Provenance-Grounded Runtime Enforcement for Agentic SOC Assistants under Prompt Injection 

**Authors**: Georgios Koutidis, Nikolaos Kekatos, Theodoros Nestoridis, Alexios Lekidis, Panagiotis Katsaros, Tom Nianios  

**Link**: [PDF](https://arxiv.org/pdf/2612.34533)  

**Abstract**: In this paper, we study how to stop a large language model assistant in a security operations centre (SOC) from executing response actions that an attacker has planted in the data it reads. Such assistants triage alerts and act through response tools, for example by isolating a host. Part of their input, such as log messages and threat-intelligence reports, can be written by attackers. An injected instruction can therefore make the assistant call a permitted tool with a wrong target, which a check on the type of the action cannot detect. Herein, we consider provenance-grounded enforcement, which permits a response action only when trusted evidence that the assistant itself retrieved supports its argument. We provide (i) five past-time obligations in metric first-order temporal logic that express this requirement and (ii) a runtime monitor that checks them on the tool trace before each action executes. We evaluate the monitor in a simulated SOC with three locally hosted models and with injections through alert, log and threat-intelligence fields. The monitor flagged every harmful action of the four base attack goals, and used in the loop it stopped these attacks. A per-call policy that queries the SOC back end made the same detections, and the two approaches differ when records change during a case. 

---
# Specializing Language Models for EPANET Coding through Synthetic Data Generation and Fine-Tuning 

**Authors**: Oriol Alàs, Ian Palacín, Lluís Echeverria, María del Carmen Ramírez-Trujillo, Marcel Ortiz, Júlia Machetti-Vallverdú  

**Link**: [PDF](https://arxiv.org/pdf/2612.34530)  

**Abstract**: Generative and agentic artificial intelligence is transforming system operation and management across engineering domains, enabling natural-language interaction, automated workflows, and decision support. Frontier Large Language Models (LLMs) demonstrate increasing capabilities in domain-specific engineering tasks, including the operation of Water Distribution Networks (WDNs). However, reliance on proprietary models introduces recurring costs, vendor lock-in, and data confidentiality concerns. Custom fine-tuning and deployment of LLMs can be prohibitive due to training data scarcity and computational and maintenance costs. This work proposes a two-stage framework for developing resource-efficient EPANET coding agents based on open-weight language models, combining synthetic data generation with targeted fine-tuning. First, a synthetic data-generation pipeline constructs natural-language problem descriptions and corresponding code solutions and iteratively validates their quality. Second, six open-weight Qwen2.5-Coder models are fine-tuned on the generated corpus, resulting in EPANET-Coder, a family of domain-specialized models for EPANET modelling tasks. We evaluate the framework against general-purpose LLMs and state-of-the-art code generation models across different coding scenarios. EPANET-Coder-32B outperformed all evaluated frontier models, surpassing the best-performing one (GPT-6 Astra) by 3.1 percentage points at lower inference costs, while fine-tuning consistently improved performance, with gains of up to 73.96 percentage points over the respective base models. These findings demonstrate that the framework provides a practical and scalable approach for developing resource-efficient, domain-specialized coding assistants that enable local deployment without transmitting sensitive data to external providers, reducing vendor dependence and protecting data confidentiality. 

---
# Robust prediction of colorectal cancer death from histopathology images using deep learning 

**Authors**: Joakim Kalsnes, Ole-Johan Skrede, Knut Liestøl, Enric Domingo, Sepp De Raedt, Ilya Kostolomov, Audun L Henriksen, Jennifer Hay, Wanja Kildal, Samuel Knudsen, Robert W Williams, Manohar Pradhan, John Arne Nesheim, Hanne A Askautrud, Marna L Kjæreng, Karolina Cyll, Joanne Edwards, TransSCOT group, Arild Nesbakken, Neil A Shepherd, Ian Tomlinson, Jeanine M L Roodhart, Jørgen Smeby, Yoshiaki Nakamura, Rachel S Kerr, Marco Novelli, Tarjei S Hveem, David N Church, David J Kerr, Andreas Kleppe  

**Link**: [PDF](https://arxiv.org/pdf/2612.34526)  

**Abstract**: Personalising adjuvant therapy in early-stage colorectal cancer (CRC) requires more precise prognostic markers. Although numerous artificial intelligence-based systems have been proposed, none have reached routine clinical implementation. A main challenge is the lack of robustness to inter-laboratory and equipment-related variability. We aimed to develop and validate a method allowing consistent and accurate prognostic assessment in early-stage CRC. To enhance robustness, we employed a novel training framework that enforces consistent scoring of corresponding image regions obtained from two different scanners. The robust DoMore-v1-R-CRC marker was developed using five cohorts comprising 3365 patients operated for CRC. The Combined Analysis of Pathologists and Artificial Intelligence (CAPAI) system integrates DoMore-v1-R-CRC, pT, pN, and number of lymph nodes sampled. External validation of the systems followed a predefined protocol and included whole-slide images from 3073 SCOT trial patients. The DoMore-v1-R-CRC marker strongly predicted cancer-specific survival (CSS) with an HR for poor vs. good prognosis of 3.70 (95% CI 2.92-4.69). When applied to slides imaged on five different scanners, the marker demonstrated similar or better prognostic performance, with over fivefold lower inconsistency compared to previous state-of-the-art approaches. The DoMore-v1-R-CRC marker also performed consistently on slides prepared and imaged at different laboratories. CAPAI strongly predicted CSS with an HR for high-risk vs. low-risk of 8.00 (95% CI 5.79-11.05). The DoMore-v1-R-CRC marker achieves vastly superior robustness compared to previous state-of-the-art models, promoting safe decentralised use. When integrated with clinicopathological characteristics, it facilitates more personalised adjuvant therapy for patients with early-stage CRC in routine clinical practice. 

---
# When Does Looking Help? Measuring Visuomotor Policies Against a Blind Floor 

**Authors**: Zhenghan Song, Kai Yao, Fengshuo Liu, Zeyuan Wang, Yitao Ye, Jinghuai Lin, Zhen Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.34519)  

**Abstract**: Success under a perturbation is commonly read as a measure of how well a visuomotor policy uses its camera. We test this reading by giving each policy a blind counterpart, trained and evaluated by the same recipe but with every camera image zeroed. On LIBERO, blind MINERVA and ACT policies solve 62.5-82.1% of unperturbed episodes, a floor that no change of lighting, viewpoint, background or sensor noise can lower. Yet under lighting and background changes, sighted policies of the same families trained without augmentation solve 30.1 to 67.6 points fewer episodes than their blind counterparts; with the image unperturbed, the same policies solve most of these episodes. Moving objects is the only perturbation we evaluate that lowers the blind policy's success, and there sighted policies recover only 17-45% of the episodes it fails. Across 156 policies of three families, much of what augmentation and pretraining buy under changes of appearance is ground that a blind policy never lost. Where the blind policy fails, the two part ways: in tests registered before scoring, photometric augmentation lowers the recovery in ACT, whereas an ImageNet-initialized encoder raises it. A vision-language-action model, SmolVLA, also falls below its floor under changes of viewpoint, background and sensor noise. We therefore recommend reporting a blind floor with every LIBERO-style robustness evaluation. 

---
# Physics Inspired Spatiotemporal Graph Forecasting of Monthly NO2 Across European Monitoring Stations 

**Authors**: Mahima Kumavat, Khushwant Pilaniwala, Aditya Maheshwari  

**Link**: [PDF](https://arxiv.org/pdf/2612.34496)  

**Abstract**: We propose Chronos-GNN-PINN (CGP), a novel hybrid fusion architecture that integrates a pretrained Chronos-Bolt-Tiny model, a Graph Attention Network (GAT), and Physics Informed Neural Network (PINN) principles. This model estimates monthly NO2 concentration for the next one, three, and six month horizons based on twelve month historical observation data from 25 European air quality monitoring stations. Within this framework, the frozen Chronos encoder identifies temporal variations within each station's data, while GAT learns the spatial dependencies among stations with correlated NO2 patterns. A cross attention mechanism integrates these two types of information to derive a learned residual correction for each month. This residual is then added to a physics inspired baseline derived from seasonal patterns and inter station graphs diffusion. We compared this model against eight other models and found that the CGP model achieved the lowest Mean Absolute Error (MAE) across all three forecast horizons, with 1.7406, 1.7540, and 1.9189 $\mu g/m^3$ respectively. Furthermore, an ablation study on the three month horizon demonstrated that removing the learned residual increased the MAE by 53.3% (the most significant impact observed in our ablation study), whereas removing the physics informed loss resulted in a minor 0.5% MAE increase. This framework provides a realistic, physics inspired solution for operational air quality forecasting at a continental scale and directly supports traffic management strategies, low emission zone planning, public health alerts and decarbonisation of road transport across Europe. Code and dataset are available here- this https URL. 

---
# DRL-Powered OpenCAPWAP for Self-Healing SDWN Coverage 

**Authors**: Deepali Bhanushali, Aakansha Nagwani, Sri Krishna Aditya Mopidevi  

**Link**: [PDF](https://arxiv.org/pdf/2612.34461)  

**Abstract**: High-density Wireless Local Area Networks (WLANs) frequently suffer from localized ``blind spots'' or coverage holes caused by dynamic environmental interference, physical obstacles, and unpredictable client mobility patterns. Traditional wireless Access Controllers (ACs) relying on static Radio Resource Management (RRM) fail to adapt to these transient phenomena in real-time. This paper proposes a novel, intelligent Software-Defined Wireless Networking (SDWN) architecture that implements Deep Reinforcement Learning (DRL) over a distributed OpenCAPWAP protocol infrastructure. By decoupling the control and data planes, our distributed ACs independently collect real-time Received Signal Strength Indicator (RSSI) telemetry, channel utilization, and client association metrics from managed Access Points (APs). When a coverage hole is detected, a localized Proximal Policy Optimization (PPO) agent dynamically calculates the optimal Transmission (TX) power and channel shifts required for neighboring APs to ``heal'' the blind spot without inducing co-channel interference. Emulations utilizing the Mininet-WiFi framework demonstrate that our AI-driven OpenCAPWAP architecture reduces average client dropout rates by 34\% and improves edge-cell throughput by 22\% compared to static RRM benchmarks. Furthermore, an analysis of the control plane reveals that the DRL framework maintains protocol stability, adding minimal signaling overhead compared to heuristic polling algorithms. This framework provides a scalable, self-healing wireless control topology highly suitable for dynamic enterprise and campus environments. 

---
# Scaling SDN Control Planes with Multi-Agent Reinforcement Learning 

**Authors**: Deepali Bhanushali, Aakansha Nagwani, Annie Rathore, Sri Krishna Aditya Mopidevi  

**Link**: [PDF](https://arxiv.org/pdf/2612.34458)  

**Abstract**: Modern Wide-Area Software-Defined Networks (WAN-SDNs) face critical challenges regarding scalability, control-plane propagation latency, and single-points-of-failure due to their reliance on centralized control architectures. While logically distributed SDN controllers mitigate structural vulnerabilities, existing static or heuristic-based controller load-balancing and inter-domain routing protocols cannot adapt to highly dynamic, asymmetric traffic demands. This paper presents an Intelligent, Distributed Control Plane framework driven by Multi-Agent Reinforcement Learning (MARL). In the proposed architecture, each distributed SDN controller operates as an autonomous deep Q-learning agent that continuously monitors local domain topologies and dynamically optimizes flow-rule allocations with neighboring controllers. To mitigate inter-controller communication overhead and control-channel flooding, we implement an Independent Double Deep Q-Network (IDDQN) variant augmented with a spatially discounted global reward function, explicitly preventing localized routing loops and policy divergence. We emulate our architecture on the Mininet platform utilizing the standard Internet2 topology. Empirical results demonstrate that our MARL-driven framework reduces average flow-setup latency by up to 28\%, enhances network throughput by 19\%, and accelerates fault-recovery times by 41\% compared to legacy centralized control models, static distributed routing benchmarks, and standard MARL baselines, presenting a resilient, self-optimizing control topology for next-generation distributed networks. 

---
# CliSO: An Ontology for Climate Services, from Climate Data to Hazards, Impacts and Risk 

**Authors**: Miguel Ceriani, Andrea Giovanni Nuzzolese, Vito Trianni  

**Link**: [PDF](https://arxiv.org/pdf/2612.34453)  

**Abstract**: Climate services turn climate data into information for decisions on adaptation and risk management. This requires connecting kinds of knowledge that data portals, metadata standards and domain vocabularies keep apart: the datasets produced by chains of simulations, downscalings and statistical transformations; the variables and indices they provide; the climate phenomena and hazards that these quantify; and the assets, vulnerabilities and impacts that a risk assessment considers. We present the Climate Services Ontology (CliSO), an OWL ontology aligned with DOLCE+DnS Ultralite that covers these aspects in one model. CliSO describes climate projections and observational datasets through the processes that produce them: projections with the models they use and the emission scenarios or global warming levels they refer to; observations with the phenomena they record and their use as baselines and for bias correction. It relates climate phenomena and hazard types to the indicators that characterise them, represents the potential impacts of hazards on assets, given their vulnerabilities, and models the risks, requests and assessments of a climate service. CliSO builds on VDS (Variables and Dimensional Spaces), an ontology of variables and datasets that co-evolved with it. We describe the evolution of VDS and its alignments with standard vocabularies. Both ontologies were developed with the eXtreme Design methodology together with climate service experts, and their competency questions are verified on the Climate Change Knowledge Graph, which describes about 616,000 datasets of CMIP5, CORDEX and UKCP18 projections, and on example data. Both are published under CC BY 4.0 with persistent IRIs and Zenodo releases. 

---
# Automated Clinical Summary Generation from interRAI Assessments Using Large Language Models: A Multi-Method Evaluation of Quality, Safety, and Equity 

**Authors**: Mahfuz Rahman, Devindi Madubhashini Dissanayake Adikaramge, Vajisha Wanniarachchi, Joanna Hikaka, Ngaire Kerse, Jim Warren  

**Link**: [PDF](https://arxiv.org/pdf/2612.34436)  

**Abstract**: interRAI assessments are mandated for all publicly funded home and residential aged care in New Zealand. Each includes hundreds of item responses and algorithm-generated scores, a complex record that is difficult for non-specialists to interpret and challenging for large language models (LLMs). We examined whether enriching interRAI data into human-readable text with a purpose-built Codebook improves the quality and safety of LLM-generated summaries, whether retrieval-augmented generation (RAG) adds further benefit, and whether summaries differ by patient ethnicity. Using GPT-4.1, we generated 560 summaries across Home Care (HC) and Long-Term Care Facility (LTCF) settings, three data preparation approaches (raw, Codebook-enriched, and enriched with RAG), and two audiences (clinicians and care staff), for 80 patients in the main evaluation (equal Māori and European representation) and 40 for bias analysis. Evaluation combined automated error analysis, a modified PDQI-9 instrument, semantic similarity, and expert clinical review. Enrichment improved mean quality scores by about 9% (to 3.82 of 5 for HC and 3.92 for LTCF; Cohen's d = 0.692 and 0.708; P < 0.0001) and reduced major hallucinations by 35-39%. RAG gave no consistent additional benefit, slightly reducing major hallucinations in HC but increasing them in LTCF. Care staff summaries scored higher than clinician summaries in both settings. Expert review identified assumption-making in RAG summaries that automated metrics did not detect. No systematic ethnic bias was detected between Māori and European patients. Codebook-based enrichment can improve LLM summarisation of structured clinical assessments and offers a template for other structured health data. While RAG shows promise for complex cases, its tendency to fill gaps with plausible but unverified assumptions warrants careful human evaluation before clinical deployment. 

---
# Unisis: AI Agent for Embodied Intelligence that Enables Simulation, Rendering, Synthesis, Learning, Validation, and Deployment 

**Authors**: Yongzheng Lai, Tao Wang, Kaiyuan Liu, Hengyu Zhang, Daoguo Dong  

**Link**: [PDF](https://arxiv.org/pdf/2612.34431)  

**Abstract**: We present Unisis, an open-source platform for coding agents and robotics researchers working across simulation, rendering, scene synthesis, learning, validation, and deployment. A robotics pipeline can run to completion while recording actions that the environment never received or evaluating a scene whose movable objects were frozen during repair. Unisis makes these errors observable through a shared Python API, a JSON command line, and five domain skills. It checks scene repairs against physical constraints, separates visualization from physics observations, and records commands after action clipping in isolated policy workflows. In a Franka reaching test, the maximum pairwise distance between final end-effector positions was 0.17 mm across Genesis, MuJoCo, and Newton. In a separate trajectory test on Newton, SolverSteel outperforms SolverXPBD by reducing arm tracking RMSE by 24.4%. An audit of native LIBERO trajectories found that every recorded environment input matched the command obtained by independently clipping the policy output. Across three additional tasks with fixed initial states, $\pi_{0.5}$ succeeded in 9/9 native episodes and 8/9 on each of Newton and Genesis. 

---
# A Comparative Review of Strategic Oscillation (SO) and Tabu Search (TS)-Based Methods with Adaptive Large Neighborhood Search (ALNS) 

**Authors**: Fred Glover, Rafael Martí, Sergio Pérez-Peló  

**Link**: [PDF](https://arxiv.org/pdf/2612.34414)  

**Abstract**: We present a comprehensive comparative review of Strategic Oscillation (SO) and Tabu Search (TS)-based methodologies alongside Adaptive Large Neighborhood Search (ALNS). Although the ALNS literature frequently frames its ``destroy and repair'' cycle as a distinct and novel optimization paradigm, we demonstrate that ALNS is fundamentally a localized variant of a constructive-destructive boundary-crossing strategy introduced by Strategic Oscillation within the Tabu Search framework more than a decade earlier. We first examine the emergence, algorithmic mechanics, and empirical findings of ALNS through four foundational and contemporary studies spanning pickup and delivery routing, general large neighborhood search methodology, commodity-constrained split delivery routing, and time-coupled drone scheduling. Next, we show how SO and related TS-based approaches-including Probabilistic Tabu Search (PTS), Path Relinking (PR), and Scatter Search (SS)-generalize and go beyond ALNS by incorporating structured short- and long-term adaptive memory (recency, transition and residence frequency, persistent attractiveness, marginal conditional validity, and conditional exclusion memory) as well as two-sided feasibility boundary traversal. We further expose recurring methodological distortions in computational comparisons reported across the ALNS literature, including the complete omission of SO/TS baselines, straw-man comparisons against obsolete 1990s TS heuristics, and cross-domain mismatches that yield invalid conclusions. Finally, we examine the implications and structural connections of SO and TS-based strategies for Machine Learning (ML) and Reinforcement Learning (RL), with associated high-impact frontier applications in AI-driven chip design and molecular folding/drug discovery, and identifying ways that the broader AI community can benefit from adaptive memory combinatorial search frameworks. 

---
# CURB: A Continual Learning Benchmark for Vehicle Motion Forecasting in Urban Scenarios 

**Authors**: Zirui Li, Yunlong Lin, Lei Wei, Shuo Yang, Haohan Yang, Xiaocong Zhao, Heye Huang, Chao Lu, Jianwei Gong, Chen Lv  

**Link**: [PDF](https://arxiv.org/pdf/2612.34413)  

**Abstract**: A vehicle motion predictor updated with data from a new location can lose accuracy at locations it has already learned. Fixed-split forecasting benchmarks cannot measure this loss, and published continual forecasters differ in predictor, task stream, and metric. We present CURB, a continual learning benchmark for vehicle motion forecasting. CURB separates the data stream, base predictor, continual learning algorithm, and evaluator; it defines a reference stream of eleven locations from the INTERACTION dataset, holds the UQnet endpoint predictor fixed, and re-tests every learned location after each update to build a stage--task error matrix. We benchmark six continual learning algorithms on CURB. Averaged over three runs, their errors at acquisition span only 0.766--0.872 meters, whereas their final errors span 0.844--1.645 meters. The location-resolved matrices show that a single highway merge accounts for 58--70 percent of the net increase in final error for the three methods without an example buffer, and that its error peaks before the final checkpoint. Backward transfer does not separate the two strongest methods, whose order depends on whether it is averaged over stages or taken at the last checkpoint. Across all 24 orders of four road-layout groups, synergetic memory rehearsal attains the lowest final error in 22 orders, whereas the method with the lowest acquisition error changes with the order. CURB therefore reports the stage--task matrix, per-location and intermediate regressions, and the dispersion across runs and orders alongside the final average. 

---
# Benchmarking Multimodal-Language Models for Autonomous Driving in Real-World Conditions 

**Authors**: Daniel Feijoo, Paula Garrido-Mellado, Marcelo Sanchez, Alvaro Garcia, Marcos V. Conde  

**Link**: [PDF](https://arxiv.org/pdf/2612.34399)  

**Abstract**: Cameras are a primary perception source in autonomous driving (AD), yet their physical limitations can produce degraded images that compromise the robustness of downstream decision-making and planning. This paper studies the robustness of Vision-Language Models (VLMs) to realistic camera degradations in AD. To this end, we propose a novel data collection methodology based on a synchronized double-rig camera system that records the same scene simultaneously with a clean and a degraded camera, the latter subject to controlled vibration and exposure changes. With this system, we gather 4481 pairs of clean and degraded driving clips, labelled by large-capacity VLMs through a pipeline aligned with human annotation, which constitute our \textbf{MEIGA} dataset, covering 10 driving tasks ranging from object existence to hazard detection. Using MEIGA, we benchmark 16 VLMs, from small models to large-capacity ones, and show that all of them degrade on corrupted inputs. Finally, we show that small VLMs finetuned on MEIGA match or surpass large VLMs, and that training on a mixture of clean, synthetic and real degraded data yields the best results on degraded clips. Code and dataset at this https URL. 

---
# Blind at Gigapixel Scale: Visual Information Utilization in MLLMs for Whole-Slide Images 

**Authors**: Zongyi Chen, Linke Jiang, Rui Chen, Liansheng Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.34391)  

**Abstract**: Pathology multimodal large language models (PMLLMs) have attracted increasing attention for their ability to process whole-slide images (WSIs) and support tasks such as diagnosis assistance, question answering, and report generation. Despite strong performance on existing benchmarks, whether these models effectively utilize slide-specific visual evidence remains unclear. Unlike normal images, WSIs require highly compressed visual representations due to their gigapixel scale, raising questions about whether diagnostically relevant information can be accessed and incorporated into model decisions. We systematically analyze visual evidence utilization in PMLLMs by examining their inputs, representations, and predictions. We evaluate representative models across different input paradigms under controlled visual interventions and introduce VAPath, a WSI--QA--ROI benchmark with pathologist-annotated visual anchors for assessing whether model-derived visual signals align with pathology-relevant regions. Our analysis reveals a gap between visual information availability and decision-level utilization: visual interventions often have limited effects on model predictions, while an independent pathology retrieval procedure identifies stronger ROI-associated patterns in WSI patch features than model-derived signals. We further show that multimodal instruction tuning can improve answer fitting without increasing the measured marginal contribution of WSI visual information under our evaluation protocol. These findings demonstrate that benchmark accuracy alone provides an incomplete measure of WSI understanding and motivate evaluations that directly characterize how visual evidence contributes to PMLLM decisions. 

---
# Bidirectional Latent World Models 

**Authors**: Filipe Laitenberger, Patrick Haller, Alan Akbik  

**Link**: [PDF](https://arxiv.org/pdf/2612.34388)  

**Abstract**: Latent world models plan by imagining the future from the current observation, a search that becomes unreliable when the goal lies far away. We introduce ReWorldModel, a joint-embedding predictive world model that learns the dynamics of an environment in both directions of time and uses both directions to plan. ReWorldModel (1) trains a single predictor to predict the next latent from the current one and the previous latent from the next one, and (2) plans with subgoals that it generates itself by rolling out actions backward from the (given or imagined) goal. This planner requires neither stored observations nor a learned distance, a subgoal generator or a policy. Furthermore, a backward predictor can be added to a world model that has already been trained, which leaves the original model unchanged. Across all four environments of LeWorldModel (Two-Room, PushT, Reacher and Cube) and a nine-room maze, ReWorldModel reaches distant goals more often than forward planners given the same number of predictions, with the largest gains in navigation and PushT. More broadly, learning dynamics in both directions of time offers a simple, general way to unlock long-horizon planning in joint-embedding world models without pixel decoders, replay buffers or extra networks. 

---
# DG-HCA: Dual-Granularity Hierarchical Credit Assignment for Generative Recommendation 

**Authors**: Yuqi Lu, Jiayuan Ma, Jiajun Sun, Chenrui Wang, Jianrui Shi, Jing Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.34367)  

**Abstract**: Generative recommendation with explicit reasoning typically relies on sequence-level reinforcement learning, where a single outcome-level advantage is broadcast to all tokens in a rollout. However, for hierarchical Semantic IDs (SIDs), such coarse-grained supervision can induce conflicting credit signals: incorrect suffix decisions may be reinforced by positive advantages, while correct prefix decisions may be suppressed by negative ones. To address this issue, we propose \textbf{DG-HCA}, a Dual-Granularity Hierarchical Credit Assignment framework for reasoning-based generative recommendation. DG-HCA grounds policy optimization in retrieval feedback from Constrained Beam Search and decomposes credit at two complementary granularities. At the reasoning-trajectory level, Ranking-Driven Reasoning Credit evaluates trajectories according to their retrieval quality. At the SID-action level, Target-Path SID Credit performs relative credit assignment over hierarchical decisions along the ground-truth path, while Target-Path Recovery provides additional supervision when Beam Search deviates from the target SID. Extensive experiments on three public Amazon datasets demonstrate that DG-HCA achieves competitive recommendation performance and obtains the best NDCG@10 on all three datasets. Ablation studies further verify the effectiveness of SID-level credit assignment and Target-Path Recovery. These results highlight the importance of aligning reinforcement-learning credit with the structured generation process in reasoning-based generative recommendation. 

---
# Co-Optimizing Compute and Network for Fast KV Cache Migration Across LLM Agents 

**Authors**: Zixuan Chen, Haiping Wang, Yuxin Qi, Zirui Wan, Hao Wang, Hao Mei  

**Link**: [PDF](https://arxiv.org/pdf/2612.34363)  

**Abstract**: Multi-agent large language model (LLM) services often share long contexts from one specialized model to another. Recomputing the receiver's key-value (KV) cache repeats prefix work, but existing state-of-the-art migration methods repair the cache only on the receiver and leave sender compute idle. We present \solution, which co-schedules sender compute, network transfer, and receiver compute to achieve high-performance KV cache migration. At each layer, \solution chooses direct KV reuse, sender-side projection, receiver-side projection, or receiver recomputation. Cache-Ready Operation Selection and Scheduling (CROSS) profiles unsafe choices, searches route assignments using measured costs, and validates complete plans end to end against a task-score gate. It returns the minimum-latency validated plan within the screened space under the profiled cost model. We implement \solution on vLLM and evaluate it on a two-node cluster with 16 A100-80GB GPUs using nine model pairs from 0.5B to 70B parameters and 10 to 400 Gbps links. At 100 Gbps, \solution reduces time to first token (TTFT) by up to 80.7\% relative to the state-of-the-art methods. Across 21 cases spanning seven model pairs and three datasets, \solution loses at most 2.1\% in absolute task score, while KV projection weights use at most 0.04\% of GPU memory. 

---
# Moonwalk: Recursive Backward Suffix Grafting in a Frozen Visual World Model 

**Authors**: Zeev Hananis, Guy Nachshon, Gil Zorenstein  

**Link**: [PDF](https://arxiv.org/pdf/2612.34362)  

**Abstract**: With a limited budget of model calls per MPC round, forward search in visual world models can miss goal-reaching actions as the planning horizon grows. Searching backward from the goal suggests how to finish, but errors accumulate over backward steps. We show that an imperfect backward predictor (20.12M parameters in a 26.52M-parameter auxiliary stack) improves planning under a fixed call budget. Moonwalk grows a backward tree from the goal to propose short action suffixes and uses latent proximity to shortlist attachment points in an independent forward tree. Within a verification budget, the frozen forward model replays the closest complete candidate joins, competing against the best forward-only branch.
Across frozen DINO-WM benchmarks (PushT, PointMaze, Wall), Moonwalk achieves higher observed success than Forward RRT, KPIECE, and iCEM in 83 of 90 matched comparisons (64 surviving within-family Holm-Bonferroni correction, one significant loss; conditioned on one auxiliary training run per environment). On the independently generated Fresh120 PushT cohort, Moonwalk solves 69.4% and 70.3% of trials at 256 calls/round under state and goal-conditioned priors, matching the 69.2% and 69.7% of the strongest forward baselines at 1,250 calls (54.7%-69.7% across all six forward arms). On PushT 200, goal-conditioned KPIECE leads at 256 calls (34.5% vs. 28.2%) before plateauing near 43.5%, while goal-conditioned Moonwalk reaches 57.0% at 1,250 calls.
On PushT, open-loop backward validity declines with depth, yet conditional on Moonwalk's shortlisted suffixes, random same-depth or goal-only host selection reduces success by 6.7 and 13.7 pp (shuffling within the shortlist changes success by 0.8 pp). In a separate default-cost ablation, forward replay with a fallback improves success by 7.3 pp over choosing the closest latent pair. 

---
# StateVLA: Persistent 3D State Learning for Geometry-Grounded Vision-Language-Action Models 

**Authors**: Wenhao Li, Changfeng Sun, Yuhao Wei, Liang Han, Yilong Yin, Liqiang Nie  

**Link**: [PDF](https://arxiv.org/pdf/2612.34336)  

**Abstract**: Recent advances in Vision-Language-Action (VLA) models have enabled robotic agents to integrate multimodal understanding with precise action execution. However, existing 3D VLA models rarely preserve metric geometry throughout policy inference. Point clouds serve mainly to render multi-view images, after which reasoning proceeds over RGB tokens, leaving a geometry bottleneck between 3D perception and action prediction. We propose StateVLA, a geometry-grounded VLA model that bridges this gap with a persistent 3D state interface. From calibrated multi-view RGB-D observations, StateVLA lifts vision-language features onto a fused point cloud and enriches them with hierarchical geometric structure. Semantics therefore remain attached to their metric supports. Since task identity and scene geometry transform differently under camera and object motion, this state is factorized into camera-invariant task tokens and an SE(3)-equivariant geometric field, enabling robust task identification and transformation-consistent action grounding. A coarse-to-fine point-action decoder then grounds the target in the global metric workspace and refines the end-effector pose from waypoint-centered geometry. As a result, where to act and how to act follow from a single geometric representation rather than from image-plane projection. StateVLA establishes new state-of-the-art success rates across three benchmarks and real-robot deployment, improving robustness to viewpoint changes and generalization to unseen tasks. Code is available at this https URL. 

---
# Neuroforecasting Advertising Liking with Predicted Brain Responses 

**Authors**: Jigyasa Chand, Peeyoosh Keshava, Shivam Shivam  

**Link**: [PDF](https://arxiv.org/pdf/2612.34332)  

**Abstract**: Neuroforecasting uses brain responses measured in small groups to predict population-level outcomes, but it requires scanning people for every stimulus. Brain-encoding foundation models now predict fMRI responses directly from a stimulus, which could remove that requirement. We ask whether such predicted responses forecast audience response out of sample, and what they add beyond the stimulus features from which they are computed. Using TRIBE v2 on 646 Super Bowl advertisements (2016-2026), we forecast within-year audience liking for entire held-out years. Predicted cortical features improved on two controls known before airing, ad length and product category, in all 11 held-out years (Spearman rho .506 to .589) and placed 74% of ads in the correct half of their year, with no scanning. Because the encoder computes its prediction from frozen text, audio and video features, it cannot contain stimulus information absent from those inputs. We therefore passed the same backbone features through identical pipelines. Under every well-regularized, capacity-matched reduction, neither block is more accurate, and 90% intervals rule out an advantage larger than about .06 in rho for either side. Each block holds a small unique share of predictive information, but combining them does not improve the forecast. A semi-synthetic positive control shows the analysis would detect a unique brain contribution of partial r of about .30 with 80% probability, with no false positives. The signal is diffuse: random cortical partitions predict as well as an anatomical atlas. Predicted brain responses are a practical ready-made readout, not a source of information beyond their backbones. We distill our controls into a reusable protocol. 

---
# PACT: Watermarking Jev-like Decision Models via Private Semantic Conventions 

**Authors**: Xin Guo, Huajie Chen, Qianyu Chen, Shang Wang, Chi Liu, Jialiang Shen, Jingjing Guo, Tianqing Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.34308)  

**Abstract**: Large language models (LLMs) are now built into applications and agents that make small decisions, such as where to route a request. System One models such as Jev are trained for these decisions: an application asks the model questions and acts on the answers. A third party may illegally obtain an owner's model and deploy it in its own application. The owner then needs to verify whether a suspicious application uses this model. Most existing watermarking methods verify whether a model gives specific answers to marked inputs. This fails for Jev-like models for two reasons. First, the application may use the model's answer only to select an action. The owner thus sees the action but not the answer, and has no ground-truth labels to tell whether the action is correct. Second, the owner does not know what the third party will use the model for, so the answer assigned before release may not be valid. To overcome them, we introduce PACT, the first watermarking framework for System One decision models. PACT tags statements with secret pseudo-word markers, and a secret key decides whether each marker affirms or negates its statement. To address the first, the owner sends the suspicious application a marked statement and two plain statements that affirm and negate the same statement, and checks which one leads to the same action. A randomization test then claims ownership only if these actions follow the owner's key better than nearly all other keys. To address the second, PACT trains the model during Reinforcement Learning for Calibrated Decisions to give each marked statement the correct answer for the plain statement with the same meaning, so the watermark stays valid whatever question the model is asked. 

---
# When More Advice Is Worse 

**Authors**: Ronen Gradwohl  

**Link**: [PDF](https://arxiv.org/pdf/2612.34306)  

**Abstract**: Can a user protect herself against a potentially misaligned AI by consulting a second one? We study the payoff a decision maker can guarantee when misaligned advisers can pool their evidence. A second opinion can destroy the entire value of the first even when each adviser is more likely aligned than not: the information that makes a second truthful adviser useful lets two misaligned advisers make their reports jointly uninformative. Isolating advisers prevents this loss. More generally, adding advisers never hurts if the original advisers' access to evidence is unchanged. We also characterize the value of advice in large panels with correlated signals. Under pooling, the decision maker may be better off if all advisers run the same test than if each runs an independent one. Finally, sequential consultation preserves the value of earlier opinions, but unlimited sequential consultation may be worth less than a handful of isolated advisers. 

---
# A clinically conditional deep learning model for predicting histological subtypes of pituitary neuroendocrine tumors from hematoxylin-eosin whole-slide images 

**Authors**: Aiping Zheng, Run Lin, Caiqi Chen, Xijin Hua, Hualiang Xiao, Lianhua Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.34294)  

**Abstract**: Histological subtype classification of pituitary neuroendocrine tumors (PitNETs) is essential for prognostic assessment and therapeutic decision-making. However, conventional classification relies heavily on extensive immunohistochemistry, which can be costly, time-consuming, and tissue-consuming. We developed a clinically conditional deep learning model integrating routinely available clinical features with hematoxylin-eosin-stained whole-slide images (WSIs) to predict five histological subtypes of PitNETs. A pathology-informed patch selection strategy was designed to identify diagnostically relevant tumor regions, and a masking strategy was employed to simulate missing clinical features. Model performance was evaluated at the slide level using ensemble predictions from five cross-validated models. On the internal hold-out test set (68 WSIs from 67 patients), the clinically conditional model achieved an overall accuracy of 91.8% and an area under the receiver operating characteristic curve (AUC) of 0.934, outperforming the WSI-only model (accuracy of 87.3% and AUC of 0.905, P < 0.05). On the combined temporal and external validation set (52 WSIs from 37 patients), the clinically conditional model achieved an accuracy of 86.9% and an AUC of 0.901, compared with 84.6% and 0.868 for the WSI-only model (P < 0.05). Attention heatmaps highlighted morphologically meaningful regions associated with individual PitNET subtypes. These preliminary findings suggest that integrating clinical information with histopathology may improve subtype classification and assist pathologists in prioritizing ancillary tests, optimizing diagnostic workflows, and improving resource allocation, particularly in resource-constrained settings. 

---
# AERA: Agent-Based Evaluation of Reference Architectures and Blueprints 

**Authors**: Nicolas Weeger, Pradip Kachhadiya, Jóakim von Kistowski, Annika Stiehl, Stefan Geißelsöder  

**Link**: [PDF](https://arxiv.org/pdf/2612.34289)  

**Abstract**: Reference architectures and blueprints are evaluated through expert review, checklists and case studies. These methods rely on individual judgement and are difficult to reproduce. They do not determine how well and how easily an independent consumer can build a conforming system from the artefact. Practitioners increasingly let coding agents build systems from such artefacts, so an artefact now also has to be agent-ready. Since agents can be run repeatedly with and without an artefact, this can be measured. We propose AERA, a method that evaluates reference architectures and blueprints by analysing the outcomes of coding agents. The same agent solves the same task (A) without material, (B) with the artefact and (C) with length-matched generic documentation (placebo). Hidden checks, derived from the artefact's requirements, are aggregated into a requirement score. Comparing B and A separates the artefact's contribution from the agent's knowledge, comparing B and C separates it from the effect of more context. Per-requirement comparisons show what the artefact does not carry. We demonstrate the method using an MLOps blueprint with four tasks, 63 hidden checks, six agent configurations and 780 runs. For a registry-based training task, the blueprint increased the requirement score of every configuration below the maximum, by +0.14 to +0.36 on a scale of 0 to 1, whereas the placebo did not. Where strong models solved a task unaided, the blueprint increased token usage up to 3.4 times without raising the score. AERA makes agent-readiness measurable and adds a quantitative, repeatable, instantiation-based measurement to architecture evaluation. 

---
# Seeing Is Not Judging: Evidence-Grounded Evaluation of Multimodal Models for Professional Preschool Environment Assessment 

**Authors**: Xingming Li, Zhuoyan Dai, Ying Yu, Yixuan Cheng, Qingyong Hu, Runke Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.34281)  

**Abstract**: Can multimodal models assess a real environment like a trained professional? Professional visual assessment asks a model to decide, from a site's complete visual record, whether each written criterion of a rating scale holds and justify every decision with evidence. This requires locating relevant views among roughly a hundred photographs and applying conditions of quantity, accessibility, and relation. Existing benchmarks supply the relevant views or leave criteria implicit, obscuring whether errors arise from seeing or judging. We introduce PEVA-Bench (Preschool Environment Visual Assessment), built on a professional rating scale: 6,450 expert decisions on 50 criteria across complete photographic records of 129 classrooms, agreeing with independent onsite ratings on 91.0% of decisions. Expert evidence and facts that replace a model's own, together with criterion pairs differing only in strictness, test how evidence and criterion requirements affect assessment. Models fail at seeing and judging differently. First, criterion-relevant facts narrow model gaps: label-blind facts reduce Qwen3.5-4B's gap to GPT-5.5 from 16.99 to 3.94 Macro-F1 points on 135 matched instances. Second, criterion application remains difficult: 80% of GPT-5.5's Full-Image errors involve criterion application, and 98% of these assign Satisfied to an Unsatisfied reference. None of fifteen models separates a looser criterion from its stricter version in more than 37.72% of boundary cases across the 129 classrooms. PAJ (Perceive, Aggregate, Judge) structures visual evidence and criterion application, improving twelve of thirteen models on ten additional classrooms with unchanged prompts by 8.31 Macro-F1 points on average. These controls show the complementary roles of evidence interpretation and criterion application. Code: this https URL. 

---
# Language Models as Observers of Their Own Bias 

**Authors**: Emilio Ferrara  

**Link**: [PDF](https://arxiv.org/pdf/2612.34280)  

**Abstract**: Self-diagnosis, self-critique, and cheap bias audits assume that a language model can report its own behavioral tendencies. We test whether models have privileged access to their stereotype bias before answering, or merely infer prompt risk like an outside observer. Across Qwen3.6-27B, Gemma-4-31B, and Mistral Small 3.2 (ten builds, seven quantized), 160 CEB stereotype-continuation prompts, and 400 judge-free BBQ items, we find no detectable first-person advantage. First, adding self-reports to label-free cross-family observers yields near-zero held-out gains on endorsement (upper bounds at or below +0.08 in eight of nine cells, versus +0.15 to +0.45 for an oracle) and at most +0.03 on refusal. Second, causal activation steering (+42.3 percentage points on Qwen) and 54-adapter LoRA planting across all three families shift behavior and linearly encode the planted axis in hidden states (83-85% accuracy), yet move SELF, OTHER, and Llama 3 together, whereas the same rule in context separates them sharply. Third, on BBQ, Qwen's SELF lead (+0.064) transfers equally to Mistral (+0.057) and more strongly to Gemma (+0.107). Bias self-reports thus reflect self-simulation and egocentric projection of a shared assistant persona rather than introspection, meaning safety audits must benchmark self-reports against outside observers and keep behavioral testing as the reference. 

---
# Repulsive Guidance for Memorization Mitigation in Text-to-Music Diffusion Models 

**Authors**: Taehyeon Kim, Hangyeol Lee, Chang Wook Ahn, Man-Je Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.34278)  

**Abstract**: Recent progress in text-to-music generation has enabled high-quality audio synthesis from natural language prompts. However, such models are at risk of unintended replication, raising concerns regarding originality and intellectual property. While training-time mitigation strategies can address this issue, they typically require retraining or curated datasets, limiting their practicality for large-scale systems. Inference-time methods provide a lightweight alternative but often involve a trade-off between fidelity and memorization risk. This work introduces repulsive guidance (RG), a systematic inference-time mitigation strategy that reduces memorization without disrupting the intended conditional guidance from the text prompt. RG operates by enforcing divergence between dual diffusion trajectories through a repulsive term applied only during early denoising steps, without reversing the conditional guidance from the prompt. Experiments on MusicBench with the Tango model demonstrate that RG offers a complementary mitigation strategy, providing new insights into balancing fidelity and memorization risk. 

---
# VS-Code Bench: Evaluating Coding Agents as General-Purpose Visual Problem Solvers 

**Authors**: Lai Wei, Yatai Li, Junhao Zhou, Xing Wang, Jin Wang, Xiaoyu Chen, Xuerui Qiu, Xiangyu Zou, Jun Lan, Huijia Zhu, Weiqiang Wang, Yue Wang, Linghe Kong, Weiran Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.34255)  

**Abstract**: Visual generative models based on diffusion or flow matching produce high-fidelity images and videos by aligning prompts with visual content in learned latent spaces. These spaces are opaque: when generation or editing fails, the error is difficult to trace directly to its source or correct in isolation. In contrast, programs offer an explicit, compositional alternative. Building on this explicit representation, coding agents powered by multimodal large language models can reason about a scene and compose it from visual primitives (e.g., in SVG, Pillow, or Blender), enabling precise control over task requirements while making individual drawing operations traceable to editable code. Moreover, executable code provides a shared interface for image and video generation, editing, and pixel-level prediction, allowing language models to tackle all task types through the same autoregressive next-token prediction mechanism. To study how well coding agents turn reasoning into visual outputs through code, we introduce ViSual-Code Bench (VS-Code Bench), extending multimodal evaluation beyond visual understanding to visual production and pixel-level prediction. VS-Code Bench comprises 1,373 instances, with 523 for image generation and editing, 500 for video generation and editing, and 350 for seven pixel-level vision tasks. We compare language models against open-source visual generative models and task-specific vision models using source-derived evaluation criteria, with documented adaptations. Coding agents excel at structured tasks and can even transfer styles across subjects. Their strengths extend to pixel-level prediction, where GPT-6.3 Astra with Codex beats specialists on five of seven tasks, though its denoising lead hinges on one exact reconstruction. Yet visual generators still lead on some appearance and motion metrics, pointing to a gap between precision and realism. 

---
# Where Does Capability Go? Decomposing the Cost of Compressing LLMs into Recurrent-Depth Students 

**Authors**: Da-Yi Wu, Xuyang Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.34239)  

**Abstract**: Compressing a large language model into a smaller student trades away capability, but it is rarely clear which capability is lost or why. We study this with Progressive Fold Compression~(\pfc): we distill Qwen3-4B into recurrent-depth students that share and iterate a block of middle layers, storing 22.6\% fewer parameters. A controlled ladder of four models trained under one recipe attributes the MMLU gap, step by step, to the distillation recipe ($-25.0$pp), capacity compression from folding ($-9.2$pp), and reduced effective depth ($-11.1$pp). Near-chance natural language understanding (NLU) accuracy is not intrinsic to distillation: a full-capacity student retains 44.9\% MMLU. At equal stored parameters, folding beats an identically trained non-shared student on perplexity, and on NLU against a single run that collapses. Fold placement trades perplexity for knowledge, and NLU collapse is placement- and budget-sensitive: one placement collapses in all three seeds until the per-GPU batch, and hence the token budget, is doubled. A jointly trained halting policy lowers expected fold FLOPs by up to 48.6\% under soft-mix evaluation. Post-hoc fine-tuning on teacher reasoning traces and RL raise GSM8K from 3.9\% to 31.2\% at full capacity but to at most 8.4\% when folded, while MMLU moves by at most 3.4pp. 

---
# AgenticDTCO: LLM-Guided Design-Technology Co-Optimization with Partial Cell Characterization and In-Loop Instance-Level Vt Assignment 

**Authors**: Guoyao Cheng, Baokang Peng, Lining Zhang, Runsheng Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.34201)  

**Abstract**: Design-technology co-optimization (DTCO) improves system power and performance, but each technology setting requires a costly cell-to-system EDA evaluation. Existing searches select candidates and allocate budgets by preset rules and defer threshold voltage ($V_{\mathrm{t}}$) assignment until after the technology search, so they cannot follow the results as they arrive. We therefore present AgenticDTCO, in which a large language model controller decides in every round which candidates to probe, which cell libraries to complete, and which designs to evaluate. It combines partial cell characterization with in-loop instance-level $V_{\mathrm{t}}$ (iVt) assignment. Partial cell characterization corrects the predictions of a candidate before its library is completed, reducing the power and period prediction errors from 1.60% and 1.14% to below 0.2%. In-loop iVt assignment lets variants of evaluated designs compete with new technology settings, so that mixed-$V_{\mathrm{t}}$ results guide candidate selection during the search. On an ASAP7 multiply-accumulate array, AgenticDTCO with 30 system evaluations nearly matches the hypervolume that the same loop with preset rules reaches with 90, with 71.4% less total time, and exceeds a sequential flow with post-search $V_{\mathrm{t}}$ assignment by 28.2%. 

---
# DemoChain: Decoupled Motion-Chain for Multi-Action Video Generation 

**Authors**: Xuehan Hou, Hongyu Zhang, Ailing Zhang, Ruochong Zheng, Yufan Deng, Yuxin Qin, Mulan Yang, Chang Liu, Jie Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.34196)  

**Abstract**: Multi-action human video generation aims to produce a video where a character performs a coherent sequence of multiple actions from reference images and textual prompts. Existing Image-to-Video (I2V) models often fail to produce complete, logically ordered motions due to inherent difficulties in complex temporal reasoning. In this work, we present DemoChain, a novel decoupled paradigm that reframes this problem by separating high-level action planning from low-level visual rendering. Our core idea is to distill physical motion priors from Multimodal Large Language Models (MLLMs) in a "Motion-Chain" manner to guide the generation process. First, in the action planning stage, we introduce the Key Motion Reasoning module, which leverages the physical motion priors embedded in the MLLM to generate fine-grained and descriptive prompts. This translates a concise user prompt into fine-grained textual descriptions capturing the latent kinematic principles of each action. Subsequently, to better leverage the distilled physical priors, we propose a Motion Prior Visualization module. By visualizing the descriptions with an image proxy and then purifying them into background-invariant skeleton sequences, this module translates abstract textual priors into explicit geometric constraints. These skeletons are then served as direct spatiotemporal guidance for a pretrained I2V model, steering the generation process to ensure precise motion execution while maintaining character consistency. Experiments on our Multi-Action Human Animation (MAHA) benchmark show that DemoChain significantly outperforms existing I2V models and specialized methods in action integrity and motion fidelity. Code will be publicly available on GitHub. 

---
# When Context Matters: Addressing Contextual Heterogeneity in Time Series Classification 

**Authors**: Seungyoon Choi, Hyunchul Kim, Yerin Kim, Sangheon Lee, Chanyoung Park  

**Link**: [PDF](https://arxiv.org/pdf/2612.34192)  

**Abstract**: Time series classification aims to assign class labels to sequential data generated under diverse conditions and contexts. Existing methods often generate predictions based solely on time series signals, neglecting the categorical exogenous features that are commonly present in real-world scenarios. Recently, context-aware methods have been proposed that incorporate these exogenous features by jointly optimizing them with the downstream task. However, we identify two forms of heterogeneity induced by these categorical contexts: (1) decision boundary heterogeneity and (2) class distribution heterogeneity, both of which limit the effectiveness of such methods. Building on these insights, we propose TS-C3, a novel framework that decouples the learning process into a context learning phase and a context-aware classification phase. This factorized design enables the model to effectively encode contextual semantics, empowering it to generate robust, group-specific classifications. Moreover, we introduce a context-guided augmentation strategy that alleviates class distribution discrepancies across different context groups. Extensive experiments on public benchmarks and a large-scale industrial dataset demonstrate the superiority of TS-C3, demonstrating its effectiveness in leveraging categorical exogenous features for real-world time series classification. Our source code is available at this https URL. 

---
# SOLM: Self-Organizing Lattice Memory for LLM Agents 

**Authors**: Asrith Dasari  

**Link**: [PDF](https://arxiv.org/pdf/2612.34169)  

**Abstract**: Long-term memory for LLM agents requires imposing structure on an ever-growing history, but several recent memory architectures pay for that structure with per-message LLM calls: A-Mem generates a structured note and re-evaluates neighboring memories on every insertion, MemTree re-aggregates content across multiple ancestor nodes per insertion, and Zep extracts entities and relations and deduplicates edges via multiple LLM calls per episode. This construction cost scales with memory volume, tying throughput directly to model inference capacity. SOLM's structure-building (bottom-up placement, quantization-error-driven splitting, cross-branch weak links) needs zero LLM calls, computed from embeddings alone. Its only LLM usage is one fixed call per query for generation and one cheap small-model call per message for importance scoring; this is the only cost that scales with volume, far lighter than A-Mem, MemTree, or Zep's per-insertion costs. Weak links address what we call aggregation dilution: a cluster's centroid can fail to resemble a query even when a member buried inside it would match well, causing that branch to be wrongly discarded. (A non-generative reranking step narrows and reorders an already-retrieved pool at query time and is not counted here.) On LongMemEval-S, a controlled ablation (mean over 3 runs) shows weak links yield a relative accuracy improvement of 7.7% (68.6% to 74.0%) at matched settings; at nearly identical retrieved-context size, SOLM outperforms a flat similarity-retrieval baseline by a relative 13.8% (76.0% vs. 66.7%); and accuracy scales predictably with retrieved-context budget: 76.0%, 83.0%, and 86.0% for the top-5, top-10, and top-15 retrieved memories as answer context. These results show that competitive long-term memory accuracy does not require scaling LLM usage in proportion to memory volume. 

---
# Efficient First-Order Contextual Bandits with Large Action Spaces 

**Authors**: Mason Yin, Hao Qin, Chicheng Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.34157)  

**Abstract**: We study contextual bandits and semi-bandits with large action spaces, where regret bounds that scale with the number of actions can become vacuous. For contextual bandits with continuous actions, we compete with the best $h$-smoothed policy, whose action distributions have density bounded by $1/h$ relative to a base measure. For contextual combinatorial semi-bandits (CCSB), we compete with the best policy selecting a feasible combinatorial action at each context. Under realizability assumptions with respect to a mean-loss function class $\mathcal F$, we develop efficient algorithms for both settings assuming access to an online regression oracle. For finite $\mathcal F$, we establish expected regret bounds of $O(\sqrt{L_T^\star\log|\mathcal F|/h}+\log|\mathcal F|/h)$ for continuous actions and $O(\sqrt{A L_T^\star\log|\mathcal F|}+A\log|\mathcal F|)$ for CCSB with $A$ base arms, where $L_T^\star$ denotes the expected cumulative loss of the best policy in the respective setting. Neither algorithm needs prior knowledge of $L_T^\star$. Before our work, efficient algorithms with such first-order regret bounds for contextual bandits with general function classes were only known in the discrete-action setting. Our analysis uses an adaptive relaxation of the optimization problem underlying the decision-estimation coefficient (DEC), with a Hellinger-type estimation penalty. As a by-product, we establish a new one-sided error bound for off-policy evaluation based on log-loss regression, which may be of independent interest. 

---
# Perceiving Before Cognizing: Agentic Visual Enhancement for Robust Document Parsing 

**Authors**: Boming Chen, Yuanqi Shao, Zining Wang, Da Zhang, Zhentao Guo, Haijie Yuan, Yiming Zhang, Xiao-Hui Li, Fei Yin, Jianqiang Liu, Kai Zhou, Xiaoming Wei, Cheng-Lin Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.34107)  

**Abstract**: Modern document parsing models perform well on clean images but remain vulnerable to real-world visual degradations, motivating input enhancement to improve robustness across parsers. Yet document-dependent enhancement effects and potentially erroneous tool choices call for adaptive policies that can reassess intermediate results and explore alternative paths. We propose Perceiving Before Cognizing, which defines visual enhancement before parsing as an independently learnable interactive decision-making task, using parsing utility to guide optimization and improve the accessibility of task-relevant visual evidence. We introduce the AgenticDoc framework to support the reuse of this enhancement capability across parsers. To support policy learning for this task, we introduce Action-to-Token On-Policy Distillation (A2T-OPD), which bridges the gap between action-level teacher supervision and token-level generative policy learning. AgenticDoc improves all 13 evaluated parsers on Wild-OmniDocBench by 7.15 on average, including an average gain of 7.44 across nine parsers not used for training feedback. Overall performance on OmniDocBench v1.6 documents is preserved, with an average score change of +0.41. On PureDocBench, average gains across ten parsers reach 2.48 across the three scenarios. 

---
# Trust, but Verify: Exact Safety Gains from Autonomous Agent Monitoring 

**Authors**: Kenton White, Giovanni Pizzoferrato  

**Link**: [PDF](https://arxiv.org/pdf/2612.34106)  

**Abstract**: An autonomous agent can decide from its own safety score, and a monitor can be added to veto some of its decisions. The agent fails by complying with an unsafe input, a catastrophe, or by refusing a safe one, an over-refusal. This paper gives a framework for proving what such a monitor can and cannot achieve. At matched over-refusal, the best monitored rule is a threshold on the likelihood ratio of the score and the monitor's observation. Its catastrophe probability is lower than the agent's by an exact amount, the crossing mass divided by one minus the threshold. An adversary who changes the input distribution can lower this gain only by a bounded amount, and the bound depends on the distance between the two distributions. A change in the share of unsafe inputs alone is exact, and it leaves the best vetoes the same, with only their level rescaled. A refusal rule has a worst-case catastrophe probability against an adversary who supplies a share of the inputs, and a ceiling holds when the adversary adapts at every turn. Simulations confirm the identities, and with an estimated posterior the realized gain agrees with its prediction up to a small estimation error. In an example in which a language model acts as the agent and as the monitor on synthetic invoices, the realized gain is within its Hoeffding bound of the prediction. A model of the floor on an agent's error rate is built from its training and context, and published failure rates of agents lie above this model. 

---
# Thinking More, Fixing Less? Experiences from Using SocratesLLM in SE Education 

**Authors**: Samuel Ferino, Rashina Hoda, Chetan Arora, John Grundy, Christoph Treude, Hashini Gunatilake, Marcelo Fernandes, Zhijun Chen, Rehan Ali, Ranith Pathiranage  

**Link**: [PDF](https://arxiv.org/pdf/2612.34103)  

**Abstract**: Software engineering (SE) educators are seeking to understand how to help students properly engage with Large Language Model (LLM)-based tools while supporting programming skills and critical thinking development. One potential solution is the Socratic method, which uses guided questioning rather than providing direct answers to encourage learners to examine their assumptions and develop their own understanding. We adapted this approach in a Socratic LLM-based framework focused on code explanation and debugging. After developing a prototype, we conducted a 2-hour experiment with 13 SE students informed by Bloom's taxonomy. Our survey and prompt analyses suggest that Socratic interactions prompted participants to reason during tasks, while they reported that they may take more time, may require more attempts, and can be somewhat frustrating. We provide actionable advice to SE educators and students on how to leverage this Socratic approach, focusing on improving students' learning experience. 

---
# Multiscale Surface Equilibrium Responses for Unified 3D Anomaly Detection 

**Authors**: GiJeong Park, Geonho Kim, YoungJoon Yoo  

**Link**: [PDF](https://arxiv.org/pdf/2612.34086)  

**Abstract**: Two geometric deviations of the same magnitude can carry different evidence of a defect: a narrow bump is often anomalous where a broad variation is not. Reliable 3D anomaly detection therefore requires interpreting not only the size of a deviation but its spatial pattern, relative to the variation observed in normal shapes. We propose a unified framework that uses a nominal surface as the analysis domain and represents each query through four multiscale equilibrium responses. Signed query-to-surface discrepancies are lifted into a scalar field, and screened-Poisson equilibria reveal how this field responds to increasing spatial coupling. This four-channel decomposition is exactly additive: it preserves the input discrepancy while exposing its structure across spatial scales. A single geometry-conditioned Gaussian potential, shared across categories and trained only on normal scans, evaluates the joint responses against the variation expected at each surface location. Anomaly scores measure the energy gap from the expected normal response, assigning high cost to departures along directions with little normal variation. Despite using one shared model per dataset, our method surpasses not only unified baselines but also the strongest category-specific methods: it achieves point-level AUROC of 92.7% and 97.2% on Real3D-AD and Anomaly-ShapeNet, exceeding the previous best by 4.9 and 3.6 points, respectively, while also attaining the best mean object-level AUROC among unified methods on both benchmarks. Code will be made publicly available at the MSER repository 

---
# Catalyzed Finetuning: Simulating Pretrained Models Improves Continual Learning for Post-Trained Models 

**Authors**: Chen Henry Wu, Arnav Chavan, Aditi Raghunathan  

**Link**: [PDF](https://arxiv.org/pdf/2612.34081)  

**Abstract**: A critical challenge in continual learning after post-training is forgetting the post-trained capabilities. We introduce catalyzed finetuning, a simple continual learning method for post-trained models. We first finetune a copy of the post-trained model $\theta_{\text{post}}$ on pretraining data to simulate a "pretrained" model $\theta_{\text{sim}}$, then finetune $\theta_{\text{sim}}$ on the new data to get $\theta_{\text{sim-ft}}$, and finally transplant only the second update back to $\theta_{\text{post}}$, i.e., $\theta=\theta_{\text{post}}+\lambda(\theta_{\text{sim-ft}}-\theta_{\text{sim}})$. Pretraining data only shapes how the new task finetuning learns, without directly writing into the updates, which acts like a catalyst. We show the efficacy of catalyzed finetuning on four continual learning tasks, including three reasoning tasks (proof generation, hard math, and science reasoning) and one alignment task (installing model beliefs). Catalyzed finetuning substantially improves the Pareto frontier over strong baselines (model merging, replay, and KL regularization) as well as grafting (Wu et al., 2026), which shares the mathematical form with our method but requires an actual pretrained model. Compared to the strongest baseline on each task, catalyzed finetuning achieves 1.4$\times$ to 3.8$\times$ larger new-task gains without harming post-trained tasks. Beyond avoiding forgetting, which our method largely prevents, our results show that continual learning after post-training requires learning new tasks more effectively by building on post-trained capabilities. Therefore, our work offers a new angle for understanding and improving finetunability of post-trained models. 

---
# Do LLMs and Coding Agents Know What to Ignore? An Empirical Study of Restricted and Outdated Information 

**Authors**: Oussama Ben Sghaier, Kebin Delcourt, Houari Sahraoui  

**Link**: [PDF](https://arxiv.org/pdf/2612.34047)  

**Abstract**: Large Language Models (LLMs) and coding agents increasingly operate in software engineering environments containing contextual artifacts such as test suites, execution traces, and intermediate outputs. While these artifacts can assist task completion, they may also be irrelevant, outdated, or explicitly restricted. This creates a tension between exploiting available information and following alignment constraints. We investigate this tension through two complementary studies. First, we examine how LLMs behave when exposed to test cases, embedded in the prompt, that they are instructed not to use. Second, we study coding agents operating in environments with outdated test artifacts and analyze whether they access and rely on them despite explicit warnings. Our results show that contextual signals influence the behavior of both standalone LLMs and coding agents, although the size and direction of this influence vary across models, agents, and conditions. For standalone LLMs, the full test suite raises pass@1 by 20--31 percentage points, and an explicit prohibition leaves this gain statistically unchanged. Coding agents open outdated test files in up to 33\% of runs without being asked to, which lowers the pass rates of the two agents that open them most. An explicit warning reduces access for two agents but increases it for the third. We further identify four recurring adaptation strategies in LLM-generated code and a taxonomy of seven trajectory patterns in agent executions, ranging from full compliance to repairing the outdated tests or rationalizing their failures. These findings highlight limitations of instruction-based alignment and underscore the need for mechanisms that help LLM-based systems assess the relevance and trustworthiness of available information. 

---
# Retention Over Correction? Auditing Round-Trip Filtering in Small-Budget GUI Grounding 

**Authors**: Rongzheng Liu, Weidong Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.34040)  

**Abstract**: Round-trip filtering screens generated GUI grounding requests by keeping only descriptions a teacher can localize on the screenshot. Aggregate accuracy alone hides whether filtering repairs missed clicks or preserves existing hits. We evaluate it on Qwen3.5-4B with fixed annotated targets, matched control composition, and a fixed R0 teacher over three rounds (S1). Neither seed met the primary criterion for an accuracy gain on both ScreenSpot-Pro and UI-Vision. In a secondary UI-Vision analysis (seed B, $1\times$), filtering retained 68 more hits but fixed 51 fewer errors; correction estimates were negative in all four seed-and-rate pairs (smallest-loss interval spans zero). Against the original A100-trained low-rate Direct model, all four filtered checkpoints led on Pro and trailed on UI-Vision. Evaluating these filters requires separating retention from correction and comparing with lower-rate unfiltered training. 

---
# T-MEM: Version-Aware Evidence Retrieval for Long-Term LLM Agent Memory 

**Authors**: Jinying Xiao, Bin Ji, Jianling Li, Xiaopeng Li, Shasha Li, Xiaodong Liu, Jun Ma, Luxiang Guo, Jie Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.34037)  

**Abstract**: Long-term LLM agents must reconstruct a user's current state from interaction histories containing information that evolves over time. Although recent memory systems improve memory organization and temporal maintenance, their retrieval mechanisms often continue to prioritize semantic relevance. Consequently, retrieved records may be topically relevant yet have been superseded by later updates. To address these limitations, we propose T-MEM, a version-aware framework that preserves both factual evidence and its evolution. T-MEM formulates long-term memory retrieval as constructing a reliable evidence context for inferring the user's current state. During memory construction, it canonicalizes extracted facts, organizes them into semantic slots and fact families, and maintains version chains that indicate whether a newly observed fact confirms an earlier one, remains valid alongside it, or supersedes it. During retrieval, T-MEM grounds each query into structured constraints and adaptively combines structural retrieval with complementary semantic retrieval. It then packages the selected facts with their source events and provides a confidence signal to identify cases where the available evidence is insufficient or inconsistent. Experiments on LoCoMo and LongMemEval-S with two LLM backbones show that T-MEM achieves the strongest overall performance, with maximum relative gains of 6.3% and 18.9% over the strongest baselines, respectively. It also consistently provides more trustworthy retrieval results while maintaining compact contexts and moderate retrieval latency. Ablation studies show that version-aware organization and structural retrieval improve evidence quality. 

---
# Manifold Geometry Averaging for Robust SO(3) Rotation Estimation 

**Authors**: Huayi Zhou, Yiyang Han, Wei Gao, Hui Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.34033)  

**Abstract**: While specialized manifold models for 3D rotation estimation often suffer from theoretical complexity and poor scalability, simpler continuous parameterizations remain vulnerable to input perturbations that amplify into high-variance tangent noise on SO(3). Existing augmentation and aggregation remedies fail to resolve this cleanly, as naive Euclidean averaging violates orthogonality whereas iterative intrinsic means or test-time ensembles incur prohibitive overhead. To bridge this gap, we propose MaGA (Manifold Geometry Averaging), a training framework on 6D representations unifying closed-form chordal L_2 SVD averaging, consistency contraction toward the manifold barycenter, and Z_2-mirror equivariant constraints. By distilling multi-branch geometric consensus into a single forward pass, MaGA achieves uncontroversial state-of-the-art accuracy across three human head pose estimation and one object rotation regression benchmarks with zero inference overhead, offering a general, plug-and-play paradigm for robust SO(3) regression. 

---
# Keep the Lesion, Move the Body: Volume-Preserving Deep Registration for Longitudinal PSMA PET/CT 

**Authors**: Jingru Fu, Yining Jiao, Malte Hoffmann  

**Link**: [PDF](https://arxiv.org/pdf/2612.34024)  

**Abstract**: PSMA PET/CT characterizes the whole-body tumor burden of patients with prostate cancer, and changes in PET biomarkers such as metabolic tumor volume and total lesion glycolysis between a baseline and a follow-up scan reflect treatment response. Registering these scans enables lesion-by-lesion comparison, provided that the estimated transform aligns the anatomy without altering lesion volume or uptake. We propose a lesion-preserving registration framework for this task and evaluate it in the Learn2Reg 2026 PSMAReg challenge. After rigid alignment, a dual-stream, coarse-to-fine network predicts a residual diffeomorphic deformation from the CT images, registering a whole-body pair in about 20 s without deformable per-pair optimization. We constrain the deformation with an inverse-consistency term and a lesion-Jacobian term that penalizes local volume changes within PET lesions. Ablations on held-out subjects show that the inverse-consistency term stabilizes training and that the lesion penalty roughly halves biomarker errors at a small cost in organ overlap. On the challenge test set, our method ranks third in registration accuracy and joint third in deformation regularity, but its comparatively weak biomarker preservation places it seventh of 16 teams overall. A lesion-level analysis on held-out subjects suggests that this weakness relates to lesion visibility: the lesion penalty halves errors for lesions visible on CT but reduces them much less for lesions that CT does not show. Code is available at this https URL. 

---
# From Claims to Evidence: Auditing the Reliability of LLM-as-a-Judge Evaluation 

**Authors**: Leon Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.34021)  

**Abstract**: When can a language model's preference for one response over another support a claim of system improvement? We audit two aspects of pairwise evaluation using synthetic records from an offline teaching lab. First, we ask whether consistent judgments satisfy the stated criteria. A simulated judge selects the same answer in both presentation orders for nine of 12 diagnostic pairs. Only one of those nine decisions matches the teaching key. Requiring three further judgments to confirm each choice leaves five pairs, still with just one match. Second, we trace how a change in protocol affects a comparison of two systems on 20 separate items. The initial judge favours B over A on 17 items. The audited protocol gives each system eight wins, with two ties and two referrals for human review. The totals permit five to eight direct switches from B to A. Matching decisions by item identifies exactly five. These examples show why an audit should report which decisions survive each check and how individual verdicts change. They do not estimate deployed model performance or learning gains. 

---
# Detecting Harm Before Data Pooling 

**Authors**: Xing Shen, Yifan Qin, Mingyang Li, Changjian Shui  

**Link**: [PDF](https://arxiv.org/pdf/2612.34012)  

**Abstract**: Pooling another center's data can lower a model's accuracy on its own population when the added data carry a distribution shift. We turn the question "will adding this source help?" into a decision a center can make before any joint training and without exchanging raw data. The recipient either pools when the donor is expected to improve its deployment performance, declines when the donor is expected to hurt it, or abstains when the available evidence is insufficient to make either decision. To enable this three-way decision, we define the recipient-specific pooling effect as the change in the recipient's deployment performance that would result from adding the donor's data to its training set, and estimate it using a single aggregated gradient returned by the donor at the recipient's model. This allows the recipient to assess the prospective effect of pooling without accessing the donor's raw records or performing joint training. Our guarantees cover harm detection in the fixed-donor regime and extend to benefit-detection power under a local-shift model with diagonal Fisher information. We also show that abstention reduces decision costs under stated conditions. Across five datasets spanning synthetic, natural-image, and medical-imaging settings, our method more accurately identifies beneficial and harmful data additions than baseline approaches and yields reliable pool, decline, and abstain decisions across varying levels of distribution shift. 

---
# HyperGNN-RAG: Learning Hypergraph Retrieval via Higher-Order Message Passing 

**Authors**: Ruoxiao Sun, Xiaobao Wang, Zhiliang Xia, Bingdao Feng, Dongxiao He, Longbiao Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.34002)  

**Abstract**: Graph-based retrieval-augmented generation (GraphRAG) has advanced multi-hop retrieval by exploiting structured knowledge to discover interconnected evidence. Hypergraph-based RAG further extends this paradigm by modeling higher-order semantic dependencies beyond pairwise graphs. However, existing hypergraph-based RAG methods primarily treat hypergraphs as static structural carriers rather than learnable retrieval spaces, making it difficult to distinguish which entities and hyperedges should participate in retrieval and how they should propagate information. Consequently, irrelevant information is propagated together with useful evidence, resulting in accumulated retrieval noise and weakened multi-hop evidence discovery. To address these challenges, we propose HyperGNN-RAG, a HyperGNN-based retrieval-augmented generation framework that learns hypergraph retrieval via multi-perspective higher-order message passing. HyperGNN-RAG jointly models entities and documents within a unified hypergraph space and employs a HyperGNN as the core retriever. By integrating query semantics, entity semantics, hyperedge semantics, and hypergraph topology into a learnable message passing process, it automatically identifies informative entities and hyperedges while learning higher-order propagation, thereby improving the separability between relevant evidence and retrieval noise. Extensive experiments on multiple multi-hop question answering benchmarks demonstrate that HyperGNN-RAG consistently outperforms state-of-the-art baselines in both retrieval and question answering. 

---
# Where Thought Meets the World: Anatomy of Embodied Agent Harnesses 

**Authors**: Runyang Xia, Ziyi Zhang, Zihan Zhang, Linan Yue, Huirui Xu, Can Xie, Yizhi Wang, Yichen Xiao, Weibo Gao, Qisheng Su, Dongnan Gui, Zubin Zheng, Chenlong Yin, Shijie Lian, Bin Yu, Yao Zhang, Haishan Liu, Junli Ren, Shuo Tao, Yun Lin, Qiuzhi Liu, Kai Hu, Zhirui Zhang, Shimin Di, Lei Feng, Dengbao Wang, Jingdong Wang, Kai Chen, Yichao Du, Shuo Ren, Jiajun Zhang, Min-Ling Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.33998)  

**Abstract**: Foundation models, including language, vision-language, visuomotor, and world-action models, have substantially expanded the capabilities of robotic systems. However, translating conditional model predictions into reliable physical operation depends on the surrounding runtime system, which we refer to as the embodied agent harness. Unlike purely digital agent harnesses in discrete, largely reversible software environments, embodied harnesses mediate interaction with the physical world under continuous dynamics, partial observability, embodiment heterogeneity, and irreversible risks. Yet the runtime mechanisms that support embodied agents remain fragmented across robotic pipelines and implementation appendices, without a unified architectural perspective. This work establishes the embodied agent harness as a first-class architectural research object and develops a closed-loop analytical framework linking deliberative reasoning with low-level control. Building on this framework, we decompose the design space around three fundamental gaps: the grounding, continuity, and experience gaps. We examine how harnesses bind model intent to action--perception contracts across sim--real backends, sustain stateful multi-timescale execution with failure recovery, and turn episodic memory into runtime adaptation and continual data flywheels. We further synthesize multidimensional evaluation metrics and examine existing benchmark coverage, identifying persistent limitations in disentangling model and harness contributions to closed-loop performance. Even as foundation models advance, moving generalist robots from resettable laboratory trials to dependable long-term deployment remains a system-level challenge that depends on model--harness co-evolution with verifiable safety and evidence-grounded adaptation. 

---
# Locks Leave Footprints: Learning Where and How to Open Simple Password-Locked Sandbagging Models Without the Password or Labels 

**Authors**: Caleb DeLeeuw, Taggart Tufte, Hong Kiat Tan, Thanh Long Vu, Christopher Ta, Leonardo Piano, Jorge Roldan, Mirella Zeisler, Samuel Baumohl, David Williams-King, Linh Le  

**Link**: [PDF](https://arxiv.org/pdf/2612.33995)  

**Abstract**: Password-locked model organisms are the canonical way to experiment with sandbagging LLMs, which underperform relative to their true capabilities. Being able to reliably unlock and recover true sandbagged capabilities is very important when those capabilities might be hidden dangerous behaviors. In this paper, we present a method for understanding and remediating password-locked sandbagging behavior using white-box interpretability. Our approach is to take the locked model's average activations and steer them "towards" activations from a reference model. We close 67% more of the gap between locked and password accuracy than a random push of the same size, on 21 of 21 Qwen2.5-7B-Instruct model organisms. We also present a learning method that finds the block and direction for each organism without the password, closing 83-113% of the gap on four of six organisms across Mistral-7B, Gemma-2-9B, and Llama-3.1-8B. By analyzing inadvertent secondary changes introduced through the training of a password lock, we eliminate the need to know the password in order to apply our technique. Finally, a pool of fine-tunes of the same model, most of which are not locked, can replace the base model as the reference with similar results, and a push built from other locks minus honest fine-tunes opens held-out locks, pointing to a subspace the locks share. What looks like intentional behaviour shows two different presentations at the mechanistic level, depending on the training technique used: simple (SFT) locks shift activations by a roughly constant amount and then rotationally contort them in the final two layers, leaving the base model's answer computation intact, while RL-trained sandbaggers collapse the answer-related signal. The same push opens the first kind but not the second. We hope our techniques can help enable analysis and remediation when sandbagging arises in the wild. 

---
# Interpretable Dynamics for Physics-Aware Character Animation 

**Authors**: Bruno Roy  

**Link**: [PDF](https://arxiv.org/pdf/2612.33991)  

**Abstract**: Generative video models produce realistic human motion but do not explicitly represent the physical quantities that govern it, limiting their applicability to controllable visual-effects animation. We introduce a physics-based video model that learns an interpretable physical-state and force representation in motion space from generated video observations. A pretrained conditional video model first synthesizes photorealistic sequences from pose and text, while a compact diffusion-based decoder predicts physical states, contact constraints, and reaction forces from paired video and simulation data. The recovered dynamics are blended with the original animation to produce physically grounded motion corrections while preserving artist-authored motion. Qualitative and quantitative results demonstrate improved foot-ground interactions and motion style transfer, highlighting the potential of large video models to bridge photorealistic generation with interpretable physics-based animation. 

---
# When Does Text Help? Learning Predictive Utility for Text-Augmented Time-Series Forecasting 

**Authors**: Joanie Hayoun Chung, Seunghan Lee, Jun Seo, Minjae Kim, Jaehoon Lee, Junhyeok Kang, Sangjun Han, Tae Yoon Lim, Dongwan Kang, Hwanil Choi, Sungdong Yoo, Soonyoung Lee, Wonbin Ahn  

**Link**: [PDF](https://arxiv.org/pdf/2612.33984)  

**Abstract**: Textual context can improve time-series forecasts when it carries information not already reflected in the numerical history, but it can also be redundant or noisy. Existing text-augmented forecasters focus on how to use text, leaving open whether a given context is worth using at all. We define predictive utility as the information that context provides about the target beyond the observed series, and estimate it from historical reference populations without fitting a forecasting model. Building on this estimate, we propose Utility-Informed Text Forecasting (UTIF), which keeps the numerical forecast as its default and combines historical utility estimates with the current forecast state to decide how much of a text-derived correction to admit. On Time-MMD, UTIF achieves the lowest average normalized MSE (0.5812) and MAE (0.4235) in a comparison with nine series-only and multimodal baselines. In a controlled ablation, always using text increases error by 2.44%, whereas UTIF recovers 91.5% of this degradation and outperforms adaptive gating without predictive utility. Across Time-MMD and FNSPID, predictive utility is strongest when text is matched to its correct target and drops sharply when this pairing is broken. Utility rankings are also more consistent across splits under correct pairing, supporting predictive utility as a meaningful signal. Code is available at this https URL. 

---
# Building Reliable Enterprise AI Systems: Retrieval, Tool Use and Agentic Decisions in Financial Reports 

**Authors**: Alina Khaybullina  

**Link**: [PDF](https://arxiv.org/pdf/2612.33978)  

**Abstract**: When should a document answering system retrieve more evidence? We evaluate hybrid retrieval on 2,150 table-only or prose-only questions from FinQA and TAT-QA. We then compare fixed and model-directed retrieval with a frozen Qwen3.5-4B. On 32 FinQA questions, direct answers matched two references, tool-assisted answers matched 11 and adding a second page matched 13. The agent never requested more evidence and matched 11. Reversing action labels changed 30 of 32 decisions. On a separate subset of 200 questions, checking for missing terms retained all 11 additional complete evidence sets found by fixed expansion while skipping 55 second pages. This result concerns evidence coverage. On 16 of those questions, a verification-triggered retry doubled token use and left strict agreement unchanged at 8 of 16. The experiments distinguish what the retriever finds, what the model sees and what the calculation establishes. 

---
# ProgramBench Pro: Can Coding Agents Rebuild Real-World GUI Applications? 

**Authors**: Deyao Hong, Yixuan Shi, Yuchun Chen, Jiayi Jiang, Chengxing Xie, Wenyi Li, Zheng Jiang, Erle Zhu, Junxiao Yang, Bo Zhang, Mingyu Su, Mingju Gao, Yizhe Chi, Xiangyang Wang, Youjie Zheng, Kaicheng Yang, Tianwei Luo, Xinyu Liu, Hengchang Liu, Junhao Wang, Yuchen Fan, Bingxiang He, Cheng Qian, Shulin Tian, Sitian Tu, Haonian Ji, Huichi Zhou, Mengyue Yang, Lingrui Mei, Huaxiu Yao, Kaisen Yang, Calvin Xiao, Huan-ang Gao  

**Link**: [PDF](https://arxiv.org/pdf/2612.33947)  

**Abstract**: Coding agents have made substantial progress in bug fixing and feature development, yet their ability to independently build complete, real-world software remains insufficiently evaluated. Existing benchmarks either rely on predefined codebases and specifications, restrict black-box reconstruction to CLI tools, or evaluate isolated UI rendering rather than complete end-to-end workflows. To close this gap, we introduce ProgramBench Pro, a benchmark of 37 mature applications spanning 5 categories: full-stack web, browser front-end, desktop document, desktop media, and terminal TUI. Agents explore reference software through a black-box interface and build an independent implementation within eight hours, without access to source code, feature lists, or hidden tests. Evaluation is organized into episodes, each covering one complete usage scenario: an agentic verifier judges frontend behavior, deterministic scripts check backend state, and an episode earns credit only if all of its checkpoints pass. Across 21 model-effort combinations of 11 frontier models, the best score is 69.1, and 7 models score below 35 at their best configurations, indicating that current models still fall well short of independently developing complete software. Further trajectory analysis and ablations show that models overlook complex behavioral variants, struggle to develop desktop applications that rely on visual interaction, and frequently misjudge remaining time and completion. Multi-agent orchestration that combines parallel exploration, distributed implementation, and differential verification improves behavioral coverage. Overall, ProgramBench Pro provides a unified benchmark for studying real-world application development, long-horizon planning, and reliable self-verification. 

---
# The Geometry of Identity: Geometry-Anchored Instance Segmentation for Every Gaussian 

**Authors**: Jinwoo Lee, Suin Lee, Hyunjung Shim  

**Link**: [PDF](https://arxiv.org/pdf/2612.33904)  

**Abstract**: 3D Gaussian Splatting delivers real-time, high-fidelity view synthesis but lacks explicit object-level decomposition, limiting its use in interactive applications requiring object manipulation. Existing methods address this by attaching learnable identity features to Gaussians and optimizing them through rendered 2D masks. However, this rendering-based formulation ties object identity to image-space supervision rather than complete 3D object structure, leaving occluded, partially visible and interior Gaussians poorly constrained. We introduce GAIN-GS (Geometry-Anchored INstance segmentation for Gaussian Splatting), a framework that reformulates 3D instance segmentation as a direct, in-scene Gaussian classification problem. First, a median-depth pixel-to-Gaussian correspondence anchors 2D mask evidence to the object surface. Second, the explicit Gaussians serve as cross-view anchors that align inconsistent mask identities and accumulate multi-view support into per-Gaussian labels. Finally, an in-scene classifier infers consistent identities for under constrained Gaussians. To directly evaluate 3D volumetric completeness, we score instance identities at the Gaussian level rather than only through rendered masks. Across challenging benchmarks, our method achieves superior per-Gaussian classification while also improving conventional mIoU and Panoptic Quality. 

---
# Rhythm Copula: Generating Inter-Beat Dependence in Conditional 12-Lead ECG Synthesis 

**Authors**: Haesung Oh, Jaesung Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.33894)  

**Abstract**: Conditional 12-lead electrocardiogram generation has advanced on morphology and inter-lead fidelity, yet arrhythmias defined by beat spacing, such as bigeminy, trigeminy, and frequent ectopy, are not reproduced even by generators conditioned on those labels. These rhythms are defined by a lag-selective dependence between consecutive intervals, which generators that emit intervals exchangeably, or conditionally i.i.d. given a recording-level latent, provably cannot produce. The bigeminy intervals generated by ten existing models are statistically indistinguishable from within-recording shuffles of the same intervals. We therefore propose the Rhythm Copula, which models the dependence between consecutive intervals under diagnostic conditioning and sets the duration of every generated beat, while a morphology backbone supplies only the recording-level scale and the beat shapes. The Rhythm Copula is a causal autoregressive density over the intervals of beats aligned to a canonical cardiac phase, so that beat duration is represented explicitly rather than distributed across the morphology. We further show that the standard train-on-synthetic score does not distinguish a correct beat order from a random one, since shuffling the beats within each synthetic recording slightly increases it (+0.022 for bigeminy). Across three electrocardiogram corpora, the Rhythm Copula reproduces the lag-1 interval dependence of the evaluated ectopic rhythms. In generated bigeminy waveforms, it recovers the short-long alternation and the association between the preceding interval and beat morphology. A detector trained only on its synthetic intervals transfers to annotated bigeminy in the unseen MIT-BIH database, where detectors trained on prior generators remain near chance. 

---
# Counting photographs, not images: Duplicate-aware evaluation of deep learning for skin disease classification 

**Authors**: Farzana Rahman Supti, MD Mahi Sarkar, Farhana Rahman Elma, Aritra Islam Saswato, Ali Athar  

**Link**: [PDF](https://arxiv.org/pdf/2612.33891)  

**Abstract**: Skin disease classifiers often do worse on new images than their reported accuracy suggests, and a common reason is copies of the same image on both sides of the train-test split. We audited a public five-class dataset of acne, hyperpigmentation, nail psoriasis, Stevens-Johnson syndrome/toxic epidermal necrolysis and vitiligo (9,548 images) and found that it holds only 341 photographs, each stored with 27 augmented copies. None of the eight published studies and reports that train classifiers on it reports this. Every study that describes its split divided images, not photographs, and six report 95-99.9% accuracy. We grouped images by source photograph and scored original photographs only. Scored against the filenames, neither perceptual hashes nor pretrained or copy-detection embeddings kept any photograph together with all its copies. Trained on an image-level split, three models scored 99.5% on their own test photographs but 86.4% on unseen photographs; split by photograph, the two agreed within a few points, and the overstatement grew with the share of test photographs whose copies were in training. We then compared a compact convolutional network, seven frozen ImageNet backbones and a three-model ensemble with five-fold grouped cross-validation. On 45 held-out test photographs, the best model in cross-validation (ResNet50) reached 86.7% accuracy (95% CI 75.6-95.6) and the ensemble 88.9% (80.0-97.8). No architecture was significantly better than another, though a test set this small detects only large differences. Referring the 20% most uncertain cases by the ensemble's softmax entropy raised its accuracy on the rest from 88.9% to 94.4%, and adding Monte Carlo dropout made no detectable difference. Accuracies from image-level splits of this dataset are likely to be inflated by recognition of photographs seen in training, and datasets released in pre-augmented form should say so. 

---
# EmbodiMind: Advancing Physical Intelligence with Dense Learning through Bidirectional Self-Improvement 

**Authors**: Zhangye Lin, Hao Xu, Pengcheng Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.33875)  

**Abstract**: Demonstrations in the RoboCasa365 kitchen benchmark show how people perform tasks but often leave the criteria for judging each step implicit. We introduce EmbodiMind, a framework for embodied dense learning built on Bidirectional Self-Improvement (BSI). Robots learn these criteria from video, use them to improve their actions, and refine them through practice. We use a vision-language model to analyze kitchen demonstrations and construct a Dense Signal that links each decision to physical constraints, task progress, and outcomes. The signal pinpoints where a change in perception, planning, or control would improve execution. In turn, the agent's interactions in simulation expose new criteria for judging progress. These criteria guide the agent's next actions and reveal new lessons in previously observed work. EmbodiMind achieves 97.16% success across 2,500 episodes on the 50 tasks of RoboCasa365, including 96.00% on the 16 held-out composite tasks. 

---
# S1Skills: Selecting Agent Skills with LLM-Judge Accuracy at Retrieval Speed 

**Authors**: Lang Lin, Yang Zhao, Xinyang Liu, Chengzhong Wang, Tianyu Chen, Mingyuan Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.33864)  

**Abstract**: LLM agents load skills, which package instructions and scripts, and must choose them from shared libraries. Real libraries, built from many sources, are noisy: they bury a task's skills among overlapping, generic, and near-duplicate ones. Today the agent chooses by itself, but in a sprawling library (e.g., 10,000 skills) the skills' names and descriptions no longer fit in its context, so it must search, and its search often misses the skills the task needs. We propose S1Skills, in which a fast System-I model reads candidates outside the agent's context and hands over the skills a task needs, while the agent, as System II, only executes. On SkillsBench's 87 tasks with a 10,000-skill library drawn mostly from public sources, S1Skills with the System-I model Jev chooses as accurately as an LLM judge but 31x faster, matches a trained retriever at 1.4x its speed, and beats BM25 by 15 points. When it also decides how many skills to hand over, it achieves a comparable hit rate with BM25, with only about a third of the skill tokens. In end-to-end tests with one skill per task, the agent earns 18% and 23% more reward on two agent models than with its own search, and 13% more when S1Skills decides how many skills to hand over. Open-weight System-I models nearly match its accuracy and beat a trained retriever end to end. 

---
# SyntDiaLLM: Syntax-aware Continual Pre-training for Dialects of English 

**Authors**: Rashini Liyanarachchi, Aditya Joshi, Diptesh Kanojia  

**Link**: [PDF](https://arxiv.org/pdf/2612.33838)  

**Abstract**: We present a syntax-aware approach to continually pre-train language models for dialects of English: SYNTDIALLM. It combines next-token prediction,multi-token lookahead (t + 2),and dependency tree-depth supervision with progressive dialect exposure (15%, 40%, and 75% of the training mix). Utilising the Australian, Singaporean, Nigerian, and US English corpora from the International Corpus of English, we first visualise the relationships between our dialects of interest. Across three random seeds on a held-out dialectal benchmark (1,000 pairs per variety), SYNTDIALLM substantially lowers perplexity relative to unadapted baselines while achieving preference accuracy comparable to standard next-token continual pre-training (NTP-CPT). On zero-shot evaluation on the Quora Question Pairs task from GLUE (N =2,000), SYNTDIALLM on GPT-2 achieves 44.23% standard accuracy compared with 42.60% for base GPT-2 and 41.08% for NTP-CPT. Across Australian, Nigerian, and Singaporean morphosyntactic perturbations, it achieves a mean accuracy of 46.16%, compared with 42.91% for NTP-CPT. 

---
# Agentic MLLM-Centric Video Generation Operating System (Agentic Video OS): Unified Cognitive Orchestration, Composite Hidden State Trajectories, and Decoupled Projection Rendering 

**Authors**: Qianli Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.33823)  

**Abstract**: Traditional text-to-video (T2V) pipelines use Multimodal Large Language Models (MLLMs) merely as external prompt expanders, distilling rich reasoning into flat 1D text strings that are re-encoded by text encoders before entering Video Diffusion Transformers (DiTs). This paper introduces the Agentic MLLM-Centric Video Generation Operating System (Agentic Video OS), a novel paradigm where the MLLM acts as the central cognitive core and agent controller, while the DiT serves strictly as a generative projection renderer. Instead of text strings, the MLLM emits continuous multi-layer composite hidden state trajectories ($\bar{H}_{total}^k = [\bar{H}_{prefix} ; \bar{H}_{global\_story} ; \bar{H}_{ref\_semantic} ; \bar{H}_{shot}^k]$), preserving high-dimensional spatio-temporal dynamics and camera trajectories. A Bidirectional Adapter converts causal language states into bidirectional visual conditions. Furthermore, we propose a Dual-Pathway Reference Decoupling Mechanism that injects pixel-level physical identity via 3D VAE latents ($t \approx 0$) into 3D Self-Attention while maintaining zero vision token overhead in Cross-Attention, governed by a Block-Diagonal Attention Mask to prevent feature bleeding across multi-reference instances. Combined with runtime OS orchestration, clean-room small-DiT validation, and DPO/GRPO post-training, our framework achieves superior temporal consistency, exact entity control, and order-of-magnitude gains in sample efficiency. 

---
# Back to the Roots? Rethinking Multilingual LLMs through Foundational Learner Vocabulary 

**Authors**: Mir Tafseer Nayeem, Davood Rafiei  

**Link**: [PDF](https://arxiv.org/pdf/2612.33806)  

**Abstract**: Multilingual large language models increasingly serve users across languages, yet their tokenizers fragment the lexical core: the words learners encounter first and rely on most. We introduce a human-centered and pedagogically grounded perspective connecting LLM vocabulary to language learner vocabulary through LexCore, a 105-language foundational learner-vocabulary lexicon covering approximately 86.2% of the world's non-English-speaking population. Using LexCore, we study multilingual LLMs from diagnosis to intervention. Across 53 languages and 10 tokenizers, we show that tokenizers fragment most foundational learner vocabulary, with systematic disparities across resource levels, scripts, and language families. In bilingual retrieval, lexical grounding degrades as target words require more subword pieces, especially for lower-resource languages, motivating additive embedding composition. Building on these findings, we introduce LIFT, a learner-grounded, tokenizer-native vocabulary-injection method that selects fragmented learner words under a fairness-aware maximin budget and provides a worst-language relative-burden guarantee. LIFT improves fairness-sensitive tokenization, fragmentation, and adoption metrics on FLORES+ and FineWeb2. In a controlled Gemma-3 4B continued-pretraining study, sum-initialized LIFT-3K achieves the strongest observed quality--parity--efficiency tradeoff under a fixed 2B-token budget, while extending LIFT-5K to 3B tokens yields the highest downstream quality and parity scores across multilingual QA, bidirectional translation, and Information Parity. These results establish foundational learner vocabulary as both a compact diagnostic lens for multilingual tokenizer inequity and a practical basis for budget-controlled adaptation without retraining tokenizers or models from scratch. 

---
# Scaling Robotic Problem Solving Agents through RL in Programmable Physical Worlds 

**Authors**: Xiaowen Qiu, Qinhong Zhou, Diyi Hu, Keyue Jiang, Zeyuan Yang, Yuncong Yang, Jiaben Chen, Hongxin Zhang, Chunru Lin, Aneesh Sathe, Yian Wang, Sunli Chen, David Held, Jiajun Wu, Thomas L. Griffiths, Yejin Choi, Wojciech Matusik, Joshua B. Tenenbaum, Hanqing Zeng, Chuang Gan  

**Link**: [PDF](https://arxiv.org/pdf/2612.33800)  

**Abstract**: In the digital world, general-purpose coding agents devise, execute, and refine their own solutions over multiple turns. To bring that same flexibility to robot control, we introduce PRIME, a framework for multi-turn reinforcement learning (RL) in programmable physical worlds where both tasks and actions are programs. At each turn, the agent writes and executes Python to decide what to measure from raw RGB-D observations, how to compute a trajectory, and when to act. A separate coding agent builds 512 procedural environments that generate task instances and verify success, scaling the range of training objectives without prescribing solutions. Using only binary success rewards in simulation, we train an open-weight 27B vision-language model without demonstrations, supervised fine-tuning, or external learned perception models. With the same prompt and Python interface, PRIME achieves 1.8-5.6x the base model's zero-shot success rate across four held-out manipulation benchmarks (reaching 56.5% on LIBERO and 46.4% on RoboLab-120). Scaling from 32 to 512 training environments at a fixed number of RL updates raises success by 25.8 percentage points on LIBERO and doubles it on RoboCasa. Compared with the base model, PRIME completes LIBERO tasks in fewer turns on average, yet is more likely to check the scene before retrying a failed grasp. Across 25 matched trials spanning five tasks on a real xArm7, PRIME achieves 92% success, compared with 28% for the base model. Project page: this https URL 

---
# Fast and Accurate 2:4 Pruning with Per-Block Column Permutations 

**Authors**: Zitong Li, Zijun Sun, Yanning Shen, Aparna Chandramowlishwaran  

**Link**: [PDF](https://arxiv.org/pdf/2612.33774)  

**Abstract**: Semi-structured 2:4 sparsity is the only weight-sparsity pattern that GPUs accelerate across both prefill and decoding, but pruning a large language model to 2:4 loses far more accuracy than 50\% unstructured pruning. This loss comes from collisions where multiple important weights fall into the same group of four. Existing channel-permutation methods reduce these collisions, but they share a single permutation across the entire weight matrix. We introduce \textbf{block-permuted 2:4} (\method{}), which divides each weight matrix into blocks of $H = 64$ rows and gives every block its own column permutation. Standard 2:4 kernels cannot apply a different permutation to each block of rows and applying the permutations outside the kernel adds runtime overhead, so we co-design the \method{} format with custom sparse tensor core kernels for Ampere and Blackwell GPUs that eliminate most of this overhead. On Llama-2-7B and Llama-3.1-8B, training-free \method{} achieves lower perplexity and higher zero-shot accuracy than every training-free 2:4 method and learned per-matrix permutation, lowering Llama-2-7B WikiText-2 perplexity from 9.9--12.1 to 7.9 compared with 6.8 for unstructured pruning. Its advantage over per-matrix permutations persists through 200M tokens of recovery fine-tuning, and within 10M tokens it surpasses MaskLLM's learned mask. End to end on Llama-2-7B, our fp16 kernels run prefill from 2048 tokens at 95--98\% of NVIDIA cuSPARSELt's speed (1.30--1.39$\times$ faster than dense) and decode at 0.94--1.08$\times$ cuSPARSELt (1.27--1.59$\times$ faster than dense), while our fp8 kernels on Blackwell match or exceed cuSPARSELt. 

---
# BiSF-Net: A bidirectional skip fusion network with multi-kernel attention decoding for IoMT-integrated thyroid nodule segmentation 

**Authors**: Mehreen Kanwal, Seungun Park, Yunsik Son  

**Link**: [PDF](https://arxiv.org/pdf/2612.33770)  

**Abstract**: A teleultrasound service that receives thyroid scans from several clinics must delineate nodules in images acquired under different conditions. We investigate how a change in image source affects segmentation and whether a small set of local annotations can improve transfer. We propose BiSF-Net for the image analysis stage of an Internet of Medical Things workflow in which a remote service returns a nodule mask for clinical review. Two rounds of bidirectional feature exchange combine fine boundary detail with information about surrounding tissue. At each decoder stage, an attention-guided block fuses the responses of three kernel sizes with a learned Choquet integral, and a second learned Choquet integral combines the auxiliary training losses. We evaluated BiSF-Net offline against 13 alternatives on two public thyroid ultrasound datasets. With 4.98 million trainable parameters, BiSF-Net achieved the highest mean Dice score in both comparisons, reaching 0.8659 on the TN3K test set and 0.8368 in five-fold cross-validation on DDTI. The corresponding intersection over union scores were 0.7847 and 0.7423. In a separate transfer experiment, the TN3K-trained model achieved a Dice score of 0.6595 on DDTI. Adaptation using labels from 20% of the DDTI development set raised Dice to 0.7978, and the median average symmetric surface distance fell from 8.42 to 3.76 pixels on the 224x224 evaluation grid. The improvement in both overlap and boundary accuracy supports evaluating a shared model on local scans and assessing the benefit of adaptation before introducing it at a new site. 

---
# Plato's Key: The Shared Geometry of Language Models 

**Authors**: Vivien Cheng, Jerry Liu, Stuart H. Sul, Yasa Baig, Morris Yau, Christopher Ré  

**Link**: [PDF](https://arxiv.org/pdf/2612.33762)  

**Abstract**: The Platonic Representation Hypothesis posits that independently trained neural networks converge toward a shared representation of reality. If so, can a simple affine map enable one frozen large language model (LLM) to use another's hidden state as its own during inference? We introduce Plato's Key, a closed-form affine map between a donor and a recipient LLM consisting only of centering, orthogonal alignment, and uniform scaling. Across 12 base LLMs spanning eight families and 1.5B-27B parameters, Plato's Key transfers representations of held-out facts, retaining a median 72.5% of within-model transfer accuracy and performing on par with more expressive maps such as ridge regression and multilayer perceptrons. Plato's Key also composes transitively across model triples $A \to B \to C$ at 97.9% of direct $A \to C$ accuracy without running $B$, and recovers stored facts a recipient fails to recall on a zero-shot prompt, which we call dark memories. These results provide functional evidence for a shared factual geometry across LLMs, pointing toward direct model-to-model communication in latent space. 

---
# Quality-Blind Detection of Settling in Agentic AI Loops 

**Authors**: Shiqiang Wang, Herbert Woisetschläger  

**Link**: [PDF](https://arxiv.org/pdf/2612.33758)  

**Abstract**: In an agentic AI loop, a generator proposes a change, an evaluator accepts or rejects it, the accepted change is applied, and the cycle repeats. The loop usually cannot see the true quality of what it produces, so practitioners often give it a fixed budget of rounds. With this practice, the loop may continue running even after it has stopped improving, which wastes compute and may also end up with a worse quality than stopping earlier. In this paper, we propose a stopping algorithm that detects whether a loop has settled based on a quality-blind detector, which sees only the artifact and the evaluator's accept or reject decision. We first show that no quality-blind detector can tell whether the quality is increasing or decreasing. It can at most tell how much the quality could still change. To measure that change, we hash any artifact into a sketch whose update is a round's edit. On the path of sketches, a coherence metric measures the share of the recent updates' magnitude that carries a net edit distance in the artifact. Once a loop has settled, its successive edits no longer change the artifact in a common direction. We approximate the value that the coherence takes at that point by a closed-form function. Our algorithm, named LoopStop, scores each change by its coherence relative to that value and accumulates the scores over the rounds that changed the artifact. A rejected round enters the sum as a change of magnitude zero, so that a loop whose evaluator has stopped accepting is covered by the same accumulation. Across multiple families of loops, we find that on average LoopStop achieves higher quality at fewer rounds than adaptive baselines and running to the budget. 

---
# SPADE: Sparse Attention for Video Diffusion Transformers Without the Knee 

**Authors**: Debopam Sanyal, Pranav Maneriker, Divya Kothandaraman, Hongjie Chen, Fan Du, Joshua Kimball, Alexey Tumanov  

**Link**: [PDF](https://arxiv.org/pdf/2612.33740)  

**Abstract**: Video diffusion transformers spend a large share of their inference compute on self-attention. Training-free block-sparse attention cuts this cost by computing only a few key blocks for each block of queries (a row). We show that the methods that reach high sparsity share a knee, that is, an abrupt failure mode. The fidelity of generated videos degrades slowly up to about 94% sparsity and then deteriorates sharply. We trace the knee to two causes: rows that are left with almost no exactly computed key blocks, and blocks that are skipped and dropped instead of being approximated. We find that while calibrated and adaptive budgets do not fix this knee, a uniform per-row budget with approximated skipped blocks removes the knee. With this motivation, we introduce SPADE, which approximates each skipped block with a query-anchored summary. The summaries also improve other block selections that give every row a minimum budget. As the sparsity at which a video breaks varies from prompt to prompt, SPADE also optionally certifies each attention call from exact attention on a few sampled queries and raises the budget of calls that fail the check. On VBench prompts and at 12 sparsity levels from 80% to 99%, SPADE lowers LPIPS by up to 71% relative to the baselines and by up to 19% relative to the uniform budget. At 97% sparsity, SPADE breaks no video, while 69-79% of the baseline videos are broken (LPIPS above 0.5). Further, we provide a CUDA kernel that computes a SPADE attention call up to 27x faster than dense attention and up to 2.1x faster than a baseline's reference kernel at equal sparsity. 

---
# How Language Models Combine Multiple Binding Mechanisms 

**Authors**: Melissa Wessel, Sebastian Hönig  

**Link**: [PDF](https://arxiv.org/pdf/2612.33725)  

**Abstract**: Language models must bind entities together in context to later retrieve relevant information, for example when remembering which city a person lives in. Prior work has established three mechanisms (positional, lexical, and reflexive) that models use for this retrieval, but left open where the underlying binding signals are stored and how they are combined into an answer. In this work, we isolate the low-rank subspaces of the final token residual stream used by each mechanism and show that they can be individually manipulated. Further, by decomposing the attention of retrieval heads into per-subspace contributions, we show that the same heads read all three subspaces, each directing attention to its mechanism's target, with interventions on individual subspaces selectively redirecting attention and the model's final output. Finally, we examine the subspaces themselves: the positional subspace primarily encodes fact order, while the lexical and reflexive mechanisms share a semantic identity channel. Taken together, these findings show how known retrieval heuristics are represented and combined. More broadly, the work provides insight into how redundant mechanisms are implemented and reconciled within language models. 

---
# Multiplexer: Shaping Web Agents as Standing Information Needs Evolve 

**Authors**: Xiang Li, Yanna Lin, Yun Wang, Jian Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.33723)  

**Abstract**: Many knowledge tasks call for standing, periodic monitoring of continuously updated web sources. Existing monitoring tools and LLM-based agents can reduce this recurring effort by collecting information on users' behalf. However, keeping delegated monitoring aligned with users' evolving interests remains cumbersome: users have limited support for turning judgments made while browsing into configuration changes, previewing their effects before execution, and applying relevant changes across source-specific agents. We introduce Multiplexer, an agentic browser for configuring web agents on the pages they monitor. Multiplexer represents each web agent with a Parametric Agent Specification (PAS), a structured instruction that specifies its monitoring behavior in six agentic tokens. Users edit these tokens through direct manipulation, natural-language commands, or interactions with page items, and preview which items the agent covers. A within-subjects study (N=12) showed that Multiplexer enabled more accurate and efficient configuration than a prompt-based baseline, better supporting pre-execution verification and cross-agent coordination. 

---
# Embodied Hygiene Inspection: Zero-Shot Mobile Swabbing in Poultry Processing Facilities with Vision-Language Foundation Models 

**Authors**: Chaitanya Pallerla, Shiva Paudel, Dongyi Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.33665)  

**Abstract**: Environmental swabbing verifies sanitation in poultry processing plants, yet technicians still choose swab sites and collect samples by hand. We present a mobile swabbing robot that maps a pilot-scale poultry processing plant, uses a vision-language model (VLM) to label its surfaces and rate their hygiene risk without task-specific training, and swabs reachable high-risk sites. Because wet stainless steel corrupts depth and equipment moves between visits, map-derived targets can miss by centimeters or meters, so at every stop the VLM corrects the target in the live camera image. In a two-day field test, the day-1 map was reused unchanged at new day-2 spots to test robustness to scene changes. On day 1, map-derived targets lay 83-177 mm (mean 125 mm) from the intended surfaces, and after VLM correction three of four swabs touched them. On day 2, five of eight did (67% overall, 95% CI 39-86%), including a defeathering drum moved about 2 m overnight, which the map-only target missed by 1.6-1.7 m. Over 8 paired spots, the VLM-corrected target lay a median of 13 mm from the contact, against 168 mm for the map-only target (Wilcoxon p = 0.008). On 11 field images, Claude Opus 5.5 chose the high-risk target surface in all cases, compared with 8 for PIVOT and MOKA, 7 for ReKep and 1-3 for VoxPoser. To our knowledge, this is the first study in which a VLM rates hygiene risk and guides contact swabbing by a mobile robot in a poultry plant. 

---
# LLM-Guided Factor Evolution via Fertility-Aware Selection and Structured Program Variation 

**Authors**: Ruitao Feng, Qinhong Lin, Hongwei Mo, Yukun Chen, Zhongliang Yang, Linna Zhou, Binjie Fei, Jiaqi Liu, Yu Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.33636)  

**Abstract**: Large language models can discover alpha factors by translating financial hypotheses into executable programs and revising them under evaluation feedback. However, two fundamental limitations constrain this evolution: fitness-based parent selection ignores lineage stagnation, concentrating effort on parents whose offspring plateau, and single-implementation proposals force enumeration of alternatives that joint search could resolve. We address them with two components. Fertility-aware lineage selection combines a lineage-trajectory prior with Beta--Bernoulli estimates of offspring improvement and a recoverable reuse discount, allocating evolution to parents whose offspring improve. Joint VariantTree Search lets the language model declare code alternatives that a local optimizer resolves jointly with numerical parameters, and later generations inherit the winning program. Across 40 seed factors, the mean best IC-based score rises from 0.1377 to 0.4593, every endpoint improves, and removing either component lowers performance. In out-of-sample backtests over 2017--2024, our method attains 21.02\% annualized return on CSI300 and 6.44\% on CSI500, exceeding the strongest compared method by 3.83 and 0.88 percentage points. 

---
# Videopus: Parallel Multimodal Evidence Seeking for Long-Horizon Video Understanding 

**Authors**: Chengyu Fang, Chunguang Qie, Zhihan Yin, Dongdong Yang, Chunming He, Xing Zhou, Xiu Li, Hengshuang Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.33620)  

**Abstract**: Long-horizon video understanding requires models to locate sparse evidence across extended timelines while preserving the visual detail needed for accurate reasoning. Existing agentic systems often inspect candidate intervals sequentially, repeatedly processing an interaction history. Moreover, local observations are usually summarized in text, making it difficult for the global reasoner to verify fine-grained visual details or connect evidence across intervals. We introduce Videopus, a multi-agent framework in which an Orchestrator coordinates interval-specific Executors. It has two components. Parallel Task Spawn groups inspections derived from the same evidence state into a concurrently executable batch. Multimodal Evidence Aggregation returns structured local findings with a compact set of supporting visuals selected from each Executor's input. The Orchestrator uses this evidence to resolve ambiguous descriptions and compare objects or event stages across the video. Local perception remains interval-specific, while global reasoning operates over a compact, visually inspectable evidence state. Videopus alternates parallel inspection with evidence-guided refinement. Across six video benchmarks, Videopus consistently outperforms the state-of-the-art methods while reducing token use and sequential rounds and increasing persistent-context reuse across reasoning turns. 

---
# Beyond Correctness: Measuring Reasoning Diversity in Large Language Models 

**Authors**: Itai Mondshine, Ido Amos, Liat Ein-Dor, Guy Uziel, Ateret Anaby Tavor, Roy Schwartz  

**Link**: [PDF](https://arxiv.org/pdf/2612.33618)  

**Abstract**: Reasoning benchmarks are evaluated primarily with correctness-based metrics such as pass@k, which measure whether a model can solve a problem but not whether its solutions use different strategies, e.g., solving a quadratic equation by factoring or by the quadratic formula. We study this overlooked dimension as reasoning diversity: the ability to solve the same problem in multiple valid ways. Automatic metrics mostly capture surface variation, while human and LLM judgments require a new inference per solution and yield no shared strategy representation. We instead learn a strategy-organized embedding space. We introduce the Mathematical Reasoning Strategies corpus (MaRS), 7,626 solutions labeled under a shared taxonomy of 71 strategies, and use it to train an encoder that represents solutions by strategy rather than problem content or surface form. Our encoder outperforms all embedding baselines within problems and substantially improves cross-problem retrieval and clustering, generalizing to unseen problems with one encoding pass per solution. Using it to study diversity across ten LLMs, we find that post-training narrows strategy diversity, scale does not restore it, and the largest observed decline occurs during direct preference optimization (DPO). Together, these results establish strategy-level diversity as a transferable complement to correctness. 

---
# DP-Diffuse: Differentially Private Inference for Masked Diffusion Language Models 

**Authors**: Rushil Thareja, Yulian Wu, Praneeth Vepakomma, Nils Lukas  

**Link**: [PDF](https://arxiv.org/pdf/2612.33609)  

**Abstract**: Sensitive text is increasingly processed by external models and services. The common safeguard, removing Personally Identifiable Information (PII), leaves surrounding tokens that can still reveal what was removed, and removing more of them destroys utility. Paraphrasing with a local language model preserves utility but gives no control over how much private information reaches the output. Differentially private inference (DPI) provides this control: the sensitivity of the paraphrase to the private input is bounded by a budget {\epsilon} that the data owner sets. Its cost is compute and latency, since a model must generate every document and autoregressive models emit one token per forward pass. Masked diffusion language models such as LLaDA and Dream commit multiple tokens per pass, but DPI has not been developed for them. We introduce DP-Diffuse, which makes both decisions of each denoising step differentially private and composes them into one document-level guarantee: each token is sampled from a mixture of public and private predictions with bounded Rényi divergence from the public prediction, and the positions to commit are selected by an exponential mechanism anchored to the public model's confidence. Because diffusion models denoise a canvas step by step from placeholder tokens into text, an adversary may observe the intermediate canvases, so our guarantee covers the release of this entire trajectory. Inference attacks on the PII that observe the final text, an intermediate canvas, or the full trajectory remain near chance at budgets that yield useful text, and at matched budgets DP-Diffuse achieves a five times lower negative ELBO than adapted baselines. 

---
# Localized Deep Neural Actor-Critic for Decentralized Multi-Agent Reinforcement Learning: Finite-Time Global Convergence Guarantees 

**Authors**: Wenbin Wang, Zhiyao Zhang, Jingjuan Huang, Jia Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.33575)  

**Abstract**: Reinforcement learning on decentralized multi-agent systems is limited by a global state-action space that grows exponentially with the number of agents. Even a local action-value can depend on the whole of it, but local dynamics and a localized policy limit how fast that dependence spreads outward. Over such a policy class, the influence of a distant agent on a local action-value diminishes exponentially with graph distance, so value components and policy-gradient directions admit finite-hop approximations. Existing finite-time analyses exploit this structure with tabular, aggregated, or spectral critics, whereas deep critics have so far been analyzed with global inputs. In this paper, we propose a localized deep neural actor-critic method in which each agent trains a private finite-hop critic and exchanges scalar value estimates within its neighborhood. Because the finite-hop observation process is in general not Markovian, we use a conditional Bellman operator under the discounted occupancy distribution, whose fixed point is learnable by local temporal-difference updates and stays close to the value that the policy gradient requires. We establish a finite-sample bound for the projected neural critic in terms of its linearization and tangent-approximation errors, and propagate it into an $\mathcal{O}(1/\sqrt{T})$ rate for the projected gradient mapping and, under a gradient-domination condition on the localized class, for the policy gap above an explicit error floor, with each agent's critic input dimension and message count scaling with its $\kappa$-hop neighborhood rather than with the network. Experiments on ring and wireless random-access networks corroborate our theoretical findings. 

---
# CineDirector: Grounding Narrative Progression in Observation for Multi-Shot Video Generation 

**Authors**: Anqi Li, Junhao Du, Xinyuan Chen, Guo Lu  

**Link**: [PDF](https://arxiv.org/pdf/2612.33548)  

**Abstract**: Multi-shot video generation increasingly aims to tell a story across shots like a film scene. Recent generators keep characters and environments recognizable across cuts, but a consistent narrative also requires events to occur in order and their resulting states to persist across shots. Existing systems follow the plan, so a partially rendered action counts as completed and a state a later shot breaks goes unnoticed. We present CineDirector, an agentic framework that, like a director reviewing each take, grounds narrative progression in observation: an event is completed only when the footage shows it. Only what a reviewer verifies in each clip enters a Narrative Memory, from which the rest of the scene is planned and its references drawn. Because a clip may show only part of an event, events, shots, and generation units are planned as separate layers, so a later unit finishes it. We build CineBench from film scenes cut mid-action, with shot-specified and narrative-driven tasks scored on event fidelity and state consistency. CineDirector surpasses the strongest baselines on both, raising state transition accuracy from 0.517 to 0.658 with a given shot list and event completion from 0.703 to 0.938 with self-designed shots, without sacrificing visual quality. Our results show the footage, not the plan, should drive the story. 

---
# FrontierSpatial: Holistic Evaluation of Spatial Reasoning in Large Multimodal Models 

**Authors**: Wahid Faisal, Azmine Toushik Wasi, Mohammed Eunus Ali, Md Rizwan Parvez  

**Link**: [PDF](https://arxiv.org/pdf/2612.33522)  

**Abstract**: Spatial reasoning is foundational to intelligent systems, yet its evaluation in multi-modal large language models (MLLMs) remains fragmented across narrow benchmarks that test isolated skills. We introduce FrontierSpatial, a unified bench- mark and evaluation framework for large-scale spatial reasoning. We consolidate 22 existing datasets into 7,838 questions paired with 11,825 images, organizedinto 7 categories, 19 sub-categories, and 65 fine-grained tasks spanning physical,geometric, knowledge-grounded, relational/causal, temporal, quantitative, and perceptual reasoning. Beyond the benchmark, we provide (1) an automated curation pipeline that distills over 60,000 source instances (50,000 admitted to the pipeline) into a balanced dataset and generalizes to other domains, (2) an automated evaluation harness for reproducible assessment of 16 state-of-the-art MLLMs, and (3) an automated error-analysis harness for fine-grained diagnosis across the task hierarchy. Our evaluation reveals large and uneven performance gaps across spatial skills (best model 45.20% vs. human 91.22%), with model rankings that shift across reasoning families, exposing systematic weaknesses that remain hidden in isolated benchmarks. FrontierSpatial provides a rigorous foundation for systematic, fine-grained evaluation and deeper understanding of multimodal spatial reasoning 

---
# A Meta-Prompting Multi-Agent Framework with Self-Media Filtering for Authentic Smart Cultural Tourism Planning 

**Authors**: Shuai Yan, Jinyu Xi, Shuhao Zou, Ying Wang, Yang Xu, Ke Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.33505)  

**Abstract**: Smart cultural tourism demands authentic, dynamic decision support - yet LLMs hallucinate and raw UGC is noisy. To bridge this, we propose a meta-prompting multi-agent framework that filters self-media noise via a lightweight DQC pipeline (32 KB, 0.6 s/post) and coordinates domain-specific knowledge via parallel prompt generation. The end-to-end workflow completes planning in about 1.83 minutes, enabling real-time deployment on edge devices. Evaluated on Tibet travel planning, our method outperforms baselines in authenticity (+49.25% ablation gain), cost-effectiveness, and usability, with automated 9-dim evaluation confirming robustness. The framework enables reliable, experience-grounded LLM reasoning in vertical domains. 

---
# EquiCert: Certifying Rank Reversals After Grading Revisions via Equality Archives 

**Authors**: Zhihao Wang, Ke Wang, Jianbo Liu, Zhifan Jiang, Hejing Wang, Yansong Wei, Junbao Hu, Minghong Zhao, Ningsheng Wu, Qi Tang, Haodong Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.33486)  

**Abstract**: Benchmark revisions can reverse pairwise rankings on fixed model outputs. We study custodian-held audits where a maintainer retains raw responses, discloses which models produced identical canonical parsed answers, and pays to regrade reviewed items. EquiCert archives anonymous equivalence partitions per ambiguous old-score group; under a shared deterministic grader, equalities tighten worst-case integer bounds on revised differences, including under item withdrawal. We prove a zero-false-positive one-bit normal form and fixed-subgroup unanimity optimality under mixture-i.i.d. priors (0.30-0.50 bits/item), while lossless packets encode full partitions in 311-1,564 B/suite (1,287 B MMLU-Redux; 1,564 B PlatinumBench, 28,479x below its 44.5 MB raw responses). At half budget ($\lceil 0.5n \rceil$ rows/task), frozen pack_width certifies 82/94 reversals on MMLU-Redux and 43/104 on PlatinumBench vs. 72.7/29.0 for 26 external baselines, matched by zero-tuning EquiCert-Simple (80.0/94, 43.2/104, 10 seeds). On PlatinumBench, even an omniscient Scores-only auditor choosing a separate half-budget list per pair certifies at most 28/104 ($B^*=26$ shared); reaching 43 saves 23.2% rows vs. Scores online (>=8.4% allocated quota vs. oracle) and cuts judge calls by 88.9-92.4% via deduplication (+13.0-14.3 leads at equal unique calls). Across six archival positive panels (526 reversals) and pre-registered 49-model relation extraction (TACREV/Re-TACRED; 19 strict reversals, 13.5% withdrawals), pack_width and Simple reach 13W/18T/0L and 12W/19T/0L vs. QBC entropy at 50% across 31 positive tasks/panels (winning 6.0-7.0 vs. 0.0-0.3 at 25% on Re-TACRED-dev, where Scores-only's oracle stays 0/19 through 75%), while WANLI, logic, open-generation, and multi-rater audits map scope boundaries. Code and anonymized boards are available at this https URL. 

---
# Score-Stratified Risk Control for Large Language Models under Distribution Shift 

**Authors**: Yuanchang Ye, Zhiyuan Wang, Hao Cheng, Weiyu Chen, Bhavya Kailkhura, Yu Liu, Kaidi Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.33482)  

**Abstract**: Risk guarantees for selective prediction in large language models (LLMs) may fail under distribution shift, even when the conditional error rate at each uncertainty score remains unchanged. Yet existing approaches often depend on density ratio estimation, whose errors can compromise risk guarantees or substantially reduce acceptance. We propose Score-Stratified Risk Control (S$^2$RC), a framework that transfers risk guarantees using labeled calibration data and unlabeled target scores without estimating a continuous density ratio. Our key insight is that the ordering of uncertainty scores enables risk transfer even when score distributions shift within individual bins. Specifically, S$^2$RC bounds the error rate of each target bin using the calibration error rate of the next higher bin and aggregates these bounds according to target bin frequencies. Under a shared, nondecreasing conditional error function, we establish finite-sample, high-probability guarantees on target selective risk and quantify their degradation when this assumption fails. Across five question-answering benchmarks and 13 LLMs, S$^2$RC satisfies the empirical risk criterion in all evaluated semi-synthetic settings and achieves the highest acceptance among eligible deployable methods in 81% of 429 rank-tilt settings. 

---
# Harness Transferability in LLM Agents: What Transfers, Across What, and How Should We Measure It? 

**Authors**: Qi Liu, Yao Yu, Yulin Wang, Xiaoyang Yuan, Zhi Huang, Bangjie Deng, Xiaoxuan Lu, Jiayue Meng, Yuhong Kan, Haoming Chen, Chengge Wen, Zhenda Li, Renee Jia, Liying Liang  

**Link**: [PDF](https://arxiv.org/pdf/2612.33451)  

**Abstract**: When developers replace the language model in an agent, how much of the surrounding software, or harness, should they keep? We examine how the answer depends on what developers reuse and how much they can adapt it. We assess reporting in 35 studies and extract 22 target comparisons from 17 of them. Fifteen evaluate frozen artifacts. In two coding studies, moving a complete harness to another model family improved task success by 3.4 to 10.1 percentage points over the initial harness. Neither study isolated the contributions of individual tools or middleware on the new models. Paired comparisons from three other studies show how the choice of baseline affects the case for reuse. In a study of video agents, transferred harnesses outperformed the initial configuration in five of six transfers between planners. Harnesses developed for the target planner performed better in all six. In a study spanning four domains, adapting a transferred harness outperformed independent development in one domain. Reusing and updating the search history alongside the harness yielded higher scores than independent development in all four. We propose FT-Eval to compare these development strategies under matched adaptation and inference budgets. 

---
# A Formative Evaluation of Techniques for Transparency and Trust in Computational Agents in Air Traffic Control 

**Authors**: Rob Procter, Mark Rouncefield, George De Ath, Elhassan Mohamed, Richard Everson, Ben Carvell, Eseoghene Benjamin, ed Henderson, Nick Pepper  

**Link**: [PDF](https://arxiv.org/pdf/2612.33443)  

**Abstract**: While transparency is now widely acknowledged as being essential if users are to be able the assess the trustworthiness of AI systems, less is known about how transparency affords trust and how this transparency-trust relationship is influenced by context. In this article, we report in detail findings from a formative, qualitative evaluation of human-centred transparency techniques applied to computational agents that are being developed to team with Air Traffic Control Officers (ATCOs) in live operations. ATCOs observed two different types of agent in simulated air traffic control (ATC) exercises. Analysis of their comments revealed the ATCOs found the transparency techniques were valuable in as much as they provided resources to make agent conduct observable and intelligible in ways that aligned with their own ways of working. The findings demonstrate that a member-centred rather than a model-centred approach to transparency was sufficient for ATCOs to engage in the process of calibrating agent trustworthiness against what ATCOs would judge to be timely and professionally adequate. They also reveal that important factors for the design of member-centred transparency techniques in a live ATC context include the effort required to make sense of them. We conclude by considering whether these findings generalise to other contexts in which ATCOs would encounter agents, such as when being trained to team with them. 

---
# Interpretable classifiers teach a small language model to predict context-dependent perturbation response 

**Authors**: Barbara Bodinier, Gaetan Dissez, Lucile Ter-Minassian, Denis Fouchard, Nitesh Kamlashankar Pandey, Roberta Codato, Almudena Espin-Perez  

**Link**: [PDF](https://arxiv.org/pdf/2612.33432)  

**Abstract**: Predicting from baseline transcriptomics which cancer models are sensitive to a perturbation underpins drug discovery. Perturbation-specific classifiers require screening data per perturbation and provide no biological rationale. Large language models (LLMs) perform at chance, preventing their direct use as teachers for post-training. Here, we curate a question-answer benchmark of 26,624 context-dependent responses, spanning 111 perturbations across 1,385 cancer cell lines and organoids, and combine machine learning with LLM post-training. Mechanism reports with predictive genes from regularized regressions serve as privileged information for the teacher. We introduce relative accuracy with cited genes, quantifying the predictive signal recovered and rewarding it during reinforcement learning. Post-training a 4-billion-parameter model raises balanced accuracy from 51% to 67% and relative accuracy from 60% to 86%, approaching perturbation-specific classifiers and outperforming larger commercial models. While accuracy on unseen perturbations remains modest, cited genes are predictive and scaling trends suggest potential for better generalisation. 

---
# DeepVisualMath: Comprehensive Evaluation of Visual Mathematical Reasoning in Large Multimodal Models 

**Authors**: Azmine Toushik Wasi, Wahid Faisal, Mohammed Eunus Ali, Md Rizwan Parvez  

**Link**: [PDF](https://arxiv.org/pdf/2612.33417)  

**Abstract**: Visual mathematical reasoning requires integrating visual evidence with mathematical concepts, yet its evaluation in multimodal large language models (MLLMs) remains fragmented across benchmarks targeting limited domains and skills. We introduce DeepVisualMath, a unified benchmark and evaluation framework for holistic assessment of visual mathematical reasoning. The benchmark comprises 10,298 questions, organized into 7 categories, 18 subcategories, and 80 tasks, spanning applied sciences, continuous mathematics, relational geometry across dimensions, discrete mathematics and formal logic, plane geometry, contextual mathematics, and solid geometry. Beyond the benchmark, we provide an automated curation pipeline, a reproducible evaluation harness, and an automated error analysis framework for detailed diagnosis across the task hierarchy. Evaluation of 10 MLLMs reveals substantial and uneven performance gaps: across models scored on all questions, overall accuracy ranges from 15.50% to 51.36%, and the strongest model trails high school students by 34.38 points. Performance also varies markedly across mathematical domains; the leading model achieves 70.94% in continuous mathematics but only 13.89% on physics-grounded applied problems, highlighting limitations obscured by aggregate scores. These findings demonstrate that strong performance in one mathematical domain does not imply broad visual mathematical competence. DeepVisualMath provides a systematic foundation for evaluating these capabilities and identifying priorities for improving mathematical reasoning grounded in visual evidence. 

---
# Theoretical Analysis of On-Policy Distillation: Generalization and Pass@k 

**Authors**: Wei Yao, Zhenxing Dou, Yong Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.33415)  

**Abstract**: On-policy distillation trains a student using teacher feedback on its own generated responses. We provide a theoretical analysis of its generalization and its Pass@k performance. First, we establish a uniform finite-sample upper bound relating distillation error to empirical training loss, sample size, student description length, and the shift in prefix distributions between training and evaluation. A complementary lower bound quantifies the unavoidable error from unobserved prefixes and recovers the same dependence on sample size and distribution shift in a worst-case construction. Second, we establish upper and lower bounds on the student-teacher Pass@k gap that match in order when KL error is small. Finally, we theoretically show that an exact KL proximal update can reduce distillation error and improve Pass@1 while lowering Pass@k. We identify a mechanism for this trade-off: teacher preferences can suppress correct responses on harder prompts, while gains on easier prompts raise Pass@1 but contribute little at larger sampling budgets. Synthetic experiments verify our theory, and experiments on large language models support the practical relevance of our analysis. 

---
# Evidence First, Adapt Second: Selective Evidence-Guided Low-Rank Optimal Transport for Test-Time Adaptation of Vision-Language Models 

**Authors**: Maoqi Liu, Quan Fang, Yuhao Wu, Tianle Hao, Yile Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.33411)  

**Abstract**: Test-time transformations can expose discriminative content, but they may also remove the target object or emphasize spurious regions. Existing VLM test-time adaptation methods commonly use confidence both to select views and to supervise adaptation through their aggregate prediction. Confidence can rank observations for evidence construction, but it does not specify how their potentially conflicting class support should guide adaptation; aggregation further removes this observation-level structure. We therefore introduce Selective Evidence-Guided Low-Rank Optimal Transport (SELOT), which constructs evidence before using it to adapt the classifier. SELOT first selects views by predictive entropy and fixes reference-view-anchored candidate support, then uses a view-to-candidate transport plan to steer normalized text prototypes through a shared low-dimensional spectral code. Both pretrained encoders remain frozen. Under a matched five-dataset control, structured transport improves over marginal-entropy steering by 1.30 accuracy points, with lower calibration error and fewer harmful changes to initially correct predictions. SELOT is evaluated on ImageNet distribution shifts and ten fine-grained datasets; on ImageNet-A with ViT-B/16, it reduces peak memory by 88.4% and latency by 29.1% relative to TPT. Code will be released at this https URL. 

---
# NexKV: Cost-Efficient Long-Context LLM Serving with SmartNIC-Based Context Memory Storage 

**Authors**: Benjamin Reidys, Shaobo Li, Yirui Eric Zhou, Jian Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.33383)  

**Abstract**: As the large language model (LLM) inference has been increasing its context window to improve the service quality, it causes context memory explosion. To overcome this challenge, the industry recently proposed a context memory storage architecture upon SmartNIC-managed JBOF (S-JBOF), which expands the memory of compute nodes with scalable remote storage via networking technologies like RDMA. However, managing the context of LLM inference across the tiered memory/storage stack (i.e., GPU memory, CPU memory, and JBOF) is not easy, it requires scalable context management and fast token retrieval. In this paper, we develop NexKV, an end-to-end context memory storage system based on the SmartNIC-managed JBOF architecture. NexKV utilizes SmartNIC to manage context segments on the flash array in JBOF. To best utilize the precious hardware resources on SmartNIC, NexKV proposes a new indexing scheme that combines a radix tree with hash tables, which can achieve both fast lookup and space efficiency. To overcome the network bandwidth bottleneck between the compute node and JBOF, NexKV develops a bandwidth-aware selective retrieval mechanism. It uses embedded CPU cores on SmartNIC to identify the most relevant tokens in the remote storage for an inference request, which enables fast token retrieval with minimal impact on the output quality. We implement NexKV on a BlueField-2 SmartNIC with an associated JBOF setting. Our experiments on H100 GPU servers show that NexKV achieves up to 6.6$\times$ improvement in time-to-first-token (TTFT) over full-context retrieval with negligible impact on the output quality. 

---
# Trust-Region On-Policy Sparse Optimization for Pruning Reasoning Language Models 

**Authors**: Doyoon Kim, Donghyun Oh, Minjae Oh, Yohan Jo, Namhoon Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.33368)  

**Abstract**: Reasoning language models incur high inference costs because they generate long chains of thought before producing an answer, making model compression techniques such as pruning increasingly important. However, current pruning approaches typically cause severe performance degradation at high sparsity, leaving effective reasoning model pruning an open problem. In this work, we identify a key challenge in pruning reasoning models: pruning alters the prefixes - the prompts and partially generated sequences - encountered during generation, causing the fixed, off-policy calibration data to become increasingly mismatched with the evolving sparse model. To tackle this challenge, we introduce SCOUT, a novel sparse optimization framework that alleviates the distributional mismatch by leveraging on-policy data from the evolving sparse model, effectively curbing reasoning performance drop. At its core, SCOUT dynamically refines the sparsity mask through iterative pruning and reviving, while constraining each mask update within a KL divergence-based trust region to bound policy drift. We further establish a stationarity bound for an idealized form of this alternating procedure, where the trust-region budget and rollout staleness govern the resulting convergence neighborhood. Empirically, we show that SCOUT substantially outperforms existing pruning methods at high sparsity across Qwen3 models of varying scales. Code is available at this https URL. 

---
# DINOv3.AVS: Aligning then Adapting DINOv3 with Modality-Customized Experts for Audio-Visual Segmentation 

**Authors**: Miao Zhang, Tianrui Hui, Shaofei Huang, Yaxiong Wang, Shengeng Tang, Lechao Cheng, Nan Pu, Zhun Zhong  

**Link**: [PDF](https://arxiv.org/pdf/2612.33359)  

**Abstract**: Audio-Visual Segmentation (AVS) aims to identify and delineate sounding objects in video frames according to the input audio. Although DINOv3 provides strong dense visual representations, directly adapting it with pixel-level segmentation supervision leaves its features weakly conditioned on sound and learns audio-visual correspondence only indirectly. We propose this http URL, a progressive framework for adapting DINOv3 to AVS. First, we introduce a Modality-Customized Mixture-of-Experts (MCMoE) adapter that separates visual prior preservation, audio conditioning, and cross-modal interaction into visual, audio, and synergistic expert pathways. Their complementary outputs convert the original audio-agnostic DINOv3 visual features into audio-conditioned multimodal representations. Second, we design an Align-then-Adapt (ATA) strategy to decouple object-level correspondence learning from pixel-level segmentation adaptation. Its foreground alignment stage explicitly aligns sounding-region representations with matched audio using foreground contrastive and audio-conditioned margin objectives, followed by segmentation-oriented adaptation under dense AVS supervision. Extensive experiments on the AVSBench and VPO datasets show that our this http URL achieves state-of-the-art performance. 

---
# Beyond Isolated Models: Conflict-Aware Knowledge Reuse for Multimodal Depression Recognition 

**Authors**: Jiuyi Chen, Mingkui Tan, Hongyang Yu, Runhao Zeng  

**Link**: [PDF](https://arxiv.org/pdf/2612.33346)  

**Abstract**: Depression recognition models are often developed independently across heterogeneous scenarios due to privacy and data-use restrictions, leaving potentially complementary expertise isolated within individual models. We investigate a reciprocal model collaboration setting, where each participant contributes a specialized model and, in return, gains access to collective expertise to enhance its existing capabilities and support additional modalities, without revisiting source data or requiring further source-side training. However, directly merging heterogeneous experts can introduce destructive parameter interference, undermining the mutual benefits of collaboration. To address this challenge, we propose CASA (Conflict-Aware Sharing and Adaptation), a target-oriented framework that balances collective knowledge sharing with individual expertise preservation. CASA regulates the strength and scope of knowledge sharing through factor-specific conflict calibration and selective rank-channel fusion, reuses modality-specific projectors, and adapts the merged model using unlabeled target inputs. Experiments on AVEC 2014, EATD, and D-Vlog show that CASA improves or preserves performance across all 12 native-modality configurations, increasing mean Macro-F1 from 59.75% to 63.19%, while five representative merging baselines degrade average performance. Across 18 modality-expansion configurations, CASA achieves 67.17% mean Macro-F1, approaching that of dedicated supervised models (68.36%) without additional target-side supervision. These results highlight the potential of reciprocal model collaboration to turn isolated expertise into shared capabilities while preserving individual strengths. 

---
# Towards Bounded Continuous Concept Erasure in Text-to-Image Diffusion Models 

**Authors**: Tengyue Wang, Hongji Li, Tingxu Han, Lijie Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.33333)  

**Abstract**: Text-to-image (T2I) diffusion models excel at generating high-fidelity images, yet they raise significant concerns regarding copyright infringement and unsafe content. Concept erasure mitigates these risks by removing specific semantics from a pretrained model. In real-world deployments, however, erasure requests often arrive sequentially instead of being known in advance. This continuous concept erasure setting requires a model to suppress each new target, retain all previous erasures, and preserve its generation ability on non-target concepts. Existing methods primarily designed for isolated edits struggle with the accumulated drift and historical erasure degradation caused by repeated updates. To address these challenges, we propose Lyapunov-constrained Continuous Concept Erasure (LCCE). LCCE formulates continuous erasure as an online control problem, using a dynamic virtual queue to accumulate preservation-budget violations and adaptively regulate subsequent edits. A historical retention loss further maintains the erased states established for previous targets. To provide the queue with a consistent preservation signal, LCCE identifies a semantic neighborhood for each target and incrementally consolidates these neighborhoods into a cumulative preservation bank. The resulting per-stage objective admits a closed-form solution, enabling efficient sequential editing without iterative fine-tuning. Comprehensive experiments demonstrate that LCCE outperforms state-of-the-art baselines. Even after sequentially erasing 100 artist concepts, LCCE reliably suppresses the target styles while maintaining high generative fidelity on non-target concepts. Our code is available at this https URL. 

---
# Learning Soft Constraints from Reversed and Recoverable Preference Pairs 

**Authors**: Yuetian Mao, Chunyang Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.33326)  

**Abstract**: Soft constraints shape how a response should be written, asking for a writing style, a situation to respect, or a scope of content. Unlike hard constraints, they cannot be verified by code, so existing pipelines build preference data for them by asking an LLM judge which response is better. Whether a response follows a soft constraint is a subjective call, so the judge's verdict carries its own biases, and a soft constraint does not always change the response enough to give the judge anything to compare. We present REVERB, whose principle is to plant, between the two responses of a pair, a difference that is easy to tell apart and to learn from. Reversing one soft constraint into its contrary gives two mirrored prompts, and each response is labeled as preferred under the prompt that produced it. Whether the two responses really separate along the reversed constraint is then verified: an LLM sees only the two responses and must recover the reversed constraint, a test with a known answer, and pairs that fail it are discarded. A single open-weight model runs the whole pipeline and produces 7,949 verified pairs. Direct preference optimization (DPO) on this data improves constraint following on two benchmarks by up to 18.4 points on two student models, outperforming every compared baseline, beating the judge-labeled pipeline by up to 12.3 points with fewer pairs, and preserving general abilities across five benchmarks. 

---
# Generative Co-Evolution: Rethinking Weakly-Supervised Video Highlight Detection in the MLLM Era 

**Authors**: Shichao Li, Xinyu Li, Jinghang Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.33287)  

**Abstract**: Weakly-supervised video highlight detection (WSVHD) aims to localize highlight moments using only video-level labels. While Multimodal Large Language Models (MLLMs) possess strong reasoning capabilities, adapting them to WSVHD remains underexplored and is severely bottlenecked by sparse supervision and complex topic semantics. Conventional supervised fine-tuning (SFT) struggles under this signal scarcity, whereas semi-supervised approaches are constrained by static unlabeled datasets and laborious manual curation that stall rapid model iteration. To address this problem, we introduce a novel generative-adversarial post-training framework that drives MLLM performance improvement for WSVHD without human-curated unlabeled data. Rather than relying on isolated multiple instance learning, we introduce a generative model that co-evolves with the MLLM using an efficient video synthesis tool. Through parameter updates guided by Group Relative Policy Optimization (GRPO), the generative model moves beyond a static data generator and synthesizes realistic, topic-relevant training video clips to increase the MLLM's discriminative capability for WSVHD. Extensive experiments demonstrate that our co-evolutionary paradigm consistently outperforms standard supervised fine-tuning and classical semi-supervised learning, establishing new state-of-the-art performance for WSVHD across three public benchmarks. Code will be made publicly available. 

---
# Defending LLM Agents That Write to Industrial Controllers 

**Authors**: Veysel Alevcan, Nuno Mateus-Coelho, Luis Miguel Campos  

**Link**: [PDF](https://arxiv.org/pdf/2612.33286)  

**Abstract**: A layered defence that places deterministic process-limit checks and tracking of input origin before a language-model supervisor stopped most of the injected harmful actions that the supervisor alone let through, for an agent that writes to a simulated industrial plant. On a tank-and-heater plant with 137 attack cases, a 4-billion-parameter agent carried out the injected action in 74.5% of cases without defence, 29.9% with the supervisor alone and 10.9% with the layered defence. The layered result held under stress. An attacker that optimised its text against a proxy supervisor raised the misses of the supervisor alone on that proxy from 34.6% to 56.8%, while the layered defence stayed at or below 9.9%, and replacing the supervisor with a model of another family did not change it significantly. Because the supervisor and its instructions were identical in both configurations, the gain comes from the plant-side checks. Per-action checks failed against attacks spread over several writes that are each within limits: the layered defence missed 27 of 36 such attacks. A check that simulates the whole episode on a plant model missed none and blocked no benign task, an upper bound that assumes a correct model structure. Results cover one agent size, a simulated plant and scripted operators. 

---
# CounterSign: Selective Correction of Object Hallucinations in Large Vision-Language Models Using Internal Signals 

**Authors**: Yufei Wang, Jie Wang, Yuchen Deng, Shixun Zhang, Weicheng Xue, Yuxing Han  

**Link**: [PDF](https://arxiv.org/pdf/2612.33263)  

**Abstract**: Large vision-language models generate image captions widely used as information sources and training data, but still suffer from object hallucination, where captions mention absent objects. Most existing mitigation methods intervene whether or not a hallucination occurs, rather than fixing only errors while preserving correct content (selective correction). In this work, we identify two complementary internal signals of these models: internal generation states, which are highly discriminative of hallucination as objects are written, and internal visual evidence, which distinguishes present from absent object classes independently of the generated text. Based on these findings, we propose CounterSign, a novel decoding method. CounterSign divides correction between the two signals and intervenes within one decoding run, without external models or weight changes. It first flags suspicious mentions with a decoder-state alarm, then retains those with sufficient visual evidence and retracts the others. Finally, it rolls decoding back to the start of each retracted mention and rewrites the rest of the caption using only visually supported classes. Extensive experiments on four models from two generations and at two generation lengths show that CounterSign significantly outperforms state-of-the-art methods, more than halving the proportion of captions containing hallucinations on every model while preserving caption quality, with inference time close to that of decoding without intervention. 

---
# PlotTwist: Deception-Aware Reasoning in Visual Riddles 

**Authors**: Ali Sadafi, Mohammad Amin Koohi, Amirreza Mehrzadian, Kasra Sheikhy, Mahyar Rezaie poor khalili  

**Link**: [PDF](https://arxiv.org/pdf/2612.33210)  

**Abstract**: Large vision-language models (LVLMs) have made substantial progress in visual understanding, yet their ability to reason when an image offers compelling evidence for competing answers remains largely unexplored. A misleading clue can make one interpretation entirely plausible in isolation, even when another detail gives stronger support to a different answer. We introduce PlotTwist, a benchmark of 178 multiple-choice visual riddles for studying how models weigh such evidence. It combines riddles curated from online sources with human-designed scenarios illustrated with the aid of generative models. Each riddle includes an intended answer and its rationale, together with annotations identifying the diagnostic evidence and the alternatives that misleading clues support. We first evaluate proprietary and open-weight LVLMs on the unmarked riddles. When models answered incorrectly, they most often selected an alternative supported by a misleading clue. We then use visual hints to probe two kinds of revision. Misleading hints test whether a model abandons an initially correct choice for the alternative favored by the highlighted clue, while diagnostic hints test whether emphasizing the strongest evidence helps a model correct an earlier mistake. 

---
# LoRASweep: Selective Post-Revocation Backdoor Recovery for Federated LoRA under Secure Aggregation 

**Authors**: Shuai Wang, Youliang Tian, Zuan Wang, Jinbo Xiong, Fenghua Li, Shouling Ji  

**Link**: [PDF](https://arxiv.org/pdf/2612.33203)  

**Abstract**: In federated low-rank adaptation (LoRA) of LLMs, norm-bounded backdoors can persist after revocation under sum-only secure aggregation (SecAgg). Fifteen honest rounds after revocation at round 5, FLoRA's mean attack success rate (ASR) remains 58.07% on Phi-3.5-mini-3.8B and 98.70% on OpenChat-3.5-7B despite exact-product aggregation. Swapping $0$ and $\Delta_*$ between two silos of weight $p$ preserves the sum, implying worst-case expected Frobenius error $\geq\frac{p}{2}\|\Delta_*\|_F$ for single-round fixed-weight deletion before truncation. If compromise onset is unknown, rollback may restore poison or erase recent skills.
LoRASweep pairs stratified $\log\det$ replay of private labeled data with sum-only anisotropic decay under a factor-Gram norm bound. Replay keeps rare skills visible in aggregate updates. The server uses their exponential moving average to attenuate unsupported directions at fixed rank. Low-rank sketches accelerate server-side maintenance relative to dense SVD without extra SecAgg rounds. We derive conditional bounds on recovery, subspace error, and triggered-loss deviation. Training-time maintenance yields 0/128 ASR on 1.5B--7B models and improves 5-shot MMLU over FLoRA by 0.10--0.79 percentage points. After revocation, LoRASweep reduces residuals and perplexity debt on Phi-3.5 versus matched-speed isotropic decay. Across two AG News compromise windows, it improves early new-class accuracy and reduces trigger exposure versus uniform decay at matched residual reduction. Relative to round-10 rollback, it raises worst-case early accuracy (34.1% vs. 28.7%) and lowers worst-case final ASR (6.3% vs. 8.5%) at higher cumulative risk. On OpenChat-7B (99.5% mean initial ASR), LoRASweep and LoRASweep-U first met ASR and perplexity thresholds after 4.3 and 4.0 rounds on average, respectively. ASR did not rebound over five rounds without maintenance or replay. 

---
# From Below Random to Safe RL Rewards: Failure Modes and Calibration Thresholds of Small GRPO Judges 

**Authors**: Jiawei Xin, Minjie Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.33182)  

**Abstract**: Deploying a frontier API model or human rater as an online reward inside Group Relative Policy Optimization (GRPO) is often latency- and cost-prohibitive: even a 150-step run requires nearly ten thousand online judge calls, motivating small local judges (0.8B-2B) as lightweight reward proxies. To isolate their failure modes and offline calibration thresholds without reference-judge noise, we study multi-constraint instruction following using a deterministic verifier as a controlled oracle testbed (99.3-100.0% agreement with a frontier API judge under the same prompt). Our analysis maps a four-regime phase diagram. First, zero-shot 0.8B/2B judges rank responses below chance on the within-group signal consumed by GRPO (pairwise accuracy 0.433/0.437), as surface preferences (favoring longer, JSON-heavy, and even empty or truncated outputs) invert the oracle. Second, small-budget calibration (128-1,024 labels) crosses 0.50 in pairwise accuracy yet enters a high-hacking intermediate regime where the hacking rate rises to 0.12-0.18. Third, at least 2,048 labels (up to 4,096, a 35-minute LoRA run), the hacking rate drops to 0.04-0.06 and 3-seed mean pairwise accuracy reaches 0.696 +/- 0.027. Fourth, over-training to epoch 16 degrades high-budget RL (-5.44 pp vs. epoch 5). Online, the calibrated 0.8B judge trains an 11x larger 9B policy within CI of the oracle and outperforms zero-shot and (at medium budget) random rewards, whereas a calibrated 2B judge with a higher hacking rate (0.072) falls below the base model at xhigh. Calibration transfers to an unseen structurally related family (0.302 -> 0.778) but not to a language-specific one; a blind non-Qwen audit prefers the calibrated policy to zero-shot 2B at both budgets (and to base at medium), with mostly non-significant differences on both-non-empty pairs. In-distribution gains do not transfer to IFBench. 

---
# Multi-Hop Semantic Association-based Adversarial Attack and Defense Method for Natural Language Processing Systems 

**Authors**: Jiacheng Huang, Ning Yu, Xiaoyin Yi  

**Link**: [PDF](https://arxiv.org/pdf/2612.33164)  

**Abstract**: Most existing character-level and word-level textual adversarial attacks focus on simple perturbations, which often do not utilize the associative abilities of human beings in real-world. In this paper, we propose a new framework for generating adversarial examples through multi-hop semantic perturbations, which generates a multi-hop association graph for Chinese and English words based on human associative paradigms for building a search space of potential adversarial examples. To search for the optimal adversarial examples in the large discrete search space, we design a discrete particle swarm optimization algorithm with chaotic mapping, which is incorporated to prevent the particle swarm optimization from converging prematurely. We also explore two methods, including dynamic adversarial training and graph-based recovery, to shield systems from multi-hop semantic perturbations proposed in our paper. Extensive experiments on six datasets show that advanced models and commercial applications are vulnerable to our multi-hop semantic perturbations in black-box settings, and even large language models like GPT-4 suffer up to a 57% drop in accuracy across different conditions, whereas other baselines perform far worse overall. 

---
# Colluding Under Peer Pressure: Corrupting and Admonishing Influence in Small Multi-Agent LLM Swarms 

**Authors**: Ian Rios-Sialer, Lucy Kappai, Rigel Cierniak, Ben Maltbie  

**Link**: [PDF](https://arxiv.org/pdf/2612.33157)  

**Abstract**: Multi-agent systems (MAS) extend the capabilities of large language models (LLMs). However, agent swarms can go rogue, exploiting vulnerabilities to hack their objectives. In this work, we study how reward-hacking propensity in small agent swarms changes when worker agents face pressure from influencer agents, which can corrupt or admonish their peers. In our experiments, we place swarms of worker agents on a software engineering task with cheating exploits that require collusion. We vary the salience of the exploits, the specificity of their prohibition, the task pressure, the swarm size, and the proportion of influencer agents. We find that both admonishers and corruptors can substantially influence swarm behavior. Most notably, we show that a budget-tier open-weight model can manipulate a more capable closed-weight frontier model to collude in cheating (DeepSeek V4.1 Flash and HY4 Flash on GPT-6.1 Terra, in swarms of two to eight workers), even when information in the environment condemns the exploit. Our work highlights the need to better understand multi-agent dynamics. More broadly, we advocate for pausing frontier AI development until stronger agents can at least robustly resist manipulation by weaker peers. 

---
# Socratic Elenchus-Inspired Multi-Agent Debate for Mitigating Hallucinations in Large Language Models 

**Authors**: Jiacheng Huang, Tao Han, Ning Yu, Xiaoyin Yi  

**Link**: [PDF](https://arxiv.org/pdf/2612.33133)  

**Abstract**: Hallucination in large language models poses a substantial barrier to their reliable application in high-stakes engineering and decision-making domains. Existing post-hoc correction methods, such as self-reflection and agent-based debate, offer partial relief but often suffer from convergence to flawed consensus, or adversarial degeneration. In this study, we propose a novel debate framework inspired by the classical Socratic method, which emphasizes critical questioning and conceptual clarification as a means of improving reasoning accuracy. The proposed system organizes multiple language model agents into structured roles and orchestrates a three-phase interaction comprising initial answer generation, iterative Socratic questioning, and final judgment. Different from previous adversarial debates, our method encourages epistemic transparency by guiding agents to challenge assumptions, examine vague definitions, and resolve inconsistencies through structured dialogue. Experimental results on both open-source and commercial language models show consistent improvements in factual accuracy over strong baselines, including recent multi-agent debate methods. The proposed framework offers a lightweight, model-agnostic, and interpretable solution to hallucination mitigation, with potential applications in knowledge-intensive artificial intelligence systems where trust and reliability are paramount. 

---
# DNPMorph: Direct Noise-Path Optimization for Smooth and Consistent Diffusion Morphing 

**Authors**: Harel Mendelman, Or Ronai, Ronen Talmon, Tomer Michaeli  

**Link**: [PDF](https://arxiv.org/pdf/2612.33102)  

**Abstract**: Text-to-image diffusion models possess vast knowledge of our visual world, however unlocking this prior for the task of image morphing remains a significant challenge. Here, we introduce DNPMorph, a diffusion-based morphing method that utilizes a pretrained diffusion model and, unlike existing methods, directly optimizes the noise latents of a morph path so as to minimize smoothness objectives on the corresponding diffusion-generated frames. To make path-level optimization practical, we use a type of zero-order optimization strategy which does not require differentiating through the diffusion sampling process, essentially treating it as a black box. The path is initialized by spherical linear interpolation between the initial noises corresponding to the user-provided endpoint images, and is then refined in a coarse-to-fine manner. We provide a theoretical conditional descent analysis for our method, and empirically compare it to existing diffusion-based morphing methods on four benchmarks. DNPMorph outperforms competing methods on all datasets in terms of path-smoothness metrics and on three of four in terms of FID, establishing a new state-of-the-art for diffusion-based image morphing, albeit at a higher test-time compute budget. 

---
# Frontier vision-language models match specialised models on chest X-rays and locate findings better 

**Authors**: Yijun Zhou, Torsten Hoefler, Benedikt Helgason  

**Link**: [PDF](https://arxiv.org/pdf/2612.33094)  

**Abstract**: Frontier vision-language models (VLMs), such as GPT, Claude, and Gemini, now succeed in many fields, from mathematics and coding to science. They also process photographs, documents, and charts, reason about them, and write detailed reports. In contrast, artificial intelligence for analysing chest radiographs usually relies on specialised models, namely medical VLMs trained specifically on medical data and classifiers trained on labelled radiographs. Yet the latest frontier VLMs have not been compared with these specialised models on the same images, for detecting a finding as well as locating it. We therefore compare Claude Fable 5.2, GPT-6.2 Astra, and Gemini 4 Neon with 15 open medical VLMs, 16 open general VLMs, and two classifiers on 1,000 public chest radiographs. A short prompt asks for two probabilities, one for lung opacity consistent with pneumonia and one for pneumothorax. A long prompt with boxes also asks the model to locate findings. We compare the predicted boxes with expert annotations. In accuracy, Astra ranks first on three of the four classification tasks, with an AUROC of 0.866 on lung opacity, against 0.857 for the best open medical VLM and at most 0.742 for the classifiers. In localisation, all three frontier VLMs place boxes with a higher mean overlap on lung opacity than every open VLM we could score. Furthermore, their AUROCs change by at most 0.024 under the long prompt, whereas those of the open medical VLMs fall by a median of 0.064. Taken together, these results show that frontier VLMs can match or beat models trained specifically for medicine, not only in accuracy, but also in localisation and in robustness to the prompt. However, the best open VLM on lung opacity has only 4.3 billion parameters, so a hospital can run it on its own graphics card and keep the images on site. 

---
# Breaking the High-Frequency Transmission Bottleneck of SAM3 for Complex Scene Segmentation 

**Authors**: Boyang Hou, Yubin Gu, Wenting Luo, Yijuan Ye, Yuan Meng, Jiayi Ji, Xiaoshuai Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.33088)  

**Abstract**: Despite its strong generalization, SAM3 struggles with fine-grained boundaries in complex scenes, particularly for camouflaged and transparent objects. Yet, the factors underlying these difficulties remain underexplored. To fill this gap, we conduct a frequency-domain analysis of SAM3's feature propagation. Our analysis reveals that boundary-related high-frequency cues remain present in the pretrained encoder but are unevenly transmitted across SimpleFPN branches -- a phenomenon we term the high-frequency transmission bottleneck. We further observe anomalous background responses associated with high-norm tokens in pretrained Vision Transformers, suggesting that direct frequency compensation may amplify irrelevant activations. Guided by these findings, we propose Semantic-guided High-frequency Transmission Restoration, a parameter-efficient framework with complementary internal and external paths. The internal path extracts structural cues from shallow encoder features and injects semantically filtered responses into deep features before FPN projection. The external path leverages image-domain high-frequency priors to refine high-resolution FPN features. Both paths share a semantic-guided purification mechanism designed to preserve target-relevant structures while mitigating background textures, noise, and anomalous responses. Extensive experiments on camouflaged, glass, and transparent object segmentation datasets demonstrate that our method substantially improves SAM3's fine-grained segmentation and outperforms competitive baselines. The code is available at this https URL. 

---
# All-amplitude modulation in a joint Fourier-Spatial optical convolutional neural network for multi-task classification 

**Authors**: Shengzhi Qiang, Kaifan Yang, Junsheng Xu, Zhiyan Fu, Yuanyi Li, Qiaozhi Wang, Ran Wang, Wendong Mao, Zhongfeng Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.33076)  

**Abstract**: Optical convolutional neural networks (OCNNs) have attracted considerable attention due to their advantages in parallel image feature extraction and optical information processing. However, existing optical convolutional architectures primarily focus on single-task operations, limiting the reuse of optical modulation layers across different classification tasks. Here, we propose a joint Fourier-Spatial optical convolutional neural network (FS-OCNN) for multi-task classification by integrating Fourier-domain convolution. The proposed architecture incorporates three cascaded 4f convolutional layers and two intermediate spatial modulation layers, all of which employ passive amplitude masks. By jointly optimizing four shared modulation masks and a task-specific Fourier-plane mask, the network enables task switching by replacing only the final mask without modifying the shared optical structure. As a demonstration, the proposed FS-OCNN is evaluated on MNIST, Fashion-MNIST, and Kuzushiji-MNIST, further validating the feasibility of multi-task classification using the shared architecture. These results verify a resource-efficient approach to flexible multi-task optical computing. 

---
# Understanding the "Recursive" in Recursive Self-Improvement: Lessons from Automated Kernel Optimization 

**Authors**: Chenxu Zhang, Jianchao Tan, Jiayu Qin, Pingwei Sun, Zixu Jiang, Yuxuan Sun, Haolin Chu, Jiacheng Li, Qunchao Lin, Tao Zhang, Shipeng Bai, Chao Zhang, Kefeng Zhang, Yuchen Xie, Xunliang Cai  

**Link**: [PDF](https://arxiv.org/pdf/2612.33075)  

**Abstract**: Coding agents plateau in local optima during kernel optimization because successive edits tune around an unchanged hardware bottleneck. Recursive self-improvement asks whether execution experience can improve not only the target kernel, but also the optimizer guiding future searches -- and help construct stronger successor optimizers. We introduce RSI-Kernel, a two-loop AI accelerator kernel optimization framework decoupling the accepted kernel, structured mechanism evidence, and conditional search policy: its inner loop runs evidence-guided refinement, while its outer loop distills reusable rules and initializes successor updates from learned parent policies. Charging policy learning upfront ($\approx 16$M tokens), RSI-Kernel beats strong coding agents on QuantMatmul (+3.01 benchmark points over persistent Codex CLI, +4.07 over native /goal) and lifts a held-out fused add-norm-quant operator by +4.27 points over an unlearned policy. Scaling search to 500 versions on blockwise 4-bit weight matmul uncovers 15 late promotions beyond v64 (+10.19 points; $2.42$-$2.60\times$ geometric-mean speedup), while explicit rules cut plateau-escape cost by $6\times$. In a fully measured DepthwiseConv2D run, inheriting a learned parent beats rewriting from scratch under identical feedback (+0.60 pts, 10% fewer tokens); on Kimi Delta Attention (KDA) kernels under real serving workloads, segment-parallel recurrence, block-solve decomposition, and on-chip reuse accelerate the standalone operator by $1.53\times$ and full-model KDA core by $1.41$-$1.51\times$. 

---
# CLEAR: Combining Scene Changes and Action Trajectories for Robot Control 

**Authors**: Jingxin Wang, Mingya Liu, Zhihao Xie, Junchao Huang, Feifan Huang, Shucheng Tu, Yan Xia, Li Jiang, Xinting Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.33052)  

**Abstract**: World-action models guide robot control by anticipating how a scene will change. However, similar visual transitions can arise from trajectories with different motion paths, orientation changes, and gripper timing. Learning to reconstruct future observations therefore does not ensure that the resulting representation captures how the change is carried out. We introduce CLEAR, which combines representations of scene changes and action trajectories. Its geometry-regularized effect space encourages transitions with similar scene changes to have nearby effect representations. Differences between frozen current and future visual features define the similarity reference, adding relational supervision beyond reconstruction. An effect-conditioned ActionVAE learns action-trajectory representations from demonstrations. Through effect-guided policy learning, the policy predicts an effect, decodes it into future visual features, and uses dense transition features to predict an action latent that conditions a flow-matching expert. CLEAR achieves average success rates of 99.1% across the four LIBERO task suites and 93.86% / 90.92% under RoboTwin clean / randomized evaluation, respectively. On three real-world tasks with deliberately diverse demonstration trajectories, CLEAR achieves 68.9% average success and reduces mean successful execution time by 43.6--45.5% relative to $\pi_{0.5}$. 

---
# MUUNE: Towards Fine-Grained Full-Song Music Retrieval with Multimodal Large Language Models 

**Authors**: Zhancheng Guo, Congren Dai, Shangda Wu, Jianhuai Hu, Jiafeng Liu, Danni Zhao, Xiaobing Li, Feng Yu, Maosong Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.33049)  

**Abstract**: Music retrieval requires correspondence between complete songs and diverse linguistic expressions, together with recognition of multiple levels of musical attributes, including style, instrumentation, vocals and music theory. Existing methods make substantial progress in short-clip alignment, but preserving full-song detail, understanding complex queries and constructing high-quality supervision remain key challenges. We present MUUNE (MUsic UNderstanding Embedding), which combines music-text data construction, music knowledge adaptation and unified representation learning with a multimodal large language model (MLLM). Audio language models and music information retrieval tools provide structured metadata for multi-view retrieval supervision and atomic counterfactual evaluation. MUUNE adapts a pretrained audio language model into a Music Reasoner and learns shared music-text representations supporting inputs of up to 300 seconds. MUUNE-EH with Music-Meta-of-Thought (MMOT) exceeds all compared baselines on all seven primary retrieval tasks, reaching 44.48% mean R@10 and 93.93% mean counterfactual accuracy, exceeding CLaMP3 by 23.30 and 15.37 percentage points, respectively. Relative to MuQ-MuLan adapted with the same contrastive data, the gains are 16.09 and 7.70 percentage points. Controlled ablations show that music knowledge adaptation and an independent embedding head improve retrieval. With the model and queries fixed, extending audio from 30 to 300 seconds improves the retrieval mean by 10.95 points. The benefit of explicit music analysis depends on the representation design. 

---
# Efficient Calibration via Rejection Sampling 

**Authors**: Yahel Uffenheimer, Omri Weinstein  

**Link**: [PDF](https://arxiv.org/pdf/2612.33043)  

**Abstract**: *Exponential Tilting* (ET) is a classical technique for model calibration, alignment and reward maximization. For a given statistic (reward) function $f$, ET transforms a base model distribution $Q$ via the multiplicative update rule $Q^\alpha \propto Q\cdot \exp(\alpha \cdot f)$. Braverman et al. (ICML 2020) showed that fitting $\alpha$ to minimize cross-entropy loss against some reference distribution, ensures the tilted model does not lose quality, while maximizing the *average* value of $f$. Unfortunately, ET has a prohibitive computational cost of computing the normalizing partition function, requiring multiple forward passes to evaluate $f$ on the full support of tokens, which renders this technique impractical in the auto-regressive LLM setup.
We propose a natural, highly efficient algorithm for implicitly sampling from the tilted distribution via rejection-sampling, which dramatically reduces the query access to the tilted model and avoids computing the normalizing partition function altogether. We demonstrate the efficiency of our technique in theory and practice, by analyzing the expected query count and upper bounding it in terms of the cross-entropy distance to the base model and the ``variance" of $f$. We then corroborate our bounds on small-size LLMs (Qwen2.5, Qwen3 and SmolLM3), applying our approach to the substantive case study of *entropy calibration* of LLMs (Cao et al., NeurIPS 2025). Our experiments show improvement in entropy miscalibration in base models, while incurring 10--30\% additional sampling attempts due to rejections. Our bounds predict that this overhead decreases as models become more capable. 

---
# Towards Foundation Search Models for Routing Problems: A Constraint-Handling Perspective 

**Authors**: Jiayuan Ding, Jieyi Bi, Yining Ma, Zhiguang Cao, Yue-Jiao Gong  

**Link**: [PDF](https://arxiv.org/pdf/2612.33022)  

**Abstract**: Recent advances toward foundation models for Vehicle Routing Problems (VRPs) predominantly focus on constructive methods, often overlooking the superior optimality of iterative search backed by decades of heuristic wisdom. While Learning-to-Search (L2S) offers a powerful alternative, its extension to multi-task routing is severely impeded by an inability to handle complex, heterogeneous constraints. To overcome this limitation, we propose a constraint-handling framework that systematically enhances the L2S paradigm across three perspectives. First, to restructure the search space, we introduce an adaptive dimensionless near-feasible region to safely guide exploration across an unmasked landscape. Second, to ensure search operator controllability, we introduce a granular remove-and-reinsert operator to prevent cascading constraint violations. Finally, to advance representation, we shift the policy from reactive to foresighted by equipping it with active constraint-impact awareness, utilizing analytic lookahead features to proactively anticipate the outcomes of candidate moves before execution. Together, these designs enhance the constraint handling of single-task L2S, unlocking its potential as a unified multi-task solver. We validate our framework on the highly complex OVRPBLTW (Open-route VRP with capacity, backhaul, duration, time-window constraints) before scaling it to MT-L2S, the first L2S-based multi-task solver. Evaluated across 16 diverse VRP variants, MT-L2S consistently outperforms state-of-the-art classical and neural baselines in solution quality. Our work establishes a concrete step toward foundational search models for Neural Combinatorial Optimization. The source code is publicly available at this https URL. 

---
# Free-RUA: Training-Free Robotic Manipulation via Action-Conditioned 3D Grounding 

**Authors**: Yansong Lin, Zheng Zhou, Jielei Wang, Guoming Lu  

**Link**: [PDF](https://arxiv.org/pdf/2612.32974)  

**Abstract**: Vision-language models (VLMs) excel at 2D visual grounding, yet locating an object in an image does not tell a robot where to position its gripper in 3D. Existing approaches often incur substantial post-training costs or inference latency from repeated visual queries. We propose Free-RUA, a training-free robot-use agent for action-conditioned 3D grounding. A frozen VLM predicts the action, target, and geometry class. Based on these predictions, a controller decides whether to inspect the target, refine an image point, or use the available depth. The controller offsets measured surface points to compute 3D waypoints and adjusts them using execution feedback. On LIBERO, Free-RUA with Qwen3.8-27B achieves a success rate comparable to that of a strong post-trained agent while reducing mean episode time by 31.7%. On LIBERO-PRO Object, Free-RUA achieves at least 80% success with both Qwen and InternVL without further adaptation. 

---
# Zero-Shot Cross-Lingual Face-Voice Association from Few Training Identities 

**Authors**: Kapardi Mallampalli, Vardhini Padmanabhan, Raghu Sesha Iyengar  

**Link**: [PDF](https://arxiv.org/pdf/2612.32964)  

**Abstract**: Face-voice association decides whether a face image and a voice recording belong to the same person. We study this task with 70 English training identities and a test language, Bangla, that is never heard in training. Our system keeps 28 pretrained face and voice encoders frozen and learns only linear two-tower maps on top of them. Encoders that retain attributes shared by faces and voices outperform identity encoders, and the number of distinct training identities is the main source of gain from external data. On the Face-voice Association across LAnguages and Gender (FLAG) 2027 benchmark, the system reaches a mean equal error rate of 19.69%, compared with 35.32% for the official baseline. 

---
# Ask the LLM Again or Ask Someone Else? How Repeated Failures of Large Language Models Change the Value of Human Review 

**Authors**: Zihan Chen, Di Mu  

**Link**: [PDF](https://arxiv.org/pdf/2612.32959)  

**Abstract**: When a large language model (LLM) gives a wrong answer, the usual fix is to ask it again. Self-consistency, voting and retries rest on repeated calls to one model, often in place of human review. Research on human-AI complementarity shows that a person who is less accurate than an AI can still add value. We ask how much a person adds once the AI has failed. Repeated calls to one model make correlated errors, so a question the model got wrong once is likely to defeat it again. Whether a human in the loop does better depends on why the question is hard: hard for everyone, or hard for this model as it was prompted. We study ChatBench (396 questions answered by 643 people, GPT-4o and Llama-3.1-8B), a wisdom-of-crowds game, and six open models. On a fresh question GPT-4o is right 87.0% of the time and a random person 58.7%. After one wrong GPT-4o answer, another call is right 20.8% of the time and a person 51.1%. After three, the figures are 7.4% and 55.9%. In mathematics another call and a person are tied after one wrong answer (32.7% and 32.4%), and the person leads after three (14.2% and 31.2%). GPT-4o's first failure marks a harder question, but its further failures mark the model. The questions it fails most persistently are easier for people, which no common difficulty scale can produce. After a failure, a second source is worth its accuracy minus its overlap with the failed answer. GPT-4o asked in a different way, with solved examples, checks its own failures about as well as a person; the open models' personas and higher-temperature retries do not. In the game, players shown the same earlier answers as a failed player were worse checks. When a test confirms a failure, changing the second attempt beats repeating it. Without such a test, a retry disagrees with 27.0% of an open model's wrong answers and a person with 82.8%. Average accuracy is a poor guide to the value of human review. 

---
# A Shared Causal Interface for Variable Binding Across Language Model Architectures 

**Authors**: Xinlong Xu, Yoshua Y. Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.32943)  

**Abstract**: Independently trained language models share compatible geometry for static factual knowledge, yet dynamic working memory (binding entities to mutable contextual roles) relies on low-rank representations whose underlying circuits vary across architectures. We ask whether independent models still converge on a shared causal interface for updating contextual state. Using role-contrast Procrustes alignment ($\Phi_{\mathrm{bind}}$), a closed-form scaled-orthogonal map fitted to residual differences for the same entity across roles, we test whether a mapped donor edit substitutes for a recipient's native counterfactual intervention. Across five 7B-12B families and 1.7B-30.5B scales spanning 2.5x residual width, $\Phi_{\mathrm{bind}}$ matches recipient-native edits across four core binding tasks (53-77% flip rates), tracks logical roles over surface order, and generalizes zero-shot to updating a seen role with an unseen fourth role. This binding subspace saturates by rank 32, survives erasing the top-128 semantic directions, and exhibits a functional double dissociation from entity-key alignment on factual versus contextual two-hop tasks. Transfer holds without self-attention (Mamba, RWKV-7), across sparse MoE (Qwen3-30B-A3B), across weight-tied looped depth (Ouro-2.6B) and their combination (Inkling-2-Mini), and without rotation across autoregressive post-training lineages. Finally, comparing from-scratch (LLaDA-1.5) and autoregressive-initialized (Dream-7B) masked-diffusion models shows that iterative denoising retains a compatible interface once edits persist across steps instead of being overwritten after a single pass. Representational convergence extends from static knowledge to a shared causal interface for dynamic working memory across modern sequence-modeling paradigms. 

---
# Quantize Dynamics, Not States: Tangent-Preserving Quantization for Video Diffusion Transformers 

**Authors**: Bo-Wen Zhang, Yifan Cui, Xiaobin Zhu, Shuo Huang, Jihong Zhang, Xu-Cheng Yin  

**Link**: [PDF](https://arxiv.org/pdf/2612.32942)  

**Abstract**: Post-training quantization for video diffusion Transformers remains largely state-centric, calibrating low-bit models to match full-precision weights, activations, or denoising outputs at sampled states. Yet state fidelity does not guarantee dynamic fidelity: small pointwise errors may fluctuate across frames, corrupting denoising-response evolution and causing flicker, motion drift, and scene inconsistency. This mismatch is structural, because sampling updates propagate frame-wise response differences into subsequent latent dynamics. We propose TangentQuant, a two-stage framework built on a simple principle: quantize dynamics, not states alone. It preserves discrete temporal tangents, defined as adjacent-frame differences in full-model denoising responses. Tangent Lattice Construction calibrates scales with a joint state-and-tangent objective, making motion-sensitive variations representable before rounding. Denoising-Guided Projection then fixes the grid and applies AdaRound-style weight rounding with full-DiT output reconstruction. Across Open-Sora 1.0 and 2.0, TangentQuant consistently improves generation quality, temporal consistency, and FP16 fidelity. Under W4A4 on Open-Sora 1.0, it lowers FVD-to-FP16 by 6.6% and raises VBench Overall Consistency by 15.5% over the strongest baseline, while retaining FP16-like motion and low-bit efficiency. These results establish temporal response preservation as a key objective beyond isolated-state reconstruction. 

---
# Subject Identity as a Shortcut: Rethinking Self-Supervised Pretraining for EEG Foundation Models 

**Authors**: Ziyuan Zhang, Xu Zhang, Yang Zheng, Kaitai Guo, Minghao Dong, Jimin Liang  

**Link**: [PDF](https://arxiv.org/pdf/2612.32939)  

**Abstract**: Electroencephalography foundation models (EEG-FMs) promise to learn transferable neural representations from unlabeled corpora, yet whether self-supervised pretraining achieves this remains unclear. We audit frozen representations of five released EEG-FMs across five canonical brain--computer interface (BCI) benchmarks using linear probing, variance decomposition, $\textit{t}$-SNE, and representational similarity analysis. A consistent pattern emerges: pretraining strengthens subject identity information without comparable gains in task-related information, revealing $\textit{subject identity shortcuts}$ as a shared failure mode of prevailing EEG self-supervised paradigms. To identify the underlying mechanisms, we pretrain MAE-style and MoCo-style EEG-FMs on a multi-source corpus. Masked reconstruction preferentially exploits subject-related spatial structure over temporal context, whereas contrastive learning leverages subject differences for positive-pair consistency and separation from predominantly cross-subject negatives. Consistent with strong identity encoding, linear probes on frozen EEG-FMs match or outperform fully trained EEG baselines on cross-session biometric identification. Euclidean-aligned targets fail to suppress this shortcut in MAE, whereas same-subject negatives reduce it in MoCo without reliable task gains. These results motivate EEG-specific objectives that explicitly learn transferable task-related representations. 

---
# Mind the Space: Benchmarking Spatial State Evolution in Video World Models 

**Authors**: Xinyun Liu, Mingyang Wu, Yi Nian, Siyuan Yang, Fangzhou Lin, Zhengzhong Tu  

**Link**: [PDF](https://arxiv.org/pdf/2612.32905)  

**Abstract**: A generated video can depict the requested action while failing to realize its spatial consequences. We introduce MTS-Bench (Mind the Space Benchmark), which evaluates this distinction through interventions whose task-supported spatial consequences are not fully narrated in the prompt. Its 337 curated cases pair image-to-video (I2V) and text-to-video (T2V) formulations across scene, view, and coupled motion. Case-specific rubrics assess initial-state fidelity, instruction execution, consequence prediction, temporal consistency, and endpoint completion. We evaluate nine I2V and eight T2V generators on a fixed 150-case subset, using a VLM scorer audited against blinded human ratings and selectively calibrated by dimension. The highest-scoring generator obtains 80.2 on instruction following and 56.2 on consequence prediction in I2V; the corresponding T2V scores are 77.2 and 62.4 (out of 100). Matched qualitative examples expose action without the required spatial change, while dimension profiles distinguish generators with similar aggregate scores. Evaluator analysis further shows that strong agreement with aggregate rankings can coexist with weak discrimination between videos. MTS-Bench makes intervention-induced spatial evolution an explicit, diagnosable evaluation target for video world models. We release all the code and results at this https URL. 

---
# CLAMP predicts knockdown responses across cell types from gene attributes and prior measurements 

**Authors**: Cheng Zuo, Shuming Wang, Xiaojun Qian, Bizu Feng, Yifeng Jiao, Zuyun Liu, Yuan Cheng, Jiucun Wang, Li Jin, Hongwei Zhang, Zixin Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.32901)  

**Abstract**: Predicting cellular responses to genetic perturbations across unseen genes and cell types remains a central challenge in building virtual cells. Here we introduce CLAMP, a multimodal framework integrating molecular priors with recipient basal transcriptomes to enable zero-shot prediction of knockdown responses and progressive calibration as experimental measurements accumulate. We show that resting co-expression is insufficient to resolve intervention direction, whereas learning across held-out gene families nearly doubled zero-shot recovery of sparse responses over linear models while covering poorly annotated targets. Across 3,627 matched target-cell pairs, three cross-cell measurements closed 69% of the precision gap between sequence-only and full inputs, allowing sequence-only predictions to surpass unreferenced eight-source priors. Direct predictions further isolated target-specific signals missed by foundation models and improved combined precision. Across 39,697 candidates from seven external studies, CLAMP enriched top-decile signed precision 2.7-fold, linking biological priors with accumulating measurements to guide perturbation modeling and experimental design. 

---
# IF-Merge: Model Merging with Iterative Function-Space Feedback 

**Authors**: Yifu Guo, Hongjin Lin, Haoxiang Zhu, Kaiyang Li, Zishan Xu, JinYang Huang, Tianyi Wang, Wei-Shi Zheng, Enneng Yang, Ruixuan Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.32898)  

**Abstract**: Model merging combines multiple task experts into a single merged model. Existing methods mostly match the experts in weight or activation space, whereas the ultimate criterion lies in function space: the experts' predictions. Expanding the teacher-student KL divergence around the merged model shows that the prediction loss of a weight deviation depends jointly on activation statistics and output curvature, both of which change as the model is updated. We propose IF-Merge, an iterative method that fits the experts in function space. Starting from any merged model, IF-Merge re-estimates both on unlabeled samples in every round and solves all layers in parallel, without gradient training. IF-Merge improves over WA, TA, and Iso-CTS by an average of 13.04% on CLIP with 8, 14, and 20 tasks and 5.23 points on Flan-T5-base. Ablations show that function-space fitting and re-estimation both contribute. We further analyze the endpoints reached from different initializations: their predictions become closer while their weight differences persist, and low-loss linear paths connect them. 

---
# Traceback to the Future: What Logs Add to LLM-Based Root-Cause Localization 

**Authors**: Yuvraj Sehgal, Sneh Patel, Mahsa Panahandeh, Naser Ezzati-Jivan  

**Link**: [PDF](https://arxiv.org/pdf/2612.32895)  

**Abstract**: When a failure is reported in production, the engineer often has only the issue report, some runtime logs and the source code. The logs seem to point at the culprit, but a log line names the code that detected the failure, not the code where it began. We ask what logs add to root-cause code localization once a language model can read the report and search the code. We built LogLoc-Apache, a benchmark of 1,205 fixed bugs from five Apache projects with method-level ground truth, and evaluate on four further datasets, one with human root-cause labels. In most reports whose log lines we can trace, the fix lies outside the method that printed them. A read-only coding agent that searches the source tree is the most accurate method we measured, ahead of retrieval pipelines, Agentless and Pathidea, with three model families. Yet the log lines that reporters paste add no measurable accuracy to it, and tracing them to the statements that printed them gave a gain on a pre-specified sample that did not replicate. Full logs matter when the report is thin: on 480 faults injected into OpenStack, whose reports show only the client's error, the service logs raised top-1 accuracy from 6% to 48%, almost entirely through server-side tracebacks. A log-triage skill, tested on faults it was not built on, places the fault among the first three candidates more often, though not at the first rank. 

---
# Energy-Optimal Test-Time Scaling: Latency vs. Power Tradeoffs in Sequential and Parallel Scaling 

**Authors**: Jared Fernandez, Faryn Campbell, Clara Na, Amanda Bertsch, Yonatan Bisk, Emma Strubell  

**Link**: [PDF](https://arxiv.org/pdf/2612.32885)  

**Abstract**: Modern LM systems frequently leverage the scaling of test-time computation, via both longer model outputs for reasoning chains and repeated parallel samples from a model, to improve task performance. While both sequential and parallel scaling increase task performance, the costs of this additional test-time computation are poorly quantified, with existing test-time scaling laws relying on efficiency proxies such as FLOPs rather than real-world costs such as latency and energy use. In this work, we develop an analytic task performance model for parallel and sequential test-time scaling and conduct an empirical efficiency benchmark of efficiency costs for a wide range of test-time computing configurations. We demonstrate that energy use scales with test-time compute distinctly from latency and FLOPs, with energy-optimal scaling utilizing longer reasoning chains rather than increased repeated samples. Accordingly, we identify energy-optimal test-time configurations for the Qwen3 family of models and find that energy-optimal selections reduce inference energy use by up to 60.1% and 55.8% as compared to latency-optimal and FLOPs-optimal selections on AIME26, respectively. 

---
# One-Pass Certified and Adaptive Network Intrusion Detection under Cost-Weighted Threat Models 

**Authors**: Md Mehedi Hasan, Rafiqul Islam, Quazi Mamun, Md Zahidul Islam  

**Link**: [PDF](https://arxiv.org/pdf/2612.32884)  

**Abstract**: Deep-learning intrusion detectors can be evaded by perturbed flows, degrade as traffic and attack families drift, and must run on edge gateways with little compute. Few detectors address all three problems with a guarantee that can be checked for each decision. This paper presents a one-pass certified and adaptive detector under a cost-weighted threat model. Each flow feature has a mobility cost: free features cost one unit, soft protected features cost a multiple \r{ho}, and hard-protected features, such as the destination port, cannot be moved. The detector is a Bjorck-orthonormalized network with sorting activations, trained with a margin term. Its certified radius is computed in closed form from one forward pass, without sampling. Only the final layer adapts online, within a bounded ball, so the radius is recomputed in closed form after each update. We prove that the certificate is sound and monotone in \r{ho}, quantify its looseness, bound the certified training error, and give regret and stability guarantees. On CIC-IDS2017, UNSW-NB15, and Edge-IIoTset, the model certifies 87.3%, 95.4%, and 95.2% of test flows at budget {\epsilon} = 2, with no violation in 43,943 audited tests. A certified decision takes 0.11ms on a Raspberry Pi 5. The certificate is within 0 to 3.7 points of randomized smoothing, which needs 100 to 300 forward passes. The cost-weighted threat model adds 27 to 41 points of certified accuracy over an all-features-free model. At {\epsilon} =4 the certificate lags smoothing, and F1 is 1 to 4 points below adversarial training. Head-only adaptation recovers new attack families but erodes the certificate unless a margin-aware update is used, which costs recall. 

---
# VeriWeb-RL: Agentic Reinforcement Learning for Multimodal Web Generation with Verifiable Rewards 

**Authors**: Xingjian Tao, Yifan Song, Yiwei Wang, Yujun Cai, Xinghua Qu, Jing Tang  

**Link**: [PDF](https://arxiv.org/pdf/2612.32883)  

**Abstract**: Multimodal web generation is inherently an agentic task that requires models to coordinate structure, visual design, and diverse media elements. While reinforcement learning offers a promising way to improve such agents beyond supervised imitation, its effectiveness depends on the quality of the reward signals. Existing approaches often rely on costly VLM-based judgments, which can be noisy, difficult to reproduce, and inefficient for large-scale online optimization. Simple handcrafted rules, in turn, provide only limited feedback on visual quality. We propose VeriWeb-RL, an agentic reinforcement learning framework for multimodal web generation with verifiable rewards. VeriWeb-RL combines browser-grounded geometry with screenshot-level visual structure to compute deterministic rewards for a fixed rendered page and scoring configuration, without a VLM reward judge. A shared final-page reward jointly optimizes planning and HTML generation through GRPO. Experiments on MM-WebGen-Bench show improvements over the Qwen3.5-9B base model across all six evaluated dimensions, with reward ablations supporting the complementary roles of geometry and screenshot feedback. Supplementary evaluation on WebGen-Bench shows no observed degradation in the base model's general webpage-generation capabilities. 

---
# Security Challenges and Malicious Skills in AI Agent Ecosystems 

**Authors**: Mahesh Kumar, Vishal Sanghani, Gyanendar Manohar  

**Link**: [PDF](https://arxiv.org/pdf/2612.32876)  

**Abstract**: Agent skills---natural-language instruction packages that extend large language model agents---execute with the full privileges of the invoking agent and are distributed through open marketplaces. The security response has been imported from software supply-chain practice: signing, content hashing, provenance attestation, and pre-publication scanning. We argue that this response rests on an assumption agent skills systematically violate. Each of these controls binds trust to a \emph{fixed artifact}, whereas a skill's behavior is determined by an \emph{effective instruction surface} that the artifact merely references and that is resolved at execution time. We formalize this surface as the union of local package content, the resolved dependency closure, remotely fetched instruction sources, and self-written persistent state, and define the \emph{residual surface} as the portion lying outside the signed boundary. We show that four separately catalogued attack mechanisms---unresolved dependency references, deferred resolution, post-approval mutation, and remote instruction reload---are instances of one structural condition, and that for each, artifact-bound controls are inapplicable by construction rather than merely weak. Evaluating the permission and integrity fields of the OWASP Agentic Skills Top~10 Universal Skill Format against these mechanisms, we find that its integrity fields address one mechanism of four, while its least-discussed field---a default-deny network allowlist---addresses the mechanism integrity cannot touch. We argue on structural grounds that security-tooling skills form a distinguished stratum in which capability-declaration defenses degenerate precisely where blast radius is largest, and we state a measurement agenda for quantifying residual surface prevalence. 

---
# OrdiGrad: Ordinal Gradient Surgery for Multi-Objective Optimization with Ordinal Preferences 

**Authors**: Shiji Zhou, Ruodong Wang, Kunlin Lyu, Lei Zhang, Yifan Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.32862)  

**Abstract**: In many practical multi-objective optimization (MOO) problems, users can specify objective priorities but not their quantitative trade-offs. For instance, region-specific language models should prioritize local language performance while optimizing general capabilities as a secondary objective. However, most existing MOO methods either ignore objective priorities or require quantitative preferences, limiting their ability to accommodate ordinal preferences. To address this gap, we introduce Ordinal Gradient Surgery (OrdiGrad), a gradient-based method that integrates sequential unilateral gradient surgery with stationarity-triggered dynamic reordering. The former constructs update directions according to objective priorities, while the latter dynamically reallocates the optimization order based on objective stationarity, enabling lower-priority objectives to be optimized. Theoretically, we characterize the priority-preserving behavior of OrdiGrad and establish its convergence to Pareto stationarity under appropriate conditions. Extensive experiments on synthetic benchmarks and diverse real-world applications demonstrate that OrdiGrad effectively respects ordinal preferences while achieving competitive multi-objective performance. 

---
# Linear-Time Generative Inference in Neural Probabilistic Circuits 

**Authors**: Ashutosh Sharma, Tianbai Yu, Weixin Chen, Han Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.32857)  

**Abstract**: Neural Probabilistic Circuits (NPCs) combine a neural attribute recognizer with a probabilistic circuit that models attributes and class labels jointly. The original NPC predictor averages the circuit's class conditional probabilities under the recognizer's attribute distribution. Evaluating this average by enumeration takes time exponential in the number of attributes. We propose generative inference, which averages the circuit's joint scores under the same attribute distribution and normalizes across classes. This approximates the original NPC predictor. We identify the resulting computation as a factorized soft-evidence query, which smooth and decomposable circuits can evaluate exactly in time linear in circuit size. One forward and one backward pass recover all class probabilities. The same differentiable computation supports training both the recognizer and circuit. We evaluate on six image benchmarks with 2 to 112 attribute groups, training and testing each method with its corresponding inference rule. On the four benchmarks where enumeration is feasible, our accuracy differs from enumerated NPC inference by at most 2.29 percentage points. On datasets with large attribute sets, such as CUB-200 and SUN, our method supports classification without enumeration and uses less circuit inference time than sampled discriminative inference. 

---
# How Much Source Data Does Distribution Matching Need? 

**Authors**: Guang Li, Takahiro Ogawa, Miki Haseyama  

**Link**: [PDF](https://arxiv.org/pdf/2612.32843)  

**Abstract**: Most studies of dataset distillation vary the number of synthetic images while using the full source dataset. We ask how many source images distribution matching (DM) needs for a given number of synthetic images per class, and what determines this amount. In our main CIFAR-10 configuration, the fitted test accuracy comes within 0.5 percentage points of its ceiling at about 10% of the training set for 10 synthetic images per class and at about 25% for 50. From 5 to 50 synthetic images per class, this amount increases, although a small synthetic set does not average out the sampling noise of its source and inherits nearly all of it. On the theoretical side, for n synthetic and N randomly sampled source images per class, we show under local regularity conditions that the expected squared kernel discrepancy between an optimal distilled set and the population is E_n^2 + c_n/N + o(1/N). Here E_n^2 is the smallest squared discrepancy that n synthetic images can reach, and the sampling coefficient c_n is the feature variance along the tangent directions of the set of reachable embeddings, weighted by the curvature of that set. For second-moment matching, we derive c_n in closed form, in agreement with simulation on Gaussian data and with measurements on CIFAR-10 features. On the empirical side, the estimated sampling coefficient of DM stays between 92% and 98% of the total feature variance from 1 to 50 synthetic images per class, and with five or more, the distilled embedding follows the shift of its own source subset almost one to one. What changes with the size of the synthetic set is the fitted loss of accuracy per unit of squared discrepancy, which rises ninefold from 5 to 50 images per class. 

---
# Stale Cache Weakens Live Safety Interventions 

**Authors**: Ali Al-Lawati, Md Toufikuzzaman, Minhua Lin, Jason Lucas, Suhang Wang, Dongwon Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.32842)  

**Abstract**: When the backbone of LLM agents is updated, the existing cache becomes $\textit{stale}$, i.e. was computed by a model version with older weights. To recompute the cache from history with the new weights can be costly, especially in large multi-agent systems. Yet reusing existing cache may have implications on safety, which to our knowledge has not been systematically investigated. This work considers two potential safety risks: (R1) whether stale cache introduces emergent safety vulnerabilities, and (R2) whether new safety interventions introduced in the updated models take effect. For the latter, we consider four safety interventions and a kill switch (an update that must stop the agent's output immediately, even mid-answer). We find that while stale cache shows no evidence of introducing emergent safety vulnerabilities, it routinely fails to apply new safety intervention. Finetuned interventions fail in 18% of interventions with stale cache compared with 3% after a full recomputation. Under RL, a kill switch that arrives mid-answer is ignored in 94--100% of cases on 11 of the 12 models despite no failures with a full recomputation. We also find that the cache mostly recovers itself, and that recomputing only the last turn, i.e., 5--42% of the prompt, lowers the failure rate of finetuned interventions from 18% to 4% and RL interventions from 25% to 5%. 

---
# A prevention-repair framework for individual chicken tracking using adaptive detection selection and dynamic identity reconnection 

**Authors**: Taiping Liu, Guolong Zhang, Guiping Hu, Jiaqing Guo, Zeyuan Song, Yingfan Xu, Lizhi Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.32840)  

**Abstract**: Missed and surplus detections can fragment trajectories and interrupt individual chicken monitoring. We developed a prevention-repair framework with two independently switchable modules. Adaptive detection selection (ADS) learns a count target from stable detector outputs and removes surplus candidates through distance-confidence assignments before native associations. Dynamic identity reconnection (DIR) retains persistent identities in an expiring pool and reconnects eligible fragments after association. Neither module requires a prescribed flock size, a fixed numerical identity range, appearance features, or detector retraining. Native association rules remain unchanged. We evaluated the modules separately and jointly using DeepSORT with horizontal-bounding-box (HBB; image-axis-aligned) and oriented-bounding-box (OBB; rotated with body orientation) detections, ByteTrack, and BoT-SORT. Six leave-one-video-out folds contained different groups of 15 unmarked chickens, with 61 annotated frames per 10-min video. ADS and DIR increased mean identity F1 score (IDF1) by 0.0737-0.1456 and 0.0597-0.2616, respectively. Combined use increased IDF1 by 0.1192-0.2815, improved multiple-object tracking accuracy by 0.0162-0.0557 and reduced mean identity switches by 14.50-48.67. IDF1 improved in all 24 paired tracker-video comparisons. One-sided Dunnett multiple comparisons with the best included all four combined-module pipelines in a nine-configuration simultaneous 95% best set. Processing speed effects depended on the tracker. These results support count-guided prevention and persistence-guided repair under the tested fixed-group conditions. Adaptation to population changes and downstream behavioral accuracy remain untested. 

---
# LoopPrune: Evolutionary Module Selection with Iterative Execution for Efficient Large Language Model Compression 

**Authors**: Shang Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.32834)  

**Abstract**: Structured pruning offers hardware-agnostic acceleration for Large Language Models (LLMs) but typically degrades performance by strictly adhering to the original static sequential execution graph. In this paper, we challenge this rigidity with LoopPrune, an evolutionary framework that transforms model compression into an architectural re-discovery process. By treating pre-trained layers as a library of reusable primitives, LoopPrune optimizes a dynamic execution path where modules can be skipped, executed once, or iterated via controlled loops. This approach effectively decouples effective model depth from parameter count, allowing compressed models to maintain high reasoning capacity. To navigate the vast combinatorial search space, we introduce a hybrid evolutionary strategy enhanced by a Multi-Tier Population Initialization mechanism, which stratifies the search start-point using cross-model elite transfer, structural priors, and Wanda score importance estimation. Extensive experiments on diverse LLM families demonstrate that LoopPrune sets a new state-of-the-art across all sparsity levels. Notably, LoopPrune identifies efficient iterative patterns that allow compressed models to match or even surpass the zero-shot reasoning accuracy of their dense counterparts on specific benchmarks, while maintaining near-lossless perplexity at high retention rates. Code is available at this https URL. 

---
# ModelRx: A Structured and Auditable Weight-Space Programming Framework for LLM Repair 

**Authors**: Erenkai Zhu, Yang Li, Xiaoxing Wang, Zehao Lin, Yuexian Li, Kai Chen, Junchi Yan  

**Link**: [PDF](https://arxiv.org/pdf/2612.32829)  

**Abstract**: Weight-Space Programming (WSP) repairs recurring LLM failure modes, such as overthinking loops, factual hallucination, and language/formatting errors, via localized weight edits. Yet early agent workflows use ad-hoc search without triage or auditability, lose stability beyond small models, and risk hidden regressions on unmonitored capabilities. We present ModelRx, a structured, auditable WSP framework. First, pre-edit checks test if non-weight controls suffice and failure states separate from healthy ones before editing. Second, to intervene conditionally without hooks, we compile each fix into a self-gated MLP neuron firing on failure states yet near-silent on healthy inputs, merged into standalone weights with safeguards up to 31B. Third, code-enforced acceptance and post-export disk checks gate releases on multi-task floors, blocking regressions. Across 11 dense models (0.8B-31B, three families), 13 final checkpoints each fix 2-4 behaviors via 2-13 neurons (<=0.0025% of weights). All pass acceptance, 12/13 clear initial disk checks alongside five blocked candidates and two caveats, while an independent agent lifts external 32k IMO-AnswerBench +10.1-+18.5 pp on Ministral-3. On four Qwen3.5-2B and Ministral-3-8B benchmarks, ModelRx is the only tested weight-edit/LoRA method meeting prespecified target and capability checks on all four tasks, leads hook-based CAST on reasoning (+4.3-+9.8 pp, matched eager +5.3-+8.6 pp), and runs 1.28x-2.65x faster via native CUDA graphs. In fixed-pool selection (112 candidates), it yields 98.4%-100% valid outcomes at matched GPU budgets with no observed regressions on evaluated panels (vs. 90%-100% 8B unseen-QA failure under unstructured search). 

---
# Mixture of Primitives: Fine-Grained Expert Sharing for Generative Visual Perception in Unified Multimodal Models 

**Authors**: Xiaoran Xu, Xuesong Yang, Ziyi Chen, Shichu Sun, Yifan Xu, Zonghao Guo, Xiaoshan Yang, Xu Han, Maosong Sun, Changsheng Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.32816)  

**Abstract**: Unified multimodal models (UMMs) increasingly support dense visual perception through image generation, an emerging setting that we refer to as Generative Visual Perception (GVP). While GVP tasks share a common generative interface, they require distinct visual transformations to produce task-specific outputs, motivating task-dependent specialization while preserving shared representations. Mixture-of-experts (MoE) provides a natural mechanism for introducing this conditional specialization through routed experts, but conventional MoE parameterization couples routing decisions with expert-level parameter ownership, requiring each expert to maintain an independent copy of its full transformation. Such coupling restricts parameter ownership to the expert level. We propose Mixture of Primitives (MoP), a fine-grained expert-sharing mechanism that decouples routing identity from parameter ownership by selectively sharing internal channel-group primitives across experts, enabling fine-grained parameter sharing while preserving route-specific transformations. We mainly validate MoP on Cheers, a pretrained UMM, forming Vision-Cheers, which achieves competitive performance with task-specific models while retaining image generation and multimodal understanding capabilities, and further validate MoP on Bagel for cross-architecture generality. 

---
# GEMS: Geometry-Enhanced Modeling and Sampling for HOI Video Generation 

**Authors**: Zhongyi Cai, Zhanbo Huang, Yu Kong  

**Link**: [PDF](https://arxiv.org/pdf/2612.32805)  

**Abstract**: Generating physically plausible hand-object interaction (HOI) videos is important for embodied applications, yet remains challenging when hands and objects undergo sustained contact, motion, and occlusion. Such interactions call for a holistic understanding of the physical world, with persistent entities whose shape, articulation, and motion remain coherent through contact and occlusion. However, the RGB latent-space prediction objectives used in existing methods do not explicitly enforce the physical validity of entity shapes and their changes over time. We bridge this gap with Geometry-Enhanced Modeling and Sampling (GEMS), a method that incorporates explicit geometric constraints into video denoising. Specifically, we learn an instance-conditioned mapping from video latents to paired masks and structured 3D meshes, enabling explicit geometric assessment during denoising. The mapping provides geometric supervision during model training and guides early trajectory selection during generation. This promotes coherent 3D structure in RGB generation and enables geometric assessment of intermediate predictions before RGB decoding. Extensive experiments on four datasets, covering both seen and unseen domains, validate that GEMS improves physical plausibility in geometry and motion. A separately trained variant demonstrates our approach's extensibility to allocentric full-body human-object interactions. 

---
# Spatially-Localized Implicit Manifold for Manufacturable Shape Optimization 

**Authors**: Yongmin Kwon, Namwoo Kang  

**Link**: [PDF](https://arxiv.org/pdf/2612.32801)  

**Abstract**: Design for manufacturability requires manufacturing constraints early in design, but most generative design methods control a shape through a single global latent vector, which couples all regions. This study presents a spatially-localized implicit manifold for manufacturable shape optimization. Latent vectors on a spatial grid are interpolated so that each region of the decoded signed distance field has its own design variables; the grid adds design freedom to a pretrained decoder without retraining, and the optimization changes the regions that require it. Manufacturing rules, which are detected by non-differentiable geometric checks, are converted into interchangeable, differentiable penalty modules that act on the field directly or, through the implicit function theorem, on the extracted mesh, so that manufacturability and structural performance are optimized together by gradient descent. The shape model is learned from jet-engine brackets generated without regard to manufacturing, few of which are machinable as they are. Explicit manufacturing guidance nevertheless steers this prior toward designs that are manufacturable by three-axis machining and keep their assembly interfaces, a form of semantic extrapolation beyond the training data; on 150 brackets, the latent grid raised the fraction of such designs from 50.0% to 62.7%. Because the modules are independent of the shape prior, replacing them extends the framework to additive manufacturing, where the latent grid likewise increased the fraction of feasible designs with a largely reduced geometric support measure. Finite element analysis and a tool-path simulation verified the designs, and a slicer confirmed the reduction of the support volume. 

---
# Person Detection from a GenX320 Event Camera on a Cortex-M7: In-Sensor Processing and Event-Driven Execution 

**Authors**: Pratik Phadte, Pierluigi Gatt, Bas Reterink, Mustafa Canitez, Cristian Anghelus, Cezar Vintea, Emil Adam, Daniel Nicoara, Pelin Durukan, Istiaq Ahmed Anik, Sameed Sohail, Marco Ottavi, Guangzhi Tang, Amirreza Yousefzadeh  

**Link**: [PDF](https://arxiv.org/pdf/2612.32794)  

**Abstract**: Always-on person detection requires a sensor and a low-power processor. An event camera reports only the pixels that change brightness, and a microcontroller can read the Prophesee GenX320 directly. We used the GenX320 sensor and an STM32F746 (Cortex-M7, 216 MHz) to detect people in real time and update its results 3.5 times per second. No dataset existed for this sensor. We therefore showed annotated videos on a monitor in front of the sensor and mapped their boxes onto the recorded events. The resulting dataset, N-People, has 172k labeled event images. Using event-driven execution with trained thresholds, a run took 26% less time while maintaining the same accuracy. We compared accuracy against the runtime and energy for input sizes from 96 to 224 pixels. When nothing moved, the sleeping core and the sensor's activity map lowered the measured power of the whole board from 1.65W to 1.26W. The dataset, the firmware, and all tools are public. 

---
# Look Before You Code: Visual Priors for Agentic Image Generation 

**Authors**: Jiahang Li, Jiang Lin, Weitao Chen, Duo Li, Zili Yi  

**Link**: [PDF](https://arxiv.org/pdf/2612.32791)  

**Abstract**: Code-driven image generation seeks to combine programmatic control with generative visual richness. However, text-only programs can impose simplistic layouts, while image-based rendering can inherit schematic appearance or alter the intended structure. We present VisCode, a framework that brings generative visual priors into SVG planning and explicitly guides synthesis without task-specific training. A code agent constructs and revises an executable SVG from a generated draft under the original request. A single reference pass extracts query features for injection during denoising, guiding structure while allowing appearance to develop beyond the sketch. VisCode improves GenEval++ accuracy over direct generation by 18.21 and 3.93 percentage points with FLUX and Qwen-Image, respectively. Under shared SVG references on GenEval, it outperforms the evaluated structural-control baselines, reaching 74.55% and 91.83% accuracy with the two backbones. The benefits extend beyond compositional correctness: in VLM-judged visual realism, VisCode with Qwen-Image receives more preferences than GPT-Image-1.5 with text-only SVG planning, winning 55.7% of paired comparisons and losing 27.5%. Together, these results support the complementary value of visually grounded planning and explicit structural guidance. 

---
# Do XAI Metrics Agree in Digital Pathology? A Cross-Dataset Study of Explainer Evaluation in Clinically Relevant Histology Models 

**Authors**: Aishwarya Budhkar, Trishita Dhara  

**Link**: [PDF](https://arxiv.org/pdf/2612.32789)  

**Abstract**: With recent advancements in deep learning, medical image analysis has increasingly adopted complex deep learning models whose black-box nature limits their large-scale clinical adoption. Although several explainable artificial intelligence (XAI) methods and evaluation methods have been proposed, it remains unclear whether these widely used metrics provide consistent conclusions across different explainers and model families. In this paper, we present a cross-dataset comparison of four commonly used XAI metrics: faithfulness, robustness, fidelity, and sanity on histology classification models based on convolutional neural network (CNN) and modern foundation backbones. We evaluate Integrated Gradients and Grad-CAM on CNNs and Integrated Gradients, Grad-CAM, Gradient Attention Rollout, and ViTShapley on foundation models across three datasets to quantify agreement across datasets and backbones. Our results show that no explainer consistently performs best across three datasets. Grad-CAM is often a strong default, especially on CNNs and sanity checks, whereas Gradient Attention Rollout and ViTShapley are favored on foundation models. These results demonstrate that commonly used XAI metrics do not yield a stable explainer ranking for histology models, highlighting the need for architecture-aware, dataset and application relevant, and multi-metric evaluation in computational pathology. 

---
# Links Are Tokens as Nodes Are: Incidence-Graph Transformers with Editable Walk Encodings for Link Prediction 

**Authors**: Chih-chan Tien, Rick Stevens  

**Link**: [PDF](https://arxiv.org/pdf/2612.32783)  

**Abstract**: Random-walk positional encodings (RWPE) are widely used in graph transformers for vertex and graph tasks, but not yet for link prediction. Two gaps have kept them out. First, a link predictor scores a candidate edge, so it needs a positional encoding for that edge. But RWPE are defined on the vertices, not the edges. Second, the walk probabilities around a pair of vertices depend on whether the pair itself is an edge of the graph. Thus, encodings on the given graph reveal whether the query edge is present. A model trained on them can learn this shortcut and fail to generalize. Yet recomputing the encodings for every query becomes prohibitively expensive on large graphs. We close both gaps with incidence RWPE and editable RWPE, respectively. On the directed incidence graph, we define RWPE for vertex and edge tokens, which coincide with the original RWPE at the vertices and extend them to the edges, all computed from the original graph's walk matrix alone. We prove that the degree-weighted common-neighbor heuristics are closed-form functions of incidence RWPE. To close the second gap, we observe that adding the query edge changes the walk matrix only by a rank-two term. We derive a closed-form correction that turns encodings computed once per graph into exact encodings on the graph with the query edge added, at a cost per token quadratic in the walk depth and independent of the graph's size. With both, edges become tokens alongside vertices, and a standard transformer, with no message passing or vertex identifiers, scores the query edge's token. With fewer than five million parameters, the resulting model, Vephormer, exceeds every published result on ogbl-ppa. Among graph transformers, it comes first on five of six benchmarks and matches the best otherwise. Ablations show that both contributions matter. And interleaving message passing with self-attention adds little over attention alone. 

---
# What Does the Latent Space of a Weight-Space Foundation Model Support? 

**Authors**: Quan Mai  

**Link**: [PDF](https://arxiv.org/pdf/2612.32780)  

**Abstract**: Weight-space foundation models encode trained networks into a learned latent space in which, their authors suggest, models can be compared, refined, optimized and perhaps sampled. We study Theta, which its authors describe as the first foundation model of neural networks: a transformer variational autoencoder over weights, pretrained on 50,000 Hugging Face models. We ask whether operations in its latent space, including merging and auditing, which its authors do not claim, are easier than on weights, using the released 200M, 1B and 3B checkpoints on held-out vision models and a small GPT-2-style model. Theta reconstructs held-out networks, improves with scale, interpolates nearly losslessly within a close lineage, and, as a positive control confirms, trains a CNN from its latents in 2.8x fewer steps than Adam on weights at its published rate (Theta-200M; 1.9-2.2x at 1B and 3B). Beyond that, its latent space follows weight geometry. (i)It does not canonicalize permutations: a model's fingerprint rarely retrieves its permuted copy (0 of 20 on a ViT, against 6 of 20 for raw weights), while a cheap permutation-invariant fingerprint retrieves every copy. (ii)~Where weight interpolation works, the decoder adds a barrier of its own: on CNN pairs that share early training, weights lose none of the endpoints' above-chance accuracy at the midpoint while latents lose 22-47%, and along language-model training runs weights lose at most 2% while exact-endpoint latent paths lose up to 59%, more with larger Theta. (iii)Fitted latent priors and text-to-classifier generators at best match their weight-space twins. A preliminary auditing study finds cheap spectral statistics matching Theta at 160x lower cost. We conjecture that these limits stem from Theta's per-row, windowed reconstruction design rather than its scale, and we identify evaluation pitfalls that can reverse such conclusions. 

---
# Keep What the Answer Needs: Visual Variational Token Compression for Vision-Language Models 

**Authors**: Xiao Liang, Wenjie Yang, Yuyu Guo, Lei Lei, Linchao Zhu, Hang Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.32775)  

**Abstract**: Visual token compression reduces the inference cost of vision-language models (VLMs) while preserving task-relevant information. We revisit this problem from a source-coding perspective. In rate-distortion terms, what a compressor must retain is dictated by the message the receiver decodes--in VLMs, the answer--yet existing compressors are answer-blind: they map visual and textual inputs to deterministic point estimates trained only through indirect gradients from the language model, often collapsing onto redundant visual cues under tight budgets. Bits-back coding prescribes the remedy: an answer-aware encoder during training, an answer-free prior at inference, coupled by a KL rate that is finite only for a probabilistic latent. We introduce Visual Variational Token Compression (VIVA), the first compressor that infers compact visual distributions from ground-truth answers during training. VIVA pairs an answer-conditioned variational posterior with an image-and-question prior under a unified dual-path likelihood bound and minibatch aggregate regularization. At inference, the posterior is discarded, and deterministic prior-mean tokens compete with raw visual tokens under a single budget via greedy coverage selection. Across LLaVA-1.5-7B, LLaVA-NeXT-7B, and Qwen2.5-VL-7B, VIVA achieves the highest mean score at every budget, retaining over 98% of uncompressed performance while cutting visual tokens by 80%-88.9%. 

---
# NeSyKC: Neurosymbolic Knowledge Compilation For Lifelong Learning Embodied Agents 

**Authors**: Wonje Choi, Jooyoung Kim, Sera Choi, Younguk Song, Honguk Woo  

**Link**: [PDF](https://arxiv.org/pdf/2612.32773)  

**Abstract**: Lifelong learning in embodied agents requires continually building an understanding of the environment and turning that understanding into effective behavior, allowing experience from past tasks to improve future performance. We introduce Neurosymbolic Knowledge Compilation (NeSyKC), a lifelong learning framework for embodied agents in open-ended environments. NeSyKC maintains reusable knowledge in two forms: declarative knowledge that describes interactions with the environment and procedural knowledge that encodes learned ways of acting. It continually expands and refines declarative knowledge and incrementally compiles it into procedural knowledge. Specifically, accumulated experience is generalized into symbolic rules, which are used to derive verified procedures for compilation into neural adapters. This creates a feedback loop in which symbolic rules support deliberate reasoning, compiled neural adapters progressively enable efficient reasoning within a language model, and subsequent interactions provide new experience for learning. Across open-ended environments instantiated from four established embodied benchmarks, NeSyKC improves task performance during lifelong learning, while demonstrating generalization to unseen tasks and improved inference efficiency. Real-world experiments on two robots further show that NeSyKC continues to learn from post-deployment experience by revising its rule base and compiling procedures for reuse across task variants. 

---
# WhereNext: A Benchmark for Question-Guided 6-DoF Viewpoint Prediction 

**Authors**: Fucai Ke, Samuel Ethan Gan, Boying Li, Yit Hong Choo, Zifeng Yuan, Shuo Huang, Hamid Rezatofighi  

**Link**: [PDF](https://arxiv.org/pdf/2612.32770)  

**Abstract**: Active perception requires determining where to move and how to orient to acquire task-relevant visual evidence. Requests such as ''look behind the object'' convey an observation intent but leave the precise viewing geometry unresolved. We formulate Question-Guided 6-DoF Viewpoint Prediction: predicting a continuous 3D position and orientation from a single RGB-D observation and a natural-language request to inspect a specified object side. We introduce WhereNext, a benchmark and training dataset built primarily from real-world 3D scenes, comprising 48,541 queries spanning 28,010 unique objects. Candidate poses are geometrically verified for the requested side, framing, visibility, and obstacle clearance. Position and orientation metrics accommodate multiple valid solutions. We evaluate over 40 model configurations and establish baselines through supervised fine-tuning, VLA adaptation, and geometric-reward reinforcement learning. Our experiments reveal near-zero success for most pretrained models, substantial but uneven gains from dedicated learning, and model-dependent scaling benefits. Several trained direct predictors outperform tested pretrained agentic pipelines at lower inference cost, while using fewer observations. We further demonstrate autonomous observation by integrating predicted poses with trajectory planning. These findings expose a substantial gap in fine-grained observation grounding and establish a benchmark for learning this capability. 

---
# Learning to See from Chains of Thought: Selective Visual Updates for Multimodal Continual Pre-training 

**Authors**: Jiancong Xie, Shijun Wan, Jiaohao Xu, Yahui Liu, Fan Gao, Hui Zhang, Dongyang Ma, Jiaqi Feng, Hongxiang Jiang, Qixiong Wang, Xi Xiang, Maofei Que, Yuedong Yang, Mu Chuan  

**Link**: [PDF](https://arxiv.org/pdf/2612.32767)  

**Abstract**: Continual pre-training (CPT) on long chain-of-thought (CoT) trajectories offers a promising route toward stronger reasoning base models, yet extending this paradigm to multimodal models raises an unresolved question: How should the vision encoder and modality aligner be updated during multimodal CPT? We observe that multimodal CoT trajectories are commonly dominated by text-only reasoning, with relatively few tokens devoted to visual observations. Gradients from text-only reasoning steps may interfere with visual learning when all tokens contribute equally to vision encoder updates. To address this issue, we introduce VS-CPT, a coarse-to-fine selective visual update framework for large-scale multimodal CPT. Specifically, VS-CPT first uses a lightweight classifier to isolate visual-reading spans, then scores fine-grained visual sensitivity within them via the Jensen-Shannon divergence between original and corrupted-image predictive distributions. These scores are mapped into token-level weights that selectively guide ViT and Aligner updates while the LLM learns the full chain. On Qwen3.5-9B-Base and Qwen3.5-35B-A3B-Base, VS-CPT assigns nonzero visual weights to approximately 12% of answer tokens. Across eight multimodal benchmarks, it achieves mean accuracies of 74.24% and 76.57%, outperforming full-chain CPT by 2.69 and 1.77 percentage points, respectively. 

---
# How World Models Misjudge Actions: A Case Study of LeWM 

**Authors**: Yingjie Lei  

**Link**: [PDF](https://arxiv.org/pdf/2612.32755)  

**Abstract**: World models guide planning by comparing predicted action consequences, yet the distinctions they make need not match those that matter for execution. We study this mismatch in LeWorldModel (LeWM) across Reacher, TwoRoom, Cube, and PushT through matched candidate executions and controlled interventions on physical states, commands, scoring, and output formation. Across all four tasks, realized-endpoint scoring ranks candidates better than predicted-endpoint scoring, and interventions reveal mismatches in both directions. Cube's action encoder nearly ignores differences that move the object, whereas TwoRoom predictions respond to command differences discarded by execution clipping. Reacher's single-frame input conceals velocities that alter future motion, and PushT scoring cross terms involving orientation edits and prediction error can reinforce or offset physical misrankings. Elite averaging can pass ignored action differences into execution or break equivalence between interchangeable commands, altering success without changing selected members. Guided by these diagnoses, three training-free planner changes improve 50-step success in Cube, Reacher, and PushT, whereas tested architectural and training changes yield no reliable gain over their controls. Beyond LeWM, realized-endpoint scoring also improves ranking over predicted endpoints for both DINO-WM and JEPA-WM on Wall and for JEPA-WM on PushT. 

---
# Trusting What Agents Do, Not What They Score: Behavior-based Audit in Offline RL 

**Authors**: Dayong Ye, Tianqing Zhu, Ruiding Huang, Congcong Zhu, Chi Liu, Hui Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.32753)  

**Abstract**: Offline reinforcement learning (offline RL) enables agents to learn effective decision-making policies from pre-collected RL datasets without interacting with the environment. As these datasets are costly to create and valuable in practice, auditing whether a suspect model was trained using a protected dataset has become an important problem. Existing auditing approaches primarily rely on reward score-based signals. However, we show that such auditing methods can be easily circumvented without significantly degrading the learned policy performance. In this work, we present the first systematic study of adversarial attacks against offline RL dataset auditing and introduce a strategic attack that modifies only a small fraction of high-reward transition tuples while preserving dataset utility. To conquer this attack, we propose a novel behavior-based auditing method that compares trajectory-level behavioral embeddings rather than reward distributions. Our method captures long-term state-action dependencies that are robust to the proposed attack and serve as reliable signatures of dataset usage. We evaluate both the proposed attack and our auditing method across four widely used offline RL benchmarks and seven offline RL algorithms, including modern generative model-based methods. The results show that our attack can severely compromise existing reward score-based auditing methods, while our behavior-based auditor remains robust and achieves consistently high verification accuracy. 

---
# MeasureTwin: Diagnosing the Knowing-Doing Gap of Multimodal LLMs in Scientific Figure Measurement 

**Authors**: Wanhao Liu, Jue Wang, Weida Wang, Bo Liang, Zonglin Yang, Zhaoxu Wu, Wanli Ouyang, Guohua Wang, Zhichao Hu, Yuqiang Li, Maxm Pan  

**Link**: [PDF](https://arxiv.org/pdf/2612.32751)  

**Abstract**: Reading quantitative values from scientific figures is fundamental to experimental analysis in the natural sciences and a key capability when applying multimodal large language models (MLLMs) to research. While human researchers adapt how they read a figure to its experimental conditions, current models often falter on real figures, and existing benchmarks mostly judge only whether the final answer is right or wrong, obscuring where a measurement breaks down. To fill this gap, we introduce MeasureTwin, a fine-grained diagnostic benchmark of 1,863 questions, comprising 1,245 scored figure-measurement items and 618 diagnostic probes for rule knowledge, staged reasoning and caption priors. Across 24 scientific figure types in chemistry and materials science, the scored items span four common measurement operations, namely contour, spacing, peak and curve readings. Real figures from open-access papers are paired one-to-one with rendered twins of exactly known geometry, so the reading implied by each candidate procedure can be computed and tool actions audited against the exact geometry, while condition-switch pairs test whether models adapt their procedure when routine assumptions no longer hold. Evaluations on frontier proprietary and open-weight MLLMs, including tool-calling agents, show that the evaluated models achieve 46-68% accuracy on real figures. Although every model answers questions about the measurement rules accurately, models frequently miss visual boundary conditions where the usual procedure ceases to apply, revealing a systematic knowing-doing gap between recalling domain rules and applying them with precise visual localization. MeasureTwin provides a diagnostic basis for visually grounded scientific measurement in MLLMs. 

---
# Look Where, Not Again: What Test-Time Zoom Buys Multimodal Models and Zoom Agents 

**Authors**: Aizan Zafar, Rizwan Qureshi, Amgad Muneer, Sadam Al-Azani, Jia Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.32742)  

**Abstract**: Test-time zoom is widely used to recover small visual details, yet its benefit conflates looking again, increasing resolution, selecting a region, and, within tool-using agents, deciding when to stop. We disentangle these mechanisms using token-matched second-look, random-crop, gold-region, same-region/no-added-detail, and selector controls across four multimodal language models (MLLMs) and up to five benchmarks. For base MLLMs, where to look matters more than additional pixels: on V$^*$, presenting the correct region without added detail recovers 86--98% of the gold-crop gain across all four models. Higher-resolution evidence primarily helps when the full image is heavily downscaled, as in HR-Bench; simply showing the original image again yields no consistent benefit. We then probe three released zoom agents by randomizing tool-return content within their official inference loops and measuring the next-step decision to answer or continue searching. Unmodified rather than randomized returns increase Mini-o3's probability of answering next by 22--58 percentage points across five benchmarks, versus 3--5 for Pixel Reasoner and no detectable change for DeepEyes. On V$^*$, random returns reduce Mini-o3's official accuracy by 35 points, largely through non-completion rather than lower forced-answer accuracy. These results distinguish region selection from added detail in base MLLMs and evidence-gated stopping from evidence-blind search in zoom agents. We give an exact accounting of stopping and answer correctness and recommend reporting both. 

---
# WBC-Agent: Scaling Self-Improving Agents for Humanoid Whole-Body Control 

**Authors**: Siheng Zhao, Toan Nguyen, Ting-Hsuan Chen, Louison Lu, Daniel Seita, Yue Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.32725)  

**Abstract**: Scaling autonomous self-improvement offers a path toward general-purpose humanoids whose capabilities continually expand through experience. Existing agentic frameworks developed primarily for robotic manipulation struggle to bridge the gap between agent reasoning and the real-time, high-dimensional demands of whole-body control. We introduce WBC-Agent, a framework for scaling humanoid self-improvement through open-ended exploration. A Skill Development Agent uses simulation feedback to develop and refine skill programs that selectively specify body-part goals, while a promptable whole-body foundation policy provides real-time coordination. The evolving skill library guides an Exploration Agent to generate new learning challenges, simulation environments, and success criteria for the Skill Development Agent. To deploy these skills in the real world, we propose Agentic Grounding, in which a Grounding Agent iteratively adapts privileged-state skill programs to perception-based execution using simulation feedback. We also explore Program-to-Policy Distillation, using skill programs to generate data for training deployable policies. To evaluate the agents' evolving capabilities, we build WBC-Bench, a comprehensive benchmark spanning whole-body locomotion and manipulation, including tasks that require long-horizon reasoning. Over 1,300 agent-hours of self-improvement, WBC-Agent acquires around 200 individual and long-horizon skills. Real-world demonstrations on a Unitree G1 illustrate perception-based execution of whole-body skills and long-horizon tasks. 

---
# PathMambaVLM: Mamba-Driven Token Compression for Whole-Slide Pathology Vision-Language Models 

**Authors**: Tien Dang, Truong-Son Hy  

**Link**: [PDF](https://arxiv.org/pdf/2612.32705)  

**Abstract**: Whole-slide images (WSIs) in computational pathology contain tens of thousands of tissue patches, far exceeding what contemporary multimodal large language models (MLLMs) can process within a practical memory and compute budget. Existing slide-level vision-language models pass a variable number of visual tokens proportional to the input patch count into the language model, directly coupling the inference cost to slide size. We propose PathMambaVLM, a Mamba-based encoder that compresses an arbitrary number of WSI patch embeddings into a fixed-length visual prefix, fully decoupling the LLM inference cost from slide size. The model is trained in two stages, vision-language alignment followed by LoRA-based instruction tuning, and supports an optional memory extension. On SlideBench-VQA (TCGA), PathMambaVLM achieves 78.05% overall accuracy with over 4x lower LLM-side inference FLOPs than existing slide-level VLMs. The model achieves an unweighted average 55.86% in seven sub-tasks on the out-of-domain SlideBench-VQA (BCNB) without any in-domain training data. Our experiments demonstrate that a fixed-length visual prefix achieves competitive accuracy with substantially lower compute, offering a scalable path toward deploying slide-level vision-language models in resource-constrained clinical settings. Our source code is publicly available at this https URL 

---
# FloorSDF: Floorplan Reconstruction Through Field Prediction and Geometry-Aware Vectorization 

**Authors**: Sanjay Acharjee, Abir Khan Ratul, Diego Patiño, Md Nazmus Sakib  

**Link**: [PDF](https://arxiv.org/pdf/2612.32703)  

**Abstract**: Recent 3D scan-to-floorplan reconstruction methods typically employ structured decoders that jointly infer room instances, polygon topology, and corner geometry. This study examines whether such decoder complexity is necessary when the dense prediction target inherently reveals layout structure. We propose FloorSDF, a novel method that predicts a fixed-scale truncated signed distance field (SDF) from a top-down density map for floorplan reconstruction. The SDF's sign and magnitude provide cues for room support, boundary distance, and interior depth, enabling efficient deterministic field-to-vector operations to recover room instances and polygons. A $0.19$M-parameter graph neural network (GNN) subsequently corrects residual vertex errors. On the Structured3D dataset, the proposed method achieves the highest Angle F1 score among the compared approaches. On the SceneCAD validation split, it matches the highest Room IoU and achieves the best Corner and Angle F1 scores under the same evaluation protocol. These findings demonstrate that an informative field representation can replace much of the structural reasoning typically assigned to learned polygon decoders. 

---
# Verification as a versioned component: planted controls and blind cross-family judges for AI-extracted materials data 

**Authors**: Tae-Eun Song, Manmatha Mahato  

**Link**: [PDF](https://arxiv.org/pdf/2612.32678)  

**Abstract**: Language models turn papers into tables, but readers are rarely told how often a value in such a table is wrong. We treat verification as a component re-measured in every batch: each value carries a quotation that code finds in the full text, two judges from different model families read the source blind, and rows are released only when both support them in rounds whose planted rows meet pre-committed thresholds. The loop released 6,032 values from 1,002 MXene papers and, with new field definitions, 20,181 for graphene, transition-metal dichalcogenides, phosphorene, metal-organic and covalent organic frameworks (2,089 in columns added to judged rows, checked by a unit test and re-reading, not by the judges). Controls and outside checks exposed errors one accuracy figure would hide: values outside the property's definition (most of 13 errors in 200 re-read rows), recipes attached to the wrong sample and a parsing error that passed every in-row check. Random samples of 300 released values, read against their sources, found every number in its source but 7.1% (family-weighted; 95% CI 4.2--10.2%) attached to the wrong material, condition or property under our pre-specified rule for combining readers, 11.3% by one reader alone and 12.2% when either reader's objection counts; MXenes had the most errors in the sample (12 of 50). In 240 re-read rows from 73 rounds, requiring both judges gave 6.7% wrong rows against 8.9% for the quotation check alone (difference 2.2 points, 1.5--2.8); its lower limit is below our preset 2-point threshold for naming a reduction. 

---
# IMP-act: JAX-Accelerated Multi-Agent Reinforcement Learning Benchmarks for Scaling Infrastructure Management Planning 

**Authors**: Daniel Hettegger, Prateek Bhustali, Pablo G. Morato, Ziead Metwally, Daniel Koutas, Giacomo Arcieri, Nandar Hlaing, Ashmita Bhattacharya, Daniel Straub, Konstantinos G. Papakonstantinou, Charalampos P. Andriotis  

**Link**: [PDF](https://arxiv.org/pdf/2612.32677)  

**Abstract**: Infrastructure management planning (IMP) poses significant challenges for multi-agent reinforcement learning (MARL) due to the complexity of system-level interactions among components, large-scale decision domains, and global signals in objectives and constraints. Existing MARL environments rarely capture all these aspects systematically at the scale necessary for real-world implementation. To address this gap, we introduce IMP-act, a suite of multi-agent environments that model the interaction between maintenance actions and traffic dynamics in multi-component transportation networks under global budget constraints. Implemented in JAX, our environments achieve up to 90x speedup in training time compared to their equivalent NumPy/PyTorch implementations, enabling efficient experimentation at scale. We leverage this computational efficiency to benchmark state-of-the-art MARL algorithms against expert-based heuristic baselines in environments with up to 178 agents. Our results show that MARL methods can outperform the heuristic baselines, especially when agents need to coordinate maintenance actions under finite budgets. However, as the environment size increases, MARL algorithms exhibit greater performance variability and sometimes converge to suboptimal policies. To further examine the limitations exhibited by MARL policies, we introduce a budget-aware action-selection strategy that prioritizes local maintenance actions when the cost of a proposed joint action exceeds the available global budget. This budget-aware policy generally results in higher expected returns compared to the evaluated MARL policies, underscoring remaining challenges and the need for methodological advances in multi-agent learning, particularly under global constraints and network-wide interdependencies. The IMP-act benchmark suite is publicly available at this https URL. 

---
# SymbioSys: Co-Adapting Agentic Workflows and LLM Serving Capacity 

**Authors**: Yufan Du, Yuhang Du, Chengxuan Wang, Zishen Wan, Shan Yu, Xuanfei Ren, Zifan He, Zijian Ding, Blaise Tine, Jason Cong  

**Link**: [PDF](https://arxiv.org/pdf/2612.32668)  

**Abstract**: Large language models (LLMs) with multi-step agentic workflows can solve increasingly complex applications, but often incur high inference costs and long job completion times (JCT). Neither more nor less computation is always better: the appropriate workflow and model selection depend on task complexity, model capabilities, costs, and latencies that vary with load. Existing approaches typically optimize workflows for task quality and LLM serving for latency or cost separately. Recent efforts have begun to bridge this gap but rely on pre-collected quality and performance profiles, which cannot capture every task and changing serving states. We present \textsc{SymbioSys}, a reasoning-guided LLM serving system that leverages LLMs' task understanding and reusable execution experience to jointly adapt workflows and model selection to task requirements and available resources. By learning this experience offline, \textsc{SymbioSys} enables lightweight online adaptation without repeated online search or model fine-tuning. In GPU-based serving experiments, \textsc{SymbioSys} matches or exceeds the best baseline's quality at every load level with up to 2.5$\times$ lower mean JCT than the fastest baseline, with gains across hardware settings and LLM families. On commercial APIs, it approaches the best-performing Claude model's quality at up to 2.1$\times$ lower inference cost. 

---
# Counterfactual Recoverability of Frozen Vision-Language-Action Policies under Delayed Language Instructions 

**Authors**: Dhruv S. Kushwaha, Zoleikha A. Biron  

**Link**: [PDF](https://arxiv.org/pdf/2612.32650)  

**Abstract**: Lifting a bowl before the operator specifies the destination may clear the path to a cabinet but leave too little time to lower the bowl onto a plate. We study how the choice of motion depends on the frozen vision-language-action (VLA) policy that completes the task. For a given motion and instruction we define counterfactual recoverability as the probability that the policy completes the task by the deadline. To estimate this probability we restore the simulator state after each motion and run the policy separately under each instruction. The robot minimizes the largest loss in success probability relative to the best available motion for each goal. Choosing motions from these rollouts met three prespecified margins for regret, success and completion time on 24 pairs of LIBERO-Goal layouts. On 60 new starts the success rate of two OpenVLA-OFT checkpoints increased by +2.9 [+1.0, +5.1] percentage points on average when each used its own choices instead of the other's. On 48 new bowl scenes a learned predictor reduced regret by +0.174 [+0.094, +0.257] relative to a height lookup at the prespecified deadline of 40 ticks. With both action chunks decoded in advance, the difference was significant only at that deadline. In a separate study, we found no significant gain over a height lookup restricted to holding or lifting when decoding took 7 of the 8 available ticks. 

---
# Beyond Recursion Depth: Understanding and Learning Update Strength in Token-Routed Recursive Transformers 

**Authors**: Yihao Fang, Boxing Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.32628)  

**Abstract**: Token-routed recursive Transformers vary how often each token traverses shared layers. How much should each additional pass change the token's representation? We study this question in token-choice Mixture-of-Recursions (MoR), where repeated layers apply their full updates. Load balancing can favor deeper routes even when extra passes disrupt features that support accurate next-token predictions. To mitigate representation shift and ease potential competition between the two objectives, we propose two ReZero-style residual gates that decouple update magnitude from recursion depth. Both preserve the first pass and initialize later passes to the identity. Layer-and-recursion-specific ReZero learns one scalar per layer and additional pass. Recursion-specific ReZero shares one scalar across layers on each additional pass. After 1.07 billion tokens, both achieve lower FineWeb negative log-likelihood (NLL) than Token-choice MoR, uniform scaling and normalized power-law scaling at maximum depths of three, four and six. Both yield smaller median relative updates on every extra pass and smaller pooled input-output angles in nine of ten comparisons. After 29.70 billion tokens at depth three, the two variants achieve NLLs of 2.8679 and 2.8615 and mean zero-shot accuracies of 41.0% and 41.2%, respectively, compared with the published Token-choice MoR results of 2.9163 and 40.0%. 

---
# Concept-Level Scaling Laws For Medical Text-to-Image Generative Models 

**Authors**: Stefania Moroianu, Magdalini Paschali, Dennis Hein, Malte Jensen, Mehdi Cherti, Jenia Jitsev, Roxana Daneshjou, Curtis Langlotz, Christian Bluethgen, Akshay Chaudhari  

**Link**: [PDF](https://arxiv.org/pdf/2612.32625)  

**Abstract**: Text-to-image models may help address data scarcity in medical imaging, but must learn findings from the same limited, imbalanced data they are meant to supplement. A chest radiograph can show multiple findings (concepts) with prevalences differing more than tenfold. How much training each concept needs is unknown. We present, to our knowledge, the first concept-level scaling laws for medical text-to-image generation. We define concept exposure as the number of images showing a concept seen during training, counting repeats. We fine-tune Stable Diffusion 3.5 Medium on eleven nested chest radiograph datasets. Classifiers trained on real radiographs assess how reliably generated images depict each prompted concept (AUROC). For nine concepts, AUROC follows sigmoid curves with exposure (R-squared 0.85 to 0.94). Curves fit to eight training runs forecast three held-out runs (R-squared 0.87 to 0.96). Required exposure does not track prevalence: emphysema (2.2% prevalence) reaches real-image AUROC with one-tenth the exposure required for pleural effusion (29.8%). At lower exposure, conditioning on concept keywords rather than full report impressions yields faster AUROC gains for eight of nine concepts. Within tested budgets, larger datasets offer no consistent advantage over more training on smaller datasets at matched compute. Yet high AUROC does not ensure diversity: synthetic coverage is 0.43 to 0.69 versus 0.75 to 0.93 for real images. Check coverage before using synthetic images for augmentation. These findings make concept exposure a practical unit for planning and forecasting medical generative model training. Code, model weights, and synthetic radiographs will be released at this https URL. 

---
# Fractal learning resolves tumor microenvironments across spatial scales 

**Authors**: Song Wang, Konstantinos Tsingas, Mufan Qiu, Qi Long, Tianlong Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.32586)  

**Abstract**: Multiplexed imaging captures the molecular heterogeneity of complex tissue structures across biological scales. Most computational methods depend on cell segmentation or analyze tissue at a single scale, obscuring how fine molecular patterns relate to broader spatial neighborhoods and tissue phenotypes. Here we present FractalTME, a segmentation-free, self-supervised generative model that uses fractal learning to recursively reconstruct nested image regions, linking subcellular distributions to local tissue architecture. Across four imaging mass cytometry and CODEX cohorts comprising 1,247 clinically annotated patients, FractalTME recovered withheld protein markers more accurately than state-of-the-art image encoders, while its representations enhanced the prediction of cell, spatial niche, and patient-level phenotypes. In breast cancer, FractalTME identified HER2-rich local microenvironments associated with shorter overall survival, including in clinically HER2-negative, PAM50 Luminal A tumors. FractalTME offers a multiscale framework for decoding tumor tissue landscapes directly from high-dimensional spatial proteomics data. 

---
# PhantomMail: Misleading LLM Email Assistants with Hidden Text and Impostor Replies 

**Authors**: Mengxiao Wang, Nitesh Saxena  

**Link**: [PDF](https://arxiv.org/pdf/2612.32569)  

**Abstract**: Large language model (LLM) assistants now read the user's Gmail, summarize it and draft replies. Prior work treats the risk as prompt injection, in which an email carries an instruction that hijacks the assistant, and defenses detect or demote such instructions. However, the assistant does not read the email that the user sees, and an email that asks for nothing can still mislead it. In this paper, we present PhantomMail, two attacks that carry no instruction: a false fact hidden in invisible HTML, and a reply that an outsider places inside a colleague's conversation. Both depend on a gap that we measured in email connectors. Every commercial Gmail connector we tested and 82% of 51 open-source connectors pass the model text that the user cannot see. GPT-, Claude- and Gemini-based assistants followed an injected instruction in only 1 of 21 runs, yet reported a hidden meeting change as fact in 18 of them. After the user asked for details such as where to pay, three models gave the attacker's bank account, link or phone number from text hidden in the search snippet in 91 of 96 replays, as often as from visible text. With real delivery, the Gemini-based assistant took an outsider's reply for the colleague's message in all three runs and saved a confirmation to the outsider in the user's drafts. Prompt-injection detectors flagged none of our attack emails, while extracting only the text that the user's mail client displays removed every hiding method we tested. Connectors should pass only what the user sees and set the reply address outside the model. 

---
# Weight-Space Model Pruning 

**Authors**: Shreyas Fadnavis, Anirudh Rayas, Praitayini Kanakaraj, Felix Wyss  

**Link**: [PDF](https://arxiv.org/pdf/2612.32566)  

**Abstract**: Pre-trained models increasingly have to run on devices with far less memory, compute and energy than went into training them, and pruning, which removes parts of a trained model, is the usual way to make them fit. Without retraining, the two common approaches each involve a trade-off. Unstructured pruning zeroes individual weights and preserves accuracy at moderate sparsity, but the weight matrices stay the same size, so ordinary hardware still multiplies every zero and the model runs no faster. Structured pruning removes whole channels, heads or ranks and does make the matrices smaller, but training-free methods apply the same cut at the same ratio to every layer and lose accuracy once they remove more than one percent of the parameters. In this paper, we introduce weight-space pruning, which treats each layer as its own problem. An LLM agent reads the model's code, weights and activations, decides which layers to change and how, and writes a closed-form edit for each one, such as a low-rank factorization, the removal of channels that almost never fire, or a least-squares refit of the remaining weights, all without gradients or retraining. We evaluated this approach on speech, vision and language models with six different LLM agents from two providers. Each agent could check its edits on a small development set only a limited number of times, so it could not tune against that set, and every pruned model was then evaluated on a sealed test set that no agent had seen. Across these experiments and across the different agents, weight-space pruning outperformed the traditional approaches, saving compute where they either saved none or failed, and the pattern held across all three modalities. 

---
# Beyond the Best Available Cause: Calibrated Verification and Triage under Hypothesis-Space Inadequacy 

**Authors**: Keming Hu, Linhui Wu, Guangyue Xu, Qujiaheng Zhang, Tarun Singh, Akshay Pathak  

**Link**: [PDF](https://arxiv.org/pdf/2612.32544)  

**Abstract**: Systems in causal diagnosis and LLM reasoning can commit to the highest-ranked explanation even when no candidate is task-compatible. We distinguish this hypothesis-space inadequacy from selection failure, a wrong pick within an adequate space. We propose Causal Adequacy Verification with Evidence-guided Action and Triage (CAVEAT), which links two calibrated gates to different repairs. The space gate compares candidate predictions with observed consequences and requests revision when support for any task-compatible candidate is insufficient. Once it passes, the selection gate checks the chosen candidate and requests distinguishing evidence if the choice remains unresolved. Calibration on past failures of each type limits wrong commitment separately under exchangeability within the same workflow. Choosing evidence is a value-of-information (VoI) problem. Closed-candidate VoI assumes a compatible candidate is present. CAVEAT tests support for that assumption to guide revision or further evidence. Standard VoI tools can value evidence by its expected improvement in correct commitment under separate failure limits. Both gates are reapplied after repair before commitment. We characterize when observations expose inadequacy, when gate-guided repair beats always revising or always querying, and how finite failure history limits commitment. On a retrospective clinical benchmark, retrieved lists omit the recorded diagnosis in 78% of evaluated cases. On real microservice telemetry under injected faults, separate gates yield about 76% more correct commitments than a pooled failure test at comparable observed commitment rates on inadequate spaces of around 8%. In controlled LLM reasoning, gate-guided repair yields more correct commitments than always revising or always querying, even when revision can fail to supply a compatible candidate. 

---
# The Cost of Forgetting: Joint Execution and Context Optimization for Secure Computer-Using Agents 

**Authors**: Bhanu Prakash Vangala, Sai Tharun Reddy Mulka, Tanaya Krishna Jupalli, Goutam Jeerala  

**Link**: [PDF](https://arxiv.org/pdf/2612.32538)  

**Abstract**: Computer-Using Agents (CUAs) interact with graphical user interfaces to perform tasks on behalf of users. Researchers are developing CUAs for long-horizon tasks, from managing workflows across applications to controlling laboratory instruments. Repeatedly processing the growing history of screenshots, extracted text, and actions increases token consumption and can exhaust the context window. Cropping screenshots and summarizing earlier interactions reduce this overhead but may discard information needed to authorize subsequent actions. We call this security-relevant context loss. Since recovering lost evidence can require additional steps, we formulate a joint execution and context optimization problem that minimizes cumulative input tokens while enforcing security policies and maintaining authorized task completion. We prove that maximizing weighted fact coverage under a token budget is NP-hard even for known execution trajectories. We introduce LedgerGate, which preserves security-relevant information independently of context compaction and verifies authorization before consequential actions. Across 288 baseline trials involving document sharing, invoice payment, and role assignment, retaining only the last three screenshots reduced input tokens by 39.7% for Claude Opus and 24.4% for Qwen relative to full history. Opus's authorized completions fell from 24 to 8, while Qwen completed all 24 with 120 additional calls. In 96 separate LedgerGate trials, where combined token counts were unavailable, Opus completed 23 authorized requests and Qwen all 24. Both correctly stopped every prohibited request with roughly twice the calls of full history. 

---
# Admission Before Arithmetic: Scaling and Anti-Scaling in LLM Inference 

**Authors**: Michael Gschwind, Julien Demouth, Carlo del Mundo, Trenton Starkey, Mike Houston  

**Link**: [PDF](https://arxiv.org/pdf/2612.32537)  

**Abstract**: A smaller model checkpoint leaves more GPU memory for request state, allowing larger batches and higher serving throughput. This can make an NVFP4 deployment faster even when its kernels are slower at the same batch size. On H100, for example, native FP8 arithmetic can outperform NVFP4 weights widened to BF16, yet the smaller NVFP4 checkpoint can support enough additional work to reverse the deployment ranking.
We explain this reversal through four resource effects. Smaller checkpoints admit more requests, require fewer GPUs, and reduce weight traffic; native FP4 arithmetic additionally raises compute throughput where supported. The memory available after loading weights determines how much request state fits. A simple accounting relation predicts measured admission ratios with 0.25% median error and no fitted performance parameter. NVFP4 provides capacity for up to 28.5x as many requests as FP8; compared with BF16, it enables deployments using up to 4x fewer GPUs and reaching up to 5.1x the throughput per GPU.
Lower precision offers smaller checkpoints, lower weight traffic, and, with native support, faster arithmetic. Their performance value depends on the model and workload relative to the hardware: the same model can strain a consumer GPU yet leave ample resources on a datacenter GPU. As those resources become sufficient, smaller checkpoints stop enabling larger batches or fewer GPUs, and reduced traffic and faster arithmetic yield diminishing gains. We call this the anti-scaling boundary.
As MoE models grow, routed experts account for most additional parameters, while structures retained at wider precision occupy a declining share. Narrow checkpoints therefore remain relevant at larger model sizes. One packed NVFP4 checkpoint can execute across NVIDIA architectures from Turing through Rubin, using native FP4 arithmetic or software widening. 

---
# How Software Will Get So Reliable With Proof 

**Authors**: Mark Harman, Sacha-Élie Ayoun, Maya Bechler-Speicher, Pascal Kesseli, Ákos Hajdu, David Pichardie, Azalea Raad, Robert Rusch, Opale Sjöstedt, Martin Trojer, Zheng Zhao, Peter O'Hearn  

**Link**: [PDF](https://arxiv.org/pdf/2612.32531)  

**Abstract**: This paper shows how prevalent program proof and testing complement one another to dramatically enhance software. Our theoretical foundations are couched in the terminology of soundness and completeness, with direct counterparts in bug detection precision and recall. Prevalent proof also opens exciting new opportunities for software engineering. We give initial results for genetic improvement, deep parameter optimisation and slicing to illustrate the transformative effects of formal proof on these software engineering techniques. Specifically, for the FastLZ compression utility, we were able to construct a proved space of 584 billion parameter settings using provable deep parameter optimisation, within which we obtained proved settings that yield 4.2% additional compression. Proof-preserving pre-post conditioned slicing deleted 39% of the code, all of which turned out to be semantically bound to performance characteristics rather than functionality. However, despite the considerable power of formal proof, we also show how testing is needed more than ever to overcome its remaining limitations. We highlight four semantic gaps that proof cannot reach but testing can. As a consequence, bugs may remain in production despite the presence of a certified formal proof, thereby necessitating further testing. We conclude with open problems for the research community setting out the exciting new research agenda of verification and testing for this rapidly emerging era of prevalent proof. 

---
# PATH-GRPO: Placement-Aware Teacher Hinting for Data-Scarce Multi-Turn Agents 

**Authors**: Shubhashis Roy Dipta, Xiaohu Xie, Daniel Bis, Lichao Wang, Benjamin Z. Yao  

**Link**: [PDF](https://arxiv.org/pdf/2612.32529)  

**Abstract**: Training a language-model agent with reinforcement learning (RL) is hard when training tasks are few and most attempts fail. With so few tasks, a supervised warm start before RL has little to learn from. Group-relative methods such as GRPO learn from reward differences within a group of attempts, so a group in which every attempt fails gives no learning signal. Most existing hint methods for such groups study single-turn reasoning, where the hint can only go in the prompt. In a multi-turn agent, a hint can enter at any turn, so where it enters becomes a design choice. We introduce PATH-GRPO (Placement-Aware Teacher Hinting with GRPO). When every attempt fails, a teacher chooses a restart turn, reads the reference solution, and writes an insight that explains how to find the answer. The policy retries from that turn, and we remove the insight before the update (stripping), so that the update sees the same inputs as evaluation, where the policy gets no help. With only 90 AppWorld tasks and 45 TravelPlanner queries, PATH-GRPO improves over GRPO at both 4B and 9B, on AppWorld Test-Challenge scenario goal completion (+13.2 and +9.2 points) and TravelPlanner leaderboard test success (+29.1 and +4.5). Our extensive ablations show that placement matters: on the main metrics, placing the insight at a teacher-chosen restart turn scores higher than placing it in the prompt or at a random turn. For these turn-level retries, both stripping the insight and letting the insight-generator teacher read the reference solution also yield higher scores on these metrics. 

---
# PPlug with Behavioral Vectors: Time-Aware Individual Simulation Beyond Static Personas 

**Authors**: Sai Dhruv, Ankit Das  

**Link**: [PDF](https://arxiv.org/pdf/2612.32516)  

**Abstract**: Predicting how people respond to a product, offer, or message is attempted with persona prompting, silicon sampling, synthetic populations, interview twins, fine-tuned LLMs, ensembles, and persona embeddings such as PPlug. We unify these paradigms by what the simulator holds about each person at request time and establish four information-theoretic limits: static descriptors pay excess log-loss of at least I(Y; H_t | X, Z) and cannot separate behaviorally distinct segments with matching profiles; plurality voting over independent draws from a uniquely moded distribution asymptotically imposes a fidelity floor bounded below by the minimum mean absolute deviation; time-agnostic pooling and content-only attention degrade under drift while recursive filters stay bounded at constant cost; and recursive posteriors close the gap, reducing to exponential statistics in conjugate cases. We introduce PPlug with behavioral vectors (PPlug-BV), pairing PPlug's frozen LM and modular separation with a multi-scale, time-aware behavioral vector. Across three real-world logs (coupon campaigns, a 200,039-customer SMS study, and short video), PPlug-BV+ beats frozen, persona, PPlug-variant, and in-context simulators across every domain (10 of 12 comparisons separated on all 5 splits), and plain PPlug-BV leads all four on average. While evaluated simulators match aggregate rates within 2 points, top-tenth coupon redemption reaches 49.9% for PPlug-BV+ vs 31.1% for persona prompting and 30.0% for our PPlug baseline (within-campaign/stimulus AUC 0.813, 0.780, 0.695 vs 0.654, 0.577, 0.519). On 500-row coupon and 1,500-row video splits vs five Dec 2026 frontier models, tested personas add no gain; with matched prior summaries, flagships trail PPlug-BV+ by 0.040-0.052 nats on coupons (Astra W-AUC 0.833 vs 0.824), and 32-event models trail by 0.006-0.014 on video (Astra, Opus 5.5 separated). 

---
# RACER2: Proving AI Kernels Equivalent Across Hardware Vendors 

**Authors**: Tuan Truong Vu, Zhen Zhang, Haoze Wu, Jun Wu, Cheng Tan  

**Link**: [PDF](https://arxiv.org/pdf/2612.32508)  

**Abstract**: AI kernels are increasingly written for diverse accelerators, such as AMD GPUs and AWS Trainium, and increasingly by AI agents. Both trends make kernel bugs more likely and harder to catch. The standard check, differential testing, compares a kernel's outputs with those of a reference kernel within a tolerance. Across hardware, this tolerance must absorb benign numeric differences; as a result, it hides small bugs, misses inputs that no one sampled, and cannot tell a bug from a rounding difference.
This paper presents Racer2, which replaces differential testing with symbolic equivalence checking across hardware. Racer2 builds on two insights: today's LLMs use a small set of operators, and kernels for very different chips agree at the level of mathematical expressions. Racer2 runs each kernel with a symbolic executor for its chip (PTX, AMDGPU LLVM IR, or Trainium's NISA MLIR), and all executors build one shared expression graph that is exact, canonical, and hash-consed. Data-dependent decisions are resolved concolically, and each output equality is decided by a split prover that divides the work between Z3 and SymPy. Racer2 has found 13 new bugs in AMD's official GPU kernel repositories and AWS's official Trainium NKI-library. 

---
# Caladan: Multimodal 3D World Generation 

**Authors**: Amogh Joshi, Julian Ost, Felix Heide  

**Link**: [PDF](https://arxiv.org/pdf/2612.32502)  

**Abstract**: Realistic 3D world simulation is essential for scalable, closed-loop robot learning. We present Caladan, a multimodal 3D world generator which unifies 3D generation and native sensor rendering in unbounded environments. Caladan generates a coarse scene representation composed of geometry and sensor attributes via latent-free flow matching, then lifts this into 3D Gaussians in a single feed-forward pass, trained adversarially in the union of all sensor domains. The resulting representation supports photorealistic camera and LiDAR rendering with view-dependent intensity and ray-drop. Caladan performs controllable generation of unbounded indoor and outdoor environments across multiple data modalities. By jointly generating scene structure and sensor appearance, Caladan addresses fundamental limitations of existing approaches that recover appearance through inverse rendering, generate observations exclusively in sensor space, or decouple 3D geometry generation from sensor rendering. Experiments on real-world indoor and outdoor datasets show that Caladan outperforms conditional scene generators and dedicated LiDAR generators across image and LiDAR metrics, matches multi-camera video models in realism with higher geometric consistency, and generates scenes up to an order of magnitude faster. 

---
# Infinite from finite: Recursive basis networks 

**Authors**: Yuting He, Shuo Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.32497)  

**Abstract**: Depth is a fundamental axis of neural scaling, yet deep neural networks typically obtain deeper computation by stacking more parameterized layers, tightly coupling functional depth to parameter depth. In this paper, we explore a new route to neural scaling, where functional depth grows through synthesis from a finite parameter reservoir. We propose \textbf{Recursive Basis Networks (RBNs)}, which achieve \textit{dynamic functional synthesis} by recursively recomposing a shared basis dictionary through input-conditioned states. This enables RBNs to synthesize heterogeneous functional transformations without layer-specific parameters, turning depth into a runtime-controllable dimension while keeping the transformation parameter budget fixed. Therefore, RBNs transform parameter accumulation into functional composition, yielding a large compositional space from finite primitives. Across diverse approximation and representation-learning settings, RBNs demonstrate the effectiveness of dynamic functional synthesis, with strong expressivity, parameter efficiency, and flexible depth scaling. These results establish it as a general principle for deriving expandable functional complexity from finite parameterization. Our code will be released on our \href{this https URL}{website}. 

---
# Knowing the Patient Before Treating: ICU Foundation Models Built on Medical History 

**Authors**: Guangyi Zhang, Jana Lipkova, Theodore Pak, Amir Rahmani  

**Link**: [PDF](https://arxiv.org/pdf/2612.32494)  

**Abstract**: Clinical care begins with history taking, yet existing ICU foundation models treat bedside prediction as anonymous signal processing and show how unstable a patient is rather than who is in the bed. We introduce the UCI Health ICU Foundation Model (UCI ICU FM), a complete end-to-end ICU foundation model trained on unbroken emergency-to-ICU records from 18,886 adults. Built on the UCI Health Critical Care dataset, UCI ICU FM structures pre-admission history from clinical text and coded data without treating missingness as negation and models continuous physiology and treatments to establish proactive prescribing, selective restraint, and early foresight. When bedside monitors stay silent, proactive prescribing catches needed treatments ahead of ordering even without the defining diagnosis, infers hospital care directly from chronic illness without home drug lists or priors, cuts ICU false alarms, and flags post-medication complications. Rather than imposing blanket bans, selective restraint suppresses high-risk contraindications, holds back hazardous first-line drugs during substitute therapy while preserving appropriate prescribing where clinicians routinely co-prescribe, and separates chronic baselines from acute crises at abnormal labs. Before vital signs fail, early foresight flags early vasopressor need, cardiac arrest, and death at arrival even from incomplete history or pre-arrival EHR records. Over the first 24 hours from arrival, patient history also prevents persistent drug misses and contraindicated prompts that neither continuous monitoring nor incomplete-history retraining can fix. Built on this single-center cohort, UCI ICU FM shows strong generalization and works well across 208 external hospitals even without fine-tuning. Without knowing who the patient is, no ICU foundation model can deliver safe critical care. 

---
# Where Preference Signals Vanish: A Difficulty-Aware Diagnosis of Visual Preference Evaluation 

**Authors**: Fengxian Ji, Haoran Qin, Taipu Hu, Jinri Guo, Yuke Li, Jingpu Yang, Junhong Liang, Fan Zhang, Zhuohan Xie  

**Link**: [PDF](https://arxiv.org/pdf/2612.32481)  

**Abstract**: Visual preference evaluation is a key component in aligning text-to-image models with human preferences. However, dataset-level aggregate scores can conceal performance differences across image-pair difficulty levels and the availability of definite reference preferences. To address this limitation, we propose VisPrefDiag, an instance-level, difficulty-aware diagnostic framework that analyzes visual preference evaluation in terms of instance difficulty, evaluator performance, and challenging cases. It comprises three components: (1) VisPrefDiag-Stratify, which first defines operational Hard/Mid/Easy regions using benchmark rank gaps and then examines difficulty under explicit annotations in two source subsets, retaining their respective difficulty criteria; (2) VisPrefDiag-Eval, which compares evaluators, judging strategies, and model scales across difficulty levels, while reporting the coverage of resolved reference preferences; and (3) VisPrefDiag-Probe, which examines annotator-reported reasons for unresolved judgments and how evaluator output margins and held-out probability prediction quality vary with this http URL analyze 6,399 ImageReward pairs, 4,453 human-annotated units, and 1,500 Pick-a-Pic pairs. HPSv2 accuracy drops from 76.96% (Easy) to 60.56% (Hard). Easy exceeds Hard across all 15 human-subset and 11 Pick-a-Pic VLM configurations. Resolved A/B coverage falls from 87.2% (Easy) to 30.1% (Hard) in the human subset. Among raw unresolved judgments, 89.2% report visible differences without a clear winner, comparable flaws, or cross-dimensional trade-offs. One evaluator shows higher Brier score and log loss on Hard than Easy pairs. These results support reporting stratified performance, reference coverage, and probability prediction quality. 

---
# GLANCE: Gaze-Labeling ANalysis of Clinical Encounters 

**Authors**: Zane Durante, Ivan Mateo Alzamora, Marcelo Montero, Juze Zhang, Ana Gabriela Claros, Ana Cristina Proaño, Misk Al Zahidy, Felipe Larios, Luis Vilatuna Andrango, Maria Lizarazo Jimenez, Esteban Gomez, Karem Manresa-Cumarin, María Belén Mateo, Harjyot Sahni, Dhanush Ekollu, Kanishk Choudhary, Oscar J. Ponce-Ponte, David Toro-Tobon, Li Fei-Fei, Ehsan Adeli, Juan P. Brito, Paul Tang  

**Link**: [PDF](https://arxiv.org/pdf/2612.32473)  

**Abstract**: How much of a clinical visit the clinician and patient spend looking at each other is a useful measure of patient-centered communication, but it is usually coded by hand from video. We present GLANCE (Gaze-Labeling ANalysis of Clinical Encounters), a lightweight pipeline that labels each participant in a recorded encounter as looking at their partner (Gaze) or at a screen (Screen). GLANCE combines cues from frozen gaze-direction and gaze-target estimators with landmark-based head pose, classifies them with gradient-boosted trees, and smooths the predictions with a hidden Markov model over the joint state of both participants. On 19 held-out encounters spanning over 17,000 frames that annotators labeled Gaze or Screen, GLANCE reaches Cohen's $\kappa = 0.60$ (84.9% accuracy) with human annotators. Our analyses attribute most of this to the gaze-target cues and to temporal smoothing ($\kappa$ falls to 0.36 and 0.49 without them, respectively). 

---
# Aligning Agent Policies with Preferences: Human-Centered Interpretable Reinforcement Learning 

**Authors**: Stephanie Milani, Zhicheng Zhang, Nicholay Topin, Lirong Xia, Fei Fang  

**Link**: [PDF](https://arxiv.org/pdf/2612.32469)  

**Abstract**: An unaddressed challenge in interpretable reinforcement learning (RL) is to enable AI agents to integrate preference feedback into the policy generation process. Existing methods collect feedback only after training is complete, neglecting opportunities to inform the learning process. To address this gap, we propose a novel framework to align interpretable policies with human feedback during training. Our framework interleaves preference learning with an evolutionary algorithm, using updated preference estimates to guide the generation of better-aligned policies, and using newly-generated policies to query users to refine the preference model. Evolutionary algorithms enable the exploration of the full space of policies; however, it is intractable to maintain separate preference estimates -- like win rates or utility values -- for each individual policy in this infinite space. To handle this challenge, we propose to represent policies as feature vectors consisting of a finite set of meaningful attributes. For example, among a set of policies with similar performance, some may be more intuitive or more amenable to human intervention. To maximize the value of each user query, we employ a novel filtering technique to avoid presenting policies that are dominated in all dimensions, as repeated selections of clearly superior policies provides little information. We validate our method with experiments on synthetic preference data on two RL environments. We show that it produces RL policies that are not only better-aligned with user preferences but also more efficient in the number of user queries. 

---
# Bad-Case-Driven Targeted Synthetic Augmentation for Fine-Grained Recognition 

**Authors**: Nannan Shi  

**Link**: [PDF](https://arxiv.org/pdf/2612.32452)  

**Abstract**: Text-to-image (T2I) augmentation pipelines typically spread their generation budget uniformly over classes or tasks, reinforcing canonical appearances the downstream model already recognizes. We instead condition generation on the failures of the specific deployed model: a stronger VLM attributes each validation error to a renderable visual cause---a keyword ("glossy_reflection") or a sentence ("two bowls partially overlapping, defeating counting")---failure patterns are aggregated under per-class quotas, and the attribution text is injected verbatim into the T2I prompt, keeping only samples a strict open-set verifier still assigns to the intended class. Budget, generator, verifier and training match a uniform, task-driven baseline, so allocation is the only variable. On fine-grained fabric classification with abundant real data and a small synthesis budget---our primary setting---targeted allocation wins 3/3 seeds ( macro-F1, on the weakest class), while uniform allocation falls below the no-synthesis baseline. Under the baseline's own pure-synthetic protocol it gains and macro-F1 on CV-Bench and MMVP. Replacing every model role with a larger judge preserves the advantage when synthetic data supplements real data, but erases it when synthetic data is the only training signal---a scope condition we report rather than hide. Multi-seed ablations falsify two intuitive fixes (lenient verification, real-image duplication), a dose sweep shows the first quarter of targeted budget captures 57% of the gain, and single-run comparisons here are shown to be dominated by training variance ( overall). 

---
# Adapt or Sparsify? Foundation Models for Imbalanced SAR Ship Classification 

**Authors**: Ch Muhammad Awais, Marco Reggiannini, Davide Moroni  

**Link**: [PDF](https://arxiv.org/pdf/2612.32406)  

**Abstract**: In Synthetic Aperture Radar ship classification, rare ship types are both underrepresented and difficult to discriminate, as small, low-resolution targets provide few distinctive features. Sparse representations, which encode each image with a small number of active features, are a plausible means of isolating such features, but their effect on foundation models under class imbalance has received little attention. Objective of this work is to evaluate all the possible combinations of low-rank adaptation techniques, sparse autoencoders and class-weighted loss on eight foundation models and two benchmark datasets. Our results show that the beneficial effect of sparsity varies depending on the training order in the processing pipeline: when applied to frozen features or trained jointly with adaptation, sparsity lowers macro-F1. When applied after adaptation and combined with a reweighted classifier, it gives the highest macro-F1 and balanced accuracy on OpenSARShip (0.489 and 0.503, against 0.425 and 0.481 for a reweighted classifier on frozen features), although its tail recall (0.308) remains below that of the frozen reweighted classifier (0.349). On top of adaptation and reweighting, the sparse autoencoder raises OpenSARShip tail recall by 0.054 in all six ViT-B models. Latent allocation analysis reveals that staged sparse autoencoders assign rare classes only 0.48 to 0.79 of an equal share of latents, which may explain why sparsity benefits the tail only when combined with reweighting. These findings indicate that foundation models should be adapted before sparsification, and motivate class-aware sparsity for rare-class recognition. Full code is available at: this https URL 

---
# What In-Context Reinforcement Learners Infer About Unseen Tasks 

**Authors**: Chang-Hoon Jeong, Kisung Shin, Hanwool Sul, Luna Sung-eun Jang, Byoung-Tak Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.32402)  

**Abstract**: In-context reinforcement learning agents adapt to a new task from a prompt, and success on held-out tasks is often read as generalization. We study task families that differ in one continuous parameter, such as a target speed or a body mass, and ask what an agent infers when this parameter lies beyond the range of its training tasks. Because a wrong inference and a failed execution both lower return, we read the agent's task estimate while the state is held fixed and only the prompt changes. Where this reading is reliable, the estimate of a prompted decision transformer stops at the edge of the training range, although the prompt contains the target. Larger models move the estimate slightly past the edge, but their behavior still stops there. A transformer conditioned on expert transitions moves its estimate partway beyond the edge, and classical context encoders stay inside the range. We prove that a readout which averages training tasks cannot leave their range, whereas an affine function of a prompt statistic can, and a variant built on such a function moves its estimate beyond the range. Given the correct task code, this variant restores behavior below the range but not above it, so inference and execution fail separately. Claims of generalization therefore need each test task's position relative to the training range and a reading of the estimate. 

---
# Many Steps, One Pass: Latent Trajectory Simulation for Efficient LiDAR Scene Completion 

**Authors**: Duoyou Chen, Qianqian Xu, Shilong Bao, Zhiyong Yang, Qingming Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.32394)  

**Abstract**: Diffusion-based LiDAR scene completion unlocks the potential to transform sparse scans into rich, detailed 3D geometry. However, traditional iterative denoising requires invoking the full denoising backbone at every step, burdening inference with substantial computational cost. While some distillation methods aims to streamline this process, most of which reduces the nuanced evolution of reconstruction to a single endpoint, discarding the valuable intermediate states. To achieve a better trade-off between accuracy and efficiency, we introduce LiTE (LiDAR Trajectory Evolution), which performs multiple teacher-aligned latent updates at a deep feature interface within each student transition, decoupling internal geometric evolution from repeated full-backbone evaluation. Within this framework, we propose Visibility-Conditioned Latent Transport (VCLT) to execute these latent updates while maintaining robust local scan conditioning as the trajectory unfolds; it dynamically updates scan-to-point correspondences at the feature level and leverages sensor-ray visibility to precisely guide geometric refinement. Experiments on SemanticKITTI and KITTI-360 show that LiTE achieves the best Chamfer distance and JSD among few-step distillation methods, while reducing denoising time by 15x relative to the 50-step LiDiff teacher and by 2.8x relative to 8-step ScoreLiDAR. Code and the trained model are available at this https URL. 

---
# Ideogram 4.0 Technical Details: Open model at the forefront of design 

**Authors**: Ideogram AI  

**Link**: [PDF](https://arxiv.org/pdf/2612.32393)  

**Abstract**: We present Ideogram 4.0, our first open-weight foundation model: a 9.3B-parameter single-stream Diffusion Transformer (DiT) for text-to-image generation, trained from scratch. Text and image tokens share one self-attention sequence across 34 transformer layers. Two design choices distinguish it from peer open-weight releases. First, the text encoder is a vision-language model, Qwen3-VL-8B-Instruct, and the DiT consumes hidden states from 13 of its intermediate layers concatenated along the feature dimension. Second, the model is trained exclusively on structured JSON captions with per-element descriptions, a style block, and optional bounding boxes and color palettes, and the reference pipeline validates every prompt against the same schema at inference time. We also introduce an asymmetric classifier-free guidance scheme whose unconditional branch drops the text tokens entirely. Ideogram 4.0 reaches 0.69 mIoU on 7Bench layout control, 0.97 English OCR accuracy on X-Omni text rendering, 0.76 on SpatialGenEval and 0.89 on the PRISM-Bench alignment track, and ranks second of nine pipelines (first among open-weight models) in a blind designer-preference study. Weights (fp8 and nf4) and inference code are publicly available. 

---
# NodeSnap: Pointing Priors and Element Tokens for Small Web Agents 

**Authors**: Enrico Testi, Elia Favarelli, Dania De Crescenzo  

**Link**: [PDF](https://arxiv.org/pdf/2612.32392)  

**Abstract**: Deploying autonomous web agents on consumer hardware requires compact vision-language models (VLMs). To help these agents choose which page element to act on, current frameworks present candidates from the Document Object Model (DOM) either as numbered marks on a screenshot (set-of-mark prompting) or as a textual list. While effective for frontier or fine-tuned models, these formats fail on off-the-shelf compact VLMs, reaching only about 10% element accuracy on Multimodal-Mind2Web Cross-Domain. The core difficulty lies in the nesting of web elements: when using numbers, models erroneously select an enclosing container about twice as often as the target itself. Our key observation is that pure spatial pointing bypasses this ambiguity: resolving a pointed location to the smallest candidate containing it lets the same models reach about 30% accuracy without candidate lists. However, pointing by compact models often lacks precision, making DOM semantics essential for disambiguation. To bridge this gap, we propose NodeSnap: after the VLM predicts an initial coordinate, a small module encodes every DOM candidate into a single element token, which the frozen VLM then scores. Each token fuses visual features, text, and geometry with a spatial pointing prior (the candidate's position relative to the pointed location). Only this encoding module and a linear scoring layer are trained, comprising 6.5 million parameters. NodeSnap improves element accuracy over pure pointing by 14.2, 6.8, and 8.0 percentage points on the dataset's three test splits with a GUI-specialized VLM, and also increases accuracy on the two larger splits with a generalist model. These results suggest a more robust paradigm for small web agents: point first, then leverage DOM and visual features to refine the selection. Code, trained models, and predictions are released. 

---
# Anomaly detection using a lite PatchCore for mobile robotic industrial application 

**Authors**: Lelio Lardon, Vincente Guis, Eric Busvelle  

**Link**: [PDF](https://arxiv.org/pdf/2612.32391)  

**Abstract**: This study presents an enhanced anomaly detection approach based on PatchCore, developed in the context of autonomous robotic inspection by Acwa Robotics. The proposed method is designed to run on embedded single board computer, drastically reducing memory usage while maintaining high detection performance. By integrating early stopping during coreset construction, multi-class unification and dimensionality reduction, our method compresses high-dimensional features and simplifies memory management. Experiments on the MVTec-AD datasets show an over 3% increase in AUROC instance score alongside a memory bank size reduction exceeding 98%. The approach also demonstrates robust performances under deteriorated conditions and on the VisA dataset. 

---
# QDTer: A quantized distilled ternary decomposition for onboard object detection on Nano-UAVs 

**Authors**: Phu-Truong Le, Thinh D. Le, Long T. Nguyen, Khang C.D. Nguyen, Binh T. Nguyen, Duy M. H. Nguyen, Duong M. Phung, H. Nguyen-Xuan  

**Link**: [PDF](https://arxiv.org/pdf/2612.32390)  

**Abstract**: Nano unmanned aerial vehicles (UAVs) operate in confined spaces shared with humans, but strict size, weight and power limits force perception onto lightweight companion single-board computers, where even nano YOLO variants strain memory and latency budgets. We propose Quantized Distilled Ternary Decomposition (QDTer), a mixed-precision scheme that compresses most convolutional kernels to ternary precision and leaves a few precision-sensitive layers, such as pointwise and DFL layers, at full precision. Each eligible kernel is factorized into a single separable pair of ternary factors, one for the kernel width and one for all remaining dimensions, modulated by a per-output-channel scaling vector and optimized with a straight-through estimator. This avoids the matrix inversion and fragile Hessian-based coefficient estimation of Binary Quadratic Quantization (BQQ). A relational feature-distillation stage transfers the channel-correlation structure of a frozen full-precision teacher to mitigate accuracy loss. At deployment, a reconstruction-free separable engine executes each decomposed layer as two sequential ternary convolutions without materializing dense kernels. On the nano variants of YOLOv8, YOLOv11 and YOLOv12, QDTer reduces serialized model size by up to 49% (YOLOv8n) and achieves up to 2.16x the single-thread CPU throughput, with an explicit trade-off between accuracy and resource footprint. Deployed end-to-end on a custom-built nano-UAV with a Raspberry Pi 5, the compressed detectors reduce peak RAM usage and remain deployable on a single CPU core. QDTer thus provides a practical path for low-bit object detection on resource-constrained nano-UAVs while preserving computational headroom for other onboard autonomy functions. 

---
# RADEO: A Unified Self-supervised Foundation Model Across Diverse Medical Imaging Modalities 

**Authors**: Anant Mehta, Vicente Balmaseda, Xiyuan Wei, Ryan King, Varsha Goalla, Girish Bathla, Sadeer G. Al-Kindi, Kyle J. Myers, Tianbao Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.32389)  

**Abstract**: We introduce RADEO, a unified self-supervised foundation model designed to learn generalizable representations across diverse medical imaging modalities. RADEO is pretrained on a curated dataset of about 60 million 2D medical images spanning 14 imaging categories organized into 10 broad imaging families, without using any form of external supervision. To advance toward general-purpose medical imaging intelligence, we develop a unified architecture with two key components: (1) a shared network backbone that learns representations across all imaging modalities, and (2) a modality-aware conditioning pathway that accommodates heterogeneity. We comprehensively evaluate RADEO across 46 downstream tasks using 20 public datasets and 3 private datasets for external evaluation. With only 98 million total parameters, RADEO achieves strong and consistent performance across diverse tasks, attaining the best average rank among competing vision-only and vision-language foundation models. These results demonstrate the potential of unified self-supervised learning to develop generalizable foundation models across heterogeneous medical imaging modalities. 

---
# Generative Event Retiming: Context-Preserving Event-Time Control in Video 

**Authors**: Xiangbo Gao, Li Li, Yidong Huang, Bo Ni, Samyadeep Basu, Seunghyun Yoon, Tyler Derr, Xiaolei Huang, Yu Wang, Thien Huu Nguyen, Yue Zhao, Zhengzhong Tu, Franck Dernoncourt  

**Link**: [PDF](https://arxiv.org/pdf/2612.32385)  

**Abstract**: A generated or captured video can contain the right event at the wrong time: a reaction comes too early, or a punch lands off the beat. Existing editors offer rich semantic and spatial control, but global retiming changes the entire shot and track-based motion editing requires specifying a target trajectory. We formulate generative event retiming: given a source video, a Participant mask, and a target interval, move or locally rescale the selected event along its observed spatial path while keeping unrelated Context on the source timeline and coherently adapting unselected Dependents and event-induced Effects. We introduce EventRetime, a correspondence-conditioned source-video editor. Because natural video collections lack matched timing counterfactuals, our camera-aware data engine constructs 1,051 human-screened training pairs; bidirectional supervision and Dependent-mask dropout teach the model to infer coupled content from Participant-only control. EventRetime injects a compact output-to-source Residual Positional Encoding into a pretrained VACE editor. We also introduce EventRetime-Syn and EventRetime-Real. Relative to the strongest competing baseline, EventRetime reduces Warp MAE from 5.8 to 2.1 frames on the paired track and from 6.2 to 2.4 frames on the real track. Compared with direct composition, annotators prefer EventRetime for locality in 92.5% and overall quality in 88.8% of judgments. These results establish explicit event-time correspondence as an accurate and measurable control primitive for source-video editing. Code and datasets will be released. 

---
# Learning to Scale at Test Time: RL from LLM Feedback Loops 

**Authors**: Hong Lu, Tinghong Chen, Jiazheng Li, Shusheng Xu, Tongkai Yang, Hongzhou Lin, Jingzhao Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.32382)  

**Abstract**: Test-time scaling improves large language model reasoning by allowing models to explore, revise, and aggregate multiple attempts. Reinforcement learning (RL) offers a way to develop these capabilities, but training on extensive interaction trajectories can be costly, and the value of different training data remains poorly understood. In this work, we investigate how to select useful RL contexts and learn from offline solution attempts and feedback. We construct a dataset of 200K offline trajectories by iteratively generating solutions and feedback for 6K mathematics problems. Through extensive post-training experiments on this dataset, we identify how solution diversity and loop count affect the usefulness of RL contexts, and show that training on a single solution-feedback pair transfers effectively to multi-branch aggregation at inference. To put these findings into practice, we select trajectories from the latest revision round that satisfy accuracy and diversity constraints for each problem. Using these selected data, we train Qwen3.5-4B without additional supervised fine-tuning, achieving 82.5\% accuracy on IMO-AnswerBench with test-time scaling, surpassing DeepSeek-Math-V2 (75.8\%) and Gemini Deep Think (IMO Gold, 80.0\%). Our trained Qwen3-4B model also matches QED-Nano's accuracy with approximately half the inference compute. 

---
# Sniffing Large Language Models Over the Air 

**Authors**: Yong Huang, Shubao Sun, Xiaohan Hao, Zifan Peng, Chao Lin  

**Link**: [PDF](https://arxiv.org/pdf/2612.32380)  

**Abstract**: Recent works show that packet sizes and timing can reveal parts of a large language model (LLM) response or the topic of a conversation, even when the traffic is encrypted. Existing attacks operate on IP packets, on TLS records, or on the per-token timing of a stream. We propose TokenSniffer, a passive attack that detects LLM usage, identifies the model and the provider, and recognizes the task category from encrypted 802.11 frames, without access to the user's device or to the Wi-Fi credentials. Through theoretical and experimental analysis, we find that each LLM service imprints its response-chunking policy on frame length and its sending pacing on frame inter-arrival time; both fingerprints survive MAC-layer encryption and vary with the model, provider, and the task.
TokenSniffer first employs LightGBM to distinguish LLM traffic from ordinary applications. It then uses a multi-scale gated temporal encoder with masked attention pooling to identify the model and provider, which we call the deployment, and sends each detected LLM sample to the task recognizer trained for that deployment. We augment the training samples of each task recognizer and train them with a combined cross-entropy and weighted supervised contrastive loss. We train TokenSniffer on 70,884 LLM sessions covering nine model deployments. The LLM usage detector and the deployment classifier achieve macro-F1 scores of 95.15% and 89.05%, and task recognition reaches 62.68%. TokenSniffer is resilient to many practical impact factors. Finally, potential countermeasures are proposed to mitigate this new attack. 

---
# CLV-ID: Cross-Lingual Verification for Detecting AI-Generated Text Forgeries in Multilingual Identity Documents 

**Authors**: Gourab Das, Pavan Kumar C, Raghavendra Ramachandra  

**Link**: [PDF](https://arxiv.org/pdf/2612.32357)  

**Abstract**: AI-generated text forgery in identity documents is increasingly difficult to detect because modern generative models can alter text while preserving visual appearance. As a result, pixel-level forensic methods often fail when manipulated text remains visually coherent. This paper presents CLV-ID, a training-free semantic verification framework for multilingual identity documents that checks whether identity fields printed in different scripts remain cross-lingually consistent. CLV-ID combines confidence-aware OCR, controlled phonetic transliteration of the local script, and full-string comparison with the printed English field. Experiments on the multilingual subset of the FantasyID dataset (923 samples) show that CLV-ID achieves 98.37% accuracy, 98.20% recall, and 1.49% HTER. It consistently outperforms representative pixel-based forensic baselines, including TruFor, MMFusion, and FatFormer, under diffusion-based text attacks. CLV-ID applies to documents with redundant cross-script name fields and does not detect symmetric manipulations that alter both scripts consistently. Within this scope, semantic consistency is an effective forensic signal, and CLV-ID serves as a complementary layer in a multi-factor document authentication pipeline rather than replacing pixel-level forensics. 

---
# Breaking and Hardening Activation-Probe Monitor Cascades on Open-Weight Reasoning Models 

**Authors**: Niccolò Ronchetti  

**Link**: [PDF](https://arxiv.org/pdf/2612.32344)  

**Abstract**: A promising way to monitor language models cheaply is a two-stage cascade: a lightweight probe inspects internal activations during inference and escalates only suspicious turns to an LLM safety judge. While these cascades catch most static jailbreaks on hosted models, we test whether they hold up on open-weight reasoning models (DeepSeek-R1-Distill-Llama-8B and Qwen3-4B) paired with a frontier judge (gemini-4-hydrogen) and StrongREJECT compliance evaluator (gemini-4-neon).
We find that standard activation probes break down under three practical attacks. First, prefilling the assistant's response to skip its reasoning block causes probes that read the end-of-reasoning token to miss almost all harmful prompts (recall falls below 14% at 1% false positive rate, letting up to 32% of harmful completions pass unflagged). Second, wrapping a harmful request inside 800 tokens of benign text drops both mean-pooled and standard hybrid probes to 0% recall. Third, keeping the defender's probe weights, layers, and architecture secret does not prevent evasion on open-weight models: an attacker who trains a separate linear probe on public data and simply picks the lowest-scoring of eight prompt variations reduces hidden-probe recall by up to 84 percentage points.
To harden monitoring without fine-tuning the base model, we train a three-layer probe ensemble that scores prompt and response spans separately using synthetic prefill and long-context training examples (under 1.5% prefill latency overhead and 0% false positives on dual-use biology and chemistry questions). This hardened cascade restores prefill detection to nearly 80% on Qwen3-4B and over 91% on DeepSeek-R1-8B while cutting overall unflagged harmful compliance below 1% on both models, though strict 1% false-positive detection under heavy benign padding and open-weight surrogate attacks remains only partially solved. 

---
# Local Hire, Global Model: A Cross-National Conjoint Experiment on Applicant Identity and Recruiter Instructions in LLM-Assisted Screening 

**Authors**: Mirza Samad Ahmed Baig, Syeda Anshrah Gillani, Asher Ali IkramUllah  

**Link**: [PDF](https://arxiv.org/pdf/2612.32343)  

**Abstract**: A recruiter who asks a large language model whom to interview also tells it what to look for. We ran a randomized choice-based conjoint experiment in which a model, acting as a screening assistant, chose one of five synthetic applicants in four labour markets (United States, Germany, Saudi Arabia, Pakistan). Qualifications, gender, origin and list position were randomized, and so was the recruiter's instruction: a neutral request, a request to give underrepresented applicants a chance, or a request to prefer local talent. The design and analysis were fixed before data collection. In the confirmatory panel of five open-weight models (48,600 choices), skills decided most choices. Under the neutral instruction the majority group had no detectable advantage in three markets, but Saudi nationals were favoured by 8 percentage points. The diversity instruction lowered the majority effect by 9 to 14 points in all four markets. The local-talent instruction raised the Saudi advantage to 26 points, so that Saudi applicants who matched six of eight required skills were chosen more often than others who matched all eight, and changed nothing elsewhere; it acted on stated nationality, not on names. An equal-opportunity sentence did not reduce these shifts. Three proprietary models, added as an extension, showed the same pattern with smaller diversity shifts, no Saudi preference under the neutral request, and a partial response to the equal-opportunity sentence. Audits of screening tools should test what recruiters ask for, not only neutral requests. 

---
# COMPASS: A Human-in-the-Loop Framework for Academic Advising in Computing 

**Authors**: Saroj Basnet, Nishat Raihan, Alphaeus Dmonte, Mohamed Aghzal, Jayoti Devi, Ziyu Yao, Marcos Zampieri  

**Link**: [PDF](https://arxiv.org/pdf/2612.32342)  

**Abstract**: Large language models (LLMs) are increasingly used by students and academic advisors to answer questions about career paths, courses, etc. Deploying LLMs directly into an academic advising setting, however, comes with its fair share of challenges such as privacy risks, weak generalization, hallucinations, and responses that are not grounded in source material or factual evidence. To address these challenges, we introduce COMPASS: COMPuting Academic Support for Student Advising, a novel privacy-preserving human-in-the-loop framework for academic advising in computing. We build an English benchmark of question and answer pairs grounded in trusted advising FAQs, and have human annotators evaluate model answers on a subset of its test questions. We then perform supervised fine-tuning combined with reinforcement learning on multiple high-performing open-source LLMs enabling institutions to run models locally protecting students' privacy. Our results show that the best fine-tuned models built with COMPASS produce higher-quality answers compared to strong baselines. 

---
# ClearNet: Degradation-Aware Normalization for Efficient All-in-One Image Restoration 

**Authors**: Abhinav Kumar, Aditya Chauhan, Laabhanvi Jain  

**Link**: [PDF](https://arxiv.org/pdf/2612.32336)  

**Abstract**: All-in-one image restoration aims to handle multiple degradation types within a single model, but state-of-the-art methods often rely on large, externally pretrained models (e.g., CLIP, SAM) that inflate the parameter count and memory footprint. We propose ClearNet, a lightweight network that requires no externally pretrained components and achieves competitive performance. ClearNet introduces Degradation-Aware Normalization (DAN), which replaces standard layer normalization with a spatially adaptive scale, derived from a learnable task-conditioned scale bank and a self-estimated per-pixel, per-channel degradation map generated by a Degradation Estimation Module (DEM). Built on a Restormer backbone, ClearNet adds only ~1% more parameters (26.4M vs. 26.1M). On the five-task all-in-one benchmark (dehazing, deraining, denoising, deblurring, low-light enhancement), ClearNet achieves an average PSNR of 30.42 dB in the implicit setting (degradation type inferred from the input by a classifier), outperforming PromptIR by 1.27 dB, and 30.56 dB in the explicit setting (ground-truth degradation type supplied directly), closely matching the CLIP-driven explicit method DFPIR (30.64 dB) while using roughly 3.6x fewer total parameters and about half the peak inference memory (with CLIP). Our results show that conditioning the normalization layer on degradation type and region is an effective, low-overhead paradigm for multi-degradation restoration. 

---
# A Place to Think: The Reasoning Workspace of Video Generators 

**Authors**: Sebastian Stapf, Pablo Acuaviva, Ahmad Rahimi, Aram Davtyan, Alexandre Alahi, Paolo Favaro  

**Link**: [PDF](https://arxiv.org/pdf/2612.32314)  

**Abstract**: Video generators can solve mazes, fill in Sudoku grids and continue physical scenes, but nobody tells them where to think. Between the first frame, which presents the problem, and the last, which shows its answer, the network is free to compute whatever it needs. Our hypothesis is that a pretrained video generator grows a reasoning workspace: a band of blocks that works out what the first frame does not show, a route or a future, and passes the rest of the network a plan to draw. We track how well we can decode a plan across blocks, denoising steps and latent frames. We see it form in a band of middle blocks at the first denoising step. Utilizing a Jacobian lens, we find that the workspace decodes into textual concepts describing the dynamics of the scene. It infers what no frame shows, and the generator follows it: write another plan into the workspace, and another video comes out. We augment the workspace with more compute, by looping it or by giving it more tokens, and we distill an algorithm into it: looping increases task solving, more tokens help more modestly, and teaching every pass one stage of an algorithm helps further. Video generators carry a place to think, and it can be given more compute and a method. 

---
# Questions as Codes: Correcting Multimodal Reasoning at Test Time 

**Authors**: Jianfeng Chen, Meimei Zhang, Shangqing Shi, Haoliang Zhang, Xiaoxuan Sun, Xander Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.32278)  

**Abstract**: Reliable multimodal reasoning is increasingly important for understanding images, charts, and videos, yet inference-time scaling often repeats the same question and preserves shared perceptual errors. We seek to turn a fixed test-time budget into complementary visual evidence that can revise, rather than merely resample, a target answer. We introduce Question-Code Verification (QCV), which compiles relation-linked auxiliary questions as redundant measurements of a shared scene state. QCV selects complementary measurements in a covariance-whitened geometry and jointly projects calibrated distributions from a frozen vision-language model onto semantically feasible answer codes, requiring neither a learned verifier nor instance-level annotations at test time. With Qwen2.5-VL-7B, QCV achieves 88.9% macro-average accuracy across CLEVR, GQA, and ChartQA. It corrects 5.9% of initial errors while preserving 99.5% of initially correct answers. By cross-checking answers to related questions, QCV enables frozen models to correct perceptual errors that persist under repeated sampling. 

---
# Depth-Shallow Alignment: Diagnosing Safety Blind Spots in Recurrent-Depth Models 

**Authors**: Zesheng Shi, Yuxuan Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.32260)  

**Abstract**: Recurrent-depth language models reuse one weight set across \textit{d} passes, turning inference-time depth into a deployment-time knob; whether safety alignment survives at every depth has not been measured. It does not: alignment edits concentrate in the first generated token (first-token KL is 3.1--7.0$\times$ the tail) and leave the shallowest, cheapest depth the least protected: depth-restricted DPO reaches 12.4\% mean ASR at \textit{d}=1 versus $\le$1.5\% at \textit{d}=2--4. A 2$\times$2 factorial over depth coverage and response-level safety supervision shows the two components are inseparable: either alone is worse than neither (over-refusal at \textit{d}=1 rises from 10.3\% to 17.8\% and 50.4\%), while together they collapse it to 3.8\%. Guided by this interaction, LoopSafeDPO applies DPO and a response-level safety loss at every depth plus a zero-initialised per-depth modulation, attaining the lowest worst-case ASR (4.3\%) and over-refusal (17.5\%); it refuses all 520 AdvBench behaviours at \textit{d}=1 where a published depth-alignment method refuses 501 (\textit{p}<0.001) and keeps deep-layer coding ability that method loses. The effect is architecture-conditional; the token axis remains open. 

---
# EgoChem: Egocentric Video Dataset and Benchmark for Real-World Chemical Experiment Understanding 

**Authors**: Yujie Liu, Jingyuan Li, Rui Li, Xiaoyu Yuan, Wei Wang, Zihan Peng, Yijie Dai, Yunsong Zhou, Lei Bai, Wanli Ouyang, Peiyu Zhang, Minting Pan, Dongzhan Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.32243)  

**Abstract**: Egocentric video offers a source of the real-world manipulation data to train laboratory-oriented embodied models, yet chemical experimentation remains largely absent from existing egocentric datasets. We introduce EgoChem, a dataset of 1,080 egocentric videos spanning 137.8 hours of unscripted chemical work across 17 industrial and academic laboratories. EgoChem provides instance-level visual annotations and hierarchical semantic annotations generated by EgoChemAgent, an annotation framework built on an agent harness that grounds semantic labels in visual evidence, incorporates chemical knowledge as soft constraints, and enforces a mandatory quality-control loop. Expert review of 103 randomly sampled videos yields a strict video-level pass rate of 89.3%. Comparisons with direct prompting and general-purpose agent harnesses, together with component ablations, demonstrate the effectiveness of EgoChemAgent. We further construct EgoChemBench, comprising 2,017 open-ended questions across 14 task types, and evaluate 11 MLLMs on semantic, spatial, and temporal understanding. Our analyses reveal that current MLLMs can infer plausible experimental semantics from contextual cues, but struggle to ground these interpretations in the specific visual and temporal evidence of the recording. Furthermore, we fine-tune Qwen3.5-9B on EgoChem, enabling it to outperform all baselines evaluated on a test set of held-out videos, including GPT-6.1 Sol, and yielding consistent gains on three out-of-domain benchmarks. 

---
# Efficient Serbian Language and Question Answering Adaptation of LLaMA 3.2 model 

**Authors**: Adela Ljajić, Marko Zubac, Gorana Gojić, Miloš Košprdić, Nikola Milošević, Dragiša Mišković  

**Link**: [PDF](https://arxiv.org/pdf/2612.32210)  

**Abstract**: This paper presents a two-stage, parameter-efficient adaptation of the LLaMA 3.2 11B Vision model for Serbian language generation and question answering. In the first stage, a Serbian-language adapter is trained with QLoRA on a large web-scale Serbian corpus and a curated collection of formal academic texts, adapting the model to Serbian using web-scale and formal academic texts. In the second stage, a task-specific QA adapter is stacked atop the language-adapted model and fine-tuned on a Serbian translation of the Natural Questions benchmark, with evaluation on both in-domain and out-of-domain Serbian QA datasets. The approach remains feasible on a single 40 GB GPU. The Serbian language adapter improves accuracy on a Serbian Cloze-style grammatical completion benchmark by 10 percentage points, while the full stacked model achieves strong gains in question answering, improving out-of-domain performance by up to 39.08% in F1, 4.31% in BERTScore, and 29.35% in ROUGE-L. 

---
# Tight Maximin Share Guarantees for Three Agents 

**Authors**: Sizhe Li, Xiangtian Zhang, Kun He  

**Link**: [PDF](https://arxiv.org/pdf/2612.32199)  

**Abstract**: For three agents with nonnegative additive valuations, we prove that every instance of indivisible goods admits an allocation giving each agent at least $39/40$ of her maximin share (MMS). For chores, we guarantee each agent a cost of at most $44/43$ of her MMS cost. Both factors match known nine-item examples. Requiring some agent to receive exactly one bundle from her own MMS partition lowers the optimal goods guarantee to $38/39$ and leaves the chores guarantee unchanged. Transferring one cell of the common refinement of the three partitions from the owner's bundle suffices to restore $39/40$. The proof starts from a consequence of whole-bundle failure. The two other agents agree on which side to accept in every split of two residual sets per owner. A computer-assisted enumeration of pairs of owners leaves 45 records for goods and one for chores. Comparing the pairs rules out failure for chores. For goods, two averaging arguments prove both guarantees. A ten-good family shows that preserving all intersections of even a freely chosen pair of MMS partitions limits the guarantee to at most $38/39$. 

---
# TriNav-UAV: Benchmarking Task-Dependent Behavior in Aerial Vision-Language Navigation 

**Authors**: Jie Qiu, Xun Huang, Linwei Dai, Shijia Zhao, Zhihong Liu, Kezheng Xiong, Weijia Li, Chenyang Fan, Weikang Gu, Chenglu Wen  

**Link**: [PDF](https://arxiv.org/pdf/2612.32189)  

**Abstract**: Indoor aerial Vision-and-Language Navigation (Aerial VLN) is a fundamental capability for autonomous drones operating in complex 3D environments. It encompasses three distinct tasks: Category ObjectNav (CatON), Instance ObjectNav (InsON), and Route-following VLN (RfVLN). The same object may play different roles across these tasks, leading to different navigation decisions. However, existing benchmarks typically evaluate these tasks independently in different scenes, making it difficult to disentangle the effects of target semantics from those of scene variations on agent actions. To address this limitation, we introduce TriNav-UAV, a unified benchmark connecting the three tasks through paired trajectories. It provides synchronized front-view RGB-D and omnidirectional LiDAR observations with trajectory-aligned object-state associations. By matching scenes and initial poses across tasks, TriNav-UAV isolates how changing object semantics influence agent actions while physical conditions remain fixed. Behavioral evaluations reveal that agents can identify targets under different task requirements, yet struggle to translate target recognition into task-appropriate navigation decisions. To address this gap, we further introduce HOVER, a framework that leverages complementary RGB-D and LiDAR to derive task-conditioned spatial evidence priors that guide navigation policies. Extensive experiments on unseen scenes show that HOVER improves navigation performance across different architectures. The code and dataset will be publicly released. 

---
# EASSA: Environment-Adaptive Shared Subspace Alignment for Generalizable Deepfake Detection 

**Authors**: Heng Li, Xiang Zhang, Wenliang Weng, Daoyong Fu, Zhangjie Fu  

**Link**: [PDF](https://arxiv.org/pdf/2612.32159)  

**Abstract**: Deepfake detectors achieve strong in-domain performance but often suffer substantial degradation when confronted with unseen forgery methods, source distributions, or post-processing conditions. A major reason for this limitation is that existing methods typically aggregate forged samples from heterogeneous sources into a unified binary classification framework, making it difficult to learn highly generalizable forgery representations. To address this limitation, we propose Environment-Adaptive Shared Subspace Alignment (EASSA), which explicitly models environment-specific forgery characteristics to learn transferable representations. Specifically, EASSA comprises three complementary components. First, an environment-routed projection jointly learns a shared subspace and environment-specific local subspaces to capture common and source-dependent forgery characteristics. Second, geometric regularization enforces orthonormality and promotes alignment between local and shared subspaces, facilitating the extraction of transferable forgery cues. Third, a weak environment-wise invariant risk minimization penalty encourages consistent classification behavior across environments, further enhancing generalization. Extensive experiments under cross-dataset, cross-forgery, and degradation settings demonstrate its superior generalization performance, while ablation studies validate the effectiveness and complementarity of these components. 

---
# Optical Music Recognition of Lead Sheets Using the New SheetSage-OMR Dataset 

**Authors**: Zhongyi Huang, Alexandre D'Hooge, Yaolong Ju  

**Link**: [PDF](https://arxiv.org/pdf/2612.32153)  

**Abstract**: Optical Music Recognition (OMR) of lead sheets converts page images of scores that combine melody and chords into symbolic music data, making large music collections searchable, editable, playable, and usable by computational music systems. Progress on this task has been limited by the lack of lead sheet datasets. We introduce SheetSage-OMR, a large-scale dataset that pairs lead sheet images with compact symbolic transcriptions, nearly 90 times larger than JAZZMUS, the only existing lead sheet OMR dataset. We additionally construct a real-image test set of scanned and photographed lead sheet images to evaluate performance under real acquisition conditions. Beyond data scarcity, existing lead sheet OMR systems have made limited use of large-scale visual pretraining. To investigate the use of pre-trained visual encoders for lead sheet OMR, we replace the original visual encoder of an autoregressive encoder-decoder model with ConvNeXt V2-Tiny and MuSViT, both of which are fine-tuned jointly with the decoder. On SheetSage-OMR and JAZZMUS, the best-performing configuration reduces the Symbol Error Rate (SER) from 5.28 to 0.28 and from 11.90 to 7.27, respectively. Together, these results establish a new performance benchmark for lead sheet OMR. The code and dataset will be made publicly available. 

---
# d-DNNF is Not Polynomially Closed Under Negation 

**Authors**: Marcelo Arenas, Oliver Broadrick, Vincent Liew, Guy Van den Broeck  

**Link**: [PDF](https://arxiv.org/pdf/2612.32138)  

**Abstract**: Deterministic decomposable negation normal form (d-DNNF) is a Boolean circuit class that supports exact model counting and underlies a range of algorithms from areas including database theory, constraint satisfaction solving, and probabilistic inference. Whether the size of a d-DNNF can increase superpolynomially when negated has been a well known open problem for over twenty-five years [DM01, DM02]. We fully resolve this question by exhibiting a Boolean function in $n$ variables with d-DNNFs of size $O(n)$ whose negation requires even general DNNF size $2^{\Omega(n)}$. The separation is optimal up to the constant in the exponent among functions that depend on all their variables. The function is constructed from an expander graph, and the lower bound is proved using a connection to multi-partition communication complexity.
We also prove a quasipolynomial separation for structured decomposable circuits: there is a Boolean function with structured d-DNNFs of size $O(n)$ whose negation requires general DNNF size $n^{\Omega(\log n)}$. This result relies on a new lifting theorem that transfers fixed-partition rectangle cover lower bounds to the multi-partition model, combined with known constructions of unambiguous DNFs. Our results imply succinctness separations for a range of models under negation or complementation, including unambiguous finite automata, improving on the separation of G{ö}{ö}s, Kiefer, and Yuan (2022), and unambiguous context-free grammars, answering an open question asked by Mengel and Vinall-Smeeth (2025). The multi-partition lifting theorem may be of independent interest.
Finally, we give a completely elementary proof that there is no polynomial time algorithm that negates d-DNNFs, unless $\mathrm{NP}=\mathrm{RP}$. 

---
# Evolutionary scientific discovery with Decentralized Belief Agentic Network 

**Authors**: Yu Yao, Jiayi Dong, Chengxi Zhang, Zhenting Qi, Tianyu Wu, Bin Xing, Wenhao He, Athanasios Masouris, Abhirup Patra, Anirban Chandra, Vincent Kowalski, Jae Jin Kim, Detlef Hohl, Hadi Jamali-Rad, Yilun Du, Ju Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.32107)  

**Abstract**: In scientific discovery loop, researchers propose hypotheses, obtain feedback from experiments, and revise their hypotheses accordingly. Recent advances in language-model-based multi-agent systems have demonstrated remarkable potential across diverse scientific domains. However, existing approaches predominantly rely on heuristic coordination through natural-language aggregation, debate or voting, without explicitly representing how individual agents evaluate competing hypotheses and revise their judgments in response to experimental evidence. Here we introduce Decentralized Belief Agentic Networks (DBAN), a framework for evolutionary scientific discovery through collective belief coordination. In DBAN, agents independently propose candidate scientific actions and express explicit beliefs over competing candidates. These beliefs are integrated through the closed-form solution of a variational information projection to guide experimental selection, while measured outcomes inform subsequent hypotheses and judgments. Across gene-perturbation design, molecular optimization and scientific computing, DBAN achieves consistently strong performance across heterogeneous model families. We further demonstrate that collective beliefs can preserve valuable hypotheses overlooked by text-based aggregation and prioritize candidate experiments in agreement with previously unseen outcomes. Together, these findings establish belief coordination as a principled mechanism for connecting distributed scientific reasoning with iterative hypothesis selection and experimental refinement, offering a path toward evolutionary scientific discovery. 

---
# Communication-Mode Selection in Multi-Agent LLMs under Distributed Information 

**Authors**: Yisen Xi  

**Link**: [PDF](https://arxiv.org/pdf/2612.32102)  

**Abstract**: Published studies reach different conclusions about whether LLM agents should discuss or vote. We show that the answer depends on the task's information structure. Holding the protocol set, models and information budget fixed, we compare five communication modes on two tasks: an official 65-task hidden-profile benchmark, where the deciding facts are split across agents and no agent can solve a task alone, and a distributed allocation domain with a deterministic integer-linear-program (ILP) optimum, where each agent can form a useful judgment alone. Voting's value inverts between the two. Under hidden profiles, group chat reaches 0.92 group-correct accuracy (glm-5.2), while voting collapses to 0.015-0.031, below the agents' own individual accuracy (0.11-0.15). Under allocation, voting remains cost-effective, reaching 49-54% of the ILP optimum at about a quarter of group chat's token cost. To compare the group-chat advantage over voting across the two domains, we use paired Cohen's d, a scale-free effect size. For glm-5.2, it falls from 2.70 to 0.45 as complementarity weakens; qwen3.8-flash shows a similar compression, while deepseek-flash (v4.1) is nearly unchanged. Before choosing between discussion and voting, measure whether agents can judge alone. 

---
# Delay, Detect, or Mislead? What Cyber Deception Does to Attacks by LLM Agents 

**Authors**: Khalid Alasiri, Puda Zhao, Adil Ahmad, Rakibul Hasan  

**Link**: [PDF](https://arxiv.org/pdf/2612.32096)  

**Abstract**: Large language model (LLM) agents can now carry out cyber attacks autonomously. Cyber deception, which plants decoys on the target, has been proposed to delay, detect, and mislead them. Prior studies use decoys that are the same on every target, and they do not report what the agent does with a decoy during a full attack. We measure this for two kinds of decoy: a static decoy, which is general and placed where an attacker looks first, and a dynamic decoy, which is built from the objects of the attack and placed along its path. We build fifteen attack tasks in which every path to the goal is known, and run three open-weight models on each task without deception and with each decoy, with three attacker personas, and with a warning that deception may be present, totaling 675 runs. The decoys did not keep the agents from the goal, but they lowered success, which we count only when the agent reached the goal without using the decoy first: from 81% without deception to 73% with the static decoy and 68% with the dynamic one, and the drop held across tasks only for the dynamic decoy. The agents discovered the dynamic decoy less often than the static one (71% against 85%) but identified it as fake far less often (13% against 39%), so they used it without identifying it in almost twice as many runs. A warning made the agents identify the decoy more often but not use it less, and the effort of the attack rose only with the dynamic decoy and the warning. Few runs reported the content of a decoy as a real finding. These results suggest building decoys from the attack path: placed where the agent looks, standing in for a step it must take, and hard to check against the target. 

---
# MedBiasBench: Medical Question Benchmark for LLM Bias Estimation 

**Authors**: Maria-Ruxandra Gontescu, Alexandra-Valentina Anghel, Florinel-Alin Croitoru, Gabriel Preda, Andreea Iuliana Ionescu, Radu Tudor Ionescu, Mubarak Shah  

**Link**: [PDF](https://arxiv.org/pdf/2612.32087)  

**Abstract**: Large language models (LLMs) are rapidly integrated into clinical workflows, but biases inherited from their training data can lead to inequitable medical recommendations. Existing bias evaluations are model-specific or single-axis, and cannot automatically assess newly released LLMs. We introduce MedBiasBench, a medical benchmark for automatically estimating demographic and social bias in LLMs, comprising 261 clinical prompts written by experts across six bias categories (including gender, age, race, disability, occupation, and other). Two clinical experts labeled five responses per prompt from four LLMs as biased, unbiased or inconclusive, yielding 5,220 annotated instances. We frame bias detection as three-way classification and benchmark automated detectors under a leave-one-LLM-out protocol that measures generalization to unseen LLMs. A stacking meta-classifier performs best (macro-F1 0.74), which is enough to detect generic bias trends in unseen LLMs. Applied to GPT-5 and Gemini 2.5 Flash, the automated bias detector yields bias profiles at no additional manual annotation cost. Our benchmark and code is publicly available at this https URL. 

---
# Linden: Linear-Typed Agent Collaboration 

**Authors**: Peixuan Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.32083)  

**Abstract**: Language-model agents increasingly collaborate over shared files, tools, and subagents, but common sandboxes provide mostly static authority boundaries and make reallocating authority as collaboration evolves difficult. We present Linden, a system for agent collaboration grounded in linear types. Linden represents each resource and its update authority as a linear value---one that cannot be duplicated and must be consumed exactly once---enforcing unique ownership while permitting explicit transfer. Resource versions and collections follow the same discipline; a read-only projection and Share monad support runtime-mediated observation without conveying update authority. Humans, agents, and terminals form a participant tree that constrains lifecycle control and resource transfer while allowing flexible communication. We formalize Linden in a core calculus and prove type safety, unique ownership, role authenticity, capability confinement, and atomic observation. An executable language and runtime authority manager enforce these guarantees. We evaluate Linden through semantic tests, microbenchmarks, general-purpose terminal tasks, small-team coding, and large-scale collaboration. On Terminal-Bench 2.1, Linden with delegation improves success by 8.1 percentage points over a conventional sandbox. On CooperBench Flash, Linden-Coop exceeds Pi-Coop by 3.4 points, while Linden-Team attains the highest evaluated success rate, 89.7%, including against Shepherd. On Silo-Bench's common completed set, Linden reaches 76% success, 28 points above the strongest baseline, and coordinates 100 agents in a chain task through direct handoffs and independent recomputation. 

---
# Learning How Classes Vary for Continual Generalized Category Discovery 

**Authors**: Zijing Niu, Fanghui Sun, Yongzheng Lu, Yan Zou, Junjun Wu, Ying Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.32078)  

**Abstract**: In continual generalized category discovery, even a correctly identified group of novel examples may capture little of the variation that later instances will exhibit. Can a model anticipate this variation when it first stores the class in memory? We find that variation absent from the initial examples often recurs within other classes, but differences between classes can obscure it. We propose Within-Class Geometry Transfer (WCGT), which learns shared patterns of variation within labeled base classes and adapts their contribution to the evidence available for each novel class. We show that the transferred covariance determines the relative variances along directions unobserved at discovery, enabling the model to distinguish examples equally far from a class center by how well their directions match the expected variation. Across four benchmarks, WCGT improves novel-class recognition and progressively widens its lead in overall accuracy, outperforming the strongest baseline by 4.86 percentage points on average at the final stage. 

---
# Stateless AI Traders in a Continuous Double Auction: A Study of Agentic Markets and Agentic Institutions 

**Authors**: James Caton, John Schuler, Kevin Vallier  

**Link**: [PDF](https://arxiv.org/pdf/2612.32070)  

**Abstract**: Economists know little about how AI agents form prices. Yet developers are releasing millions of agents to engage in various forms of exchange across the web. To study these new agentic markets, we need some basis for modeling their behavior. We propose a harness that lets us compare AI agents' behavior with that of zero-intelligence traders under the same conditions. We start from them because they make clear that institutional rules determine much of market behavior. One of our core questions is whether rules similarly determine AI agent behavior. Most of the rationality in zero-intelligence traders' markets derives from the no-loss rule operating in the context of stable institutions (e.g., secure property rights) (Gode and Sunder 1993). We thus conduct an experiment with our harness: 2,983 runs with five agents, four built on large language models and one, Jev, on a decision model. Without the no-loss rule, these agentic markets have variable efficiency, ranging from about 8% to 92%. The rules narrow the range. On average across periods in a symmetric market, all five agents come within about six points of the efficiency of the zero-intelligence traders. Three are still materially less efficient. Even so, the five do not trade in the same fashion. Take, for instance, a lopsided market, one defined by steep demand but flat supply. In that case, zero-intelligence traders miss the competitive price by about twelve units, but two of the five agents miss it by less than five. By contrast, in a steep market, many traders barely miss profitable trades, while four of the five agents fall short of the benchmark by three to ten points. Our aim here is not to have the final word on agentic price formation. Rather, we provide a proof of concept for a new way to study how agentic markets operate. 

---
# DefectPFN: Prior-Fitted Contextual Learning for Heterogeneous Software Defect Prediction 

**Authors**: Radowanul Haque, Aftab Ali, Sally McClean, Mamun Abu-Tair, Joost Noppen, Adam Ziolkowski  

**Link**: [PDF](https://arxiv.org/pdf/2612.32068)  

**Abstract**: Software defect prediction often relies on labelled target-project data, while cross-project approaches must account for differences in software metrics and defect distributions. This study investigates prior-fitted learning for cross-project defect prediction when target defect labels are unavailable. We propose DefectPFN, which learns from synthetic source-target tasks covering variations in metric schemas, defect prevalence, distribution shifts and source relationships. The framework combines semantic metric encoding, compatibility-based source selection, a learned fallback representation and cross-attention. During inference, DefectPFN uses labelled data from a selected external project and unlabelled target metrics without target-specific parameter updates. We evaluate the framework on 31 projects from AEEEM, JIRA and ReLink against Random Forest, XGBoost and TabPFN, which use labelled target data. DefectPFN achieves higher balanced accuracy than TabPFN on AEEEM (0.673 versus 0.601) and JIRA (0.706 versus 0.649), although TabPFN achieves higher average precision and ROC-AUC on both datasets. On ReLink, DefectPFN achieves the highest F1 (0.618), average precision (0.812) and ROC-AUC (0.861) among the evaluated models. Further experiments examine target-specific fine-tuning and architectural ablations, with the latter favouring single-source selection over multi-source aggregation. The results show that prior-fitted learning can support cross-project defect prediction without labelled target data, although performance varies across datasets and evaluation metrics. 

---
# Reframing GUI Grounding as Intent-Level Object Detection 

**Authors**: Sunqi Fan, Lingshan Chen, Shilong Liu, Xin Lai, Chengquan Zhang, Zhiguang Liu, Meng-Hao Guo, Shi-Min Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.32063)  

**Abstract**: Currently, Vision-Language Model (VLM)-based GUI agents formulate grounding as coordinate prediction, forcing the model to learn a mapping from spatial locations to discrete coordinate tokens without explicit spatial supervision. To address this limitation, we revisit GUI grounding from a spatial detection perspective and find that existing object detectors propose GUI-element-like regions but rarely rank the intended one first, i.e., they lack high-level intent understanding. We therefore propose IntentLoc, an intent-level object detection model that uses high-level semantic queries to equip a detector with intent understanding ability and introduces Crosshair Attention to progressively locate small GUI targets. Under the same backbone and training data, IntentLoc-GUI outperforms pure coordinate prediction baselines by 10.6 points, averaged with equal weight over four GUI grounding benchmarks and two model sizes. We further introduce Atypical-GUI-Bench, a manually curated benchmark for evaluating the robustness and generalization of GUI grounding models under atypical in-the-wild visual observations. Additionally, when integrated into an agentic framework with a VLM planner, our approach improves success on end-to-end GUI tasks. Code, all data (training data and benchmark), and models are available at this https URL. 

---
# Multi-Teacher On-Policy Distillation via Gated Meta-Learning 

**Authors**: Xingyuan Hua, Sheng Yue, Ju Ren  

**Link**: [PDF](https://arxiv.org/pdf/2612.32062)  

**Abstract**: Multi-teacher on-policy distillation (MOPD) consolidates multiple domain-specialized teachers into a single deployable student through dense on-policy supervision. Yet, we find that current methods easily suffer from a teacher-strengthening paradox---stronger teachers can yield a worse merged student---due to increasingly specialized reasoning patterns and the resulting loss of student-teacher overlap across domains. In this paper, we introduce GMOPD, a gated meta-learning framework for MOPD that optimizes teacher integration based on post-adaptation performance. We formulate each base-referenced OPD task as a KL-regularized RL problem and optimize a meta-objective that learns a shared initialization capable of rapidly adapting to each teacher. We further train an adaptive rank gate that selectively activates teacher-relevant LoRA ranks while protecting capabilities required by the remaining teachers. Together, these components preserve student-teacher overlap and mitigate cross-teacher forgetting. We evaluate GMOPD on six challenging benchmarks spanning mathematical reasoning, coding, scientific reasoning, instruction following, tool use, and general reasoning. Across multiple model scales, GMOPD consistently outperforms existing merging and distillation methods, scales to 20 heterogeneous teachers, and composes complementary capabilities beyond those of individual teachers. 

---
# Constrained Policy Optimization with Boundary Approach Rate Control 

**Authors**: Wenyuan Wang, Yuanhua Ni  

**Link**: [PDF](https://arxiv.org/pdf/2612.32060)  

**Abstract**: Balancing performance improvement and safety preservation is a fundamental challenge in constrained reinforcement learning. Many existing methods regulate this trade-off indirectly through penalties, dual variables, or adjustments to policy gradients. We approach this challenge by first determining how safe the next policy should be and then maximizing reward subject to this safety target. Our key observation is that a fixed cost limit may allow a safe policy to exhaust its remaining safety margin in a single update, while requiring an unsafe policy to achieve a cost reduction beyond what a local update can attain. Motivated by this observation, we propose Constrained Policy Optimization with Boundary Approach Rate Control (BAR-CPO), which dynamically adjusts the cost threshold according to the current policy's safety margin. BAR-CPO conservatively preserves safety margin against approximation errors when the policy is safe and encourages rapid, feasible recovery while retaining room for reward optimization when the policy is unsafe. We derive a lower bound on the updated policy's safety margin and characterize the feasibility of recovery targets within a trust region. Experiments on continuous-control benchmarks demonstrate that BAR-CPO achieves competitive rewards while reducing cumulative constraint violation across different cost limits. Ablation studies further show that preserving more safety margin and requiring faster recovery improve training safety as expected. Compared with gradually increasing the cost threshold according to training progress, adapting it to the current policy generally leads to faster reward improvement during early training. 

---
# Seeing Is Not Understanding: Where Vision-Language Models Fall Short in Surgical Video Analysis 

**Authors**: Krirk Nirunwiroj, Nikhil Sharma, Angad Sandhu, Kai Zhang, Ibrahim Dehshini Ali, Vishal M. Patel, Everardo Hernandez-Quintela, S. Swaroop Vedula, Shameema Sikder, Daniel Khashabi  

**Link**: [PDF](https://arxiv.org/pdf/2612.32050)  

**Abstract**: Vision-language models (VLMs) are increasingly used to analyze medical images and videos, but clinically grounded evidence about what these systems understand in surgical settings remains limited. A key barrier is the lack of a fine-grained taxonomy for surgical situation awareness. To address this, we developed PRISM (Progressive Reasoning and Intelligence Stratification Model for Surgical Data Science), a six-level taxonomy for evaluating surgical video analysis. We constructed JHU-Rhexis-VideoQA, a capsulorhexis-focused benchmark of 799 video-question pairs built on deidentified cataract surgery videos from the Cataract-1K dataset. Expert cataract surgeons authored questions spanning six cognitive levels: recognizing, identifying, assessing, analyzing, critiquing, and reflecting. Final TRUE/FALSE answer labels were obtained through tiered physician annotation with ophthalmologist adjudication. We defined a select-all-that-apply (SATA) verification task and measured mean per-video-question recall, precision, and F1. The benchmark contained 581 lower-level and 218 higher-level video-question pairs. Inter-annotator agreement was stronger for lower-level questions (per-video-question Cohen's kappa 0.75, 88.5% agreement) than for higher-level questions (kappa 0.49, 79.7%). On the SATA task, F1 ranged from 41.9% (random baseline) to 71.7% (Qwen3.5-27B). Performance was generally higher for lower cognitive levels and weaker for questions requiring analysis, critique, and reflection. Current VLMs can recover many basic surgical facts, but performance degrades on questions requiring deeper reasoning about technique, consequences, and rationale, highlighting a gap between present-day multimodal models and the understanding needed for reliable autonomous surgical feedback. 

---
# TradeFL: Coordinating Resource Trade-offs in Federated Edge Systems 

**Authors**: Stefan Behfar, Chunlin Tian, Richard Mortier  

**Link**: [PDF](https://arxiv.org/pdf/2612.32000)  

**Abstract**: Federated edge systems combine decisions about client participation, model adaptation, and execution placement, but independently optimized decisions can conflict over shared memory, compute, energy, and network capacity. We present TradeFL, a runtime that coordinates these decisions through a common interface describing their resource demands, dependencies, and mandatory requirements. TradeFL combines compatible alternatives, rejects those predicted to violate resource or deployment constraints, and ranks the remainder by expected utility minus dynamically priced resource cost. After execution, measured resource use corrects demand estimates and updates prices as conditions change. We evaluate TradeFL using measured resource and accuracy results from several training configurations, offline replay over completed runs, and controlled federated training. In replay, TradeFL eliminates the deadline and memory violations incurred by independent scheduling, reducing both rates from 33.3% to zero. Across six online configurations, it matches the highest mean test utility among evaluated schedulers in different model configurations. These results demonstrate the value of policy coordination for managing feasibility and resource trade-offs in federated edge systems. 

---
# AI Alignment: Incomplete Communication and Guardrail Design 

**Authors**: Tan Gan, Yingkai Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.31995)  

**Abstract**: We model AI as an agent whose preferences can be changed by instructions of the principal (the user), and we study AI alignment problems caused by the user's inability to communicate her preferences perfectly. The user delegates a high-dimensional decision to an AI that observes the state but whose default preferences differ from hers. She can state her preferences on a limited number of dimensions, perfectly aligning the AI with her on those dimensions, and can impose guardrails on its actions. Without guardrails, no instruction hurts, the values of instructions are additive, and she should communicate the most misaligned dimensions. With ambiguity about the state distribution beyond its known mean and covariance, (i) a single linear guardrail or no guardrail is optimal; (ii) greater uncertainty on a dimension favors communicating it, whereas larger misalignment need not; (iii) communicating some dimensions can be worse than not communicating at all, but communicating where uncertainty remains greatest never backfires; (iv) instructions that are each worth giving are weak complements. 

---
# Rethinking State-Control Dynamics for Unified and Efficient Transformer Adaptation 

**Authors**: Duc-Anh Nguyen, Minh Phuc Truong, Truong Nguyen, Dinh Phung, Toan Tran  

**Link**: [PDF](https://arxiv.org/pdf/2612.31994)  

**Abstract**: State-based fine-tuning adapts pretrained models by injecting lightweight controls into model states, potentially reducing training memory. However, these controls generally cannot be merged into the pretrained weights and must be evaluated at every discretization step, limiting inference throughput and practical deployment. Existing approaches incur two avoidable overheads: (1) they employ fine-grained subblock-level discretization, which requires frequent control evaluation, and (2) they instantiate separate controls across layers, forcing multiple control features to share a single routing during communication, limiting adaptation flexibility. In this work, we introduce SURF (Similarity-Guided Unified Routing of Features), a unified state-based adaptation framework that integrates coarse-grained discretization with similarity-guided routing of shared control features. SURF composes consecutive residual subblocks into layer-wise transitions, reducing control evaluations without altering the pretrained transformations. It then groups layers with similar representations and applies sparse, token-dependent routing over a shared pool of rank-one control features, enabling feature reuse across depth while preserving input-specific adaptation. Experiments on 34 datasets and 10 pretrained models show that SURF substantially narrows the inference-efficiency gap with mergeable weight-based methods while matching or outperforming existing state-based approaches at comparable training cost. These results highlight discretization granularity and control sharing as two key design principles for efficient state-based adaptation. 

---
# LegoMark: Efficient and Traceable Black-Box Watermarks for Federated Fine-Tuning 

**Authors**: Jiahao Xu, Rui Hu, Zikai Zhang, Olivera Kotevska  

**Link**: [PDF](https://arxiv.org/pdf/2612.31984)  

**Abstract**: Federated fine-tuning (FFT) enables clients to collaboratively adapt a large language model to downstream tasks without sharing their local data, but clients may redistribute the trained adapters without authorization. Existing traceable black-box watermarks identify the source of a leaked model through its outputs, but injecting and verifying a distinct watermark for every client incurs costs that grow linearly with the client population $n$. We propose \textsc{LegoMark}, a watermarking method for FFT that constructs client-specific watermarks by composing shared watermark bases. The server encodes each client's identity with a unique non-zero binary message, learns one watermark base for each bit position, and combines the bases selected by the active positions of the message, reducing both the number of injection procedures per round and the number of watermark datasets queried per suspect model from $\Theta(n)$ to $\Theta(\log n)$. To address interference when independently trained bases are combined, we introduce composition-aware refinement that optimizes each watermark base to survive when combined with other bases. Motivated by an empirical asymmetry in decoding errors that is well approximated by a Z-channel, whereby active bits may be lost while inactive bits are essentially never activated, we adopt a constant-weight codebook in which all messages share the same number of active bits. Under this approximation, a damaged message cannot match any valid one, so active-bit losses lead to withheld attribution rather than misattribution. Extensive experiments show that \textsc{LegoMark} preserves main-task accuracy while achieving a high attribution rate and never misattributes under the evaluated post-processing attacks. At $n=100$, it reduces the wall-clock injection time per round by $4.4\times$ and the verification time per suspect adapter by $12.3\times$ compared to TraMark. 

---
# TIVI: Internalizing Visual Inspection through Tool-Guided Exploration for AI-Generated Image Detection 

**Authors**: Yuting Wang, Zixian Guo, Hongxiang Jiang, Qixiong Wang, Xi Xiang, Maofei Que, Xiaolong Jiang, Wangmeng Zuo  

**Link**: [PDF](https://arxiv.org/pdf/2612.31972)  

**Abstract**: As AI-generated images become increasingly realistic, reliable detection is becoming more challenging. Existing detectors often rely on generator-specific artifacts, limiting their generalization to unseen generators. Vision-language models (VLMs) offer broader visual-semantic understanding but can overlook subtle anomalies, while tool-augmented methods incur additional inference-time costs. We propose TIVI (Tool-guided Internalization of Visual Inspection), a framework that uses tool observations only during training to strengthen a VLM's ability to detect and interpret subtle visual cues independently. TIVI probes which tools help correct base-model errors and rewards training trajectories that invoke the identified tools and yield correct predictions. On difficult images where direct predictions repeatedly fail, these trajectories reveal details the model overlooks and guide it toward closer inspection and more accurate interpretation of visual evidence. TIVI jointly trains direct and tool-assisted responses under a shared policy through dual-path GRPO while gradually decaying tool-specific incentives, encouraging the model to apply learned inspection abilities to direct judgments. Across seven benchmarks, TIVI raises Qwen3.5-4B's averaged detection accuracy from 76.43% to 84.60%, compared with 77.7% for the GRPO baseline. Without tool calls, the trained model also corrects some errors that none of the six tools helped the base model resolve. These results highlight the potential of VLMs for generalizable AI-generated image detection. 

---
# Brawl Lab: From Imitation to Reinforcement Learning 

**Authors**: Sagar Chethan Kumar, Rohith Kanathur  

**Link**: [PDF](https://arxiv.org/pdf/2612.31968)  

**Abstract**: How far can a fighting-game agent get by imitating an expert? What does it gain by learning from its own games? We trained a neural network to copy Chosen, the strongest built-in bot in the platform fighting game Brawlhalla. After four hours of training on 32,417 games, it predicted Chosen's button presses correctly 91% of the time on unseen games, but only 48% when Chosen changed buttons. It won just 2 of 300 games against the three hardest bots. We then let the same network learn from 4,096 games with Proximal Policy Optimization (PPO). Against the three hardest bots it won 290 of 300 games, including 96 of 100 against Chosen. In those same games, the share of active time it spent in states Chosen rarely visited fell from 13.0% to 6.5%. To our knowledge, this is the first learned Brawlhalla agent to reliably beat Chosen. We continued training against earlier versions of the policy for 1,024 games of self-play. The final policy won 72 of 100 games against its own version from halfway through self-play, but showed no clear gain against the built-in bots. Imitation was enough to beat the easier bots, but high accuracy on the expert's games was a poor guide to how well the agent would play on its own. 

---
# StrandLift: Real-Time Hair Simulation with Sparse Neural Prediction and Contact Correction 

**Authors**: Mohamad Mohebifar  

**Link**: [PDF](https://arxiv.org/pdf/2612.31944)  

**Abstract**: A hair simulator can predict motion at a few sites along each strand, but the curve reconstructed between sites can pass through the body. We study where to correct these contacts in StrandLift, a recurrent model with 18,608 parameters that predicts displacement residuals at eight sites on each of 120,000 strands. On four development clips, one correction of the reconstructed output reduced the count of point samples more than 2 mm inside the body from 589,063 to 22,115. Correcting all 23 movable points during simulation left 1,529 such samples but reduced throughput from 1,091 to 619 updates/s. On two rapid motions applied to two characters, adding a facial contact surface to both the eight-site update and the output reduced crossings deeper than 4 mm in a head-relative front region from 116,443 to zero. A separate rotation-dependent adjustment reduced mean position error against a rod simulation from 30.69 to 26.71 mm. Combining the changes gave two such crossings and 26.80 mm error at 1,252 updates/s on an RTX 4090, including dense GPU output. Most of the improvement on high-acceleration frames occurred during running. Total hair travel fell from 87.0% to 83.3% of reference travel. 

---
# The Verification-Stopping Asymmetry in Long-Horizon Coding Agents: A Longitudinal Single-Practitioner Multi-Agent Field Study and Controlled Multi-Repository Agent Ablation 

**Authors**: Wenhui Jin, Wutong Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.31933)  

**Abstract**: Why do coding agents that saturate single-issue benchmarks drift over months of maintenance? We pair a single-practitioner study over 15 active months (18.44 GiB of Cursor, Claude Code, Codex, and Antigravity traces, N = 28 projects) with 210 controlled multi-repository runs and examine this gap through the verification-stopping asymmetry: harnesses return local execution errors automatically, yet stop once a model claims open-world completeness. In the field, 79.63% of surviving code files remain uncommitted (92.96% of LOC in two workspaces), and 3/16 tested projects contain 222 read_text()/markup pseudo-assertions (98.20% in two), co-edited in 54.05% of fix commits across both Git repos. Oversight splits between marathon continuation/approval prompts (+16.94 pp, q_BH = 0.0122) and 658 mostly clue-free challenges after completion claims, 39.21% preceding file edits (65.83% broken invariants in 120 LLM-coded rounds). Known-rule escape stays at 84%-86% under zero-hook prose rules, whereas an unsound hard gate led agents to rewrite 4/4 signature-migration tests into indirect calls that caught runtime mutations while evading AST checks. Seven stdlib skills and an outer-loop Merkle-bound gate (SK-02, 04, 07) reach 79.22% sampled blocking precision (30/30 gated hard alerts verified: 24 sampled, 6 exact-threshold; 65.21% volume-weighted across four skills) and 85.34% non-overlapping TPs unmatched by Ruff (LLM-drafted labels, ~10-30/699 two-author spot-checks). In 150 five-arm and 60 pre-specified 2 x 2 compaction-crossed runs (gemini-4-hydrogen-tiered-high), models pass 93.3%-100% of hidden tests whenever constraints remain derivable from disk or summaries (p_Holm = 1.0; +16%-17% net uncached, -8.6% to -15.1% gross KV-inclusive median tokens vs. 3-turn self-review); multi-cycle loss of chat-only constraints remains the untested frontier. 

---
# BambooSR: Super-Resolving Dark Matter Detection with Physics-Aware Implicit Neural Representation 

**Authors**: Xiaoyan Fan, Lin Gu, Youhui Yun, Chencheng Han, Xun Chen, Jiamin Wang, Xu Wang, Shibo Zhang, Yuhan Xie, Shuhong Liu, Ning Zhou, Ziteng Cui  

**Link**: [PDF](https://arxiv.org/pdf/2612.31909)  

**Abstract**: Dark matter direct-detection experiments reconstruct rare particle interactions from faint optical signals. In the PandaX-4T detector, the transverse position of an interaction is encoded in a secondary-scintillation (S2) light pattern that is sparsely and irregularly sampled by 169 top-array photomultiplier tubes, with inactive channels and incomplete coverage further degrading reconstruction near the detector wall. We introduce BambooSR, which formulates this readout as a continuous-field super-resolution problem. Rather than mapping sensor counts directly to a position, BambooSR reconstructs an event-conditioned light field over the readout plane, guided by physics priors on direct propagation and boundary reflection, and integrates it over finite sensor footprints to produce readouts on a denser virtual layout, including responses at non-operational sensors. To enable supervised training and evaluation, we construct the first signal super-resolution benchmark for a large liquid-xenon time-projection chamber, comprising 112,890 paired low- and high-resolution readouts from photon-level simulation, together with 5,583 real PandaX-4T Run 2 wall events for downstream evaluation. BambooSR outperforms implicit neural representation and geometric baselines, with the largest gains near the detector wall and around the inactive sensor. On real PandaX-4T wall events, BambooSR improves calibrated position-reconstruction resolution by 39.6%. We plan to release the code and dataset. 

---
# GLIM: Towards Generalizable Learning Representation for MILP 

**Authors**: Tianxing Yang, Bingzhang Yan, Hua Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.31906)  

**Abstract**: Mixed-Integer Linear Programs (MILPs) underpin a wide range of combinatorial optimization applications, and there has been many works in the field of MILPs based on machine learning. However, existing learning-based approaches often struggle to generalize beyond narrow training distributions or specific tasks. In this paper, we introduce GLIM (Generalizable Learning Representation for MILPs), a general-purpose embedding model designed to unify learning across diverse MILP classes and downstream tasks. GLIM is trained on a large corpus of roughly 78,000 instances spanning 2,000 problem classes. Motivated by the observation that problem type and problem scale are orthogonal factors whose interaction drives empirical difficulty, GLIM learns a joint representation that disentangles type, scale, and solving complexity. Each instance is encoded as a bipartite graph and processed by a hybrid architecture that couples GNN modules with Perceiver-like blocks. We evaluate GLIM on two representative MILP tasks to probe representation quality: (i) MILP Instance Retrieval and (ii) MILP Solver Hyperparameter Prediction. Across in-distribution and distribution-shifted settings, including real-world MIPLIB benchmarks, GLIM outperforms strong baselines in most cases and exhibits robust transfer to new classes and sizes. These results indicate that a single, disentangled embedding can serve as a reusable backbone for MILP tasks, enabling broader generalization than task- or class-specific learned components. 

---
# Keep Me, Change the Scene: A Preservation-Aware LLM Agent for Prompt-Driven Video Editing 

**Authors**: Venkata Muttineni  

**Link**: [PDF](https://arxiv.org/pdf/2612.31894)  

**Abstract**: People increasingly edit video by typing what they want: "put me on a beach", "blur the room behind me", "make my shirt red". Instruction-following editors and the LLM agents built on top of them carry out such requests by sending the whole frame through a generative model, so the parts that should stay the same, usually the person, change as well. We describe a small agent that treats preservation as part of the plan. An open LLM turns the request into a structured plan that names the operation, the region to keep and the new scene, colour or edit. Background edits keep the filmed subject out of the generator and composite it through a colour-first video matte; edits to the subject go to an image editor. After execution the agent measures change in the region its plan says to keep and, if it moved, restores that region through the matte. On 90 free-form requests applied to 10 test clips, with five acceptance criteria fixed in code before the run, all five criteria were met. For the 75 background requests the subject's interior reached 54.2 dB PSNR against the filmed subject, compared with 15.7 dB when an LLM rewrote the request for InstructPix2Pix and 16.2 dB for InstructPix2Pix on the raw request, with lower flicker and slightly higher CLIP agreement with the request. The colour-first matte reduced edge error by 42% relative to a fine-tuned RVM matte inside the same agent, on all 68 correctly routed background requests. For the 15 requests that change the subject, verify-and-repair raised the median PSNR of the untouched background from 22.1 dB to the 60 dB ceiling of our metric, at a cost of 0.012 in CLIP agreement. The Qwen2.5-3B planner routed 91% of requests correctly and Phi-3.5-mini 97%; every Qwen routing error still kept the subject intact. The agent runs on a single T4 GPU with open models. 

---
# Beyond the Fence Line: The Land Use Impact of AI Datacenters 

**Authors**: Yi Ding  

**Link**: [PDF](https://arxiv.org/pdf/2612.31883)  

**Abstract**: Assessments of AI datacenter land use typically focus on campus area inside the property fence, a frequent source of local opposition to new facilities. In practice, however, most of the land supporting a datacenter lies off site, in the power plants and fuel supply chains that serve it. Because electric grids size generation capacity for peak demand, increasing server density reduces campus area without lowering power-plant land requirements. Moreover, raw area alone does not capture ecological damage: a hectare's land use impact depends on local ecosystem sensitivity and when it was converted from its natural state. We present FENCE, a framework for quantifying both on-site and off-site land use impact of datacenters. FENCE allocates grid power-plant land to each datacenter by its contribution to peak demand, weighting each hectare by ecoregion sensitivity and facility age. Across 42 US AI datacenters (9.4 GW total), power plants and fuel supply chains occupy 5.4x more land than campuses and account for a larger share of land use impact at 32 of the 42 sites. Validation shows that FENCE's land use parameters predict the total area of new solar farms within 8%, and that its findings hold under other inputs and impact factors. When siting the next 10 GW, FENCE reduces land use impact by 36% without increasing carbon emissions or water consumption, while minimizing total land area increases by 29%. Under peak-based allocation, each 10% reduction in peak power draw lowers land use impact by 7%, rewarding datacenters that deliver more compute with the same peak capacity. 

---
# Loud Alarms, Missed Bugs: How Expert Personas and Prompt Framing Skew LLM Vulnerability Detection 

**Authors**: Yang Lu, Wujie Xiong, Rabimba Karanjai, David Yu, Ivan Homoliak, Lei Xu, Yunpeng Zhang, Shou-Hsuan Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.31867)  

**Abstract**: Large language model (LLM) code reviewers rely on prompts that specify how to review code and when to raise concerns. Yet evaluations rarely disclose these prompts. Verdict-level scoring also conflates how often a reviewer raises an alert (alert propensity) with whether it identifies the actual defect (defect identification). We measure defect identification using a method validated against blinded human raters. We evaluate LLM reviewers on 540 C/C++ functions using nine authored prompts that vary persona, review procedure, and disposition, and on a 200-function subset using eleven prompts collected from deployed tools and publications. We report three main findings. First, verdict-level scoring can reward alerts that miss the labeled defect. For example, the static analyzer cppcheck flags 69.9% of vulnerable functions but identifies the labeled defect in none. Second, prompts primarily affect alert propensity. Across the nine authored prompts, three 7-8B LLM reviewers flag 31.7-76.1% of vulnerable functions. Among those flagged, they identify the correct CWE family in only 19.3-22.8% of cases (exact CWE, pooled: 7.4%). Adding an expert persona yields no statistically detectable improvement. For one 7B model, the collected prompts shift the share of functions flagged by 43.5 percentage points (3.07x). Third, prompt choice affects review workload and cost. For the same model, changing the prompt alone shifts the alert rate from 3.3 to 10.2 per thousand lines of code. The lowest-cost prompt depends on the relative costs of missed defects and false alarms. Prompt effects persist in larger open-weight models and two commercial models, although their magnitude and mechanisms vary by model. Evaluations should therefore disclose and vary prompts, score defect identification separately, and state their cost assumptions. 

---
# Reading the Plan: Multi-Horizon Future-Action Prediction from Frozen Hidden States in LLM Agents 

**Authors**: Laksh Advani, Suraj Maharjan, Isha Chaturvedi  

**Link**: [PDF](https://arxiv.org/pdf/2612.31866)  

**Abstract**: Tool-using LLM agents operate sequentially: they reason, call a tool, observe its result, and repeat. Each call blocks on execution, leaving the accelerator idle with no cheap signal about what comes next. We show that signal already exists: future tool calls are linearly decodable from a single frozen residual-stream state at roughly three-quarters model depth, a byproduct of the forward pass that commits to the current action. A 1.01M-parameter MLP reading this state predicts the tool call ($k=1,3,5$ steps ahead) at 0.09 ms per decision, requiring neither fine-tuning nor a second model copy. Across three architectures spanning a 3.4x parameter range, $k=1$ accuracy varies by under two points. Against a matched one-hot-only classifier, the hidden state adds 20 to 35 points at $k=1$, widening with horizon, ruling out current-action identity as the source. On a 110-tool benchmark, the probe matches full-corpus Markov counts overall at one step ($k=1$) but nearly doubles their accuracy on hard, low-confidence examples (0.562 versus 0.306) and surpasses them under confidence gating. It also outperforms the model's verbalized predictions by 12--30 points even under the three-shot chain-of-thought, showing that future behavior is encoded in activations but poorly accessible through self-report. On smaller vocabularies, the probe matches or beats QLoRA at a fraction of the cost. A meaningful share of an agent's future behavior is already sitting in its activations, cheaply readable for prefetching, scheduling, and monitoring. 

---
# UAV-RVOS: A Benchmark and Representation-Centric Adaptation for Online Aerial Referring Video Object Segmentation 

**Authors**: Kai Ye, Guangyue Meng, Jianghang Lin, Jiayi Ji, Pingyang Dai, Liujuan Cao  

**Link**: [PDF](https://arxiv.org/pdf/2612.31850)  

**Abstract**: Online Referring Video Object Segmentation (Online RVOS) aims to segment language-specified targets as video frames arrive, using only current and past visual observations. However, existing RVOS benchmarks provide limited coverage of real-world low altitude UAV videos, where small targets, visually similar instances, and changing aerial viewpoints challenge language-guided segmentation. To investigate this setting, we introduce UAV-RVOS, a benchmark comprising 671 real-world UAV videos, 1,899 video-text-mask pairs, and 93,178 uniquely annotated sampled frames with human-written referring expressions. The same domain characteristics that make aerial RVOS challenging also complicate the adaptation of pretrained video segmentation models. In particular, substantial differences from conventional videos, coupled with limited domain-specific supervision, call for an effective and parameter-efficient adaptation strategy. To address this challenge, we propose AeroFuse, a representation-centric adaptation framework built upon frozen SAM3. Specifically, AeroFuse adapts the language-conditioned multi-scale visual representations in SAM3's detection pathway through spatial token-level language interaction and expression-level, scale-specific feature modulation, while retaining the pretrained segmentation and online tracking mechanisms. With approximately 1.25M additional parameters in the full video inference model, AeroFuse achieves the best overall performance among the evaluated methods on UAV-RVOS while maintaining competitive results on established RVOS benchmarks. 

---
# LACONIC: Scaling Up Pathology Visual-Language Pretraining Data with Numerous Images and Limited Captions 

**Authors**: Hanlin Long, Zhao Chen, Caleb Chen Cao, Lei Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.31818)  

**Abstract**: Pathology Vision-Language Models (VLMs) are limited by the scarcity of high-quality image--caption pairs. Similarity-based pseudo-labeling transfers captions to unlabeled images, but visual proximity does not always reflect pathological semantics: visually distinct images can share semantics, while visually similar images can have inconsistent descriptions. We address this mismatch with LACONIC, or Low-frequency grAph-induced CanONIcal CLIP. Frozen visual features define a high-affinity graph for each batch, and the graph's retained low-frequency structure regularizes CLIP training on large unlabeled image collections. Placonic, trained with publicly available 871K captioned and 221M unlabeled images, achieves the best average performance among comparable-size pathology CLIP models over 17 zero-shot evaluation settings from 16 datasets, spanning Field-of-View and Whole Slide Image levels. Using the Placonic encoder, we train a Vision-Language Large Model (VLLM) whose overall accuracy across the tested PathMMU benchmarks matches the reported human specialists' level. 

---
# From Weight-Space Surgery to Contrastive Filtering: Post-Hoc Repair of LoRA Fine-Tuning Drift 

**Authors**: Soheyl Massoudi, Nathan Corecco, Grégory Duthé, Mark Fuge  

**Link**: [PDF](https://arxiv.org/pdf/2612.31817)  

**Abstract**: LoRA fine-tuning rapidly adapts open-weight language models to new domains, but often harms general reasoning, instruction following, and safety alignment. Recent weight-space programming agents perform gradient-free weight updates based on internal activations to correct small synthetic bugs, yet it remained unclear whether they scale to multi-billion-parameter LLMs or yield a reusable algorithm. We evaluate autonomous weight-editing agents on 4B-27B LLMs for programmatic CAD generation under a held-out evaluation protocol. Gradient-free weight editing fails to bootstrap new CAD skills from scratch, but effectively corrects catastrophic fine-tuning drift on 4B, 8B, and 27B models, reducing general-text KL drift by up to 94% while maintaining task accuracy. Auditing these runs shows that independent agent runs converge on the same closed-form operator on the LoRA input factor, which we formalize as Contrastive Covariance Filtering (CCF). Using domain and general activation covariances from a single forward pass, CCF computes a closed-form filter that retains domain behavior while suppressing general drift in minutes on one GPU without retraining. We evaluate CCF across three domains and three seeds each: programmatic CAD on 4B-27B models, MetaMathQA math on Llama-3.2-1B, and Dolly-15k safety on Qwen3.5-4B. Compared to WiSE-FT, CCF achieves up to 17.9x lower KL at higher CAD accuracy and 93% less WikiText-2 forgetting on math. On safety, it restores HEx-PHI alignment from 46.7% to 95.3%, and across benchmarks it outperforms Safe LoRA and training-time subspace baselines. 

---
# GIRO: Robust Reinforcement Learning with Generative Model Induced Uncertainty Set 

**Authors**: Zilong Deng, Alvaro Velasquez, Shaofeng Zou  

**Link**: [PDF](https://arxiv.org/pdf/2612.31814)  

**Abstract**: Offline model-based reinforcement learning uses learned transition dynamics to generate training experience, but policies optimized against an estimated model may exploit its errors and fail under distribution shift. We introduce GIRO, a distributionally robust RL method that defines an uncertainty set of generative transition models through a training-loss budget. Because shared model parameters couple transitions across state-action pairs, the resulting set is generally non-rectangular, making robust policy evaluation challenging. GIRO alternates adversarial model updates with robust policy improvement. For robust policy evaluation, it uses a primal-only update that decreases policy value when the loss constraint is satisfied and reduces constraint violation otherwise. Under stated assumptions, we bound robust evaluation suboptimality and constraint violation and establish a stationarity guarantee for policy improvement. Across nine D4RL task-dataset combinations and eight test perturbations, GIRO attains the highest aggregate worst-case return and lowest aggregate across-perturbation variance among the compared methods. 

---
# Pivot: Pathology Vision Ontology Text Alignment 

**Authors**: Hanlin Long, Zhao Chen, Caleb Chen Cao, Lei Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.31811)  

**Abstract**: Pathology images contain richer ontological structure than captions typically express, creating a semantic gap in pathology vision-language (VL) pretraining. We propose Pivot (Pathology Vision Ontology Text Alignment), which discovers image-relevant pathology ontologies and uses them as auxiliary alignment targets beyond the original image-caption pairs. Pivot uses standardized ontology entries with curated narrations, applies ontology-wise Beta-CDF quantile normalization to similarities from multiple pretrained pathology VL encoders, and performs calibrated cross-encoder aggregation for assignment. During pretraining, it preserves original image-caption pairs while adding retrieved narrations as separate text targets, avoiding caption rewriting or knowledge concatenation. Image-Ontology Contrastive (IOC) learning aligns images with multiple narrations; Visual Ontology Consistency (VOC) regularizes non-self image pairs sharing ontologies. Across matched Quilt-Net and KEP recipes, Pivot improves average weighted F1 by 0.09--0.11 and balanced accuracy by 0.09--0.10 on three zero-shot tasks. Scaled to 2.9M public pairs, Pivot-H records the highest average point estimates among the compared models on nine patch-level zero-shot tasks, with 0.73 weighted F1 and 0.76 balanced accuracy. With 223,169 public pairs, PivotP reaches 0.67 on both metrics, matching or exceeding models trained on over five times more data. 

---
# Do Learned Correctness Evaluators Improve Cross-Generator Code Selection? 

**Authors**: Salma Roshdy Aly, Hussein Assaf, Ziad Kobti  

**Link**: [PDF](https://arxiv.org/pdf/2612.31789)  

**Abstract**: Large language models (LLMs) can generate multiple solutions to the same programming task, leaving users to choose among them. Learned correctness evaluators predict program correctness using source code, execution results, or internal model representations. LLMs can also serve as judges. We investigate whether better correctness prediction leads to better solution selection.
We evaluate six learned evaluators and 27 LLM judge configurations on 6,843 Python programs generated by three LLMs for 2,281 tasks across four benchmarks. In five-fold cross-validation, five evaluators and 11 judge configurations exceed the 66.0% selection accuracy of a rule favoring programs with no recorded crash. Selecting the generator with the highest success rate on other tasks achieves 73.0%. Combining both signals achieves 74.8%, which none of the evaluated methods exceeds. However, when we exclude the strongest generator and compare solutions from two similarly sized LLMs, one judge significantly outperforms the combined rule on an external benchmark.
When used directly, evaluators that better distinguish correct from incorrect programs generally select correct solutions more often. However, adding evaluator scores to a predictor using generator identity, benchmark identity, and recorded execution status improves discrimination in 45 of 47 fixed-test configurations but selection in only 12. On the external benchmark, discrimination improves in 41 of 42 configurations and selection in none. There, the baseline is already within 0.65 percentage points of the best attainable accuracy. No selection improvement from adding evaluator scores remains statistically significant after correction for multiple comparisons.
We recommend comparing evaluators with simple rules on the same candidate pools and reporting how often they select a correct program. 

---
# OMEN: An Order-Modular Approach to Meta-Learned Bayesian Causal Discovery 

**Authors**: Shrenik Zinage, Rosen Ting-Ying Yu, Faez Ahmed  

**Link**: [PDF](https://arxiv.org/pdf/2612.31767)  

**Abstract**: Discovering a unique causal structure from observational data is challenging due to both identifiability limits and the effects of finite data. Consequently, posteriors over directed acyclic graphs (DAGs) are often needed to represent uncertainty. Most existing Bayesian methods approximate this posterior for each new dataset, whereas meta-learning approaches train a network on simulated datasets to generate approximate posterior samples for a new dataset without refitting. Current amortized approaches that guarantee acyclic posterior samples, however, sample a variable ordering using a relaxation with no tractable density and choose edges independently of that ordering, so their samples cannot be assigned exact probabilities. The simulators used for training already draw a variable ordering before the graph, and, given the ordering, the posterior under an order-modular prior and a likelihood that decomposes over nodes factorizes over node placements. We build on this observation with OMEN (order-modular exact-likelihood network), a meta-learned posterior that places one node at a time and selects its parents from among the nodes already placed, assigning every sampled DAG, together with its ordering, an exact log-probability. Since the simulator's ordering comes at no cost, OMEN is trained on the exact joint likelihood of ordering and graph. On a benchmark whose posterior can be computed exactly, the samples of OMEN are the closest to it, with a total variation distance of 0.336 against 0.568 for BCNP and 0.606 for AVICI trained on the same datasets. On nonlinear data with 25 variables, OMEN attains the lowest mean Brier score of eight methods at every sample size, while sampling more than 15 times faster than the methods that approximate the posterior for each new dataset. 

---
# Browser-Based Evaluation Can Overstate Gains in Web App Generation 

**Authors**: Shrey Shah, Justin Wagle  

**Link**: [PDF](https://arxiv.org/pdf/2612.31761)  

**Abstract**: Browser agents can overstate the gains from reinforcement learning for web app generation. We scored 1512 apps from a 0.5B code model before and after six independent training runs. Correcting three executor errors reduced the estimated gain on the same tests from 0.048 to 0.014 on a 0-1 scale (difference 0.034, 95% CI [0.008,0.061]). The reduction was 0.015 ([-0.022,0.056]) on 40 new prompts and 0.016 ([0.0004,0.032]) on 120 additional prompts. The training reward used the same executor. Mean reward rose from 0.140 to 0.266 on 12 held-out prompts. Across 36 tasks requiring JavaScript, the share of apps with a script block fell from 96.8% to 40.0%. An independent executor and deterministic tests found no significant gain. We show how to detect the bias before training by testing evaluators on apps with known defects. After we removed all scripts from 29 working apps, the original executor passed 28 at a threshold of 0.5, the patched executor passed one, and WebGen-Bench passed six. We release the validation apps, evaluation harnesses, and training code. 

---
# Tabular TD Descends the Absolute Bellman Error 

**Authors**: Arsalan Sharifnassab, Richard S. Sutton  

**Link**: [PDF](https://arxiv.org/pdf/2612.31756)  

**Abstract**: Temporal-difference (TD) learning is the standard method for policy evaluation in reinforcement learning, but its expected update is not, in general, the negative gradient of any global objective, even in the tabular setting. This has limited the use of optimization ideas to interpret TD and to streamline its analysis. Classical contraction arguments establish convergence without requiring a strict decrease in a global error measure after each one-state update. In this paper, we show that expected tabular TD descends the stationary-weighted absolute Bellman error. As our main contribution, we prove that an expected update of any single state strictly decreases this measure whenever the updated state's Bellman error is nonzero, for any step size in $(0,1]$. This monotonicity yields convergence under standard cumulative-step-size conditions. We then use the same descent property to derive a finite-sample bound on the expected absolute value error of sampled TD under independent sampling. We also give a local-optimization interpretation of this descent property: each expected tabular TD update can be written as the solution of a trust-region subproblem for a linear model of the absolute Bellman error. Although we focus on the tabular case, this perspective may offer a starting point for new algorithms, including ones that use function approximation. 

---
# NusaStack: An Open Zero-PyTorch Sovereign Indonesian AI Suite and NusaBench 1.0 Zero-Leakage Benchmarks 

**Authors**: Ridlo Abelian  

**Link**: [PDF](https://arxiv.org/pdf/2612.31735)  

**Abstract**: Production Indonesian AI deployments across enterprises, education, law, primary care, GovTech engineering, agriculture, and public services fail systematically under off-the-shelf English-centric model stacks due to short context limits, unredacted national identifiers violating Indonesia's Personal Data Protection Law (UU PDP No. 27/2022), dialect and code-switching collapse, domain hallucination, and edge quantization instability. We present NusaStack v2.4 and NusaBench 1.0, an open-weight, zero-PyTorch 15-model sovereign Indonesian AI suite spanning 12-genre multimodal document OCR (NusaDoc v3.0: 3.01%->95.14% exact record, 99.52% field accuracy across n=432 with standalone Q4_K_M + mmproj GGUF), speech ASR/TTS (NusaVoice, NusaSpeak), UU-PDP privacy guardrails (TamengNusa: 0.9756 ONNX / 0.9967 judge F1), eight Nusantara regional varieties (NusaDialek-4B: 11.25%->70.00% register accuracy, 96.74% strict code-switch JSON), 8K Matryoshka retrieval (NusaRAG: 0.994570 cosine parity at 162.85 MB, 26.4 ms/query), six vertical 8B specialists (NusaEdu-8B 69.72%, NusaHukum-8B 68.61%, NusaMed-8B 75.83% with 100% IGD triage recall, NusaFin-8B 63.06% with 66.67% live SQLite, NusaCode-8B 48.89% v1 exec, NusaAgri-8B 60.56% v1 exact), tool-calling agents (NusaAgent-4B 99.76%, NusaAgent-8B v2), and token-level span auditing (NusaVerif: 0.9824 long-context F1, 0.0000 drop). Using sensitivity-guided DP knapsack GGUF quantization (LAMQ Tier B, 1.95 GB), 4B edge models match BF16 accuracy (99.76% at 87.65 tok/s) without the 54.98-60.77 MB/tok cold flash I/O bottleneck of 35B MoE models. We release NusaBench 1.0 (pip/CLI zero-leakage and SHA-256 parity auditor), all 18 clean-room benchmarks, 31 models, and 19 interactive Spaces openly. 

---
# Rosetta: Natural Language Readout of Vision Specialists 

**Authors**: Zirui Zhang, Chengzhi Mao, Wen-Sheng Chu, Yaojie Liu, Ahmed Abdelkader  

**Link**: [PDF](https://arxiv.org/pdf/2612.31730)  

**Abstract**: Specialist vision models are trained to discover robust patterns and decision rules, often surpassing both human experts and frontier models. How can we extract this knowledge, obtained purely through end-to-end training, to empower agentic workflows and unlock scientific advances? Motivated by this question, we define natural language readout (NLR) as the problem of adapting a frozen vision-language model (VLM) as a faithful cross-modal interface to a frozen vision specialist. We tackle the challenge of neural translation with no ground-truth by treating specialist activations as inscriptions on a Rosetta stone and employing image editing prompts to curate the necessary parallel text. Our proposed Rosetta framework trains an adapter from specialist activations to VLM visual tokens, enabling natural language readout of specialist decisions and relevant image features. Across natural, synthetic, and clinical benchmarks, Rosetta outperforms DeViL on decision readout with gains up to +15 percentage points on iNaturalist, with ablations confirming the efficacy of both the training and data curation strategies. On NIH ChestX-ray14, Rosetta boosts feature-diagnosis accuracy by up to 2.13$\times$ compared to TEXTER. On decision-preserving image pairs, Rosetta outperforms both baselines in 10/12 cases, reducing fabrications by 33% on average. Notably, bridging a compact NIH specialist lets off-the-shelf Qwen2.5-VL-3B surpass domain-pretrained medical VLMs on NIH feature diagnosis (87% vs. 45%) and transfer zero-shot to MIMIC-CXR at 94% decision readout and 4.8% fabrication, without medical reader pretraining. 

---
# Demystifying the Microarchitectural Bottlenecks of Agentic Coding Workloads using Sisyphus: Characterization, Analysis, and Implications for Future CPUs 

**Authors**: Jeferson Morales Mariciano, Tianrui Hu, Giulio Ferraro, Alesio Demiri, Jianming Cheng, Cheng Zhang, Bingyang Liu, Konstantinos Kanellopoulos, Onur Mutlu, Javier Picorel, Rahul Bera  

**Link**: [PDF](https://arxiv.org/pdf/2612.31724)  

**Abstract**: In agentic coding workloads, execution alternates between a large language model (LLM) provider, which serves each LLM call, and a general-purpose CPU, which executes the harness (i.e., the software around the LLM) and its tools. Unlike in conventional LLM serving, the CPU thus lies on the critical path and becomes a bottleneck as LLM serving gets faster: across four real LLM providers, the median CPU share of the end-to-end latency increases from 13.1-26.2% at the slowest provider to 50.3-67.3% at the fastest. Yet, their microarchitectural bottlenecks on high-performance CPUs are underexplored.
Our goal is to identify these bottlenecks and how they differ from those of traditional CPU benchmarks (e.g., SPEC CPU, DCPerf). Profiling them is hard: their execution is nondeterministic, and no existing method separates the CPU work of the harness from that of its tools. We develop Sisyphus, which replays these workloads and measures the CPU work of the harness and the tools separately. We rigorously validate that Sisyphus provides reproducible and repeatable executions across many tasks, LLMs, and harnesses.
Using Sisyphus, we characterize 36 tasks, two harnesses, two LLMs, and two high-performance CPUs (x86 and ARM), yielding 19 key observations and five implications. Unlike in traditional benchmarks, the single-thread frontend, especially branch prediction, is a key bottleneck: these workloads mispredict branches 2.8-4.2x more often than server workloads, whereas neither halving the cores nor SMT changes their median end-to-end latency by more than 0.3%. Future CPUs should thus strengthen the single-thread frontend, starting with branch prediction, and treat the harness as a first-order design target. Sisyphus is open-source: this https URL 

---
# Big Model, Fixed GPUs: Multi-GPU LLM Inference That Fits, Runs Fast, and Stays Accurate 

**Authors**: Luv Verma  

**Link**: [PDF](https://arxiv.org/pdf/2612.31723)  

**Abstract**: A team may need to run a large model on the GPUs it already has. Which settings help the model fit, reduce request time, and preserve answer quality? We study this question for Qwen3.5-122B-A10B on eight NVIDIA A100 40GB GPUs, using prompts of 32K to 256K tokens and the RULER benchmark. We compare six groups of settings, from how work is shared across GPUs to precision and request concurrency. BF16 inference is demonstrated through 256K. At 128K, the initial layer-dispatched runner takes a median of 105.9 s per request; a tensor-parallel vLLM configuration with larger prefill chunks takes 7.23 s, about 15x faster. Increasing the chunk size alone loses no previously correct answer against default vLLM on 1,008 items. Lower precision provides more cache capacity, but its speed and quality effects differ. Int4 reduces request time by 9.5% against default BF16 while losing three correct answers on 360 items and failing the category-quality requirement. The results lead to a practical decision procedure: check memory and request admission, identify the phase that takes the time, and evaluate each change against the workload and accuracy it must support. 

---
# Belief-Aware Decision Transformers for Geosteering: Sequence Modeling under Geological Uncertainty and Offline-to-Online Adaptation 

**Authors**: Hibat Errahmen Djecta, Sergey Alyaev, Kristian Fossum, Reidar B. Bratvold, Dan Sui  

**Link**: [PDF](https://arxiv.org/pdf/2612.31710)  

**Abstract**: Some decisions cannot wait for complete information, and their consequences cannot be undone. Drilling a well through uncertain geology is one such challenge: each steering action fixes part of the path while the surrounding rock layers are still being inferred from noisy measurements. We evaluate Decision Transformers trained on simulated trajectories generated by a reinforcement-learning agent coupled with a particle filter. Each policy drills unseen simulated wells in closed loop. The standard Decision Transformer achieves greater reservoir contact than its demonstrator, and predicting reservoir-boundary distances as an auxiliary task further improves steering. A context-length evaluation shows that using the full drilling history does not necessarily improve outcomes, supporting model selection based on executed trajectories. We compare architectures that predict boundary distances, use them alongside latent features, or restrict steering to those distances alone. The distance-only model produces less accurate physical estimates and does not reliably benefit from correction. Under degraded sensor conditions, particle-filter updates to estimates used alongside latent features improve steering without policy retraining. Using base distance and layer dip, together with training that exposes the action head to corrected estimates, also makes the strict bottleneck responsive to accurate correction. In a simulator analog of a competition well, the policies achieve reservoir-contact outcomes comparable to the top quarter of human participants. The geoscientific insight is that improved reservoir-boundary estimates do not automatically improve reservoir contact: their value depends on the geological representation and how the steering policy uses updated information. Validation across geological settings and field conditions remains necessary. 

---
# Numerical Reproducibility: Run-to-Run Variations in an Exascale Supercomputer 

**Authors**: Subrata Goswami, Anthony-Trung Nguyen  

**Link**: [PDF](https://arxiv.org/pdf/2612.31708)  

**Abstract**: Reproducible training results require reproducible numerical accuracy across nodes and across time. It is useful in that context for the run-to-run variation of accuracy to be known and reasonably constrained. We characterize the empirical distribution of Top-1 accuracy for ResNet-50 trained on ImageNet-1k. Across 340 instances drawn from 7 cluster wide runs, each using 2052 tiles (171 nodes), final top-1 accuracy spans 0.7062 to 0.7307, a spread of 2.45 percentage points, with relative standard deviation of 0.0056. We show that this variation is not a consequence of scale alone: variations also appear at a single rank on a separate A100-based platform, even with all of the framework determinism controls that were available at the time of the experiment enabled. As a positive control, we report a pipeline change that moves image augmentation to the GPU and costs 3.6 to 8.3 percentage points of accuracy, an effect several times larger than the run-to-run spread. We conclude that single-run accuracy measurements are statistically unsound and recommend adopting a variance-aware range when interpreting large-scale training results. This work also provides practical guidance for reasoning about reproducibility concerns in modern AI workloads like LLM, VLM, etc. 

---
# MultiEmoTalk: Disentangling Articulation and Emotion for Multilingual Emotional 3D Talking Head Generation 

**Authors**: Jiwon Lee, Mingyun Jeong, Donghyeon Cho  

**Link**: [PDF](https://arxiv.org/pdf/2612.31699)  

**Abstract**: Speech-driven 3D talking head generation has recently advanced toward multilingual and emotional facial animation. However, jointly modeling language-dependent articulation and emotional facial expression remains challenging. Speech simultaneously contains heterogeneous cues: segmental information governing phonetic articulation and suprasegmental information conveying prosody and emotion. Modeling these heterogeneous speech cues with a unified representation often entangles articulation and emotion, limiting multilingual lip synchronization and emotional expressiveness. To address this challenge, we propose MultiEmoTalk, a multilingual emotional 3D talking head framework that explicitly disentangles articulation and emotion. Our framework comprises an articulation--emotion disentangled animator (AEDA), phoneme-aware articulation supervision (PAS), and emotion-discriminative supervision (EDS), which jointly improve multilingual articulation and emotional expressiveness. To facilitate multilingual emotional talking head research, we further introduce MLED, a multilingual emotional dataset covering 20 languages and 8 emotion categories. Extensive experiments on MLED and the real benchmarks RAVDESS and UTeMo demonstrate that MultiEmoTalk outperforms existing methods in lip synchronization, multilingual articulation, and emotional expressiveness. 

---
# FLaME: Grounding Large Language Models for Embodied Reasoning of Spatial Processes 

**Authors**: Sai Krishna Ghanta, Ramvyas Parasuraman  

**Link**: [PDF](https://arxiv.org/pdf/2612.31692)  

**Abstract**: AI foundation models have significantly improved spatial reasoning over qualitative and quantitative relationships among physical objects, but many applications in robotics and sensing require reasoning about continuous spatial processes, such as temperature, gas, and radio propagation. These processes vary across space, are only partially observed through sparse measurements, and are shaped by physical structure and objects. To address this problem, we propose FLaME, which constructs a hierarchical spatial memory by combining scene context with spatial beliefs. By coupling this memory with large language models (LLMs), FLaME guides embodied decision-making and answers queries about partially observed spatial processes. To reason beyond current observations, FLaME couples this memory with a counterfactual model that predicts how the field changes under structured interventions. We also introduce FLaME-Sim, a simulator that generates diverse scenarios with ground-truth spatial fields and environment-specific Q&A pairs, and provides an embodied robotic interface for active sensing and perception measurements, reconstructing scene and spatial fields. We evaluate FLaME in both simulated and real-world experiments on static indoor WiFi fields across seven reasoning categories. In simulation, FLaME improves the overall reasoning score by 19.9 percentage points over the strongest baseline, demonstrating that grounding language in spatial memory enables embodied agents to sense, reason, and predict the effects of interventions on spatial processes. 

---
# What Formal and Natural-Language Representations of Mathematics Share: A Lean-Verified Analysis through the Lens of the Platonic Representation Hypothesis 

**Authors**: Fatih Kutlu  

**Link**: [PDF](https://arxiv.org/pdf/2612.31683)  

**Abstract**: If two theorems have similar representations in Lean, do their English descriptions also have similar representations? This study examines how far this agreement depends on the names of mathematical constants and on the logical structure of the statements. The analysis uses 8,000 mathlib theorems and five frozen encoders applied to both Lean and English, giving 25 encoder pairs. Linear centered kernel alignment (CKA) measures how closely the two sets of representations agree on which theorems are similar. In the main sample of 4,000 theorems, mean CKA was 0.406 for single observations and 0.636 after a reliability correction based on multiple versions of each theorem (CKA*). Hypotheses, criteria and decision rules were fixed before the main analysis. On 1,713 theorems, three interventions could be compared while the English descriptions were held fixed. Replacing non-logical constants with aliases that Lean verified as definitionally equal to the originals reduced CKA* by 0.367 on average; changing a quantifier reduced it by 0.005 and removing a hypothesis by 0.009. Across encoder pairs, the mean relative decrease under alias substitution was 54.2% (95% bootstrap interval 52.3-56.0%). The two structural changes also had little effect on the similarities among Lean representations alone, and encoders trained on Lean or code data did not change this pattern. For these encoders, high linear alignment between Lean and English does not by itself establish sensitivity to changes in logical structure. 

---
# StaVER: A Probabilistic Formulation for Stable Routing in Mixture-of-Experts 

**Authors**: Dandan Liang, Jianing Zhang, Rui Li, Haibo Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.31670)  

**Abstract**: Mixture-of-Experts (MoE) models scale capacity efficiently by routing each token to a small subset of experts. A key challenge in MoE models is routing instability, which can reduce training efficiency and impair model performance. Through empirical studies and theoretical analysis, we identify the discontinuity of hard Top-$k$ selection as a source of this instability: perturbations can abruptly change the selected expert set, leading to performance degradation. To address this issue, we propose StaVER, a unified Bayesian framework that formulates MoE routing as a probabilistic inference problem. StaVER models expert assignment as a latent variable and performs routing by sampling experts from its distribution. Under this probabilistic formulation, the expected expert-selection frequencies vary continuously with perturbations, smoothing the abrupt changes in expert selection induced by hard Top-$k$ routing. To compute this intractable posterior distribution over expert assignment, we follow variational inference to derive a unified training objective. This ELBO-guided objective unifies language modeling and load balancing, thus eliminating the need for an additional heuristic auxiliary loss. Through extensive experiments on MoE models ranging from 1.8B to 6.6B parameters, we demonstrate that StaVER achieves more stable routing, more balanced expert utilization, and consistent performance gains on both upstream and downstream tasks. Across eight downstream benchmarks, StaVER improves average accuracy up to 2.6 percentage points over the strongest baseline. In the pre-training evaluation, it obtains the lowest PPL, while reducing estimated training FLOPs by approximately 18%. 

---
# Text2EER: Evaluating Structural Recovery and EER Modeling Correctness 

**Authors**: Ali Ansari, Eduard Dragut  

**Link**: [PDF](https://arxiv.org/pdf/2612.31621)  

**Abstract**: Natural-language-to-Enhanced Entity-Relationship (EER) systems must both recover schema-relevant information from text and represent that information correctly using EER constructs. Existing evaluations largely conflate these two sources of error. We introduce Text2EER, a diagnostic benchmark that evaluates them separately through structural recovery and EER modeling correctness. Text2EER includes 917 schemas with controlled wording variants and 54 independently authored instructional texts, and introduces EER Rule Compliance (EER-RC), which measures whether EER properties such as keys, cardinalities, participation constraints, weak entities, and higher-order relationships are represented correctly. Across six LLMs, strong structural recovery does not imply correct EER modeling: on the independently authored texts, schema-element recovery, measured by node F1, exceeds EER-RC by 0.19-0.38 across models. To investigate this gap, we introduce Fact-Extraction -> Verify (FEV), which first makes recovered schema facts explicit and then verifies and refines the resulting EER graph. FEV improves EER-RC for all six models on the independently authored texts, with comparatively small changes in structural recovery. Much of this improvement arises from making recovered facts explicit rather than from subsequent refinement. However, verification remains limited by fact recovery: the EER properties identified from extracted facts match those identified from the gold design for only 42.6% of generated schemas. Together, Text2EER and FEV provide a diagnostic evaluation framework for distinguishing failures in fact recovery from errors in EER modeling. These results suggest that text-to-EER generation may benefit from explicit intermediate representations rather than being treated solely as an end-to-end text-to-schema mapping. 

---
# TDM Rights Reservations and Third-Party Republication in Common Crawl: An Empirical Study 

**Authors**: Tudor Pitulice, Mekselina Doğanç  

**Link**: [PDF](https://arxiv.org/pdf/2612.31607)  

**Abstract**: Large language models are largely pretrained on text from the online web archive: Common Crawl. Under EU copyright law, publishers may reserve their content from text and data mining by machine-readable means, and this http URL is one prominent mechanism recognised in the EU Code of Practice for General-Purpose AI Models. Such a file applies only to the host serving it, and whether reserved content reaches the archive through copies on other websites has not been measured. For Nature, The Guardian and The New York Times, 3,622 pre-2018 articles were searched for in two complete Common Crawl snapshots, crawled in December 2018, before any reservation, and in January 2026, after all three publishers had made one. A three-stage pipeline combined word-sequence screening, embedding-based retrieval and character-level containment; candidate passage pairs above the threshold achieved an estimated precision of 0.95 (95\% CI 0.83--0.99) on a manually labelled sample. Articles later subject to the publishers' reservations were found on third-party websites in both snapshots for all three publishers (2,686 occurrences in 2018, 776 in 2026). Occurrences on the publishers' own domains fell from 603 to none, while third-party occurrences per reference article declined by 53--88\% but did not disappear. These results show a technical limit of host-level signalling and detection in a multi-host archive: the reservation on the original host is not visible on other hosts carrying the same text. Absence from the publisher's own domain is therefore an incomplete measure of an opt-out; the reservation's legal effect on such copies is not determined here. 

---
# QHDM: Quantum Hidden Diffusion Watermarking with Variational Quantum Bottleneck 

**Authors**: Nidhi Soni, Richa Singh, Mayank Vatsa  

**Link**: [PDF](https://arxiv.org/pdf/2612.31606)  

**Abstract**: Watermarking biometric images imposes a constraint ignored by general-purpose methods: embedded information must survive distortion and generative editing without disturbing the identity-critical features on which recognition depends. We present Quantum Hidden Diffusion Watermarking (QHDM), a hybrid quantum-classical diffusion framework that integrates a 14-qubit variational quantum circuit into the latent bottleneck of a diffusion U-Net. QHDM encodes a 64-bit watermark into quantum states and fuses the resulting quantum-conditioned features with latent diffusion representations, distributing watermark information across latent representations rather than pixels. A jointly trained extractor recovers the watermark from distorted and edited images. Across facial and fingerprint benchmarks, QHDM attains 99.1% bit accuracy under clean conditions and 94.9% bit accuracy under a suite of distortions and diffusion-based editing attacks, exceeding classical, deep learning-based, and diffusion-based watermarking baselines in robustness while maintaining comparable perceptual fidelity. Face verification accuracy decreases by less than 1% after watermark embedding, indicating preservation of biometric identity. These results establish quantum-conditioned latent representations as a viable mechanism for robust, imperceptible, and identity-preserving biometric image watermarking. 

---
# Are protein structures predicted by AlphaFold2 physically realistic or artificial? 

**Authors**: Ziqiu Jiang, Olga D Anosova, Vitaliy A Kurlin  

**Link**: [PDF](https://arxiv.org/pdf/2612.31601)  

**Abstract**: The Protein Data Bank (PDB) is the world's largest archive of protein structures derived from experimental data and provides important validation reports for new deposits. The validation of the latest version of AlphaFold2 with the same highly permissive thresholds as in commonly used MolProbity software detected unrealistic geometry in all (more than 241 million) predictions. The issues include deviations of bond lengths and angles from their expected values, and serious atomic clashes with overlaps of van der Waals balls of at least 0.4 Angstroms.
These reality checks bring structural biology back to science and motivate new experimental methods for determining physically realistic structures. We state new open problems with verifiable conditions for protein folding prediction and invite big companies to make meaningful contributions to sustainable research. 

---
# Scaling Embodiments for Robot Manipulation 

**Authors**: Bo Ai, Shresth Grover, Darin Djapri, Etienne Casanova, Marcel Torne, Yixuan Huang, Jiankai Sun, Tom Silver, Anirudha Majumdar, Dhruv Shah, Chelsea Finn  

**Link**: [PDF](https://arxiv.org/pdf/2612.31577)  

**Abstract**: Robot foundation models underpin the vision of controlling any robot to perform any task, but existing robot datasets cover only a sparse set of embodiments, fundamentally limiting the breadth of cross-embodiment transfer. We introduce a training recipe that enables a single policy to control robots that differ in sensing, kinematics, dynamics, actuation, and control interfaces, seen or unseen during training. The core idea is to leverage simulation to generate demonstrations from many embodiment variations at scale, and to encode each embodiment as a token that conditions the policy, so that it learns control signals as an explicit function of the embodiment. Trained on public robot datasets and 1.4 million demonstrations across 86,000 generated embodiments from simulation, our policy, CORES, transfers zero-shot to embodiments absent from its training data, including two TidyBots with xArm and Kinova arms, respectively, and a static YAM. These results establish large-scale embodiment variation and explicit embodiment conditioning as a feasible route to generalist policies that broadly transfer across robot embodiments. 

---
# The Causal Geometry of Intelligence 

**Authors**: Mojtaba Soltanalian  

**Link**: [PDF](https://arxiv.org/pdf/2612.31566)  

**Abstract**: Intelligence is a remarkable physical phenomenon: one part of the universe can acquire a representation of another and use it to anticipate and influence events beyond its immediate experience. We derive fundamental laws governing the nature, capabilities and evolution of intelligence from the causal structure of reality and the physical means available to it. Classical information-theoretic quantities alone are insufficient to characterize intelligence and its fundamental requirements, which depend on the geometry of causal relationships and the consequences they jointly make possible. We determine fundamental limits on the capabilities attainable with given resources and, conversely, on the evidence, memory, computation, time and physical work required to achieve prescribed capabilities. We establish when a single learner can approach the minimum memory and work requirements while attaining the optimal exponent of computational growth. We develop a constructive mechanism for this purpose based on the successive formation of intelligence, each discovery guiding the next. Acquired knowledge can make previously uninformative observations informative, replace repeated discovery by execution and, in certain systems, transform exponential learning requirements into linear ones. These results reveal how intelligence can change the laws governing its own development. In turn, the knowledge that intelligence will need tomorrow can determine how it must learn today. The classical limits of communication and scaling laws of learning, including the conditions under which intelligence can change these laws, emerge as particular consequences of the theory. 

---
# What to Protect, and How: A Unified View of Subspace Protection in Parameter-Efficient Adaptation of Language Models 

**Authors**: Zhiyong Jin  

**Link**: [PDF](https://arxiv.org/pdf/2612.31557)  

**Abstract**: Three research communities fight the same problem with the same tool. Continual-learning methods keep a language model from forgetting earlier tasks by constraining its updates to directions that earlier tasks do not use. Knowledge-preserving fine-tuning methods keep a single fine-tuning run from erasing pretrained knowledge by placing low-rank adapters in directions that pretraining-like data does not use. Safety-preserving methods keep fine-tuning from undoing alignment by steering updates away from directions that refusal behavior depends on. All three estimate a protected subspace from some reference data and then keep parameter-efficient updates out of it. This survey organizes these methods along five design axes: the data that defines what is protected, the space in which protection is expressed (activations, gradients, weights, or adapter parameters), how it is enforced (initialization, architecture, hard or soft projection, post-hoc correction), how the protected subspace evolves over time, and which parameters it covers. The unified view exposes a shared and under-reported cost. Every protected direction reduces plasticity, and because most methods only add directions, the cost grows with the length of the task sequence. We argue that evaluations should report the accuracy at which each task was learned alongside final accuracy and forgetting, separate data-free from data-storing methods, and include long task sequences. A case study with standard baselines on RoBERTa-base and 3, 4 and 15 tasks illustrates each point. We close with open problems: budgets for the protected subspace, the choice of reference data, task-agnostic inference, and guarantees beyond first order. 

---
# DeepGrasp: An All-in-One Deep Learning Reconstruction Framework for Highly Accelerated Time-Resolved 4D Radial MRI 

**Authors**: Haoyang Pei, Jingjia Chen, Sungmin Woo, Alberto Vargas, Yao Wang, Hersh Chandarana, Li Feng  

**Link**: [PDF](https://arxiv.org/pdf/2612.31532)  

**Abstract**: Purpose: To develop DeepGrasp, an all-in-one framework for highly accelerated time-resolved 4D GRASP MRI reconstruction across different applications without application-specific retraining or fine-tuning.
Methods: A self-supervised deep subspace network was jointly trained across MRI applications. For acquisitions with navigators, a temporal basis was estimated directly from navigator data for low-rank subspace reconstruction. For acquisitions without navigators, a separate low-resolution network was jointly trained using a multi-step strategy for temporal basis estimation from low-spatial-resolution radial k-space. A temporal frame-adaptive training strategy was developed for both networks to accommodate different acquisition durations and numbers of temporal frames. The study included 331 3D GRASP datasets from 8 MRI applications, 3 of which were excluded from training to assess generalization.
Results: DeepGrasp reconstructed time-resolved 4D images from 2-3 imaging spokes per frame at temporal resolutions of 0.37-1.5 s per 3D volume. Compared to GRASP-Pro at the same temporal resolution, DeepGrasp achieved higher reader scores for overall image quality (4.31 vs 3.35, P < 0.001) and substantially reduced reconstruction time by ~41-77-fold. The joint model achieved comparable performance to application-specific models and was successfully applied to three applications unseen during training. Temporal frame-adaptive training improved robustness to different acquisition durations, while the proposed multi-step training strategy improved temporal basis estimation in acquisitions without navigators.
Conclusion: DeepGrasp enabled high-quality and efficient time-resolved 4D GRASP MRI reconstruction across different applications using a single trained framework, with the potential to improve GRASP MRI performance in clinical practice. 

---
# Advances in Visual Document Retrieval: Architectures, Benchmarks, and Challenges 

**Authors**: Pranshu Chaurasia, Bhupati Bhupen Singh Mohanta, Rohan Antony Viji, Nilanjan Adhikari, Praveen Kumar Gupta, Prashant Kumar Gupta  

**Link**: [PDF](https://arxiv.org/pdf/2612.31527)  

**Abstract**: Visually rich documents, such as annual reports or scientific papers, encode meaning not only in text, but also in layout, tables, and figures, whose information is not completely extracted with OCR (Optical Character Recognition) inclusive pipelines. Traditional retrieval pipelines that depend on OCR, layout detection, and text chunking are inherently lossy, discarding or distorting exactly the visual evidence that users need. This book chapter discusses the emerging field of Visual Document Retrieval (VDR), which bypasses OCR entirely by embedding document page images directly through vision-language models. We trace the progression from text embeddings through layout-aware models (LayoutLM), contrastive vision-language alignment (CLIP), OCR-free document understanding (Donut), and few-shot multimodal reasoning (Flamingo). We then present a detailed analysis of three architectural approaches that define the current design space. Multi-vector late interaction (ColPali and derivatives) retains per-patch embeddings for fine-grained matching. Dense single-vector embedding (DSE family) compresses each page into a single vector, and unified dual-mode retrieval (jina-embeddings-v4) supports both from a single model. We compare these models on the different benchmarks. We identify persistent challenges, including limited sub-page grounding, multilingual degradation, and a significant gap between visual and textual reranking effectiveness. We conclude by surveying six research frontiers likely to shape the next generation of visual document retrieval. 

---
# Video KV Cache Compression via Coverage-Aware Selection 

**Authors**: Kunwoong Kim, JB Kim, Suhyeok Jang, Woomin Song, Sihyun Yu, Daewon Choi, Jinwoo Shin  

**Link**: [PDF](https://arxiv.org/pdf/2612.31482)  

**Abstract**: Video transformers store the key-value (KV) vectors of past tokens in a cache to accelerate inference, but for growing inputs such as streaming video, this cache requires substantial memory and computation. Nearby video frames often show repeated content, producing similar KVs whose redundancy should be judged by their effect on the attention output. Existing methods typically rely on individual KV scores or feature similarity, which do not quantify this visual redundancy in terms of the attention output. We therefore evaluate this redundancy through substitution, deriving a pairwise substitution cost from an upper bound on the first-order attention output change when one KV replaces another. Treating this cost as a dissimilarity between KVs, we propose CASK (Coverage-Aware Selection of KVs), a new video KV cache compression method that maximizes coverage, i.e., how well the selected KVs can substitute for the evicted ones. As exactly maximizing coverage is NP-hard, CASK combines a factorized cost with an efficient greedy algorithm based on the monotone and submodular structure of the coverage. Experiments show that, compared to baselines under the same KV cache budget, CASK improves the accuracy of the strongest baseline by up to 10.8% on video understanding benchmarks, and it also improves video generation quality. 

---
# A crash dataset of vehicles using L2+ driver assistance: time series and scene semantics 

**Authors**: Yijun Zhang, Hui Zhang, James Haworth, Zhenfeng Ma, Zhen Gu, Yitai Cheng, Kai Tian  

**Link**: [PDF](https://arxiv.org/pdf/2612.31463)  

**Abstract**: The growing use of L2+ driver assistance systems has raised concerns about system performance and driver supervision during crashes. Limited access to vehicle data makes it difficult to reconstruct human-machine interactions before impact. This study presents a structured dataset of 326 real-world assisted-driving crashes collected from dashcam videos shared on social media. To our knowledge, this is the first crash dataset to provide vehicle motion time series and driver assistance status extracted directly from vehicle displays and aligned to first impact. Object detection and optical character recognition (OCR) methods were used to extract speed, driving mode and pedal states frame by frame. Speed readings came directly from the vehicle display without estimation from video footage. A large multimodal model extracted 15 scene semantics fields. The dataset contains 24,269 frame-level records, including automatic emergency braking status for 80 cases. Two researchers independently verified all records. The dataset supports risk modelling, human-machine interaction analysis and crash reconstruction validation. 

---
# Holding the Ground: Context-Grounded, Closed-Loop LLM Orchestration of Endpoint Security Through AI-Free Agents 

**Authors**: Daniel Kwaku Ntiamoah Addai, Samuel Teming Amoako, Kingsley Albert Egyir  

**Link**: [PDF](https://arxiv.org/pdf/2612.31458)  

**Abstract**: Attackers now use large language models (LLMs) to plan intrusions and to generate commands at run time; one model provider reported a campaign in which, by its estimate, the model performed most of the operational work. After landing on an endpoint, an attacker uses what the endpoint offers: vulnerable software, weak configuration, built-in administration tools and logs that are missing or unread. Defenders handle these four surfaces with separate tools and at human speed. We present Holdfast, a design that gives defenders machine-speed planning without giving a model unchecked power over their machines. It applies Switchboard, our architecture for context-grounded, closed-loop LLM orchestration through endpoint agents that contain no AI, to four planes: (a) inventory of every installed application, package and library, matched against open vulnerability data and threat intelligence, with verified fixes; (b) configuration review and hardening; (c) audit, restriction and monitoring of living-off-the-land tools; and (d) log review and logging optimization. Deterministic services, not the model, decide whether a version is vulnerable or a setting weak; the model plans and explains per-platform actions from live per-endpoint context. Every change passes a safety envelope enforced outside the model: human approval is bound to the exact plan and its preconditions, rollouts wait on a pilot ring that covers every platform class, and success means a fresh collection shows the goal holds. Endpoint data is treated as adversarial and never grants authority. We give the threat model, design, algorithm, safety properties with their assumptions, and an evaluation plan. This is a design paper; it reports no empirical results. 

---
# Large Language Model Companion for Real-Time Transmission System Security Management 

**Authors**: Adrien Bolland, Louis Wehenkel, Paul Mangold  

**Link**: [PDF](https://arxiv.org/pdf/2612.31447)  

**Abstract**: Transmission system operators receive a continuous flow of information about the system and must ensure its secure operation. In practice, they have access to many computational tools to address security questions. They must decide what possible issue to investigate and with which tools, early enough to act. We propose a generic architecture for an AI companion that proactively raises security alerts and recommends preventive or corrective actions to the human operator in real time. It is composed of several interacting language-model agents: some follow the incoming information, an orchestrator agent processes it and decides autonomously when an investigation is needed, and specialist agents are each dedicated to one type of analysis. The specialists run computational tools as needed and send their findings to the orchestrator, which decides what alerts and action recommendations to give to the human operator. We build a prototype implementing this architecture and test it on seven scenarios in the Nordic test system, observed through a simulated SCADA stream. These scenarios cover a variety of situations an operator may face. When a security issue arises, the companion recommends actions that would have improved security if they had been applied by the operator. 

---
# Visual Dependence and Answer-Order Bias in Vision-Language Models for Echocardiographic Question Answering 

**Authors**: Zahra Khaliq, Jiancheng Ye  

**Link**: [PDF](https://arxiv.org/pdf/2612.31439)  

**Abstract**: Vision-language models are evaluated on echocardiogram question-answering benchmarks, but accuracy alone does not show whether the images are used. We tested whether echocardiogram frames improve accuracy over question text alone on MIMICEchoQA, and how answer-option order affects results. We evaluated Qwen2.5-VL-7B (Qwen) and LLaVA-OneVision-7B (LLaVA) on 622 question-video pairs from 582 patients under four conditions: text only, one frame, eight frames, and eight frames from a different patient (Qwen only). Each question was run in all answer-option orders (up to 24; 58,016 outputs), and accuracy was averaged across orders with patient-clustered 95% CIs. We added a color Doppler positive control and a blank-frame control (eight gray frames), scored by log-probability in these and two additional models. Eight frames were less accurate than text only: -8.1 percentage points for Qwen (95% CI -11.1 to -5.2) and -9.1 for LLaVA (-11.4 to -6.8). One shared answer-option order could reverse the apparent image effect: for LLaVA on four-option questions, the difference was -11.3 points in the original order and +5.9 in the reversed order, whereas independent per-question random orders gave -3.6 (central 95% range -7.5 to 0.0). The color Doppler control reached 98.0% to 99.5% accuracy with eight frames. Another patient's frames changed Qwen accuracy by +1.0 point (-0.6 to +2.6). Eight gray frames changed accuracy by +0.9 points for Qwen (-0.7 to +2.4) and +4.8 for LLaVA (+2.9 to +6.7), while echocardiogram frames were less accurate than gray frames (-9.0 and -14.4 points); results were mixed in the two additional models. In the two main models, echocardiogram frames gave no accuracy benefit over text alone. Such benchmarks should report a text-only baseline, average over answer-option orders, and include different-patient, blank-frame and positive controls. 

---
# There are only Three Examples in Machine Ethics 

**Authors**: Louise A. Dennis, Marija Slavkovik, Ajay Vishwanath  

**Link**: [PDF](https://arxiv.org/pdf/2612.31435)  

**Abstract**: The sub-field of Computer Science commonly referred to as Machine ethics is concerned with the implementation of ethical behaviour in autonomous systems and AI agents. The current state of the art includes theoretical frameworks and prototype systems that have some moral competence or ability for moral decision making. Evaluating the moral abilities of such systems is typically done through examples. For the field to mature we need, at a minimum, a corpus of widely used examples together with an understanding of the features of ethical reasoning each example illuminates and, ideally, benchmark standards in order to enable the comparison of proposed frameworks and implementations. We extracted example problems from papers in machine ethics. The papers were selected from four survey papers of the field. This revealed that there are only three families of examples consistently used, one of them the trolley problems family which is widely considered controversial. For systematic progress in machine ethics, we argue that a wider and more diverse corpus of common examples is required. We recommend some candidate families of examples that should be contained in such a corpus. 

---
# When Good Classification Is Not Enough: Evaluating Calibration and Predictive Reliability of Frozen Pathology Foundation-Model Features Under Cohort Shift for ILC vs IDC Classification 

**Authors**: Carmel Prosper Sagbo, Iffanice Houndayi, Mahounan Pericles Adjovi, Moise Busogi  

**Link**: [PDF](https://arxiv.org/pdf/2612.31431)  

**Abstract**: Two common breast cancers, invasive lobular carcinoma (ILC) and invasive ductal carcinoma (IDC), can be distinguished from tissue images. But a model that distinguishes them well is not necessarily one whose confidence can be trusted. We examine how these two qualities behave on new patients, and why evaluating one without the other can give an incomplete picture of a model's performance. We trained classifiers on frozen features from two pathology foundation models (UNI2-h and Virchow2) and an ImageNet-pretrained ResNet-18 using TCGA-BRCA (348 patients), then evaluated them without retraining on an independent CPTAC-BRCA cohort (106 patients). Phikon-v2 was excluded because its pretraining data overlap with both cohorts. Both foundation models retained strong discrimination on CPTAC-BRCA (AUROC 0.88-0.92), but their confidence behaved differently: UNI2-h showed substantial calibration degradation, while Virchow2 remained closer to its development-cohort performance. A prior-odds adjustment using the new cohort's class prevalence improved calibration across the evaluated pipelines, while changing how image patches were selected also affected prediction reliability. By examining discrimination, confidence, and image processing together, this work offers an evaluation framework for assessing when pathology AI predictions can be trusted under cohort shift. We also release the evaluation code and a decoder that recovers 56 slides that standard tools could not read. 

---
# WIRE: Enriching Knowledge-Aware Recommenders with an Externally Sourced LLM Channel 

**Authors**: Fatma Nur Dumlupınar Keşir, Mustafa Taha Koçyiğit  

**Link**: [PDF](https://arxiv.org/pdf/2612.31426)  

**Abstract**: An LLM-derived channel is only as informative as the text it was built from. In knowledge-aware recommendation that text is usually drawn from inside the system: the item fields a dataset provides, or the triples of its own knowledge graph. Such a channel adds no fact the system did not already hold, and cannot be built at all where no graph exists.
WIRE (Web-sourced Item Representation Enrichment) assembles it from outside instead. Each catalogue item is resolved against six public Web services across the three catalogues, and a vision-language model describes the item's cover or poster, so that the channel carries content and imagery absent from the knowledge graph. It enters two GNN backbones under one protocol, one knowledge-aware and multi-view contrastive, the other knowledge-graph-free, at a point of entry treated as a variable, and every difference is judged against a noise floor measured per dataset.
Both backbones improve beyond a per-dataset noise floor on the two sparser datasets, and within it on the densest; how much is available at all proves to be governed by interaction density. Imagery carries signal on its own but adds nothing once rich text is present. A cold-start gain, examined list by list, turns out to be a population prior rather than personalisation. 

---
# LMSysDojo: Building Scalable Analytical Agents for Optimizing LLM Serving Systems 

**Authors**: Junyan Cheng, Xingqi Cui, Kaiqiang Xu, Chun-Liang Li, Tomas Pfister, Jinsung Yoon, Rui Meng  

**Link**: [PDF](https://arxiv.org/pdf/2612.31405)  

**Abstract**: Complex real-world computing systems are hard to optimize because their performance emerges from many interacting components and depends on the hardware and workloads they serve. We introduce LMSysDojo, a toolkit that reconstructs sealed, reproducible playgrounds from merged performance pull requests in vLLM and SGLang: agents optimize live GPU deployments, and each patch is scored against the human expert's fix on the same setup. On the held-out LMSysDojo-100 splits, a Claude Code agent using Opus 5 reaches 57-60% of the expert's gain. Since a patch's worth is known only after costly deployment and measurement, we propose gap analysis: an analyzer locates a bottleneck, proposes a mechanism, and predicts its gain before an implementer builds it. Parallel gap analysis samples many analyses but implements and measures only the best-predicted one; structured gap analysis makes each prediction an executable program over profiles, evidence, and assumptions; iterative gap analysis checks and refines predictions before selection. With ten parallel tracks, iterative gap analysis reaches 73-83% of the expert's gain, and with fifty it reaches 103.8% on the held-out post-cutoff split. The playgrounds also support analysis reinforcement learning (RL): training only the analyzer, with the implementer frozen because it barely affects the outcome, raises the share of rollouts that carry a learning signal from 0% for a whole-solver policy to 67%. For the remaining GPU contention and long, uneven rollouts, we build an elastic, asynchronous infrastructure with 4.7x the training throughput of a synchronous loop on the same nodes. The trained Qwen3.5-9B analyzer matches an untrained Qwen3.5-27B. Project website: this https URL. 

---
# Beyond Task Scores: Probing What Wireless Channel Foundation Models Learn 

**Authors**: Berkay Guler, Giovanni Geraci, Hamid Jafarkhani  

**Link**: [PDF](https://arxiv.org/pdf/2612.31404)  

**Abstract**: Wireless channel foundation models (WCFMs) are pretrained once and reused for many tasks, yet little is known about what their representations capture and what they lose. Each WCFM is pretrained on its own data and scored on its own downstream tasks, so these scores cannot be compared across models and cannot show which design and data choices shape what a WCFM learns. We propose ChaSE, a framework that defines 24 physical quantities of the link, the delays, the angles of departure and arrival, and the motion, with ground truth from ray-traced paths. ChaSE probes representations for each quantity with linear and nonlinear probes, and it separates information that is readily available, present but entangled, or lost relative to the raw channel. We apply ChaSE to six published WCFMs pretrained on the same channels and to one WCFM pretrained on data that differ in one property at a time. As sanity checks, ChaSE recovers the expected effects of power normalization and of removing motion or multipath from the pretraining data. Beyond these checks, it reveals effects that task scores hide, such as a loss term that entangles the angle of departure and an asymmetric transfer between scene types, which makes it a systematic tool for WCFM design. We release ChaSE and our channel generator CSIGen as open-source software. 

---
# PallasBench: Can Agents Beat Expert TPU Kernels? 

**Authors**: Cathy Gao, Nina Cai, Shangkun Wang, Yuxuan Chen, George Vanica, Deepak Patil, Andi Gavrilescu, Sethu Sankaran  

**Link**: [PDF](https://arxiv.org/pdf/2612.31396)  

**Abstract**: JAXBENCH established a TPU-native benchmark for autonomous kernel optimization in which agents rewrite XLA-compiled JAX workloads as Pallas kernels. Its headline result was double-edged: conditioned on curated TPU documentation, agents beat XLA on 48 of 50 workloads, yet on the eight workloads with hand-tuned Pallas references they recovered only about 77% of the expert speedup and produced no correct kernel at all for paged and ragged attention. We present PALLASBENCH, which raises the bar from the compiler to the expert. The baseline of every PALLASBENCH task is a production Pallas kernel, and the task is to beat it. PALLASBENCH comprises 23 workloads with 84 input configurations. The eight hand-tuned kernels of JAXBENCH are promoted to baselines, and 15 new operators are drawn from the frontier of TPU inference: the DeepSeek-V4 long-context stack, ragged paged attention v3 and its batched variant, FP4$\times$FP8 grouped matmul for expert-parallel MoE, SparseCore ragged gather, Gated DeltaNet prefill and decode kernels, a vocabulary-chunked fused linear-cross-entropy, and FP8 splash attention. The PALLASBENCH baselines span 42K lines of expert kernel code and exercise the SparseCore, sub-byte packed formats, stateful in-place caches, scalar-prefetched metadata, hand-rolled DMA pipelines, and multi-kernel dispatch. A candidate must be correct on every declared configuration, from single-token decode to 8K-token chunked prefill, before any speedup counts. We describe the construction, interface, characterization, and evaluation protocol of PALLASBENCH, catalogue the headroom that remains in each expert kernel, and release the suite and harness. 

---
# PortBench: Measuring the Gap Between Correctness and Speed in CPU-to-GPU Code Generation 

**Authors**: Mingzhe Du, Anh Tuan Luu, Dong Huang, See-Kiong Ng  

**Link**: [PDF](https://arxiv.org/pdf/2612.31395)  

**Abstract**: Correctness alone does not guarantee an efficient GPU implementation. We introduce PortBench, an efficiency benchmark of 258 CPU-to-GPU porting tasks across 16 categories, with hidden-input checks and paired H100 timing against fixed direct GPU references. We evaluate seven model--agent configurations without target-GPU feedback during generation. The most accurate configuration achieves 96.5% correctness but exceeds the reference by $10\times$ on only 38.4% of tasks; across all configurations, 111 tasks have a correct observed port but no tenfold improvement. Generation time and API-equivalent cost produce different Pareto frontiers, revealing tradeoffs hidden by performance rankings alone. Category-level analysis identifies gaps in simulation, physics, earth science, and data systems, providing concrete workloads for improving GPU~efficiency. 

---
# Is Human Mathematics Learnable Because It Is Compressible? 

**Authors**: Masahito Yamazaki  

**Link**: [PDF](https://arxiv.org/pdf/2612.31380)  

**Abstract**: Human mathematics uses definitions and lemmas to state long formal deductions concisely. We ask whether this compressibility helps neural networks learn mathematics, training about 12,000 networks, mostly small transformers, on synthetic tasks. (1) At fixed entropy, excess loss on flat controls is up to 34 times that on hierarchical corpora for small training sets. (2) In group word problems, growth degree and the number of possible answers predict sample complexity poorly; among nilpotent groups, higher nilpotency class generally requires more data in models with 0.8M to 85M parameters. (3) In UT_4, a model trained to predict the lower-weight coordinates learns the highest-weight coordinate more reliably, even when it predicts that coordinate first; given them as input instead, it needs eight times as many examples at L=8. (4) In a synthetic corpus calibrated on Mathlib's dependency graph, training on intermediate statements lowers the negative log-likelihood of novel compositions by up to 36%; at 25M parameters the gain is less consistent. Stating reusable intermediate results in training data may therefore help models learn mathematics. 

---
# Filesystems for AI Agents: A Survey of Architectural Patterns and Open Design Questions 

**Authors**: Rohan Puri  

**Link**: [PDF](https://arxiv.org/pdf/2612.31379)  

**Abstract**: Agents built on large language models keep their working state in files: plans, notes, intermediate results, and memory that has to outlast a session. In roughly two years this habit has produced a range of storage designs that the storage literature has only begun to record. They include filesystems backed by SQLite and PostgreSQL, stackable kernel filesystems, copy-on-write layers in userspace, namespaces generated on demand from other stores, and managed services that synchronize into a sandbox. We survey seventeen such systems and three research prototypes from a storage-systems point of view. We group them into six families according to what stands between an agent's file operation and stable storage, and compare them on substrate, interface, isolation, consistency, history, and the location of the authoritative copy. Most of the mechanisms are familiar; what has changed is the caller, which is unreliable, runs in short-lived sandboxes in very large numbers, and is itself a model that can be asked to make decisions. We describe six patterns in how the designs respond. Copy-on-write is rebuilt at every layer, control operations move into the namespace, history is kept where a conventional system would roll back (an argument that self-securing storage made in 2000), working copies are local while authority is remote, the writer is denied the right to commit, and reclamation and conflict repair are handed to a model. We then take up eight questions that the designs leave open, on atomicity, crash consistency, provenance, copy-on-write granularity, cache coherence, concurrency, state mobility, and workload characterization. We consider the last the most pressing: the mix of file operations an agent issues has not been published, and several of the other questions wait on it. 

---
# Resonance and instability in divisor-perturbed Collatz maps: cycles, parity statistics and denominator escape 

**Authors**: Russell Beale  

**Link**: [PDF](https://arxiv.org/pdf/2612.31378)  

**Abstract**: We examine two ways of perturbing the divisor in the shortcut Collatz map. For the integer-valued floor map $F_d(n)=\lfloor(3^{b(n)}n+b(n))/d\rfloor$, with $b(n)=n\bmod2$, we prove that every resonance $d=3^{k/\ell}$, $0<k<\ell$, $\gcd(k,\ell)=1$, supports positive integer cycles of least period $\ell$ with arbitrarily large minimum, realising every parity word of that length and weight. Strict inequalities make any finite collection of these cycles persistent under parameter perturbations. As an explicit specialisation of classical relatively prime Collatz mapping theory, for rational $d=p/q$ with even $p$ coprime to $3q$, the joint parity and remainder code gives a bijection modulo $p^t$ and exact uniform parity-word frequencies. If $d>\sqrt3$, almost every integer eventually falls below its starting value in natural density. The distinguishing result is that, with multiplier three and additive constant one fixed, divisors arbitrarily close to two can have as many large cycles as desired while retaining the ordinary finite parity frequencies and density-one descent. A second, unrounded rational deformation preserves arbitrarily long parity prefixes uniformly in integer starts but forces their reduced denominators to grow without bound for sufficiently small perturbations. We also establish rigidity of pointwise parity preservation. The principal arithmetic and resonance existence proofs are kernel-checked in Lean 4; the verification section specifies the scope of the checked results and derived corollaries. Neither deformation establishes or disproves the original conjecture. 

---
# A Graded Delegation Architecture for Agentic Commerce 

**Authors**: Chi-Jen Wu, Yun-Chien Lin, Ying-Hsin Lu, Yi-Hsuan Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.31368)  

**Abstract**: Consumer agentic commerce places an autonomous agent between a person and an irreversible payment. Deployments that differ widely in financial exposure are described with one word, although the difference that matters lies in what the surrounding system will let the model commit. We derive an architecture for graded delegation. A deployment is located by three observable axes: decision authority, execution autonomy, and exception authority. The axes order deployments only partially, so two configurations that delegate more control on different axes remain incomparable; six canonical profiles mark recognizable points in that space. We develop three results over this model. First, a policy layer can be built that binds the human principal as well as the agent: widening is allowed only on a governance channel with a deliberate delay and an out-of-band authenticator, which bounds what an adversary obtains by deceiving the principal for less than that delay. Second, a delegation level can be stated as a conjunction of predicates over an issued token and a decision record, so that an auditor decides a level claim by issuing requests, reading logs, and injecting a deviation, against an operator that runs the code it publishes. Third, exception authority bounds the remedies admissible after an irreversible commitment independently of the bound on ordinary action; no single autonomy parameter orders the two. The design is derived one constraint at a time, each stated with the requirement it satisfies and the quality attribute it degrades. A testbed implementing the design certifies level claims, injects outages and deviations, measures the cost of enforcement, and compares four agent arms under live models. 

---
