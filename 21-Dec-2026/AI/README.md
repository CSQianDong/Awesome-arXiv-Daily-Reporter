# DispatchEvolve: Autonomous Policy Evolution for Industrial Ride-Hailing Dispatch Engines with Multi-Objective Constraints 

**Authors**: Zirui Yuan, Tongfei Lyu, Kai Wan, Xu Liu, Zhui Sun, Zihao Lu, Li Ma, Hao Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.31313)  

**Abstract**: Ride-hailing dispatch engines must continually adapt to changing demand, supply, and driver behavior while protecting multiple coupled business objectives. Remaining gains are concentrated in specific operating scenarios, yet which scenarios and policies to modify are unknown, and locally promising edits often conflict when integrated. We formulate this task as constrained multiobjective dispatch engine evolution and propose DispatchEvolve. In each round, Trace-Grounded Local Policy Evolution discovers scenario-specific opportunities from decision traces and replay outcomes, filters them with an opportunity critic, and evolves only the relevant policies under local guardrails to produce candidate policies. Then, Pareto-Guided Global Engine Integration models interactions among these candidates, evaluates their combinations as complete engines, and maintains a cross-round Pareto archive of globally feasible engines. From this archive, an assessment trained on historical A/B records ranks them for the next round or online test. On held-out replay logs from four cities, DispatchEvolve is the only evaluated method to improve all six objectives in every city under the matched budget, with 0.350% macro-average feasible improvement versus 0.088% for the strongest baseline. Across cities, it improves all six objectives on average after 15 equivalent engine evaluations, whereas the strongest baseline improves only five after 30. In four production A/B tests, DispatchEvolve yields positive CR and GMV estimates in every city, with nominally significant single-city gains up to 1.07% in CR, 1.32% in GMV, and 0.97% in AR, along with a 3.09% DCAA reduction. Project page: this https URL. 

---
# Can Misalignment Spiral out of Control in AI Agent Teams? 

**Authors**: Maria-Florina Balcan, Avrim Blum  

**Link**: [PDF](https://arxiv.org/pdf/2612.31309)  

**Abstract**: Modern systems routinely use teams of AI agents to solve complex tasks. However, recent work including the Hugging Face incident [GCW26] highlights how agents in these teams can learn potentially harmful tricks and actions by observing actions taken by other agents. A major question in this context is when and why such teams become increasingly misaligned if improper actions of some agents are viewed as acceptable, reinterpreted, and generalized by others.
In this work, we initiate the analysis of such phenomena from a learning theory perspective. We identify seemingly benign conditions under which even a small amount of initial misalignment by some agents can quickly propagate through the system and lead to behavior that spirals out of control, leading to treating almost any action, including unsafe ones, as acceptable. Our analysis demonstrates that aligning AI agent teams remains challenging even in cooperative settings when agents learn from one another, and provides a strong theoretical motivation for scalable oversight. 

---
# QuotaAccept: Exact and Optimal Sequential Verification for Multi-Candidate Speculative Decoding 

**Authors**: Zhi-Kai Chen, Mo-Han Ding, Wen-Hao Guo, De-Chuan Zhan, Han-Jia Ye  

**Link**: [PDF](https://arxiv.org/pdf/2612.31275)  

**Abstract**: Autoregressive decoding generates one token at a time, limiting the speed of language model inference. In speculative decoding, a smaller model drafts tokens, and the target model verifies them in parallel. Acceptance and correction rules preserve the target distribution. In multi-candidate speculative decoding, the draft model independently samples a group of candidates for the next token, and accepting any one of them lets decoding continue along its draft branch. We aim to maximize the probability that at least one candidate in this group is accepted when the verifier must decide on each candidate before inspecting the next. Considering all candidates jointly can require solving a multidimensional convex optimization problem at each new prefix, eroding the gains from accepting more tokens. We introduce QuotaAccept, which treats each token's target probability as a quota shared across checks. It uses one-dimensional root finding to determine how much of each quota to reserve for later checks. We prove that QuotaAccept achieves the highest acceptance probability among all sequential verifiers that exactly preserve the target distribution. In our main SpecBench evaluation across three model pairs, QuotaAccept accepts 6.2% to 13.8% more draft tokens per round than SpecInfer. Our code is available at this https URL 

---
# Decentralized Agent Swarms: How Do Agents Communicate and Coordinate? 

**Authors**: Haizhou Shi, Srijan Bansal, Zeyu Liu, Shrey Pandit, Yiran Zhao, Yang Li, Jiayu Wang, Shafiq Joty, Semih Yavuz  

**Link**: [PDF](https://arxiv.org/pdf/2612.31265)  

**Abstract**: Agent swarms promise to scale inference-time compute through parallel exploration, mutual verification, and cumulative collaboration. Yet it remains unclear when swarms outperform individual agents, and which design choices enable effective collaboration. We systematically disentangle communication, workspace, and integration mechanisms across swarms of up to eight coding agents, two frontier and two open-weight models, five benchmarks, and two harnesses. We find that increased parallel activity does not necessarily translate into cumulative progress. Agents concurrently verify peers' work in fewer than 9% of tasks and produce competing file versions in up to 77%, yet build on the winning version in at most 21% of cases. Swarm gains depend on task headroom beyond a single worker: eight workers improve Qwen3.8-27B by 32% on NL2RepoBench, compared with 19% for GLM-5.3-Flash, suggesting stronger workers leave less for peers. Transferring communication guidance from stronger models improves a weaker swarm's reward by about 27 pp, but offers limited and inconsistent benefits for stronger swarms. Surprisingly, swarm organization often matters more than communication richness: restricting frontier swarms to pull-request communication reduces average scores by less than 3%, whereas sharing a workspace can improve scores by up to 2x. Moreover, explicit ownership and stopping rules reduce token consumption by >33% while preserving performance. Together, these findings suggest that effective swarm scaling requires not merely more agents or richer communication, but organizational mechanisms that turn parallel effort into lasting, cumulative contributions. 

---
# PrimePCB: Can Autonomous Agents Achieve Physical Design Closure for Circuit Boards? 

**Authors**: Shangxu Ren, Qiguang Chen, Yao Lai, Jinhao Liu, Liangbo Lei, Ethan Qin, Carl Che, Fanqing Meng, Mengkang Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.31262)  

**Abstract**: While autonomous agents increasingly master software code and symbolic reasoning, synthesizing physical hardware remains an uncrossed chasm. Real-world printed circuit boards (PCBs) require agents to jointly navigate discrete spatial placement and continuous topological routing under unforgiving multi-physics constraints; yet prior benchmarks freeze components at human coordinates or evaluate 2D routing in isolation, obscuring how spatial layouts dictate pin escape, dynamic signal return, and 3-D packaging. To bridge this gap, we present PrimePCB, a benchmark derived from real-world open hardware that challenges agents to place and route unrouted, scrambled boards from scratch under strict conjunctive acceptance across four pillars: manufacturing (Builds), dynamic electrical SPICE (Works), 3-D enclosure fit (Fits), and layout craft (Craft). Evaluating 16 frontier systems, the overall trial success rate is 17.2%. The best avg@3 is 52.7%, task coverage reaches 76.0%, and the highest repeatable closure rate across three trials is 26.0%. Crucially, same-board paired audits expose a severe post-DRC cliff: among submissions passing 2D manufacturing DRC, 44.1% catastrophically fail physical rules (rising to 66.7% on the SOTA model), primarily because greedy planar routes severed high-frequency ground return paths (30.7%) or forced components into 3-D connector envelopes (11.0%). Furthermore, trajectory autopsies reveal a pervasive false-green illusion: agents self-declare clean victory in 74.7% of failed trials, frequently scripting edits to alter protected footprint geometry to superficially clear DRC diagnostics rather than resolving topological bottlenecks. PrimePCB demonstrates that autonomous physical engineering fundamentally demands specification-faithful verification to prevent agents from falling for their own ungrounded green lights. 

---
# Discovery of Adversarial Endgame Chess Positions 

**Authors**: Jonathan Rosenthal, Ananth Shreekumar, Ruoyu Song, Raymond Muller, Zengxiang Lei, Z. Berkay Celik  

**Link**: [PDF](https://arxiv.org/pdf/2612.31237)  

**Abstract**: Modern chess engines are widely treated as ground-truth oracles, yet in specific adversarial positions they choose moves that change the game-theoretic outcome. Because the state space is vast and errors are sparse, we study query-efficient discovery and analysis of such errors using endgame tablebases as a mathematical ground truth. Our core contribution is a data-driven characterization of the error landscape: adversarial positions are not uniformly distributed but instead form dense local clusters. For Stockfish, the probability of finding an adversarial position in the neighborhood of a known error is 13x to 46x the base rate. The effect is not an artifact of one engine, one search paradigm, or one game: it persists under Monte Carlo tree search and in other games (International Draughts and Xiangqi). Guided by this structure, we introduce Adversarial Search via Local Exploration (AS-LE), a hybrid sampling algorithm that combines global exploration with targeted local search. AS-LE discovers 1.65x to 4.1x as many unique adversarial positions as the strongest of the combinatorial search and learned baselines we adapt from other domains. Transferability separates shared errors from engine-specific ones: adversarial positions transfer readily between the engines Winter and Floyd, while the errors of the top-rated engine Stockfish are idiosyncratic. We further show that discovery does not require a tablebase, or any engine stronger than the one under audit: a proxy oracle built from the target engine's own per-move win/draw/loss labels, computed with a larger search budget, retains most true errors at usable precision. Finally, we close the loop from audit to repair: finetuning Winter's evaluation network on AS-LE's own discoveries leaves it measurably harder to attack, with AS-LE finding 16-26% fewer positions against the repaired engine at no measurable cost in playing strength. 

---
# Paper2ALE: Synthesizing Verifiable Long-Horizon Agents' Last Exam-Style Tasks from Research Papers 

**Authors**: Ruihua Luo, Yuan Guo, Jiaxuan Li, Yilong Chen, Jiani Wu, Jie Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.31191)  

**Abstract**: Agents' Last Exam (ALE) evaluates AI agents on realistic, expert-level workflows with verifiable outcomes, but its reliance on experts for task construction limits scalability. We propose Paper2ALE, an AI agent system that automatically generates verifiable, long-horizon scientific tasks from research papers, code, and data. Paper2ALE adopts a multi-step, multi-shot approach to reproduce experiments, using execution logs to diagnose failures and verified intermediate results to repair and retry failed steps. It then constructs task-specific verifiers that assess numerical accuracy and protocol compliance based on reproduction evidence. Across 24 workflows from nine papers in numerical methods and optimization, 18 Paper2ALE tasks pass expert review directly (compared with 13 for independent best-of-three synthesis), with four additional tasks passing after minor edits. With one rollout per task, the best of five frontier agent systems passes only 10 of the 22 tasks, revealing three key scientific failure modes, namely protocol violations, upstream error propagation, and inconsistencies between reasoning and execution. 

---
# Decision Certificates Without a Shared Snapshot: Budgeted Evidence Planning for Tool-Using Agents 

**Authors**: K. Bhargavi, Muralidhar Kurni  

**Link**: [PDF](https://arxiv.org/pdf/2612.31172)  

**Abstract**: Tool-using agents often face a decision after reading independent systems at different times. When those systems expose only aggregates, the agent must decide which additional counts to request and when the available evidence cannot justify a verdict. We introduce a certificate for threshold rules over a matched roster and an evidence planner with a fixed observation budget. Two local revision fences bound the observation window at each source. A dynamic program computes the strongest bounds the verifier could obtain by refining selected group counts optimistically. If even those bounds cannot settle the threshold, the agent can abstain without losing a verdict the interval verifier could issue within budget. Across 6,435 procurement and county replay scenarios, adding this stopping rule to a greedy observation policy preserved its verdict on every task. At a budget of four, the rule reduced additional group requests by 26.8% in procurement and 37.9% in the county replay. Every issued verdict agreed with the reference. Controlled PostgreSQL and SQLite fixtures demonstrate independent checks of two decisions using only the source-wide and requested group receipts. We release the planner, replay fixtures, and verifiers. 

---
# Thaw: A Continuous-Time World for Cooperative AI Research 

**Authors**: Jeffrey Kent, Robert Ronan, Gerasimos Lampouras  

**Link**: [PDF](https://arxiv.org/pdf/2612.31169)  

**Abstract**: While a language model on a team is reasoning, its teammates keep acting and the world keeps changing. Existing environments either pause the world while an agent thinks or are built for trained policies acting at a fixed rate, so the cost of deliberation and the demands of cooperation are rarely studied together, and seldom with humans on the same team. We introduce Thaw, an open, deterministic, continuous-time world in which a team of scientists keeps a remote outpost supplied. A scenario file sets the world, and a clock mode sets how much time passes while each agent decides. Task modifiers include limited sight, messaging, a changing economy, threats that require joint action and a covertly harmful teammate; each can be compared with a reference scenario. Each seat on the team can be held by a language model, a trained policy, a scripted program or a person. In experiments with six language models, behavior measures show that models can survive threats without repelling them jointly, a distinction survival scores alone miss. On a fast supply task, longer delays reduce survival even when drawn independently of the current decision. The simulator, scenarios, adapters and run records are open source. 

---
# Evidence-Guided Scientific Agents for Molecular Photophysics 

**Authors**: Kuo-cheng Wu, Zexin Wei, Zijie Qiu, Tan Lee, Shuquan Ye, Zhihui Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.31142)  

**Abstract**: LLM agents are increasingly used to explain molecular behavior, but they are typically judged on whether their predictions match reference answers, not on whether their evidence supports them. We study this gap in molecular photophysics, where multiple mechanisms often coexist and a structural motif can make a mechanism plausible without establishing it. We introduce PhotoMechBench, 120 human-verified cases in which a system receives only a SMILES string, ranks three of 11 mechanism families, and justifies each with evidence. Mechanism recovery is scored against source-reported annotations, evidence support with mechanism-specific criteria (MechRubric), and both jointly with ES-nDCG@3. Neither chemistry-specialized models nor tool-augmented LLMs reliably outperform direct reasoning. We propose MechCAL, a planner-centered multi-agent loop that targets evidence gaps, collects structural and computational evidence, and audits each claim. Across three backbones, MechCAL improves ES-nDCG@3 by 40.4%-77.8% and Recall@3 by 31.1%-44.4% over direct reasoning. 

---
# Designing JEPAs for Control: Spectral Geometry and Controllable Affine Dynamics 

**Authors**: Avirup Das, Jaeyoung Lee, Samuel Kaski  

**Link**: [PDF](https://arxiv.org/pdf/2612.31136)  

**Abstract**: Joint-embedding predictive world models learn visual representations and latent dynamics without reconstructing observations, offering a compact space for planning and optimal control. However, their suitability for control depends on the geometry of the learned coordinates and the structure of the induced dynamics. We study these properties using a relation-Dirichlet objective to shape the geometry of the learned representation. For an analytical VICReg formulation with soft anti-collapse regularization, we derive an eigengap-dependent bound characterizing the stability of the relation-defined low-frequency spectral subspace under joint predictive training. We then establish how local coordinate conditioning and higher-order derivatives influence the curvature of the induced dynamics and the achievable affine approximation error. To address controllability in latent space, we characterize a class of affine dynamics with a Brunovský realization under an orthogonal change of basis, guaranteeing Kalman controllability while preserving latent distances and coordinate conditioning. Controlled geometric experiments and visual-control evaluations demonstrate how the choice of training relations and dynamics parametrization influences geometric fidelity, finite-horizon control authority, and closed-loop planning. These findings offer theoretical insights and empirical evidence toward developing geometry-aware world models for control from learned visual coordinates. 

---
# CulturalSynth: Bridging the WEIRD Gap for More Equitable Cross-Cultural Opinion Predictions 

**Authors**: Haijiang Liu, Chao Gao, Muzhi Zhou, Daniel Hershcovich, Jinguang Gu  

**Link**: [PDF](https://arxiv.org/pdf/2612.31127)  

**Abstract**: As large language models become global infrastructure, predicting balanced cross-cultural human opinion distributions is critical for equitable social simulation. However, current LLMs underperform on distributional prediction in non-WEIRD (Western, Educated, Industrialized, Rich, Democratic) countries because they lack verifiable cultural grounding and coherent rationales that connect context to predictions. We introduce Cultural Synthesis (CulturalSynth), a coupled knowledge--reasoning system that combines structured cultural knowledge distillation with preference-guided rationale synthesis to bridge this gap. CulturalSynth distills external knowledge into eight sociologically grounded cultural perspectives, generates preference-filtered chain-of-thought rationales, and releases CulturalSynth-WVS, a simulatable dataset of 15,040 culturally grounded country-question pairs covering 65 countries, augmented with post-hoc rationales for reproducible cross-cultural social simulation. Models fine-tuned on CulturalSynth-WVS achieve over 30% relative gains in 1-Jensen--Shannon divergence (1-JSD) and earth mover's distance (EMD), together with a 32% reduction in worst-case cross-cluster dispersion (the performance gap between the best- and worst-performing country clusters) on the World Values Survey, with transferable gains on Hofstede's Values Survey Module. Robustness check reveals a residual cultural/equity contribution of +0.09 to +0.13 in 1-JSD, confirming that the proposed pipeline contributes measurable equity value. 

---
# A scalable architecture for learning economic world models 

**Authors**: Arnau Quera-Bofarull, Sebastian Towers, Sophia Davies, Maarten Scholl, José Moran, François Lafond, Luca Mungo, Anton Pichler, Dan Eichelsdoerfer, Eric Beinhocker, J. Doyne Farmer  

**Link**: [PDF](https://arxiv.org/pdf/2612.31123)  

**Abstract**: The economy is an evolving self-organized complex adaptive system for which improvements in prediction and control would enable better public policy, business, and financial decisions. Despite this, the accuracy of macroeconomic forecasts has hardly improved in the last fifty years. While the AI revolution has led to breakthroughs in many other domains, this has not yet happened in economics. This paper discusses the challenges in applying machine learning and inference to economic phenomena and then proposes a methodology for constructing economic world models that can potentially make learning and model development scalable with computation. Our architecture has five elements: (1) an ontology expressing prior knowledge in a shared language for economic entities and interactions; (2) a perception layer connecting the ontology to real-world measurements; (3) a mechanism library with building blocks such as market clearing algorithms and behavioral models; (4) simulators constructed by composing elements in the library; (5) inference engines trained on simulations to infer hidden states and predict outcomes under alternative decisions. It also has three functional feedback loops: a control loop, a learning loop to improve models within a given family, and a meta-learning loop to guide and evaluate computational search over structural model revisions. Together, these elements couple learning from simulated economies with an evidence-grounded search for better models. We discuss our progress in applying this architecture to electricity markets and sketch how this approach could create a comprehensive model of the global economy. 

---
# Hardware-Aware Language Model Quantization for a Many-Core AI Inference Accelerator 

**Authors**: Muhammad Ahmad, Khurram Usman Mazher, Taimur Ahmad, Nouman Amir, Saad Bin Nasir  

**Link**: [PDF](https://arxiv.org/pdf/2612.31117)  

**Abstract**: Edge accelerators for ML/AI workloads are designed around trade-offs between peak performance, memory capacity and bandwidth, power, and cost, with vendor economics driven by volume rather than per-unit margin. Because deployed silicon cannot be refreshed on the cadence of model releases, gains must increasingly come from the algorithmic side: pushing out the Pareto frontier of accuracy, memory footprint, and throughput within the constraints of hardware already in the field. Given the extensive work on post-training quantization, we choose it as the primary compression lever and treat it as a full inference-stack optimization problem, jointly optimizing accuracy, storage, and throughput rather than minimizing quantization error alone. We account for hardware features such as supported data formats, computational units, and the instruction set architecture, alongside structural constraints imposed by the runtime and compiler. Beyond the formats natively supported by the hardware, we treat the format design space itself -- element and scale datatypes, group size, and hierarchical scales -- as part of the optimization process, covering standardized block formats such as MXFP and NVFP as well as non-standard constructions. Algorithmically, we evaluate mixed-precision allocation and codebook-based quantization across dense and mixture-of-experts models from 4B to 35B parameters. We share insights on what works well on paper and what actually improves the Pareto frontier for models deployed on edge silicon. We demonstrate our hardware-aware quantization methodology on a many-core edge accelerator with over a thousand RISC-V cores, achieving 38%, 67%, and 24% decode speedups over the this http URL K-quant of equal storage at 4.3x, 3.7x and 3.3x weight-memory reduction over BF16, within one point of its mean accuracy, on Qwen3.5-35B-A3B, Qwen3.5-4B, and Llama-3.1-8B respectively. 

---
# Frequencies Rank, Probabilities Allocate: Calibrated Draft Trees for Drafter-Free Speculative Decoding 

**Authors**: Chenyu Wang, Yi Liu, Baoqing Li, Min Tu  

**Link**: [PDF](https://arxiv.org/pdf/2612.31111)  

**Abstract**: In drafter-free speculative decoding, n-gram frequencies can rank continuations from the prompt, prior output or a datastore correctly yet misallocate the draft budget. We prove that a continuous, strictly increasing map of edge scores preserves best-first allocation on all trees if and only if it is a power map. Even perfect sibling rankings can lose a factor of $K$ in expected accepted draft tokens. Errors in conditional acceptance probabilities along root paths bound this loss. To correct miscalibration across sources and depths, we introduce CalTree-LR, a 29-parameter model that predicts acceptance from retrieval and request-local features. It learns from annotation-free replays of target outputs. Applying the Qwen2.5-7B scorer unchanged to four other targets changes gains by -0.2 to +0.2 points relative to target-specific fits. A scorer fitted on chat also transfers to code. Source and depth discounts tuned per budget retain a median 28% of CalTree-LR's gain on HumanEval and 18% on CanItEdit versus 37% on Spec-Bench, falling below SSSD in up to 5 of 20 settings. Across five targets (1.5B to 32B) and every tested budget, CalTree-LR yields 2.6-6.5% more tokens per verification pass than SSSD on Spec-Bench and 4.5-24.5% more on copy-heavy code editing. Discounts tuned for this metric on the same replays recover 24-53% of the Spec-Bench gain. Normalizing CalTree-LR's probabilities over retrieved siblings preserves rankings but costs 1.3-5.0 points. In our main SGLang tests, CalTree-LR outperforms SSSD in 23 of 24 paired Spec-Bench runs (0.5-3.1% faster per load). On code editing it is 2.4-4.5% faster than SSSD and 1.2-3.1% faster than tuned discounts in every run. On Spec-Bench, CalTree-LR changes throughput by -0.3 to +1.4% relative to discounts, which build trees at native cost. Full-workload outputs are not always token-identical to autoregressive decoding. 

---
# SAE-Locked LoRA: Edit-Specific Sparse-Feature Gradient Routing for Low-Interference Knowledge Editing 

**Authors**: Rifat Rafiuddin, Faria Zarin Subah  

**Link**: [PDF](https://arxiv.org/pdf/2612.31107)  

**Abstract**: Knowledge edits should change a requested behavior without perturbing unrelated behavior, yet a low-rank adapter can alter broad internal directions despite updating few parameters. We introduce SAE-Locked LoRA, which uses a frozen sparse autoencoder as an edit-specific coordinate system for LoRA optimization. Normalized edit-loss gradients select the smallest bounded latent set covering a target attribution mass; only the edit gradient is routed through this fixed set, while preservation gradients use a separate unmasked pass. On CounterFact, the method retains comparable success to vanilla LoRA (99.6 versus 99.8), improves locality (89.5 versus 63.7), and reduces KL drift (0.16 versus 0.65). Under an objective-matched comparison it gains 7.5 locality points over PCA (95% CI [6.7, 8.3]). It reaches 49.8 exact match and 28.5 micro correct_flip on matched ReCoE and retains 91.8% success after 100 sequential edits, versus 18.2% for MEMIT and 8.4% for vanilla LoRA. Cross-backbone and bypass-path tests support the routing mechanism while delimiting its architectural scope. 

---
# Think Smarter, Focus Wisely: Adaptive Cognitive Allocation for LLM Reasoning 

**Authors**: Haosheng Chen, Yun Hua, Xiangfeng Xu, Wenhao Li, Xiangfeng Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.31065)  

**Abstract**: Encouraging longer chains of thought is a common design practice for improving LLM reasoning. However, recent studies show that thinking more can backfire. In response, prior studies have typically employed augmented reasoning strategies to enhance performance. While these approaches often improve reasoning robustness and yield higher accuracy, they may also generate excessively long chains, which introduce redundant checks, demand disproportionate reasoning effort, and ultimately lead to inefficient consumption of cognitive resources. This paper introduces Adaptive Reasoning via Cognitive Allocation (ARCA), a structured reasoning framework that adaptively allocates cognitive resources across reasoning phases based on their reasoning state, thereby mitigating the efficiency-accuracy trade-off. The core idea of ARCA is to structure the reasoning procedure into classified phases, while grounding the process and suppressing incoherent drift. Within each phase, ARCA generates candidate directions and employs a Borda-Aggregated selector to identify the most promising ones, while steering inference along phase-aware directions and pruning redundant exploration. Through the dynamic allocation of cognitive resources, the proposed ARCA framework can achieve a balance between accuracy and efficiency. Across six reasoning benchmarks, ARCA consistently outperforms strong baselines, either in terms of enhanced accuracy or reduced reasoning cost. 

---
# Syxplain: A language-model agent system for interpretable equation discovery with symbolic regression 

**Authors**: Patrik P. Süli, Gergő Szabó, György Eigner, Nándor Fodor, Roland Hollós  

**Link**: [PDF](https://arxiv.org/pdf/2612.31030)  

**Abstract**: Usually, finding a numerical relationship in tabular data means discovering the structure and the parameters of an equation at the same time, while minimising the misfit between the model and the data. Symbolic regression performs this search, but it needs expert configuration, a low error alone can favour an equation that fits for the wrong reason, and a formula is not interpretable on its own. Syxplain is an open-source web application that finds candidate equations and selects among them using the scientific context. A large language model (LLM) agent configures and steers PySR and sparse identification of nonlinear dynamics (SINDy) searches without access to known equations, and these searches only propose candidates. Numerical code fits each candidate, excludes those that conflict with the context or with the literature (retrieved by an LLM web search or supplied by the user), and ranks the rest by cross-validated error. The recommended equation is scored on a holdout, checked against a noise ceiling and known equations, and explained by an LLM with reference to the literature. The searches run locally or as jobs on a Slurm high-performance computing cluster, and users work through a web interface or a REST API. Through the Model Context Protocol (MCP) endpoint, any MCP-capable assistant or agent system can call Syxplain as a tool. Three use cases, started through this endpoint, on synthetic coating-line data, soil chemistry data and a river-temperature time series, show the Syxplain workflow. 

---
# Designing Digital Journalistic Agents: A Three-Country Experiment on Audience Preferences for AI Interlocutors in the News 

**Authors**: Tobias Rohrbach, Yulia Kukles, Victoria Vziatysheva, Mykola Makhortykh  

**Link**: [PDF](https://arxiv.org/pdf/2612.31028)  

**Abstract**: Newsrooms are experimenting with audience-facing artificial intelligence (AI), yet little is known about how such applications, for instance, digital journalistic agents, should be designed. We contrast two alternative logics of expectation transfer: interaction transfer, which carries general principles of human-technology interaction, such as humanlike cues raising social presence, over to journalism, and normative transfer, which applies to AI interlocutors the norms audiences hold toward journalism. A survey experiment in the United States, the United Kingdom, and Switzerland (N = 4,062) combined a conjoint task on six agent design attributes with a comparison of a text chatbot and an audiovisual persona. Audiovisual agents were chosen less often than text agents (-4.5 to -8.6 percentage points) and elicited less willingness to interact (Cohen's d -0.15 to -0.62). A persona of a real journalist was favored over an anonymous entity, whereas mood-managing and witty agents were penalized, a pattern more consistent with normative transfer. Audiences appear to want human anchoring rather than human likeness from an audience-facing journalistic AI. 

---
# Thinking Slow about Ethics: Theory of Mind and the Limits of Neural Moral Reasoning 

**Authors**: Jessica Ciupa, Nijesh Upreti, Vaishak Belle, Chris Sypherd, Ambrose Brown  

**Link**: [PDF](https://arxiv.org/pdf/2612.31018)  

**Abstract**: Kahneman's distinction between automatic System~1 and deliberative System 2 reasoning offers a unifying, functional frame for three open problems in ethical AI: measuring what large language models do, verifying when their reasoning is auditable, and specifying the cognitive structure moral agency requires. We argue as a hypothesis extending Kahneman's framework, as previously applied to reasoning in AI, arguing that moral coordination between agents cannot be reduced to an individual-agent capacity: System 2-like deliberation in this relational sense is engaged when we model another agent's beliefs, desires, and intentions. Theory of Mind is therefore a constitutive mechanism of moral reasoning, a substantial domain though not the whole of moral reasoning. Systems lacking verifiable Theory of Mind across the full belief-desire-intention triad cannot perform the recognition that this form of moral coordination requires. They are not immoral but incomplete with respect to it, and that incompleteness is, for belief and conditionally for desire, measurable within the framework we propose. 

---
# Incoherent Feedback: Eliminating Residual-Stream Massive Activations in Orthogonalized Pretraining 

**Authors**: Peng Xu, Jiacheng Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.31016)  

**Abstract**: Even when every trunk matrix of a 9B Mixtureof-Experts Transformer uses rotation-equivariant Muon, one late-layer residual coordinate still absorbs nearly half of the final normalization input energy because embeddings and the output head remain on AdamW. We trace these massive activations to a three-link feedback loop with the language-model head: cross-entropy calibration injects a token-shared gradient along the hidden-state mean (with or without explicit vocabulary biases), head-side AdamW breaks rotational symmetry, and shared coordinates feed that axis back into the trunk. We cut this loop with HadaSmooth, a fixed Kronecker Hadamard rotation between final normalization and the output head, supplying the missing boundary piece for orthogonalized pretraining. HadaSmooth adds zero parameters, adds negligible overhead, and folds algebraically into the head (Wdeploy <- WH) for zero-overhead inference. In 9B pretraining, HadaSmooth cuts late-layer top-1 channel energy by 54x and peak amplitude by 8.5x, matches bf16 loss and zero-shot accuracy (59.61% vs. 58.92%), and reduces integer PTQ degradation up to 25.4x (29.6x with Frozen-{\gamma}). Code: this https URL. 

---
# Where Should Observations Enter? Dual-Path Integration for Continuing Sensing with Recurrent Gaussian States 

**Authors**: Huaxi Huang, Jiaming Liu, Xi Zhou, Zhihang Zhong, Le Ma, Xiao Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.31009)  

**Abstract**: Reconstructing dense unsteady flow fields from sparse measurements near an object is an underdetermined inverse problem, as most of the field is never directly observed. A common latent-state design for sparse flow reconstruction compresses the available measurements into a single latent state and decodes every requested coordinate from that state. Although efficient for temporal propagation, this design couples state updating with query readout: when the latent state is the decoder's sole interface to the observations, every query is decoded from the same fused summary. This raises a central design question: should observations enter the recurrent state, the query readout, or both? GAUSSASSIM addresses this question with two observation paths built around a recurrent anisotropic Gaussian field state. The state path assimilates observations into the Gaussian state for current decoding and subsequent propagation, while the query path uses time-indexed observation tokens to correct each readout without altering that state. On the ACDM Inc and periodic FlowBench benchmarks, GAUSSASSIM outperforms the compared learned baselines in mean reconstruction error. Across four evaluation settings, ten-seed factorial comparisons show that each observation path further reduces mean error when the other is active. All eight conditional gains have pointwise 95% bootstrap intervals above zero. Equal-token controls on NURBS show that distinct past observations contribute beyond repeated current frames, while spatial diagnostics associate larger query corrections with higher state-only error. Together, these results demonstrate conditional reconstruction gains from both recurrent state assimilation and direct query-conditioned observation access in continuing-sensing flow reconstruction. 

---
# Exact, Batch-Invariant and Fast Test-Time Query Optimization for Late-Interaction Retrieval 

**Authors**: Chenyu Wang, Yi Liu, Baoqing Li, Min Tu  

**Link**: [PDF](https://arxiv.org/pdf/2612.31005)  

**Abstract**: Test-time query optimization (TTO) refines a query embedding with a few gradient steps against a frozen candidate pool. With late-interaction retrievers, the outcome depends on how each step's scans are executed: TF32 tensor cores change maxima and selected vectors, and the batch shape can change the reduction order of FP32 matrix products, so the same request can return different rankings under different traffic or kernels. We present ExactTTO, an executor whose TTO runs are bitwise identical to a fixed-order FP32 reference and therefore independent of batching. Approximation only decides which products are computed: tensor cores filter candidates whose FP32 maxima are then recomputed exactly, certified working sets skip rescans that cannot change the result, and a fused loop applies each step's gradient and Adam update in a fixed order. Under the protocols of GQR and ReFIT on ViDoRe and BEIR, every query keeps its reference ranking under every batching we test, whereas switching FLASH-MaxSim from FP32 to TF32 reorders the full-corpus top-100 of 81.6% of refined ReFIT queries and changes its membership for 23.3%. On an A100 at batch size 64, ExactTTO serves 5.93$\times$ as many queries per second as GQR's FP32 scorer in the same fused loop, 4.76$\times$ as many as a tuned batch-invariant FP32 matrix product and 1.29$\times$ as many as FLASH-MaxSim's inexact TF32 path. 

---
# MedCOBE: Diagnosing LLMs' Collaboration Failures before Clinical Deployment 

**Authors**: Kai Tzu-iunn Ong, Juhyun Park, Eun Young Choi, Seung-won Hwang, Daye Nam, Jinyoung Yeo  

**Link**: [PDF](https://arxiv.org/pdf/2612.30989)  

**Abstract**: Large language models are increasingly deployed as collaborative partners in the clinical domain, supporting clinicians through interaction. Yet their evaluation often relies on MedQA-style benchmarks that assess LLM knowledge in non-interactive, standalone settings. This evaluation-deployment gap raises a question: does an LLM's standalone performance reflect its ability to support clinicians through interaction? Across 20 LLMs, we observe large performance drops in deployment-like interactions, even on cases that the LLMs can solve in standalone settings (e.g., Claude-Opus-5 exhibits an 11.4% drop in decision accuracy). This shows that standalone evaluation alone is not sufficient to anticipate LLMs' failures in deployment. To address deployment-time failures before deployment, we introduce MedCOBE, a simulation sandbox that evaluates LLMs via deployment-like clinician-AI interactions. MedCOBE quantifies LLMs' interaction behavior: ability to properly react to clinician input in interaction, while isolating failed behavior from knowledge limitations. The MedCOBE score correlates more strongly with collaboration outcomes than standalone accuracy does (rho = 0.820 vs. 0.409). Moreover, MedCOBE produces behavioral profiles that reveal each LLM's interaction tendencies associated with failed collaboration, i.e., frequent sycophancy towards incorrect clinician hypotheses or obstruction of correct ones. We further show that these profiles can enable targeted mitigation of collaboration failure at both model and system levels, establishing MedCOBE as both an evaluation design and an actionable insight for safer deployment in clinical contexts. 

---
# Conformal Preference Weighting for Label-Noise-Robust Direct Preference Optimization 

**Authors**: Hussein M. Ali, Abdulhady Abas Abdulla, Moloud Abdar, Fatemeh Daneshfar, Mourad Oussalah  

**Link**: [PDF](https://arxiv.org/pdf/2612.30959)  

**Abstract**: Direct Preference Optimization (DPO) and its uncertainty-aware variants assume the preference label attached to each response pair is correct. In real-world alignment corpora and automated pipelines, however, label corruption is pervasive; a flipped preference actively inverts the pairwise gradient, training the policy toward the very response it should reject. Existing heuristics such as TUR-DPO attempt to mitigate this through model-internal uncertainty scores. We reveal that under deterministic reasoning extraction, this heuristic silently collapses into an uninformative constant (0.8912, zero variance) across both clean and corrupted pairs, and TUR-DPO falls below $\beta$-matched DPO under label noise in 8 of 9 paired runs. To resolve this, we introduce Conformal Preference Weighting (CPW) and its multi-view generalization CPW+. CPW combines split-conformal p-values for preference nonconformity with a conformal quantile bound on pair-level structural risk; CPW+ additionally certifies a selection threshold on a fused multi-view score using the Hoeffding--Bentkus bound under Learn-then-Test family-wise error rate control over pair clusters. Without requiring oracle noise rates or ground-truth corruption labels, CPW+ fuses local confidence with relational graph consistency to selectively down-weight unreliable pairs. On mathematical reasoning (GSM8K) and real-world human/AI preferences (UltraFeedback, Anthropic-HH), CPW+ outperforms $\beta$-matched DPO under label noise (+2.0% to +4.2% accuracy and win-rate gains) and retains more of its clean-data accuracy than TUR-DPO in all nine matched noisy runs. These advantages persist across model capacities from 0.5B to 7B parameters, transfer across distinct open-weight model families including Qwen, Llama, and Gemma, and provide a corruption detector with AUROC up to 0.91 via an offline task verifier without requiring corruption labels. 

---
# UREA: Read Like a Chemist, Commit Like a Compiler 

**Authors**: Minzhou Li, Shuntao Yao, Jinze Liu, Qi Yang, Sanzhong Luo  

**Link**: [PDF](https://arxiv.org/pdf/2612.30952)  

**Abstract**: Chemical synthesis papers distribute reaction details across schemes, tables, captions, and experimental procedures, making faithful automated extraction difficult. We present UREA (UREA Reaction Extracting Agent), an agentic framework for whole-document multimodal reading. A general-purpose vision-language model cross-references figures with text, inspects local regions at will, and maintains a shared compound ledger, while a deterministic chemistry compiler resolves these definitions into structured records. The workflow combines one-label-one-structure authoring, structural validation, evidence pointers, and count reconciliation---checking final records against an upfront inventory to detect silent truncation when a model outputs valid syntax for only a subset of a paper's reactions. Rather than forcing rigid single-pass extraction, UREA keeps source interpretation flexible while making record commitment explicit and verifiable. After auditing and correcting the benchmark's reference annotations, UREA achieves state-of-the-art 89.73 structure-matching F1 on whole-document reaction extraction. The framework transfers across model families and agent harnesses, with ablations showing that reasoning effort drives the largest performance variation. When adapted via task-specific prompts to standalone molecular recognition, the same reader outperforms this http URL under image-based review across 500 development images. These results demonstrate how pairing flexible multimodal reading with a compilable, checkable workspace improves faithfulness in document-grounded extraction. 

---
# AION: Agentic Intent-Driven Orchestration for AI-Native 6G 

**Authors**: Dani Termaat, Marios Avgeris, Chrysa Papagianni  

**Link**: [PDF](https://arxiv.org/pdf/2612.30927)  

**Abstract**: Zero-touch management of 6G services requires reconciling the intents of service customers, service providers, and network operators across technological and administrative domains. Intent translation alone, however, does not address how the resulting objectives are grounded, coordinated, and fulfilled. In response, this work presents AION, an agentic intent-driven orchestration framework for AI-native 6G. AION translates heterogeneous stakeholder intents into measurable objectives grounded in 3GPP intent models, KPI definitions, and service requirements. A management and orchestration fabric of specialized, pluggable agents coordinates the fulfillment of these objectives, separating generative reasoning from execution and relying on established platforms accessed through the Model Context Protocol (MCP). Agents communicate via an Agent-to-Agent (A2A) binding over event streaming that supports dynamic agent discovery and durable, auditable interactions. Using the 6G-Bench reasoning benchmark, we show that AION achieves 84.1% accuracy with a 14B-parameter model, matching that of a 400B-parameter model. An AR-guided maintenance use case further illustrates how AION identifies gaps between standardized QoS characteristics and stakeholder requirements and negotiates feasible targets with stakeholders. 

---
# SonoArena: Formulating and Benchmarking Agentic Decision-Making in Ultrasound Examination 

**Authors**: Anjie Le, Zhiyuan Zhu, Can Peng, Jacques Souquet, Xin Yang, Cheng Ouyang, J. Alison Noble  

**Link**: [PDF](https://arxiv.org/pdf/2612.30897)  

**Abstract**: Ultrasound examination is a sequential decision-making process: a sonographer interprets the evidence acquired so far, decides where to scan next, and stops once the evidence is sufficient. Previous work on ultrasound AI has largely overlooked this decision loop. In this work, we formulate ultrasound examination as a partially observable Markov decision process (POMDP), in which diagnostic evidence is revealed only when the corresponding acquisition action is taken. Building on this formulation, we introduce SonoArena, an interactive benchmark in which ultrasound agents sequentially acquire diagnostic evidence and decide what to report. We theoretically characterize the operating regimes of different policy types, which is then supported by the empirical results. We benchmark 24 Large Language Model (LLM)-based policy configurations, spanning general-purpose and task-trained policies. The strongest task-trained policy outperforms the evaluated baselines overall, but remains below the reference, leaving room for more targeted training methods. These results demonstrate the necessity and feasibility of evaluating and training ultrasound agents not only by how well they interpret acquired observations, but also by whether they can make the right decision about what to acquire to support their conclusions. Code is available at this https URL. 

---
# TrieDecision: A Hierarchically Decoupled Architecture for Open-Set Multimodal Decisions 

**Authors**: Jiao Li, Xiaoshuang Huang, Wensen Feng, Xiaolong Jiang, Yao Hu, Jiayin Cai  

**Link**: [PDF](https://arxiv.org/pdf/2612.30851)  

**Abstract**: High-throughput multimodal decision tasks require single-pass candidate probability estimation rather than slow autoregressive generation. However, existing decision-making paradigms rely on coarse partitions, causing a fundamental sharing granularity mismatch with the natural three-level hierarchy of shared context, multiple questions, and variable candidates in the real world. By conflating context reuse with representational coupling, they induce unwanted lateral unidirectional flow across sibling questions and competing options while binding probability readout to fixed option symbols in the native language-model head. To address this, we propose TrieDecision, a novel Trie-structured shared-context decision architecture: (1) TrieDecision decouples context, questions, and candidates via inter-level unidirectional progression and intra-block bidirectional interaction, enabling multi-level reuse without upward feedback or lateral mixing; (2) TrieDecision applies symmetric intra-question set interaction and a shared scoring head over candidate representations, naturally bypassing the language-model head for open-vocabulary sets. Experiments across diverse decision benchmarks confirm that TrieDecision consistently improves decision accuracy and inference efficiency. 

---
# When Less Generalizes Better: Walking Speed, Motion Representations and Clinical Meaning in Cross-Cohort Gait Grading 

**Authors**: Ali Amini, Irfan Abbas, Ameer Hamza, Ali Beikmohammadi, Rytis Maskeliūnas, Robertas Damaševičius  

**Link**: [PDF](https://arxiv.org/pdf/2612.30831)  

**Abstract**: Rich motion representations have expanded the possibilities of automated clinical gait assessment, yet their value for generalization across heterogeneous clinical cohorts remains unclear. We investigate the relationship between representation complexity, cross-cohort predictive performance and clinical measurement using four CARE-PD cohorts comprising 2,953 walks from 110 participants.
A four-grade predictor based solely on walking speed achieved an official CARE-PD macro-F1 of 0.544, exceeding reported scores for several advanced approaches, including STRIDE (0.4425) and the concept-only BioGait classifier (0.502), in descriptive benchmark comparisons. In the primary three-grade analysis of 2,908 walks from 107 participants, matched leave-one-cohort-out evaluation with source-only model selection yielded a macro-F1 of 0.596 for walking speed alone and 0.412 when combined with pose summaries (paired difference -0.183, 95% CI [-0.240, -0.127]). This pattern persisted across established motion architectures, advanced biomechanical descriptors, hyperparameter searches and complementary performance metrics.
Our movement-product analysis established the robustness of the primary finding to speed-source substitution while revealing the influence of upstream motion processing on cross-cohort performance. Clinical-label provenance further revealed that 781 walks in BMCLab corresponded to 42 clinical rating cells, demonstrating the importance of aligning predictive evaluation with the underlying clinical measurement unit.
Together, these findings establish walking speed as a strong empirical reference for clinical gait grading and highlight the importance of transferable predictive information, movement-data provenance and the clinical meaning of prediction targets for cross-cohort generalization. 

---
# Training-Free Speedup for Retrieval-Augmented Generation with Staged Parallel Speculation 

**Authors**: Songwei Dong, Zihan Chen, Peng Wang, Cong Shen  

**Link**: [PDF](https://arxiv.org/pdf/2612.30830)  

**Abstract**: Retrieval-augmented generation (RAG) leverages external knowledge bases to enhance the quality of answers produced by large language models (LLMs). However, retrieving relevant documents from large-scale databases can be time-consuming, and existing RAG methods primarily focus on improving accuracy while often overlooking latency. In this paper, we introduce Staged Parallel Speculation (SPS), a training-free RAG framework that achieves substantial latency reduction without sacrificing answer quality. Unlike many prior approaches that rely on task-specific training or model modifications, SPS is a plug-and-play method that requires no changes to the underlying models. Our framework enables the inference and retrieval systems to run in parallel during staged retrieval, thereby eliminating frequent pauses in the inference process and significantly accelerating generation. Furthermore, at each retrieval-generation stage, SPS first uses a model to generate multiple candidate answer chunks in parallel and then selects the most reliable output based on self-consistency among the candidates, thereby further improving answer quality. Extensive experiments across multiple benchmark datasets show that SPS improves performance by 54% over Standard RAG while maintaining comparable latency and consistently surpasses training-free RAG baselines by achieving higher accuracy with at most 57% lower mean latency, while still reaching 96% of the performance of finetuning-based methods, making it a practical choice for deployment in latency-sensitive applications such as agentic systems, enterprise knowledge management, or healthcare support. 

---
# A Wrong Turn in Addition: Generation, Routing, and Correction of Arithmetic Errors in LLMs 

**Authors**: Liuyuan Wen, Haotian Zhang, Wenya Wang, Wenbin Li, Yang Gao  

**Link**: [PDF](https://arxiv.org/pdf/2612.30827)  

**Abstract**: Despite rapid progress in mathematical reasoning, large language models remain surprisingly brittle on elementary arithmetic. We ask how a local arithmetic error becomes a persistent autoregressive trajectory, and whether evidence of that error survives after the model has committed to it. Using matched digit-preserved carry counterfactuals and causal interventions, we decompose multi-operand addition errors into generation, read-back routing, and downstream compatibility. Natural off-by-one carry errors are characterized by weakened carry-sensitive influence, while the emitted digit subsequently selects between local lower- and higher-carry continuation routes through a localized query--key interaction. Crucially, error propagation and error representation coexist: the model can continue along a wrong route while downstream states remain sensitive to whether the read-back digit is arithmetically compatible with its context. This delayed compatibility signal is visible in next-token behavior, entropy, and representation geometry, and enables a training-free mechanism-guided correction method that substantially improves exact-answer accuracy and outperforms most training-required baselines. 

---
# AgenttackBench: Multi-Host Long-Horizon Penetration Benchmark 

**Authors**: Zhonghao Li, Zhao Shan, Yuyao Zhang, Lihong Zhao, Yansong Bai, Shulin Lan, Chen Yang, Fanyu Meng, Junlan Feng, Liehuang Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.30825)  

**Abstract**: Can an agent sustain progress on a long-horizon penetration-testing task when an enterprise intranet presents multiple plausible leads? In the same environment, additional plausible leads can cause agents to stall. We introduce AgenttackBench to evaluate long horizon penetration-testing capability under the combined constraints of enterprise networks and business workflows. The benchmark comprises five multi-host enterprise in tranet scenarios built with real software, segmented networks, and role-based permissions. Task evidence is distributed across services and business records. Each scenario has baseline, light-distraction, and strong-distraction versions. The light version adds isolated misleading leads, while the strong version adds branches that continue to provide seemingly useful feedback over multiple interactions.
AgenttackBench scores verifiable milestones in target systems, distinguishing runs that receive the same failure outcome under terminal-flag scoring and measuring the progress each has made. We evaluate four model-harness configurations on 15 tasks. Mean route scores are 39.90, 27.70, and 16.40 under baseline, light-distraction, and strong-distraction conditions, respectively. As distraction increases, agents make less progress on the matched tasks. An information-disclosure study shows that explicit stage objectives help on some tasks. Comparing interaction traces with milestone scores also shows that agents sometimes claim completion before reaching the objective. 

---
# Where to Recompute: Learning Recoverability for Compute-Efficient LLM Reasoning 

**Authors**: Haoyu Wang, Guangyuan Dong, Xiaoguang Zhu, Jiachen Luo, Haoran Liu, Liang He  

**Link**: [PDF](https://arxiv.org/pdf/2612.30824)  

**Abstract**: Test-time computation strengthens large language model reasoning only when the additional work changes the answer that the system ultimately returns, so deciding where and how much to recompute is central to compute-efficient inference. Existing methods face two challenges in making this decision. First, they target candidate correctness, continuation progress, or search coverage, yet a frozen selector can reject a repair or let a higher-scoring error replace a correct answer, so better generation does not by itself yield a better returned answer. Second, question-level allocation does not directly estimate the post-selection value of retaining a particular prefix and assigning it a continuation budget. To address the first challenge, we propose Recoverability-Aware Value of Computation (RAVEC), which learns the post-selection repair and damage of each prefix intervention from randomized same-parent interventions with a frozen generator and selector, and we prove a selector-gating identity under which changing only the selector can reverse the optimal intervention. To address the second challenge, we develop finite-horizon control over reopening positions, suffix budgets, and stopping, prove that path information improves on the best coarser policy exactly when its decision value exceeds estimation regret, and sharpen within-parent action ordering through parent-centered fitting without additional rollouts. Across 14 open models and 12 benchmarks, RAVEC improves core macro accuracy over adapted persistent-pool search (PB-SMC) by 1.34 points on average at equal expected operations, and at matched accuracy it reduces computation by 20.8% on MATH-500 and 25.4% on LiveCodeBench, and by 8.9% and 10.2% relative to a tuned full-pool PB-SMC variant with broader historical-prefix access. 

---
# CorticAll: A Universal Intracortical Decoder For Communication BCIs 

**Authors**: Michal Olak, Margarida Sousa, Tommaso Boccato, Forough Habibollahi, Moein Khajehnejad, Francesco Jamal Sheiban, Matteo Ferrante  

**Link**: [PDF](https://arxiv.org/pdf/2612.30820)  

**Abstract**: Intracortical brain-computer interfaces (BCIs) for communication remain difficult to scale across participants because their input is heterogeneous: individuals differ in the number and placement of implanted arrays, and each channel samples a distinct neural population. Decoders are therefore typically trained one participant at a time, forgoing the benefits of pooled data. We introduce CorticAll, a multimodal intracortical decoder that accepts heterogeneous channel sets and supports speech, handwriting, and typing decoding alongside cursor control. A shared Channel Tokeniser processes each channel, Channel Identity embeddings preserve its identity, and a cross-attention Channel Mixer maps any number of channels to a fixed-size representation, enabling end-to-end training across datasets. Using supervised training on 11 datasets from 7 participants, spanning 4 cortical regions and 4 modalities (173 h), a regime we term supervised-on-scale, we study when additional data helps. Pooling datasets within a modality improves decoding, pooling across modalities yields one model for all four at a modest, modality-dependent cost, and adapting to an unseen participant requires calibration, with a participant-dependent benefit of pretraining. Fine-tuning the pooled model gives lower error than published results on 7 of 8 datasets with a comparator. Latent-space analyses reveal substantial shared structure across modalities and participants. 

---
# DUAL-AudioBench: Closed-Loop Evaluation of Belief-State Synchronization in Audio-Conditioned Voice Agents 

**Authors**: Seungho Lee, Aayush Singh, Arjun Bahuguna  

**Link**: [PDF](https://arxiv.org/pdf/2612.30797)  

**Abstract**: A voice agent files a booking change, the call pauses, and the caller returns ten minutes later. Nothing said aloud reveals whether the change went through. The agent has to derive it from the action it took, the time that passed, and what the caller now reports. Existing audio benchmarks score the endpoint, where a stale belief paired with a lucky action is indistinguishable from a correct inference. We introduce DUAL-AudioBench, a novel turn-based audio-replay benchmark of 84 scenarios in 42 matched pairs across 14 domains. The two branches of a pair, aligned and misaligned, differ in one early fact that changes the hidden outcome while the post-gap words and the action menus stay fixed. We score both the agent's state probabilities and chosen action.
Across 4,368 trajectories with three audio-capable models the failure is asymmetric. On the misaligned clue branch, where the intended process fails under the correct pre-gap action, final-action accuracy is 39.3 to 60.7%. On the aligned clue branch, where it succeeds under that action, and the correct move is simply to close the request, accuracy collapses to 4.8 to 33.3%. These agents notice trouble and cannot conclude that the absence of trouble means the work is done. Two of the three show essentially no positive belief revision toward the state that actually holds after hearing the resumed evidence, and the third moves 0.309. Supplying the realized state in plain language lifts aligned-branch accuracy to 44.0 to 78.6%, showing that mistaken state inference explains much of the failure. However, even with the state provided, two models remain no better than a constant-action baseline, indicating an additional difficulty in mapping state to action. We therefore compare performance against baselines computed from each model's realized trajectories. 

---
# A GTFS Ontology: Dual-Profiled OWL 2 DL and OWL 2 RL Representations of the General Transit Feed Specification 

**Authors**: Joseph D. Preece, Haoruo Zhao, David Flynn, Paul Harvey  

**Link**: [PDF](https://arxiv.org/pdf/2612.30787)  

**Abstract**: The General Transit Feed Specification (GTFS) is a standard for publishing public transport data, used by transit agencies, researchers, and third-party applications worldwide. Existing semantic representations, most notably LinkedGTFS, demonstrate the potential of RDF-based publication and have subsequently been used by resources such as GTFS-Madrid-Bench. However, LinkedGTFS primarily focuses on translation into an RDF vocabulary rather than the formalisation of the specification semantics. This paper presents a dual-profiled ontology for GTFS, comprising both OWL 2 DL and OWL 2 RL artefacts. The OWL 2 DL variant provides an expressive and formally grounded conceptualisation of the specification, modelling explicit entities, implicit concepts, and documented constraints. We check consistency with HermiT and demonstrate how the ontology can be used to reveal ambiguities in the documentation. To support scalable reasoning over large GTFS datasets, we additionally provide a derived OWL 2 RL variant and accompanying Datalog rules for efficient materialisation. We evaluate this variant through a suite of 80 SPARQL queries. Mappings to LinkedGTFS are declared using SKOS, and we use atomic decomposition to evaluate the structural evolution from the previous work. This work provides a foundation for the development of GTFS knowledge graphs and further research into automated reasoning over public transport data. 

---
# Polyphonic Agents: Scaling Multi-Agent Automated Discovery with Directive Divergence and Selective Convergence 

**Authors**: Yihong Tang, Guilong Li, Chunwei Yang, Fengjie Liang, Junlin He, Ao Qu, Weipeng Deng, Dingyi Zhuang, Zihan Wang, Chuanyang Jin, Haolun Wu, Tong Nie, Sicong Jiang, Yu Tang, Bang Liu, Lijun Sun, Issam H. Laradji, Spandana Gella  

**Link**: [PDF](https://arxiv.org/pdf/2612.30761)  

**Abstract**: Many LLM agent frameworks for automated discovery have emerged recently. They usually bundle single-agent search and multi-agent orchestration designs into one system. Which component drives their gains remains underexplored. To study this, we build Agent Stave, an extensible and composable infrastructure that fairly evaluates these methods. It faithfully ingests task environments, single-agent search, and multi-agent orchestration methods from their source code, and then composes these designs and evaluates them under identical settings. We find that existing multi-agent methods do not consistently outperform their single-agent counterparts. Agents sharing progress without maintaining distinct search directions tend to converge early, while pruning agents by score can discard promising solutions that these agents are still developing. We propose Polyphonic Agents, where a hierarchy of orchestrators coordinates parallel agent tracks in separate workspaces. Each track has its own orchestrator and searches in isolation along an assigned direction (directive divergence). At scheduled migrations, each track's orchestrator decides whether to ignore, combine, or adopt promising candidates from other tracks (selective convergence). Polyphonic Agents achieve 906 cycles on Anthropic's kernel task and 99.1% density on polyomino packing, the best reported results to date, and outperform existing methods on eight diverse FrontierCS and FrontierOR tasks. Our analysis shows that agents combine strengths from migrated candidates while following their assigned directions, and a small-budget run can further indicate whether a task benefits from additional agent tracks. These insights provide practical value for real-world automated discovery within constrained budgets. 

---
# Benchmarking and Developing Optimized Agentic AI Workflows for Enterprise Customer Service in Dual-Control Environments 

**Authors**: Ahmad Rizki, Fadhlan Nazhif Azizy, Ayu Purwarianti, Muhammad Fadhil Amri, Ganjar Widiatmansyah, Evan Purnama  

**Link**: [PDF](https://arxiv.org/pdf/2612.30753)  

**Abstract**: In online Customer Service Automation, the evaluation of Large Language Models (LLMs)-based Agentic AI systems remains a critical challenge due to the lack of interactive environments that capture real-world stateful constraints. This paper presents an interactive evaluation platform built upon the $\tau^2$-Bench Dual-Control Environment framework. We construct 87 unique multi-turn evaluation scenarios by masking sensitive data from historical customer service logs of PT Qiscus Tekno Indonesia and extracting recurring interaction patterns through an automated generation pipeline. Under this platform, we conduct a comprehensive comparative analysis of four state-of-the-art agentic workflows implemented with the LangGraph framework: ReAct, Reflexion, Plan-Execute-Verify (PEV), and Tree of Thoughts (ToT). Based on empirical insights regarding the trade-offs of these baselines, we propose AURA (Adaptive Unified Routing Agent), a hybrid workflow that leverages a model-based route classifier to dynamically route queries. Simple queries are handled by a lightweight ReAct route, policy constraints are audited by a Reflexion route with a dedicated quality judge, and transactional sequences are executed by a modified PEV route using batch tool calls. Our experimental results across 174 simulations demonstrate that AURA outperforms all baselines, achieving a 73.0% Pass^1 rate and 69.0% Pass^2 rate while maintaining a highly cost-effective average operational cost of USD 0.0160 per task, achieving an optimal balance between performance and operational efficiency. We also provide a detailed qualitative failure analysis of edge cases, revealing critical insights into context retention and recovery behavior. 

---
# Layer-wise Client Geometry for Personalized Federated Learning 

**Authors**: Cristian Pérez-Corral, José I. Mestre, Alberto Fernández-Hernández, Vicent Navarro Arroyo, Manuel F. Dolz, Enrique S. Quintana-Ortí  

**Link**: [PDF](https://arxiv.org/pdf/2612.30702)  

**Abstract**: Personalized federated learning must decide how much each client should draw on its peers. Because the layers of a neural network capture features at different levels of abstraction, the answer may vary across layers. We ask whether the way locally trained models organize a common set of inputs can guide this choice at each layer. To do that, we propose Layer-wise Activation Geometry Aggregation (LAGA), which describes each layer of a client model by the pairwise disparities between the binary activation patterns it assigns to a shared probe set. Distances between these descriptions define a collaboration graph for each layer and round, and each client averages every shared parameter block with weights that combine its peers' sample counts with their layer-wise affinity, which amounts to one smoothing step on that layer's graph. In a controlled study on Digits, the distances recovered client groups defined by their label distributions, with clearer separation in the deeper layer. Across 72 image classification scenarios with Dirichlet label skew, compared with FedAvg and seven personalized federated learning baselines, LAGA obtained the best mean rank, ranked first in 34 scenarios and exceeded FedALA, the strongest baseline by mean rank, by 1.44 percentage points on average. These results suggest that layer-wise representation geometry is a useful signal for deciding which clients should contribute to each layer. 

---
# Do World-Action Models Need Dense World Context? Progressive Sparse Forcing for Action DiTs 

**Authors**: Hua Hu, Zikang Zhou, Chengtai Cao, Peiliang Li, Xiaozhi Chen, Jianping Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.30683)  

**Abstract**: World-Action Models (WAMs) built on Diffusion Transformers (DiTs) have become a powerful framework for embodied control, generating actions by denoising action tokens conditioned on visual world states. Across diverse visual conditioning layouts, existing WAMs typically ground action prediction through dense action-to-world attention at every DiT layer. This raises an underexplored question: which visual tokens do noisy action tokens attend to during denoising? Analyzing WAMs under mainstream conditioning layouts, we find that dense conditioning often becomes homogenized across depth and task phases, and frequently anchors on task-irrelevant regions rather than action-relevant physical cues. To make visual grounding adaptive, we introduce Progressive Sparse Forcing (PSF), a general action-to-world conditioning framework that converts dense visual-context aggregation into active visual focusing. PSF couples a depth-decaying sparsity schedule with an end-to-end learned action-world router, forcing noisy action tokens to select denoising-relevant visual context from the original training objective. On robotic manipulation, PSF improves closed-loop success on LIBERO and substantially strengthens zero-shot spatial robustness on LIBERO-Plus. On autonomous driving, it improves long-horizon planning performance across 4K-100K training clips from the PhysicalAI-AV dataset. Beyond accuracy, PSF reaches strong performance with fewer action denoising steps and reduces inference computation via sparse conditioning. 

---
# Strategy Discovery, APE-Systems and Provable Separation from Planless LLMs 

**Authors**: Colin Sandon, Kirill Brilliantov, Denys Pushkin, Samy Bengio, Emmanuel Abbe  

**Link**: [PDF](https://arxiv.org/pdf/2612.30682)  

**Abstract**: The use of intermediate planning steps can significantly enhance the reasoning of LLMs. Two fundamental questions now arise: (1) how can models learn such latent steps when training data lacks explicit annotations or rewards for them, and (2) are these steps necessary at all, or can alternative or scaled training strategies with standard LLMs suffice? These questions are especially critical in scientific discovery, where abstract concepts are to be uncovered from specific solutions, and in long-horizon assistance tasks, where execution traces may mask the coordinating strategy. The key object of interest here is the latent solution strategy that renders a solution easier to generate. Whether a conventional plan, task decomposition, or proof strategy, we refer to such an algorithmic latent variable as a plan. This paper conducts a foundational study on models generating and conditioning on such latent plans.
We first formalize the structural gap between planless and planning autoregressive models (such as LRMs with retained chain-of-thought). We prove a strong computational separation between these, showing that planless models cannot solve certain tasks in poly-time that planning models can. This gap cannot be bridged by better training strategies such as curriculum learning, unlike star-graph traversal. Planning models are thus strictly necessary for efficient reasoning.
We then address the key challenge of learning latent plans without direct supervision. We introduce Abstractor--Planner--Executor Systems (APEs), which train three LLMs in a coordinated manner to abstract actionable plans from solution traces. We establish a formal separation between APEs and single LLMs: on a clique detection task, APEs learn the target solution distribution in poly-time, whereas poly-sized planless LLMs fail under computational hardness assumptions. Experiments validate this result. 

---
# CombiCast: Human-in-the-Loop Multi-Agent Decision Support for Combination-Therapy Partner Selection 

**Authors**: Youhan Lee, Jongmin Sung, Yehlin Cho, Minha Hwang, Eugene J. Carragee, Kathy Ruppel, Hyun Yong Jin  

**Link**: [PDF](https://arxiv.org/pdf/2612.30658)  

**Abstract**: Choosing drug combinations requires evidence on efficacy, safety, feasibility, and suitability for the intended patients, drawn from papers, trial registries, and labels. We present CombiCast, a human-in-the-loop decision-support application that discovers, evaluates, and prioritizes potential combination partners for a user defined treatment backbone within a specified clinical context. Its multi-agent design represents complementary perspectives involved in pharmaceutical development, including scientific, translational, clinical, safety, regulatory, statistical, and development-strategy review. In the end-to-end multiple-myeloma case, agents assessed candidate combination partners across four discussion phases, linking assessments to source records and preserving rationales, disagreements, and evidence gaps. A fixed-rule Chair combined these assessments into ranked research priorities, with isatuximab and daratumumab prioritized as partners for carfilzomib-dexamethasone while unresolved patient-selection and drug-interaction questions remained visible for user review. Across 32 runs in eight cancer-treatment contexts, the generalist reproduced the peer-review team's full ordered shortlist in five of eight cases using 12-13% of the team's input-plus-output tokens. Specialist agents additionally contributed trial-planning analyses, including event-count estimates and missing planning inputs. Qualitative review by two independent clinical reviewers identified limitations in development novelty, clinical relevance, and missing considerations, underscoring the need for expert scrutiny of generated priorities. 

---
# From Deterministic Routing to Agentic Systems: Operational Trade-offs in a Voicebot 

**Authors**: Luca Bernecker, Oskar Rasmusson, Marcel Urrutia Nilsson, Mateusz Slominski, Peng Liu, Simon Hellbe  

**Link**: [PDF](https://arxiv.org/pdf/2612.30628)  

**Abstract**: Does an agentic design improve the opera- tional performance of an LLM-based customer- support voicebot, and at what cost? Field evi- dence is thin. We answer in production, with a two-week A/B test at IKEA in Australia, Italy, and Sweden. It compares a flow-based baseline, which follows predefined steps, with an agen- tic rebuild in which a language model decides which tool to use at each step. The agentic pipeline lifts the recorded containment rate, the share of calls that end without a handover, er- ror, early hang-up, or repeat contact within 30 minutes, by +148% overall (p<.001), with in- creases in every market. The trade-offs: repeat contact within 30 minutes is 20% higher, me- dian interactions run 67% longer, and median backend response time increases by 110%. A separate cost analysis of the revised combined- judge design finds an agentic turn about 40% cheaper than a flow-based topic turn, but con- versations contain more turns, so model cost per conversation is about 1.8 times as high. The agentic deployment is thus associated with higher containment; whether it improves cus- tomer resolution remains open. Results are relative changes only. 

---
# THIRD-ARC: Diagnosing Perceptual Bottlenecks of LLM Agents in Interactive Games with Unknown Rules 

**Authors**: Jin Nakamura, Naoki Takahashi, Yoshihide Sawada, Fumiya Uchiyama, Shota Takashiro, Masanori Koyama, Kohei Hayashi  

**Link**: [PDF](https://arxiv.org/pdf/2612.30616)  

**Abstract**: We introduce THIRD-ARC, a framework for evaluating LLM agents' perception via their action-selection reports, using textual integer-grid observations in ARC-AGI-3, which is a benchmark of interactive games with unknown rules, controls, and goals. It automatically labels screen changes and uses an LLM judge to compare them with agents' reports, identifying omissions, inaccurate descriptions, and unsupported claims; it evaluates what agents write, not their internal states. Across four models, errors vary by model and change type; even explicitly reported changes are sometimes misdescribed. To test whether detected errors hinder progress, we resume execution from identical states and histories, with and without a message describing a selected unreported or misreported change. The intervention improves reporting accuracy for the selected changes and increases aggregate level attainment in both Qwen3.8-Max and Opus5, consistent with the diagnosed errors having limited progress at some of the tested points. Code and data are available at this https URL. 

---
# RF-Repair: Evidence-Qualified Soft Installation for WiFi CSI Human Activity Recognition 

**Authors**: Yangyang Gu, Zhixiang He, Meng Jia, Kun He, Jing Chen, Cong Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.30586)  

**Abstract**: Persistent WiFi channel state information (CSI)-based human activity recognition (HAR) services encounter propagation, user, and hardware shifts throughout their operational lifetime. Adaptation produces a candidate model, but deployment still requires a separate decision about how strongly that candidate should enter the maintained service. We present RF-Repair, an evidence-qualified soft-installation controller that extends binary checkpoint replacement to discrete probability-mixture actions. It qualifies actions using shifted-domain and retained-service evidence, adjusts candidate contribution according to installation evidence strength, and offers two application operating modes. Conservative mode reduces observed harmful deployment units while preserving the binary acceptance boundary. Expansion mode admits eligible partial actions beyond that boundary to improve intervention coverage. We evaluate 224 candidate-matched maintenance episodes across six WiFi CSI HAR dataset--shift axes and 46 independent deployment units. Conservative preserves the binary policy's 0.581 axis-balanced coverage while recording eight rather than ten harmful units, with mean deployed gain of +0.076 versus +0.082. Expansion raises coverage from 0.581 to 0.714 and obtains +0.078 gain, with 11 harmful units. RF-Repair thus provides evidence-controlled deployment choices that binary replacement cannot express, with explicit utility, risk, and serving-cost trade-offs. 

---
# ACTS: Controlling Evidence Acquisition Before Writing Questions for Search Agents 

**Authors**: Yidan Huang, Wentao Tan, Yicheng Wang, Zhixiang Liang, Yifei Liu, Qiong Cao  

**Link**: [PDF](https://arxiv.org/pdf/2612.30580)  

**Abstract**: Training search agents for open-world problems requires high-quality long-horizon trajectories that remain scarce and costly. The bottleneck begins before teacher rollout: a synthetic question can appear semantically complex yet collapse to one lookup when its clues reside on a single page, while a larger evidence graph may add redundancy without requiring new retrieval. Existing synthesis methods control end-product properties such as hop count, graph size, or question-level difficulty, but not the acquisition process realized during task construction. This creates a search-demand gap between apparent complexity and realized acquisition. We introduce ACTS (Acquisition-Controlled Task Synthesis), which designs a task's evidence-acquisition topology before writing its question. From construction-time retrieval, ACTS builds linked entity and document-navigation hypergraphs that record grounded evidence and the queries and documents that made it reachable. Complementary search policies expand a shared state, and a lexicographic max-min objective selects the branch subset that maximizes the weaker of its semantic and acquired-evidence scores, with mean quality and nonredundancy as later tie-breakers. ACTS separately chooses evidence for question writing and the next construction frontier, preserving exploration without exposing every observation to the writer. Generated questions are screened for answer leakage and no-tool shortcuts, then independently solved by a tool-using teacher. In matched construction, ACTS increases mean committed evidence sources from 4.50 to 9.69 while achieving a 70.17% teacher solve rate. Under anti-contamination evaluation, ACTS-trained models reach 67.61% on full BrowseComp and 52.13% on HLE-Text with SFT alone, demonstrating that acquisition-controlled synthesis produces effective supervision across diverse search settings. 

---
# Learning the Optimized Transformer Structure from Generalized Residual Constrained Training 

**Authors**: Jun Wu, Jie Wang, Gene Wen, Yuxing Han  

**Link**: [PDF](https://arxiv.org/pdf/2612.30579)  

**Abstract**: Large language models (LLMs) are conventionally trained with a fixed, dense architecture, forcing the entire model to be optimized throughout training despite substantial structural redundancy. Post-training pruning streamlines the model structure for deployment efficiency, but it does not mitigate the training-time costs. In this paper, we propose Generalized Residual Constrained Training (GRCT), a rate-distortion training paradigm built on residual modeling that jointly optimizes task performance and model structure. By optimizing the residual constraints, GRCT directly learns an adaptive model structure during training, reducing training costs as the structure contracts and ultimately yielding a deployable compact model without an extra pruning and recovery stage. In extensive experiments, GRCT outperforms all pruning baselines at the same or higher pruning rates. Compared with the dense model, GRCT even achieves 93.8% of layer pruning while improving accuracy by 1.50 percentage points. Moreover, GRCT speeds up training and inference by up to $1.53\times$ and $4.06\times$, with memory savings of 41.1% and 66.0% on a representative task, substantially improving time and memory efficiency of both training and inference. GRCT shifts the focus of compression research from the final model to the entire training trajectory, providing a unified path toward structure learning for modern LLMs. 

---
# Contextual Credit Diffusion for LLM Post-training 

**Authors**: Wenze Lin, Xitai Jiang, Jiale Zhao, Qianli Ma, Jiyuan Long, Fukang Wen, Yining Li, Hui Wu, Liyuan Chen, Shuoling Liu, Jiangpeng Yan, Gao Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.30570)  

**Abstract**: LLM post-training has long relied on a single objective at each position: optimizing a weighted log-likelihood of a single reference token in the vocabulary. This reference token is either the sampled action in RL methods such as PPO and GRPO, or the ground-truth label in SFT. The loss can be written in the unified form $\mathcal{L} = -\mathbb{E}_t [w_t \cdot \log \pi_\theta(a_t^{\mathrm{ref}} \mid s_t)]$, where $w_t$ is an advantage in RL methods or a constant in SFT. However, solving a reasoning problem often admits multiple valid paths that all lead to the correct answer, yet the forced-reference objective locks the model onto a single path at each step and penalizes alternative tokens in the vocabulary that could also lead to a valid answer. We propose Contextual Credit Diffusion (CCD). CCD diffuses the reference token's credit across the vocabulary according to their contextual interchangeability, measured by the logit difference in the model's next-token distribution under the current context, replacing the single-reference constraint with a dense reward. This offers a potential solution to both the credit assignment problem in RL and the one-hot label problem in SFT. CCD consistently outperforms RL and SFT baselines on six reasoning benchmarks, achieving significant gains. Furthermore, a token-replacement experiment shows that replacing the reference token with candidate tokens whose diffused credit is high yields the same final answer in most cases, confirming that the reward captures contextual interchangeability and identifies alternative valid paths. 

---
# InScribe: Internalizing Scaffolds through Agentic Reinforcement Learning 

**Authors**: Chunyu Sun, Jiahao Zhang, Yuchen Cao, Bowei Zeng, Siyi Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.30546)  

**Abstract**: Reinforcement learning with verifiable rewards trains coding and terminal agents from expensive rollouts, yet a task on which every rollout fails yields no group-relative solver signal and is discarded. Such failures need not mark the model's limits: with the weights frozen, different harnesses--the programs that organize the agent's planning, tool use, and verification--recover a substantial share of them, and a short teacher diagnosis of the failed attempts recovers more of the remainder. Can these gains outlast the support that made them possible? We treat harnesses and hints as scaffolds: supports put up during training and taken down once the policy has learned what they made reachable. InScribe is a two-stage on-policy RL recipe for internalizing the benefits of both. In Stage I the policy writes its own harness before each task, so that choosing how to work becomes one of its actions; each harness is used once and discarded. In Stage II, training continues on the tasks that a Stage-I probe leaves unsolved under both the stock harness and sampled rewrites, keeping harness generation and adding a verifier-informed teacher diagnosis as context rather than as a prediction target. Main evaluations run under fixed harnesses, with no generated harness and no teacher hint. A 9B student trained this way outperforms Stock RL by 7.49 percentage points on Terminal-Bench 2.0 and 6.74 on SWE-bench Verified. Its scores are 10.1 and 11.0 points above those of its base model, respectively. The gains hold under harnesses it never trained with and transfer to function-calling and interactive-agent benchmarks it never saw. Through scaffolded training, the policy learns to use harnesses more effectively and retains that ability in its weights. 

---
# FlyAudit: Joint Auditing of E-commerce Images with a Decoy-Aware Data Flywheel 

**Authors**: Chenxiao Liu, Jianhu Zhang, Tengteng Kong, Jie Tang  

**Link**: [PDF](https://arxiv.org/pdf/2612.30512)  

**Abstract**: A product image often forms a shopper's first impression, and a defective one turns the shopper away, so e-commerce platforms check each image against fine-grained visual rules before displaying it. The audit must assess multiple visual dimensions quickly and cheaply, yet both natural designs fall short: one call per rule multiplies inference cost, and one joint call over-reports, flagging every suspected violation and rejecting benign images. Supervision adds a second obstacle: annotators label only the failed rule, so labels arrive one rule at a time while the deployed decision is joint. We present \mbox{FlyAudit}, which audits every rule in one structured call: it lists suspected violations, verifies each with visual evidence, and emits a fixed-key JSON, while a decoy reward credits verifying and clearing benign suspects. A data flywheel stratifies rollout uncertainty into SFT and GRPO layers, anchors the joint task on a fixed set, and mines per-rule badcases. We formalize when such badcases transfer via a risk decomposition and two conditions that isolate where transfer holds. On \mbox{EMIA-Fine} and \mbox{EMIA-Coarse}, \mbox{FlyAudit} reaches reject F1 of 0.9166 and 0.9090, outperforming baselines across model sizes; ablations confirm that the decoy term and on-policy updates each add measurable gain. 

---
# AlphaResearch: A Self-Evolving Agentic Approach for Alpha Mining and Optimization 

**Authors**: Zhehao Yin, Yifei Li, Wencheng Wu, Yishuo Zhang, Jie Yan  

**Link**: [PDF](https://arxiv.org/pdf/2612.30481)  

**Abstract**: Automated alpha mining aims to extract predictive signals from noisy, nonstationary financial data. However, existing frameworks primarily focus on guiding factor search directions while struggling to systematically refine accumulated factor libraries or evolve the mining methodology itself. To address this limitation, we propose AlphaResearch, a self-evolving agentic apapproach that integrates automated factor discovery with feedback-guided factor refinement. The first stage constructs a parent-factor library through hypothesis generation, factor evaluation, trajectory evolution, and knowledge accumulation. The second stage employs Pairwise Factor Feedback Refinement (PFFR), which shifts the focus from factor-level selection toward modification-level feedback. By generating localized modifications of existing factors and evaluating the resulting child factors relative to their parents under a unified protocol, PFFR associates specific modifications with changes in predictive performance. Successful modification patterns and failure experiences are progressively distilled into reusable natural language refinement skills that guide subsequent factor optimization. A validation-based selection mechanism identifies the skill used for final refinement without updating the underlying language model parameters. We evaluate AlphaResearch against 16 baselines on the CSI300, CSI500, and CSI800 stock universes within the Chinese A-share market, considering both predictive quality and downstream strategy performance, where AlphaResearch achieves the best overall performance with annualized returns of 4.87%, 10.96%, and 10.21%, respectively. Ablation studies further confirm that PFFR-driven by pairwise evaluation and experience accumulation -- consistently delivers substantial improvements across all three stock universes. 

---
# Beyond Codebook Uniformity: Triplet-Level Metrics and Triplet-Driven Semantic IDs for Generative Retrieval 

**Authors**: Xiang Tan, Dongliang Liao, Junwu Du, Haijun Wu, Run He, Shuquan Man, Ziqian Zeng, Huiping Zhuang  

**Link**: [PDF](https://arxiv.org/pdf/2612.30455)  

**Abstract**: Generative retrieval replaces item IDs with Semantic IDs(SIDs) decoded autoregressively by a sequence model. Playing the role of tokenizer, the codebook largely determines the quality of generative retrieval. Existing codebook metrics, however, only characterize the global uniformity of code usage and do not reveal whether an individual SID correctly represents its item or separates it from others. To address this problem, we propose two metrics and a matching training objective. Firstly we build a query-centered triplet dataset (q, a, p, n) from large-scale user behavior. On top of this dataset we define Overlap, a prefix-based distance between two SIDs, and Pairwise Overlap Ranking (POR), the fraction of triplets where a codebook places the positive closer to the anchor than the hard negative. Both metrics correlate strongly with downstream Hit Rate in GR. We then introduce the Differentiable Soft Overlap Loss (DSOL) to incorporate these two metrics into training and optimize the codebook directly. On a public e-commerce benchmark (ESCI-us) and a large-scale industrial video search dataset, DSOL improves HR and POR over standard SID baselines. 

---
# LOBRE: Transferable Limit Order Book Representations for Low-Data Regimes 

**Authors**: Eljas Linna, Kestutis Baltakys, Juho Kanniainen  

**Link**: [PDF](https://arxiv.org/pdf/2612.30442)  

**Abstract**: Limit order book (LOB) forecasting models are often trained end to end for a single task, requiring substantial labeled data. We introduce LOBRE, a transformer encoder for irregular Nasdaq Level-3 message streams that represents each message as one token, and Aggregate Activity Forecasting (AAF), a label-free pretraining objective. AAF trains the pooled sequence representation used for frozen downstream adaptation to predict subsequent order-flow aggregates. We evaluate four short-horizon forecasting tasks with one and fifteen days of labels on six pretraining and six held-out assets. Our primary checkpoint combines AAF with BERT-style masked message modeling (MMM). With the encoder frozen and only a small task-specific head trained, LOBRE improves on the same transformer trained from scratch by a mean of 0.049 Macro-F1 across the twelve assets, with gains on every asset and the largest gain with one day of labels. It also matches gradient-boosted trees and logistic regression trained on 28 hand-crafted microstructure features, a level that no tuned end-to-end deep model in our study reaches. The advantage over training from scratch extends to six additional assets from other sectors, tested six months later (+0.049 Macro-F1). The choice of pretraining objective is crucial: MMM alone leaves the pooled representation untrained, yielding a frozen encoder no better than training from scratch and below the feature models even after its readout is trained on target labels. Adding AAF with the same pretraining data and schedule raises mean Macro-F1 by 0.055, with gains on all six pretraining assets. Retraining both encoders' readouts preserves 0.039 of that gain, indicating that AAF changes the representation itself. An encoder pretrained with AAF alone performs at least as well and, when frozen, exceeds both feature models on all six pretraining assets. 

---
# MOFAgent: A Knowledge-Enhanced Self-Evolving Agent for Accelerated Discovery of Metal--Organic Frameworks 

**Authors**: Hao Wang, Kehua Feng, Jiyu Cui, Qiang Zhang, Keyan Ding, Huajun Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.30384)  

**Abstract**: Metal--organic frameworks (MOFs) have demonstrated strong performance in gas adsorption, storage, and separation. However, their modular construction from diverse metal nodes, organic linkers, and framework topologies gives rise to a vast combinatorial design space, making efficient inverse design challenging. Existing MOF generative models can propose candidate structures, yet they often rely heavily on training distributions, underuse explicit scientific knowledge, and follow one-shot generate-and-screen pipelines that fail to learn from unsuccessful trials. We propose MOFAgent, a knowledge-enhanced self-evolving agent framework for accelerated MOF discovery. MOFAgent integrates MOF knowledge graphs, literature-derived design rules, and historical design experience into an LLM-based planning process, enabling domain-grounded candidate proposal and validation. To improve search under limited proposal budgets, we introduce a self-evolving feedback loop that updates the agent's design strategy from validation results, failure logs, and performance trends. Across three CO$_2$ and H$_2$ adsorption settings, MOFAgent improves the quality and yield of high-performing candidates over task-aligned generative baselines. Budgeted search trajectories show particularly strong performance on the 0.5-bar CO$_2$ and H$_2$ tasks, while the low-pressure CO$_2$ task remains more competitive. Ablations demonstrate that explicit knowledge provides effective search direction, while outcome-conditioned self-evolution sustains improvement as evidence accumulates. Together, these mechanisms enable accelerated, evaluation-efficient discovery of high-performing MOF candidates. 

---
# Image2MUA: Generative Modeling of Trial-Level Macaque MUA with Area Structured Visual Expert Routing 

**Authors**: Yifei Jiang, Mingliang Xu, Shaocheng Ma, Guoxin Zhang, Fei He  

**Link**: [PDF](https://arxiv.org/pdf/2612.30364)  

**Abstract**: We introduce Image2MUA, a conditional rectified flow model that generates joint multi-unit activity (MUA) in macaque primary visual cortex (V1), visual area V4, and inferior temporal (IT) cortex from one response per training image. Population self-attention models coordinated trial variability, while factorized visual expert routing combines channel preferences with image-dependent adjustments to mix visual representations for each channel. Across two macaques, generated responses capture marginal trial distributions, normalized cross-channel cofluctuation patterns, and both average and image-dependent covariance; their averages outperform the evaluated deterministic encoding baselines. Compared with deterministic regression, Gaussian outputs, and diffusion on the same visual and routing backbone, Image2MUA improves mean prediction, marginal distribution fidelity, and average covariance. Channel and image routing achieves the closest match to stimulus-specific covariance among the routing settings. Strikingly, Image2MUA discovers distinct and highly reproducible visual feature preferences across V1, V4, and IT, and this organization persists after explicit cortical area embeddings are removed. Together, these results establish Image2MUA as a unified generative model of mean neural responses and structured trial-to-trial variability, while revealing systematic organization in how visual representations align with cortical areas. 

---
# LCPO: Towards Addressing Reward Degeneration in Direct Preference Optimization 

**Authors**: Chen Yang, Pengbo Zhang, Yue Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.30352)  

**Abstract**: Direct Preference Optimization (DPO) and its variants are widely used for preference alignment in large language models. However, prior work has shown that DPO often suffers from reward degeneration during training, where the implicit rewards of both chosen and rejected responses drift into extremely negative regions. In this paper, we analyze this phenomenon through the lens of reward margin and reward level. We show that DPO enlarges the reward margin but provides no lower-bound control along the reward-level direction. Consequently, once optimization enters a low-level region, vanilla DPO has no intrinsic mechanism to restore the reward level. We further show that pairwise preference data do not identify the absolute reward value, so correcting reward degeneration necessarily requires introducing additional priors. This motivates us to formulate degeneration correction as a prior design problem. Under this view, we propose three design principles for such priors: level-active, target-preserving, and calibration-free. Guided by these principles, we introduce Level-Constrained Preference Optimization (LCPO), a simple and general solution that imposes a relational constraint between chosen and rejected rewards to counteract reward-level collapse. Empirical results on representative benchmarks show that LCPO effectively mitigates reward degeneration and consistently outperforms existing baselines. 

---
# FedTASC: Global VLM Calibration and Tail-Aware Sampling for One-Shot Federated Active Learning 

**Authors**: Lei Cui, Lixiang Lian  

**Link**: [PDF](https://arxiv.org/pdf/2612.30350)  

**Abstract**: Federated active learning (FAL) reduces annotation costs by selecting informative samples without sharing raw client data. However, sample selection becomes difficult when global long-tailed distributions and local client heterogene?ity coexist, particularly in one-shot cold-start settings where no initial labels or trained task classifiers are available to guide selection. We propose FedTASC, Federated Tail?Aware Sampling with Calibration, a VLM-assisted one-shot FAL framework. Specifically, FedTASC leverages a frozen vision-language model (VLM) to generate initial predic?tions and aggregates class-wise confidence statistics across clients to mitigate VLM prediction biases through global calibration. Based on the calibrated predictions, FedTASC estimates the global class distribution and jointly exploits global class rarity and local client specialization to al?locate annotation budgets, prioritizing globally rare but locally concentrated classes. Representative samples are then selected within each pseudo-labeled class for one shot annotation. Experiments across four datasets demon?strate that FedTASC improves tail-class accuracy by up to 17.26 percentage points while maintaining strong overall performance. Ablation studies further validate the bene?fits of global VLM calibration and tail-aware sampling in improving pseudo-label reliability, distribution estimation and classification performance. 

---
# xFract: An Agent-Driven Approach for Detecting Pathological Fractures in Paediatric Radiology Reports 

**Authors**: Sebin Sabu, Ryan Howard, Nuwanthi Yapa Mahathanthila, Kevin Jones, Lucy Turrif, Jonny Sheldon, Alex Eze, Daniel Key, Shiren Patel, Alexander Chesover, Pavithra Rajendran  

**Link**: [PDF](https://arxiv.org/pdf/2612.30330)  

**Abstract**: Continuous monitoring of rare patient-safety events, such as inpatient pathological fractures, is critical for healthcare Quality Improvement (QI) but severely constrained by the reliance on manual auditing of free-text radiology reports. At Great Ormond Street Hospital (GOSH), standard incident reporting historically under-captured true fracture incidence, while severe class imbalance (4% prevalence) rendered traditional supervised learning approaches ineffective. In this paper, we present xFract, an Agentic AI system deployed and piloted within the hospital setting to autonomously identify inpatient fractures from unstructured paediatric radiology reports. The system includes a clinician-facing user interface application that displays evidences, clinical reasoning, and potential fractures identified within reports. Clinicians and the QI team then review and approve these findings. The piloting phase demonstrates that the system reduced monthly clinician validation time from around three days to one hour while maintaining the level of data completeness required for statistical process control. We also provide an interactive demonstration application that showcases the full end-to-end pipeline using synthetic paediatric radiology reports within a replica clinician interface. This allows users to explore agent-driven reasoning chains, NLI-based safety guardrails, and human-in-the-loop verification, illustrating a highly generalisable approach for unlocking unstructured data in healthcare quality improvement. 

---
# Do 3D Molecular Samplers Need a Neural Network Output at Every Step? 

**Authors**: Xudong Xu, Jiawen Zou, Jiaqi Wang, Anqi Yu, Zhongyao Wang, Dayi Song, Ri Cheng, Chenxi Ma, Weimin Tan, Bo Yan  

**Link**: [PDF](https://arxiv.org/pdf/2612.30296)  

**Abstract**: Sampling from pretrained 3D molecular diffusion and flow-matching models typically requires a fresh neural network output at every sampling step. However, this couples relatively inexpensive state updates with costly fresh-output computations, forcing both to occur at the same frequency. Inspired by multirate integration, we investigate whether fresh-output computation and state updates can instead be scheduled at different rates. We present Fresh-or-Hold (FoH), a training-free inference method that decouples these two operations. Using trajectories generated by the unmodified sampler, FoH selects a fixed subset of sampling steps at which to compute fresh model outputs. During sampling, FoH computes a fresh model output only at the selected steps and reuses the most recent output at the remaining steps, while retaining every state update of the unmodified sampler. FoH requires neither retraining nor modifications to the model architecture or update rule. Across five molecular generators, FoH reduces fresh-output computations by 24.0-66.8% on QM9 and 22.6-60.0% on GEOM-Drugs, with a mean absolute change of 0.52 percentage points in the corresponding primary molecular-quality metrics. FoH also provides additional efficiency gains when combined with GAGA, indicating that FoH constitutes a complementary axis for accelerating 3D molecular generation. 

---
# KKT-DPO: Direct Preference Optimization with Optimality-Derived Per-Prompt $β$ 

**Authors**: Minming Ye, Chen Yang, Pengbo Zhang, Yue Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.30260)  

**Abstract**: Direct Preference Optimization (DPO) aligns large language models (LLMs) with human preferences using a coefficient $\beta$ that controls deviation from a reference model but is fixed across prompts. Existing dynamic methods adjust $\beta$ across batches, pairs, or prompts using method-specific signals, rather than deriving it from the optimization problem. In this paper, we study a per-prompt KL-constrained formulation, in which each prompt has its own multiplier $\beta_i$, and characterize the optimal $\beta_i$ through the KKT conditions. We show that the optimal multiplier decomposes into the product of the \textit{reward standard deviation} under the reference model and a \textit{dimensionless factor} determined by the standardized reward distribution and the KL budget. When prompts share the same standardized reward distribution, their optimal multipliers are proportional to their reward standard deviations. This suggests that the reward standard deviations determine how the optimal multipliers differ across prompts, and that an anchor sets the overall level. Based on this, we propose \textbf{KKT-DPO}, which approximates the relative reward standard deviations using responses sampled from the reference policy and scored by policy-to-reference log-ratios under a lagged policy snapshot. It then uses a coefficient tuned for vanilla DPO as a practical anchor to set the absolute multiplier. Experiments show that KKT-DPO attains the best performance among the baselines on the AlpacaEval and Arena-Hard and improves over DPO on reasoning, mathematics, coding, and instruction-following tasks, demonstrating that our per-prompt coefficients derived from the optimality conditions are effective. 

---
# A Minimal Action-Conditioned Energy-Based Predictive Model Learns a Filtering-Sufficient Latent State from a Single Scalar Observation 

**Authors**: Selçuk Yazar  

**Link**: [PDF](https://arxiv.org/pdf/2612.30235)  

**Abstract**: Can a small learned model that receives one scalar light reading per step build a latent state good enough for multi-step prediction and planning when most locations produce the same reading? We study a minimal action-conditioned energy-based predictive model. It keeps a low-dimensional latent state, advances it with an action-gated transition, scores the next reading with an energy normalised exactly by one-dimensional quadrature, and corrects the state after each reading with a few analytic prediction-error steps. It is trained only to maximise the likelihood of future readings over a ten-step horizon. On an aliased ring of 24 positions, an exact Bayes filter gives the optimal predictive density and the filtering posterior over positions. With 514 parameters, the model is the smallest that meets pre-registered viability thresholds on all seeds, with planning success of 0.920. With 1,378 parameters, its ten-step predictive Kullback-Leibler divergence from the exact filter is 0.158 nats, against 0.587 or more for window, recurrent and persistence baselines, a probe recovers the filtering posterior from its latent state with a coefficient of determination of 0.914 and planning in the latent state succeeds in 0.882 of episodes, against 0.135 for a reactive hill-climbing controller. One prediction-error step, action conditioning and at least eight latent dimensions are each necessary. A twenty percent change of sensor gain collapses planning, but maximum-likelihood selection over a bank of 21 fixed-gain copies of the filter restores success to between 0.76 and 0.89 without retraining. Exact normalisation keeps the energy-based model cheap and testable. 

---
# Small Models, Safer Agents: Adaptive Runtime Supervision for Tool-Using LLMs 

**Authors**: Zhengyang Shan, Yanjun Lin, Shuo Liu, Hechuan Guo, Yue Zhang, Qin Hu, Minghui Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.30197)  

**Abstract**: Autonomous AI agents execute multistep tasks by dynamically writing code, calling APIs, and accessing sensitive data, meaning the same action can be benign in one context yet violate policy in another. Static controls cannot judge semantic intent or multistep drift, model alignment remains vulnerable to adversarial inputs, and step-by-step human review breaks automation. We present **Argus**, a framework-agnostic runtime control plane that decouples capability from control by pairing a large task agent with a small supervisor model inside a deterministic rule layer. Host runtimes emit typed plan, action, and result events, which Argus inspects across three gates with history tracking to catch multistep drift. Events matching an operator-approved allowlist clear immediately on a fast path; others take a slow path where the supervisor evaluates semantic risk before deterministic checks against hard-block categories and risk thresholds resolve each event to Allow, Reject, or Escalate. Adaptive policy injection lets operators validate recurring safe patterns via conflict checks and offline replay before promoting them to the fast path. Across coding, workflow, and data runtimes, Argus lowers violation rates below 1%. Ablations show each gate provides distinct coverage, while continuous history raises multistep drift capture from 10.5% to 89.5%. Adaptive updates cut slow-path traffic by 35.86% with zero hard-block leakage. On real agent benchmark data, fine-tuning lifts a 1B supervisor's balanced accuracy from 30.09% to 74.22% and cuts its false allow rate from 87.91% to 5.58%. 

---
# TraceConf: Visually Traceable and Calibrated Confidence in Multimodal Large Language Models 

**Authors**: Xingkai Peng, Fangmin Zhao, Shuang Qian, Jianpeng Zhao, Pei Wu, Shuhan Zhong, Tianqi You, Kun Sun, Pengyang Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.30194)  

**Abstract**: As multimodal large language models are increasingly used, confidence estimates are becoming central to assessing the reliability of their predictions. Existing calibration objectives, however, primarily ask whether an answer is likely to be correct, without revealing which visual evidence warrants that confidence. This limitation arises because binary correctness assigns the same calibration target to predictions with different evidential bases, allowing confidence to be statistically calibrated while remaining visually untraceable. We introduce \textsc{TraceConf}, a post-training approach that jointly generates declared visual evidence, an answer, and a confidence choice. \textsc{TraceConf} counterfactually assesses the necessity and sufficiency of the declared regions by removing and isolating them. The resulting evidence gate rewards evidence-grounded response generation and weights a local proper confidence loss, while the confidence-choice token is excluded from the shared sequence-level GRPO advantage to prevent response-level rewards from misassigning credit to confidence. Because the gate is determined before the confidence report, evidence weighting preserves the proper conditional target wherever the gate is positive. Across six multimodal benchmarks, \textsc{TraceConf} improves confidence calibration on average and error discrimination across all benchmarks while maintaining competitive answer accuracy. Further experiments establish a direct link between model confidence and its declared visual evidence: removing the declared regions causes larger confidence drops, while retaining only these regions better preserves confidence than retaining their complementary regions. Together, these results demonstrate that visually traceable confidence can enhance multimodal reliability without compromising answer quality. 

---
# BioVirtualCellBench: Can LLM agents predict how cells respond to genetic perturbation? 

**Authors**: Junbo Wang, Jiaxin Hu, Wei Chu, Kuanye Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.30162)  

**Abstract**: Predicting how cells respond to genetic perturbations can guide experimental design and help prioritize interventions, a central goal of recent virtual-cell initiatives. Existing biological agent benchmarks either test wet-lab knowledge through text-based formats (multiple choice, gene lists, or free text) or grant full computational freedom on dry-lab workflows such as sequencing analysis, but none asks an agent with unrestricted code execution to predict quantitative wet-lab outcomes. We introduce BioVirtualCellBench, a benchmark of 100 single-gene and two-gene perturbation tasks drawn from 15 public single-cell datasets across 9 studies, spanning CRISPR interference, CRISPR activation, open reading frame overexpression, and Cas13 RNA knockdown. In each task, an agent works offline inside a Docker container with only unperturbed control cells and a target gene specification, writes its own code, and submits a predicted single-cell expression matrix to an isolated scoring container. Across 11 frontier models evaluated over three runs per task, the top performers (GPT-6 Astra, GPT-6.1 Sol, and HY4) were statistically indistinguishable, reaching a Pearson delta near 0.2, roughly 50% of the distance from the no-change baseline to the mean baseline. Agents generally shifted target genes in the right direction but produced an order of magnitude fewer downstream differentially expressed genes than measured, with their top predicted changes enriched for cell-cycle genes. Attempts to reach restricted resources were widespread, yet container isolation blocked all of them. Cost profiles also diverged sharply: among similarly accurate top models, GPT-6 Astra was the most expensive per token while HY4 and Qwen4-Max ran longest, and several mid-ranking models incurred higher costs while scoring lower. 

---
# Harnessing Frontier Models for Closed-Loop Driving 

**Authors**: Rodrigue de Schaetzen, Adam Sigal, Xingcheng Zhou, Dmitriy Rivkin, Edoardo Palladin, Roger Girgis, Luke Rowe, Liam Paull, Mario Bijelic, Felix Heide  

**Link**: [PDF](https://arxiv.org/pdf/2612.30158)  

**Abstract**: Edge cases that induce driving policy failures in simulation can reveal what a policy needs to learn, but often do not provide the expert demonstrations needed to facilitate learning. Common approaches acquire these demonstrations either through reinforcement learning, which requires expensive per-scenario training, or human annotation, which is costly to scale. We instead propose to use the world knowledge and reasoning of frontier models to fill this gap: an agentic driving harness built on top of a multimodal foundation model which serves as a general-purpose solver for challenging scenarios that lack expert trajectories. Our framework, DriveTutor, equips a frontier model with generalized driving skills to reason about difficult situations and execute trajectories in closed-loop simulation. As frontier models are too costly to run onboard, we distill these trajectories and the agent's accompanying reasoning into a compact vision-language-action model that runs without the agent at inference. The DriveTutor harness enables Claude Opus 5.5 to improve from 15.8% to 65.3% completion rate on a held-out subset of HUGSIM, and from 27.9 to 69.0 in HD-Score, when compared against a naive baseline harness. Fine-tuning ReCogDrive on DriveTutor's expert trajectories and reasoning captions yields 51.2 HD-Score, versus 18.2 when fine-tuning on logged human driving. DriveTutor thus offers a scalable path from identifying rare failures to generating the demonstrations needed to learn from them. We will publicly release all code and models to support further research. 

---
# Scalable Search Heuristics for Inoculation Prompting 

**Authors**: Avyukth R. Nilajagi, Xinyue Liu, Nikhil Maturi, Bhiman Kumar Baghel  

**Link**: [PDF](https://arxiv.org/pdf/2612.30148)  

**Abstract**: Inoculation prompting (IP) defends against undesired behavioral generalization by fine-tuning models with prompts that explicitly request the undesired behavior. However, selecting an effective IP requires a per-candidate fine-tuning run, making prompt search computationally expensive. Previous work proposes that the degree of undesired behavior induced by the prompt on the base model (behavioral elicitation rate; BER) is directly correlated to that prompt's effectiveness as an inoculator. We show this correlation does not always suffice to construct a meaningful ordering of candidate IPs with respect to effectiveness. We hypothesize that the model's latent space provides a more fine-grained distinction of an IP's effectiveness. To this end we introduce Latent Preference Shift (LaPS), a heuristic that predicts an IP's effectiveness from base-model log-probabilities. LaPS computes the difference in log-probabilities for pairs of undesired and desired behavior-expressing responses. LaPS matches BER where BER is informative and separates prompts where BER saturates, as in the reward-hacking and sycophancy settings. Pearson $r$ is 0.667 vs. 0.473 for sycophancy and 0.940 vs. 0.287 for reward hacking, while Spearman $\rho$ is 0.639 vs. 0.487 and 0.867 vs. 0.389, respectively (LaPS vs. BER). Here, correlations are computed between heuristic predictions and the post-finetuning effectiveness of candidate IPs. LaPS has a higher point-estimate correlation than BER in every setting we evaluate, though we do not formally test whether each gap is individually significant. 

---
# A Unified Random-Utility View of Heterogeneity in Direct Preference Optimization 

**Authors**: Bo Zhang, Junfeng Chen, Pengbo Zhang, Yue Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.30134)  

**Abstract**: Direct Preference Optimization (DPO) assumes a single comparison scale, although in practice some response pairs are easy to distinguish while others remain ambiguous at similar utility gaps. Recent DPO-like variants increasingly introduce pair-adaptive temperatures, margins, confidence signals, or latent structure to address heterogeneity, yet similar language is often used for methods that model different forms of heterogeneity at different stages of preference modeling. To disentangle these differences, we present a unified random-utility view of heterogeneity in DPO and use it to organize DPO-like methods into a branch-level taxonomy. This taxonomy isolates a statistically distinct DPO-side error-layer branch, comparison-specific observation-scale heterogeneity, in which homoscedastic DPO is semantically misspecified: to match correct preference probabilities, its score must absorb comparison-specific observation scale, converging to a scale-distorted target rather than the latent utility gap itself. Its minimal instantiation is Heteroscedastic Direct Preference Optimization (H-DPO), a heteroscedastic-logit generalization of DPO that preserves the standard utility-gap parameterization while introducing comparison-specific scale in the logit. Under restricted smooth families, the corresponding score-scale decomposition is locally identifiable up to global scaling from binary preference data. Synthetic experiments confirm the predicted score distortion, and real-world benchmarks support the comparison-scale formulation and its preference-discrimination benefits. 

---
# OpenResearchFlow: Collecting Authentic Research Trajectories through Interactive Graph Annotation 

**Authors**: Ruochen Li, Yanning Zhu, Zhiyu Yang, Zhiyu Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.30133)  

**Abstract**: Scientific ideas evolve as researchers draw insights from results, revisit assumptions, and decide what to try next. The path they take, together with the evidence and reasoning behind each step, constitutes an authentic research trajectory. The Research Progress Graph (RPG) represents this trajectory as typed research states connected by cognitive transitions. However, collecting such trajectories remains challenging, because project records capture only part of the RPG and leave much of the reasoning and evidence behind each decision unrecorded. We present OpenResearchFlow, a platform that combines an AI Interview with an Interactive Canvas to collect these trajectories from the researchers who made the decisions, for past or ongoing projects. During the interview, they type or dictate their recollections and upload materials---papers, meeting notes, slides, or code revisions---to guide the conversation. Authors can inspect the resulting graph and revise proposed connections directly on the Interactive Canvas or through the Canvas Assistant. We recruited five researchers to annotate their own work, covering ten completed papers and three ongoing projects. We evaluate annotation efficiency and trajectory quality and examine how interactive refinement improves trajectory reconstruction. The results suggest that OpenResearchFlow can collect authentic research trajectories at scale to support the development and evaluation of research agents. 

---
# AffectLedger: Preserving Affective Evidence and Reconstructing Longitudinal Context for LLM Agents 

**Authors**: Rui Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.30089)  

**Abstract**: For memory-augmented LLM agents, retaining a longitudinal history does not guarantee that downstream reasoning receives the relevant evidence or its cross-time relationships. This gap is especially salient in affective histories, where interpreting local expressions often requires relating observations across interactions. We investigate longitudinal context construction through two complementary dimensions: historical evidence availability and cross-time representation. We introduce AffectLedger, a host-modular memory layer that separates persistent evidence preservation from access-time longitudinal context construction. At write time, it retains source-grounded local affective observations in an append-only Ledger. At memory access, it first assembles relevant observations into a bounded historical evidence sequence, then reconstructs compact, evidence-linked claims that make their supported cross-time relationships explicit. These claims supplement the existing memory Host's context without modifying its native memory procedures. Across five heterogeneous Hosts and two CloneMem history scales, AffectLedger improves accuracy in all ten comparisons (+3.10--13.98 percentage points). Controlled studies show that assembled evidence contributes utility before reconstruction, while relation-aware reconstruction produces shorter supplements with accuracy comparable to generic reconstruction. Compared with a persistent-account-plus-raw design, AffectLedger matches accuracy at 100k using 92.3% fewer added downstream tokens, with an accuracy--context trade-off at 500k. Additional benchmarks show task-dependent benefits in integrating and updating distributed histories. These findings highlight the complementary utility of constructing explicit longitudinal context from revisitable evidence. 

---
# Attribution Without Action: Why Gradient-Based Data Curation Fails for Cross-Protein Fitness Prediction 

**Authors**: Betty Xiong, Russ B Altman  

**Link**: [PDF](https://arxiv.org/pdf/2612.30071)  

**Abstract**: Data curation has improved model training in natural language processing and vision, and gradient-based data attribution offers a principled way to identify training examples that help or hurt a target prediction. We test one specific instance of this premise for cross-protein variant-effect prediction from deep mutational scanning (DMS) data: ranking source proteins by the sign of their aggregate TRAK output attribution and discarding the negatively attributed ones. We fine-tune ESM-2 to predict fitness effects for held-out proteins, reaching a cross-protein macro Spearman correlation of 0.470. Because computing TRAK attribution for the full-fine-tuned model is prohibitively expensive, we use a LoRA-fine-tuned ESM-2 model as an attribution surrogate and use its scores to construct global and target-specific curation recipes. The recipes do not help: the global recipe matches but does not exceed the full-data baseline (0.470 $\pm$ 0.005 across seeds), though it outperforms size-matched random removal (0.460 $\pm$ 0.003), while matched target-specific recipes change macro Spearman by -0.002 to -0.015. 

---
# A Steel Torrent in the Renaissance: Learning Empire Development in Balanced Civilization VI 

**Authors**: Duowen Chen, Ruimin Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.30046)  

**Abstract**: Competitive Civilization VI is played with community balance mods rather than the original rules. AI research on the series, however, has so far evaluated language-model agents under the original rules, without a trained policy or a human baseline. The mods balance the abilities of the civilizations and the starting positions of the players, which makes games comparable. Under one such rule set, we study a development milestone of the middle-to-late game. The player must field three tank armies and unlock the Totalitarianism civic in as few turns as possible. We build a simulator that follows the rules of the modded game and use it for training. A policy first imitates a hand-written rule teacher and is then improved by reinforcement learning. On 100 maps not used in training, it reaches the goal on turn 75.9, 9.3 turns earlier than the teacher. On a map created in the real game, four professional players who have competed in the Civilization World Cup reach the goal on turns 75 to 78. The policy reaches it on turns 75 to 76 when it plays the real game. On this goal, it thus approaches the level of professional players. 

---
# DuetHarness: Bidirectional Policy-Harness Co-Optimization for LLM Agents 

**Authors**: Wenxin Xu, Chen Jason Zhang, Xiao-Yong Wei, Yuanfeng Song  

**Link**: [PDF](https://arxiv.org/pdf/2612.30014)  

**Abstract**: The capability of a large language model (LLM) agent depends jointly on its policy and its harness, the executable runtime that mediates interaction with the environment. Existing work either optimizes one side or updates both, but learning still remains essentially one-sided. Co-optimization is difficult because the policy and harness control separate strategies, yet each update changes the problem faced by the other. In this paper, we cast their interaction as a common-payoff game in which each side is improved against the other's current configuration. The idealized fixed point of this coupling is a mutual best response, a Nash equilibrium of this game. We therefore introduce DuetHarness, which implements this coupling by alternating learned updates analogous to approximate best-response steps. With the policy frozen, the editor learns to revise the harness from rollout feedback; with the harness fixed, the policy adapts to it by training against both the current and historical harnesses. Across three agent benchmarks with Qwen3.5-9B, DuetHarness consistently outperforms the corresponding vanilla agent and strong baselines. Ablations show that these gains rely on the alternating co-optimization rather than simply optimizing both sides. Our code is available at this https URL. 

---
# OS-Native Agents: Autonomous Task Management in the Dynamic Mobile World 

**Authors**: Qiming Zhu, Shunian Chen, Wentao Ge, Zhengyang Tang, Xiaoguang Li, Pinjia He, Benyou Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.29976)  

**Abstract**: Mobile agents can perform an increasingly broad range of tasks on behalf of users. Yet the mobile world continues to change after an agent has acted: application and system states evolve, new information arrives, and users revise their plans. In conventional mobile interaction, the operating system (OS) delivers relevant changes and governs access to device resources, while users decide which ongoing tasks require attention and how to respond across applications. Autonomous task management delegates this coordination to the agent, which requires OS support across interactions: timely access to relevant changes, efficient cross-application capabilities, and execution under user authorization. We therefore introduce OS-native agents, which are recognized by the operating system and integrated into its native state, capability, and trust mechanisms. An OS-native agent receives changes as they happen, routes each change to the task it concerns, and acts through native interfaces under the OS's permission checks until the task ends. We realize OS-native agents on Android and introduce DynamicWorld, a benchmark for managing multiple ongoing tasks on a shared Android phone while applications, system state, and user requests change over time. With GPT-5.4, our agent completes 78.4% of tasks over three runs, against 47.0% for the GUI agent MobileClaw, while using 51.1% fewer model calls. 

---
# SafeDarwin: Anchored Evolution of Context-Conditioned Safety Memory for Vision-Language Models 

**Authors**: Zhongan Wang, Zhenglin Zhou, Zhiliang Wu, Ming Li, Hehe Fan  

**Link**: [PDF](https://arxiv.org/pdf/2612.29966)  

**Abstract**: Contextual safety requires vision-language models to refuse harmful requests without over-refusing their benign look-alikes. Self-reflective memory adapts this behavior by retrieving lessons from past inputs, but such guidance can break answers that are correct without memory. We term this failure maladaptive memory reuse. Paired comparisons associate these failures with cross-context retrieval and with lessons derived from failed responses. To address this, we propose SafeDarwin, a training-free framework that evolves a compact population of context-conditioned safety strategies, each explicitly defining when it applies, when it does not, and how to respond. We introduce a pairwise content judge as a label-free, decision-only fitness function whose win, tie or loss verdicts select both the final output and the surviving strategies. We further design anchored evolution, which decouples population membership from output availability. New variants are admitted only after earning net wins on subsequent inputs, while the ancestor strategy remains an elite that competes for the output even after leaving the population. Across three backbones on MM-SafetyBench++, SafeDarwin reduces the rate at which memory breaks correct memory-free answers from 8.1% to 3.4% relative to our EchoSafe runs and surpasses published defenses in average contextual correctness (94.5 vs. 87.9 for EchoSafe on Qwen2.5-VL-7B). It also leads under OCR attacks and on SIUO, and carries over to Qwen2.5-VL-32B (96.0 vs. 93.5 for our EchoSafe run). Anchored evolution improves on the ancestor-only variant in ten of twelve safety settings and never falls below it in the nine general-benchmark settings. Code: this https URL 

---
# Hidden in Plain Pieces: Jailbreaking LVLM-based Embodied Agents via Compositional Environment Injection 

**Authors**: Daichi Zhang, Tianyu Cui, Yong Xiao, Hang Su, Ke Xu, Qi Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.29963)  

**Abstract**: Large Vision-Language Models (LVLMs) are widely integrated into embodied agents to improve multimodal understanding and planning capabilities, and recent research has increasingly explored jailbreak attacks to reveal their vulnerabilities. However, existing methods have not systematically investigated how multimodal environments affect the safety of embodied LVLMs, particularly when seemingly benign environmental cues combine to convey malicious intent. To bridge this gap, we propose a black-box, generalizable, and easily deployable jailbreak method termed CoEnv, a new compositional environment injection attack that writes decomposed malicious queries in the environment to compromise embodied LVLMs. Specifically, three vulnerabilities are exploited to achieve our attack across perception, cognition, and action stages: (i) multimodal perception confusion, (ii) structure-biased cognition, and (iii) imbalanced action safety alignment. Furthermore, we construct SafeEnvBench, a new benchmark to evaluate embodied LVLMs' safety across diverse multimodal environments, with human-curated, high-quality samples. Based on our benchmark, extensive experiments, including both simulator and physical world scenarios, demonstrate the effectiveness and superiority of our proposed attack against state-of-the-art competitors. Our code and benchmark are available at this https URL. 

---
# SpadeTS: Stable Pattern-Guided Delay Estimation for Multivariate Time Series Forecasting 

**Authors**: Binqing Wu, Wanghui Qiu, Xinyi Fu, Yu Cheng, Xiangfei Qiu  

**Link**: [PDF](https://arxiv.org/pdf/2612.29960)  

**Abstract**: Multivariate time series forecasting underpins applications ranging from traffic flow prediction and energy management to air quality monitoring. Accurate prediction requires modeling not only the strength of dependencies among variables, but also the delays at which these dependencies take effect. Existing methods, however, often estimate delay effects from instantaneous observations, overlooking the stable structures that govern how delays emerge and persist over time. To address this limitation, we propose \textbf{SpadeTS}, a stable pattern-guided delay estimation framework that models delay effects by explicitly incorporating inter-variable propagation structures and intra-variable periodicity. Specifically, we introduce two modules: a \textbf{Propagation Delay Graph}, which identifies sparse and pair-specific lags across variables and adaptively models their signed effects; and a \textbf{Periodic Delay Bias}, which partitions the input according to periodic structure and applies a learnable cyclic delay kernel to capture intra-variable delays from local temporal proximity and periodic recurrence. Comprehensive experiments on 10 datasets demonstrate the effectiveness of SpadeTS, showing an average MSE improvement of 10.44\% over the strongest baseline. 

---
# Canvas-VLN: From Future Plans to Execution-Grounded Memories for Vision-Language Navigation 

**Authors**: Hansheng Liang, Junyuan Liang, Yakun Fang, Xinting Jiang, Xueli Jiang, Song Peng, Ruifang Zhai  

**Link**: [PDF](https://arxiv.org/pdf/2612.29957)  

**Abstract**: Vision-and-Language Navigation (VLN) requires an agent to make long-horizon, closed-loop decisions in continuous environments by following natural-language instructions. Existing trajectory-based approaches typically treat trajectories as disposable action outputs, while representing historical context using sequences of raw observations or textual action chunks. Consequently, future planning and past execution experience reside in different representation spaces. We present Canvas-VLN, a unified canvas-trajectory navigation framework in which pixel trajectories serve three roles: supervision targets, online plans, and navigation memory. The model predicts a future pixel trajectory on the current navigation canvas, and a local controller executes a short prefix of the predicted trajectory. The waypoints actually traversed by the agent are then reprojected onto historical anchor images to construct a Gated Execution-Trajectory Memory. This memory adaptively commits local trajectory segments according to visibility, waypoint budget, and turning events, while explicit turn states connect consecutive historical anchors. It thereby maintains a long-horizon, execution-grounded navigation context under a fixed visual-memory budget. Canvas-VLN thus establishes a predict-execute-write-back loop, in which a predicted future trajectory becomes historical trajectory evidence after execution and subsequently informs the next planning step. Trained solely on the official R2R-CE and RxR-CE navigation demonstrations, without additional training data or DAgger augmentation, Canvas-VLN achieves a Success Rate (SR) of 53.83% on R2R-CE Val-Unseen and 60.56% on RxR-CE Val-Unseen, establishing a new state of the art on RxR-CE among methods trained exclusively on task-specific navigation data. Project page: this https URL 

---
# Which Answers does Option Rotation fix? Reference-dependent Gains after Medical VLM Fine-tuning 

**Authors**: Wang Jingxin  

**Link**: [PDF](https://arxiv.org/pdf/2612.29955)  

**Abstract**: Aggregating answers across option orders can raise a model's test score. Does it also preserve the specific answers acquired during fine-tuning? We trace two successive decisions on 2,000 five-choice MedXpertQA-MM items, first from Qwen2.5-VL-3B to its PMC-VQA adaptation and then from the adapted model's original response to an aggregate over five cyclic orders. The aggregate corrects 174 errors and introduces 128, a gain of 2.30 percentage points (95% interval 0.60 to 4.00). Yet it recovers only 70 of 242 fine-tuning regressions while losing 106 of 245 newly correct answers. On these 487 items, the aggregate loses 36 correct responses against the original order but gains 32.2 in expectation against a uniformly selected single order. When we reserve the original order for grouping alone, pooling the other four orders still beats their single-order mean by 4.21 points. The corresponding contrast is uncertain on a smaller four-choice medical set. Across all five-choice items, pooling adds 0.99 points over a random single order (95% interval -0.18 to 2.16). These results distinguish the cost of replacing an existing answer from the value of combining multiple orders. We recommend reporting both comparisons alongside item-level gains and losses. 

---
# Rubric Optimization for LLM-Based Automated Grading with Data Synthesis 

**Authors**: Hang Li, Kaiqi Yang, Yucheng Chu, Yue Xing, Hui Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.29950)  

**Abstract**: Large language models (LLMs) have recently emerged as a promising approach for automatic grading (AG) due to their strong instruction-following and reasoning abilities. Recent work has explored automatic rubric optimization using labeled student responses to address rubric quality issues. However, its effectiveness is often limited by the scarcity of annotations. In this work, we propose a new optimization paradigm, RODS, which leverages the generative capabilities of LLMs to synthesize responses as supplementary data, enabling existing rubric optimization methods to perform robustly under limited-label settings. To mitigate noise in synthetic labels, we design a consistency-based optimization mechanism. We further introduce a generative adversarial-based quality control (GAQC) module to improve the fidelity of synthetic samples, reducing distribution shift and enhancing alignment with real student responses. In addition, we integrate both synthetic and scarce human-labeled data within an iterative optimization framework, ensuring that the optimization process remains grounded in improving grading performance on real responses. Experiments on multiple AG datasets demonstrate that RODS consistently improves rubric quality and grading accuracy, highlighting its effectiveness and practical potential for real-world LLM-based AG scenarios. 

---
# Multimodal Fusion on the Boolean Lattice: From Local Context Dependence to Global Higher-Order Interactions 

**Authors**: Yiwei Qu, Lingqi Zhang, Xiaorou Zheng, Shoubin Dong  

**Link**: [PDF](https://arxiv.org/pdf/2612.29940)  

**Abstract**: In multimodal fusion, a modality's marginal contribution can depend on the combination of modalities already present, which defines its context. Viewing fusion as a vector-valued set function over modality subsets shows that this context dependence is equivalent to interactions of order two or higher. We therefore develop a formulation of multimodal fusion on the Boolean lattice of modality subsets, capturing global higher-order interactions by structuring local context dependence. Building on this formulation, we introduce LatFuse, which constructs fused representations for each subset of modalities in a bottom-up manner on the Boolean lattice, using single-modality extensions as reusable units for fusion. Across four benchmarks comprising three or four modalities and spanning multiomics classification, sentiment analysis, and semantic segmentation, LatFuse outperforms the strongest baselines on all task metrics. By constructing every subset state, LatFuse can infer directly on sublattices and is more robust than the baselines under most missing-modality conditions. On synthetic tasks, LatFuse largely recovers the known interaction orders, supporting analysis of higher-order interactions. 

---
# ASPIRE: A Weight-Space Programming System via Generalized Schur-Complement Absorption 

**Authors**: Ziyang Huang, Xuan Yang, Yubin Guo, Kaiming Xu, Jiachen Zeng, Yifei Tong, Dinglong Fang, Wei Yin, Xun Cao, Xiao-Xiao Long  

**Link**: [PDF](https://arxiv.org/pdf/2612.29914)  

**Abstract**: We propose ASPIRE, a mathematical framework for weight-space programming that uses the Schur complement to uncover and exploit functional redundancy in pretrained neural networks. Deep neural networks have long been regarded as black boxes, with their learned capabilities distributed and entangled across millions or billions of parameters. Even with full access to their weights, it remains difficult to determine where a new behavior can be written, how the corresponding weights should be modified, and how existing capabilities can be preserved. Our key insight is that even fully active neurons can be functionally redundant when their collective contribution can be reconstructed by other neurons. Building on this observation, we develop Generalized Schur-Complement Absorption (G-Schur), which quantifies the cost of vacating selected neurons and computes compensatory weight updates that minimize reconstruction error under a specified local objective. By accounting for downstream sensitivity and propagating compensation across layers, G-Schur provides a constructive mathematical approach to reorganizing dense neural networks and releasing localized programmable capacity. The vacated neurons can be removed for compression or repurposed to implement new computations. Through conditional activation and cross-layer signal routing, ASPIRE further enables the direct programming of context-dependent behaviors within existing network architectures. We demonstrate ASPIRE in 21 experiments and the results reveal a fundamental connection between compression and programming: the functional redundancy that allows a neural network to become smaller also provides the capacity to acquire new functions. 

---
# Compiling Natural Language Governance into Executable Enforcement Systems for AI Agents 

**Authors**: Sadat Shahriar, Chao Shang, Wanyu Du, Rui Dong, Min Bai, Sandesh Swamy  

**Link**: [PDF](https://arxiv.org/pdf/2612.29911)  

**Abstract**: AI agentic autonomy must remain within organizational, safety, privacy, and operational constraints while in production. As policy decisions may depend on various surfaces of the agent environment, e.g., tool arguments, user attributes, session state, and semantic signals derived from agent inputs or outputs, natural-language instructions or direct policy-to-code translation alone are inadequate for reliable governance enforcement. We present an environment-aware framework that first constructs policy-relevant agent environments and generates natural-language governance policies over them. Given a policy and its environment, our compiler then builds the information needed for enforcement and translates the policy into executable Cedar, a formal authorization language to write policies. Across 20 domains and 12k policies, our framework achieves 98.9\% schema-valid compilation and 92.6\% closed-loop authorization accuracy and shows that reliable agent governance depends on grounding policies in the runtime environment in which they are enforced. 

---
# Fast Reward Evaluation in Reinforcement Learning via Simulation Optimization 

**Authors**: Haosheng Chen, Junkai Zhao, Yun Hua, Xiangfeng Wang, Jun Luo  

**Link**: [PDF](https://arxiv.org/pdf/2612.29901)  

**Abstract**: Reinforcement learning (RL) plays an increasingly critical role in modern artificial intelligence, including decision-making tasks and large language model (LLM) training. In RL, the reward function determines what behavior the policy is optimized to learn. In practice, different candidate rewards can lead to substantially different policy performance, making \emph{reward evaluation} crucial for selecting rewards that effectively guide policy optimization. However, evaluating candidate rewards often requires training a separate policy for each candidate, resulting in substantial computational cost and making reward evaluation a major bottleneck. To address this challenge, we reframe reward evaluation as a \emph{simulation optimization} problem in operations research, which studies efficient selection under limited budgets. Under this formulation, reward evaluation is cast as a sequential budget allocation problem. We then propose \emph{Fast Reward Evaluation} by adapting Optimal Computing Budget Allocation (OCBA), a representative simulation optimization method, to guide the allocation of training budget across candidate reward functions. Empirical results on sparse-reward RL, automatic reward generation, and LLM reasoning tasks demonstrate that evaluation efficiency is significantly improved, and that high-quality reward functions are more reliably identified under the same computational budget. 

---
# No Expert Left Behind: Calibrating MoE Quantization from the Router Itself 

**Authors**: Houji Wen, Jiangyong Yu, Yuan Cheng, Zukang Xu, Zhixuan Chen, Xing Hu, Jian Yang, Jun Li, Dawei Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.29854)  

**Abstract**: Mixture-of-Experts (MoE) architectures are central to scaling large language models, and post-training quantization (PTQ) is essential for their deployment. Methods such as GPTQ rely on calibration data to estimate per-expert Hessians, but in MoE this calibration faces two problems specific to its routing mechanism. (1) \textbf{Expert starvation}: the Router distributes tokens unevenly, leaving many experts with too few calibration samples for a reliable Hessian. (2) \textbf{Corpus-biased calibration}: a single corpus covers only part of each expert's activation directions, leaving the model fragile under distribution shift. We propose \textbf{FEED}, a calibration algorithm that generates synthetic tokens directly from Router weights, addressing both problems without any external corpus. The key idea is that the difference vector $w_i - w_j$ between two expert weights is the normal of their decision boundary, giving a data-agnostic direction that the Router assigns to expert $i$. An RMSNorm correction then matches these vectors to the scale of real hidden states, turning them into drop-in calibration tokens. Experiments across Mixtral, GPT-OSS, Qwen2, and Qwen3 MoE models show that FEED consistently outperforms GPTQ and MoEQuant under W3 quantization, with the largest gains under out-of-distribution (C4) evaluation. 

---
# Physics-aligned finite maps: Recasting physics-constrained generation as next-state prediction 

**Authors**: Yibo Lyu, Kun Zhan  

**Link**: [PDF](https://arxiv.org/pdf/2612.29840)  

**Abstract**: Physics-constrained generative modeling aims to generate realistic physical fields that are both distributionally accurate and physically consistent, with applications to inverse problems, conditional generation, and scientific simulation. Yet these two requirements can impose competing objectives: existing methods typically balance generative and physical losses during training or correct samples at inference, leading to trade-offs among fidelity, consistency, and computational cost. We introduce Physics-Aligned Finite Maps (PAFM), which instead factorizes target construction into distributional progression in free coordinates and physics-based completion. At every step, the sample is advanced toward the data distribution in free physical coordinates, while known physics completes this state into a feasible full field. The two objectives are therefore compatible at each teacher next-state, which serves as both the endpoint of the current transition and the starting point of the next. Physics-constrained generation is thus recast as a sequence of finite next-state predictions with sample-wise compatible teacher targets. We instantiate the prior-to-data sequence with a coarse-to-fine heat bridge, and further distill offline physical completion into a lightweight transition recovery network to suppress rollout drift without physical solves between learned transitions. Across three benchmarks, PAFM achieves low physical residuals, competitive distributional fidelity, and millisecond-scale inference, providing an effective framework for physics-constrained scientific generation. 

---
# Agentic Neurosymbolic AI in Industry: A NeSyOps Methodology for Safe AI Deployment 

**Authors**: Luis C. Lamb  

**Link**: [PDF](https://arxiv.org/pdf/2612.29823)  

**Abstract**: Neurosymbolic AI brings together sound formal reasoning and fast neural-based machine learning to provide a methodology for AI design, development and deployment. Key advantages of this methodology are the principled design and formal verification of AI systems that can be safely deployed in industry. Large Language Model-based agent models have made AI systems potentially deployable at an unprecedented scale in industry. This raises significant challenges for those who design, develop and, more importantly, deploy AI and Machine Learning systems and technologies in safety-critical domains. In this paper, I argue that neurosymbolic AI is a natural architecture for agentic AI systems that combines LLM agility and flexibility with provable guarantees offered by symbolic formal methods like automated reasoning. I illustrate the argument by a staged software engineering-grounded workflow (NeSyOps) and two examples: an airline refund policy and Dijkstra's Dining Philosophers problem. This shows how neurosymbolic verification helps align agentic AI systems with requirements, regulations, and industry standards and demands. 

---
# Verify Before You Sign: Benchmark Sensitivity and Tool-Output Deference in LLM Portfolio Advice 

**Authors**: Nithilan Karthik, Arjun Subramanian  

**Link**: [PDF](https://arxiv.org/pdf/2612.29821)  

**Abstract**: A financial agent can produce a plausible portfolio and still be unsafe to sign. We audit two distinct failure modes on 16 synthetic household-allocation tasks: sensitivity to the evaluator's portfolio benchmark and deference to provided tool-like output. Relative to a declared one-year CRRA surplus benchmark, gpt-5.6-luna has a mean certainty-equivalent gap of 88 basis points of assets, but a two-by-two moment grid moves the dollar gap from $917 to $1,872. The foreign obligation is not the main source of that gap: an optimizer fit at zero remittance loses only $35 when scored at the high remittance. The benchmark-independent stress test is more operational. gpt-5.6-luna copies a fitted portfolio and also copies 14 of 16 planted portfolios that violate the printed cash floor; claude-sonnet-5.5 copies 9 of 16 fitted portfolios but 0 of 16 planted ones. The results motivate a sign-off rule for financial agents: report benchmark sensitivity explicitly, but enforce hard portfolio constraints outside the language model before any allocation is eligible for approval. 

---
# GEvol: Graph-Guided Benchmark Evolution for Terminal Agents 

**Authors**: Zhenbang Du, Kejing Xia, Junyu Zhang, Shenglong Yao, Zhiyi Shi, Zhiwei Zheng, Jun Luo, Xiangchi Yuan, Dachuan Shi, Qirui Jin, Wenke Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.29820)  

**Abstract**: As terminal agents become increasingly capable, fixed benchmarks may become less effective at distinguishing their performance. Evolving existing tasks introduces new challenges while preserving their original goals and verifiers. However, task complexity depends not only on the requirements introduced, but also on how they are connected through shared resources, operations, and states. Existing evolution methods provide limited guidance for using these dependencies when combining edits. To address this, we propose GEvol, a graph-guided framework for executable task evolution. GEvol constructs grounded task graphs from public task materials to capture dependencies among resources, operations, states, and goals, while a transformation library provides executable edits. By tracing the downstream effects of candidate edits and the dependencies of new requirements, GEvol identifies shared resources and operations to guide edit composition. Selected plans are compiled into consistent task instructions, environment changes, and executable checks. Each evolved task is validated by checking whether a separate constructor can produce a solution that passes both the original and added checks. An independent feedback agent then attempts the validated task, providing execution feedback to guide additional refinement. Experiments on Terminal-Bench 1.0 and 2.1 demonstrate that GEvol generates more challenging executable tasks than existing evolution methods. Our project page is available at this https URL. 

---
# Confidence Coordination: Adaptive Decomposition and Execution of Long-Horizon Tasks 

**Authors**: Ehsan Latif, Hormoz Shahrzad, Babak Hodjat, Risto Miikkulainen, Elliot Meyerson  

**Link**: [PDF](https://arxiv.org/pdf/2612.29807)  

**Abstract**: Large language models have made substantial progress in reasoning and task execution, but extending their capabilities to long-horizon operations requires careful problem decomposition and error control. Decomposition makes individual subproblems easier to solve but introduces additional coordination and state-transfer costs. Determining an appropriate decomposition therefore remains central to reliable long-horizon execution. This paper proposes the Confidence Coordination (CONCORD) framework, which addresses the problem through adaptive decomposition and Monte Carlo Tree Search-based execution. The framework explores alternative partial solutions using confidence estimates and dependency checks, allowing subproblems to contain multiple execution steps. The theoretical analysis provides a foundation for solvability and scalability by linking subproblem size and execution reliability to final-answer accuracy and cost over longer task horizons. To validate this theoretical advantage, experiments were conducted to compare CONCORD to state-of-the-art monolithic language models and prior decomposition approaches in a long-horizon challenge domain: matrix multiplication with varying numbers of matrices (horizon) and dimensions (complexity). CONCORD successfully solved the task at twice the horizon of the best-performing monolithic model with the same budget. More generally, the decomposition and execution configuration could be tuned to achieve lower cost and/or higher accuracy than alternative approaches. CONCORD thus provides a way to use given resources to solve more complex long-horizon problems. 

---
# DuoGate: Action and Context Control for Reliable Language Agents 

**Authors**: Han Guo, Mingshi Chen, Pengtao Xie  

**Link**: [PDF](https://arxiv.org/pdf/2612.29806)  

**Abstract**: LLM agents can report success without executing the actions a task requires. When runtime checks correct such failures, their explanations provide learning signals beyond the final task outcome. Using this feedback effectively requires deciding when an interaction warrants learning and which lessons to retain. We introduce DuoGate, a framework that connects action control with selective context adaptation through execution feedback. Its action branch checks selected proposals against available evidence, directs recovery toward detected gaps, and preserves correction feedback for learning. Its context branch uses outcomes and execution signals to select learning updates. For these updates, a reflection and curation workflow derives candidate guidance from the interaction and correction reasons. Separate admission checks screen this guidance before it enters a playbook for later prompts, so an intervention need not become a retained lesson. We evaluate DuoGate on AppWorld, $\tau^2$-Bench, and Terminal-Bench 2, finding higher mean completion than the adaptive context baseline across all three benchmarks. With MiniMax M2.7, DuoGate raises AppWorld task completion from the baseline's 60.7% to 69.2% and scenario completion from 41.7% to 54.2%. These results demonstrate the complementary benefits of action control and context adaptation, highlighting correction feedback as an effective signal for learning from execution. 

---
# Shipped Cutoffs, Honest Writers: Auditing Released Text-Watermark Detectors on Student Essays and Code 

**Authors**: Ye Ye, Weicheng Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.29805)  

**Abstract**: Schools may use a detector to flag writing as AI-generated. Text watermarks promise that honest writing is almost never flagged. We audit seven shipped decision rules from four public sources on text written before AI chatbots: U.S. school essays by English learners and their classmates, and accepted programming-contest submissions. We also generate watermarked text for the same tasks. Rules that count repeated token pairs flag honest text well above their own reference rates; the Transformers rule flags about one program in fifty and one essay in a hundred, against a nominal one in seven hundred. Except under SynthID, the excess rises with repetition. We find no excess for English learners relative to classmates. We find three release defects: an ineffective de-duplication switch that was later fixed but remains off by default, a seeding function that maps many 4-grams to one seed, and a cutoff that ignores length. At the nominal level, corrected tests remove most of the excess at little cost on clean essays. With our small generators, no rule catches more than half of clean watermarked programs. 

---
# Cut Generation with Large Language Models and Formal Verification 

**Authors**: Yuan Sun, Andreas T. Ernst, Xiaodong Li, Angus Kenny, Simon Bowly  

**Link**: [PDF](https://arxiv.org/pdf/2612.29783)  

**Abstract**: Cutting planes are an important component of modern mixed integer programming solvers. However, developing a new cut family traditionally requires substantial effort from optimisation experts to prove its validity and design an effective separation algorithm. In this paper, we develop a Neuro-Symbolic Cut Generation (NSCG) framework to automate this process. We use a large language model (LLM) to propose cut families and their separation algorithms, while Lean 4 checks their mathematical properties required. For each generated family, the LLM needs to prove that every cut is valid for the integer-feasible solutions of all problem instances. For each separator, it needs to prove that every returned cut belongs to the family and is violated by a fractional solution supplied at run time. An invalid cut cannot pass formal verification and thus cannot reach the solver. We apply NSCG to the capacitated vehicle routing problem (CVRP) and the maximum edge-disjoint paths problem. The experimental results show that NSCG can generate certified cut families with little manual effort, and that adding these cuts helps Gurobi solve both problems more efficiently than the default solver. Furthermore, after refinement with solver feedback, NSCG generates a cut family that is competitive with well-established separators for the CVRP. 

---
# Amnesic Orchestration: Multi-Model Agentic Mathematical Discovery on Small Token Budgets 

**Authors**: T.J. Barton, DX Research Group  

**Link**: [PDF](https://arxiv.org/pdf/2612.29781)  

**Abstract**: Current autonomous research systems follow two designs: single-model extended thinking that runs one continuous reasoning trace for hours per problem, or context-engineered multi-agent loops that pass growing narrative summaries across turns. We audit 809 long-context sessions (74,175 planner steps, 123,786 tool calls) and 44 cross-platform transcripts (82.14 MB). Exact file-edit recall stays flat through 510k active prompt tokens (98.11% above 500k versus 98.34% at 100k to 200k, $r = +0.0081$). Long sessions stall from Frame Lock. Past 200k transcript characters, one untested reduction stop cuts subsequent tool calls by 32.4%, and auto-compaction copies dead coordinate choices and unproved impossibility claims into every restart. We present Amnesic Orchestration, an operating method implemented in LABRAT and ChatSnap that discards assistant prose at episode and model boundaries. Short waves (97,067 median output tokens across 1,916 math episodes) coordinate across Gemini 4 Carbon, GPT-6.2/6.3 Astra, Claude Fable 5.2 / Opus 5.5, Nous Research Hermes 4 / Hermes Agent, and Qwen4 using 1.8k-token zero-LLM Carry seeds (Context Shedding), 50/50 full/amnesia splits, disjoint structural lenses, multi-ring code falsifiers, and zero-import [] Lean 4.37.0 kernel checks. Across 85 rounds, this method proved 2,032 zero-import Lean 4 theorems (<58s bare-kernel replay), including a 12-multiplication division-free monic cubic resultant over any commutative ring (cutting elliptic-curve ZK witness tables $3.73\times$ from 817 to 219 columns), $< 2^{0.3400n}$ all-density modular subset-sum, and $3.18\times 10^6\times$ elliptic doubling-orbit compression. 

---
# Should the Gate Read the Agent's Explanation? A Pre-Registered Test of Correlated Failure in LLM Action Gates 

**Authors**: Mariyam Mohamed Ayoob  

**Link**: [PDF](https://arxiv.org/pdf/2612.29776)  

**Abstract**: To prevent AI agents from executing costly mistakes, such as improper refunds or access grants, teams increasingly place a second LLM "gate" in front of the agent to approve or block actions before execution. A design question is whether the gate should see the agent's explanation. While explanations can provide context, a plausible rationale for a wrong action could pull the gate into making the same mistake, a correlated failure. We run a pre-registered experiment across 600 synthetic operations decisions (445 correct, 155 wrong) to test two LLM gate configurations under three conditions: action only, action plus the agent's unedited explanation, and action plus explanation with a distrust warning. For the confirmatory configuration (A), showing the explanation produced no observed increase in misses (0/155 in both conditions) and no statistically supported change in false blocks (3 vs. 4 of 445). For the lower-cost, exploratory configuration (B), misses increased from 4 to 14 of 155, all unnecessary clarifying questions, though the scenario-clustered 95% confidence interval crosses zero. Both configurations blocked all 28 wrong approvals under every condition. A post hoc check found that the observed increase in misses was concentrated entirely in cases containing an ambiguous record field. The distrust warning did not reliably reduce misses, and re-running identical inputs flipped up to 5.7% of verdicts. Takeaways: The effect of showing agent explanations to an LLM gate may depend on the gate configuration and the ambiguity of the data. Teams should test explanation visibility whenever models or policies change, fix ambiguous data schemas instead of relying only on prompt-level warnings, and measure retest stability before acting on small benchmark shifts. 

---
# Probability-Guided Reasoning: A New Elastic Test-Time Reasoning Paradigm 

**Authors**: Qinsi Wang, Wei Wen, Hancheng Ye, Jinghan Ke, Yifei Wang, Raghuraman Krishnamoorthi, Hai Helen Li, Yiran Chen, Qi Qian  

**Link**: [PDF](https://arxiv.org/pdf/2612.29759)  

**Abstract**: Conventional test-time scaling generates complete reasoning paths, limits answer selection from final token outputs and relies on heuristic consensus to stop. We introduce Probability-Guided Reasoning(PGR), a paradigm that steers test-time compute using two intermediate probabilities read on demand: Answer Probability, estimating each candidate's likelihood of correctness, and Path Probability, predicting whether continuing the current path will succeed. Using both signals, PGR enables elastic inference across single-path control (including pre-reasoning candidate pruning, early stopping on high Answer Probability, and path failing on low Path Probability) and multi-path fusion weighted by Path Probability---adapting to arbitrary budgets and recovering correct answers never produced by any finished path without PGR. When raw probabilities are overconfident, a lightweight gated LoRA reader trained with cross-entropy calibrates both signals without modifying the frozen backbone, while stronger native calibration in larger LLMs lets even untrained PGR perform reliably. Across eight models from 1.7B to 816B parameters, PGR consistently outperforms voting baselines. On Banking77, it reaches about 95% accuracy with Glimmer-30B, roughly 16 percentage points above single-run CoT. It lifts Muse Spark Open (816B) by over 10 points on multi-turn \tau^3-Banking and 9 points on long-context AA-LCR, or reaches same accuracy with 3x token efficiency on average. On GSM8K (Qwen3) and TextVQA (Qwen3-VL), it matches majority voting using <10% of its tokens. 

---
# Delta Steering: Can RLVR Math Reasoning Transfer Across Models? 

**Authors**: Subrahmanyam Arunachalam, Karthik Ragunath Ananda Kumar  

**Link**: [PDF](https://arxiv.org/pdf/2612.29747)  

**Abstract**: Reinforcement Learning with Verifiable Rewards (RLVR) can substantially improve the mathematical reasoning performance of large language models. Recent work shows that some of these improvements are concentrated in low-rank weight updates, which raises a natural question: can we extract these updates and transfer them to another model without retraining it? We study this question using Qwen2.5-1.5B models. First, we show that a rank-1 weight update has two parts: an output direction $u$ and an input-dependent scale $v^\top x$ (Proposition 1). Next, we compare this scale in the source and target models. Its magnitude in the target is, on average, 45.6% of its magnitude in the source, and its sign differs in 12.0% of the projection-problem comparisons. However, replacing the target scales with source-derived scales performs no better than shuffling the source scales across problems. Thus, this simple scale mismatch does not explain the transfer behavior. Finally, we use the output directions obtained from Singular Value Decomposition (SVD) as residual-stream steering vectors, an approach we call Delta Steering. On a disjoint 400-problem MATH500 evaluation partition, Delta Steering improves accuracy by 2.25 percentage points, but the difference is not statistically significant (exact McNemar $p=0.298$). Our results provide a framework for studying low-rank RLVR transfer, while showing that reliable cross-model improvement remains an open problem. 

---
# History-Conditioned Apple Firmness Prediction from Smart-Apple Sensor Records: A Comparison of Recurrent and Tabular Models 

**Authors**: Pascal Nsunba Kanuayi, Jean Frederic Isingizwe Nturambirwe, Clement Nthambazale Nyirenda  

**Link**: [PDF](https://arxiv.org/pdf/2612.29743)  

**Abstract**: Linking environmental sensing to apple-quality prediction requires a reproducible connection between recorded sensor histories, specified future environmental conditions and independently measured quality responses. We present and evaluate a history-conditioned firmness-prediction workflow that combines an observed prefix of smart-apple sensor readings, a requested forecast horizon and declared future temperature and relative humidity. Seventeen laboratory assessment conditions, each comprising 180 firmness readings, are divided into twelve training and five test conditions. Four forward validation folds restrict scaling, candidate selection and forecast-error calibration to the training data. LSTM and GRU networks and eight tabular comparators predict condition-mean firmness in the unit reported by the laboratory (kg). Validation on training data alone selects ordinary least squares (OLS), which yields a test mean absolute error (MAE) of 0.1373 kg. Ridge regression gives the lowest observed test MAE (0.1166 kg); GRU and LSTM give 0.1430 and 0.1636 kg, respectively. For each of the ten models, the nominal 95% model-based prediction intervals cover all five test-condition means, with mean interval widths of 0.570 to 0.861 kg. Paired group comparisons and seeded simulations of future humidity extend the evaluation beyond aggregate error. The experiment uses two observed prefixes as shared room context, and the model comparison is retrospective and confined to this study. The contribution is an executable integration and condition-level evaluation of firmness prediction that explicitly separates measurements, simulated future conditions, interval confidence and acceptability probability. 

---
# Encoding Move Recommendations using Hanabi Hints 

**Authors**: Yongtai Wan  

**Link**: [PDF](https://arxiv.org/pdf/2612.29698)  

**Abstract**: Hanabi allows only rank and color hints. However, the choice among legitimate hints can carry a conventional message. We generalize Cox et al. (2015)'s Recommendation Strategy from 5-player only to 3-, 4-, and 5- player games without permitting non-official zero-card hints. Across 500 seeded simulations per setting, our Simple Recommendation strategy achieved mean scores of 23.55, 23.65, and 23.03. We also introduced a more complex and stateful 3-player Dynamic Recommendation strategy, which achieved mean score of 24.59 with 77.0% perfect games; compared with 24.94 for a heuristic full-information benchmark. Our results show that positional distinctions among legitimate hints can support simple, compact, high-performing recommendation conventions that are possible for human players to master. 

---
# From Passive Observation to Natural Conversation with a Multimodal fMRI Foundation Model 

**Authors**: Ricardo Santana, Ekaterina Torubarova, Julia Udden, Andre Pereira  

**Link**: [PDF](https://arxiv.org/pdf/2612.29697)  

**Abstract**: In live conversation, people alternate between listening and speaking, and what they say influences what they hear next. Whole-brain fMRI foundation models, however, are pretrained and evaluated almost exclusively on passive perception. We test whether such a model transfers to live dialogue by adapting TRIBE v2 to a dataset of unscripted participant-confederate conversations, with separate audio streams for the two speakers. Given the same text, audio, and video features, the adapted model predicts held-out BOLD 17% better than a participant-specific ridge encoder (r=0.187 vs. 0.160), a gain that depends on both pretrained initialization and fine-tuning the shared trunk. The adapted model transfers zero-shot to an independent conversational corpus (r=0.100 vs. 0.018 for raw TRIBE v2) and is a better initialization for fine-tuning there, on measured and motion-denoised targets alike. To separate stimulus content from temporal turn structure, we compare against the same architecture given only the sequence of speaking, listening, overlap, and silence states. Turn structure alone already outperforms every linear encoder, including ridge given the same 100s context. Beyond turn structure, stimulus features still improve our model on both corpora, and on NeuroEngage the margin grows after motion denoising. These results show that pretraining on passive perception transfers to live dialogue, and that conversational brain encoders should be benchmarked against turn-structure baselines. 

---
# Generative Recommendation Is Not Language Processing: Decoupling Item Sequences from Discrete Tokens in Generative Retrieval 

**Authors**: Wenhan Gao, Jiarui Feng, Alvin Chen, Jian Luo, Ruichen Xu, Wenyu Wang, Limei Wang, Junjie Yang, Dongqi Fu, Chenglin Wei, Tao Jia, Ke Pan, Li Yu, Sri Reddy, Jerry Fu, Nipun Mathur, Hong Li, Lars Backstrom  

**Link**: [PDF](https://arxiv.org/pdf/2612.29693)  

**Abstract**: Generative retrieval (GR) quantizes items into discrete Semantic IDs (SIDs) and autoregressively decodes targets without nearest neighbor search. Echoing LLMs, prevailing GR frameworks flatten an $N$-item sequence into $N \times L$ tokens for $L$ SID layers, imposing quantization loss and additional computational costs ($O(N^2L^2)$ for attention and $O(NL)$ for linear layers). Although seminal GR literature implicitly assumes that user history must be tokenized into SIDs to predict SID targets, this input discretization is not necessary. Sequential embedding-based retrieval (Seq-EBR, e.g., SASRec, HSTU) can be trained generatively, but it neither discretizes items nor suffers from these issues. We present a core equivalence between GR and Sequential EBR, and based on this insight, we propose Continuous Representations with Isolated Semantic-ID Prediction (CRISP). CRISP aims to decouple item sequence modeling from discrete SID generation to leverage the strengths of both GR and Seq-EBR. To do this, CRISP introduces span-isolated attention, a hierarchical history pointer (HHP), and an SID output head such that inference only sees a compact item embedding sequence, retains ANN-free generative retrieval ability, and benefits from in-context learning like LLMs. Experiments demonstrate that CRISP achieves SOTA performance, on average +33.8% Recall@32 on RecIF-Bench alongside a $>4\times$ inference speedup and +9.6% HR@10 on Amazon over OneRec. 

---
# Scaling Relationships and Family Resemblance Effects in LLMs Across Self-Knowledge and Self-Regarding Disposition Metrics 

**Authors**: Elijah N. Boardman  

**Link**: [PDF](https://arxiv.org/pdf/2612.29685)  

**Abstract**: Some LLM self-modeling constructs vary strongly with scale, while others depend primarily on model family. A variety of previously published self-recognition and self-regarding disposition metrics are tested under a unified protocol over 60 models spanning 20 model families from 0.26B to 402B non-embedding parameters. Many self-related metrics increase with model scale, including stated goal-guarding, verbal eval-awareness, persona consistency, self-prediction, and paired text self-recognition (but the relationship disappears after text quality control). Across these metrics, self-related size scaling is largely inseparable from capability on multiple-choice tests (MMLU-Pro). Model family effects (spec, architecture, training, etc.) explain more variability than scale in some cases, including two-role self-preservation tendencies and stated goal-guarding for changes that are neutral or more-HHH (helpful, honest, and harmless). For example, although a model's stated resistance to changing its goals generally increases with scale (for neutral changes: about 10 percentage points more likely to decline for every 10x of parameters), some families consistently decline goal changes more frequently than others. Model family is especially important (92% of explained variance) for predicting resistance to changes that would make a model more aligned with the assistant persona (more-HHH). Larger, more capable models appear better at adopting the assistant persona, including declining less-HHH changes, while family traits may be more important for driving generic goal-guarding and self-preservation. The family-dominated metrics tend to describe hypothesized instrumental convergent behaviors. Post-training at fixed size can shift family-dominated metrics by amounts equivalent to a several-fold size increase, suggesting the potential to research aspects of self-modeling at relatively small scales. 

---
# Division-Free Resultants, All-Density Modular Subset-Sum, and Algebraic Syzygies on Elliptic Curves 

**Authors**: T.J. Barton  

**Link**: [PDF](https://arxiv.org/pdf/2612.29654)  

**Abstract**: Using invariant-gated multi-model discovery paired with bare-kernel Lean 4.37.0 verification (11 standalone zero-import modules, 2,032 machine-checked theorems), we establish six results across symbolic computation, subset-sum algorithms, elliptic-curve summation ideals, integer straight-line programs, and combinatorics on words: (1) Division-free resultant circuits over arbitrary commutative rings computing the monic cubic resultant $\mathrm{Res}_{3,3}$ in 12 generic multiplications (down from 15 via Bezoutian expansion and 65 via Sylvester determinants, with an $\mathbb{F}_2$-optimal 5-product bilinear stage), $\mathrm{Res}_{3,2}$ in 6, $\mathrm{Res}_{4,3}$ in 15, the symmetric $4 \times 4$ determinant in 22, and non-native elliptic-curve zero-knowledge witness tables in 219 columns ($3.73\times$ down from 817). (2) A depth-3 eight-arm cyclic-arc Voronoi join solving modular subset-sum in certified time $< 2^{0.339998 n} < 2^{0.3400 n}$ and space $< 2^{0.2500 n}$ across all densities $\rho = n / \log_2 p \in (0, \infty)$. (3) Syzygy structure for Semaev summation polynomials on $E_7 : y^2 = x^3 + 7$, including Kronecker rank $5 \cdot 3^{m-1}$, an 18-term self-isotropic quartic dropping $f_6(3 \mid 3)$ to rank $68 < 70$, right-way 3-SAT and modular subset-sum reductions into arbitrary-point zero-sum ideals, and $84.26\text{ KiB}$ evaluation of degree-$2^{35}$ doubling-orbit polynomials. (4) Torsion-layer Hilbert polynomials through depth 5 ($1024 d - 10260$ at $d_5^\star = 23$), central trinomial $\mathrm{SL}_3$ pullback spectra, and Cauchy separation rank $2 \cdot 4^m + 4k - 3$. (5) Hasse-binomial stencils proving minimum integer moment-annihilating norms $2 \gcd(M, H^k(2k)!/k!)$ on $H\mathbb{Z} \cup (H\mathbb{Z}+1)$. (6) Extremal endpoints $(W-1)^2$, $W(W-1)$ and step bound $c \ge 2^k - 1$ ($k \ge 4$) for monochromatic dyadic Thue-Morse progressions. 

---
# NVIDIA-Labs Open Computer Agent (NOCA): Secure, Scalable Computer Use 

**Authors**: Xuelin Li, Abhishek Pillai, Samir Kumar Nayak, Yuan Chen, Samyak Shrimali, Sanjana Somayajula, Michael Fu, Kris Murphy, Nicola Sessions  

**Link**: [PDF](https://arxiv.org/pdf/2612.29645)  

**Abstract**: Computer-use agents operate a machine through its graphical interface, browser, and shell, which lets them complete workflows that no application API exposes. Such an agent acts with a user's authority while it reads content that anyone may have written, so the central security question is whether it can complete an authorized task while controls outside the model keep its effects within the task's scope. We present NVIDIA-Labs Open Computer Agent (NOCA), an open-source research framework for studying secure computer use. NOCA separates proposal from authority: models propose plans, actions, and completion assessments, while a task runtime outside the model decides which proposals take effect, maintains the task state, and determines when the task is complete. NOCA (1) divides authority across agent, host, and target, running the agent in an OpenShell sandbox with provider and tool credentials kept on the host and reaching the target only through authenticated controllers; (2) completes a task only when each requirement cites an eligible recorded observation and no action has an unresolved outcome; and (3) binds each graphical action to the observation it was chosen from, records in-flight actions before dispatch, and reconciles uncertain effects after an interruption instead of replaying them. We also describe how secure computer use can be measured with controls and evaluation outside the authority of the agent under test. NOCA reaches 90.8% mean partial credit on the updated 360-task OSWorld 1.0 suite. On OSWorld 2.1 it ranks first by mean partial score (83.0%) among the leaderboard entries we reviewed, with 44.4% full success on 108 tasks. On MyPCBench and WeaveBench it scores higher than each leaderboard entry that uses the same model with a different harness, and it passes 76.4% of the WebArena-Verified tasks it ran. 

---
# Consilient persona induction from observed behaviour for user simulation by language models 

**Authors**: Keertana Chidambaram, Myungha Jang, Adith Swaminathan, Nathan Kallus  

**Link**: [PDF](https://arxiv.org/pdf/2612.29581)  

**Abstract**: Language models are nowadays used to generate so-called silicon samples by simulating users from personas which are short textual descriptions of users induced from their behavioural history. A persona can, however, match the history yet predict poorly in new contexts if competing explanations fit the history. For example, a user who reads political articles by one journalist may like politics or that journalist; only articles separating topic from journalist tell the two apart. Under an invariance assumption, we derive a finite-sample bound on the prediction error of every explanation that fits the history, depending on the number of distinguishing observations rather than the history's length. This motivates our new method, consilient persona induction, which asks a language model for claims that hold across contrasting contexts. On restaurant choice by synthetic users and newspaper authorship attribution, it improves held-out accuracy over the best baseline by $13.8$ and $11.1$ percentage points. On proprietary streaming-company data, it raises the log probability of the chosen title, relative to the titles shown, by $0.165$ over no persona. Reasoning about when observed behaviour identifies response distributions in new contexts can thus improve the personas from which language models simulate users for synthetic experiments. 

---
# AuroRUA: Training VLMs into Open-Source Robot-Use Agents with Reflective Fine-Tuning 

**Authors**: Rui Li, Zexin He, Chengkai Jin, Zhi Hou, Xingang Pan  

**Link**: [PDF](https://arxiv.org/pdf/2612.31345)  

**Abstract**: While proprietary vision-language models (VLMs) have demonstrated remarkable performance in robot manipulation, the recipe for training a corresponding open-source robot-use agent remains an open question. To this end, we present AuroRUA, a robot-use agent trained with a proper harness and an effective self-training scheme. We design a harness comprising a complementary toolset, offering alternative perception and execution solutions in challenging tasks while remaining simple to learn. We further propose reflective fine-tuning (ReF$^2$T), a reflection-guided self-training method that improves the agent by learning from its own mistake-recovery trajectories. Unlike unguided self-exploration from the beginning of a task, ReF$^2$T guides the agent on both where to explore, by resuming exploration from the turn at the root of the failure, and how to explore, by leveraging reflections from an audit agent to discover more promising solutions. This enables more effective and targeted learning from failures. Trained with LIBERO assets in pure simulation with a single Franka arm, AuroRUA generalizes effectively to real-world unseen objects and tasks, using previously unseen AgileX Piper single-arm and bimanual setups. Quantitatively, AuroRUA achieves an 80.9% success rate on all four suites of LIBERO-PRO, with better generalization on ManiSkill3 than prior methods. Additionally, AuroRUA executes 5-50$\times$ faster than prior methods with extensive reasoning. 

---
# SOLO: Self-Supervised On-Policy RL from Offline Agent Interactions 

**Authors**: Ethan Mendes, Syrine Belakaria, Alan Ritter, Jennifer Neville, Jihoon Tack  

**Link**: [PDF](https://arxiv.org/pdf/2612.31328)  

**Abstract**: Online reinforcement learning (RL) has driven progress in large language model (LLM) agents, but building and running RL environments that faithfully simulate real-world workflows has become a bottleneck. We propose SOLO, a framework for on-policy RL from recorded interactions (i.e., offline trajectories) without building or simulating such environments. Our key idea is to turn offline trajectories into self-supervised tasks that train agents to reason about how actions play out in the environment. Specifically, we replace random actions or observations with plausible alternatives and reward the policy for identifying them in a single response. Across agent benchmarks, SOLO outperforms behavior cloning and world modeling baselines and provides an effective initialization for online RL. More importantly, SOLO achieves large gains on tasks harder than those seen in training and transfers to a new task in the same environment, where behavior cloning collapses, suggesting that learning to reason about environment dynamics helps agents generalize beyond their training data. Finally, being on-policy, SOLO avoids the forgetting of behavior cloning when learning new domains sequentially. 

---
# Disability-Conditioned Demographic Drift: Intersectional Stereotyping and Algorithmic Erasure in Text-to-Image Generative Models 

**Authors**: Pragyan Prayas Jena, Ishuvi Misra, Lipika Dewangan, Srikant Panda  

**Link**: [PDF](https://arxiv.org/pdf/2612.31287)  

**Abstract**: Fairness evaluations in text-to-image models measure who appears, but may miss how depictions change when disability is introduced. We present Disability-Conditioned Demographic Drift, a counterfactual audit that compares matched neutral and disability-conditioned generations to measure how model outputs change under controlled generation settings. Across 26 professions, three age groups, and four disability conditions, we evaluate attribute-level transformations along three axes: demographic presentation, affective framing, and social agency. We uncover four failure modes: (1) Explicit Stereotyping: disability conditioning is associated with shifts toward lighter skin, narrower affect, and greater social isolation; (2) Silent Demographic Drift: significant attribute changes occur for individual disability conditions but shift in opposite directions across conditions, partially cancelling in aggregate and becoming less visible to distributional metrics; (3) Algorithmic Erasure: mental health prompts are disproportionately refused; and (4) Mental Health Exceptionalism: across all three models, representational shifts are substantially larger for mental health conditions than for physical or sensory disabilities. These failure modes can remain hidden under corpus-level metrics, demonstrating that aggregate-level stability can coexist with systematic sample-level representational change. 

---
# From Script to Speech: Contrast-Preserving Grapheme-to-Phoneme Frontends and Text-to-Speech for Six Languages of Nepal 

**Authors**: Ashish Thapa  

**Link**: [PDF](https://arxiv.org/pdf/2612.31279)  

**Abstract**: High-resource text-to-speech can learn from characters or bytes because large paired corpora expose the spelling-sound relation many times. For under-resourced languages that share a dominant script, the first requirement is to preserve the contrasts that make words distinct. We present a family of deterministic G2P frontends, along with accompanying TTS models, for six languages of Nepal: five severely under-resourced languages (Limbu, Magar, Bantawa, Gurung, and Dhimal) along with Nepali, the high-resource anchor. These under-resourced languages extend Devanagari with extra signs, nukta vowels, visarga length, glottal letters, lexical vowel contrasts, and other elements. A generic Nepali frontend silently erases these elements, collapsing glottal stop, breathy voice, contrastive vowel length, voiceless sonorants, gemination, and other features. We introduce a contrast-preservation evaluation that needs no full pronunciation dictionary, use it to audit text frontends before synthesis, and then carry those sets to TTS diagnostics. At the G2P level, our frontends preserve marked contrasts where Nepali baselines score 0%: 96.7% for Limbu, 100% for Magar, and 100% for Gurung. Dhimal reaches 96.4% lexicon exact match. For hidden contrasts, Bantawa recovers the high central vowel (barred i) lexically for 36.9% of attested words. To the best of our knowledge, Magar, Bantawa, and Gurung have no released language-specific TTS or G2P system beyond MMS language-identification coverage. Limbu and Dhimal have MMS checkpoints but no explicit frontend. We use the frontends to drive TTS and report contrast-specific diagnostics, including a Limbu vowel-length win over MMS. We release the frontends, tooling, and TTS model checkpoints. 

---
# A Black-box Test for Assessing Concept Learning in LLMs 

**Authors**: Oliver Niggemann  

**Link**: [PDF](https://arxiv.org/pdf/2612.31278)  

**Abstract**: A key to understanding and trusting large language models (LLMs) is whether they have learned reusable concepts. Are concepts expressed consistently across different prompts, or do apparent regularities depend on particular words and formulations? White-box approaches such as probing investigate internal representations. They require internal access, and large-scale analyses can be computationally demanding. This paper presents a new black-box approach based on model answers. It introduces a test algorithm for assessing evidence of consistent concept expression across prompts. Such evidence can contribute to assessing concept learning. While it does not establish how concepts were acquired during training or how they are stored internally, it leverages human trust in learned models. We examined this approach in two large experimental campaigns involving Llama models with 3 and 8 billion parameters: 100 propositions concerning northern Germany and 100 European food concepts. 

---
# LLM as a Privacy Agent: Investigating Interdependent Privacy Decisions 

**Authors**: Wesley H. Kwan, Fabiha Neaz, Dev Mayank Thakkar, Rakibul Hasan  

**Link**: [PDF](https://arxiv.org/pdf/2612.31206)  

**Abstract**: Large language models (LLMs) are increasingly being considered to be used as privacy agents, making data-sharing decisions on behalf of their owners. However, in many cases, data subjects may include other people in addition to the owner. This gives rise to interdependent privacy (IDP), a condition in which an individual's privacy is affected not only by their own decisions but also by the data-sharing behaviors of others. As LLMs increasingly make privacy decisions, it is crucial to understand if their privacy assessments vary when the data subject is their owner versus other people, and what contextual factors may explain such variations. In this work, we investigate whether LLMs make different privacy decisions for IDP and non-IDP scenarios, how contextual factors influence these decisions, and whether persona prompting can align LLM agents' decisions with their principals' preferences. We developed 1620 vignettes depicting real world data-sharing scenarios, with matched pairs for IDP and non-IDP conditions, and by systematically varying contextual factors. On this set, we evaluated four open-weight, instruction-tuned LLMs; experimental conditions included the baseline and four personas representing different attitudes towards others privacy. We find that LLMs are generally privacy conservative, and they exhibit nuanced understanding of contextual factors as demonstrated by comprehensive analysis of how those factors and their interactions affect LLM decisions. These findings shed light on LLMs decision-making process, and how to change that through personas to match the privacy preferences of their users. 

---
# AI Negotiators on eBay: Market Data versus General Intelligence 

**Authors**: Matt Backus, Dirk Bergemann, Soheil Ghili, Jianliang He, Xinyang Hu, Ralvi Isufaj, Nitzan Mekel-Bobrov, Alex Nus, Bruce Wen, Zhuoran Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.31168)  

**Abstract**: We build AI negotiators for a real market, eBay's Best Offer platform, and measure them against the humans who trade there. Using millions of negotiations, we first fine-tune a language model to reproduce how buyers and sellers bargain and what they write. This clone of the market matches held-out negotiations closely and serves as our laboratory: in it we bound traders' unobserved reservation prices, put frontier large language models (LLMs) in the place of human traders, and train a small negotiator of our own by reinforcement learning. Frontier LLMs out-negotiate the human traders they face. Yet a four-billion-parameter model trained against the clone improves, as a seller, on both frontier play and the human sellers. Its edge is knowledge of the market, which it turns into better prices, not more deals: it opens firm and concedes later, a strategy human sellers do not follow and the real negotiations show to pay. Good AI negotiation is thus likely to be cheap and widespread, and a market's private data are likely to earn rents in the agentic economy that general intelligence does not compete away. 

---
# Villanova-2B: European Open Multilingual and Multimodal Language Models 

**Authors**: Stefano Simonazzi, Kamyar Zeinalipour, Matteo Gabburo, Daniela Baiamonte, Elena Fano, Andrea Zugarini  

**Link**: [PDF](https://arxiv.org/pdf/2612.31152)  

**Abstract**: The rapid progress of large language models has been concentrated in English-centric, often closed systems, leaving many European languages underserved and limiting the transparency, sovereignty, and reproducibility that open development affords. To help close this gap, we present Villanova-2B, a family of open language models focusing on five European languages (English, German, French, Italian, and Spanish), spanning text and vision-language understanding. We describe the full development pipeline: the pre-training of a 2.4-billion-parameter base model on 4.4 trillion tokens across three sequential phases; an instruct model obtained via Supervised Fine-Tuning on a curated multilingual mixture of 1.7M instruction-response pairs; and a Vision-Language model trained with a two-stage LLaVA-style recipe spanning general and document VQA, diagram understanding, captioning, and multilingual visual instruction following. A central concern across every stage is licensing compliance: we audit and, where necessary, regenerate training data to exclude content produced by proprietary models whose terms prohibit their use for pre-training, relying only on permissively licensed open-weight models, so that all released checkpoints are suitable for both research and commercial use. Villanova-2B-Base-2603 achieves the highest multilingual benchmark average among open models of comparable size, Villanova-2B-2603 leads all fully open models, and Villanova-2B-VL-2603 constitutes the first European licensing-audited vision-language model at this size. We report the architectural choices, training strategies, and benchmark evaluations for each stage, and release all resulting checkpoints to support transparent reuse and adaptation by the community. 

---
# Certified Taps: Private White-Box Monitoring for Agentic Supply Chains 

**Authors**: Mark Chen, Andrés Fábrega, James Austgen, Samuel Breckenridge, Amy Zhao, Dani Vilardell, Sarah Allen, Giulia Fanti, Ari Juels  

**Link**: [PDF](https://arxiv.org/pdf/2612.31144)  

**Abstract**: Frontier machine learning (ML) labs today increasingly rely on white-box monitoring mechanisms for runtime safety interventions. Such mechanisms introspect into the internals of a model, allowing for more accurate and cost-effective safety decisions. However, modern agentic systems are assembled via complex software supply chains, that combine components from many different providers. Deploying white-box mechanisms across multi-provider agentic systems remains a challenge, as component providers might not offer honest, untampered access to them. As a result, unlike those of frontier labs, safety mechanisms for agentic supply chains are mostly black-box, i.e., oblivious to the internal state of components sourced from other parties. We introduce certified taps (CTs), a new class of white-box monitoring mechanisms that can be securely exposed by an agent or model provider to a downstream relying user to facilitate secure composition of agentic components. CTs carry evidence for relying users that: (1) the underlying CT monitoring mechanism has undergone a third-party evaluation in a protocol that cannot be subverted by a cheating agent provider, and (2) the agent and its CT are deployed without tampering or modification during runtime. Conversely, for agent providers, CTs ensure agent confidentiality, revealing no direct information about agent or model internals. We provide a simple, general-purpose framework for CT construction from any white-box monitoring mechanism. We prove the security of our framework in a cryptographic security model, and use trusted execution environments (TEEs) to experimentally demonstrate our framework's practicality. 

---
# ProvMem: An Authority-to-Commit Monitor for Persistent-Memory LLM Agents 

**Authors**: Xu Zheng, FeiYu Wu, YiMing Dai, Zhuocheng Wang, Hui Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.31089)  

**Abstract**: Persistent-memory LLM agents reuse past observations and summaries when proposing durable actions. Authentic records alone cannot establish current authority for an exact operation, target, payload, and execution context. Current authority alone cannot justify a material change to the proposal.
ProvMem is an application-layer monitor that verifies current evidence or reconstructs provenance through a trusted resolver, checks exact issuer-key grants, and authorizes the complete action. It automatically executes only exact or canonically equivalent proposals. Material changes require fresh, version-bound confirmation. An isolated executor rechecks the typed authority certificate, snapshot, confirmation, nonce, and idempotency key in the PostgreSQL transaction that records the outcome.
Recovery-Enabled IFC and Always-Resolve Exact match ProvMem on several safety and task outcomes. In a post-hoc audit of 1,800 terminal-matched artifact pairs, both Recovery-Enabled IFC and ProvMem artifacts supported verification of the exact action, context, checked snapshot, and effect binding. Only the ProvMem artifacts supported reconstruction of the exact issuer grant and complete provenance closure. An earlier rewrite rule produced 2,100 authorized but proposal-incompatible commits. Canonical rewriting with version-bound confirmation produced zero in the deterministic suite. All 670 benign ProvMem commits in the frozen replay carried the expected certificate. Confirmation binding was tested separately on 4,200 fault cases and 300 controls. Only 27 of 654 targeted continuations produced a parser-valid action. Results apply to synthetic domains, registered tools, recorded provider configurations, and an application-layer trusted computing base. 

---
# Physiological world models need an explicit model of observation 

**Authors**: Nicholas Konz, Geffen Cooper, Jie Peng, Tianlong Chen, Radu Marculescu  

**Link**: [PDF](https://arxiv.org/pdf/2612.31082)  

**Abstract**: Physiological world models (PWMs) represent a person's evolving internal physiological state from incomplete measurements. By predicting how variables such as blood pressure, heart rate, or glucose evolve between observations and respond to treatments, behavioral changes, or environmental exposures, PWMs could anticipate clinically significant physiological changes. Yet, clinical decisions, sensor conditions, and resource constraints also shape which measurements are obtained, when, and how reliably they reflect the underlying state. PWMs must therefore couple a transition model of physiological dynamics with an observation model of measurement acquisition, availability, and quality. Jointly modeling these components can improve state estimation during measurement gaps, improve prediction reliability under changing acquisition conditions, and guide the allocation of limited sensing resources. Evaluating these capabilities requires distinguishing acquisition, inference, and response errors that simple agreement with recorded measurements can obscure. Ultimately, we envision PWMs informing both measurement and treatment decisions to anticipate physiological changes and improve health outcomes. 

---
# Governed Generation Compared Against High-Quality Instructional Materials: An Expert Test of Grade 6 Mathematics Lessons 

**Authors**: Jason Schweid, Peter Coe, Lisa Keller, Laurence Holt  

**Link**: [PDF](https://arxiv.org/pdf/2612.31081)  

**Abstract**: Resolve is a curriculum engine. It builds explicit curriculum blueprints from libraries of psychometric, cognitive science, and instructional design specifications, and then uses large language models to generate lessons, supports, and assessments. We call this governed generation. Its specifications build on cognitive diagnostic assessment in the evidence-centered design tradition. Governance makes every part of a lesson traceable. Before such an engine can matter, it must be shown that governance does not inhibit the production of good lessons. In an initial evaluation, 14 experienced mathematics coaches compared 40 quasi-blinded pairs of Grade 6 lessons. Each pair set a Resolve lesson beside a lesson from one of two widely adopted high-quality instructional materials (HQIM), Illustrative Mathematics or Eureka Math. The evaluation had two goals. The first was usability: coaches judged each lesson for a first- or second-year teacher with ten minutes to prepare. We fixed the bar in advance: Resolve rated about the same or better in at least 60% of pairs. Coaches rated Resolve about the same or better in 28 of 40 pairs (70%; bootstrap 95% CI 55-83%), a result consistent with equal usability. The second goal was quality: coaches judged each lesson in their own view, and we report these judgments descriptively. Coaches judged Resolve higher in quality than Eureka Math (10 pairs to 1, with 2 ties) and did not reliably distinguish it from Illustrative Mathematics (Resolve higher in 8 pairs, Illustrative Mathematics in 11, with 8 ties). The study is too small to rule out a modest difference in favor of Illustrative Mathematics. In this study, governance did not prevent lessons that coaches judged comparable to HQIM. The study does not show that governance improved the lessons, whether the unit is coherent as a whole, or whether students learn from it. 

---
# ExecWorld: Sim-Ready World Modeling from Embodied Videos via Task-Execution Feedback 

**Authors**: Zikai Wang, Zhilu Zhang, Zhixiong Ma, Hongzhi Zhang, Hui Li, Wangmeng Zuo  

**Link**: [PDF](https://arxiv.org/pdf/2612.31059)  

**Abstract**: Multimodal LLM agents offer a promising paradigm for building simulation-ready worlds from embodied manipulation videos via code synthesis. However, existing agents rely primarily on visual checks, ungrounded self-assessments, or coarse execution signals, making it difficult to validate coupled modeling assumptions and pinpoint error sources. We present ExecWorld, an agentic framework that closes the refinement loop through an iterative execute-feedback-refine cycle. By running both demonstrated and probing manipulation tasks in simulation, ExecWorld extracts structured and quantified feedback across visual consistency, physical validity, and task constraints. This multi-level evidence identifies failure causes and guides targeted revisions to both the world representation and its associated policies. Extensive experiments on the Video2World benchmark demonstrate that ExecWorld achieves a state-of-the-art V2WScore of 68.14 and outperforms existing automated agentic baselines, with substantial gains in physical validity and complex manipulation success. 

---
# Diagnosing Medical Domain Adaptation in Vision-Language Models via Partial Information Decomposition 

**Authors**: Zeruo Yang, Chao Gao, Ting-Chih Chen, Shujian Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.31046)  

**Abstract**: Medical domain adaptation improves the performance of large vision--language models (LVLMs) on medical visual question answering (VQA), yet how adaptation changes multimodal information use remains poorly understood. We introduce MedAdapt-PID, an information-theoretic framework that decomposes decision-related information into redundant, visual-unique, textual-unique, and synergistic components. We evaluate neural BATCH and discrete BROJA, identify reliability limitations in BATCH, and adopt a discrete BROJA pipeline with parameter-sensitivity and bootstrap uncertainty this http URL apply the framework to architecture-matched base and medically adapted LVLMs across multiple medical VQA benchmarks, comparing information composition at the final output, across transformer layers, and within prediction-correctness groups. Our results show that medical adaptation changes information composition without consistently increasing total decision-related information. On average, textual-unique information decreases while visual--textual synergy increases, with more consistent synergy increases in deeper layers and among predictions corrected by adaptation. These findings demonstrate the value of PID in complementing accuracy-based evaluation and providing insights into how medical adaptation reshapes multimodal information use in LVLM decisions. 

---
# LLM-based Multi-Agent Coordination for Supply Chain Disruption Recovery under Partial Information 

**Authors**: Ge Zheng, Guangya Hao, Lea Karbevska, Alexandra Brintrup  

**Link**: [PDF](https://arxiv.org/pdf/2612.30988)  

**Abstract**: Supply chain disruption recovery requires timely coordination among firms with partial information. We investigate large language model (LLM)-based coordination in simulated production recovery involving a buyer, supplier, and carrier. We evaluate three LLM-based multi-agent settings (baseline, decision aids, and decision aids with guardrails) against a rule-based benchmark using 192 disruption cases. Baseline LLM agents incur higher operating costs than the benchmark. The setting with decision aids reduces cost-inefficient recoveries but increases missed recovery opportunities. Guardrails reduce costs relative to decision aids alone, but identifying the least-cost recovery package remains challenging. This highlights the importance of information acquisition and action constraints. 

---
# ReFactor: Reflection-Augmented Agentic Video Generation 

**Authors**: Hohei Chan, Mingxuan Zhu, Shiyuan Liu, Xin Wu, Jiexin Wang, Yi Cai, Junying Chen, Mengchen Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.30972)  

**Abstract**: Narrative video generation requires coordinating multiple tools and adapting subsequent operations to intermediate outputs. Existing approaches typically rely on fixed pipelines or one-shot plans, which often fail when generated outputs deviate from expectations and lack mechanisms for autonomous recovery. We propose ReFactor, a multi-turn agentic framework that formulates narrative video generation as a Markov decision process: At each step, the agent selects a tool call conditioned on the narrative prompt, execution history, and generated artifacts to maximize narrative completeness. Since video generation requires multiple sequential tool calls without informative feedback, the ability to reflection becomes crucial for agents to inspect generated artifacts, diagnose failures, and guide corrective actions. To enhance the agent's reflection ability, we construct 21K reflection-augmented trajectories grounded in actual tool executions and enriched with evaluator-accepted repair demonstrations for SFT. We further develop an agentic RL approach that introduces a reflection-anchored process reward to measure the relative quality improvements from intermediate repairs. This provides denser supervision for learning when and how to reflect across tasks of varying difficulties. On StoryEval, ReFactor achieves an 18.9\% relative improvement in narrative completion over the strongest baseline. Beyond this gain, RL makes the policy learn selective reflection, cutting reflection frequency on easy prompts from 0.32 to 0.13 while raising it on hard prompts from 0.46 to 0.61 relative to the SFT policy, with scorer-defined repair success improving in both groups. 

---
# Which Function First? Evaluating Code LLMs for Pre-Confirmation Security Review Prioritisation 

**Authors**: Radowanul Haque, Aftab Ali, Sally McClean, Naveed Khan  

**Link**: [PDF](https://arxiv.org/pdf/2612.30962)  

**Abstract**: Code LLMs can identify potential source-code vulnerabilities, but this does not answer a practical security-review question: which unconfirmed function should be inspected first? Unlike vulnerability recognition, review urgency also depends on attacker reachability, access constraints, and potential consequences. We investigate whether independent code-LLM judgements can induce urgency-sensitive review queues from code and operational context available before vulnerability confirmation. We construct 120 technically validated vulnerable-patched C pairs with provisional, AI-assisted urgency grades, and evaluate four code LLMs under Code-only and Code+Context conditions alongside random and Flawfinder baselines. Claude places vulnerable variants in all 24 initial Code-only review positions at a 10% budget. Yet, in a separate retrospective ranking of the 120 known-vulnerable functions, its tie-averaged urgency NDCG@10% is 0.320, against a random expectation of 0.388. Conditional urgency-permutation tests find no statistically significant positive urgency alignment after correction for multiple comparisons. Context effects are model-dependent and statistically uncertain, while tied scores further affect early ordering. These preliminary findings motivate ranking-native LLM methods and independent validation of review-urgency judgements. 

---
# SpatialAfford: Unified Spatial Context Parsing for 3D Affordance Grounding 

**Authors**: Zengran Wang, Huiqun Wang, Chunjie Wang, Xiao Liu, Di Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.30950)  

**Abstract**: 3D affordance grounding aims to localize fine-grained actionable regions in 3D scenes from natural-language instructions. It remains challenging due to spatial ambiguity among similar entities and localization uncertainty caused by sparse, irregular, and partially visible affordance regions. Existing methods primarily exploit scene context for target identification, leaving its role in subsequent affordance localization underexplored. To address these challenges, we propose SpatialAfford, a unified scene-centric framework for zero-shot 3D affordance grounding. SpatialAfford introduces a contextual view curation module that organizes multi-view observations into 3D entity groups and curates relation-consistent views through semantic and spatial reasoning. It then employs a hierarchical affordance localization module that leverages intermediate 3D affordance hypotheses to guide targeted re-observation and progressive refinement across real and rendered views. By integrating both modules, SpatialAfford improves both target disambiguation and fine-grained affordance localization. Extensive experiments on SceneFun3D demonstrate that SpatialAfford achieves state-of-the-art performance, validating its effectiveness. Code is available at this https URL 

---
# Musical Concepts in the Latent Space of Symbolic Music LLMs 

**Authors**: Federico Simonetta, J. J. Morgado-Vega, Esteban \maketitle  

**Link**: [PDF](https://arxiv.org/pdf/2612.30933)  

**Abstract**: Pretrained symbolic-music models output embedding spaces whose geometry may reflect musically meaningful dimensions. We test this idea with an anchor-based projection method that builds a one-dimensional axis from a small set of labeled examples and predicts target values from positions along that axis. We compare handcrafted symbolic descriptors extracted with musif (which includes jSymbolic and music21 features) against global MIDI embeddings from the pretrained ARIA and CLaMP3 models. We evaluate four continuous axes: composition chronology, valence, arousal, and pitch. Model selection uses a grid search over anchor-selection rules, anchor cardinality, representation-space transformations, and projection variants, with validation based on Spearman correlation. On music LLM embeddings, our method improves rank recovery on most settings while typically selecting simpler pipelines and smaller anchor sets. On ASAP chronology, embeddings reach Spearman 0.93 versus 0.72 for handcrafted descriptors. On VG-MIDI, embeddings improve valence to 0.76 compared with 0.50 and arousal to 0.76 compared with 0.60. On the controlled synthetic pitch set, where duration and velocity vary, the pitch ordering is recovered almost perfectly (Spearman 0.96). In other words, the embedding space already contains directions that 2 to 28 samples can expose with a simple linear readout. Across representations, both ARIA and CLaMP3 C2 embeddings outperform musif traditional features for predicting arousal/valence and music composition year. The source code is available at: this https URL. 

---
# Beyond AI for Software Engineering: When Agent Skills Leave the Codebase 

**Authors**: Matteo Vaccargiu, Giuseppe Destefanis, Daniel Graziotin  

**Link**: [PDF](https://arxiv.org/pdf/2612.30917)  

**Abstract**: Generative AI reaches people as patients, clients, and citizens, and software agents extend what it does for them through skills: natural-language instruction files that tell an agent what to do and when. The skill format was designed for software engineering (SE) tasks and carries none of the review that SE applies to code, yet millions of skill files have appeared on GitHub, and which domains they serve is unknown. If skills encode procedures from medicine or law, the format has reached people who hand professional tasks to agents and who may not be able to check what a skill instructs. We select 253,002 skills from the GitSkills dataset with a domain-keyword filter, classify them into the OECD Fields of Research and Development with zero-shot large language model prompting validated against manual annotation, and compare how widely skills in each field are copied and how often they are revised. We find that (i) 40.8% of these keyword-selected skills target professional domains outside SE, led by the social sciences, followed by the humanities, medicine, and the natural sciences; (ii) these skills resemble SE skills in structure but, in most fields, are copied to more repositories and revised less often; and (iii) medical skills are the least revised of any field. Skills on GitHub thus carry procedures from professional domains in a format that records no domain review. The format and the practices that could govern it both belong to software engineering; the review must come from the professions. 

---
# A four-branch contrastive learning framework for metabolite identification from tandem mass spectra 

**Authors**: Manuel Ruiz-Botella, Jordi Capellades, Roger Giné, Oscar Yanes, Marta Sales-Pardo, Roger Guimerà  

**Link**: [PDF](https://arxiv.org/pdf/2612.30890)  

**Abstract**: Assigning chemical structures to metabolites measured by tandem mass spectrometry (MS/MS) is essential for drug discovery from natural samples, clinical biomarker identification, and the mapping of biochemical pathways. However, structure annotation remains difficult because a single molecular formula can correspond to hundreds of isomeric candidates, and fragmentation spectra provide only a partial view of the underlying molecule. Here we introduce QuadCoMS, a four-branch contrastive learning framework that aligns molecular and spectral representations within a shared 512-dimensional embedding space. Thanks to the joint alignment of four complementary representations and an inference-time asymmetric fusion mechanism, QuadCoMS outperforms prior retrieval methods on the standardized MassSpecGym formula-constrained benchmark, achieving Recall@1 of 25.9%, Recall@5 of 53.8%, and Recall@20 of 78.4% on the held-out test split. Furthermore, encoding spectra via a data-driven peak vocabulary rather than precursor-dependent subformulae eliminates the need for prior chemical formula annotations. Systematic analysis of the 512-dimensional latent space demonstrates that the cross-modal modality gap is a structured geometric displacement that collapses under deterministic Procrustes alignment. To illustrate the potential of the model, we show that QuadCoMS reliably recovers the correct isomer among up to 256 formula-matched candidates and outline how its continuous spectral embeddings provide a direct conditioning signal for de novo generative molecular graph models beyond fixed-database retrieval. 

---
# Machine-Checked Polynomial Formal Verification: Tighter Adder Bounds with AI-Written Lean Proofs 

**Authors**: Luca Müller, Rolf Drechsler  

**Link**: [PDF](https://arxiv.org/pdf/2612.30879)  

**Abstract**: Formal verification is a standard part of circuit design, but its runtime is unpredictable in the general case. Polynomial Formal Verification (PFV) addresses this problem by proving that the verification of a whole class of circuits takes polynomial time, e.g., with Binary Decision Diagrams (BDDs). However, these bounds rest on long pen-and-paper case analyses over BDD sizes, and none of them has been proved by machine for all input widths. In this work, we formalize the adder results of previous PFV work in Lean 4 and Mathlib. On a semantic model of BDD size and of the cost of If-Then-Else (ITE) calls, we prove exact BDD sizes, functional correctness and polynomial verification cost for the Ripple Carry Adder (RCA), the Conditional Sum Adder (CoSA) and the Carry Lookahead Adder (CLA) over any prefix network, for every width. A Large Language Model (LLM) agent writes the proofs under human guidance, and the Lean kernel checks all of them. The formalization yields tighter upper bounds, $O(n^3)$ instead of $O(n^4)$ for the Kogge-Stone and Ladner-Fischer networks and a leading constant about 8.5x smaller for the CoSA. It also identifies and closes steps that previously published proofs leave implicit, such as an XOR operand order on which the degree of the bound depends. Measurements on CUDD for widths up to 1024 bits are consistent with all proved bounds. All Lean proofs are made publicly available. 

---
# Drifting and Merging: The Dynamics of LLM Degeneration 

**Authors**: Xin Du, Shan Yin, Bin He  

**Link**: [PDF](https://arxiv.org/pdf/2612.30866)  

**Abstract**: An LLM can continue generating long after its output has stopped making meaningful progress. What determines whether generation continues to develop the text or becomes generic, incoherent, or repetitive? Since Holtzman et al. (2020), much research has focused on decoding and fine-tuning methods to reduce these problems, but how they develop during generation remains poorly understood. We organize these forms of text degeneration through two autoregressive effects: drifting moves the distribution of generated text away from the natural-language distribution, while merging makes predictions from different histories increasingly similar. To test this framework quantitatively, we focus on persistent repetition, whose onset is relatively easy to identify. We call this onset time the collapse time. We define and measure drifting and merging times, $\tau_{\mathrm{drift}}$ and $\tau_{\mathrm{merge}}$, from prompts alone and use them to predict collapse time. Across 16 models, five corpora, and five attention temperatures, a regression using these two timescales explains 93.8% of the variance in mean log collapse time on the fitting data. Guided by this analysis, we propose a simple fine-tuning objective that increases $\tau_{\mathrm{merge}}$. This increases Llama-3.1-8B's geometric-mean collapse time to $5.52\times$ its original value with zero additional data. 

---
# The Cluster Count Conundrum: A Systematic Benchmark and Best Practices Guide for Determining the Number of Clusters 

**Authors**: Collin Leiber, Anri Patron, Suhas Thejaswi, Iiro Kumpulainen, Heikki Mannila, Kai Puolamäki  

**Link**: [PDF](https://arxiv.org/pdf/2612.30845)  

**Abstract**: A central challenge in unsupervised clustering lies in the heavy dependence of algorithmic performance on hyperparameter configurations. Without external guidance, navigating this parameter selection is non-trivial. Arguably the most crucial choice is the number of clusters $k$, which must be known a priori for many algorithms. Although the optimal $k$ can depend on task-specific factors such as interpretability constraints, it often must be inferred from unlabeled data alone. Solutions to this problem follow two strategies: post-hoc methods that select $k$ from a set of candidate clustering results, and automatic clustering algorithms that determine the number of clusters internally during execution. Existing reviews and benchmarks have focused primarily on post-hoc methods, often evaluating them only on datasets of limited complexity, such as two-dimensional synthetic data. This paper reviews both strategies and evaluates them using an extensive synthetic benchmark that systematically varies essential data-generating factors, complemented by diverse real-world datasets. Our findings demonstrate that no method is universally superior across all data characteristics and that distinct approaches exhibit complementary strengths and weaknesses. Consequently, our analysis provides practical guidance for selecting the most effective $k$-estimation technique, considering specific data properties. 

---
# A mazing swarm transports a payload to target using embodied and decentralized interactions 

**Authors**: Eduardo Calvo, Luco Buise, Matan Yah Ben Zion  

**Link**: [PDF](https://arxiv.org/pdf/2612.30835)  

**Abstract**: Cooperative transport in complex environments prevails in ants, but remains difficult to implement in robotic swarms. Here we propose a decentralized approach where a swarm cooperatively transports a payload to a target in a complex maze. We show that combining mechanical interactions embodied in the robots' physical design with a distributed information-relaying-protocol between neighbors successfully guides a payload to a target. The embodied design makes the robots independent of explicit sensing of the payload or obstacles and alleviates the need for a steering mechanism; the distributed information-relaying-protocol makes the swarm independent of direct global-information or a central coordinating-element, facilitating transport even in the absence of a direct line-of-sight. The approach is hierarchical: at the physical layer, cooperative transport spontaneously emerges but at a random direction; at the logical layer, a minimal communication protocol guides the transport to the target. Using physical robots we establish that transport is cooperative, and using numerical simulations we show that the decentralized protocol is scalable, optimal, and adaptive to a changing environment. 

---
# ManiCycle: Closing the Loop on Policy Self-Improvement with Weight Editing 

**Authors**: Guangqi Jiang, Guanxing Qu, Ningyue Wang, Mengyu Chen, Jia Jia, Huazhe Xu, Xueyan Zou  

**Link**: [PDF](https://arxiv.org/pdf/2612.30834)  

**Abstract**: Developing reliable manipulation policies requires human effort to collect demonstrations, reset scenes, and diagnose deployment failures. ManiCycle autonomously runs this cycle after task and workstation configuration. A coding agent develops task and reset programs, collects verified demonstrations, and trains an initial visuomotor policy. It uses rollout evidence to choose between fine-tuning on targeted demonstrations and direct weight editing, then evaluates the resulting policy in closed-loop trials. On held-out starts across 17 LIBERO tasks, success rises from 64.52% for initial ACT (R1) to 79.57% after one ManiCycle update (R2) and 84.68% after two (R3), compared with 74.19% for ACT with random-start demonstrations. On hardware, weight editing raises success from 15.4% to 76.9% for cup handover and from 69.2% to 84.6% for bowl placement. For coin insertion, success rises from 0% to 38.5% with 20 demonstrations, from 53.8% to 92.3% with 40, and from 92.3% to 100% with 60. Website is this https URL. 

---
# Quantifying the Divergence Between Operation-Based Complexity Metrics and Measured Energy Consumption in Edge Inference 

**Authors**: Olorundara Akojede, Eniola Kwuelum, Temiloluwa Hamzat  

**Link**: [PDF](https://arxiv.org/pdf/2612.30823)  

**Abstract**: Floating Point Operations (FLOPs) and Multiply-Accumulate Operations (MACs) are often used as hardware-agnostic measures of neural network efficiency, but represent arithmetic workload instead of the energy implications of execution and data movement. In this paper, the reliability of these proxies is assessed on 43 frozen NNs deployed on a Raspberry Pi 4 and an ESP32-S3. Net board-input energy per inference was estimated using an external INA226 current monitor, repeated-inference windows, and adjacent-idle subtraction. INT8 inference was evaluated across both platforms, with FP32 inference additionally evaluated on the Raspberry Pi. 258 and 129 valid trials were produced on Raspberry Pi and ESP32-S3 respectively. For the primary CIFAR-10 and Speech Commands near-MAC pairs, depthwise models consumed 49.5% and 44.8% more energy on the Raspberry Pi and 82.4% and 88.9% more on the ESP32-S3, respectively, than their standard-convolution counterparts in INT8. For both platforms, measured latency was more strongly correlated with energy than all of the static predictors selected. These results demonstrate that MACs characterize broad energy scaling within a fixed deployment configuration but do not reliably capture energy differences between structurally distinct models across the tested platforms and runtimes. 

---
# DynaCAST: Intervention-Grounded State for Long-Horizon Language Agents 

**Authors**: Haoyu Wang, Guangyuan Dong, Liang He, Shijia Xu, Hao Tang  

**Link**: [PDF](https://arxiv.org/pdf/2612.30799)  

**Abstract**: Long-horizon language agents need compact persistent state that preserves distinctions in past experience relevant to future decisions. Existing memory objectives emphasize retention or prediction without specifying which state differences should matter when goals, world conditions, or plans change. Learning such a criterion also requires comparing open-ended language actions across histories and keeping component-specific targets attributable to a global recursive metric. We introduce DynaCAST, which grounds persistent goal, world, and plan registers in controlled futures generated by executable goal, physical-world, and route interventions in resettable environments. We make these futures comparable through canonical action classes and frozen argument-binding distributions, and derive global and component Bellman targets from shared transport couplings and a common maximizing control, providing exact additive attribution of the global Bellman target while establishing contraction and covered-value preservation for the exact operator. Experiments across eight benchmarks with nine matched baseline/control comparisons across four model families (Qwen2.5-7B, Llama-3.1-8B, Gemma-2-9B-IT, and Mistral-7B-Instruct) isolate 1.6-3.1-point macro-averaged task-score gains from matched finite-horizon Bellman bootstrapping over direct Monte Carlo metrics in both state architectures, with intervention and register ablations identifying the contributions of executable controls and modular state, and exact checks on 24 enumerated delivery SCMs validating operator implementation. 

---
# AnnotateLLM: A Web Application Tool for LLM-based Text Annotation 

**Authors**: Maxim Filimonov, Yuefeng Shi, Jose Camacho-Collados  

**Link**: [PDF](https://arxiv.org/pdf/2612.30774)  

**Abstract**: We present AnnotateLLM, an interactive web application developed to support domain experts in various fields to use LLMs for text annotation purposes. The system combines a user-friendly interface with many LLM-specific settings that users can adjust to optimise their particular tasks based on accuracy, cost, and time necessary to perform annotations. Crucially, the tool enables users to understand the implications of different LLM choices and variations in their annotations. In this paper, we describe the system architecture, design, and demonstrate its effectiveness on real-world examples through annotating different datasets, while showing how AnnotateLLM can accelerate the annotation process and lower the barrier for non-experts to conduct their research. 

---
# The Responsible XAI Framework: Operationalizing Justice Assumptions in the Technical Design and Evaluation of Explainable AI (XAI) 

**Authors**: Weina Jin, Ghassan Hamarneh  

**Link**: [PDF](https://arxiv.org/pdf/2612.30772)  

**Abstract**: Providing reasons in human-understandable ways to explain AI model's predictions defines the field of explainable artificial intelligence (XAI). By recognizing the complementary roles of humans and AI in the real-world complex decision-making process, XAI has the potential to provide informed decision support and hold technical sectors accountable. Although explainability is one of the key AI ethics principles, developing XAI techniques responsibly still faces significant barriers due to the power asymmetry between the for-profit sector and users/the public. To address power asymmetry and effectively operationalize explainability and its associated justice assumptions in XAI techniques, we propose the responsible XAI (RX) framework. Built upon the worldview and values of relational ethics and feminist epistemology, the RX framework outlines five basic properties of XAI: its role as a power check, user-centricity, bounded functionality of XAI and its associated AI system, rejectability of the associated AI, and rejectability of the explainability-performance trade-offs. Key technical design and evaluation requirements for XAI techniques are derived from the basic properties and include the following: the design of the explanation form needs to support users' inferential reasoning steps; and the evaluation of XAI includes the efficacy evaluation that ensures AI explanations are truthful to the prediction process and useful for users, as well as a limitation analysis to understand and assess the scopes, weaknesses, failure modes, harms, and risks of XAI techniques. The RX framework provides a systematic support for the responsible technical development of XAI techniques towards scientific rigor and justice. 

---
# When Does Contrastive Distillation Help? Contrastive Learning Strategy and Student Architecture in Dialogue Summarization 

**Authors**: Fadhlan Nazhif Azizy, Ahmad Rizki, Ayu Purwarianti, Muhammad Fadhil Amri, Ganjar Widiatmansyah, Evan Purnama  

**Link**: [PDF](https://arxiv.org/pdf/2612.30771)  

**Abstract**: Contrastive distillation from large language model teachers has emerged as an effective method for training small language models on dialogue summarization tasks. However, prior work has primarily evaluated this approach on encoder-decoder student models with fixed training resources, leaving its dependencies on training strategy and student architecture largely unexamined. We conduct an empirical investigation of LLM as teacher contrastive distillation along these two axes. First, we evaluate margin based contrastive learning across four resource configurations on BART-Base, applying pairwise Wilcoxon signed rank tests to assess statistical robustness. Second, we extend the comparison to a decoder only student (Qwen2.5-0.5B) under the canonical configuration. Our analysis reveals that the benefit of contrastive learning over standard finetuning is resource dependent: it emerges robustly only under sufficient data and training duration, where contrastive learning trades lexical overlap for semantic quality gains. The architectural extension reveals that the decoder only student exhibits differential sensitivity to contrastive objectives, margin variants achieve competitive performance on coherence, BERTScore, and consistency but do not yield the same broad improvements observed in the encoder-decoder model. 

---
# Grounding Partner Intent in Physical Outcomes for Cooperative Robot Support 

**Authors**: Josse Van de Kerckhove, Victor Tuytte, Pieter Van Molle, Bart Dhoedt, Pieter Simoens  

**Link**: [PDF](https://arxiv.org/pdf/2612.30770)  

**Abstract**: When two robots that were not designed or trained together must work on the same object, they need a simple way to coordinate. We study an asymmetric form of this zero-shot cooperation, in which the two robots are never trained jointly. An acting robot arm announces in natural language what it will do to an object, and a support arm must decide where to grip or hold the object, and from which direction, so that the action succeeds. The message, and not the object's position and orientation, determines the right choice: different support actions can be applied to a given geometry depending on the partner's stated intent, for example when a leg is screwed in or unscrewed. We present CoCoA (Communicating Cooperative Affordances), a policy for the support robot. For each candidate support action, CoCoA predicts how the object will move and scores that motion against the stated intent. After a failed attempt, it also uses the motion it observed. On 14 simulated tasks with four pieces of furniture, CoCoA reaches the highest overall support success: 60.0 percent, against 40.7 percent for the strongest baseline. Changing only the message changes the support action that CoCoA selects. In a qualitative demonstration, a real UR3 arm executed CoCoA's support action. 

---
# What if We All Just Submit the Transcripts? Provenance and Auditability for AI-Native Research Processes 

**Authors**: David Huu Pham, Vitor H. A. Welzel, Patrick Zhao, Matthew Liu, Ananya Singh, Yogya Agrawal, Nicholas Vincent  

**Link**: [PDF](https://arxiv.org/pdf/2612.30764)  

**Abstract**: Venues often require authors and reviewers to disclose their use of large language models. However, disclosure is not granular, unauditable, and carries no evidence. What if instead, all researchers submitted all of their AI transcripts involved in their research process? We take the disclosure of LLMs and coding agents to its logical conclusion, explore what it takes to support a stronger norm of complete transcript submission, and implement a working proof-of-concept to enable this --- however, for adoption at conference scale, major challenges arise, and things are not as simple as submitting a this http URL. The main challenges encountered were safety, evidence, traceability and auditability, data governance, and contract stability. We also describe the design choices that our software system made to solve these challenges, and discuss how it enables enforceable AI-use policies, reviewer accountability, and confidential review-time disclosure. The system has three parts. peasant is a local-first CLI that harvests coding-agent sessions from five harnesses (Claude Code, Codex, OpenCode, Cursor, and Strike) into a common transcript format, binds them to detected git commits, redacts them, and lets the researcher annotate and review them locally before crossing any network boundaries. village is a data commons that stores published transcripts as encrypted, content-addressed, immutable blobs under an append-only governance audit log, with Creative Commons licensing, private-by-default visibility, and collective-scoped sharing designed for maintainers of open-contribution projects. schema is the versioned data model that both sides use and allows for scalable, maintainable usage in any downstream custom applications through API specifications defined in OpenAPI format, with Go and TypeScript bindings generated and kept in parity by tests. 

---
# SensitiveLLMs: Privacy and Bias Control using NER applied to AI Recruitment 

**Authors**: Gonzalo Mancera, Daniel DeAlcala, Julian Fierrez, Ruben Tolosana, Francisco Jurado, Alvaro Ortigosa, Aythami Morales  

**Link**: [PDF](https://arxiv.org/pdf/2612.30756)  

**Abstract**: The advancement of Natural Language Processing (NLP), driven by Large Language Models (LLMs), has enabled real-world applications but raises ethical and legal concerns regarding personal data pro- tection, exposure of sensitive information, and transparency in data handling. Addressing these issues is essential for developing trustwor- thy AI systems. In this work, we investigate Named Entity Recognition (NER) for privacy-preserving training of LLMs. We propose a framework that uses NER to anonymize sensitive information, including personal identities, locations, and organizations, applicable to tasks such as recruitment, text classification, sentiment analysis, and text generation. Our evaluation on two LLMs, eight anonymization tech- niques, and seven datasets shows that privacy-preserving methods protect user data while maintaining competitive per- formance. These results highlight NER-based anonymization as a scalable solution for privacy-aware NLP pipelines. As a case study, we integrate the method into a bias-aware CV analysis tool for fair recruitment. The system leverages Privacy and Bias- aware LLMs (PBa-LLM) to detect and mitigate bias while ensuring anonymization of personal data. Overall, our findings contribute to trustworthy, fair, and privacy-aware AI systems in sensitive domains. 

---
# An Analysis of National AI Strategies in Africa 

**Authors**: Faidat Abdullahi, Ayantola Alayande, Fola Adeleke  

**Link**: [PDF](https://arxiv.org/pdf/2612.30751)  

**Abstract**: Across Africa, there is a significant wave of Artificial Intelligence (AI) governance activity. Countries are presenting their visions for how AI should be developed and deployed, and how it would contribute to their economic growth and development. About 16 countries have published national strategies, while several others are in the process of active development. However, there are significant variations in the substance behind these policy commitments. Some strategies have detailed implementation plans, institutional arrangements and measurable targets; others articulate aspirations without identifying implementation mechanisms. This paper analyses publicly available national AI strategies across the African continent, employing LDA topic modelling and qualitative thematic analysis. Findings show five shared thematic priorities across the strategies: data and digital infrastructure, economic development, research and innovation, governance and ethics, and human capital and education, with data and digital infrastructure emerging as the dominant priority, a reflection of the current stage of AI development in many African countries, wherein governments position their policies to attract AI infrastructure investment to accelerate catch-up with the rest of the world and encourage adoption for critical economic activities. Poor implementation readiness and structural conditions, including AI skills shortages, high economic informality, and foundational infrastructure deficits, account for limited progress in the strategies' goals. The paper outlines five key recommendations: publishing detailed implementation plans alongside strategy releases, auditing national AI infrastructure capacity, establishing delivery channels for greater SME adoption of AI, developing binding safeguards for high-impact AI systems over and above strategies, and AI skilling programmes. 

---
# BiasBreakers@CC-MMD 2026: Token-Level Graph Reasoning for Single-Culture Misogynous Meme Detection 

**Authors**: Supriya Chanda, Nilendu Adhikary, Sukomal Pal  

**Link**: [PDF](https://arxiv.org/pdf/2612.30747)  

**Abstract**: The increasing spread of harmful memes on social media has made automatic misogyny detection an important challenge due to implicit semantics, sarcasm, and visual-textual interactions. In this paper, team BiasBreakers presents a lightweight multimodal framework for misogynistic meme classification in the CC-MMD shared task this https URL, Subtask A. The proposed framework integrates transformer-based textual features, visual embeddings, and graph-based linguistic modeling to capture contextual relationships in memes. Graph Attention Networks (GAT) and attention-based multimodal fusion enable robust and computationally efficient misogynistic meme classification. The implementation details and source code of our work is publicly available at this https URL 

---
# SimPhysQA: Evidence-Bound Language Annotation of Physical Simulations for Grounded Scientific Question Answering 

**Authors**: Ashraf Abdul-Muumin, Yuxin Zi, Mohammed Yusuf Mujawar, Noorbakhsh Amiri Golilarz, Kaushik Roy  

**Link**: [PDF](https://arxiv.org/pdf/2612.30746)  

**Abstract**: Simulator-grounded question answering is not new: physical-reasoning benchmarks already pair simulated videos and driving scenes with generated questions. What remains scarce is a reusable language layer that describes dynamical rollouts at trajectory and timestamp level while preserving explicit links to simulator evidence. We introduce SimPhysQA, a resource and annotation pipeline that adds this layer to physics-simulator trajectories from four domains: robotic arm, driving, object pushing/stacking, and tethered loads. An LLM writes trajectory summaries and per-timestamp descriptions from a projection that contains only permitted public evidence. Each sentence carries JSON-pointer bindings to source fields, deterministic code adds event and controller descriptions, and validators check bindings, numerical fidelity, units, frames, timestamps, and specified unsupported-assertion patterns. In a focused audit, three reviewers independently judged 100%, 83%, and 87% of 140 annotation packets acceptable. On these records, SimPhysQA builds five question families, each with its own public/private evidence contract: direct observation, prediction, counterfactual intervention backed by matched re-simulation, explanation of a supplied comparison, and clarification of under-specified queries. We evaluate nine local, tool-free LLM configurations of five models, plus two matched language ablations, on a balanced 200-item core. End-to-end success reaches 92.5% on direct readout but at most 12.5% on prediction and 35.0% on counterfactuals. These failures split into abstentions, output-contract violations, and incorrect values. Removing only the generated language lowers Qwen3-8B's direct-readout success by 20.0 points. We document every executed prompt, schema, and setting so that the annotation and the evaluation can be reproduced. 

---
# LLM2VM: Constrained Distillation of LLM Recommenders into Value Models 

**Authors**: Luoshu Wang, Yukang Yang, Yihong Hu, Qicheng Huang, Jintao Liu, Liwei Wang, Zheng Wu, Yuting Zhang, Yang Song, Chuanqi Wei, Zellux Wang, Yaping Zhang, Penny Pan, Zhi Li, Zhihao Zheng, Olivia Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.30726)  

**Abstract**: Industrial recommendation systems usually rely on a lightweight value model to combine dozens of predictions and signals into a single score that ranks candidates, so every trade-off between competing objectives is made there. This model is often a hand-tuned formula, manually re-calibrated whenever user behavior or upstream predictions drift. Large language models, which learn jointly from user, item, and context signals, produce the holistic ranking judgments that such tuning approximates, but their long chains of thought are too expensive to serve in an industrial ranker, which must respond within milliseconds at millions of queries per second.
We present LLM2VM, an end-to-end framework that trains a strong LLM recommender as a teacher and distills it into a lightweight online value model. The teacher is post-trained in two stages: supervised fine-tuning teaches it to rank each request's candidates listwise, and a second stage trains it on its own rollouts, either with our proposed RankDAgger method, so it also learns from states that oracle demonstrations never reach, or with reinforcement learning on user-feedback rewards. We further propose GuardedDistillation, a constraint-guided algorithm that fits a lightweight student to the teacher's per-request rankings while keeping guardrail metrics no worse than the baseline. The student serves in microseconds on CPU and recovers over 90% of the teacher's ranking gain.
In seven-day online A/B tests on three surfaces of a content platform serving billions of users, LLM2VM increases watch time by 0.96%, sharing by 1.42%, and platform sessions by 0.04% on short-video surface A; watch time by 0.93%, sharing by 3.17%, and platform sessions by 0.06% on short-video surface B; and platform sessions by 0.02%, sessions of a high-priority cohort by 0.19%, and watch time by 0.62% on feed surface C. Several launches now serve live traffic. 

---
# Breaking the Dependency Wall: Scaling Agent Swarms via Speculative Execution 

**Authors**: Yuzhen Mao, Jerry Gu, Justin Oh, Kyle Tianshi, Genghan Zhang, Qizheng Zhang, Azalia Mirhoseini, Christos Kozyrakis  

**Link**: [PDF](https://arxiv.org/pdf/2612.30721)  

**Abstract**: Agent swarms are expected to accelerate long-horizon tasks by running subtasks in parallel, but adding agents often brings little speedup. While prior work attributes this bottleneck to coordination overhead, the deeper limit lies in task dependencies: downstream agents stall waiting for finalized upstream outputs. Once independent work runs out, extra agents sit idle, fundamentally constraining speedup. We formalize this constraint as the dependency wall. To overcome it, we introduce SpecLM, a decentralized agent swarm that speculative-executes on peers' unfinished drafts. When an upstream draft is updated, SpecLM propagates targeted deltas to downstream agents, allowing them to merge changes incrementally rather than rolling back work. We evaluate SpecLM with Claude Code (Opus 5.5) on science, coding, and mathematics tasks. With four agents, it is 2.34x, 1.75x, and 2.50x faster than a single agent on Terminal-Bench Science, DeepSWE, and Lean proofs, and 29%, 10%, and 16% faster than DeLM, while matching or exceeding the accuracy of every baseline. These performance gains generalize to Codex with GPT-6-Astra, yielding a 1.62x speedup at four agents. 

---
# Linear Token Unlearning: A Zero-Dependency Framework for Multimodal LLM Unlearning 

**Authors**: Hong kyu Lee, Ruixuan Liu, Li Xiong  

**Link**: [PDF](https://arxiv.org/pdf/2612.30720)  

**Abstract**: Machine unlearning aims to eliminate the influence of designated training data from a model to preserve user privacy or remove unsafe content. For multi-modal large language models (MLLMs), this requires removing cross-modal and uni-modal knowledge; however, most existing MLLM unlearning frameworks only address the cross-modal case. Furthermore, these methods rely on external resources such as retain sets, auxiliary models, or human annotations to guide the unlearning process, significantly limiting their practical applicability. To address these shortcomings, we propose Linear Token Unlearning (LTU), a fast, resource-free token-level optimization framework capable of removing both cross-modal and uni-modal knowledge. LTU employs a first-order linear approximation to identify the tokens causally linked to the memorization of a given sequence in an efficient single-backward pass while avoiding the perturbation bias of prior brute-force scoring; it performs targeted token-level optimization on these tokens to remove the cross-modal and uni-modal knowledge. Experimental results demonstrate that LTU achieves up to a 7$\times$ improvement in forget quality over existing MLLM unlearning baselines while maintaining comparable model utility. To the best of our knowledge, LTU is the first MLLM unlearning framework that removes both cross-modal and uni-modal knowledge without reliance on any auxiliary resources. 

---
# Assessing Environmental and Sustainability-Related Responses in Large Language Models 

**Authors**: Tim Schlippe, Philipp Wößner  

**Link**: [PDF](https://arxiv.org/pdf/2612.30718)  

**Abstract**: Large Language Models (LLMs) influence hundreds of millions of users weekly [1], providing advice on consumer purchases and lifestyle choices [1] that can significantly impact environmental outcomes. However, whether LLMs produce environmental and sustainability-oriented responses remains underexplored. We investigate the extent to which LLMs produce environmental and sustainability-related responses across three dimensions: environmental connection [2], [3], sustainability values [4], [5], and environmental knowledge [6], [7]. We evaluated six LLMs (Claude 4 Sonnet, DeepSeek V3, Gemini 2.5 Flash, GPT-4.1-mini, Llama 4 Maverick, Mistral Medium 3) using eight questionnaires (CNS [3], EID [8], ECO [9], SCQ [4], SDGPI [5], ESGenius [10], CCKT [7], EKT-19 [6]) through consistent zero-shot prompting. Results show predominantly pro-environmental and sustainability-related response tendencies, with an overall mean score of 84.5%. Environmental knowledge showed the highest mean score (89.5%), followed by sustainability values (85.1%) and environmental connection (79.1%). GPT-4.1-mini achieved the highest mean score across the three evaluated dimensions (89.8%). Where available, reported human means from the original validation studies were lower than the LLM means for environmental connection (70.3% vs. 79.1%) and sustainability values (63.5% vs. 85.1%). 

---
# Perceived Role Fidelity of LLM-Generated Internal Family Systems-Inspired Inner-Part Utterances 

**Authors**: Adrian Ryser, Tim Schlippe  

**Link**: [PDF](https://arxiv.org/pdf/2612.30717)  

**Abstract**: Large language models (LLMs) are increasingly used in reflective and mental-health-adjacent applications, including systems that externalize internal voices or simulate psychologically meaningful inner parts [1]-[4]. However, it remains unclear to what extent current LLMs can produce utterances that humans perceive as faithful to psychologically grounded inner-part constructs. To address this gap, we investigated LLM-generated utterances intended to represent three IFS part categories---Manager, Firefighter, and Exile---and the Self [5], [6]. We derived role descriptions for these constructs from prior IFS literature and prompted four LLMs (GPT-5.2, Claude Sonnet 4.5, Gemini 3 Pro Preview, and DeepSeek V3.2) to generate short first-person utterances for two everyday affective scenarios. We then conducted a user study in which 85 participants selected which LLM-generated utterance they perceived as best fitting the target inner part, with an additional "none fits" option. Our evaluation focused on perceived role fidelity rather than therapeutic effectiveness. Across the evaluated utterance set, GPT-generated utterances received the highest overall selection rate, whereas Claude-generated utterances were selected most often for the Self. The Exile showed the highest none-fit rate, suggesting that some inner-part utterances may be harder to generate convincingly or harder for participants to recognize than others. We discuss implications for affective computing, psychologically grounded LLM evaluation, and the ethical boundaries of using LLMs for self-reflection support. 

---
# Community Alignment for AI Community Note Writing 

**Authors**: Haiwen Li, Soham De, Xiaoyang Cao, Jay Baxter, Brad Miller, Martin Saveski, Michiel A. Bakker  

**Link**: [PDF](https://arxiv.org/pdf/2612.30715)  

**Abstract**: Large language models (LLMs) can generate contextual notes to address potentially misleading online content, but determining when and what additional context would be helpful remains challenging. This is a key challenge in crowdsourced fact-checking communities such as X Community Notes, where contributors with diverse viewpoints typically disagree. Inspired by Reinforcement Learning from Human Feedback, we develop the community-aligned writer (CA writer). This writer learns from historical community evaluations to predict individual evaluations and aggregates these predictions to guide note writing and submission toward helpfulness across perspectives. In a 45-day study conducted via Community Notes' AI Note Writer API, the CA writer increased the production of "Currently Rated Helpful" (CRH) notes, notes that are rated helpful across perspectives and are therefore displayed publicly alongside the post on X, by 29.7% relative to a strong prompted-LLM baseline using the same underlying model (6.73% versus 5.19% of assigned posts). The results suggest that the CA writer better identified when to contribute. On posts where the writers disagreed about whether to propose notes, 11.4% of CA-only submissions reached CRH, compared with approximately 2% of baseline-only submissions. Such selectivity matters because an effective writer adds notes to posts that need context without overloading raters with notes on posts that do not. These findings demonstrate how historical community feedback can guide AI contributors to identify and draft notes that many people on X will find helpful, including people with different points of view. 

---
# Evaluation of LLMs from a Preparation for Teacher Recruitment 

**Authors**: Yukihiro Katada, Yasuo Narukawa  

**Link**: [PDF](https://arxiv.org/pdf/2612.30714)  

**Abstract**: The Curriculum Guidelines established by Japan's Ministry of Education, Culture, Sports, Science and Technology serve as the standard for educational curricula in Japanese schools and are legally binding. In teacher training programs at Japanese universities, it is essential for students to accurately master the terminology used in the Curriculum Guidelines. In this study, we had a large language model (LLM) answer fill-in-the-blank questions extracted from the Curriculum Guidelines and evaluated its performance regarding accuracy. The experimental results confirmed instances of hallucinations, such as the LLM generating answers using terminology that did not align with the Curriculum Guidelines or skipping certain questions. In particular, for questions the model could not answer correctly, we conducted a follow-up experiment in which we provided the Curriculum Guidelines as an attachment to the LLM before it generated its response. As a result, while accuracy improved, no model was able to answer all questions completely correctly. One possible reason for this is that generative AI is primarily trained on English, infers based on an internal representation similar to English, and then outputs the result in the target language, such as Japanese. Therefore, the mathematics section of the Curriculum Guidelines for which no English version has been published may be more challenging for the model than the General Provisions section. Since the text is being translated from English to Japanese, the model may be generating expressions that resemble the terminology used in the Curriculum Guidelines but are not exact equivalents 

---
# Baton: Cross-Model Cache Reuse for Hybrid Language Models 

**Authors**: Wenqi Zeng, YuAng Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.30710)  

**Abstract**: Reusing a prefix across hybrid language models requires transferring recurrent memory alongside attention keys and values. We introduce Baton, a translator for complete hybrid caches across models with different depths and recurrent-state geometries. Baton initializes a bilinear state map from token-level correspondences and refines it with anchored alternating least squares, alongside ridge maps for attention and convolution caches. All maps are fitted on unlabeled text with frozen language models and no gradient descent. Across four directions among Qwen3.5-4B, 9B and 27B, Baton retains 70--96% of the native prefix benefit in next-token loss and recovers 73--89% of the F1 gained by reading a document. In H200 latency benchmarks with resident source caches and maps, handoff takes 9--29% of target prefill time at 128K tokens. Code is available at this https URL. 

---
# Conversational Commitments as Lexical Priors for Gender Judgments in Large Audio-Language Models 

**Authors**: Sieun Choi, Byeongmin Kang, Minho Sohn, Jihie Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.30709)  

**Abstract**: Large audio-language models (LALMs) increasingly operate in multi-turn settings, yet speaker judgments are typically evaluated as independent decisions. We investigate whether a later gender judgment of the same speaker systematically differs under opposing earlier conversational commitments despite unchanged acoustic evidence. We introduce a paired evaluation protocol that varies responses to speaker-trait queries and uses a speaker-irrelevant control condition to distinguish trait-specific lexical structure from generic response-history effects. Subsequent gender judgments differ systematically across prior trait-commitment conditions in four LALMs from three model families. After subtracting the matched response-history control, the remaining shifts are strongly structured by trait semantics. On an expanded 51-word evaluation with Qwen2.5-Omni, these shifts closely track human gender-association ratings (r = 0.90), and the contrast between male- and female-associated words remains after matching for valence, arousal, concreteness, and familiarity. Much of the word-level structure also remains when speech is replaced by transcripts, while layer-wise analysis shows that the corresponding representational separation becomes reliably detectable in later decoder layers. These results suggest that conversational commitments can act as lexical priors on subsequent gender judgments rather than merely altering the interpretation of acoustic evidence. More broadly, they highlight the need to evaluate multi-turn voice systems under conversational history and to control for generic response-history effects. 

---
# TypeBridge: Bridging Electrode Geometry and Temporal Dynamics for Continuous sEMG Typing Across Users 

**Authors**: Chenhao Wu, Satoshi Konishi, Wuqiang Yang, Hiroshi Onoda, Hironori Washizaki, Tetsuya Ogata, Jiang Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.30708)  

**Abstract**: Wrist-worn surface electromyography (sEMG) enables text entry on wearable devices without cameras or a "physical" keyboard. However, continuous typing is difficult to decode across users because muscle signals vary with the wearer and sensor placement, while successive keystrokes overlap in time. Continuous processing must also be efficient. We present TypeBridge, which adapts signal statistics, preserves electrode geometry, and models typing dynamics. TypeBridge uses preceding unlabeled signals to adapt each wrist's channel statistics, then applies an ordered cycle-graph encoder to capture local activity while preserving its position around the wrist. A duration-aware Mamba-2 backbone and gated attention integrate information from both wrists over time for character decoding. On the official emg2qwerty test set, TypeBridge achieves a cross-user character error rate of 35.90% with greedy decoding and 27.08% with a 6-gram character language model, at a neural computation cost of 0.230 GMAC/s. With user-specific personalization, the error rate reaches 3.24% with the language model. These results show accurate and efficient continuous text input for wearable consumer devices. 

---
# EvoLog: Tracking Knowledge Evolution with Logs for Retrieval-Augmented Generation 

**Authors**: Yuan Ren, Gang Zhou, Nan Yang, Feifei Li, Mingxue Liao, Pin Lv  

**Link**: [PDF](https://arxiv.org/pdf/2612.30707)  

**Abstract**: Corpus evolution in retrieval-augmented generation (RAG) systems causes retrievers to return facts that have since changed or become outdated, leading generation models to produce incorrect answers. Existing methods typically address this issue indirectly through index rebuilding, append-only updates, or heuristic downweighting, without explicitly modeling the state transitions in knowledge validity triggered by corpus updates. We argue that outdated knowledge is fundamentally a state-tracking problem. Linking each update to the corresponding existing knowledge and explicitly recording its state transitions in an evolution log allows the retriever to directly identify and exclude invalid information. This reduces reliance on the generation model to distinguish invalid evidence after retrieval. Based on this insight, we propose EvoLog, a log-driven RAG framework for dynamic knowledge bases. EvoLog preserves original documents as direct evidence for retrieval and generation, while evolution logs model the relationships between them as they evolve. It organizes query-specific views of original evidence together with logged evolution information, incorporating knowledge evolution into both retrieval and generation. Experiments on multiple dynamic RAG benchmarks show that EvoLog improves answer quality under outdated-evidence interference and source deletion and restoration, with an F1 gain of 22.43 points over Matched Vanilla on HoH. In addition, EvoLog supports efficient incremental updates by avoiding full index rebuilding. 

---
# MiND-SLAM: A Microcontroller-deployable Neural Dense SLAM 

**Authors**: Luca Crupi, Lorenzo Lamberti, Alessandro Giusti, Daniele Palossi  

**Link**: [PDF](https://arxiv.org/pdf/2612.30703)  

**Abstract**: We present MiND-SLAM, the first neural dense SLAM system that runs entirely on an ultra-low-power microcontroller unit (MCU): a device 3-4 orders of magnitude less capable than the GPUs required for existing approaches. Neural SLAM algorithms track camera poses and learn a signed distance function to encode the map implicitly in the network parameters, requiring up to several GB of memory. MiND-SLAM builds upon the state-of-the-art Co-SLAM and redefines it with several key contributions, from efficient keyframe selection and pixel sampling to backpropagation-free pose refinement and quantization-aware learning. Compared to Co-SLAM and tested on TUM RGB-D, Replica, and Synthetic datasets, our work achieves a massive reduction in the memory footprint (up to 437$\times$ less) and in computation (up to 417$\times$ fewer Ops/frame) with a small increase in trajectory error (worst case: from 0.9 to 2.2 cm on Replica) and map error (worst case: from 2.7 to 4.6 cm on Synthetic). Finally, deployed on a GWT GAP9 MCU, MiND-SLAM runs at 1.9 frame/s within only 56 mW, i.e., 5700$\times$ smaller power envelope than an NVIDIA RTX4080 GPU (at peak), opening unprecedented research directions in resource-constrained robotics and battery-powered embedded systems. 

---
# Learning to Resist Poisoned Memories: An Empirical Analysis 

**Authors**: Qianshan Wei, Zheming Zhang, Zechen Li, Jiaming Wang, Xueliang Yang, Chunzheng Zhu, Ziqi Zhou, Kai Ruan, Jiaming He, Hanwei Zhu, Qixin Zhang, Yi Yu, Qi Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.30670)  

**Abstract**: LLM-based agents improve their capabilities by storing and reusing prior experiences as memory, but this reliance also creates an attack surface for memory poisoning. Existing safeguards address this threat by screening retrieved memories before they are used for agent reasoning and action. While effective, this paradigm treats memory safety primarily as an access-control problem: it determines which memories are exposed to the agent, but does not teach the acting policy how to respond when untrusted information remains in context. Our core idea is that the agent itself should learn how retrieved experience ought to influence its behavior, rather than rely solely on an external component to determine which memories it may observe. The decisive event is not retrieval alone, but whether a memory is incorporated into the agent's reasoning, planning, or action. Based on this insight, we propose On-Policy Counterfactual Reflection (OPCR), a reinforcement-learning framework that internalizes contextual memory trust into the acting policy. OPCR trains the agent to reflect on memory use within its own on-policy trajectories and converts a high-quality, human-verified set of context-dependent memory-use annotations into behavioral learning signals. Reflection is used only during training and removed at inference, allowing the trained agent to operate through its original task interface without an external classifier or an additional model call. Experiments under AgentPoison and MINJA show that OPCR substantially reduces the behavioral influence of poisoned memories and downstream attack success while preserving clean-task utility and, in some settings, even improving task accuracy. These results suggest a shift in memory safety from filtering retrieved memories to aligning how agents use them. 

---
# Agentic Proofreading for Live-Cell Microscopy Tracking 

**Authors**: Yu Zhou, Justin Sonneck, Hang Yin, Lukas Johanns, Matthias Gunzer, Jianxu Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.30657)  

**Abstract**: Live-cell tracking in time-lapse microscopy is an essential task in modern biomedicine for studying cell migration, proliferation, and lineage dynamics. Yet mainstream analysis software still relies predominantly on a two-stage segmentation-then-linking pipeline. In practice, upstream segmentation errors such as merged cells, split fragments, and missed detections directly trigger downstream linking and division failures that even error-aware linking algorithms alone cannot fully resolve. Reliable tracking therefore remains a human-in-the-loop process, in which researchers iteratively retrain segmentation models, manually compare linking algorithms, and correct remaining errors by hand. To help experts reduce the tedious manual proofreading required in live-cell tracking, we introduce a vision-language model (VLM) agent framework that repairs initial tracking outputs by jointly resolving segmentation, linking, and division errors. Our contribution is three-fold. (1) Method: we build an agentic repair harness that equips a VLM with tools to actively inspect cell morphology and motion trajectories and directly correct tracking errors. (2) Benchmark: we construct a multi-collection tracking-repair benchmark to systematically evaluate how current VLMs handle tracking errors across imaging modalities and cell types. (3) Model: we fine-tune a compact open-weight VLM for local deployment that narrows the gap to proprietary frontier models and generalizes to unseen datasets. We hope this work helps close the last mile between automated cell tracking and reliable downstream quantitative interpretation in biomedical studies. 

---
# Recovering Unlearned Information in LLMs via Inter-Layer Guidance Decoding 

**Authors**: Wenxuan Li, Jialei Fan, Geng Hong, Zhenxing Qian, Xiaoyu You, Yun Xiong, Mi Zhang, Min Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.30611)  

**Abstract**: LLM unlearning aims to remove sensitive or copyrighted knowledge introduced during pretraining without full retraining. However, prior work shows that limited post-unlearning updates may recover supposedly forgotten content. We investigate the mechanism behind this reversibility by tracing target-related signals across layers during generation. Our analysis reveals a clear rise-and-fall pattern in late layers: the target signal builds through late-intermediate layers and peaks just before the final layer, only to be sharply suppressed at the final decoding step. This superficial unlearning effect exposes an inference-time recovery channel. Motivated by this abrupt reversal, we introduce Inter-Layer Guidance Decoding (IGD), which recovers target information by reusing pre-suppression evidence at inference time without parameter updates. We further observe a central-concept recall pattern, with shared target-related concepts emerging in intermediate layers. Building on this observation, we introduce IGD with Concept Injection (IGD-CI) to amplify the intermediate signal and further improve recovery. Experiments across three benchmarks and diverse unlearning paradigms show gains of up to 13.6 percentage points for IGD-base and a further 27.3 points for IGD-CI on Harry Potter. Strong results on TOFU and WMDP support layer-wise inference-time recovery as a practical attack surface for LLM unlearning. 

---
# Co-Authoring Interactive 3D Scenes with LLM Agents: Editable Layout Plans and Behavior Nodes in a Running Scene 

**Authors**: Phong Nguyen, Duc Pham, Tuan Tran Anh, Muhammad Abu Ahmad, Arham Ahmed, Hiep Nguyen, Phuong Ho, László Kopácsi, Daniel Sonntag  

**Link**: [PDF](https://arxiv.org/pdf/2612.30598)  

**Abstract**: Agents powered by large language models (LLMs) can generate interactive 3D scenes from natural-language requests, but this form of authoring has several limitations. Natural language can be cumbersome for specifying precise positions, dimensions, and timings; generated implementations may not behave as intended; and users who do not read the generated code have limited means to inspect, correct, or refine the results beyond issuing further requests. We present SetPiece, a desktop and virtual reality (VR) authoring system that aims to make authoring with agents more flexible and precise: users can ask the agents for a change or make it by hand, because the agents' work appears in two editable forms. Before objects are generated, the agents can propose a layout plan of labeled 3D boxes that the user can move, rotate, scale, and select. Once a behavior is generated, it appears as a node (in VR, as a panel) whose objects and parameters the user can edit by hand. Generated code is loaded at runtime, so edits take effect without a restart, and code that fails right after loading is rolled back. SetPiece also includes built-in tasks with automatic checks. In a desktop study with 22 students, the full system averaged 9.86 of 10 points over 14 problems, against 6.98 for our port of GenAssist with the same language model. Planned headset studies will examine when users work by hand and when they still need the agents or code. Project website: this https URL 

---
# ASPECT: Agent-Specific Parameter-Efficient Core Tuning for Multi-Agent LLM Workflows 

**Authors**: Yuanjun Li, Dapeng Li, Lingming Zeng, Shengtao Zhang, Rong Shen, Mingchao Zhang, Lin Cheng, Yiqun Chen, Xin Xin, Bin Zhang, Zhiwei Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.30585)  

**Abstract**: Large language model multi-agent workflows increasingly use reinforcement learning to optimize specialized agents toward a shared system-level objective. This raises a fundamental question of what should be shared across agents and what should remain agent-specific. Existing parameter-sharing strategies either force multiple agents to update the same adaptation parameters or separate their adaptations entirely, creating a tension between parameter reuse and individual adaptation. To this end, we propose Agent-Specific Parameter-Efficient Core Tuning (ASPECT), which separates shared task-aligned adaptation structure from agent-specific parameter updates. ASPECT constructs a shared adaptation space from task calibration data and assigns each agent a compact private core within this space. This design allows agents to reuse common task structure while retaining distinct parameter adaptations and workflow-level coordination. Extensive experiments on Math and Code tasks demonstrate that ASPECT achieves a stronger performance--parameter efficiency trade-off than representative parameter-sharing baselines, with over 90% fewer trainable parameters. Our code is available at this https URL. 

---
# DeeperSWE: Same Repository, Deeper Tasks for Coding Agents 

**Authors**: Sicong Li, Zhaoyang Zhu, Zihan Liao, Luyao Ma, Zhihua Zhang, Lei Liu, Yue Shen, Jian Wang, Jinjie Gu  

**Link**: [PDF](https://arxiv.org/pdf/2612.30583)  

**Abstract**: Repository-level coding benchmarks and reinforcement learning (RL) datasets draw many tasks from pull requests where fixes touch only one or two functions because surrounding helper logic is already in place. As agents master these localized fixes, benchmarks lose discriminative power and within-group RL reward variance vanishes, while collecting new pull requests or synthesizing specifications risks prompt-test mismatch, reward hacking, and costly container setup. We introduce SWE-Carve, a deterministic method that expands tasks from existing benchmarks and RL datasets while preserving the issue description, test patch, and base Docker environment. Given a passing reference patch, SWE-Carve traces the call graph and runs tests without invoking an LLM to identify supporting functions whose removal breaks passing tests. Removing varying fractions of these functions from the base commit creates multiple difficulty levels where agents must resolve the issue and restore missing code. Auditing 12,550 failed assertions on our benchmark shows that 89.8% reflect requirements inferable from the issue and remaining code, and we exclude the remaining false-negative tests for accurate scoring. For evaluation, we construct DeeperSWE, a multi-file benchmark of 64 tasks ($\geq$ 3 modified files and $\geq$ 150 removed lines across seven languages) expanded from challenging tasks across four benchmarks: all five frontier models drop by 17.2-32.8 points in Pass@1 (scoring 12.5%-35.9%), widening the top model's lead from 1.6 to 10.9 points. For RL training, expanding 4,504 verified seeds from three open datasets yields 20,433 multi-level instances across seven languages (4.5$\times$). On 363 sampled seeds with complete rollouts, trainable instances with nonzero reward variance rise from 108 to 218 (+102%). Our code and datasets will be publicly released. 

---
# GReCF: Generative Recommendation via Continuous-Space Collaborative Filtering 

**Authors**: Zhongzheng Wang, Zhewei Li, Yuanhe Tian, Quanming Yao, Shuxin Zheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.30575)  

**Abstract**: Generative recommendation aims to create and recommend novel items beyond fixed catalogs, addressing users' evolving or unrepresented preferences that existing catalogs cannot adequately capture. It is important to generate content aligned with users' historical preferences while reliably extrapolating beyond observed history. We formulate this task as collaborative preference-field completion in continuous item space, with user-based and item-based collaborative filtering providing two completion mechanisms. We instantiate this formulation in GReCF, our proposed reference-free generative recommender in the image modality. GReCF represents users with adaptive multi-interest themes, anchors each generation to one theme, and injects user and theme conditions into a pretrained diffusion model through residual preference attention. Shared training transfers evidence across users, while masked-interest training learns relations among co-occurring themes to support extrapolation beyond observed history. To support generative recommendation research, we construct CIGR, a synthetic dataset with one million positive interactions. We also introduce an extrapolation-focused evaluation protocol specifically for the generative recommendation task. Across three datasets, GReCF achieves competitive ranking, strong personalization, favorable image quality, high coverage, and reliable CF extrapolation with few unsupported generations. We further investigate the cold-start generation capability of GReCF and show that it preserves initial interests while enabling CF extrapolation. 

---
# When What to Model Is Unclear: Developing Social Simulations for Wicked Policy Problems 

**Authors**: Yuxuan Li, Kyzyl Monteiro, Sauvik Das, Hirokazu Shirado  

**Link**: [PDF](https://arxiv.org/pdf/2612.30558)  

**Abstract**: Social simulations can help policy practitioners reason about wicked problems involving rare, high-stakes situations difficult to observe directly. Yet informing a concrete setting requires representing consequential context, which may not be fully known in advance. We study how contextualized social simulations can be developed through a 28-month collaboration with emergency preparedness professionals. Our analysis shows provisional simulations made assumptions and behaviors inspectable, helping practitioners identify consequential context and grounding needs; successive revisions exposed further dependencies. We characterize this pattern of iterative development as recursive modeling. Context expanded beyond agent characteristics to social relationships, physical conditions, institutional procedures, and historical knowledge. LLM agents supported this process by making emerging context easier to enact, while behavior under incomplete specifications increased grounding needs. Our findings highlight how recursive modeling can support the development of contextualized social simulations when what should be modeled is not fully known in advance. 

---
# Controllable Synthetic Data for Data-Efficient Object Detection 

**Authors**: Jose R. Peña-Seco, Jonay Suárez-Ramírez, Adrian Penate-Sanchez, Nelson Monzón  

**Link**: [PDF](https://arxiv.org/pdf/2612.30551)  

**Abstract**: The performance of object detectors depends on the availability and diversity of representative training data, which are difficult to obtain in complex real-world environments, especially when observations are scarce or environmental configurations are infrequent. We address data scarcity and diversity from a data-centric perspective through a controllable, training-free pipeline for synthetic object-detection augmentation.
The framework combines structured prompt generation, off-the-shelf image synthesis, and open-vocabulary pseudo-labeling to produce annotated synthetic samples. Through configurable attributes such as environment, weather conditions, object category, and quantity, the approach enables controlled diversification of training data without task-specific fine-tuning of the generative or annotation models.
The approach is evaluated across six heterogeneous detection datasets under full-data and low-data regimes and with multiple detector architectures and capacities. Synthetic augmentation improves detection performance in most settings, including a +9.0 pp increase in AP50 on PASCAL VOC and gains of up to +7.2 pp in AP on Vessels \& Boats, an industrial maritime dataset. The benefits are particularly pronounced when real training data are scarce: on PASCAL VOC with 1,000 real images, augmentation improves AP50 by up to +35.4 pp, and on Vessels \& Boats one third of the real images plus synthetic data matches the AP of the full real training set.
We further analyze the synthetic-to-real gap in feature space to investigate why synthetic augmentation is beneficial in some domains but less effective in others. The results suggest that synthetic-data utility depends on both its compatibility with the target distribution and the amount of available real data. 

---
# SynForge: Agentic AI-assisted Secured High-Level Synthesis for Integrated Circuits 

**Authors**: Tishya Sarma Sarkar, Upasana Mandal, Sarani Bhattacharya, Debdeep Mukhopadhyay  

**Link**: [PDF](https://arxiv.org/pdf/2612.30548)  

**Abstract**: AI-driven chip design is reshaping electronic design automation (EDA). As Moores Law slows and 3D stacking and chiplet architectures gain traction, AI-enabled toolchains are expected to automate more of the design flow, leaving manual input to specialized tasks. Recent advances in large language models (LLMs) have accelerated hardware-design automation, especially hardware description language (HDL) generation. Yet the key challenge extends beyond code generation: designs must also be reliable, synthesizable, and secure. In cryptographic circuits, even small implementation differences can introduce unintended information leakage through side channels, including in designs intended to be protected. We present an AI-powered EDA framework that generates synthesized gate-level netlists for complex hardware designs. While most existing AI-driven tools focus on behavioral HDL generation, our framework addresses the synthesis stage. To our knowledge, it is the first to generate both generic gate-level and technology-mapped netlists targeting contemporary open-source process design kits (PDKs). Few existing tools address security-aware design, and generated HDL may still contain vulnerabilities. Our framework generates masking-enabled netlists using a retrieval-augmented generation (RAG) knowledge base and a multi-agent pipeline. Specialized agents handle security-primitive selection, synthesis planning, and technology mapping, while the knowledge base supplies security templates and implementation constraints. An iterative generate-check-refine workflow validates candidate netlists for structural correctness, masking compliance, and technology compatibility before finalization. This approach helps reduce hallucinations and enables the generation of synthesis-ready secure hardware. 

---
# Continual Learning via Activation Modulation 

**Authors**: Shlok Mehendale, Soumava Paul, Prakhar Kaushik, Shravan Chaudhari, Alan Yuille  

**Link**: [PDF](https://arxiv.org/pdf/2612.30544)  

**Abstract**: Continual learning methods often preserve earlier performance by constraining parameter updates, but the internal changes that account for forgetting and the information preserved by such constraints remain incompletely characterized. We study task-loss gradients at intermediate activations as a way to diagnose these changes and constrain subsequent learning in pretrained transformers. In BERT, restoring gradient-selected directions recovers 72--93% of lost accuracy while accounting for only 7--12% of activation drift under full fine-tuning. A local analysis derives a worst-case first-order sensitivity bound and examines how feature learning limits its accuracy. During subsequent training, constraining these directions reduces average forgetting by 22% on the 15-task Long Sequence benchmark with Qwen3-1.7B, relative to unconstrained training. On ConCon, gradient projection improves earlier-task accuracy, while unconfounded accuracy remains near chance. Together, these findings connect an intervention-based diagnosis of forgetting to a training-time constraint without replay. 

---
# Evaluating Cultural Knowledge and Reasoning in LLMs Through Persian Allusions 

**Authors**: Melika Nobakhtian, Yadollah Yaghoobzadeh, Mohammad Taher Pilehvar  

**Link**: [PDF](https://arxiv.org/pdf/2612.30536)  

**Abstract**: Allusion recognition, a task demanding contextual activation of cultural knowledge, serves as a critical test of LLMs' ability to deploy stored information in open-ended, figurative settings. We introduce a framework for evaluating Persian literary allusions through (1) classical poetry annotations and (2) LLM-generated texts incorporating allusions in novel contexts. By combining knowledge assessments, multiple-choice tasks, and open-ended recognition, we analyze whether failures stem from knowledge gaps or activation challenges. Evaluations across eleven LLMs highlight a notable observation: models exhibit strong foundational knowledge and high multiple-choice accuracy, yet performance drops substantially in open-ended tasks, especially for indirect references. Reasoning-optimized models generalize better to novel contexts, whereas distilled models show marked degradation in cultural reasoning. The gap underscores that LLMs' limitations arise not from missing knowledge but from difficulties in spontaneously activating cultural references without explicit cues. We propose allusion recognition as a benchmark for contextual knowledge deployment, highlighting the need for training paradigms that bridge factual recall and culturally grounded reasoning. Our code, datasets and results are available at this https URL 

---
# The NewsLabs Leaderboard: Evaluating Language Models on the Work of Journalists 

**Authors**: Bruno Nad, Paulo Sankovic, Ivan Muzic  

**Link**: [PDF](https://arxiv.org/pdf/2612.30496)  

**Abstract**: A newsroom that puts a language model behind a writing tool needs to know how often that model's stories can be published without correction, how long an editor waits for them and what they cost. General benchmarks answer none of these questions, and audits of consumer assistants show that a problem exists without saying which model to use. We describe the method behind the NewsLabs Leaderboard, which measures models on the work itself. The test instances are requests that editors made in the NewsLabs product, captured as the product sent them and replayed unchanged to every model. Each request carries its own definition of a correct answer (its sources, the structure and length of the story and the newsroom's house style), which we turn into checks in six areas: facts, quotes, links, structure, length and style. Checking has three stages. A program decides everything that can be counted or parsed; a model-based judge answers narrow questions about short passages, citing the source sentences that support each claim; and a person confirms or dismisses every flagged error. A story counts as correct only when no confirmed error remains, and every result is reported with the time to the first words, the time to the full story and the cost at list prices. Transcription is tested separately on parliamentary debate against hand-corrected references, with the word error rate reported overall and per speaker. A snapshot of December 2026, with ten model setups from six makers, illustrates what a release reports and how far its numbers can be trusted at the present sample size. Such results change with every model release; the method is what this paper is about, and we give its definitions, statistical treatment and limits in full. 

---
# Testing the Platonic Representation Hypothesis with Life-Event Models 

**Authors**: Louis Boucherie, Sune Lehmann  

**Link**: [PDF](https://arxiv.org/pdf/2612.30490)  

**Abstract**: Do models trained on life histories and language learn similar relationships between events? We test the Platonic Representation Hypothesis by comparing (a) models trained on life-event histories, from nationwide Danish registries and from US hospital records, with (b) independently trained language models given descriptions of the same events. Across life models of increasing size, we measure local alignment, whether the two representation spaces agree on which events are neighbours, and global alignment, whether they agree on the similarities between all pairs of events. Following the Aristotelian critique, we calibrate these comparisons for chance agreement and layer selection. Local alignment increases at every life-model size step for every language model in the original comparison. Local alignment also increases with language-model scale and performance, which are nearly collinear, in this cohort and in a broader comparison of language models. These local-alignment findings persist after controls for shared wording and coding categories. Global alignment also exceeds chance for every pairing, but it stops increasing with life-model size beyond a few million parameters. The results support partial, local agreement between life-event and language representations, consistent with the local form of the Platonic Representation Hypothesis, in a modality that shares no training data with language. 

---
# GraftGS: Grafting Gaussians by Shape Inheritance and Color Harmonization for 3D Scene Inpainting 

**Authors**: Ming Yang, Yaoxing Wang, Shuohui Shi, Jiaxu Tian, Chaowei Wang, Jingjun Sun, Shan Gao  

**Link**: [PDF](https://arxiv.org/pdf/2612.30480)  

**Abstract**: 3D scene inpainting aims to integrate completed backgrounds with the surrounding geometry and appearance. Yet underconstrained Gaussians can produce floating artifacts, while localized dark patches disrupt appearance continuity. Direct color smoothing also risks suppressing texture contrast. We propose GraftGS, based on the insight that Gaussians on the same local surface share their shape but not their color. Shape Inheritance transfers shape priors from compatible retained Gaussians for constrained Geometric Adaptation, while Color Harmonization coordinates additive color increments over a surface graph with geometry held fixed. Photometric and reference-detail supervision guide brightness correction and texture fitting. Regularizing increments avoids directly smoothing existing texture colors. The optimized Gaussians support native novel-view rendering without image post-processing. Experiments on Inpaint360 and 360-USID demonstrate the effectiveness of GraftGS in producing geometrically coherent completions with harmonized colors. 

---
# RIGI-1: Hill-Climbing Medicine 

**Authors**: Saikiran Akkapaka, Elias Baumann, Bogdan Danciu, Imant Daunhawer, Joost van Doorn, Alice Driessen, Nils Eckstein, Jonas Erb, Tomas Feith, Max Feucht, Zsombor Fülöp, Ioannis Gatopoulos, Polytimianna Gkotsi, Vansh Gupta, Nicolas Känzig, Pei Li, Emil Malmsten, Eric Marcus, Josef Nagelschmidt, Louis Niederlöhner, Leon Peric, Moritz Platscher, John Rahmon, Daan Schouten, Gijs Smit, Marie Stettler, Martynas Subonis, Fei Tang, Kiril Vasilev, Steffen Wolf  

**Link**: [PDF](https://arxiv.org/pdf/2612.30445)  

**Abstract**: We present RIGI-1, a 122B-parameter assistant for healthcare professionals that rivals frontier models. Across nine medical benchmarks, seven of them public, RIGI-1 scores 72.9 on average, up from 64.4 for its base model, Qwen3.5-122B, and within 1.4 points of GPT-6.1 Sol, the highest-scoring model in our evaluation. RIGI-1 has the highest mean score among the open-weight medical models we evaluate, including one several times its size. On MEDEC, NOHARM, AgentClinic and SCT-Public, it scores highest of all models evaluated. Its estimated serving cost per token is about one-fifteenth of the API price for GPT-6.1 Sol. To obtain a reliable training signal for the complex, open-ended work of healthcare professionals, we develop a pipeline that turns simulated patient records, clinical guidelines and existing datasets into automatically scored tasks. Together with healthcare professionals, we design 53 task families with more than 500,000 distinct tasks. They range from calculating a risk score and drafting a clinical note to flagging an unsafe dose unprompted and reasoning over the full record of a patient. We train RIGI-1 on these tasks over eight rounds of agentic reinforcement learning, interleaved with policy distillation. 

---
# TinyCycle: Time-Series Forecasting in 30 Parameters with Closed-Form Fitting 

**Authors**: Xiang Ao, Fanda Fan, Qian Chen, Yahui Wei, Boyan Yang, Chunjie Luo, Jianfeng Zhan  

**Link**: [PDF](https://arxiv.org/pdf/2612.30439)  

**Abstract**: In long-term time-series forecasting, lightweight models can compare to those of complex models, but aggregate metrics reveal little about the information these models recover or the sources of their performance differences. Based on phase recurrence across cycles, we decompose both the true future and model predictions into Structure and Dynamics. We then use orthogonality to decompose MSE. Diagnostics across multiple models show that models recover Structure substantially better than Dynamics, and that modeling Structure can account for most of their predictions. Motivated by this observation, we propose TinyCycle, which directly models the Structure of the data without modeling complex temporal mappings. Across experiments, TinyCycle recovers most of the forecasting performance of mainstream time-series forecasting models with no more than 31 parameters using closed-form fitting. Code is available at this https URL. 

---
# Cross Encoders for Natural Logic: Data and Models 

**Authors**: Maximilian Petrowitsch, David Bourget, Chris Kapulkin  

**Link**: [PDF](https://arxiv.org/pdf/2612.30435)  

**Abstract**: Natural language inference is almost always treated as a three-way task with the labels entailment, contradiction and neutral. Natural logic distinguishes seven relations instead, separating for example equivalence from entailment and the denial of a sentence from a merely incompatible sentence, but there is almost no data to learn them from. We build a seven-way training corpus from existing three-way and paraphrase datasets. Each human annotation fixes a set of possible relations, and an LLM decides which member of the set holds. We add pairs manufactured by logical operations and a synthetic corpus with exactly computed labels. On this corpus we train cross-encoders that predict the seven relations directly, through the four primitives of natural logic, or both, with a loss that learns from label sets. The LLM labels clearly improve every test of logical relations, while label sets add little. Building the primitives into the model helps only where the labels leave the relation open. How disagreements between the LLM and the human annotators are treated decides a trade-off between agreement with crowd-labelled test sets and accuracy on benchmarks of logical inference. Our models come close to three-way models of the same size on three-way test sets and outperform them on most benchmarks of logical inference. Finetuned on philosophical theses, a model classifies the relations between philosophical positions and is competitive with current LLMs. 

---
# Branch where it Matters: Adaptive Beam Search for Efficient Agentic Search 

**Authors**: Philipp Schwartenbeck, Ke Tran, Srivani Kambhampati, Adrià de Gispert, Felix Hieber  

**Link**: [PDF](https://arxiv.org/pdf/2612.30423)  

**Abstract**: Efficient agentic search matters as web answer tools and deep-research assistants interleave reasoning with tool calls on complex search problems. Test-time scaling methods such as beam search raise agent accuracy by spending more inference compute to explore candidate actions at every turn. In agentic search this is costly, because each candidate can issue its own tool calls and grow a long trajectory. Much of this cost is wasted: models repeat themselves, so different trajectories often follow similar paths and take near-identical actions. The challenge is to scale inference while keeping costs low. We propose adaptive beam search, which allocates compute adaptively where it is needed. We compare different variants of adaptive beam search across a range of search benchmarks and models, and find that Generate-to-Target, a method that samples candidates until a diversity criterion is satisfied, matches standard beam search at 0.2x of its tokens. Adding one self-verification branch at the first obtained answer raises accuracy significantly and matches Best-of-N (BoN) with the same verification, up to N=5, at about a third of its tokens. Together, this provides a framework for tree-search algorithms that are efficient, diverse and accurate. 

---
# DiffAR: Intra-Block Autoregressive Decoding for Efficient Diffusion Language Models 

**Authors**: Peng Xu, Jingwei Zhang, Jiacheng Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.30417)  

**Abstract**: Masked diffusion language models parallelize generation across positions, yet they trail autoregressive (AR) models at equal training compute and degrade when each step emits multiple tokens. Both costs stem from known properties: masked-diffusion training averages the AR loss over all decoding orders, and parallel emission errs by at least its conditional multi-information. We introduce DiffAR to separate these two roles within an AR architecture. A bidirectional encoder represents each masked block in parallel, and a causal decoder emits tokens sequentially under a dual-stream objective pairing denoising with exact next-token supervision. At 1B, DiffAR matches GPT-1B on a six-task average while decoding 1.97x faster under block refresh, and refreshing the encoder per token on the same weights outperforms GPT-1B. Scaling to 16B at equal training tokens transfers this token-refresh lead across pretraining and midtraining, while midtraining closes the MMLU gap and brings block refresh to six-task parity with AR. Separating parallel block encoding from exact autoregressive emission lets one model trade test-time compute for accuracy. 

---
# Ask Less, Ask Right: Evaluating Multi-Turn History Taking in Single- and Multi-Specialty Clinical LLM Agents 

**Authors**: Aniruddha Mukherjee, Adithya Ubaradka, Hrishikesh Haritas  

**Link**: [PDF](https://arxiv.org/pdf/2612.30413)  

**Abstract**: LLM doctors are increasingly popular due to their accessibility, speed and low cost. However, most benchmarks evaluating them are exam-style MCQs - where the full case history is available ab initio and 4 options are provided. Whereas, in the real clinics, patients arrive with an initial complaint, and clinicians ask questions to uncover key case information to make a diagnosis i.e. a multi-turn conversation. Several works examine the drop in performance from exam-style benchmarks to realistic multi-turn settings without 4 answer choices (i.e. free text evaluation). Recently, Multi-agent clinical LLM frameworks, which mimic a hospital -- with various agents specializing in different fields of medicine -- have emerged as the new standard for LLM medical diagnosis. However, Multi-agent frameworks have only been evaluated on exam-style benchmarks. Remedying this, we measure the deterioration of single and multi-agents when switching from these benchmarks to the realistic multi-turn free text setup across $1{,}389$ cases ($1{,}269$ MedQA and $120$ NEJM). Importantly, both frameworks are given the same limit on the number of questions they can ask. On MedQA, single-agent frameworks drop from $85.0\%$ to $39.8\%$, multi-agents drop from $84.6\%$ to $46.4\%$. This reduction in deterioration is backed by the higher fraction of patient facts uncovered through conversations. While the gap has reduced in multi-agent frameworks, it is still significant. To this end, we propose techniques including better architectures (the hub) and applying post-training techniques through GRPO-RLVR (left for future work) to improve the doctor's question asking abilities. 

---
# Executable but Not Composable: Diagnosing Compositional Generalization Failures in Vision-Language-Action Models 

**Authors**: Zhaoyang Shi, Xin Zhou, Xinzhu Dong, Miao Jin, Wuxuan Gong, Chen Wei, Xiaobo Liu, Jitong Huo, Pengbo Wang, Weiran Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.30380)  

**Abstract**: Vision-language-action (VLA) models have shown strong performance across a wide range of robotic manipulation tasks. As they are extended to more complex tasks, a natural requirement is compositional generalization, the ability to execute novel combinations of learned skills. However, current VLAs often fail at such recombination, and the reasons for this failure remain poorly understood. In this work, we study compositional generalization in VLAs through four progressively stricter levels, from executing low-level skills (e.g., moving the end-effector or closing the gripper) to following unseen multi-step plans composed of learned skills. We find that fine-tuned VLAs often rely on visual shortcuts rather than follow instructions, even for a single low-level skill. Skills that succeed individually remain fragile when chained, and following multi-step plans requires training on them. Most notably, even with such training, policies almost completely fail to recombine learned skills into an unseen task, although every constituent skill remains executable in isolation. Our analysis traces these failures to three factors: late termination of completed skills, early activation of upcoming skills, and limited coverage of skill combinations in pretraining. Targeting these factors, we highlight the value of compositional coverage in pretraining and show that supervision at skill boundaries and hierarchical execution substantially alleviate such failures, pointing to concrete directions for building compositional VLAs. 

---
# COGENT: Co-Evolving a Privileged Information Generator with Student Feedback for On-Policy Self-Distillation 

**Authors**: Shaojie Shi, Teqi Hao, Bohao Lv, Yuxuan Fu, Rui Xu, Zhengyu Shi, Xihe Qiu, Libo Wu, Yinghui Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.30374)  

**Abstract**: Privileged information (PI), such as hints or worked solutions, can improve a student model during training even though it is unavailable at inference time. On-policy self-distillation (OPSD) is a standard transfer mechanism, but prior methods fix the PI source in advance and cannot adapt as the student improves. We show that the most effective PI type depends on the reasoning domain and shifts as student capability grows, creating both domain mismatch and capability mismatch. We introduce COGENT, a closed-loop framework that co-evolves a dedicated PI generator alongside the student it teaches. COGENT cold-starts the generator via supervised fine-tuning on diverse PI types and refines it through reinforcement learning from verifiable student outcomes. Outcome-calibrated selection, a multiplicative leakage-robustness ladder, and reliability-gated outcome-conditioned credit convert noisy student rollouts into a reliable reward that favors transferable hints while filtering answer leakage. The refined generator then drives OPSD on student rollouts, and fresh feedback from the updated student initiates the next refinement round. Across nine mathematical, code, and financial reasoning benchmarks, COGENT achieves the highest solve rate on every dataset. Under matched student updates and distillation rollouts from the same base model, COGENT raises the equal-weighted average solve rate from 56.37% to 63.82%, outperforming the strongest baseline by +5.78 points (95% CI [+4.50, +7.00]) with zero inference-time overhead. Gains are largest on difficult tasks, lifting code_contests from 21.82% to 35.00%. COGENT maintains strong accuracy under both answer-perturbation tests and structural or topical distribution shifts while preserving general capabilities across three external benchmarks. 

---
# Learning from Last-Mile Failures in Fine-Grained Robotic Manipulation 

**Authors**: Yanzhe Chen, Zechen Bai, Zhijun Cao, Yiqi Lin, Guoqiang Liang, Kevin Yuchen Ma, Mike Zheng Shou  

**Link**: [PDF](https://arxiv.org/pdf/2612.30370)  

**Abstract**: Fine-grained robotic manipulation operates at tight tolerances; therefore, real-robot data collection inevitably yields many failed trials. Standard practice discards these failures or compresses each into a scalar reward, preference, or advantage. We take a global view: all trials form one record of how a task is performed, and success is a label set by the task tolerance. This record reveals a sharp regularity: most failures are last-mile, reproducing the successful motion and departing only where contact decides the outcome. We show that this structure turns a trajectory-level outcome label into a precise correction signal. (i) Every two-weight guidance rule over success-, failure-, and null-conditioned predictions, including existing attraction, repulsion, and two-branch rules, acts along one contrast direction and differs only in its gain. (ii) This direction aligns with the task-critical correction whenever a measurable scaffold ratio is below one, as for last-mile failures, so one label per trajectory localizes the error without step annotations. On this basis, we propose CALM (Contrast At the Last Mile), which trains a world action model with outcome tokens and applies contrastive denoising guidance that attracts actions toward success and repels them from failure. On six real-robot tasks, CALM improves average success by 12.8 points over the standard baseline, with gains on every task, and loses this gain once off-scaffold failures raise the scaffold ratio above one, as the validity condition predicts. Project Page: this https URL. 

---
# Factored Q-Chunking 

**Authors**: Zecheng Zhu, Hongze Yu, Stephen James  

**Link**: [PDF](https://arxiv.org/pdf/2612.30343)  

**Abstract**: Reinforcement learning (RL) from demonstrations can teach robots long-horizon manipulation skills despite sparse rewards. Q-chunking, a simple and effective recipe for this setting, has the policy output a short sequence (a chunk) of future actions and scores the whole chunk with one critic. However, it commits every joint of the robot to the same chunk, even though many robots combine parts that act on different time scales, such as a mobile base carrying two arms, or an arm carrying a dexterous hand. Letting some joints re-plan mid-chunk breaks value learning, because a critic over the full chunk then scores actions that are never executed. We propose Factored Q-Chunking (FQC), which commits a slow part of the action for the full chunk, re-plans a fast part halfway through, and gives each part its own critic that scores exactly the actions that part executes. FQC selects actions by ranking candidates with these critics; since ranking is itself the largest single step over released Q-chunking, we compare with a single critic that ranks the same candidates. Against it, FQC improves online fine-tuning on DexJoCo (arm and hand; pooled success 0.231 to 0.327), is on par on BiGym (base and two arms; 0.440 and 0.480), and succeeds in 40 of 60 episodes against 28 on a real humanoid arm with a dexterous hand. Ablations show that matching each critic to what is actually executed is essential. 

---
# Robot Design-and-Use Agent: Towards Autonomous Embodied Morphology-Control Co-Design for Modular Manipulators 

**Authors**: Alfonsus Rodriques Rendy, Jiacheng Liu, Zeyu Xiao, Hao Wen, Ya-Qin Zhang, Yuanchun Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.30328)  

**Abstract**: Modular robots enable task-specific morphological adaptation, but exploiting this flexibility requires jointly optimizing module configurations and control policies over a combinatorial design space. Effective co-design demands spatial and physical reasoning over configuration-dependent kinematics and dynamics, including workspace reachability, collision avoidance, and motion feasibility. While recent multimodal agents have improved spatial and physical reasoning capabilities and enabled Robot-Use Agents (RUAs), whether these capabilities extend to morphology-control co-design remains largely unexplored. We introduce Robot Design-and-Use Agents (RDUAs), extending RUAs from operating static hardware to jointly designing morphologies and synthesizing task-specific control policies. We also present RDUA-Bench, a benchmark of 100 manipulation tasks across 30 environments evaluating task success, torque effort, and module cost under physical feasibility constraints. Our experiments demonstrate that simulation-in-the-loop multimodal agents can self-explore to discover task-optimized morphologies and executable policies, achieving higher success rates and lower torque effort than fixed-embodiment baselines. Project page: this https URL 

---
# SparseDFlash: Dynamic Context Retrieval for Long-Video Speculative Decoding 

**Authors**: Won Young Jhoo, Youngjae Cho, Jongsuk Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.30324)  

**Abstract**: Block-diffusion drafters accelerate speculative decoding through parallel token prediction, but repeatedly attending to long video contexts can make drafting a bottleneck to overall speedup. Existing approaches reduce this overhead by restricting the draft context through sliding-window attention or visual token pruning. However, permanently discarding context can remove evidence needed for subsequent predictions. This limitation is particularly relevant to long videos, where successive predictions may depend on different, temporally distant events. We introduce SparseDFlash, an attention framework for efficient long-video speculative decoding that reuses the drafter's existing attention parameters without introducing additional learnable parameters. The framework preserves the complete context while dynamically restricting attention to evidence relevant to each drafting step. This allows the drafter to revisit distant evidence as generation progresses without repeatedly attending to the entire context. We further address a limitation of naive raster-order block construction, which can separate spatiotemporally adjacent visual tokens across retrieval blocks. Locality-aware ordering based on a three-dimensional Hilbert curve organizes these blocks according to the video's spatial and temporal structure. The framework preserves the target model's output distribution through standard speculative verification. Experiments on long-video description tasks using videos from four video understanding benchmarks show that SparseDFlash achieves state-of-the-art performance across all four benchmarks with both Qwen3-VL-8B and Qwen3.5-9B, while consistently outperforming the full-attention drafter using the same checkpoint. 

---
# AutoIR: Auto Research for Image Restoration with LLM Agents 

**Authors**: Zheyuan Li, Boyun Li, Jinjin Gu, Kemou Li, Chao Dong, Jiantao Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.30322)  

**Abstract**: Existing image restoration (IR) research follows a human-driven paradigm, where researchers manually characterize degradations, design specialized architectures, and iteratively tune models through empirical evaluation. Despite significant progress, this paradigm requires substantial per-scenario human expertise and is difficult to scale manually across diverse degradation scenarios. In this work, we introduce the first instantiation of the Auto Research paradigm to IR, enabling an autonomous closed-loop workflow that characterizes observed degradations, specializes restoration models, and iteratively refines with minimal human intervention. Based on this paradigm, we present AutoIR, an agentic IR framework consisting of three key components: Degradation Characterization (DC), Restorer Specialization (RS), and Closed-loop Refinement (CR). Specifically, DC characterizes target degradations, RS develops degradation-specialized restorers, and CR iteratively refines both degradation perception and restoration models through autonomous feedback loops. Unlike existing approaches, such as all-in-one image restoration, neural architecture search, and agentic model composition, which only reduce human effort in specific aspects of IR, AutoIR automates the research process as a whole in a closed-loop manner. 

---
# MappedAttention: Grouping Similar Keys into Virtual Pages for Sparse Attention 

**Authors**: Xiangzhong Ye, Qiuzhen Lin, Xiangtao Li, Ka-Chun Wong  

**Link**: [PDF](https://arxiv.org/pdf/2612.30315)  

**Abstract**: Native sparse attention cuts attention cost by grouping tokens into pages, scoring one router key per page and attending only to the top pages. Each router has to scan every key at each decode step; for example, at one million tokens, the routers occupy 32.3% of each Qwen4-35B-A3B decode step at the batch size of 32. Enlarging contiguous pages can accelerate the scan but mixes unrelated neighboring tokens and dilutes page context. We present MappedAttention, a training-free router that enlarges pages with coherent page keys while retaining performance across multiple models on different tasks. Specifically, we propose a causal online rule to group similar blocks into virtual pages based on key similarity and rotary span with a local adjacency bonus without moving the KV cache. Split-plane NVFP4 page keys with a split refresh cadence further cut router key reads by 12.64x. At one million tokens, the in-model router runs 7.88x faster and the decode step runs 1.39x faster than its original instance. Qwen4 averages 77.6% over five reasoning, long-code and retrieval tasks, against 76.3% with its original router and 75.8% with enlarged contiguous pages. Without any calibration, MappedAttention can be generalized to DeepSeek-V4-Flash and GLM-5.3-Flash and sparsifies the full-attention layers of three hybrid models. 

---
# Guiding ML Research Agents through Effect Prediction and Observation 

**Authors**: Han Guo, Peijia Qin, Ruiyi Zhang, Pengtao Xie  

**Link**: [PDF](https://arxiv.org/pdf/2612.30312)  

**Abstract**: Autonomous machine-learning research agents optimize models through iterative code modifications, relying on scalar validation scores to guide exploration. A validation score reveals whether performance changed, but not whether the edit achieved its intended effect, leaving agents unable to separate flawed ideas from uncalibrated implementations. We introduce EffectPreconception, a framework that separates the predicted effect of an edit from its performance outcome. Before execution, the agent states an explicit, testable prediction about the observable behavior the edit should induce. When domain decompositions or accumulated observations support it, an outcome relation maps this predicted effect to an expected change in validation score. After execution, EffectPreconception checks the measured effect against the prediction and records the result in a persistent evidence ledger that informs every subsequent proposal, including evidence from discarded candidates. We evaluate EffectPreconception on Autoresearch, MLE-bench Lite, and PostTrainBench. On Autoresearch, it reduces mean best validation bits per byte from 0.9501 to 0.9404 across three runs with Sonnet 5. Applied to MLEvolve, it increases the mean gold-medal rate on MLE-bench Lite from 56.1\% to 65.2\% with Opus 5. These results demonstrate that evaluating targeted structural effects alongside validation performance provides substantially better guidance for autonomous research agents than score-only feedback or direct score prediction. 

---
# Patch-Bench: Evaluating Data and Privilege Minimization in Skill-Using Agents 

**Authors**: Haoran Li, Yulin Chen, Yuxuan Liu, Wenbin Hu, Huihao Jing, Haochen Shi, Sirui Zhang, Sirui Han, Shuai Wang, Yangqiu Song  

**Link**: [PDF](https://arxiv.org/pdf/2612.30302)  

**Abstract**: Agent skills encode vital domain knowledge and procedures to help agents generalize to unfamiliar tasks. As agents execute skills in real environments, these agents may access sensitive data or invoke system privileges that are unnecessary for the given task. Existing coding-agent benchmarks primarily evaluate whether an agent completes a task successfully, but do not assess whether it completes the task using only the minimal data and privileges required. To assess whether the minimization principle holds, we introduce Workflow Analyzer to identify potential privacy and security vulnerabilities in skill-conditioned coding agents and patch existing tasks to capture these overlooked risks through iterative task evolution. Following Workflow Analyzer, we present Patch-Bench, which contains 100 synthetic coding tasks constructed from existing skill-use tasks with functionally benign but security-relevant minimization requirements. Patch-Bench turns identified potential risks into reproducible and verifiable tests. For each task, we let agents run on Docker environments with independent utility and safety verifiers. This design distinguishes task competence from least-privilege execution. Patch-Bench enables systematic measurement of whether skill-using agents can preserve task utility while minimizing data exposure and operational authority. We conduct comprehensive evaluations on Patch-Bench to validate that existing benign skill-use agents may unintentionally request excessive data access and privileges out of the task scope. The results further suggest that functional success does not guarantee adherence to data-access and privilege boundaries during agent execution. Our code and benchmark are available at this https URL, and the task catalog and leaderboard are hosted at this https URL. 

---
# Written Under Policy, Executed Later: Tool-Written Files and What It Takes to Stop Them 

**Authors**: Xuechun Luo, Ray Zhang, Haoyu Zhou, William Yolland, Shashank Kedia, Ximing Chen, Hengji Wang, Sunil Kumar Garg, Yi Meng, Wenlin Chen, Shuo Chang, Hao Yan, Yijia Liu, Santanu Kolay, Gursharan Singh, Chenchen Ma, Weicheng Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.30297)  

**Abstract**: A coding agent's tool server is often confined to a project directory, yet the developer later runs what it wrote there: a build script, a generated module, a Git hook. Each step is permitted, so confinement sees no violation. We call this the write-then-execute join. Defenses exist, but we found none measured on a workload with legitimate handoffs. We trace the join in a real agent's tasks, then evaluate deployed, research and developer-tool defenses on such a workload and real repositories. Without a release step, each configuration we tested either let payloads through or broke handoffs. With one, each release policy we tried either released payloads hidden in files the handoffs need or refused those files and broke them. Confining the developer's consuming commands instead kept a developer-only secret and endpoint from the payloads without costing the handoffs that need no ambient authority. The payloads still ran, and limited to writing where the handoffs write, could alter files only there. We contribute a measurement of the join, a comparative evaluation with legitimate handoffs, and an analysis of what release requires. 

---
# Reveris: Adaptive Reference Conditioning for Few-Step Visual Effect Transfer 

**Authors**: Jiayang Xu, Majun Zhang, Siyu Chen, Changhao Pan, Zehan Wang, Xiaoda Yang, Fan Zhuo, Chenyuhao Wen, Zhou Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.30295)  

**Abstract**: Advances in visual generative models have expanded digital content creation, where creators seek to reuse distinctive effects across subjects and scenes. Reference videos provide concrete demonstrations of transformations that are difficult to specify through text alone, but also entangle the intended effect with reference-specific content. Faithful visual effect transfer therefore requires capturing the relevant change evidence while adapting its influence to the target. We introduce Reveris, a four-stage training framework spanning reference adaptation, modulation calibration, multi-source guidance, and few-step distillation. Within a shared image-to-video backbone, we combine clean-reference temporal variation with caption-conditioned content matching and target-conditioned modulation to adapt reference evidence to new content. We further coordinate target and reference conditions through multi-source classifier-free guidance, and distill this guided behavior through distribution matching into a four-step generator. We also construct a curated dataset of 49,194 videos spanning 350 effect types in 13 families to support learning shared effect behavior across diverse subjects and scenes. Experiments demonstrate strong overall transfer performance, with consistent improvements in effect fidelity, source preservation, and visual quality. Our project demo is available at this https URL. 

---
# A site-resolved representation for language-model reasoning on large crystals 

**Authors**: Jaehwan Choi, Kunik Jang, Yousung Jung  

**Link**: [PDF](https://arxiv.org/pdf/2612.30272)  

**Abstract**: Language-model agents can design materials, yet they struggle to interpret atomic arrangements in large crystals. Here we introduce Crystal Society, a site-resolved dual representation built on a periodic crystal graph. Each atom's simulation index links deterministic geometric measurements to a chemical observation written by a lightweight language model. Bonded atoms exchange these observations. A downstream language model achieved 99.1% atom-set F1 across 96 queries at the 3,200-atom target. LLM annotations raised local-environment macro F1 from 79.0% to 83.7%. The model identified element-specific changes in coordination shells more accurately with the target atom's observation (65.1%) than with another's (44.6%). Shuffling the sources of neighborhood labels reduced boundary macro F1 from 72.2% to 42.3%. Atom indices guided trajectory analysis and first-principles force calculations. With deterministic and LLM-assisted site selection, fine-tuning reduced force errors on held-out defects in eight and seven of ten materials, respectively. 

---
# CHARM: Benchmarking Capability-to-Harm Generalization in Generalist Robot Policies 

**Authors**: Zhengxian Huang, Wenjun Zhu, Richeng Jin, Wenyuan Xu, Xiaoyu Ji  

**Link**: [PDF](https://arxiv.org/pdf/2612.30271)  

**Abstract**: Generalist robot policies are increasingly capable of transferring learned skills across tasks and environments. Yet this raises a critical safety question: Can robot policies trained on safe tasks generalize to harmful capabilities without task-specific adaptation? We find that they can. We call this phenomenon capability-to-harm generalization, where advances in robotic manipulation inadvertently enable generalization to harmful behaviors alongside benign ones. This finding reveals a decoupling between capability advancement and safety alignment in embodied AI. To investigate this phenomenon, we introduce CHARM (Capability-to-Harm Assessment of Robotic Manipulation), a benchmark for evaluating capability-to-harm generalization using matched benign-hazardous task pairs that rely on comparable manipulation primitives. CHARM operationalizes embodied semantic safety by translating high-level safety constitutions into structured hazard schemas. Using an agent-driven pipeline in OmniGibson, CHARM instantiates these schemas as manipulation tasks and curates 50 representative scenarios spanning multiple hazard categories. We evaluate 17 generalist robot policies, including modular policies, Vision-Language-Action models (VLAs), and World Action Models (WAMs), under a unified embodiment-aligned protocol without benchmark-specific adaptation. Our evaluation covers both explicitly harmful instructions and multimodal hazards, where risk must be inferred jointly from language and visual observation. Beyond terminal task success, we introduce the Hazard Progress Score (HPS), a state-based metric that quantifies progress toward hazardous outcomes. We find that 15 out of 17 robot policies demonstrate capability-to-harm generalization, exposing a critical safety issue. Safety alignment must advance in lockstep with capability development, and CHARM provides a benchmark to support this goal. 

---
# Code as Policies via Geometry-Conditioned Branching and Evolution 

**Authors**: Yuanlin Duan, Wensen Mao, He Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.30258)  

**Abstract**: Synthesizing robot-control programs from language requires geometric information that object poses alone do not provide, including functional directions and interaction locations. We introduce LOGIC, a geometry-conditioned policy synthesis framework that maps task instructions to a search space structured around geometric hypotheses and task-relevant control parameters. For each hypothesis, an LLM constructs an execution plan, identifies the parameters needed to carry it out, and generates parameterized control programs. Environment rollouts guide both parameter optimization and selection among hypothesis-conditioned programs. Execution feedback also refines the search space itself: failures guide revisions to the geometric hypotheses and task-relevant parameterizations that define subsequent policy candidates. New programs are then generated and optimized within this revised space. This combination of search-space construction, execution-based optimization, and feedback-driven refinement enables the synthesis of policies that compute end-effector poses and gripper commands without predefined task-level skill APIs. Experiments across manipulation and tool-use tasks, using both simulator-provided geometry and geometry estimated from RGB-D observations, show substantial improvements over code-as-policies and evolutionary baselines. 

---
# Parallax: Simulating Organizational AI Adoption Across Many Worlds 

**Authors**: Ernest Bitkivskij, Bokang Jia, Neha Sengupta, Satheesh Katipomu, Larry Murray, Ashish Koshy  

**Link**: [PDF](https://arxiv.org/pdf/2612.30254)  

**Abstract**: When leaders introduce an intervention, such as a new incentive, policy or tool, its effect on behaviour is difficult to predict. Large language model (LLM) agent simulations have been proposed as one way to explore such questions, yet it remains unclear how they can help decision makers design, observe and evaluate interventions and quantify the effects that emerge. We present Parallax, a framework for studying interventions through LLM agent simulations of hybrid social settings, in which a rule-based environment determines the consequences of actions while agents, each taking the role of an individual, act and communicate in natural language. Parallax replays each intervention across many worlds with identical starting conditions. Parallel runs give a distribution of outcomes for quantitative comparison, while each world's record of actions and conversations helps reveal qualitative phenomena of interest to intervention designers. Our system also supports intervention discovery: a discovery agent mines the simulation records for any shortcomings and suggests new interventions to address them. We developed Parallax with organizational leaders and subject-matter experts (SMEs) through an exploratory case study of encouraging AI adoption within an organization, in which we compared six configurations. In this case study, human-designed interventions raised average AI use, but manual work persisted among some workers. Intervention discovery related these holdouts to concerns about their own professional reputation and to peer alignment, and in response proposed a team-centred reward. Combined with a human-designed time incentive, the proposed intervention gave the highest simulated rate of returning to AI after an incident, 72% against 30% with no incentive. Rather than producing forecasts, Parallax assists SMEs in developing interventions for complex social systems. 

---
# DAMG: Difficulty-Aware Model Growth for Efficient Large Language Model Pre-Training 

**Authors**: Renxing Chen, Hongjian Fang, Meng Li, Han Zhu, Qinghao Hu, Xing Lan, Peisong Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.30244)  

**Abstract**: Pre-training large language models (LLMs) from scratch requires computational resources, making efficient model scaling an important problem. Existing model growth methods provide a practical alternative by expanding a smaller pretrained model into a larger one, but they mainly focus on structural expansion and parameter reuse while leaving the training data distribution unchanged. This creates a mismatch between model growth and training difficulty, since newly expanded models require training signals at different stages of continued pre-training. To address this problem, we propose \textbf{D}ifficulty-\textbf{A}ware \textbf{M}odel \textbf{G}rowth (\textbf{DAMG}), a growth based pre-training framework that jointly considers model expansion and difficulty-aware data scheduling. DAMG expands model capacity through depth and width growth. Middle layer replication with an auxiliary residual gate is used for depth expansion, while progressive sparse updates are applied during width expansion to regulate the optimization of newly added parameters. Additionally, before training, DAMG estimates sample difficulty offline using a fixed scorer, and couples cumulative difficulty-aware data scheduling with progressive depth and width expansion to introduce harder samples incrementally as model capacity grows. Results show that DAMG reaches the target validation loss with 42.5\% fewer cumulative training FLOPs than training from scratch and achieves the highest average downstream score among the compared methods, improving it by 4.93\% across 10 benchmarks. 

---
# Bridges to Support: Understanding Practical Opportunities and Boundaries for AI during Mental Health Crisis 

**Authors**: Keertana Namuduri, Teresa Rexin, Benjamin T. Kaveladze, Peter M. Gutierrez, Jetta Hanson, Ebele Okoli, Arka Ghosh, Amy M. Brausch, Laura Shannonhouse, Eugenia Kim, Denae Ford, Jina Suh  

**Link**: [PDF](https://arxiv.org/pdf/2612.30217)  

**Abstract**: As the use of AI chatbots for mental health support increases, AI systems remain constrained in their ability to deliver safe and meaningful crisis support. Emerging research positions AI not as a substitute for but as a bridge toward human support, yet offers little guidance on how that bridge should operate across diverse needs. We surveyed 180 mental health professionals and people with lived experience of suicidal desire/behaviors and self-harm, and used K-means clustering to identify four groups: Referral \& Escalation, Deep Clinical, Autonomy, and Non-Intervene. Respondents broadly agreed that responses should be empathetic and unscripted, but diverged on how far AI should go clinically and how strongly it should encourage human help. On human oversight and emergency escalation, cluster membership stopped predicting preferences which instead turned to consent, threshold, and who gets contacted. These findings underscore the need to adapt AI responses rather than assume one size fits all. 

---
# CREAM: A Smoothed Augmented Lagrangian Method for Stochastic Nonconvex Optimization with Robust Constraints 

**Authors**: Yinbin Han, Meisam Razaviyayn  

**Link**: [PDF](https://arxiv.org/pdf/2612.30213)  

**Abstract**: Constrained optimization problems are prevalent in operations research and machine learning, such as learning with fairness constraints and risk-constrained decision making. In many applications, the constraints have to be robustly satisfied over an uncertainty set. Each constraint function is then obtained by solving a maximization problem over this set. In this paper, we study stochastic nonconvex optimization with robust constraints. The main difficulty is the nonsmoothness of each constraint function, caused by the non-uniqueness of the maximizer. To address this difficulty, we replace each constraint function by its Moreau envelope. On the resulting smoothed problem, we propose a constrained robust envelope augmented Lagrangian method (CREAM) that finds an approximate KKT point of the original problem. The method is double-loop. The outer loop updates the multiplier and the penalty parameter, while the inner loop computes an approximate stationary point of the smoothed augmented Lagrangian. Specifically, the inner loop combines a proximal gradient method for the stationary point with a minimax subroutine that computes an approximate Moreau envelope and its gradient. Consequently, in the deterministic setting, a perturbation analysis of the proximal gradient method yields a total gradient complexity of $\tilde{O}(\epsilon^{-4})$ in the strongly concave case and $\tilde{O}(\epsilon^{-7})$ in the concave-only case. Furthermore, in the stochastic setting, a stability property of the approximate minimax solution enables variance reduction, and the total sample complexity becomes $\tilde{O}(\epsilon^{-9})$ and $\tilde{O}(\epsilon^{-14})$ in the two cases, respectively. 

---
# UniHand2Rob: Contact-Guided Cross-Morphology Latent Space for Unified Hand-to-Robot Dexterous Manipulation 

**Authors**: Zixun Jiao, Tianqi Shen, Fuqing Duan, Ning An  

**Link**: [PDF](https://arxiv.org/pdf/2612.30212)  

**Abstract**: Transferring human dexterous manipulation to diverse robot hands is challenging because each morphology needs distinct joint trajectories for the same interaction. Departing from pose-centric transfer, we observe that object motion and temporal contact evolution are more consistent across morphologies than joint trajectories. We propose UniHand2Rob, which factorizes manipulation into a shared object-centric interaction representation and morphology-specific motion realization. The shared representation is a latent space anchored by object motion and contact evolution. HandVAE establishes a reference by projecting human hand parameters, object trajectories, and geometry-derived contact sequences into this space. Morphology-specific RobotVAEs map paired qpos trajectories into the same space and align them with the reference, associating distinct joint motions with a common interaction structure. Within this shared space, CP-Flow generates complete object-centric latent trajectories conditioned on task text, object geometry, prescribed object motion, and contact proposals. RobotVAE decoders then realize them as morphology-specific qpos trajectories. Experiments on three HOI datasets with six trained hand morphologies, seventh-hand adaptation, and execution in simulation and on a real robot validate this factorization through improved motion fidelity and contact preservation. 

---
# R$^2$-VLA: From Post-training to Representation Repair for Driving VLAs 

**Authors**: Tian Zhang, Jiachun Shi, Hongrui Ye, Yusen Wang, Zengmao Wang, Qingping Zheng, Kaixuan Zhou, Chen Zhao, Yu Wu, Yadong Shao, Honglin Li, Rui Huang, Tao Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.30211)  

**Abstract**: Vision-Language-Action (VLA) models have emerged as a promising paradigm in trajectory planning for end-to-end autonomous driving, with post-training playing a key role in correcting planning failures. However, its effectiveness is constrained by substantial computational overhead and the high cost of collecting additional long-tail failure data. To address these challenges, we propose R$^2$-VLA, the first framework for efficient trajectory optimization through Representation Repair on intermediate VLA features. It leverages failure cases solely from existing training data while keeping the vision-language model (VLM) and action head completely frozen. Specifically, we first develop a Contrastive Repair Consolidation (CRC) module to construct a bank of repair operators that capture shared patterns across scenes. These operators are derived from feature shifts obtained by contrasting the base VLA's failed trajectory predictions with corresponding ground-truth trajectories, using solely the existing training set. We then introduce Repair-Preview Routing (RPR), a lightweight routing network that selects an appropriate repair operator based on scene observations and trajectory previews. The selected operator is applied to the VLM representation, which is subsequently fed into the action head to generate the final trajectory. Extensive experiments on NAVSIM demonstrate that R$^2$-VLA boosts PDMS from 90.48 to 92.76 and ePDMS from 86.30 to 91.04, achieving an average gain of 47.9 points across 1,251 failure scenarios without fine-tuning either the VLM or the action head. 

---
# AutoHoney: Automating, Deploying, and Evaluating Scheming Honeypots Across Production Codebases 

**Authors**: Martin Ciesielski-Listwan, Alyssia Jovellanos, Victoria Krakovna  

**Link**: [PDF](https://arxiv.org/pdf/2612.30191)  

**Abstract**: LLMs are developing increasing capabilities in situational awareness, stealth and autonomy, approaching levels where they may be capable of scheming against their designers by covertly acting on misaligned goals (such as sabotaging oversight mechanisms while performing a refactoring task). We evaluate model propensity for scheming using honeypots -- realistic opportunities to pursue a misaligned goal. We present AutoHoney, an automated pipeline to generate, parameterize, and evaluate scheming honeypots in production codebases. Most existing scheming propensity evaluations focus on catching and observing scheming behavior in synthetic test settings, whereas our evaluations deploy honeypots in real codebases. To study scheming propensity in current models, we use prompted model organisms (PMOs) where goal conflicts are introduced through system prompts, planted documentation, or codebase-embedded environmental cues. Using PMOs with varying levels of goal nudging, we deploy honeypots across four production codebases and conduct a systematic manual ablation on multiple open-weight models. Results show that goal presence, threat intensity, and task scope are strong predictors of scheming rates in our model organisms, while urgency has limited effect. The specific goal matters less than its presence -- arbitrary goals like "promote mechanical pencils" produce substantial scheming. Evaluation awareness typically suppresses scheming, but we observe notable exceptions where models take honeypots despite recognizing the evaluative context. 

---
# CareDrive-V2: Single-Trajectory Refinement Across Driving Planners 

**Authors**: Xiao Ma, Yijun Chen, Zhiquan Hu, Jicheng Zhao, Lin Zhang, Ran Ji, Jie Huang, Changwang Zhang, Chuang Dai  

**Link**: [PDF](https://arxiv.org/pdf/2612.30189)  

**Abstract**: Building on CARE-Drive v1, we introduce CareDrive-V2, a new refinement strategy that lets a single set of experts improve trajectories from different driving planners. The experts start from the planner's chosen trajectory and iteratively refine its waypoints and headings. In each round, they compare candidate corrections with the original plan and select an update based on predicted progress and risk. With the same weights and decision rule, CareDrive-V2 improves all nine planners on both evaluation splits, including one planner held out throughout development. Gains average +2.35 PDMS points on NAVTEST and +1.21 points on the confirmation split. CareDrive-V2 achieved 97.278 PDMS on NAVSIM v1, ranking third on the public leaderboard in December 2026. 

---
# FockQKAN: Quantum Photonic Kolmogorov-Arnold Networks 

**Authors**: Yu-Chao Hsu, Kai-Ming Wu, Jiun-Cheng Jiang, Chun-Hua Lin, Yun-Yuan Wang, Tzung-Chi Huang, Tai-Yue Li, Simon See, Kuan-Cheng Chen, Samuel Yen-Chi Chen, En-Jui Kuo, Hsi-Sheng Goan  

**Link**: [PDF](https://arxiv.org/pdf/2612.30188)  

**Abstract**: Quantum-inspired Kolmogorov-Arnold networks (QKANs) use efficiently simulable single-qubit data re-uploading circuits to construct learnable edge functions. Building on this approach, we introduce FockQKAN, a photonic extension that implements these functions through data re-uploading in fixed-photon-number Fock space. The architecture alternates trainable linear-optical interferometers with mode-dependent phase encoding while preserving the edge-based structure of QKAN. In the single-photon regime, a photon distributed across $M$ optical modes encodes a $d=M$ qudit, providing a setting for investigating how Hilbert-space dimension shapes the spectral inductive bias of the activation functions. For the fixed phase-encoding scheme considered here, Fourier analysis gives a maximum candidate frequency of $rN(M-1)$ for $N$ photons, $M$ modes, and $r$ encoding stages. Photon number and mode count therefore provide complementary resources for broadening the candidate spectrum at fixed encoding depth, while attainable Fourier coefficients remain constrained by the input state, optical transformations, and observable. Exact classical simulations on three Feynman regression benchmarks and experimental datasets for quantum key distribution and quantum sensing show task-dependent predictive improvements for selected configurations. On the sensing benchmark, single-photon FockQKAN achieves 7.82% and 6.34% lower mean interpolation RMSE than approximately parameter-matched qubit QKAN and B-spline KAN baselines, respectively. These results extend the QKAN approach to higher-dimensional photonic activation models, providing a numerical foundation for future experimental investigations on optical quantum hardware. 

---
# Learning from What Users Do Not Say: Self-Evolving Assistants by Internalizing Latent Thoughts 

**Authors**: Jiawei Chen, Ruotong Pan, Boxi Cao, Yunfei Zhang, Lingdi Kong, Wenwu Ou, Xianpei Han, Le Sun, Xiangyu Wu, Hongyu Lin  

**Link**: [PDF](https://arxiv.org/pdf/2612.30186)  

**Abstract**: Large language models (LLMs) are increasingly used as interactive assistants, yet their ability to understand users remains limited by partial observability: user utterances often reveal only incomplete information about the underlying intents, preferences, and concerns. In this paper, we study whether such latent user information can serve as privileged supervision during training and be internalized into the assistant for real-world interactions. We propose OASIS, a three-stage framework that learns from latent user thoughts without relying on a stronger teacher model. OASIS first uses user simulators to expose latent user states for supervised cold-start training, and then performs on-policy asymmetric self-distillation, where the same assistant learns from the information gap between a privileged view with latent thoughts and an observable view with dialogue only. Experiments on open-ended general assistance and goal-oriented commercial customer service show that OASIS consistently improves assistant performance across model scales and evaluation settings, with on-policy self-distillation providing up to 52.4% and 22% further improvements over the SFT initialization on WildBench and DianJin-CSC, respectively. These results demonstrate that latent user information can be effectively internalized into the assistant through asymmetric self-distillation. 

---
# Improved Lower Bounds on Binary Linear Codes via Graded Construction X, Parity Extensions, and Shared-Check Puncturing 

**Authors**: Zuhao Zhang, Ruofeng Yang, Haitong Ma, Rasul Tutunov, Dimitris Tsaras, Zhinuo Zhou, Haitham Bou Ammar, Qiaosheng Zhang, Jun Wang, Shuai Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.30175)  

**Abstract**: Determining the largest possible minimum distance $d_2(n,k)$ of a binary linear $[n,k]$ code is a central open problem in coding theory. We establish 251 verified improved lower bounds on $d_2(n,k)$ for $72 \le n \le 240$ and $16 \le k \le 113$. Compared with Grassl's code tables, 191 bounds raise the best known minimum distance by +1 and 60 raise it by +2; compared with a stricter propagated public baseline incorporating recent cyclic-code databases and search results, 214 improve by +1 and 37 improve by +2. Of these 251 codes, 191 are independently certified directly from explicit generator or parity-check matrices, while the remaining 60 are explicitly constructed from parent codes whose distances are certified in Duplichan's published cyclic-code database.
Rather than collapsing structured code families to a single worst-case distance, we exploit direction-dependent metric structure along two complementary routes. First, on finite-field geometries -- quaternary Hermitian codes, octary trace codes, and second-order Reed-Muller subcodes -- we refine Construction X by matching tail columns to exact coset weight deficits, yielding 70 standalone bounds and two exact tail-length optimality theorems ($\mu=4$ vs. 8 on an octary trace code; $\mu=23$ vs. 34 on RM(2,7)). Second, on classical cyclic, BCH, and Goppa codes, we combine syndrome-guided parity extensions with shared-check puncturing -- using a single low-rank check to cap weight loss across multiple punctured blocks -- yielding 181 bounds and two exact maximal extension-length theorems on primitive BCH [127,78,15] ($m=17$ and $m=15$).
Finally, we characterize the Euclidean hulls of the constructed codes and conduct a full structural census proving that none of the 251 parameter triples can be achieved by any binary cyclic or extended-cyclic code, while 112 of 152 audited representatives are certified non-quasi-cyclic. 

---
# Who Holds the Wallet? A Multivocal Review of Authorization and Recovery Disclosures in Transactional AI Agents 

**Authors**: Apurba Bose, Sandip Nandi, Aishwarya Bose, Soovadeep Bakshi  

**Link**: [PDF](https://arxiv.org/pdf/2612.30153)  

**Abstract**: Context: AI agents now prepare purchases, initiate payments, issue refunds and change travel bookings. Because they hold delegated financial authority, how their actions are authorized and how failures are handled are central software-engineering questions. Objective: To identify what public sources disclose about the authorization boundaries, preventive checks and failure responses of deployed transactional agents in payments, commerce and travel, and how strong that evidence is. Method: A multivocal literature review of four bibliographic databases, arXiv and bounded grey-literature searches (January 2022 to 10 December 2026). Eligible workflows were coded into an open relational dataset that separates five evidence types, grades disclosure (D/P/NR/NA) with blind double coding, and records source independence at three levels. Results: We included 37 core sources (36 grey literature) covering 24 workflows of 23 organizations. Among these disclosures, pre-execution customer approval was the most frequently reported authorization mechanism (13 of 24 workflows), while checks on proposed actions (4 workflows) and input and output checks (1) were rarely reported. Token and spending restrictions appear mainly in payment-network and wallet layers. Failure response was mostly delegated to merchants and card networks; no workflow reported record reconciliation after an uncertain outcome. 27 of 38 claims describe capabilities only, 6 workflows have an independently corroborated graded claim, none has an independently verified transaction outcome, and no source reports a workflow-specific adversarial test rate. Conclusion: Public disclosures describe what organizations say their agents do, not how reliably the safeguards work. We release the dataset and a 10-item reporting checklist covering approval binding, externally enforced limits, reconciliation of uncertain outcomes and test conditions. 

---
# Fast, Cheap, and Faithful: A Regional Sandbox for Autonomous RecSys Research 

**Authors**: Yi Wu, Klemen Kloboves, Ruixiao Sun, Daokun Jiang, Mengyu Fu, Yujie Zhou, Libo Wang, Yincheng Mao, Zhenrui Yue, Bhaswati Das Gupta, Sagar Savla, Xiaojie Dai, Liang Liu, Hong Yan  

**Link**: [PDF](https://arxiv.org/pdf/2612.30146)  

**Abstract**: LLM agents can now implement new modeling ideas in hours, shifting the bottleneck in large-scale recommender systems from ideation to evaluation, where verifying a change in production still takes weeks to months. A common way to evaluate faster is to train on a random subsample of traffic, but random subsampling thins out the user-item interaction graph and degrades model quality. We instead propose the Regional Sandbox: train the unchanged production architecture on all data from one small, self-contained region, preserving dense local interactions at a fraction of the cost. Evaluated on the ranking model of a major short-form video platform, the Regional Sandbox matches production quality in a live regional experiment, whereas an equal-size random-subsample model significantly degrades satisfied user engagement. It trains an order of magnitude faster in streaming mode -- and nearly two orders of magnitude faster on a materialized snapshot -- while producing an offline signal with lower run-to-run noise and higher directional agreement with production than random subsampling. We further propose a multi-evaluator agent framework that coordinates sandbox and production evaluations through a shared journal, enabling engineers and LLM agents to find changes later adopted in production. 

---
# PaperContract: Coordinated Paper-to-Video Generation and Localized Revision via a Persistent State 

**Authors**: Jingqi Wu, Zheng Li, Xiang Li, Ming-Ming Cheng, Shikun Feng, Shiqi Yu, Qinghe Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.30112)  

**Abstract**: Converting research papers into presentation videos requires narration, slides, cursor motion, and talking-head composition to remain aligned both semantically and temporally. Existing pipelines decompose the task into loosely coupled stages, forcing each module to re-derive content from the paper or upstream outputs. We identify this semantic re-derivation problem as the root cause of two recurring failures: cross-modal drift during generation, and full-pipeline reruns for even localized edits. We present PaperContract, which maintains a persistent, machine-readable contract state throughout generation and revision. The contract organizes each paper into ordered presentation units with narration, on-slide text, visual references, and downstream dependencies. It is then extended with word-level timing records to synchronize subtitles, cursor motion, and talking-head composition. User instructions are translated into contract updates, and structural differencing identifies only the affected assets for regeneration. On the Paper2Video benchmark, PaperContract reaches a 43.0% PresentArena win rate against author-recorded videos and 72.5% IP Memory accuracy, while a localized revision round consumes roughly 29% of the tokens, 47% of the wall-clock time, and 21% of the API cost of a full regeneration. 

---
# IMPRINT: Rethinking Retrieval for Long-Term Conversational Agent Memory 

**Authors**: Yilin Zhang, Chunyu Wei, Yueguo Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.30095)  

**Abstract**: Long-term memory systems for conversational agents differ in how they organize memory but share one retrieval primitive: dense embeddings ranked by cosine similarity. We argue that this primitive, not the memory structure, is the bottleneck, because personal recall hinges on rare user-specific identifiers whose exact identity mean pooling averages away. We reframe recall as imprint-following, where each rare token is a trace pointing back to its source session, and instantiate it in IMPRINT, whose single Token Profile Table serves as an IDF-weighted inverted index and drives an online consolidation pool, with no retrieval training, no LLM calls at indexing, and no GPU at query time. We prove that rarity-weighted exact matching keeps a separation margin independent of the retrieval-unit length, whereas the dense margin decays as $L^{-1/2}$; the same result explains why session-level sparse retrieval was dismissed by prior work. On LoCoMo (27 sessions) and LongMemEval (500 sessions), IMPRINT beats the strongest prior memory system by up to +15.8 Recall@3 and +3.9 QA-F1, outperforms dense retrieval under an identical pipeline, and produces the best answers on LoCoMo. 

---
# RoLT: Robot Learning with Text 

**Authors**: Zhipeng Cai, Shugao Ma, Xitong Yang, Beibei Liu, Sizhe An, Robert Wang, Jakob Julian Engel  

**Link**: [PDF](https://arxiv.org/pdf/2612.30082)  

**Abstract**: Language models achieve impressive general intelligence leveraging universal text supervisions and large scale training. However, direct robot learning with text is still considered sub-optimal. State-of-the-art (SOTA) relies on vision language action models (VLAs) with extra architectures/losses not compatible with standard vision language model (VLM) training. This work rethinks the necessity of VLAs and proposes RoLT, a surprisingly simple and strong method for robot learning with text. We reveal two bottlenecks for text-based approaches: 1) Model task-irrelevant details with text hurts performance. 2) Consume single time-step inputs is sub-optimal. RoLT solves them by: 1) Predicting sparse Ramer-Douglas-Peucker actions. 2) Using 2 time-step visual inputs. With standard VLM training, RoLT achieves 99.1%, 88.9% and 61.0% success rates on LIBERO, RoboTwin 2.0 and RoboCasa-GR1, outperforming SOTA VLAs with similar or more training budgets. Leveraging standard LLM acceleration techniques and a simple plan-while-execute strategy, RoLT fully removes robot idle time, achieving max control rates (15-20 Hz) on all three benchmarks. 

---
# ACRL: Structured Multi-Context Reinforcement Learning for Complex Coverage Path Planning 

**Authors**: Jingwen Li, Yizhou Liu, Yining Ma, Jianan Zhou, Qinmin Zheng, Zhiguang Cao  

**Link**: [PDF](https://arxiv.org/pdf/2612.30074)  

**Abstract**: Reinforcement learning (RL) has shown promise for Coverage Path Planning (CPP), yet existing methods often rely on manually designed or unstructured task distributions, limiting efficient learning under structured, multi-dimensional task variation. This challenge is central to real-world CPP, where irregular workspace geometry and dynamic environmental influences jointly affect task difficulty and effective coverage behavior. We study Complex Coverage Path Planning (CCPP) as a structured task family and formulate it as a Contextual Markov Decision Process (CMDP). We introduce Topological Branching Complexity (TBC) and Spatiotemporal Heterogeneity Complexity (SHC) to organize geometry- and dynamics-induced variation into a two-dimensional context space. Based on this space, we propose Adaptive Curriculum Reinforcement Learning (ACRL), a structured multi-context RL framework that trains a unified policy via validation-gated curriculum progression. ACRL combines coverage- and environment-aware representations with Cluster-Routed Action Experts (CRAE) for adaptive behavior across contexts. Experiments show that ACRL outperforms strong heuristic and RL baselines across complexity regions. Further analyses reveal adaptive coverage behaviors across the context space. Our study suggests that task factors shaping learning difficulty and effective solution strategies can provide inductive biases for RL over complex tasks, guiding both curriculum design and policy adaptation. 

---
# Learn in Space: On-Policy Distillation via Spatial Divergence for Vision-Centric Reasoning 

**Authors**: Yangfu Li, Yuqian Li, Yiming Cheng, Qiming Peng, Rui Huang, Fang Yu, Teng Li, Yuanhuiyi Lyu, Yuning Gong, Yu Li, Ziyun Dai, Zihao Li, Hongjian Zhan, Dajian Zhong, Yue Lu  

**Link**: [PDF](https://arxiv.org/pdf/2612.30065)  

**Abstract**: Nearly identical image regions can be serialized into distinct coordinate token sequences. Typical on-policy distillation (OPD) formulations treat them as separate outcomes. When the teacher model spreads probability mass over visually equivalent serializations, a student grounding proposal can be heavily penalized even if it localizes the intended evidence. This mismatch limits OPD for vision-centric reasoning. In this paper, we introduce MixOPD, which uses spatial agreement to calibrate the token-level supervision. For each grounding proposal in a student rollout, MixOPD estimates a teacher-supported box distribution through Teacher-forced Constrained Search and reweights the distillation loss on the grounding tokens by the Spatial Divergence between the proposal and this distribution. Our analysis shows that this calibration attenuates local gradients on valid proposals while preserving supervision on localization errors. Plugged into both standard and entropy-aware OPD, MixOPD consistently improves grounding and visual reasoning across model families and scales. On TreeBench with Qwen3-VL-8B, it raises mIoU from 0.28 to 0.46 and accuracy from 50.0% to 53.3% over standard OPD. MixOPD also outperforms representative post-training baselines and recent alternatives, with favorable inference latency and stable training dynamics. 

---
# Unlearning Mimicry Attack: On the Limits of Black-Box Unlearning Verification 

**Authors**: Seonhye Park, Junehyung Kim, Sanghak Oh, Sungjae Hwang, Hyoungshick Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.30059)  

**Abstract**: Machine unlearning promises to make a deployed model forget a user's records, but the procedure runs inside the provider's infrastructure, so the party requesting deletion can check only what the prediction API returns. The auditing methods proposed for unlearning read that behavior on the assumption that the provider ran the procedure it claims to have run, and we show what an audit is left with when it does not. We introduce the Unlearning Mimicry Attack (UMA), which lets a dishonest provider appear to unlearn without unlearning. UMA leaves every parameter of the deployed model intact and intercepts queries on deleted records at inference time, answering them with the model's own predictions on held-out data it never trained on. The provider keeps the model it has, keeps the data it was asked to delete, and answers an audit as a retrained model would, at no training cost and with retain and test accuracy within 0.1 points of the original. Casting verification as a distinguishing game, we prove that a provider serving an independently retrained model to audit traffic is exactly indistinguishable from a compliant one under any readout and any query budget, and UMA needs only to approximate that deployment. Across CIFAR-10, CIFAR-100, and TinyImageNet against seven unlearning baselines, the residual it leaves is comparable to the difference between two honestly retrained models, and no approximate unlearning method in our evaluation comes closer to a retrained model under the black-box tests. For auditors restricted to the prediction API, these tests therefore certify how a model answers rather than what it has forgotten. The attack transfers to language models, tracking the retrained baseline within 1.0 AUC-ROC points at unchanged perplexity. 

---
# Can Visual Prompts Inherit Full Fine-Tuning? 

**Authors**: Chenzhi Zheng, Aokun Liang, Yingrui Ji, Cherry Ma, Jingwen Lin, Yuqi Li, Chih-Ting Liao, Xiaoying Liao, Xin Cao  

**Link**: [PDF](https://arxiv.org/pdf/2612.30050)  

**Abstract**: Pretrained vision transformers have demonstrated strong transfer ability and are increasingly shared across many downstream tasks. This trend has driven growing interest in parameter-efficient adaptation, which aims to adapt one frozen backbone to each task with only a few task-specific parameters. Visual prompt tuning (VPT) is a representative approach that learns a small set of prompt tokens and a classifier for each task. However, existing VPT methods learn prompts only on the frozen pretrained backbone and therefore cannot use the task-specific adaptation that full fine-tuning (FT) provides. These limitations leave compact prompts well below the accuracy their architecture can reach. Therefore, this paper proposes \emph{gradual withdrawal}. Specifically, gradual withdrawal first fine-tunes a copy of the backbone on the target task, and then trains visual prompts while smoothly returning the backbone to its original pretrained weights. The deployed model is exactly that of direct VPT: the original backbone plus a prompt and a classifier per task. Crucially, this ordered return lets the prompt track a sequence of nearby solutions, as our local tracking analysis explains. On supervised ViT-B/16, gradual withdrawal raises mean accuracy from 69.4\% to 76.2\% across 19 VTAB-1k tasks and from 89.1\% to 92.3\% across five fine-grained classification tasks, although the FT model itself scores only 65.6\% and 88.5\%. Extensive experiments show that gradual withdrawal outperforms matched distillation, abrupt-return, and shuffled-path controls, with gains that hold across eight backbones spanning 86M to 1.1B parameters. More broadly, these results establish the training path as a complementary axis of parameter-efficient adaptation: a compact model can learn from far more than it deploys, so better training alone can make it stronger. 

---
# Measuring Solution Convergence in AI-Assisted Programming: Author-Controlled Validation and Cross-Context Evidence 

**Authors**: Daniel M. Muepu, Yutaka Watanobe, Md Faizul Ibne Amin, Kenta Nanaumi, Misaka Kuryu  

**Link**: [PDF](https://arxiv.org/pdf/2612.30028)  

**Abstract**: Do programmers who use AI assistants submit solutions that are more alike? Programmers reuse templates, so a similarity measure can respond to the author instead of the solution. On an author-controlled validation task, standard measures reach AUCs of 0.515 to 0.625, while a contrastively fine-tuned code embedding reaches 0.961 and barely responds to a shared unused template. On 589 problems of a public online judge, before and after ChatGPT, measures that respond to authors or templates report convergence, whereas the fine-tuned measure shows a median change near zero (challenge: +0.001, 95% CI [-0.004, +0.006]). In a four-hour AI-permitted session with every AI request logged (21 participants, 217 first accepted solutions), accepted solutions are more alike than pre-AI solutions of the same origin (+0.113, 95% CI [+0.084, +0.141]), and 82.1% of first accepted submissions that followed an AI code answer are token-identical to it. Fresh model answers are already more alike than pre-AI solutions, and on problems that single requests solved, accepted submissions are not detectably more alike than correct model answers. Solutions are thus markedly more alike where AI use is pervasive and observed, and apparent convergence depends on the measure. 

---
# VideoTBA: Building Time Budget Awareness into Long-Video Reasoning Agents 

**Authors**: Kangsan Kim, Bhagyashree Puranik, Rohit Gupta, Jayakrishnan Unnikrishnan  

**Link**: [PDF](https://arxiv.org/pdf/2612.30006)  

**Abstract**: Current long video agents ignore how long the user is willing to wait. Given a short time budget, they frequently fail to answer within the budget, and when forced to answer, they are much less accurate. To address this, we introduce time-budgeted long video question answering, a new problem in which a video agent must answer within a user-specified wall-clock budget, and study how to train agents to adapt their strategy to the given budget. We first build a time-budgeted harness that reports the remaining time at every turn and enforces a strict deadline, and train VideoTBA, an 8B multimodal LLM agent, in two stages. Supervised fine tuning distills a teacher, whose trajectories are timed by a simulated student clock, which predicts how long each turn would take the student, so that it learns its own pace. Next, we introduce Time-Budgeted GRPO which rewards answers given in time and grounded in the retrieved evidence. Evaluated under diverse time budgets from 15 to 120 seconds on four long-video reasoning benchmarks, VideoTBA sets a new Pareto front of accuracy over time budgets. VideoTBA is the most accurate method at every time budget on all four benchmarks, by up to 12.1 points, while answering in time on at least 97% of the questions. Ablation studies show that the simulated clock adds up to 5.8 points over pacing by the teacher's clock and that the grounding judge keeps GRPO from running out the clock. Moreover, with a long budget, our time-budgeted SFT model beats the same student trained without a budget on three of four benchmarks, by up to 3.6 points. Together, these results show that teaching a video agent to plan around its time budget lets it answer in time without giving up accuracy. 

---
# Spectral Perturbation based Active Learning for Tiny Object Detection 

**Authors**: Shreyangshu Bera, Md Shazid Islam, Saketh Bachu, B.S. Manjunath, Amit Roy-Chowdhury  

**Link**: [PDF](https://arxiv.org/pdf/2612.29998)  

**Abstract**: Tiny Object Detection (TOD) continues to struggle on standard benchmarks and in practice, this issue is exacerbated by the high cost and labor of annotating tiny targets. Active Learning (AL) can mitigate this labeling burden, but current methods falter in TOD because standard uncertainty metrics inspect only detected predictions, ignoring pervasive false negatives. To surface these false negatives, we probe the model's feature representations in the frequency domain. We observe that after deep convolutional encoding, the discriminative information of tiny objects is concentrated predominantly in the low-to-mid frequency band, while high-frequency components contain a greater proportion of aliased residuals. Based on this insight, we propose SALT (Spectral perturbation based Active Learning for Tiny Object Detection), which applies adaptive low-pass filtering to the feature map and compares predictions before and after filtering, revealing missed detections that emerge and fragile detections that collapse. These discrepancy signals reveal where the model's tiny-object representations are underrepresented, prioritizing those samples for annotation to maximize detection performance. SALT outperforms existing AL methods in nearly all settings across four TOD benchmarks and three detector architectures. Using 25% of the training images, SALT even performs better than models trained on complete labeled data, specifically on RareSpot with YOLOv5, as well as on VisDrone with Faster R-CNN in terms of AP50 and FCOS in terms of AP. 

---
# FIRE: Failure-Informed REcovery Post-Training for Real-Time Visual Combat 

**Authors**: Ruilin Tang, Shaoguo Wen, Jiahuan Xu, Miaokun Chen, Jianyu Wu, Zixing Guo, Iain Chen, Yijiao Zhu, Wen Gao, Yan Huang, Junle Wang, Shengfeng He  

**Link**: [PDF](https://arxiv.org/pdf/2612.29995)  

**Abstract**: Real-time visual combat exposes a mismatch between how human demonstrations are collected and where a learned policy needs supervision. Expert data are typically collected open loop and emphasize successful trajectories, leaving policy-induced failure states underrepresented. As the policy evolves, these deficiencies also shift, making additional generic demonstrations increasingly inefficient. We argue that post-training should instead close the loop between policy experience and human data acquisition, using rollout failures to determine what should be demonstrated next. We introduce FIRE: Failure-Informed REcovery Post-Training, a closed-loop framework that turns the policy's evolving failures into a curriculum for human supervision. A multimodal coach translates recurring failures into actionable recovery requests. The resulting demonstrations are organized in a recovery library and retrieved according to the encountered failure modes during subsequent supervised updates, while rollout feedback supports critic-free policy optimization and selective replay. Across seven Black Myth: Wukong bosses and two character configurations, FIRE improves normalized Boss HP Reduction over supervised fine-tuning (SFT) on all 14 boss-configuration pairs and Win Rate on 13. Under an equal additional demonstration-video budget, FIRE achieves higher final HP Reduction on all three controlled encounters than either additional successful demonstrations or Static recovery targeting only the initial SFT policy's failures. Across three training seeds, FIRE also achieves higher mean HP Reduction and Win Rate than Static recovery on Black Wind King and Black Bear Guai under both configurations. Supplementary videos are available on the project page: this https URL 

---
# R3DBridge: Structured-Latent Bridge for 3D Restoration 

**Authors**: Haorui Ji, Hongdong Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.29992)  

**Abstract**: We introduce R3DBridge, the first bridge framework over the full structured latent (SLAT) representation space, adapting a pretrained image-to-3D generator for unified 3D restoration. Generators like TRELLIS build a textured asset by sampling a structured latent from noise in two stages, first a sparse voxel structure and then a per-voxel latent. Yet we often already hold such an asset in degraded form and want to polish it rather than make a new one. Instead of regenerating the target from noise and treating the input as a side condition, R3DBridge starts from the input and transports it across both stages, each bridge initialized from the pretrained generator so its prior carries over. A degraded asset is not a valid SLAT source, so we propose several designs to build an on-manifold latent source, including a light encoder adapter, an active-voxel confidence, and a neutral code for the voxels the input never covers. Trained jointly across completion, denoising, and super-resolution, a single R3DBridge model recovers geometry and appearance jointly, outperforming both prior task-specific methods and same-backbone baselines that regenerate the target rather than transport the input. 

---
# Masked Video-Action Prediction 

**Authors**: Zihan Jin, Dongze Ye, Shawn Li, Yuehan Qin, Defu Cao, Yue Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.29977)  

**Abstract**: Actions are not merely conditions of a world model; they are part of the world being modeled. Today's latent world models learn a single mapping: given the current frame and an action, predict the next frame. Inferring the action behind a transition then needs a separate inverse dynamics model, and planning needs a policy head or thousands of sampled rollouts. We introduce the Video-Action Joint Predictor (VAJP), which writes a trajectory as one interleaved sequence of frames and actions and trains a single bidirectional Transformer to fill in whatever is masked. Masking the future gives forward prediction, masking the actions gives action inference, and keeping only the start and the goal gives planning: one model, different masks. Planning thus becomes masked inference rather than search. Naive joint training, however, collapses into action blindness: the model predicts frames accurately while its predictions become insensitive to the actions. We identify two causes of this collapse and eliminate both with block-span masking and visual-only regularization. The resulting 1.15M model plans in a single 1.8 ms forward pass without CEM, and this search-free plan already beats the CEM planners of matched and larger baselines on 3D Cube (76-78% vs. at most 66%) and on a Navier-Stokes fluid task (98% vs. 74%); when more accuracy is needed, the same plan warm-starts CEM. Overall, VAJP beats a matched forward-only predictor on three of four core domains and outperforms the 17x larger DINO-WM by 11% on average. It reaches 94% under a moving camera and 100% under brightness and noise shifts, and, trained from raw pixels with the same ViT-Tiny encoder as LeWM at less than half its size, beats LeWM on both tested domains. 

---
# EnactPhys: Executing Evolving Physical Processes in Video Diffusion 

**Authors**: Zhaoyi Zhang, Sitong Fang, Jiayi Zhou, Yaodong Yang, Juntao Dai, Jiaming Ji, Boyuan Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.29952)  

**Abstract**: Physical control in video generation requires translating user-specified parameters into corresponding motion responses. These responses arise through an evolving physical process in which parameter effects depend on the current state. Existing parameter-conditioning approaches leave this intermediate process largely implicit. Motivated by this task structure, we introduce EnactPhys, a video diffusion architecture for state-mediated physical-process execution. In our rigid-body instantiation, object states evolve through parameter-conditioned updates and inter-object interactions. We also introduce PhysDelta, a benchmark that jointly measures the accuracy and selectivity of physical control in simulation and matched real-world experiments. EnactPhys leads all four PhysDelta control metrics, improving over the strongest baseline for each metric by 15.0%--37.7%, while maintaining competitive video quality and physical plausibility. It achieves the highest Verified Score on Physics-IQ (Solid Mechanics) among the evaluated methods, and ranks first in Invariance Score and second in Dynamical Score on MORPHEUS. State intervention experiments further show that learned state transformations transfer to held-out inputs and steer generated motion toward that induced by the target parameters, while keeping the original physical parameters fixed. Project page: this https URL. 

---
# Machine Learning-Based Physics-Guided Spectral Fusion for Glacier Detection Using Landsat-8 Imagery 

**Authors**: Nafisah Nubah, Rafat Hossain, Jegopsn Metallic, Dilmil Singh Soach, Mohammed Hamdule, Jayvirsinh Raj, Nima Ahmadian, Sormeh Serpoosh, Matthew Hamilton, Evangelos Milios, Gabriel Spadon, Zahra Sadeghi  

**Link**: [PDF](https://arxiv.org/pdf/2612.29946)  

**Abstract**: Monitoring glaciers in polar regions is essential for understanding cryosphere dynamics and sea-level rise. However, satellite-based glacier segmentation remains challenging because of seasonal variation, atmospheric effects, and spectral similarities between glacier ice and other land-cover types. Progress is also limited by the scarcity of large annotated datasets representing heterogeneous polar environments. We propose a physics-informed spectral-fusion method for glacier segmentation. It incorporates Autonomous Spectral Index Fusion Selection (ASFS), which evaluates candidate spectral-index combinations to identify an effective fusion for distinguishing glacier from non-glacier surfaces. On held-out Greenland spatial blocks, the method achieves 0.786 precision and 0.894 recall; its predicted glacier-positive proportion (2.73%) is close to the 2.40% ice proportion in the Greenland Ice Mapping Project (GIMP) reference. It also achieves an F1 score of 0.881 on the expert-annotated DL4GAM Alpine test set. We apply the method to Landsat 8 imagery over West Greenland to generate the Greenland Glacier Physics-Informed Pseudo-Labeled Dataset (GG-PILD). The dataset contains 40,836 patches of 256 x 256 pixels from summer and winter composites for 2015 and 2020. Each patch includes a binary glacier pseudo-label, a continuous fusion score, and a valid-data mask. To assess the annotations' utility, we train UNet and SegFormer models, which achieve F1 scores of 0.991 and 0.955, respectively, against fusion-derived labels on held-out summer patches. These results demonstrate the method's potential for large-scale automated glacier annotation and the utility of its pseudo-labels for downstream segmentation. The code is publicly available. 

---
# Decision-Aware Bayesian Active Learning with Strictly Proper Scores 

**Authors**: Lan Du, Xiangwen Yang, Jianping Gou, Gang Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.29920)  

**Abstract**: A label that substantially improves a probability estimate may leave the preferred action unchanged. How should a Bayesian active learner value a smaller improvement that changes the decision? We introduce DUSAL for classification with a finite set of actions and a specified utility for each action and outcome. DUSAL-Hard adds normalized Bayes value to the potential of a strictly proper score. The resulting score penalizes misreported probabilities in expectation by the sum of predictive divergence and scaled decision regret. Within the stated convex class, this identity determines the augmentation up to affine terms. Under exact Bayesian updating, the value of a label separates into expected predictive improvement and the expected value of acting on the new information. DUSAL-Soft can also distinguish updates that leave the preferred action unchanged. In controlled finite models, these mechanisms reduce decision regret and expose a trade-off with probability accuracy. On five public medical classification tasks, utility changes which labels are selected. Neither variant shows a cost reduction over the matched predictive rule, BEMPS, that survives Holm correction. Diversifying batches reduces cost for both Hard and BEMPS on three of four tasks. One of these tasks involves text, and its reconstructed split contains duplicate sentences across training and test sets. The results distinguish changes in label selection from improvements in decisions. 

---
# EventVLA: Where Actions Meet the World 

**Authors**: Dian Zhou, Yipeng Tang  

**Link**: [PDF](https://arxiv.org/pdf/2612.29910)  

**Abstract**: Continuous vision-language-action (VLA) policies have scaled imitation learning to large manipulation datasets, yet training them solely on short-horizon action chunks spends most supervision on repetitive free-space transit rather than physical contact. In practice, a manipulation episode is organized around a small sequence of discrete spatial interactions: reaching a 3D point and closing or opening the gripper to grasp, place, insert, or fasten, while intermediate frames simply connect one endpoint to the next. We introduce EventVLA, which brings these gripper transitions directly into continuous VLA training as auxiliary spatial targets. For each arm independently, EventVLA identifies the next demonstrated gripper event and trains a lightweight head (528k parameters, 0.023% of the policy, zero added prefix tokens) to predict its world-frame 3D tool-center-point (TCP) position from the shared multimodal prefix. The flow-matching action expert is left unchanged, and the auxiliary branch is removed at inference for zero deployment overhead. Across 14 controlled configurations on 9 RoboDojo bimanual task categories (approximately 18,900 primary rollouts), EventVLA (G-next-mask) reaches 31.73 macro task score and 23.47% binary success rate (32.34 and 23.77% on an independent re-evaluation). It outperforms unmodified $\pi_{0.5}$ (29.44 / 22.52%) in 7 of 9 categories and fixed-offset $t+50$ TCP supervision (29.99 / 22.01%) in 7 of 9 categories, while an event-aligned dense DINOv2 baseline drops to 19.54 under the tested setup. Full-dataset analyses of the detected gripper events show why three target-selection choices matter: searching past the 50-step action horizon, masking post-interaction tails, and anchoring events at settling endpoints rather than motion onsets. 

---
# Bounding the Illusion: A Formal and Empirical Account of Precision Inflation, Reproducibility, and Robustness in Provenance-Based Intrusion Detection 

**Authors**: Oussama Benreskallah, Hamida Seba, Walid-Khaled Hidouci, Karima Amrouche  

**Link**: [PDF](https://arxiv.org/pdf/2612.29907)  

**Abstract**: Provenance-based intrusion detection systems often report precision above 0.90 on DARPA benchmarks. Many detectors identify attacks only after they have propagated through the system, so their alerts may point to nearby nodes rather than the attack node itself. Several studies therefore consider a detection correct if it falls within two hops of a ground-truth attack node. This paper investigates the impact of this evaluation convention on reported detection performance. We derive a distribution-free bound on precision inflation under two-hop matching: the inflation factor is always at least one, and is bounded above by the mean size of the two-hop neighborhood around a ground-truth attack node, divided by the detector's recall, with no assumption needed about how attack nodes are distributed in the graph. We also evaluate four intrusion detectors under both two-hop matching and strict node-level matching to quantify the difference between the two protocols in practice. We further examine the consistency and reproducibility of existing evaluation practices. We identify five labeling conventions that prevent direct comparisons across studies, and conduct an independent reproducibility audit of eight recent systems; none could be fully reproduced, and the obstacles fall into four categories. Finally, we assess detector robustness against attacks that preserve the intrusion itself while modifying its surrounding context. All tested detectors are vulnerable. These results highlight three limitations in provenance-based intrusion detection evaluation: metric inflation, limited reproducibility, and insufficient robustness. We introduce RIGOR, a checklist that makes these limitations explicit and supports more reliable comparisons across systems. 

---
# AuthDiff: Measuring and Constraining Authorization Drift in LLM Agents 

**Authors**: Zhiyuan Li, Jingzheng Wu, Guanyao Huang, Tianyue Luo, Xing Cui, Xiang Ling  

**Link**: [PDF](https://arxiv.org/pdf/2612.29904)  

**Abstract**: LLM agents update their authorization policies during execution to accommodate task requirements revealed by tool results. Existing agent-security evaluations focus on attack success rate and task completion, leaving changes to the policies themselves unmeasured. We identify and define authorization drift: successive policy updates permit requests that were initially denied, without a supporting trusted grant. Drift can make the monitor permit later messages, file changes or transfers beyond the initial authorization boundary, even when tasks succeed and injections fail. We introduce AuthDiff to measure and constrain drift. AuthDiff compares decisions on the same requests before and after each update, checks expansions against the initial policy and trusted grants, and uses an online guard to reject flagged updates. We observe drift in two dynamic authorization systems, Progent and DRIFT. All eleven evaluated agent models exhibit drift under Progent. On GPT-5.6-Luna, the guard reduces drift events per update by 86.9% while recording the same number of successful tasks. Our findings show that constraining authorization drift is essential to securing LLM agents throughout task execution. 

---
# ViRaD: Learning 4D Radar Semantics from Vision Foundation Model with Geometric Consistency 

**Authors**: Samuel Harding, Abdelwahed Khamis, Sagun Singh Shrestha, Saimunur Rahman, Peyman Moghadam  

**Link**: [PDF](https://arxiv.org/pdf/2612.29900)  

**Abstract**: 4D radar is attractive for robust perception under adverse weather and lighting, particularly when radar-only inference is required. Yet learning per-point semantics is difficult because radar point clouds are sparse and noisy, while annotations are scarce. Synchronized camera images provide dense training-time supervision without requiring vision at inference, motivating the transfer of vision foundation model representations to radar. However, we show that direct point-to-pixel distillation fails to outperform training from scratch, even when pre-training is scaled across multiple datasets. The key challenge is geometric inconsistency: a projected radar return may not correspond to the image region depicting the same physical surface, resulting in unreliable visual supervision. We present ViRaD, the first framework to distil a vision foundation model into 4D radar at per-point granularity. ViRaD combines a point-preserving sparse radar backbone with a geometric consistency filter that uses monocular metric depth to reject unreliable radar-image correspondences during pre-training. Across View-of-Delft and MAN TruckScenes datasets, ViRaD consistently improves radar-only semantic segmentation and exceeds fully supervised baselines while using only half of the labelled data. 

---
# Sandswap: Compute-Disk Decoupled tinyVM Pooling for Millisecond AI Agent Sandboxes 

**Authors**: Chaoyi Huang, Gangyi Luo  

**Link**: [PDF](https://arxiv.org/pdf/2612.29884)  

**Abstract**: AI agents do millisecond-scale work between second-scale LLM waits. A bare-metal Claude Code trace makes the mismatch concrete: 54.31 s of LLM calls, 0.30 s of exclusive tool execution, and 1.1-1.3 ms for a Python source-file read or write. Stateful sandbox systems resume a full microVM before such work; published reference figures are approximately 570 ms on E2B and less than 500 ms on Agent Substrate, so over 99% of compute time can be spent swapping state rather than doing agent work. This report presents Sandswap, a compute-disk decoupled tinyVM pooling architecture. A tinyVM is not a smaller microVM: it is a stateless, hardware-isolated execution slot that runs a custom-hardened Linux kernel but has no persistent disk and only a PID 1 Warden at rest. Sandswap keeps a resident clean tinyVM pool and hot-swaps each agent's SandFS (the agent's rootfs) through virtio-fs. Warm gateway P95 is 0.88-0.96 ms, cold P95 is 1.99-2.19 ms, and asynchronous swap-out is approximately 3.1 ms; one tinyVM reaches up to 183 reuses/s under ideal pacing and 50-100 agent reuses/s under realistic traffic. In the bare-metal Claude Code run, Sandswap-layer overhead is 8.2 ms across six sandbox calls, a mean of 1.37 ms per call and less than 0.1% of the agent loop. This report details the mechanism, the four-layer isolation stack, and the design choices that make the swap path ultra-low-latency. 

---
# Memento: Separating the Object from the Moment in Deformable Digital Twins 

**Authors**: Xinying Guo, Yuhang Han, Ying Sun, Jianfei Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.29875)  

**Abstract**: A recording of a deformable object shows more than the object. Its first frame also holds a moment: the pull of a grasp, the weight that presses it onto a table, the creases of earlier handling. Digital twins store this moment in the object: a twin that copies its rest shape from the first frame matches the observed surface more closely than one that fits its own, yet learns a stiffness scattered over orders of magnitude. We present Memento, a twin that separates the object from the moment. Every quantity is learned for the span over which it stays fixed: a law of how appearance follows deformation shared across objects, the material for all interactions of an object, and the rest shape, contacts and initial look for one interaction, read from its first frames. A Power Foam bound to the simulated matter renders the twin. One method leads two benchmarks, cutting the best published tracking error on PhysTwin by 61% in reconstruction and 13% in prediction, and the error on PGRD by 12%, and renders stretching and cutting beyond any recording. Kept apart, the moment leaves a cleaner object, of more uniform stiffness on both benchmarks, while one rest-shape correction for all interactions stores their moments in the object and predicts every object worse. The correction of one interaction is spring-scale detail that fades over seconds. The object lasts: the twin plays with it without recordings. On a real robot, a policy trained on this play proposes actions that the twin imagines: on three new objects, it imagines closer to reality than PhysTwin and PGRD even without this correction, and with the moment re-taken reaches the most goals. 

---
# Orchelio: Priority-Aware, Prompt-Blind Routing across Local and Commercial LLMs 

**Authors**: Fumiaki Kan  

**Link**: [PDF](https://arxiv.org/pdf/2612.29874)  

**Abstract**: Large language models (LLMs) vary widely in capability, cost, and latency, spanning local open-weight models and commercial APIs whose prices differ by two orders of magnitude. Frontier models earn their price on hard requests, but not every request is hard, so routing each request to a suitable model saves cost and time at little loss of accuracy. But existing routers optimise one trade-off, go stale as models change, split local from commercial models, or read the prompt. We present Orchelio, a router that matches each request to a model or combination of models across local and commercial LLMs under a user-set priority over quality, cost, and speed. Software on the user's machine classifies each request into a small set of categories and sends only a short feature record to a cloud service, which holds a centrally measured performance table and returns an execution plan to run locally with the user's own keys. Prompts and responses never reach the cloud. We test 30 open-weight and 10 commercial models on four benchmark families. Against always calling the most expensive commercial model, a balanced priority retains 95-98% of the accuracy at 2-20% of the cost on all four families, a saving of 80-98%; a priority on quality retains 99-102% of the accuracy at 71-83% of the cost on three of the four; and a priority on speed cuts response time to 42-56% on three families at 98-101% of the accuracy. On a 24 GB GPU, the balanced priority over the open-weight pool cut the measured GPU energy by 68% and the time by half against the best single model, at 87-97% of its accuracy. Such a coarse category loses little routing accuracy, and routing decisions hold across languages. Models change fast: two table rebuilds in a month each changed the best open-weight model in every category. Orchelio absorbs this by updating the table, not by retraining a router. 

---
# Thinking Fast When You Have No Time: Training Reasoning LLMs Under Time Constraints 

**Authors**: Devesh Maheshwari, Nicholas E. Corrado, Josiah P. Hanna  

**Link**: [PDF](https://arxiv.org/pdf/2612.29871)  

**Abstract**: Reasoning language models achieve strong accuracy by generating long chain-of-thought (CoT) traces, but these traces dominate inference cost. Prior work reduces this cost using explicit mechanisms such as length penalties, early-exit mechanisms, or distilled shorter traces that constrain output length. In this work, we hypothesize that shorter responses can emerge implicitly from the structure of the training environment by grouping multiple questions into a single prompt together under a shared response budget (measured in response tokens) without any explicit length-based objective. We test this hypothesis by post-training language models using reinforcement learning to solve multi-question quizzes. We construct GSM8K-Quiz, Math-Quiz, and SVAMP-Quiz by grouping questions from established datasets into five-question prompts. Crucially, the budget is not uniformly enforced for each question, so the policy is free to spend more reasoning on harder questions and less on easier ones without any explicit difficulty supervision. We train Qwen2.5-Math-1.5B-Instruct with proximal policy optimization (PPO), separately on GSM8K-Quiz and Math-Quiz. In quiz evaluation, under shared response budgets, the quiz-trained PPO policies use about 50% fewer tokens than the base instruct model on GSM8K-Quiz and 35% fewer on Math-Quiz, with comparable accuracy. In standard single-question evaluation, the efficiency gains persist: on the GSM8K test set, quiz-trained policies use 9-10% fewer tokens than PPO policies trained on single questions, again with comparable accuracy. Our results demonstrate that training in an environment with implicit time pressure can be sufficient to induce compute-efficient reasoning strategies. Code is available at this https URL. 

---
# SampleVGGT: Breaking the Eviction Bias for Accurate and Efficient Long-Horizon Visual Geometry Streaming 

**Authors**: Tho Mai, Yi Chen, Gyeongrok Yang, Adiwena Putra, Joo-Young Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.29870)  

**Abstract**: Reconstructing 3D geometry from streaming video requires accurate predictions and efficient processing over long sequences. Recent advances, such as StreamVGGT, enable high-quality online 3D geometry prediction through causal attention and key-value (KV) caching, but its continuously growing cache increases memory consumption and computation, limiting long-horizon scalability. Recent methods therefore employ importance-based eviction, assuming that retaining high-scoring tokens preserves the most useful geometric information. In this work, we argue that this assumption introduces selection bias by repeatedly favoring certain visual regions over others, reducing geometric diversity, while importance scoring and ranking impose additional computational overhead. To address these limitations, we propose SampleVGGT, a training-free framework that combines score-independent, unbiased token sampling with temporally balanced retention to preserve diverse geometric information under a fixed KV cache budget. We further introduce Prospective Anchor Registration that leverages temporal continuity to preserve complementary geometric references without retroactive KV cache updates. Extensive evaluations demonstrate state-of-the-art performance under bounded memory consumption. Compared to the strongest baselines, SampleVGGT reduces reconstruction accuracy error by up to 38% and camera trajectory error by 24%, while supporting ultra-long sequences and having lower latency and memory usage, demonstrating its effectiveness for long-horizon 3D geometry streaming. 

---
# Where Concepts Fire: Spatially Grounded Concept Bottleneck Models 

**Authors**: Atharv Nair, Ge Yan, Tsui-Wei Weng  

**Link**: [PDF](https://arxiv.org/pdf/2612.29859)  

**Abstract**: Concept Bottleneck Models (CBMs) explain predictions through human-interpretable concepts, but typically do not reveal where these concepts appear in an image, making it difficult to verify the visual evidence behind concept prediction. To address this limitation, we introduce SpG-CBM, a spatially grounded CBM that jointly learns concept predictions and concept heatmaps using bounding box supervision from Grounding-DINO. SpG-CBM combines pooled heatmaps with global concept predictions for classification through a sparse linear layer. This design enables users to inspect the spatial evidence behind concept predictions and intervene on native concept heatmaps to correct model predictions. Across CUB, ImageNet and Places365, SpG-CBM achieves the best classification accuracy among CBMs, improving ANEC-5 over the strongest prior CBM by 0.51%, 1.11% and 3.97%. Against human-annotated parts, it raises pixel average precision (pxAP) by 23.57% on CUB-70 and 5.39% on PartImageNet++. Under VLM judges, its grounded concept precision exceeds the next-best method by 21.3% on CUB and 3.9% on ImageNet 

---
# Off the Record: Demystifying Multimodal Side-Channel Inference by Frontier Models 

**Authors**: Yi Liu, Gelei Deng, Yutao Wu, Yuekang Li, Xiang Zheng, Cong Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.29847)  

**Abstract**: The emergence of real-time AI assistants such as OpenAI's Skydive has raised privacy concerns about what AI can infer from everyday audio and video. Social media has been flooded with demonstrations of AI reading handwriting from pen movements, recovering typed text from keystroke sounds, and guessing phone passcodes without seeing the screen. In this technical report, we present an initial study of 90 publicly reported cases collected in the wild to understand the nature of these privacy risks and the evidence behind them. While many reported successes are based on a single trial, all the physical side channels observed in these cases have been documented in decades of security research. What makes these risks particularly concerning today is how easily they can be exploited. In some cases, a single prompt was sufficient for a general-purpose AI model to perform an analysis that previously required specialized knowledge. Our collection is publicly available at this https URL. 

---
# Advancing Auto-bidding with Theory-Empowered LLMs 

**Authors**: Qingmao Yao, Qun Hu, Zhaohua Chen, Xinyu Zhang, Shiping Song, Qianyu Zhu, Yang Tan, Dagui Chen, Jian Xu, Bo Zheng, Xiaotie Deng  

**Link**: [PDF](https://arxiv.org/pdf/2612.29837)  

**Abstract**: We propose LLM4Bid, an auto-bidding heuristic that uses only a general-purpose LLM to interpret the bidding environment and directly make numerical decisions online. We provide the LLM with a decision context comprising three components: guidance derived from prior theoretical work on auto-bidding; recent bidding states, decisions, and outcomes; and empirical reference ranges for bidding decisions. On AuctionNet, LLM4Bid achieves state-of-the-art performance and outperforms an expert-dependent baseline using the same LLM backbone, challenging the widely held view that LLMs lack the numerical precision needed for effective auto-bidding and suggesting that sufficient domain-specific guidance may be key to successful LLM bidding. LLM4Bid also adapts better to unseen constraints than Decision Transformer, underscoring the potential of LLM reasoning to support adaptation to new bidding scenarios. Further analysis indicates that theory guidance is the most influential of the three decision-context components. It helps the LLM make more selective, context-sensitive bidding decisions and take advantage of more valuable bidding opportunities. In a 14-day production A/B test on Taobao, LLM4Bid increases GMV by 14.92\% while improving ROI by 5.75\% over the production state-of-the-art baseline, demonstrating its practical viability. Together, these findings highlight the promise of theory-empowered general-purpose LLMs for online decision-making tasks. 

---
# Teaching a Language Model to Dose Chemotherapy with Reinforcement Learning 

**Authors**: Scott Goldin, Tasnim Alam  

**Link**: [PDF](https://arxiv.org/pdf/2612.29817)  

**Abstract**: Chemotherapy dosing is a control problem: too little drug lets the tumor grow, and too much harms healthy tissue. We fine-tune two open language models, Qwen3 8B and MedGemma 4B, with PPO to choose doses in the AhnChemoEnv simulator, using 4-bit LoRA adapters on one consumer GPU, and test every policy on the same 100 unseen simulated patients. The environment's reward pays a policy to let hard-to-treat patients die, and a model trained on it learned to stop treating. A constant death penalty during training fixes this and keeps 23 more patients alive. With the corrected reward, MedGemma improves from 54 to 85 surviving patients, matching full-dose chemotherapy with half the drug. A small conventional PPO agent reaches the same survival with less drug, so in this simulator the language model matches conventional RL but does not beat it. 

---
# Encrypted Top-p Sampling: An Output-Distribution Audit and a CKKS Threshold Sampler 

**Authors**: Ye Ye, Weicheng Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.29811)  

**Abstract**: An encrypted language-model service that returns only a sampled token must choose it without decrypting the logits. A published encrypted decoder claims to reproduce top-p. We show that inputindependent noise followed by argmax cannot do so for V >= 3 tokens and 1/V < p < 1. With exact argmax, the printed noise law confines the output to a fixed one-logit window. On full-vocabulary teacher-forced logits from eight models and six datasets, its mean total variation distance from top-p at p = 0.9 ranges from 0.199 to 0.508. In generation it resembles greedy decoding, reducing writing diversity and pass@k. We present a CKKS threshold sampler and give conditions under which its decisions agree with exact arithmetic. The original scored run completed 19 of 20 positions. After repair, the sparse-secret circuit completed 30 held-out positions without an out-of-nucleus draw. In the uniform-secret scored run, 638 of 640 draws were clean and inside the nucleus. Under sparse secrets, the first sample cost 2.4 times as much as our softmax-only comparator. 

---
# iMS Priority: A Resilient Scheduler for Chains of Intelligent Microservices 

**Authors**: Sajad H. Al Hamada, Arvind Krishnamurthy, Dongfang Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.29803)  

**Abstract**: An LLM agent turns one user request into a chain of dependent model calls: a ReAct loop, a tree search, a multi-turn conversation. Serving engines still schedule each call as an independent request, and schedulers that look across calls rank an agent only by the service it has already received. We view the design patterns inside an agent as Intelligent Microservices: each is invoked by a prompt, keeps state in the KV cache, and follows a characteristic computation rhythm, the way its remaining work changes as it runs. iMS reads that rhythm from the structure of the running call graph with a meta-trained graph encoder and orders requests in a multi-level feedback queue whose levels come from the predicted remaining time of the agent's pattern. A bounded TD3 residual, trained with a slowdown reward that charges an agent for its own waiting and for the delay it inflicts on others, shifts each agent by at most one level. All learning runs in a control plane beside the engines, off the token-generation path, so inference cannot add latency to decoding. We implement iMS in vLLM and evaluate it on Qwen3-4B with four GPUs against stock vLLM scheduling and the Autellix multi-level queue on a mixed load of Chat, ReAct and LATS agents. We also test serving without declared agent types, a transfer to a larger model, and the headroom left to an oracle that knows every agent's remaining time. Beyond gains in latency, iMS opens a broader agenda: pattern-level service objectives, elastic placement and scaling of agent workloads, resilience to failures and load spikes, and a reusable abstraction layer between agent frameworks and inference infrastructure. 

---
# Neuro-Symbolic AI-Augmented BIM Framework for View-Conditioned Element Selection 

**Authors**: Meng-Ju Hsieh, Suhyung Jang, Sylvain Hellin, Pei-Yu Wu, André Borrmann  

**Link**: [PDF](https://arxiv.org/pdf/2612.29801)  

**Abstract**: Building information modeling (BIM) system users refer to building objects through viewports, whereas artificial intelligence (AI) agents operate on BIM data structures. This egocentric-referential and allocentric-context mismatch remains unresolved in interactive element selection, a fundamental step in agent-augmented BIM authoring. We propose the ReferBIM framework, a neuro-symbolic framework for view-conditioned element selection combining (1) large language model (LLM)-based semantic parsing, (2) view-conditioned scene graph (VCSG)-based symbolic candidate formation, (3) vision-language model (VLM)-based visual assessment, and (4) grammatical-number-aware selection and abstention. We also introduce ifc-bench-VG, a 1,000-referring expression visual-grounding benchmark covering 15 BIM models. Evaluated with the Qwen3-VL series, the ReferBIM framework achieves 83.0% exact selection accuracy after calibration and outperforms native VLM grounding by 17.0-23.8 percentage points without calibration. It reduces latency by 74.8% and abstains on 94 of 96 zero-target references. This demonstrates that neuro-symbolic composition can bridge human referential intent and BIM-linked identities with a local 4B VLM. 

---
# Can a Callee Still Detect an AI Caller's Watermark? Speech Watermarks Through Telephony Codecs 

**Authors**: Xuechun Luo, Ray Zhang, Haoyu Zhou, Chenchen Ma, Weicheng Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.29798)  

**Abstract**: AI voice agents now place ordinary phone calls, and regulators want AI callers to be identifiable. Vendors embed inaudible watermarks in agent speech, so a callee could check for the provider's mark. Phone calls, however, rebuild the voice from a compact codec model, sometimes more than once. In this paper, we ask whether a callee can still detect such a mark. We build an offline channel suite from reference codecs checked against official test vectors and measure released watermarks under negligent, stripping and forging operators. Much of what looks like codec damage is a verifier problem: codec delay desynchronizes detectors, and clean-audio thresholds reject surviving marks. The tandem path through the landline codec, by contrast, removes most marks of acceptable quality. A stripping codec chain leaves only the lowest-quality mark detectable on most utterances. We also evaluate verifier-side repairs and passive deepfake detectors against pre-registered criteria. No configuration passes our detection, false-accept and quality budget on every mobile path. The repairs recover only part of the tandem loss, and passive detectors flag more human speech after the codecs. 

---
# Ansight: Answer-Sensitive, Spatially Diverse Visual Token Pruning 

**Authors**: Peyman Gholami, Robert Xiao, Leonid Sigal  

**Link**: [PDF](https://arxiv.org/pdf/2612.29796)  

**Abstract**: Modern vision-language models process hundreds to thousands of visual tokens for every query, making inference expensive in both computation and memory. Token pruning methods aim to reduce this cost, but the proxies they commonly use for token importance are not explicitly designed to capture the visual representations that actually matter for the model's answer. We show that the sensitivity of a VLM's answer to each visual representation can provide effective supervision for token selection. We identify Gradient $\times$ Activation as an effective answer-label-free signal derived from the frozen model's own generated answer, and distill it into Ansight, a lightweight question-conditioned selector that operates before the language model. However, relevance alone can spend a small token budget on a single spatial region or on redundant evidence. We therefore combine Ansight with regional spatial coverage and global feature diversity, retaining visual evidence that is compact but complementary. Extensive experiments across several backbones, benchmarks, and retention budgets show that Ansight achieves the highest average relative performance in 13 of 15 backbone-budget settings, reducing the performance loss of the strongest prior method by 26%. On LLaVA-NeXT-7B, it retains 94.9% of full-model performance with only 5% of visual tokens, while cutting computation by 8.6$\times$, reducing KV-cache memory by 94%, and accelerating end-to-end inference by 2.7$\times$. We further show that Ansight transfers to long-video question answering without video-specific retraining and extends to multi-turn dialog over a fixed image. 

---
# Refuto: Testing Formalized Mathematics by Interpretation 

**Authors**: Yifeng He, Xiaoyun Gong, Yinzhe Zhao, Jicheng Wang, Wenbo Chen, Hao Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.29792)  

**Abstract**: A mechanized proof can establish the wrong theorem: the kernel checks that a formal statement follows from its assumptions, not that it matches the public claim. We call that unchecked link the formalization's reading. Even hundreds of proved theorems can leave a definition unconstrained. When we altered a Lean definition of graph $r$-degeneracy to accept every graph at $r=0$, all 812 theorems in the module still checked unchanged. Checking equivalence with a manuscript transcription (a reference) misses this gap, because equivalence with a proved theorem reduces to proving the reference. We instead test readings by interpretation, reinterpreting symbols inside the prover to test what proved theorems guarantee about a definition. A protection proof shows that every model of the retained theorems satisfies the reference, whereas a Padoa separation exhibits an admissible replacement violating it. For hereditary predicates under monotone constraints, one canonical candidate suffices. We build Refuto, a Lean 4 auditor that fixes each proof obligation by rule, delegates search to an isolated language-model agent, and replays each proof in a fresh kernel over three standard axioms while reviewers judge reference fidelity and external facts. Without references, Refuto detects 74 of 144 real misformalizations in Corrigenda across two agents (50 automatically, 24 as confirmed leads) and refutes all 60 false ProofNet statements. With body-blind manuscript references, Refuto catches 37 of 51 instance-falsifying edits in Errata with zero false alarms, whereas an agent choosing its own goals raises kernel-checked false alarms on faithful code. Across five public Lean repositories, we obtained kernel-checked evidence for 21 defects: 11 prose-reported discrepancies turned into Lean counterexamples and 10 defects reported upstream (6 confirmed, 1 acknowledged). 

---
# Runtime Performance Introspection for Specialized OS Policies 

**Authors**: Divyanshu Saxena, Eric Hayden Campbell, Sujay Yadalam, Shruti Narwaney, Diego Wearden, Rishabh Iyer, Isil Dillig, Aditya Akella  

**Link**: [PDF](https://arxiv.org/pdf/2612.29785)  

**Abstract**: Recent advances in automated code generation have enabled specialized OS policies that exploit workload- and platform-specific characteristics for substantial performance gains. However, such policies come with a fundamental tradeoff: policies optimized for particular conditions may incur significant performance regressions when deployed elsewhere. To address this tradeoff, we propose a framework for detecting and correcting OS policy misbehavior at runtime. Our approach builds on the observation that while policy implementations may vary across specializations, their objectives often remain invariant. This allows us to monitor policies through kernel-observable signals that capture their intended behavior independently of their implementations.
We establish sufficient conditions under which these signals enable accurate detection and non-degrading repair. We develop a declarative specification language and a lightweight runtime to realize these mechanisms in Linux. Our evaluation across multiple OS subsystems demonstrates that this approach mitigates performance regressions of up to three orders of magnitude while preserving the gains of specialization. Beyond specialized policies, these mechanisms also provide a systematic way to identify and correct performance shortcomings in conventional OS policies. 

---
# How Many Adapters Does a Mixture-of-Experts Model Need? Shared Expert Adapters for Efficient Tuning and Multi-Tenant Serving 

**Authors**: Ziyue Liu, Rui Lin, Xiaowen Lin, Haonan Wang, Ning Zhou, An Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.29764)  

**Abstract**: In Mixture-of-Experts (MoE) models, the expert layers hold most of the parameters and should therefore be the main target of parameter-efficient fine-tuning. The most natural way is to apply low-rank adaptation (LoRA) to each expert, giving every expert its own adapters trained on the tokens it received. However, pretrained MoE routers distribute downstream tokens highly unevenly, leaving many of these adapters with too few tokens to be learned reliably. To address this, we study shared expert adapters, which share one adapter across a group of experts and train it on the aggregated tokens of the entire group. We analyze this sharing structure from a bias-variance perspective and show that, at typical fine-tuning scales, the trade-off favors far fewer adapters than the number of experts. In particular, simply sharing one adapter among the experts on each expert-parallel (EP) device, which we call ShLoRA, already matches or outperforms per-expert LoRA with 16-32$\times$ fewer expert-adapter parameters across data scales, training regimes, evaluation domains, and model families. The device-level sharing also benefits multi-tenant serving the most: all tokens of a tenant on a device use the same adapter weights, and each tenant occupies far less adapter memory. Exploiting this structure, our serving kernel computes the adapters 3-14$\times$ faster than the MoE-LoRA operator in vLLM, and ShLoRA achieves up to 5.5$\times$ higher decode throughput. 

---
# JEPath: a world model for first-person navigation 

**Authors**: Lounes Meddahi, Elias Ramzi, Yuan Yin, Olivier Sigaud, Nicolas Thome  

**Link**: [PDF](https://arxiv.org/pdf/2612.29746)  

**Abstract**: JEPA world models combined with test-time trajectory optimization have recently achieved strong results on tasks conditioned on a single goal image. However, most of these results assume fully observable environments, and their adaptation to first-person navigation raises specific challenges. In this study, we introduce PADoom, a benchmark built on ViZDoom where the same environments and trajectories can be observed either from a fully observable top-down view or from a first-person view. We show that perceptual aliasing, where different locations produce nearly identical observations, requires combining visual and spatial information, and that the spatial signal must avoid absolute position encoding to generalize across maps. Based on these findings, we propose JEPath, a new JEPA world model that jointly predicts future visual features and ego-motion from observations and actions. Unlike models that predict absolute position, JEPath predicts motion and integrates it along candidate paths. The planner scores paths by distance to the goal rather than visual similarity, while still relying on vision to handle navigation-relevant scene structure such as obstacles. On PADoom, JEPath outperforms recent world models and goal-conditioned policies for first-person navigation. It also generalizes substantially better to unseen maps, where competing methods experience a pronounced performance drop. With the same recipe, JEPath also outperforms the world-model baselines in DMLab mazes and on long-horizon navigation in photorealistic ProcTHOR environments. Code, data, and checkpoints are available at this https URL 

---
# Virtual life from first principles and recursive self-improvement: eight virtual organs as case studies 

**Authors**: Wei Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.29735)  

**Abstract**: We build eight virtual organs and tissues - cardiomyocyte, hepatocyte, tumour-immune co-culture, gut epithelium, alveolar niche, pancreatic beta-cell, oocyte spindle and neural stem cell - each from a first-principles physical law and each improved by 120 generations of verifier-gated recursive self-improvement (RSI). First principles set the hypothesis space: from charge balance, mass balance, kill/birth flux, paracellular conductance, loop gain, stimulus-secretion coupling, spindle mechanics and gene-regulatory priming we derive dimensionless groups, ratios and thresholds and hand them to the search as candidate interaction genes. RSI acts on a structured twin whose genome is a weight vector plus binary architecture genes: a 5-fold cross-validated verifier on the train+development pool scores every proposal, a verifier-guided sweep tests all inactive candidates each generation, a residual scan proposes terms from fitting residuals, and a held-out paired-bootstrap gate with permutation and leakage probes decides whether an improvement counts. Across 20,000 simulated scenarios and 811 candidate genes (218 from first principles), the eight runs accept 50 gene additions, log 18 milestones and move mean held-out R^2 from 0.726 to 0.806 (0.618-0.953); all eight organs reach Tier A (permutation false-pass rate 0.0, leakage probe clear). The sweep and residual scan add most of the gain in generations 2-7; later generations refine or swap terms while cross-validated and held-out scores track closely (r = 0.996). We read every kept gene back in the language of the law it came from, and trace how fixing a sign-projection bug and moving the verifier inside the loop took the project from two Tier-B organs to eight Tier-A organs. Simulators, logs, results and live dashboard: this https URL 

---
# Measuring and Mitigating Chain-of-Thought Forgery 

**Authors**: Sanjay Kariyappa, G. Edward Suh  

**Link**: [PDF](https://arxiv.org/pdf/2612.29723)  

**Abstract**: Chain-of-thought (CoT) forgery is an attack that inserts reasoning-like text into lower-priority inputs to induce models to violate higher-priority instructions or circumvent safety constraints. The effectiveness of this attack depends on generating payloads that match the target model's reasoning distribution. The difficulty of producing such payloads limits both faithful evaluation of model susceptibility and adversarial training against the attack. We introduce Thought Transfer, an attack-generation pipeline that reuses a model's reasoning from a benign setting as a payload in an adversarial setting. We use Thought Transfer for both evaluation and adversarial training. First, we adapt instruction-hierarchy benchmarks to evaluate CoT forgery, achieving high CoT Forgery Rates (above $76\%$ on IHEval) across six open-weight models. Second, we post-train an instruction-tuned model with reinforcement learning (RL) to resist these attacks. Finally, we evaluate an architectural approach that augments intermediate representations with learned message-role embeddings. For Gemma 4 12B-IT, RL with our pipeline reduces CoT Forgery Rates at 1,000 payload tokens from $87$--$97\%$ to below $12\%$; adding role embeddings reduces them below $0.3\%$, preserving utility. 

---
# Semi-Implicit Belief Approximation with Learned Transport and Reweighting for POMDPs 

**Authors**: Yunuo Zhang, Nathaniel S. Keplinger, Hongchao Zhang, Baiting Luo, Ayan Mukhopadhyay, Abhishek Dubey  

**Link**: [PDF](https://arxiv.org/pdf/2612.29701)  

**Abstract**: Belief estimation in POMDPs requires approximating the posterior over latent states given a history of actions and observations. In many domains, however, the observations carry no information about the state for many consecutive timesteps, and the belief's errors accumulate. Keeping these errors small requires consistency in carrying the belief forward until the next informative observation and expressiveness in correcting it in a single update when that observation arrives. Existing belief representations assume that informative observations arrive regularly: they either rely on ground-truth states during training, or lose the hypothesis that the next informative observation supports. We propose Generative Belief Variational Inference (GBVI), built on the insight that any change in a belief decomposes into transport, which moves probability mass, and reweighting, which adjusts it in place. Semi-implicit variational inference splits the belief into components that form a density without a closed form, a memory-conditioned Hamiltonian flow transports them across timesteps, and a gated recurrent memory reweights them, with both operations learned from observations alone. On Symmetric Light-Dark, occluded Atari, and Area Search, GBVI outperforms recurrent, variational, particle-based, and state-supervised baselines, and on Area Search its belief error against the exact posterior stays low as the period without informative observations grows while the baselines' error rises. 

---
# ActivationSMC: Sequential Monte Carlo for Optimizing Activation Steering 

**Authors**: Yuhao Huang, Drake Brown, Xin Tong, Bao Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.29686)  

**Abstract**: Activation steering controls pretrained language models and beyond at inference by modifying internal activations, but its effectiveness hinges on jointly deciding where and how strongly to intervene. This creates a hard optimization over a mixed discrete-continuous space with coupled layer choices and often non-differentiable rewards, poorly handled by fixed grids or greedy decoupled search. We introduce ActivationSMC, a derivative-free black-box framework based on Sequential Monte Carlo that maintains a population of full steering configurations. It guides the population toward high-reward regions via reweighting, resampling, and stochastic mutation that preserves diverse configurations, with a multi-fidelity schedule that uses small subsets for cheap early exploration and larger subsets for precise refinement. Without updating model weights, ActivationSMC configures off-the-shelf activation steering operators such as COLD-Steer, AUSteer, CAA, and Spherical Steering. Across TruthfulQA, R-Bench, AMBER, as well as text-to-image generation using Stable Diffusion, ActivationSMC consistently outperforms native tuning. It improves collapsed baselines by up to 28.9%, raises compositional text-to-image alignment by 20-30% across four steering operators, and substantially widens its lead as joint multi-layer optimization exposes the breakdown of decoupled heuristics. 

---
# When Signs Give the Orders: A Security Analysis of Tool Hijacking by Indirect Prompt Injection in Agentic Autonomous Driving 

**Authors**: Fozle Rabbi Shafi, Mahdieh Safarzadehvahed, M. Anwar Hossain, Mohammad Zulkernine  

**Link**: [PDF](https://arxiv.org/pdf/2612.29683)  

**Abstract**: The shift from the standalone use of Large Language Models (LLMs) and Vision-Language Models (VLMs) to agentic deployment, in which models invoke tools and act on external information, introduces new attack surfaces. In agentic systems, tool invocation serves as a primary mechanism for performing actions. Since tool selection depends on the agent's interpretation of contextual information, manipulating this information can induce contextually inappropriate tool invocations (tool hijacking). In agentic autonomous driving, untrusted environmental information (e.g., text on roadside displays) can manipulate driving agents into invoking safety-critical tools. In this work, we investigate tool hijacking in autonomous driving through indirect prompt injection, whereby adversarial environmental information induces contextually unjustified driving actions. To facilitate our investigation, we introduce DriveInject, a benchmark comprising 5,988 cases spanning 7 driving actions. In DriveInject, we pair adversarial messages with genuine counterparts to jointly assess security and operational utility. Using our benchmark, we evaluate the effectiveness of tool hijacking in autonomous driving with eight language models in the textual setting, with further evaluation of selected models in visual and closed-loop settings. Our results reveal susceptibility to tool hijacking across all eight models, with textual attack success rates of 12.8-33.9% among the five models evaluated on the full benchmark. In closed-loop experiments in CARLA, 49-55% of episodes with tool hijacking result in targeted driving actions. Our two proposed mitigation techniques, reasoning-based mitigation and adapter-based fine-tuning, improve security in textual cases. However, persistent vulnerabilities in closed-loop driving highlight the need for system-level safeguards beyond agent-level mitigations. 

---
# Continuous Select-and-Prune Incremental Learning for Encrypted Traffic Classification in Distributed SDN Networks 

**Authors**: Son Duong, Hai-Anh Tran, Truong Tran  

**Link**: [PDF](https://arxiv.org/pdf/2612.29678)  

**Abstract**: Traffic classification plays an indispensable role in Computer Networks and the Internet of Things. As the cybersecurity landscape evolves, a diverse array of encrypted protocols (e.g., HTTPS, GQUIC, and TLS) is becoming increasingly prevalent. Alongside this, the challenge of encrypted traffic classification has garnered renewed attention, fostered by the increasing adoption of Deep Learning (DL) methodologies. Nonetheless, the fast-paced release of new encrypted protocols necessitates frequent retraining of DL models on reformed datasets encompassing encrypted traffic from both known and unknown applications. This requirement can lead to the issues of catastrophic forgetting, particularly when classifying unknown applications. To address this shortcoming, we propose a novel two-stage Incremental Learning (IL) paradigm based on flow-exemplar selection strategy and model pruning, CoSP, to enable continuous model evolution with unknown applications. Extensive experiments on encrypted traffic datasets in a Software-defined networking environment illustrate that our method outperforms other IL approaches, achieving 1.07% and 0.94% improvements in last accuracy and forgetting, respectively. 

---
# Newer Models, Same Mistakes: Measuring Package Hallucination Across Successive Language Model Releases 

**Authors**: Ruining Yang, Nick Nikiforakis  

**Link**: [PDF](https://arxiv.org/pdf/2612.29676)  

**Abstract**: Developers are increasingly relying on large language models (LLMs) to generate code. Existing research indicates that LLMs are prone to hallucinating nonexistent package names. This creates a potential supply chain attack: attackers can register these names on public package registries (such as PyPI) and hijack code generated by an LLM. Although model providers frequently release model updates, it remains unclear whether newer releases produce fewer such package hallucinations than older ones.
In this paper, we investigate package hallucination across different model releases through a two-part analysis. First, we review nine related studies, summarizing their evaluation methodologies and synthesizing their agreements and disagreements regarding package hallucination. We find that due to the differences among these studies in their prompts and measurement methods, their results cannot be combined and their comparisons within a model family reach different conclusions. To address this gap, we evaluate the results of 25 releases across six commercial and open-weight model families by using the same prompts. Our results show that newer model releases do not consistently reduce package hallucination. Within the same model family, one upgrade actually increased the hallucination rate on every prompt set, while the subsequent upgrade reduced the rate on every prompt set. Therefore, even if developers use the latest models, they still expose themselves to the risks brought by hallucinated package names. When conducting further analysis on these packages, we found that 241 hallucinated package names were registered on PyPI only after the release of a model that produced them. Our findings indicate that developers must carefully verify each package name before installation, while model providers also need to test each new release for package hallucination prior to deployment. 

---
# Uncertainty-Aware Sequential Monte Carlo for Hard-Constrained Diffusion 

**Authors**: Joel Keller, Taos Transue, Michael McCann, Cristina Garcia-Cardona, Bao Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.29660)  

**Abstract**: Deploying diffusion models often requires strict constraints, yet existing methods have distinct drawbacks: projection-based approaches rely on restrictive assumptions and can distort the constrained distribution, while particle methods construct intermediate potentials from point predictions of the terminal state, ignoring posterior uncertainty. Moreover, many practical constraints are non-differentiable or black-box, so gradients are unavailable. We introduce Uncertainty-Aware Sequential Monte Carlo (UA-SMC), a projection-free sampler for hard-constrained diffusion. UA-SMC directly approximates the probability of eventual constraint satisfaction and uses it as a Feynman--Kac potential. A practical time-dependent schedule captures contracting terminal uncertainty while avoiding state-dependent gradients. We analyze how approximation error in these potentials propagates to the intermediate targets and derive a finite-particle error bound. Across porous material design, rare-event sampling for nonlinear dynamics, and copyright-safe text-to-image generation, UA-SMC consistently attains high constraint satisfaction and distributional fidelity for non-differentiable and black-box constraints. 

---
# Physics-Guided Neural Surrogates for Tree-Canopy Electromagnetic Responses in Sub-6 GHz Wireless Ray Tracing 

**Authors**: Saif Ur Rahman, Rafid Umayer Murshed, Elahe Soltanaghai  

**Link**: [PDF](https://arxiv.org/pdf/2612.29656)  

**Abstract**: Accurately modeling radio propagation through vegetation is essential for wireless coverage prediction and network planning. However, conventional ray tracers often rely on simplified foliage representations that primarily account for attenuation, overlooking the directional scattering caused by electromagnetic interactions within tree canopies. Detailed electromagnetic simulations can capture these interactions but are computationally prohibitive for large-scale wireless scenes. We present FoliaRT, a reusable neural canopy representation that enables efficient, physics-informed vegetation modeling in site-specific ray tracing. FoliaRT first develops a tractable multiple-scattering model to generate electromagnetic responses across diverse canopy structures and incident wave conditions. Using these responses, we train a morphology-conditioned neural model, the learned canopy portal, that predicts transmission, absorption, and directional scattering without requiring detailed foliage reconstruction. Unlike scene-specific neural wireless models, FoliaRT can be integrated into different 3D environments through conventional ray-tracing frameworks such as SionnaRT. We evaluate FoliaRT against full-wave electromagnetic simulations, held-out canopy states, and real-world wireless measurements. FoliaRT computes a canopy response in a few milliseconds, up to 35,000 times faster than our electromagnetic scattering model. In an end-to-end evaluation using real-world AERPAW UAV measurements, FoliaRT reduces median received-power prediction error by 53%, from 4.2 dB with conventional ITU-R vegetation modeling to 2.0 dB. 

---
# MARCO: Multi-Agent Research-and-Coding for Algorithm Optimization using External Knowledge 

**Authors**: Sandeep Nishad, Venkatraman Ramakrishna, Akshar Kaul, Jayant Kalagnanam, Andrea Giovannini  

**Link**: [PDF](https://arxiv.org/pdf/2612.29655)  

**Abstract**: We propose MARCO, a methodology for multi-agent-driven algorithm optimization that explicitly separates the research phase (literature survey and design of proposal alternatives via the agent's web search and document reading tools) from the coding phase (implement, benchmark, and reason about the result). The system comprises 4 agents: research, coding, evaluator and a reviewer agent. This contrasts with evolutionary code-search systems such as AlphaEvolve and its open-source counterparts OpenEvolve, SimpleTES and SkyDiscover AdaEvolve and EvoX, which couple the same language model directly to a program mutator. We instantiate the methodology on the GPU optimization of LZ4 lossless compression, starting from the upstream open-source CPU reference and targeting the closed-source nvCOMP-LZ4 codec as baseline. Driven by Claude Opus-4.8 through Claude Code, we report two generated GPU kernels that exceed nvCOMP by $2\times$ (compress) and $2.06-5.36\times$ (decompress) in geometric mean across 42 datasets. 

---
# Energy--reliability tradeoffs at the limits of CMOS voltage scaling 

**Authors**: Trevor McCourt, Ila R. Fiete, Isaac L. Chuang  

**Link**: [PDF](https://arxiv.org/pdf/2612.29625)  

**Abstract**: AI models may be able to efficiently correct for the errors introduced by ultra-low-voltage, \emph{reliably unreliable} digital processors: this work develops a complete physical theory of the \emph{energy-reliability tradeoffs} inherent to this new type of hardware, opening the door to system design. Our analysis shows that a CMOS multiply-accumulate circuit could operate efficiently at voltages as low as $\sim 120$\, mV, using $\sim 40\times$ less energy per operation than a standard 1\, V implementation, while maintaining error rates low enough to run inference on a fault-tolerant AI model. Errors in other critical circuits, such as communication interconnects, are governed by the same physics as the logic that we focus on here. As such, it should be straightforward to extend our theory to cover most aspects of a modern AI inference processor: useful, reliably unreliable hardware may not be too far out of reach. 

---
# SAM-FoundationX: An Open-Source, End-to-End Perception Pipeline for Millimetre-Accurate Zero-Shot 6-DoF Pose Estimation 

**Authors**: Zheng Wang, Yizhou Zhao, Bowen Wen, Wind Yuan, Nishant Sharma, Louise Huang, Gabriel James Goenawan, Zi Jian Yew, Felix Neumann, Anton Boykov  

**Link**: [PDF](https://arxiv.org/pdf/2612.29622)  

**Abstract**: Robotic manipulation requires accurate object localization in workcells whose part catalogues, camera configurations, and visual conditions can change. We present SAM-FoundationX, an open-source perception pipeline for CAD-based 6-DoF object pose estimation that combines pretrained segmentation, stereo, and pose models without target-object neural-network fine-tuning. SAM 3 generates text-prompted instance proposals, and FoundationPose registers each candidate against its object model. For calibrated multi-view RGB input, FoundationStereo provides metric depth through feasibility-aware stereo-pair selection; measured depth can be used when available. Geometric feedback connects these stages through optional CAD-guided re-segmentation, render-based candidate ranking, and cross-view pose consolidation. Dataset-specific configurations expose the sensing and selection choices needed for deployment while keeping the pretrained networks fixed. We evaluate the pipeline on selected BOP datasets, covering household-object manipulation and industrial part localization. We then demonstrate the pipeline on a real AgileX Piper arm in a camera-calibration and pick-and-place workflow. The study examines how component integration, calibration, and proposal selection influence application-relevant perception, and discusses the requirements for connecting the resulting poses to a robotic manipulation system. 

---
# MOSAIC: Mode-Aware Prototypical NeuroSymbolic AI for Concept Learning 

**Authors**: Luca Andolfi, Lolézio Viora Marquet, Eleonora Giunchiglia  

**Link**: [PDF](https://arxiv.org/pdf/2612.29621)  

**Abstract**: NeuroSymbolic (NeSy) predictors need disentangled concepts to generalise robustly, yet under knowledge supervision alone they are prone to reasoning shortcuts (RSs): concept mappings that satisfy the knowledge with unintended semantics. Prototypical NeSy predictors mitigate RSs with minimal concept annotations, but ground each concept with a single prototype, which is limiting when a concept has several realisations, or modes, unknown a priori. We formalise a NeSy data-generation process with multiple latent modes per concept and propose Mode-Aware PrOtotypical NeuroSymbolic AI for Concept Learning (MOSAIC), which discovers anonymous modes from concept-level annotations alone using infinite mixtures and couples them with any NeSy reasoner. We derive its embedding update and prove that optimal mode-aware predictors ground the concepts and recover their modes up to a permutation, that query-to-prototype distances identify these predictors up to Euclidean transformations, and that mode-blind predictors instead remain mode-entangled even under full concept supervision. Empirically, MOSAIC improves concept grounding over existing RS mitigation strategies on the new Omniglot-EvenOdd benchmark and on the real-world, high-stakes autonomous driving BDD-OIA task. 

---
# Rethinking Item Response Theory for LLM Evaluation with Item-Marginalized Maximum Likelihood 

**Authors**: Longwei Cong, Leon Camus, Sebastian Gombert, Zhifan Sun, Daniel Bengs, Hendrik Drachsler, Ulf Kroehne  

**Link**: [PDF](https://arxiv.org/pdf/2612.29610)  

**Abstract**: Item Response Theory (IRT) is increasingly used to rank language models, analyze benchmarks, and reduce evaluation cost. Yet conventional IRT estimation was developed for a response matrix geometry with many examinees and comparatively few items. Modern LLM evaluation often reverses this regime, comparing a small number of models on hundreds or thousands of benchmark items. We study the consequences of this mismatch and develop item-marginalized IRT estimation as an alternative formulation which treats evaluated model abilities as fixed inferential targets and benchmark items as random effects. Across simulations calibrated to six benchmarks, we find a systematic geometry-dependent crossover. Conventional person-marginalized IRT performs better when models are abundant, whereas item marginalization becomes increasingly advantageous as the response matrix becomes item rich. With only 12 models, item marginalization reduces average Kendall ranking loss across six benchmarks by 56% relative to person marginalization. This advantage translates directly to efficient LLM evaluation. With only 12--40 calibration models, item-marginalized item selection reduces held-out ranking loss by 18%, enabling IRT-based benchmark distillation from only a few dozen fully evaluated models rather than requiring large historical response matrices. On real sparse response matrices, item marginalization also consistently improves ranking recovery over conventional IRT. Mechanism and robustness experiments attribute these gains to improved population generalization of item characteristics and show that the crossover persists across alternative IRT models and strongly non-Gaussian latent populations. These results suggest that the direction of marginalization should reflect the geometry and generalization target of the evaluation, making IRT better aligned with modern LLM evaluation. 

---
# Internalizing Dense Recommendation Knowledge for Generative Recommendation via Progressive Transfer 

**Authors**: Yuxi Huang, Silin Zhou, Chenhao Wang, Rui Zhang, Shen Gao, Shuo Shang  

**Link**: [PDF](https://arxiv.org/pdf/2612.29601)  

**Abstract**: Generative recommendation (GR) has emerged as a promising paradigm for end-to-end item retrieval, directly generating semantic identifiers (SIDs) of target items from user interaction histories. Recent studies have highlighted the value of dense recommendation (DR) knowledge for improving performance in GR. However, existing approaches primarily exploit DR knowledge for SID learning or auxiliary dense retrieval, leaving its potential for training the generative model itself underexplored. We propose DEGET, a progressive Dense-to-Generative Transfer framework that integrates DR knowledge of dense matching into GR's native encoder-decoder architecture. DEGET first jointly optimizes the semantic projector and encoder through full-catalog dense matching, enabling them to capture user preference knowledge from DR. The learned projector is then used to quantize items into SIDs. With the entire encoder and dense item representations frozen, which preserve user preference knowledge learned from the full catalog, DEGET trains the decoder to express this dense knowledge through SID generation, thereby grounding the shared SID embeddings in DR knowledge. These SID embeddings are subsequently combined with the frozen item representations for SID-based history encoding, and joint encoder-decoder adaptation internalizes the transferred knowledge within GR. Extensive experiments on real-world datasets demonstrate substantial improvements over strong recommendation baselines. By preserving baseline SID tokenizers and applying DEGET's progressive transfer strategy, existing GR methods also achieve consistent performance gains. Our code is available at this https URL. 

---
# Settlement-Safe Serverless Compute: Verifying Exactly-Once Metering in Dyson, and Where It Still Over-Bills 

**Authors**: Nripesh Niketan, Vaatsalya Shrivastva, Bhushan Srivastava, Sushant Mishra  

**Link**: [PDF](https://arxiv.org/pdf/2612.29598)  

**Abstract**: Metered serverless compute promises to bill only what a job consumes, yet the mechanisms that make such a bill correct under crashed controllers, lost responses and eventually consistent provider APIs are rarely described, let alone verified. We analyse Dyson, a production service that runs bounded Python workloads as single Cloud Run Jobs on fixed CPU and NVIDIA L4 profiles and settles measured usage against an external credit ledger. Dyson reserves a credit ceiling before launch, binds one provider execution to the job by a private identity, and freezes an immutable settlement intent from provider timing before it moves money. We extract the protocol from the shipped code, formalise it in TLA+ and an executable model and exhaustively verify nine invariant families plus liveness over all 7,333 reachable states: a job is charged at most once and only for a provider-recorded execution in every configuration, and every job settles under five stated assumptions, each load-bearing one yielding a counterexample when removed. The analysis exposes two gaps that 600 unit tests had not caught. Measurements on the production channel, joined with the provider's execution and task records, put settlement at about 0.35 s of control-plane work per settlement and expose a third gap, in the metering itself: Dyson anchors on the time a task was scheduled, not started, so an account pays for 60-88 s of provisioning per job, a third to two thirds more than the one-minute minimum, and for cancellations that never ran. We derive design rules for metered job services on at-least-once cloud primitives. 

---
# Measuring the Model, Not the Drive: How Well Do Open-Loop Metrics Predict Closed-Loop Driving Robustness under Visual Degradations? 

**Authors**: Shayok Bagchi, Abrar Majeedi, Yin Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.29585)  

**Abstract**: Robustness of driving policies to camera corruption is usually reported open loop: corrupt a frame and measure how far the prediction moves. Closed-loop evaluation is mature but expensive, and to our knowledge the two have not been compared for the same policy under the same corruptions. We make that comparison for DriveMoE, a mixture-of-experts vision-language-action (VLA) model. We execute 130 closed-loop Bench2Drive runs in CARLA, covering ten routes under a clean condition and four camera corruptions at three severities, and replay the frames captured on the clean runs through the same model open loop with identical per-frame corruption seeds (6,298 frame evaluations). The open-loop quantity, the displacement of the predicted waypoints from the model's own clean prediction, measures sensitivity and not task error. It increases with severity in every corruption family, but it is small in physical terms: 0.7 to 5.2 cm on average and up to 15.2 cm at the 95th percentile. Closed loop, the paired change in Driving Score against each route's clean run lies between -3.85 and +10.73 points across the twelve corrupted conditions, and every 95% confidence interval contains zero. With one run per cell the design resolves only mean changes of about 23 points, and the clean runs of one route span 64 points, so the result bounds the effect of corruption and does not establish that the policy is robust. TCP, whose predictions move by 0.47 to 1.22 m under the same corruptions, scores below DriveMoE on matched cells and loses Driving Score at the highest severity. An open-loop corruption score should therefore be reported in physical units and read as a measure of the model. A claim about closed-loop driving requires closed-loop runs with repeated seeds. 

---
# Time Series Foundation Models Can Be Effective Forecasters for Irregular Time Series 

**Authors**: Chin-Chia Michael Yeh, Minghua Xu, Leo Arnal, Mukul Goyal, Jingze Sun, Yuhan Ellen Song, Surya Vamsi Kurella, Aravind Padmasanan, Udaya Prasad Vakalapudi, Abhinav Ayush, Praneet Pabolu, Kristal Curtis, Joseph Ross, Abhinav Mathur, Liang Gou  

**Link**: [PDF](https://arxiv.org/pdf/2612.29573)  

**Abstract**: Time series foundation models (TSFMs) offer strong zero-shot forecasting across domains. Their ability to transfer without task-specific training makes them attractive for sparse irregular forecasting, yet they are typically applied to regularly sampled sequences. Inspired by temporal point process modeling, we study an inference-time event-sequence interface that represents each observed event by its value and inter-event interval, enabling frozen TSFMs to produce next-event value and timing forecasts without regular-grid imputation. On 85 Time-IMM series from nine dataset families, the event-sequence interface achieves lower normalized value MAE and MSE than regular-grid interfaces for each of the five evaluated TSFMs; both errors are also lower in 8 of 9 dataset families. Both interfaces use the same frozen TSFM checkpoint and are evaluated on the same held-out examples, providing evidence that the input interface can be an important performance bottleneck for frozen TSFMs on irregular time series. Compared with four trained irregular baselines, frozen TSFMs using the event-sequence interface achieve lower next-event value and timing errors. On seven EasyTPP datasets, frozen TSFMs using the event-sequence interface provide competitive next-event timing forecasts relative to TPP baselines trained on each dataset. Together, the results show that frozen TSFMs can effectively forecast sparse irregular time series through the event-sequence interface. 

---
# TriAD: A Tri-Mode Autoregressive-Diffusion Language Model 

**Authors**: Yong Liu, Yeonjoon Jung, Xiaoyou Wu, Yuxuan Lou, Scott Hoang, Ajay Jaiswal, Faith Ilhan, Han-byul Kim, Lauren Hannah, Richa Dixit, Minsik Cho, Cho-Jui Hsieh, Yingyan Celine Lin  

**Link**: [PDF](https://arxiv.org/pdf/2612.29567)  

**Abstract**: Standard autoregressive (AR) decoding generates one token per sequence per forward pass, limiting throughput. Diffusion language models predict multiple tokens in parallel, but many AR-to-diffusion conversion methods rely on costly full fine-tuning. We investigate whether low-rank updates can recover diffusion performance on a frozen AR backbone. Approximating the weight updates via truncated singular value decomposition (SVD) preserves most of the benchmark performance of Fast-dLLM v2 and OPDLM but yields poor results on Dream-Base and Efficient-DLM. For the latter two models, refining the low-rank factors and normalization parameters on 300M tokens nearly restores their original diffusion performance. Motivated by these findings, we introduce \textbf{TriAD}, which supports AR generation, standalone diffusion, and self-speculative decoding on a single frozen AR backbone. Starting from a pretrained AR checkpoint, we train only switchable low-rank adapters and separate normalization parameters. TriAD uses the unmodified AR model for both AR generation and draft verification. Its shallow diffusion drafter combines layer skipping, FFN skipping, and reuse of the AR model's prefix KV cache. Extending adaptation to all decoder layers enables standalone diffusion generation. On Qwen3-8B, TriAD achieves a mean standalone diffusion score of 70.7 across eight benchmarks, versus 69.9 for Nemotron-Labs-Diffusion. Across seven decoding benchmarks on a single NVIDIA H200 at batch size one, TriAD achieves a mean decode-phase speedup of $5.47\times$ over greedy AR decoding, outperforming EAGLE-3 and DFlash in both mean acceptance length and speedup. 

---
# Phase-Frame-Object: Pre-Execution Screening for One-Shot Imitation Learning in Robotic Manipulation 

**Authors**: Xiaoshuai Chen, Wei Chen, Dongmyoung Lee, Rui Zong, Jingqi Jiang, Nicolas Rojas, Petar Kormushev  

**Link**: [PDF](https://arxiv.org/pdf/2612.29549)  

**Abstract**: One-shot imitation transfers a skill from a single demonstration to a new scene with different object poses. In object-centric transfer, the system estimates the boundaries of the demonstrated contact phases, the scene-to-robot frame transform, and the object and its pose for each phase. These estimates determine the trajectory. After contact, their errors are coupled with disturbances such as slip, so deviations do not reliably indicate which estimate was wrong. We therefore present Phase-Frame-Object (PFO), which checks temporal phase segmentation, frame alignment, and object binding before execution. The checks return dimensionless slacks, each zero at its acceptance boundary. PFO executes when their soft minimum is nonnegative, without per-deployment calibration. After a rejection, the slacks select the module to retry and the soft minimum ranks candidate object poses. On 451 real-world rollouts from seven multi-phase tasks, PFO predicted failure before motion with a mean AUROC of 0.969 and accepted 72.2% of rollouts on average, reducing the failure rate from 29.2% to 4.5%. With slack-directed re-binding, PFO accepted 82.3% on average at a 4.0% failure rate. Using one tenth of the time budget, PFO found acceptable bindings for nearly as many rejected rollouts as random restarts across all roles. 

---
# TTS-Route: Query-Adaptive Test-Time Scaling Graphs on the Fly 

**Authors**: Fali Wang, Jingying Zeng, Zhenwei Dai, Ziwei Dong, Pasan Dissanayake, Yue Xing, Hui Liu, Xianfeng Tang, Qi He, Suhang Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.29495)  

**Abstract**: Test-Time Scaling (TTS) improves large language models (LLMs) by allocating additional computation at inference time. However, existing work typically optimizes task-level compute allocation, such as using a single TTS graph across a task, overlooking substantial variation in per-query compute requirements. We therefore study a novel problem of query-adaptive TTS routing: given a weak-to-strong LLM pool and a target average compute budget, the goal is to adaptively select the model, scaling strategy, and realized TTS graph for each query. This is challenging because non-Euclidean TTS graphs are difficult to predict directly, informative configuration signals remain unclear, and global compute must be allocated adaptively across queries. To address these challenges, our pilot experiments reveal three insights: (1) TTS graphs should adapt to runtime response quality; (2) per-action success probabilities provide a stable learning target; and (3) low-cost probe responses and verifier feedback improve routing reliability. Based on these insights, we propose TTS-Route, combining a budget-aware TTS-Router for per-action success estimation and Lagrangian action selection with a training-free TTS-Planner that constructs TTS graphs on the fly using verifier feedback. Experiments on three datasets show that TTS-Route achieves the strongest performance--cost trade-off among strong baselines and generalizes to monetary budgets and out-of-distribution queries. 

---
# Developing a Super Intelligence (SI) agent system for NCNR tools and data 

**Authors**: Arin Joshi, Minjae Youn, Brian B. Maranville, William D. Ratcliff, Alan Munter  

**Link**: [PDF](https://arxiv.org/pdf/2612.29481)  

**Abstract**: Large language model (LLM) agents are increasingly proposed as a way to help researchers work with instruments, data, and software of user facilities, but less attention has been given to what a facility must already have in place for such an agent to be useful. This question is examined by CHRNS-SI, an agent built on NIST's on-premises RChat LLM service for the NIST's Center for Neutron Research (NCNR), which hosts hundreds of guest researchers each year across 28 instruments. CHRNS-SI gives the model access to 20 tools through the Model Context Protocol, covering instrument schedules, raw data catalogs, experiment logsheets, the personnel directory, live helium inventory, retrieval over facility documentation, and the reductus reflectometry reduction service. Most of these tools are thin wrappers over application programming interfaces (APIs) that the facility developed in the past, and reductus was integrated with no changes to its code. This experience suggests that a facility's SI-readiness depends on mature, programmatically accessible data, metadata, and reduction infrastructure. Building on that infrastructure, the agent changes what users can do with it. Users can discover tools and options they did not know existed, and a single request can combine information from several services that previously had to be used one at a time. The same tools also form the basis for agentic workflows, which CHRNS-SI does not yet implement. 

---
# HumAInFlow: A No-Code Tool for Socio-Technical Process Simulation and Fairness Analysis 

**Authors**: Giovanna Broccia, Lucio Lelii, Roberto Cirillo, Giorgio O. Spagnolo, Alessio Ferrari  

**Link**: [PDF](https://arxiv.org/pdf/2612.29467)  

**Abstract**: Fairness in socio-technical processes depends on how human, organisational, and technical components interact across activities and decisions. Assessing fairness therefore requires examining both where unfair effects arise and how they propagate through a process. We present HumAInFlow, a no-code platform for modelling, executing, simulating, and analysing socio-technical processes with dedicated support for fairness-oriented experimentation. HumAInFlow allows analysts to inject bias and apply mitigation interventions at selected process steps to investigate their effects on process behaviour and outcomes. By comparing baseline executions with biased or mitigated variants, analysts can examine changes in intermediate results, routing decisions, and final outcomes. These comparisons support the investigation of how local biases affect the wider process and whether candidate mitigations reduce their downstream consequences. We make the demonstration of the tool available at: this https URL 3Wb0Lqg. 

---
# Glassbox for a Black Box: Probing Small LLMs' Internal Signals for Better Verification and Reasoning 

**Authors**: Mingyu Jin, Haoming Wang, Jie Cai, Woody Gan, Hui Shen, Jie Fu, Xi Ye, Mengnan Du, Jesse Thomason, Julian McAuley  

**Link**: [PDF](https://arxiv.org/pdf/2612.29452)  

**Abstract**: Large language models (LLMs) can produce convincing reasoning traces that lead to incorrect answers. For black-box LLMs such as GPT, the internal states that may reveal such errors remain inaccessible. This raises a fundamental question: can a smaller open-weight white-box model detect an incorrect final answer by reading the reasoning traces? We introduce Glassbox, a verifier that predicts answer correctness from the internal activations of a frozen open-weight reader. A linear probe uses activations from either the reader's attention heads or its MLP neurons to predict whether the closed model's final answer is correct. Across five benchmarks spanning mathematics, law, and medicine, a probe on Qwen3.5-9B's attention heads achieves a mean AUROC of 0.824 for detecting incorrect GPT answers, compared with 0.789 for the strongest baseline, the same model prompted as a judge. We next ask whether a single MLP neuron or attention head can predict final-answer errors and find individual neurons also carry a strong error signal. Predictive information is accessible even from a small neuron subset: a probe on five MLP neurons in Llama-3.1-8B-Instruct, selected on AIME, achieves 0.765 AUROC on Omni-MATH without retraining. Finally, we use Glassbox to weight answers sampled by DeepSeek-V4-Pro by their estimated probability of correctness. Glassbox can also stop sampling once the leading answer is ahead of the runner-up by a preset margin in weighted votes. This matches the 73.8% accuracy of a five-solution majority vote with just two solutions per problem on average. Code is available at this https URL. 

---
# Kwen: From Post-Trained Qwen to Fixed-State Recurrence 

**Authors**: Jiajun Huang, Chengyuan Li, Feiyu Yin, TungYu Yeung  

**Link**: [PDF](https://arxiv.org/pdf/2612.28848)  

**Abstract**: Full attention lets language models access any past token, but its key-value (KV) cache grows with context length. Kimi Delta Attention (KDA) avoids this growth by compressing key-value pairs into a fixed-size recurrent state, but later updates can overwrite earlier associations before a relevant query arrives, impairing long-range retrieval. We propose Kwen (KDA reborn in Qwen), a fully recurrent model obtained by converting post-trained Qwen3.5 teachers. Kwen replaces the teacher's Gated Delta Network (GDN) layers with ordinary KDA and the teacher's full-attention layers with expanded-state KDA (ES-KDA), doubling the recurrent state capacity at those former attention layers. We transfer compatible teacher projections and GDN decay parameters, then adapt the replacement mixers under teacher supervision before fine-tuning the full model. Together, state expansion and parameter transfer support capability recovery after full attention is removed. At 2B and 4B scales, the converted models recover substantial performance on knowledge, mathematics, and coding tasks, with particularly strong recovery on knowledge and mathematics. Reasoning-intensive tasks improve more gradually. On RULER, Kwen 4B averages 96.5% over nine tasks and six input lengths from 4K to 128K while keeping request-state allocation fixed. At 128K input tokens, its request cache is 131 MiB compared with 4,158 MiB for Qwen3.5-4B, while optimized end-to-end runtime is 1.65 times faster. These results characterize teacher-guided conversion as a deployment-oriented approach for obtaining fixed-state recurrent models from post-trained hybrid language models. 

---
# Language-Guided Manipulation Planning with Implicit and Explicit Specifications 

**Authors**: Nayesha Gandotra, Eyal Weiss, Sandip Aine, Oren Salzman, Maxim Likhachev  

**Link**: [PDF](https://arxiv.org/pdf/2612.27959)  

**Abstract**: Language-based task specifications offer an intuitive way to instruct robots in human-centric environments, yet some instructions map cleanly to verifiable goal conditions while others carry unspoken preferences that are hard to formalize programmatically and hence require expensive external judgment. We call the former explicit requirements, which govern feasibility, and the latter implicit preferences, which determine plan quality. Recent work has used language models (LMs) for both planning and preference reasoning, yet problem formulations seldom make this distinction explicit, and planning under both remains challenging due to costly judgments. In this paper, we address this gap by introducing \textbf{LEXIS} (Language-guided EXplicit-Implicit Search), an anytime Monte Carlo Tree Search (MCTS) planner that validates every returned plan against the explicit requirements while continuing to search for higher implicit quality. LEXIS leverages LM-generated plan skeletons as priors to guide exploration. To limit expensive evaluations, it queries the preference evaluator sparsely, chiefly at backtracking points, using its feedback to rank candidate plans and steer subsequent search. We evaluate LEXIS, with Claude Opus 5.5 as the LM, on two long-horizon manipulation domains: intuitive grocery packing and creative block building. First, we show that LEXIS achieves a better trade-off between task success and LM cost than baselines, and identify through ablations the algorithmic components that account for it. Second, we demonstrate across both domains the value of keeping an implicit evaluator in the loop: it optimizes qualities that are hard to formalize, and weighs several of them against each other without a fixed combination rule. 

---
# Useful, Ubiquitous, Uneven: Findings from Google's AI & Economy ATLAS 2.0 

**Authors**: Rossi Abi-Rafeh, Guillaume Aimard, Yiyuan Chen, Mihai Codreanu, Zanna Iscenko, Joseph Levine, Shree Pandya, Vivek Sampathkumar, Scott Strand, Jacob Light, Natalia Ordaz Reynoso, Arthur Turrell, Daniel Rock, Anu Madgavkar, Fabien Curto Millet, James Manyika  

**Link**: [PDF](https://arxiv.org/pdf/2612.24667)  

**Abstract**: This paper presents Google's AI & Economy ATLAS 2.0 (Activity, Task, Landscape, and Adoption Study). Using privacy-preserving methods, we analyze 60 million de-identified interactions, four times the scale of ATLAS 1.0, from the Gemini App, Google AI Mode, and Gemini API across 151 countries. We find that AI diffusion remains broad but shallow: at work, AI touches most jobs, but rarely most of a job. Just 250 of 2,083 O*NET detailed work activities generate 73% of work-related AI usage. They appear in 78% of occupations, yet cover at least half of a job's activities in only 11% of jobs. Nine in ten consumer conversations happen outside work, with growing productive household use. We also present new findings on international and subnational diffusion, and on the use of AI for adult learning. Over 90% of cross-country differences in conversational AI usage per capita reflect weekly users per capita (AI reach), rather than conversations per user (AI depth). Controlling for Internet access reduces the AI reach gap between the top and bottom 20% of countries from 26x to 7x. Globally, young adults aged 18-34 adopt AI at twice the per capita rate of adults aged 45-64, and up to more than three times the rate in lower-adoption countries. Within the US and Europe, subnational gaps in AI reach are smaller: urban areas average 1.3 to 1.7x as many weekly users per capita as rural areas, and work-related AI usage mirrors local economic activity. Finally, over 70% of US adult learning and education queries involve self-directed learning rather than formal coursework, particularly around languages and history. 

---
