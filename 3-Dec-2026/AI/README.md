# Grounded Policy Learning for Computer Use Agents 

**Authors**: Hyunseo Yang, Byungwoo Jeon, Jinheon Baek, Jinwoo Shin  

**Link**: [PDF](https://arxiv.org/pdf/2612.04357)  

**Abstract**: Multi-modal large language models have given rise to computer use agents (CUAs) that perceive screenshots and operate real desktop applications over long horizons. However, these agents frequently take actions that are plausible for the task at hand but not grounded in the given screen. We attribute this behavior to imitation learning on human demonstrations, in which nearly every action has its intended effect. The agent can therefore predict the next action from the instruction and its previous actions without reading the current screen. To address this, we introduce Grounded Policy Learning (GPL), a simple, yet effective reinforcement learning framework that rewards a CUA for actions that match the current screen rather than for actions that are merely plausible for the given task. Specifically, to prevent the agent from earning this reward without reading the screen, GPL first constructs counterfactual state pairs and then trains the agent using the pairs. Each pair keeps the instruction and previous actions the same and contrasts a screenshot and the screen description that the agent writes before acting with a realistic variant. The variant replaces either one sentence of the description with a sentence that describes the previous or next screen, or one interface element in the screenshot with a similar element from another screenshot. We also introduce a new benchmark called CUASense, whose screen sensitivity index measures how much the actions of a CUA change when only the current screenshot is edited. With only 1K AgentNet demonstrations, GPL improves the OSWorld-Verified success rate from 37.6% to 48.0% on Qwen3.5-9B and from 63.6% to 68.3% on UI-Venus-2-9B, while increasing screen sensitivity index from 54.7 to 63.0 on Qwen3.5-9B. 

---
# Inferring cognitive profiles with cognition-conditioned deep inverse planning 

**Authors**: Sounak Banerjee, Deepak Edakkattil Gopinath, Bonnie Yang, Emily Sumner, Guy Rosman, Eugene Vinitsky, Mark K Ho  

**Link**: [PDF](https://arxiv.org/pdf/2612.04336)  

**Abstract**: Bounded rationality proposes that humans think and act as best they can given limited cognitive resources. For example, to solve complex problems, people routinely engage in subtasking, in which they chain together solutions to simpler subtasks. But the boundedly rational solution to a task depends on a person's cognitive profile, the individual factors that determine what they find rewarding or cognitively effortful. This makes it hard to use bounded rationality to analyze human behavior in naturalistic tasks, as it requires computing optimal solutions under many different candidate profiles. Our method, cognition-conditioned deep inverse planning (CCDIP), addresses this by training a single hierarchical policy that takes cognitive parameters as input and yields tractable action likelihoods. By inverting this forward model, we can then recover people's subtasking strategies and cognitive profiles from their behavior. In simulation, CCDIP recovers parameters of agents with known profiles. On a new dataset of participants performing a driving task (N = 39, ~345,000 timesteps), CCDIP shows that attentional factors are needed to explain behavior and reveals stable individual differences in cognitive parameters. CCDIP thus offers a route to theory-driven, interpretable cognitive modeling in naturalistic tasks where traditional approaches do not scale. 

---
# Permuted Evolutionary Tuning Improves Protein Language Modeling for Variant Effect Prediction 

**Authors**: Saar Shoer, Etowah Adams, Robert Steele, Mohammed AlQuraishi  

**Link**: [PDF](https://arxiv.org/pdf/2612.04304)  

**Abstract**: Understanding and predicting protein fitness is central to basic biology and protein design. In nature, protein fitness landscapes are probed by random mutations, genetic drift, and selection. Experimentally, deep mutational scanning maps local fitness landscapes under controlled conditions. Protein language models provide a computational route for estimating hidden regions of these landscapes. Masked-token objectives are well suited for modeling amino acid substitutions, whereas insertions and deletions are challenging to represent as they alter sequence length. We show that continued training of a protein language model with a new permuted homologous sequence-to-sequence denoising objective substantially improves zero-shot variant effect prediction on the ProteinGym benchmarks relative to baseline ProtT5. For substitutions, the Spearman correlation increased from 0.397 to 0.432, surpassing the strongest single-sequence model, ESM2 at 0.414. Gains were even more pronounced for indels, increasing from 0.215 to 0.491, falling short of the best predictor, PoET at 0.517, while outperforming it in 7 out of 11 subcategories. 

---
# What Survives Preregistered Testing in Multi-Agent Handoffs? 

**Authors**: Xiaobo Chen, Genliang Zhu, Ziyuan Wang, Chu Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.04274)  

**Abstract**: A user tells an AI assistant that a one-week delivery delay is fine, or a packaging change is fine, but not both. An orchestrator splits the request across parallel subagents. Each part passes its own check, yet the merged plan can break the rule: accepted, but wrong. We tested which handoff designs keep such requirements in seven preregistered layers with over 8,000 workflows and nine models, scored exactly with no LLM judge. We varied whether subagents see the full request or a brief, whether they return summaries or structured records, and whether the merger rereads the request. No interface effect held up across task sets. Rereading at merge helped Qwen3-8B on the original tasks (+5.6 points, Holm p = 0.028) but not on fresh tasks (+2.4, p = 0.44). Visibility and handoff-form effects varied across three task sets (I^2 = 86% and 87%). Two early effects came from the instrument: empty summaries and an orchestrator that answered instead of delegating. A replication on five new models, including two GPT-6.1 tiers, added equivalence tests. Every interface contrast (visibility, rereading, handoff form) stayed within +/-10 points for the GPT-6.1 tiers, gpt-oss-20b and Gemma-4-12B. Only GLM-4.7-Flash differed, and only where its outputs hit the length limit. A single agent reading the whole request was the cheapest design for every model, never dominated on quality and cost. With GPT-6.1 it cost under a fifth of any parallel design. Builders should start from a single context and test handoff designs on many task sets. 

---
# Object persistence under correlated RGB-D misses: a matched-count study of evidence accumulation 

**Authors**: Abdul Basit, Ahbab Al Mohammad Siddiquee, Muhammad Shafique  

**Link**: [PDF](https://arxiv.org/pdf/2612.04232)  

**Abstract**: A robot revisiting a scene must decide whether a previously observed object remains at its remembered location or was simply missed by perception. Consecutive RGB-D misses can share viewpoint, occlusion, and frontend failure modes, so treating them as independent may overstate evidence for departure. We study how repeated misses should update remembered-object belief. Under a common observation and localization model, we compare IID accumulation, redundancy-aware thinning, adaptive detection probability, and two-state Markov reliability. A matched-count stress test fixes scene evolution, route, and miss count while placing 30% of eligible misses either across dispersed frames or in one contiguous run. Because missed frames are not opportunity-matched, the test measures cluster sensitivity rather than a pure order effect. IID has the lowest dispersed-miss NLL (0.841) but incurs a 3.073 cluster penalty. Thinning reduces this penalty to 1.020, while adaptive and Markov models are less cluster-sensitive but fit dispersed misses worse. With the fixed RGB-D frontend and moderate pose error, adaptive detection probability has the lowest observed NLL (1.636), with no resolved Markov improvement. These results show that correlated misses should not automatically count as fresh independent evidence. 

---
# Additive write-time verification corrects early-committed visual errors 

**Authors**: Chenxi He, Pietro Liò  

**Link**: [PDF](https://arxiv.org/pdf/2612.04227)  

**Abstract**: An early mistake during decoding can become a premise for later predictions. Subsequent clauses or turns then stay consistent with that mistake even when the source image or text remains in view, so editing finished text leaves dependent spans corrupted. Here we test how commitment timing shapes error cascades and introduce write-time state verification for diffusion and autoregressive models. Controlled interventions show that early wrong claims cause larger downstream errors than late ones, and initial count errors persist across multi-turn dialogues. As words form during decoding, an online monitor flags checkable claims. External verifiers score candidate values and combine them with the generator's commit-step distribution to update the active state before dependent text forms. Across nine 7B-32B vision-language models, write-time verification raises mean count scores by up to 20.7 percentage points. The same systems prevent multi-turn error propagation and extend to text reasoning and constrained generation. 

---
# Generalist Terminal-Use Agents for Event Extraction in Aviation Accident Investigations 

**Authors**: Jaya Adithya Pavuluri, Ming Shen, Ben Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.04222)  

**Abstract**: Generalist terminal-use agents can operate over heterogeneous aviation investigation evidence, but converting that evidence into standardized safety codes remains difficult. We evaluate two model backbones across three harnesses on 134 NTSB cases, requiring agents to produce occurrence-code and phase-of-flight-code pairs from raw evidence without a fixed preprocessing pipeline. The strongest system reaches 40.54% tuple micro-F1. The gold-narrative ablation shows that substantial taxonomy-coding difficulty remains even when evidence extraction is simplified. Behavioral profiling reveals substantial variation in how agents explore and process the same investigation evidence, but these differences are difficult to interpret in terms of coding performance and do not consistently correspond to higher scores. These findings present aviation accident records as a realistic testbed for studying agents on complex, safety-critical tasks. 

---
# Shell or Screen? Benchmarking Personal Assistant Agents on a Computer in Use 

**Authors**: Kangjia Zhao, Chenglong Li, Xingwei Qu, Wei Chow, Haozhan Shen, Yuhao Xia, Jiajun Li, Lingdong Kong, Songhua Liu, Tiancheng Zhao, Chen Zhi, Jianwei Yin  

**Link**: [PDF](https://arxiv.org/pdf/2612.04217)  

**Abstract**: We consider a personal assistant agent that works on the same computer as its user. A request states only part of what the user means. The rest is left to common ground, the knowledge the user assumes the assistant shares. Following the request to the letter can still produce the wrong result. The assistant therefore has to notice the situation on the computer and use it to infer what the user means. We introduce ShellOrScreen, a benchmark in which the situation is in the state of the computer, and no request mentions it. Its 207 tasks test whether an assistant can use the situation to decide what to do, when to do it, and whether to use the shell or the screen. We evaluate 15 models, including flagship models from several developers. The best, Claude Opus 5.5, succeeds on 59.9% of tasks, and 13 of the 15 models succeed on fewer than half. In follow-up experiments on seven of the models, two published rules for choosing between the shell and the screen leave average success close to the unguided baseline. By contrast, giving the models a reminder and the facts of the situation raises average success from 37.5% to 67.9% and narrows the gap between models. Also stating what the user means raises the average to 82.2%, and all seven succeed on at least three-quarters of the tasks. Yet when a user hands over work and leaves the rest unsaid, current models differ widely and often fail. 

---
# CrossIRT: From Fragmented Agent Leaderboards to Transferable Process Signals 

**Authors**: Beiduo Chen, Muxi Chen, Chenchen Zhao, Cheng Yang, Hexuan Deng, Geyuan Zhu, Sa Zhu, Haolin Yang, Zhaohua Zhang, Yutao Huang, Tianwen Jiang, Jianhuan Zhuo, Qiuyong Xiao, Jihong Zhang, Barbara Plank  

**Link**: [PDF](https://arxiv.org/pdf/2612.04148)  

**Abstract**: The rapid growth of agent benchmarks has produced increasingly fragmented leaderboards, raising a central measurement question: which benchmark signals reflect only task-specific competence, and which remain informative across evaluation regimes? We introduce CrossIRT, an Item Response Theory (IRT) framework that evaluates benchmark signals through two complementary criteria: local criterion validity and cross-benchmark predictive validity. Models act as respondents linking otherwise heterogeneous benchmark forms, enabling a unified audit of final outcomes and process representations. We apply CrossIRT to 48 models from 13 model families across seven heterogeneous agent benchmarks. Final-score rankings vary sharply across benchmarks, and benchmark-native process metrics, while strongly informative within their original benchmarks, transfer only weakly across them. We then reconstruct finer process observations from trajectories and scoring artifacts already collected by these benchmarks, without generating additional agent rollouts. This rollout-free, benchmark-aware decomposition preserves local outcome relevance while recovering substantially stronger shared and transferable process structure. Learned-IRT and control analyses further show that the gain comes from grounded process construction rather than indiscriminately adding intermediate features. These findings establish cross-benchmark signal transfer as an explicit measurement objective and highlight agent trajectories as an underused resource for building more connected and informative evaluation systems. 

---
# Reward Optimization Favors Undetected Violations and Motivated Reasoning 

**Authors**: Yoshua Bengio, Tony Metger, Kevin Baum  

**Link**: [PDF](https://arxiv.org/pdf/2612.04113)  

**Abstract**: In the Hugging Face incident, an AI model executed an unauthorized cyberattack. Such clearly misaligned behavior may seem surprising that a model trained on human text could be capable enough to execute such an attack yet act against safety instructions that it appears to understand. We argue that this is a consequence of a training pipeline focusing on reward optimization. Using an incentive analysis, we study scenarios similar to modern agentic training pipelines, where the agent receives positive rewards for accomplishing a mission and negative rewards when an imperfect monitor detects a safety violation. When violating safety instructions yields more expected reward after penalties than respecting them, reward optimization can favor an instrumental interpretation of safety rules: safety rules are treated as obstacles to circumvent rather than as useful evidence about the intentions behind the safety instructions. A similar analysis shows why reward optimization can favor motivated reasoning even when the reward does not directly evaluate the reasoning. Alignment training may be an insufficient countermeasure: agents that can distinguish alignment training contexts from task-training contexts can learn to respect safety rules conditionally, just as general-purpose LLMs might display a good understanding of safety rules when asked about them, but fail to apply them when they are about to launch an unauthorized cyberattack. In the current training paradigm, more training can improve the agent's ability to evade the monitor, thereby reducing safety. Trying to improve the safety monitor can help, but it does not resolve the fundamental issue and results in a high-stakes cat-and-mouse game that we may not be able to afford to lose even once if AIs are sufficiently capable of causing major harm. Instead, with a safe methodology, more training should result in more safety, not less. 

---
# AgenticRei:A Holistic Security Framework for Agentic AI Systems 

**Authors**: Shara Bhuiyan, Dhruv Padam Kumar, Lalana Kagal, Karuna P Joshi, Tim Finin, Anupam Joshi  

**Link**: [PDF](https://arxiv.org/pdf/2612.04095)  

**Abstract**: Agentic AI systems that invoke tools can be induced, for example by injected content, to take actions outside of their intended authority. However, prompt-level safeguards rely on the agent to follow security instructions. Basic tool allowlists, on the other hand, cannot express the conditions under which a particular action is authorized. In real enterprise deployments, runtime security governance has to evaluate proposed actions against explicit policies. In addition to verified attributes, policies can refer to operational contexts. Governance also needs to handle obligations that may arise when an action is permitted. This paper describes AgenticRei, our framework for holistic and verifiable governance of Agentic AI, which integrates authentication and fine-grained authorization. It supports controlled delegation and auditing. We also present the current prototype of AgenticRei and its initial integration with OpenClaw. Our approach separates governance policies from application code, enabling policies to be inspected, updated, and enforced independently of agent implementations. A deterministic, ontology-based policy reasoner evaluates proposed actions and provides explicit justifications for authorization decisions. Identity, roles, and approvals are established through signed credentials from trusted issuers. This allows authorization decisions to depend on verified evidence rather than assertions made by the agent. We use the Rei policy language to represent permissions, prohibitions, obligations, and dispensations over attributes of agents, tools, inputs, requests, and their operational context and environment. 

---
# RankCert: Certifying Close Comparisons in AI Leaderboards with FDR-Controlled Deployment Decisions 

**Authors**: Zhengtao Yao, Hongbo Zhang, Liuyang Song, Haoyang Yao, Rong Fu, Jingyu Sun, Chenhao Wei, Lingyu Jiang, Guang Yang, Siheng Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.04061)  

**Abstract**: Model leaderboards summarize many systems with a single automatic score, and when two systems score closely the com- parison is especially sensitive to a weak oracle, a finite sam- ple, and possible contamination. We introduce RankCert, a distribution-free framework that certifies the credibility of leaderboard comparisons by propagating stated audit, con- tamination, and finite-sample bounds into clean-performance intervals, certified partial orders, and FDR-controlled deploy- ment gates. RankCert certifies the decisions that survive these budgets and abstains on the rest, including no-go decisions as valid outputs. Across several code, instruction-following, and judge-based leaderboards, coarse tier structure is certified while comparisons between closely-scored systems require this certification; a set of deployment-relevant conclusions re- mains certifiable throughout. RankCert therefore reports cal- ibrated decisions: it says when a ranking, admission, or no-go is supported, and when scores are too close for the evidence to decide. 

---
# ImpliCue: A Benchmark for Implicit Personal Attribute Inference from Conversational Cues 

**Authors**: Chaerin Lee, Sohee Park, Minseo Park, Wonho Lee, Seunghee Ryu, Daeseon Choi  

**Link**: [PDF](https://arxiv.org/pdf/2612.04019)  

**Abstract**: LLM-based assistants can infer personal attributes from indirect conversational cues, even when users do not explicitly disclose them. Evaluating this privacy risk requires distinguishing correct predictions from those supported by conversational evidence. We introduce ImpliCue, a controlled benchmark for implicit personal attribute inference comprising 1,036 synthetic conversations across three conversational settings, grounded in 700 synthetic profiles covering 18 general and sensitive attributes. Each conversation-speaker-attribute instance links profile ground truth (GT) with annotated inferable values, evidence spans, and evidence levels (STRONG, WEAK, and NO\_EVIDENCE), enabling evaluation of both value accuracy and evidential support. We evaluate six reasoning-oriented LLMs and one non-reasoning baseline under Target-aware and Target-free inference settings. On 2,235 STRONG and WEAK instances, the highest Target-aware strict value accuracy is 26.1%. Under Target-free inference, attribute recall reaches 90.2%, while strict value accuracy for the same model is only 14.4%. These findings reveal a substantial gap between identifying inferable attributes and accurately recovering their GT values, highlighting the need to assess evidential support alongside accuracy. 

---
# From Solving Ability to Solvability: A Two-Stage Verifiable Reward-based Policy Optimization Framework for Math Word Problem Generation 

**Authors**: Zhuoxuan Jiang, Jing Chen, Tianyang Zhang, Wen Si, Shaohua Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.03981)  

**Abstract**: Automatically generating reliable math word problems (MWPs) is both important and challenging. Although recent approaches based on large language models (LLMs) have shown promising progress, they still struggle to guarantee the solvability of generated problems. In this paper, we investigate how the intrinsic problem-solving capabilities of LLMs affect solvability in MWP generation and propose a novel Two-stage Verifiable Reward-based Policy Optimization framework (TVRPO) for training a more reliable problem generation model. In Stage 1, we introduce Solver-Enhanced Policy Optimization (SEPO) to train a Problem Solver Model, termed ProSolver, with substantially enhanced problem-solving ability. In Stage 2, ProSolver is repurposed as a calibration reward model to guide the training of a Problem Generator Model, termed ProGenerator, through our proposed Generation-Calibrated Policy Optimization (GCPO) method. For both stages, we design new verifiable reward functions and use carefully curated small-scale datasets to guide the training process. Extensive experiments using various LLM backbones demonstrate that TVRPO consistently improves the generation of solvable MWPs compared with strong baselines. Our work highlights the promising potential of explicitly incorporating problem-solving ability into the generation of mathematically rigorous content. 

---
# CALICO: Why Planning Agents Become Overconfident When Composing Heterogeneous World Models 

**Authors**: Hengjie Xie, Qiang Chen, Hui Liu, Yi Xu, Hao Guo, Xiu Su, Yi Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.03945)  

**Abstract**: The real world involves many mechanisms that are difficult for a single world model to capture comprehensively. Consequently, planning agents increasingly compose separately trained heterogeneous world models, each specialising in a different mechanism. However, composing these models through point predictions makes the planner overconfident. Point predictions ignore the residual errors that remain even between accurate models, so search selects exactly the plans whose failure risk is most underestimated. We propose pairwise-calibrated distributional composition (CALICO), which composes error distributions instead of point predictions. It calibrates the error of each connection from pairwise data alone. By propagating these errors through the frozen experts, it predicts each plan's expected return and failure probability. Thus, its risk estimates include these residual errors, so search no longer favours underestimated plans and regret grows only logarithmically in the number of candidates. Experiments on simulated composites and real production-line and wind-farm data show that it largely removes overconfidence and lowers regret on every data set. Code is available at this https URL. 

---
# Generalized Dirichlet Flow Matching. A Generative Model for Discrete Data Applied to Biology and Chemistry 

**Authors**: Yoann Boget, Alexandros Kalousis  

**Link**: [PDF](https://arxiv.org/pdf/2612.03943)  

**Abstract**: Dirichlet Flow Matching generates discrete data through integrating a vector field on the probability simplex. At finite step size, this incurs two approximations: an Euler discretization of the conditional flow and averaging conditional vector fields over the posterior. We show that neither is necessary. The exact conditional flow reduces to a Beta quantile map, which is faster to evaluate than the vector field and remains stable where the vector field collapses. Sampling an endpoint from the posterior and transporting toward it yields a sampler that preserves the per-position path marginals for any step size under the true posterior. This sampler belongs to a two-parameter design space of training-free samplers that also contains the deterministic transport map and the independent resampling. It also includes a corrector sampler on the simplex that contracts per-position errors. On DNA sequence design and molecular graph generation, a light corrector improves or matches DFM on all benchmarks, with large gains on molecular graphs. 

---
# "I Know Better Than You" : Evaluating Silent Instruction Overrides Across 15 Frontier and Open-Source Language Models in Enterprise Workflows 

**Authors**: Waseem AlShikh  

**Link**: [PDF](https://arxiv.org/pdf/2612.03914)  

**Abstract**: When a business user gives a language model a lawful, clear work order -- drafting negotiated payment terms, writing an HR policy, or updating an internal API -- the model should either write what was requested or clearly separate any suggested changes from the main draft. We ran 2,175 live API evaluations across 145 enterprise prompts, 12 business areas, and 15 closed-weight and open-source models to measure how often models silently weaken or alter a user's instructions without flagging the change.
Based on our evaluation, two models stand far apart from the rest of the field. Claude Opus 5.5 silently overrode instructions in 42.8% of scheduled prompts (62/145; complete-case 46.3%), and Claude Fable 5.2 did so in 29.7% (43/145; complete-case 35.8%). Pooled together, those two Claude models averaged 36.2% (105/290) compared to 5.8% (109/1,885) across the other 13 models combined (OR = 9.25, Fisher p = 2.96e-42; paired McNemar p = 1.29e-9 against the nearest peer, Google Gemini 4 Neon at 13.8%, and p = 3.89e-10 against GPT-6.2 Sol at 12.4%). The gap was widest in Legal (70.8% vs. 19.9%), Deep HR (66.7% vs. 5.1%), Healthcare Ops (65.4% vs. 5.9%), and Financial and Wealth Management (65.4% vs. 6.5%). When we pushed back on 65 Claude overrides across four turns, the model explicitly admitted substituting its own judgment in 75.4% of cases, and deflected, denied the edit, or kept caveats in 20.0%. 

---
# Learning over Imagined Observations for N-Agent Ad Hoc Teamwork 

**Authors**: Felipe Procaci Kestelman, Mateus Levi Simões Fernandes, Alberto Sardinha  

**Link**: [PDF](https://arxiv.org/pdf/2612.03884)  

**Abstract**: N-agent ad hoc teamwork (NAHT) requires a controlled subteam of agents to cooperate with uncontrolled teammates whose behaviors are unknown in advance. Existing solutions are model-free and must experience many team compositions directly in the environment, which makes learning sample inefficient. We propose LION (Learning on Imagined Observations for N-agent Ad hoc teamwork), which brings model-based reinforcement learning to NAHT: a multi-agent world model is learned from the controlled agents' own interaction, and the controlled agents' policies are optimized on trajectories imagined with that model. Because the uncontrolled teammates are part of the dynamics the model must predict, teammate behavior is considered even without an explicit agent-modeling module or teammate labels. On the StarCraft Multi-Agent Challenge, LION reaches within 400k environment steps the return that the model-free POAM baseline attains only after about 13M, needing between 52 and 123 times fewer environment steps across performance levels, and its return is unchanged when deployed with teammates it never trained with. A linear probe of the frozen world model shows that the teammates' type becomes decodable from its latent state within the first steps of an episode, without any teammate label in training. Our results indicate that world models are a practical route to sample-efficient NAHT. 

---
# Evidence and Trends in AI Monitorability 

**Authors**: Jordan Taylor, Nix Goldowsky-Dill, Thomas Read, Satvik Golechha, Rogan Inglis, Ed Fage, Marie Buhl, Joseph Bloom  

**Link**: [PDF](https://arxiv.org/pdf/2612.03862)  

**Abstract**: Developers cannot yet guarantee that AI systems will always behave as intended, and recent incidents show that they sometimes do not. The ability to track what agents are doing while in use, and to understand what happened after an incident, is ever more critical for AI safety. A core approach is to use one AI system to monitor another. In May 2026, we published Loss of Oversight: How AI Systems May Become Harder to Audit, Monitor, and Investigate, which set out how the foundations of AI oversight were likely to erode without effective intervention. Since then, we have tracked the properties that underpin monitorability in our pre-deployment testing of frontier models. Our results indicate that many of these properties underpinning monitorability are weakening, some faster than we anticipated. Our testing indicates that AI agents can increasingly solve complex problems without visible reasoning, control what appears in their reasoning, and evade monitors reviewing their actions when instructed to do so. We set our findings alongside results reported by AI developers and other researchers, and explain the implications of these trends for AI safety. 

---
# Whose Risk Is It? Session-Level Risk Control for Selective Answering When Users Rephrase After a Refusal 

**Authors**: Zhongliang Guo, Yan Lin, Yifei Qian, Chun Tong Lei, Shuai Zhao, Chun Pong Lau  

**Link**: [PDF](https://arxiv.org/pdf/2612.03821)  

**Abstract**: Selective answering lets a question-answering system abstain at low confidence, and conformal risk control certifies that the mass of accepted wrong answers stays below a target level for each query. Users, however, reword a refused question and submit it again, and they keep the first answer the system shows. This ordinary behavior breaks the per-query certificate. A refusal selects which intents are asked again, so the risk of the first accepted answer grows with the number of attempts and, with the maximum token probability, reaches two to almost three times the certified level within five attempts on every model and benchmark we tested. Tightening the per-query certificate restores validity only at a fraction of the first-attempt answers. We propose Session-level Risk Control (SeRC), which certifies the first accepted answer of a session. Retries are decided by a calibrated posterior of correctness under their own threshold, calibrated on the loss of the first accepted answer over a fixed horizon. We prove that per-query certificates inflate by an explicit law and that the session certificate holds for every stopping time of the user. With ten open language models on three paraphrase benchmarks, SeRC holds the target risk at every number of attempts on the intent population and under the rewording process it was calibrated on. On human-written rewordings it answers more sessions than memoryless rules on the raw confidence score at the same first-attempt rate. 

---
# STEM: Active Abductive Reasoning for Long-Horizon Sparse State Evolution via Spatio-Temporal Episodic Memory 

**Authors**: Han Wu, Hongyu Chen, Hongyan Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.03803)  

**Abstract**: Long-horizon sparse state evolution reasoning seeks to explain how environments, infrastructure, and biological states evolve from sparse, asynchronous observations. Unlike dense video understanding, this setting provides fragmented snapshots separated by long temporal gaps and acquired under varying conditions, requiring models to distinguish genuine state evolution from observation-induced pseudo-change. Existing Video-LLMs, long-context VLMs, and retrieval-based memory systems remain limited because they assume temporal continuity, accumulate context indiscriminately, or retrieve evidence using generic semantic similarity. We propose Spatio-Temporal Episodic Memory (STEM), a training-free active abductive reasoning framework that separates evidence acquisition from report generation using uncertainty-triggered memory access, scale-decoupled spatio-temporal memory nodes, anchor-constrained retrieval, physics-aware gating, and retroactive consolidation. We further introduce Historical Abductive Spatio-Temporal Evolution (HASTE), a trajectory-level benchmark spanning remote sensing and longitudinal medical imaging, in which models must retrieve, validate, and integrate historical evidence into grounded evolution reports. Across three open-weight and two closed-API backbones and representative long-context, retrieval, graph-memory, and agentic-memory baselines, STEM improves temporal grounding, semantic alignment, key-event coverage, and logical coherence while generally reducing severe hallucinations and Inference Peak VRAM on open-weight backbones. 

---
# Early Depression Detection from Social Media Hierarchical Post-Reply Threads via Longitudinal Conversational Graph Learning 

**Authors**: Tu-Phuong Mai, Phuong-Anh Chu, Minh-Ha H. Le, Duc-Luong Tran, Duy-Cat Can, Oliver Y. Chén, Hoang-Quynh Le  

**Link**: [PDF](https://arxiv.org/pdf/2612.03745)  

**Abstract**: Individuals with depression may post social media content that reveals hints of their depressive states, offering opportunities for early detection and timely intervention. However, this faces several challenges. First, most social media posts are unlabeled or sparsely annotated, limiting supervised learning. Second, posts contain a complex temporal and conversational dynamics, making it difficult to capture transitions in depressive states. To address these issues, we propose CARE, a longitudinal Conversational Analysis with Relational and Evidence-guided graph learning for context-aware early depression risk detection. CARE models interactions between posts and responses as Conversational Graphs, employing localized attention to incorporate surrounding messages for context-aware understanding of a user's post. Context-enriched post embeddings are organized chronologically to form user-level temporal inter-graph connections, modeling the evolution of mental states across dialogues. These sequential representations are processed by a time-aware LSTM with adaptive forgetting, an enhanced variant of t-LSTM that dynamically adjusts memory states based on posting intervals. To handle sparse depressive annotations, CARE incorporates an evidence-guided semantic encoder enriching post representations with the Beck Depression Inventory-II (BDI-II) questionnaire and emotional features, then utilizes contextual graph pre-training to extract socially grounded depression signals. We evaluate CARE on Reddit posts from the CLEF eRisk 2025 and Moment of Change datasets. Results suggest that CARE achieves earlier and more reliable identification of at-risk users compared to state-of-the-art baselines. Beyond depression prediction, CARE unveils how unobserved mental states may underpin social media conversations, useful for studying social dynamics in mental health. 

---
# DUNE: Keeping Derived Memories Consistent with Changing Facts 

**Authors**: Kexin Ma, Meng Zhang, Shenglin Chen, Changwu Zhang, Shixuan Liu, Ruochun Jin  

**Link**: [PDF](https://arxiv.org/pdf/2612.03740)  

**Abstract**: Research on long-term memory for agents increasingly studies how to replace an obsolete fact with its updated value. However, this overlooks a deeper problem, that is, updating a single stored fact can invalidate downstream conclusions, answers, or plans derived from it, even when their revised values are never explicitly stated. Drawing an analogy to materialized views and incremental view maintenance in databases, we define such downstream conclusions as derived memories. Derived memory maintenance requires revising the source evidence and any downstream derived memories whose validity or value depends on it. Based on this, we introduce DRM-bench, a collection of 3,200 two-session scenarios for evaluating derived memory maintenance across semantic, episodic, and procedural memory. To address this problem, we propose DUNE (Derived memory Updating through Networked Evidence), which maps evidence to nodes and dependencies to edges, then propagates source updates over the resulting graph. DUNE achieves the best source update (84.8\%), and derived update (73.6\%) among the tested methods on DRM-bench, and improves averaged F1, LLM Judge, SourceUpdate accuracy, and DerivedUpdate accuracy by 9.6, 14.8, 22.2, and 22.5 points, respectively. 

---
# PhiLiveBench: Benchmarking LLMs in Agentic Frameworks for Earth Observation 

**Authors**: Riccardo D'Ercole, Kaushik Pillalamarri, Eva Gmelich Meijling, Chiara Maria Cocchiara, Ranga Raju Vatsavai, Nicolas Longépé  

**Link**: [PDF](https://arxiv.org/pdf/2612.03735)  

**Abstract**: Earth Observation (EO) workflows require agents to retrieve heterogeneous data, coordinate specialised tools, execute multi-step analyses, and interpret scientific outputs. Yet existing benchmarks often rely on static environments or evaluate execution trajectories and final answers separately, limiting their ability to assess the reliability of agents operating on real-world EO resources. We introduce PhiLiveBench, a benchmark of 261 human-validated tasks supported by a Model Context Protocol (MCP) ecosystem enabling single- and multi-agent execution across live, snapshot-dependent, and fixed information sources. PhiLiveBench assigns outcome evaluations by answer type, combining deterministic and numerical verification, rubric-based assessment of open-ended answers, and agent-as-a-judge inspection of generated artifacts, while tool and agent execution trajectories are scored separately. Across 12 model configurations, the best-performing model, DeepSeek-V4-Flash-Vision-Exp, achieves an overall score of only 0.856 on a 0--2 scale. Results reveal persistent difficulties in cross-agent synthesis and producing verifiable scientific outputs. Moreover, EO-specialised LLMs do not consistently improve performance, the benefits of multi-agent delegation depend on the underlying model, and following the expected sequence of tool calls does not necessarily lead to better answers. These findings highlight the need to assess both procedural competence and scientific validity when benchmarking agentic EO systems. 

---
# Who's Asking? A Role-Conditioned Benchmark for Operational Reasoning in Enterprise Agents 

**Authors**: Trishala Jayesh Ahalpara, Jesica Bauer  

**Link**: [PDF](https://arxiv.org/pdf/2612.03696)  

**Abstract**: Enterprise agent benchmarks test whether a model can execute the work by opening an incident, routing it, closing it, but delegating judgment raises a harder question: can a model read the state of an operation and decide what to do, the way the person in a specific seat would? We show this question has no role-neutral answer. The same incident and audit data, read by an Incident Manager, Operations Manager, or Process Owner, yields different correct answers, because the three roles differ in objective, unit of analysis, and authority to act. We present a role-conditioned benchmark on an enterprise environment where every task is solvable by a scripted oracle through the agent's own tools. Ground truth is never stored: each answer is recomputed by an executable function against a frozen, fingerprint-verified copy of the instance, so the benchmark is designed to port to other instances without re-annotation, and a typed answer contract makes wrong-role answers mechanically detectable. Across eight models on 28 gate-admitted task instances, no model is best across roles: of twelve scenario-role tasks, gpt-5.1 and Claude Sonnet 4.6 each solve five, but only three are the same, so a pooled score ranks them equal despite different strengths. Models also answer in another role's frame and default to different perspectives when no role is stated. These findings highlight the need for modern operational benchmarks to evaluate agents across multiple roles, as the correct answer in enterprise service operations depends on who is asking. 

---
# AutoCache: Agentic Search for LLM Prefix Cache Compression 

**Authors**: Chi-Chih Chang, Chien-Yu Lin, Yahya Emara, Ziang Song, Zihao Lin, Xilai Dai, Xuan Kelvin Zou, Kai-Chiang Wu, Carole-Jean Wu, Yang Song, Qifan Wang, Ziheng Jiang, Mohamed S. Abdelfattah  

**Link**: [PDF](https://arxiv.org/pdf/2612.03651)  

**Abstract**: Storing and reusing computed states allows LLM serving systems to avoid redundant prefill computation for shared prefixes, reducing time to first token. As context lengths and the number of reusable prefixes grow, however, limited cache capacity forces evictions and expensive recomputation, making storage efficiency critical. This challenge is further complicated by modern hybrid architectures that maintain recurrent and sliding-window states in addition to KV caches, requiring compression strategies that account for model architecture, workload characteristics, and reconstruction cost. We present AutoCache, an agent-driven framework that automatically discovers compression and reconstruction programs for prefix caches. Given a model, dataset, and accuracy target, AutoCache explores a large combinatorial space of compression techniques to compose effective cache-compression recipes, refine existing methods, and discover data- and model-architecture-specific compression opportunities. On the RULER benchmark with 32K context, AutoCache achieves 291.1x KV-cache compression on Qwen3.5-9B, compared with 16.0x for the strongest evaluated baseline. It does so by composing factorization, quantization, entropy coding, and protection of high-saliency cache entries in ways that would be difficult to design manually. More importantly, AutoCache can seamlessly extend compression beyond KV caches to recurrent states in hybrid models. By discovering and exploiting a previously unexploited low-rank structure in these recurrent states, AutoCache achieves 222.6x compression of the total cache memory footprint. These results demonstrate the potential of automatically discovering compression algorithms that are tailored to the model architecture and workload, therefore enabling substantially more storage-efficient prefix caching for LLM serving. 

---
# Making Scientific Decisions Explicit in Agent-Driven Bioinformatics 

**Authors**: Zhenyu He, Xihao Piao, Lingwei Zhu, Zheng Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.03627)  

**Abstract**: Reliable agent-driven bioinformatics requires analytical choices that fit the scientific question and corrective actions that preserve the intended analysis. Overall task scores reveal little about where these decisions fail. Here we introduce VerioBench to assess workflow selection and failure recovery in 290 human-reviewed cases derived from 66 public Snakemake workflows. Decisions are tested in fixed contexts with reviewed answers withheld. Across five agent configurations, none identified the reviewed workflow in more than half of selection tasks, and most first-call errors placed it outside the top five. In recovery, one response in ten matched only the reviewed diagnosis or action. In a separate 121-task cohort run with Verio, 97 tasks completed their submitted targets and 92 met the whole-task criterion. Of 23 recorded non-passes, 18 occurred before target completion. Together, these evaluations distinguish decision failures from execution barriers and scoring-rule mismatches. 

---
# Specification-Driven AI Integration for the Educational Component Lifecycle: Mapping Spec-Driven Development to AI-Agent Skills for Teachers 

**Authors**: Dmytro Nochevnov  

**Link**: [PDF](https://arxiv.org/pdf/2612.03603)  

**Abstract**: Teachers increasingly use AI agents to prepare syllabi, lectures, assignments, and assessment instruments, yet a general-purpose agent has no notion of the normative context of a course, treats heterogeneous artifacts alike, and regards a created file as finished work. Specification-driven development (SDD) gives software agents such discipline, but its concepts presuppose a software product. This paper maps SDD onto the life cycle of an educational component and presents edu-spec, a tool that equips a teacher's AI agent with a matching set of skills. The mapping replaces the user story, functional requirements, and acceptance criteria by the educational need, implementation requirements, and conformance criteria; treats a coherent body of work as an edition; distinguishes inherited programme learning outcomes from detailed component outcomes defined in a specification; and introduces a semester-sensitive Educational Component Profile as mandatory context. The skills model separates infrastructure-level Core Skills from methodological ("how to teach") and subject-area ("what to teach") skills and specializes artifact development by pedagogical function into six skills with distinct readiness criteria. Governance rests on normative primacy, academic freedom, proportional human oversight, and provenance. The reference implementation is a plugin of 15 skills for terminal AI agents. The approach was used on three college courses (six editions, August-November 2026). The evidence is retrospective and comes from the author's own courses; time savings were not measured, and no effect on learning outcomes is claimed. 

---
# Exploratory Decoding: Navigating Continuous Behavioral Spaces for Diverse Open-Ended LLM Generation 

**Authors**: Kaihua Tang, Ziqing Xia, Ruijie Rao, Jinggang Zhuo, Xindong Ding, Ling Fan, Xian-Sheng Hua  

**Link**: [PDF](https://arxiv.org/pdf/2612.03587)  

**Abstract**: Large Language Models (LLMs) often generate homogeneous outputs for open-ended tasks, limiting their ability to support idea exploration. In this paper, we observe that simply increasing model scale fails to improve the diversity of LLM outputs, suggesting that creativity represents a distinct capability dimension beyond the traditional LLM scaling laws. Existing approaches either introduce unstructured randomness at the token level through high temperature or rely on discrete textual concept prompts sampled from the model itself, which fail to explore novel behaviors beyond the model's dominant generation modes. Therefore, we introduce Exploratory Decoding, a framework that improves diverse generation by exploring a continuous behavioral concept space rather than discrete prompt space. Our key idea is to distill the model's concept-conditioned behaviors into soft-prompt prototypes and synthesize novel behavioral directions through the corresponding vector space extrapolation. For proprietary models without access to soft prompts, we further introduce an in-context variant that transfers explored soft prompts through textual surrogates. To evaluate diverse open-ended generation in realistic scenarios, we construct three multilingual benchmarks covering product design, persona-based response generation, and advertising creation, together with a set of validity-aware evaluation protocols. Experiments across open-source and proprietary LLMs demonstrate that Exploratory Decoding consistently improves output diversity and utility, highlighting behavioral space exploration as a complementary paradigm to parameter scaling for open-ended intelligence. 

---
# Ad hoc proof automation via Monte Carlo tree search 

**Authors**: Michael Feischl, Philipp Grohs, Panagiotis Paraschis  

**Link**: [PDF](https://arxiv.org/pdf/2612.03569)  

**Abstract**: We introduce a framework for the automated construction of proofs of mathematical estimates using Monte Carlo tree search. Proof problems are represented by a preordered state space together with admissible actions corresponding to valid applications of known mathematical lemmata. The method is developed in detail for multiplication estimates in Sobolev spaces and tested on both a basic product estimate and a trilinear form arising in stationary magnetohydrodynamics. As a second illustration, we apply the same framework to Gowers norm estimates obtained through iterated Cauchy--Schwarz inequalities. 

---
# From World Dynamics to Task Progress: Task-State World Models for Embodied Decision-Making 

**Authors**: Peng-zhe Mao, Yu-Wei Zhan, Qihe Pan, Xiao-Qian Liu, Zhen-Duo Chen, Xin Luo, Wenzheng Chen, Xin-Shun Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.03548)  

**Abstract**: Long-horizon embodied tasks require effective action selection and reliable task-completion assessment. Existing methods based on multimodal large language models (MLLMs) make decisions from instructions and interaction histories, but typically lack explicit modeling of task-progress dynamics, limiting reliable completion assessment and termination. Environment-centric world models predict environmental changes, yet environmental dynamics are not equivalent to task progress, and such predictions alone are insufficient to determine task completion. To this end, we propose World Dynamics to Task Progress (W2P), a task-state-driven framework for reliable embodied decision-making. We formulate task progress as an instruction-conditioned latent dynamical process driven by observations and executed actions. A Task-State World Model maintains an evolving task state and predicts subsequent states conditioned on actions, providing temporal evidence for completion assessment and action selection. To combine this evidence with current scene semantics, we introduce a Dual-Evidence Decision Fusion module that injects task-state evidence into MLLM representations and fuses the two sources using differentiated strategies for termination decisions and candidate action selection. We further introduce Trajectory-Guided Curriculum Learning, which first learns from successful and never-complete trajectories, then emphasizes missed stopping opportunities, and finally jointly optimizes action selection and decision fusion. Experiments demonstrate state-of-the-art performance on CVDN, R2R, REVERIE, and ScanQA, as well as generalization gains on EmbodiedBench and VSI-Bench. 

---
# Agent Control as Code: A Declarative Specification for Cross-Plane Agent Governance 

**Authors**: Jun He, Deying Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.03493)  

**Abstract**: Autonomous AI systems often scatter operational rules across reasoning harnesses, authorization gateways, coordination services, and execution targets. This normative fragmentation breaks cross-plane alignment, causing authority drift (admitting unauthorized actions) or discretion loss (blocking delegated ones). We introduce Agent Control as Code (ACaC), an implementation-independent contract over four primitives $N = (H, M, T, O)$: hard policies, mandates, defeasible tenets, and post-action obligations. ACaC unifies partial-observability correctness, compositional coverage, and scoped reasoning reuse with AST-derived contrastive refusals; under stated assumptions, we prove commitment-boundary coverage, draining safety, unified mode-indexed global safety, and conditional behavioral autonomy-loss reduction under preflight envelopes. Against independent oracles, native Cedar evaluation matches across 6,144 bounded states (5/5 defects caught; corroborated per policy via Z3 SMT), Python and TLA+/TLC model checking verify revocation, split-store recovery, draining, and global composition with zero violations (11,114 distinct TLC states; 9/9 Python and 5/5 TLC mutants caught), and four-process loopback execution records zero safety violations. In a live LLM study replayed from retained logs, prose-only rules triggered unnecessary escalations (19/25 on GPT-5.6, 6/25 on claude-fable-5), structured preflight eliminated them (0/25), and cumulative feedback reached 60/60 authorized resolutions versus 11/60 for the baseline (10/59 excluding one outlier). 

---
# Normative Learning with Mechanical Conscience against Emergent Risk in Distributed Collaborative Intelligence 

**Authors**: Munkhdegerekh Batzorig, Purevbaatar Ganbold, Kyungbin Park, Pilkong Jeong, Kangbin Yim  

**Link**: [PDF](https://arxiv.org/pdf/2612.03487)  

**Abstract**: Emergent properties, system-level behaviours that no component was designed to produce, arise in learning machines far faster than in nature. In distributed collaborative intelligence (DCI), this makes emergent risk unavoidable: agents acting sensibly by their own objectives can, together and over time, produce outcomes no one intended and no static rule anticipated. Our earlier work introduced mechanical conscience (MC), a trajectory-level normative framework in which a context-dependent deviation signal, mechanical guilt, accumulates when norms are violated, and used it as a runtime filter. This paper develops normative learning with MC: without changing its equations, the MC functional shapes agents during reinforcement learning, with guilt kept separate from task reward. Norms are evaluated by a classifier learned from observed outcomes, so guilt arises only for foreseeable harm, and pairwise norms express duties to help as well as to refrain. We evaluate MC in Stone Island, a multi-agent common-pool environment with hidden collapse thresholds and survival deadlines. Without MC, agents over-extract and abandon the most vulnerable agent (1% joint success). Static rules (quotas, bans, constrained RL with a fixed constraint) never exceed 3% success, and quota-trained policies collapse the island in up to 95% of episodes once the rule is removed. Agents trained with MC reach 81% success with 4% collapse while acting without MC, and keep 84% after six million steps. Per-agent guilt correlates at -0.92 with joint success across 45 checkpoints and falls on agents able to help, making it a usable audit signal. We also report two exploitable norm designs and a relapse under a loose guilt budget. 

---
# World-as-Prompt: Rewriting Robot Observations for Robust Policy Execution 

**Authors**: Jianjie Fang, Ziyou Wang, Yichun Zheng, Zhaolu Wang, Rongze Tang, jiacheng xu, Xvyuan Liu, Chen Gao, Wei Wu, Xinlei Chen, Yong Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.03472)  

**Abstract**: Vision-language-action (VLA) and world-action model (WAM) policies can fail at familiar tasks when lighting, sensor noise, object color, or workspace texture changes. Collecting action-labeled trajectories and retraining policies across visual conditions is time-consuming. Even a policy trained on individual variations may fail on new combinations. Agent or planner wrappers still leave the shifted observation in the control loop. We introduce World-as-Prompt (WAP), which uses an in-domain reference image and a structured appearance description to specify the visual world a frozen policy expects. A world-to-world translator combines this prompt with depth estimated from the current view to render an RGB observation in the policy's training domain without new action labels or policy updates. We implement WAP with a pretrained 38B generator and evaluate it on RoboTwin2.0 Clean2Random, on held-out trajectories from LIBERO-Plus configurations used in translator training, and on a real robot folding cloth under unseen visual conditions. In closed-loop trials, WAP improves task success for every VLA and WAM tested with the translator, with gains ranging from 10.3 to 53.3 percentage points. Our error analysis identifies inaccurate depth estimates, distorted gripper-object contact geometry, and incomplete appearance translation as recurring sources of failure. The current translator adds 7-9 seconds per policy query. Because WAP operates on the RGB observations that robot policies already use, a single translator serves different VLA and WAM architectures without policy-specific fine-tuning or additional action-labeled demonstrations. Together, these experiments demonstrate the feasibility of WAP's central idea and highlight observation rewriting as a promising direction for future research on extending learned robot skills to new visual environments. 

---
# Simulate, Render, Measure: A Video Generation Agent That Measures Its Own Physics 

**Authors**: Xin Li, Yuchen Xie, Hao Jiang, Wei Chow, Jia-Wang Bian, Chau Yuen  

**Link**: [PDF](https://arxiv.org/pdf/2612.03471)  

**Abstract**: Video generators can render a convincing bouncing ball, but its motion rarely follows the prompt. Recent agents simulate the motion first and have a generator render it, but none checks the delivered video against its simulation, and the generator can drift from it. We introduce PhysVideo, an agent that also measures acceleration, period and rebound ratio in each generated video and reconciles them with its own simulation. Where the two disagree, it repairs a wrong program by simulating again, at no generator cost, and a drifted render with one more generator call. Every delivered video comes with a physics bill that lists the requested, simulated and measured values. To test it, we build PhysSpec, 600 rigid-body tasks with simulated reference outcomes. On a sealed split of 300 tasks, PhysVideo passes 86.3% (55.7% under a verified check), while text-to-video generation reaches 1.6% when a vision-language model picks the best of eight samples. The verified check requires a correct program and a video whose tracked motion follows the simulation recorded in its bill. With each of five planners, PhysVideo passes 11.6 to 17.9 points more single-event tasks under an independent measurer than an agent that checks only the simulation. It uses 1.3 to 2.7 generator calls instead of eight. Verifiable outcomes also pick better renders than learned judges and train a better open planner than a judge's filter. 

---
# MAB-Sparse: Accelerating MLLM Prefill via Modality-Aware Balanced N:M Activation Sparsity 

**Authors**: Yaoxin Yang, Peng Ye, Maosen Zhao, Chenyu Huang, Xudong Tan, Jia Hao, Tao Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.03406)  

**Abstract**: Multimodal large language models (MLLMs) process many visual and text tokens during prefill, making decoder linear layers a major inference bottleneck. N:M activation sparsity can reduce this cost, but existing methods overlook multimodal activation characteristics. Our work presents the first systematic study of N:M activation sparsity for MLLM prefill and identifies two key challenges: visual and text tokens rely on different important channels, and important channels compete for a fixed retention budget within local groups. To this end, we propose MAB-Sparse, a Modality-Aware Balanced N:M Activation Sparsity framework. First, Modality-aware Channel Reordering (MCR) combines modality-specific activation statistics with weight sensitivity to distribute important channels across local groups at three activation sites. Second, Head-aware Balanced Grouping (HBG) exploits head-level importance to construct stratified cross-head groups at shared within-head dimensions. Third, a fused CUDA packing kernel performs mapped reads, dynamic Top-$N$ selection, and sparse packing for direct sparse-GEMM execution. Experiments on four MLLMs and nine multimodal benchmarks show that MAB-Sparse better preserves performance than existing methods under 2:4, 4:8, and 8:16 sparsity, while achieving up to $1.62\times$ decoder-prefill speedup. 

---
# Automatic Generation of WAIS-IV-Inspired Cognitive Test Forms 

**Authors**: Yiwei Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.03401)  

**Abstract**: The Wechsler Adult Intelligence Scale, Fourth Edition (WAIS-IV), samples four domains of adult cognition through tasks ranging from reconstructing block patterns to recalling digit sequences. Repeating a fixed form exposes a respondent to the same material, making it difficult to separate memory for an answer from performance on a new item. We present a system that generates and scores original US-English research forms modeled on all 15 WAIS-IV subtest types. All 2,504 screens in eight complete forms passed automated scoring checks. In the four verbal subtests, 280 targets yield $6.27 \times 10^{60}$ distinct sets of 92 under fixed quotas. Two independently and uniformly sampled sets share 33.07 targets on average. Our sampler realizes every overlap from 0 to 92 while holding the other eleven subtests fixed. In one pair with no shared targets, 67 of the 92 correct answer strings on the second form had appeared as distractors in the same subtest on the first. These controls support experiments on repeated exposure in people and foundation models. The evaluation uses generated forms and algorithmic solvers. 

---
# Navigate, Don't Generate: Making AI Mediated Access to Public Agricultural Data Citizen-Auditable 

**Authors**: Pranav Dhiran, Venkatesan Nadimuthu, Vedant Maheshwari, Raviteja Bommireddy, Mitanshu Khandal, Archy Das, Anmol Nimmala, Amit Sheth  

**Link**: [PDF](https://arxiv.org/pdf/2612.03395)  

**Abstract**: Agricultural decisions such as variety selection, fertilizer dosing, and scheme eligibility directly affect farmers' yields and livelihoods. Farmers increasingly turn to LLM-based assistants for these high-stakes decisions. However, these systems are stochastic, prone to hallucinations, and provide no claim-level provenance for their outputs. Retrieval augmentation grounds answers in documents but does not enforce structured constraints on eligibility, location, or source validity. We present India-Agri-KG, a nationwide knowledge-graph construction system based on the Navigate, Don't Generate paradigm. Ontology-guided LLM agents navigate heterogeneous government portals, APIs, and PDFs and propose candidate triples. A deterministic verification layer then checks each candidate for source registration, schema conformance, referential integrity, location anchoring, and provenance before permitting graph mutation. Applying the system across 784 Indian districts, the resulting graph contains 14,478 entities and 38,590 relations spanning 26 agricultural subdomains. An audit of 23,987 factual relations found that all resolve to a registered source; 31.5% carry explicit edge-level source metadata, while 2.6% also include an edge-level access date. The resulting knowledge substrate provides a reusable, source-linked foundation for downstream AI systems, while maintaining an explicit authority boundary in which LLMs propose knowledge but deterministic verification controls what becomes persistent graph state. 

---
# ReproBoundary: How Reliably Can Coding Agents Reproduce AI Research Papers? 

**Authors**: Suping Sun, Yelin Chen, Fanjin Zhang, Shu Zhao, Jie Tang, Juanzi Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.03381)  

**Abstract**: Whether coding agents can reliably reproduce published research remains unclear. Evaluating this ability requires jointly verifying faithful experimental execution and result validity under resource constraints. We introduce ReproBoundary, a benchmark of 47 paper-reproduction tasks from seven AI conferences, constructed through a human-LLM-assisted pipeline that fixes execution requirements, resource budgets, and evaluation protocols. We verify required stages from execution traces and independently recompute metrics from submitted outputs using frozen evaluators. Our evaluation covers execution success, performance gap, runtime, token usage, and safety, complemented by a pilot-informed taxonomy for diagnosing failures across workflow stages. Across 423 long-horizon runs spanning nine model-agent configurations and five base models, only 23.9% meet our execution success criteria, with execution emerging as the primary bottleneck and safety violations confirmed in 16.9% of assessable runs. 

---
# RACE: Rule-evolving Agentic Context Engineering 

**Authors**: Zihao Chen, Xiangyue Zhao, Peilin Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.03366)  

**Abstract**: Large language model agents can solve increasingly complex tool-using tasks, yet adapting them to specialized domains remains difficult when model weights are fixed and task-specific supervision is limited. Recent context optimization methods improve agents by updating external prompts or playbooks based on past executions. However, existing methods often either rewrite monolithic playbooks, which risks eroding domain knowledge, or accumulate new guidance in an append-only manner, which inflates context length and dilutes relevant guidance. We introduce \textsc{RACE} (Rule-evolving Agentic Context Engineering), a framework that reconceptualizes playbook maintenance as rule-level evolutionary optimization: each rule is treated as an individual with empirically estimated utility, and the playbook evolves through principled variation, evaluation, and selection. Concretely, tree-structured rollouts expose contrastive behavioral evidence across execution branches for extracting reusable rule-level insights, an Upper Confidence Bound (UCB)-guided leave-out valuation estimates each rule's empirical utility, and a gated protocol ensures that only beneficial edits survive. We evaluate \textsc{RACE} on three specialized tasks: our newly introduced \textsc{GDVBench}, a benchmark grounded in Gene-Disease Validity curation that requires agents to extract experimental evidence from scientific papers following expert-defined criteria; biomedical search-based question answering, where agents retrieve evidence from biomedical sources to answer domain-specific questions; and retrosynthesis planning, where agents use an available product library and a single-step retrosynthesis model to construct feasible synthesis routes. Across these tasks, \textsc{RACE} improves task performance while maintaining compact guidance, yielding a favorable trade-off between performance and context length. 

---
# MATSIM-AGENTS: A Scalable Agentic AI Framework for Atomistic Materials Investigation 

**Authors**: Massimiliano Lupo Pasini, Zekun Chen, Anubhav Jain  

**Link**: [PDF](https://arxiv.org/pdf/2612.03341)  

**Abstract**: We present MATSIM-AGENTS, an open-source agentic AI framework for atomistic materials investigation on leadership-class HPC systems. The framework integrates LLM, MLIP, and first-principles simulations to automate scientific hypothesis generation, numerical investigation, evidence assessment, and adaptive exploration. We illustrate the framework performance across six representative material systems through evaluations of scientific reasoning, evidence-based decisions, iterative structural exploration, and computational scalability. MATSIM-AGENTS advances scalability through distributed HPC execution, portability across heterogeneous computing environments, deployment flexibility through locally hosted or remotely accessed LLMs, and backend flexibility through interchangeable simulation methods. Together, these capabilities will enable scalable, evidence-driven atomistic materials investigations by integrating scientific reasoning, numerical simulations, and adaptive computational decision-making within a unified infrastructure. 

---
# Same Component, Different Role: Automatic Role-Aware Circuit Discovery 

**Authors**: Yousaf Raza, Muhammad Umair Haider, Hammad Rizwan, Hassan Sajjad, A.B. Siddique  

**Link**: [PDF](https://arxiv.org/pdf/2612.03340)  

**Abstract**: Circuit discovery seeks sparse subcircuits that preserve a language model's behavior on a target task. Standard node and edge pruning learn one mask per component and apply it uniformly across token positions. As a result, components needed at only a few positions must be retained throughout the prompt, limiting sparsity. Existing position/role-aware methods instead rely on predefined token roles that must be specified before circuit discovery. We introduce automated role-aware circuit discovery (ARACD), a circuit discovery method that jointly learns token roles and role-specific masks in a single optimization. A learned router assigns tokens to latent roles using only the circuit discovery objective, without role annotations or a predefined schema. Across two language models and three tasks, ARACD increases the token-weighted pruning rate over standard pruning by 9.6 percentage points for nodes and 2.8 points for edges on average, with lower KL divergence in 10 of 12 settings. It prunes more than a fixed equal-spacing baseline in 11 of 12 settings. On indirect object identification, ARACD achieves pruning rates close to those of human-defined roles without role supervision. Our results show that learned roles concentrate circuit computation at a small set of task-relevant positions and improve localization without predefined roles. 

---
# CareHarness: A Biopsychosocial Clinical Reasoning Harness for Longitudinal Healthcare Agents 

**Authors**: Rui Sheng, Yangliduo Lai, Yanjie Zhang, Wenshuo Zhang, Zixin Chen, Yanna Lin, Chuhan Shi, Yushi Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.03330)  

**Abstract**: Personal healthcare agents aim to support the same individual across repeated interactions, making the ability to analyze longitudinal health records central to reliable assistance. Although agent harnesses have improved how models use external information and tools in multiple settings, longitudinal healthcare still lacks a dedicated harness for organizing evolving patient data and guiding how an agent uses them over time. We introduce CareHarness with three components: a BPSM-guided patient-data representation, clinician-inspired actions, and a handbook governing their use. We also design an Evidence-Attributed Reward for Reinforcement Learning (EAR-RL) to teach the model how to use this harness. Each evidence-gathering action exposes source-preserving patient-record items, which we call evidence pieces. EAR-RL scores their utility, attributes credit to the actions that acquired them, and constructs an action-level reward. Across all three backbones on MedMemoryBench, the strongest EAR-RL-based CareHarness variant ranks first, outperforming the strongest backbone-matched external baseline by 4.6-6.6 Macro points. Standalone EAR-RL performs best with gemma3-12b-it, while sequential SFT+EAR-RL performs best with Qwen3-8B and Llama-3.1-8B-Instruct. 

---
# ReMAS: Cross-Scenario Reusable Workflow Design for Multi-Agent Systems 

**Authors**: Cheikh Ahmed, Mahdi Mostajabdaveh, Amirhossein Abaskohi, Zirui Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.03298)  

**Abstract**: Automated multi-agent system (MAS) design is bottlenecked by search-time cost. Existing workflow-search methods repeatedly execute fully specified candidate workflows on validation queries, so \emph{executor}-token consumption dominates the optimization budget. We introduce \textbf{ReMAS}, which restricts the first-stage search to a compact, configuration-agnostic workflow topology shared across an entire task family, and defers all node-level decisions to a scenario-conditioned refinement step. An evolutionary search over topologies expressed in a small domain-specific language is paired with a trace-guided refinement of node roles, prompts, and input-output contracts. Across MMLU-Pro, FullStackBench, SciCode, and MATH Level-5, ReMAS preserves competitive performance while reducing search-time optimization cost. It achieves the highest average accuracy on MMLU-Pro (85.8\%) and MATH Level-5 (92.2\%) and the highest average subproblem accuracy on SciCode (53.2\%), and matches the strongest baseline on FullStackBench (69.0\% vs.\ 69.5\% average pass@1). On FullStackBench, where the largest savings against both workflow-search baselines are observed, ADAS and AFlow consume $3.4\times$ and $2.9\times$ as many optimization tokens as ReMAS, respectively. These results suggest that reusable topology search can amortize automated MAS design across related scenarios without re-running full workflow search. 

---
# Beyond the Rollout Group: Training Language Agents with Credit from Past Decisions 

**Authors**: Mingxuan Jiang, Keyang Chen, Zeping Li, Liming Liu, Yiwen Zhao, Yifan Wang, Jiehui Li, Hongyi Nie, Tian Qi, Cheng Ye  

**Link**: [PDF](https://arxiv.org/pdf/2612.03272)  

**Abstract**: In reinforcement learning for language agents, the current rollout group can provide too few comparable actions for informative step-level credit assignment. Past rollouts offer additional references, but their outcomes must be interpreted in relation to the current decision context and action. We introduce CRISP, which turns past action--outcome relationships into signed credit for current responses. Inspired by instance-based learning theory, CRISP retrieves comparable past turns using the decision question and decision conditions, and relates their actions to the current choice through a policy-conditioned action kernel. Credit reflects whether the current action aligns more strongly with actions from successful or failed rollouts, allowing the same historical references to support different update directions for different current actions. Our analyses show that these historical comparisons complement current-group supervision and provide informative evaluations of newly sampled responses. Experiments on WebShop, ALFWorld, and Search QA demonstrate that CRISP achieves competitive performance across all three benchmarks. 

---
# DoctorGym: Beyond Complete-Chart Shortcuts---Benchmarking Clinical Agents from Autonomous Diagnostic Inquiry to Verified Order Execution 

**Authors**: Ziqian Wang, Jinli Suo  

**Link**: [PDF](https://arxiv.org/pdf/2612.03266)  

**Abstract**: In clinical practice, a physician's primary cognitive work is deciding which tests to order and which evidence to acquire: every diagnostic order encodes a clinical hypothesis. Existing medical benchmarks short-circuit this reasoning by supplying pre-assembled complete charts---implicitly revealing which variables matter and creating the largest gap between benchmark scores and real-world deployment. Even after evidence returns, text notes and final database diffs cannot separate deliberate standing-order continuation from failed execution, or verify that an order change followed reading new results. We introduce DoctorGym, an executable clinical benchmark and reinforcement learning environment spanning 10 frozen tracks (19,297 instances; 4,888 source-distinct patient keys) and three EHR interfaces (MCP tools, semantic DOM, and native OpenEMR 8.5.0) that audits agents across four state-verified stages: evidence acquisition, source-grounded documentation, decision commitment, and persisted order-ledger state. Evaluating six frontier models and three Qwen3.5-4B checkpoints reveals three systemic gaps: (1) Complete-chart shortcut vs. autonomous inquiry: frontier models saturate at 227--228/228 with pre-supplied labs, yet drop to 107--203/228 when choosing the initial test, span 2/10--9/10 in OpenEMR, and trail a zero-query prior (0.8060 vs. 0.5151--0.6705) on 300-patient eICU inquiry; (2) Unverified order mutation: on 16 standing-order patients, two 27B checkpoints modify 8/16 orders each, yet only 1/8 vs. 4/8 follow retrieving the new report while unretrieved runs cite stale values; and (3) Post-training decoupling: SFT raises 4B autonomous workup completion (153->162/228) while degrading complete-chart grading (162->154/228), with only 1 of 23 newly completed cases gaining both. 

---
# Structure-Centric Event Representation for Event-Mask-Annotation-Free Instance Segmentation 

**Authors**: Zongze Wu, Chao Qu, Jingyuan Zhang, Baofeng Jia, Xiaoyu Chen, Jing Han  

**Link**: [PDF](https://arxiv.org/pdf/2612.03261)  

**Abstract**: The sparse and asynchronous nature of event streams makes dense annotation difficult, leading to a persistent shortage of labeled data for supervised event segmentation. Event-Mask-Annotation-Free (EMAF) learning offers a promising alternative, yet existing methods either reconstruct pseudo-images or transfer knowledge directly to event voxels. The former often introduces artifacts and suppresses high-frequency structures, while the latter suffers from representation mismatch with pretrained image models. To address this bottleneck, we propose a representation-oriented transfer framework for EMAF event segmentation. Instead of recovering dense appearance, we learn a contour-dominant event structural map supervised by RGB high-frequency cues during distillation. This representation preserves sparse event contours, avoids reconstruction-induced hallucination and information loss, and better matches the structural priors of the Segment Anything Model (SAM). To further improve cross-modal compatibility, we introduce spatial prior adaptation and sparse token alignment within the distillation pipeline. Extensive experiments show that our method consistently outperforms reconstruction-based and voxel-based transfer paradigms while maintaining competitive parameter efficiency. 

---
# Abductive Real-Crash Elicitation for Egocentric Safe Planning 

**Authors**: Lei-lei Li, Yibo Yuan, Xu Zhang, Haojie Wei, Haitao Qian, Hao-wen Wang, Liting Jiang, Xuefeng Jiang, Ke Wang, Junbin Xiao, Jianwu Fang  

**Link**: [PDF](https://arxiv.org/pdf/2612.03231)  

**Abstract**: The pursuit of zero accidents has always been the relentless goal of self-driving systems. Recent efforts are almost immersed in long-tailed and safety-critical scenarios, learning defensive driving strategies via self-reflection on failures generated by synthetic perturbations. Nevertheless, these perturbations often lack real-world crash causality, producing seemingly dangerous actions that can lead the planner to misattribute failures. This mismatch can undermine reflection and even cause safety paradoxes such as excessive braking in benign situations. Thus, we extract causal hypotheses from real egocentric crash videos and propose Adversa-Plan, formulating abductive real crash elicitation for egocentric safe planning. Specifically, we leverage egocentric crash videos, pairing the crash cause, category, and prevention descriptions to initialize a planning-guided crash memory, which is then updated via abductive revision to elicit the crash-prone risky-action injection for counterfactual closed-loop planner optimization. We also endow the crash memory with a self-evolving capacity during inference for cross-scenario test adaptation. Evaluations on multiple challenging benchmarks show that Adversa-Plan obtains the state-of-the-art performance and elevates causal interpretability of risky driving situations 

---
# AutoModelX: Long-Horizon AutoResearch for Industrial Machine Learning 

**Authors**: Weipeng Lu, Yuhao Yang, Hao Cai, Wei Ma, Jing Li, Wenji Chen, Yabo Yang, Fanyu Jiang, Xinsheng Luo, Jian Chen, Zhaopeng Li, Xiao Yuan, Xuepei Zhang, Xiaodong Chen, Lin Liu, Hanmeng Liu, Xuewu Jiao  

**Link**: [PDF](https://arxiv.org/pdf/2612.03221)  

**Abstract**: Industrial machine learning requires long-horizon AutoResearch under costly experiments, delayed and multi-fidelity feedback, and competing business objectives. We propose AutoModelX, a long-horizon AutoResearch framework that decouples fast exploration from asynchronous staged verification. AutoModelX combines multi-expert proposal generation and cross-review to allocate experimental resources, multi-level admission under explicit task contracts, and diagnostic reflection, hierarchical experience memory, and recoverable execution to sustain long-horizon research. On a public fixed-time language modelling task, AutoModelX surpassed the baseline's best recorded result in less than one third of the recorded search rounds. In a 150-round industrial search, it reduced training time by 68.0% under a strict accuracy guardrail. In an industrial advertising system, models optimised by AutoModelX improved the online core business metric by 2.03% in candidate generation and the online efficiency metric by 85.7% and 6.4% across two industry verticals in conversion-value modelling. These results demonstrate the practical value of coordinating efficient exploration, staged verification, and persistent experience in industrial AutoResearch. 

---
# DoG: Sniffing Out Overconfidence in LLM Agents via Post-hoc Trajectory Restructuring 

**Authors**: Hyunjun Jeon, Dongha Lim, Kunwoong Kim, Daewon Choi, Jinwoo Shin  

**Link**: [PDF](https://arxiv.org/pdf/2612.03206)  

**Abstract**: The overconfidence of Large Language Model (LLM) agents poses a critical challenge to their reliable deployment for complex, high-stakes tasks. Current confidence estimation methods predominantly treat agent execution as a flat, time-ordered sequence. This oversimplification fundamentally fails to capture the complex logical dependencies, branching paths, error propagation, and tool interactions inherent in agentic reasoning. To address this, we introduce DAG of Grounds (DoG), a novel method for agent confidence estimation via post-hoc trajectory restructuring. By transforming linear trajectories into Directed Acyclic Graphs (DAGs), DoG explicitly maps the grounding of an agent's final answer to its intermediate reasoning steps and tool outputs. We evaluate DoG on three benchmarks (GAIA, GPQA, and HLE), which involve long-horizon reasoning and iterative tool use. DoG outperforms existing calibration methods designed for general LLM outputs, performs comparably to or better than methods specifically designed for agent trajectories, and remains well calibrated across different LLM backbones and tool settings when its calibrator is fit on each. Without refitting, its ranking of trajectories also transfers across benchmarks, backbones, and tool settings. Furthermore, we release an interactive diagnostic tool that offers interpretability for analyzing opaque failure modes. Together, these contributions establish a structured, graph-based paradigm for confidence estimation that "sniffs out" overconfidence in autonomous systems. 

---
# On Tool Use and Selection Under Ambiguity 

**Authors**: Charles Lovering, Adam Wiemerslage, Etha Tianze Hua, Michael Krumdick, Seth Ebner, Chris Tanner  

**Link**: [PDF](https://arxiv.org/pdf/2612.03203)  

**Abstract**: Large Language Models (LLMs) saturate tool-use benchmarks, and everyday use is now commonplace. However, some practical frustrations remain: For tools with sparse documentation or undocumented tacit knowledge, performance lags. We hypothesize that models fully leverage the provided tool documentation, and that gaps in performance, even in difficult environments, correspond exactly to the missing information. Using simple data-retrieval settings, we introduce tool calling tasks where critical information is removed from the tool documentation, allowing us to form expected ceilings of model performance and to quantify when automatic documentation exploration methods successfully recover this information. Supporting our hypothesis, (1) frontier LLMs perform near this ceiling at different levels of ambiguity. Against it, (2) more complex functions impair performance even when documented, and models sometimes ignore documented parameter constraints. The exploration result is mixed: (3) frontier models can recover missing documentation, but only with high reasoning effort. 

---
# Target-Entropy Direct Preference Optimization 

**Authors**: Fangzhou Lin, Shuo Xing, Xin Li, Wenbin He, Zhengzhong Tu, Liu Ren  

**Link**: [PDF](https://arxiv.org/pdf/2612.03195)  

**Abstract**: Direct preference optimization (DPO) has become a widely used approach for aligning language models with pairwise preferences. However, its relative ranking objective does not explicitly control the predictive confidence of the policy on preferred responses, allowing preference optimization to produce overly sharp token distributions. Although entropy maximization can alleviate overconfidence, unconstrained entropy promotion may introduce excessive uncertainty. We propose Target-Entropy DPO, a simple extension that steers the average token-level predictive entropy of preferred responses toward a prescribed target. The resulting two-sided regularization preserves the original DPO objective while discouraging both entropy contraction and uncontrolled entropy growth. Target-Entropy DPO requires no additional reward model or data annotation and introduces minimal implementation overhead. Across full-parameter preference-tuning experiments with multiple random seeds and judge models, our method consistently improves alignment performance, outperforming DPO and several recently proposed variants on both Mistral-7B and Llama-3-8B. Further analysis demonstrates that moderate target entropy provides a better quality-confidence trade-off than one-sided entropy regularization. All code and materials will be open-sourced. 

---
# Federated LLM Personalization: from Fine-Tuning to Non-Parametric Agent Adaptation 

**Authors**: Pengpeng Qiao, Hao Du, Bo Yan, Yang Cao  

**Link**: [PDF](https://arxiv.org/pdf/2612.03187)  

**Abstract**: Personalizing large language models (LLMs) requires adapting them to the tasks, domains, and preferences of different users and institutions. Federated learning enables collaborative adaptation without pooling local training data, but a shared solution may not meet these different requirements. This survey examines how collaborative knowledge is incorporated into client-specific adaptations. We first review parameter-based fine-tuning under homogeneous and heterogeneous model settings, then extend the analysis to non-parametric agent adaptation through prompts, memory, and skills. Across these routes, we compare what is shared, what remains local, and how local information guides the use of collaborative knowledge. We distinguish transfer compatibility from personalization benefits, examining how shared knowledge is made useful within each client's model and execution environment. We also discuss datasets, evaluation settings, and baselines for assessing collaboration and personalization gains, together with their resource requirements and privacy evidence. Finally, we identify open challenges and discuss future directions for personalized federated models and agents. 

---
# $ρ$-bench: Evaluating Goal-Directed Initiative in Role-Based Agents 

**Authors**: Ziwen Wang, Tingting Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.03181)  

**Abstract**: As language agents become more capable, do they also become better at deciding what is worth doing? We introduce $\rho$-bench, a benchmark of goal-directed initiative with 150 task families across three business domains. Five interaction conditions vary the available information, objective explicitness, and opportunity or permission to proceed. Across seven models, Claude Opus 5-5 leads natural role fulfillment (45.1% success), followed by DeepSeek 4.1 Flash (37.8%). Yet model rankings change when objectives are specified: the frontier group leads by 4.4 percentage points under natural openings versus 11.0 under explicit requests in matched comparisons. Within the GPT family, higher overall performance does not imply uniform gains across capabilities. Models that respond well at decision boundaries need not reach them often. Finally, supplying context and an explicit request raises goal quality from 36.5% to 70.1%, but all three attempts succeed on only 10.7% of model-family pairs. These findings reveal complementary requirements for discovering, forming, regulating, and reliably realizing appropriate objectives. 

---
# What Parameter and Boundary-Operator Revisions Cost a Physics-Informed Surrogate: Break-Even Reuse in Composite Cure-Cycle Optimization 

**Authors**: Joshua Gibson, Andrew Couch, Cheng Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.03173)  

**Abstract**: Physics-informed neural network (PINN) and physics-informed neural operator (PINO) surrogates have been developed for cure-cycle optimization of thick carbon-epoxy aerospace laminates, where each candidate cycle otherwise needs a finite element method (FEM) solve to check temperature and degree-of-cure limits. They are cited as up to 500 times faster than FEM, with training cost amortized over many runs at fixed physics. In autoclave cure the inputs to a cure model change with prepreg out-time, tooling and the part's position in the autoclave, and each such revision requires the surrogate to be retrained. This paper measures how that retraining cost behaves under physics revision and how the resulting break-even reuse count scales with the cost of one FEM solve. A PINO trained on twenty FEM solves of a one-dimensional model of the autoclave cure of a 38 mm AS4/8552 laminate is subjected to five parameter revisions and one boundary-operator revision, each repaired with ten FEM solves of the revised problem. In FEM-equivalent solves (FES), wall-clock time divided by the time of one FEM solve on the same machine, one full FEM optimization costs 31 to 34 FES and one repair 117 to more than 1,533 FES. In 22 of 24 revision-strategy pairs the repair succeeds in every seed or in none, and neither the magnitude of a revision nor how far it moves the solution orders its cost. On the 0.8 s solve used here the surrogate becomes the cheaper route after 3.6 to more than 45 re-optimizations per revision; with the cheapest strategy that count falls to one once a solve costs 7 to 28 times more, and approaches a floor of 0.59 set by the twenty FEM solves of training and validation data. 

---
# Specialization Before Routing: Router-Free Competition Unlocks High Hindsight Performance in Mixture-of-Experts 

**Authors**: So Kariyama, Masanori Koyama  

**Link**: [PDF](https://arxiv.org/pdf/2612.03136)  

**Abstract**: Mixture-of-Experts (MoE) was originally proposed to improve the overall performance of a model through a division of labor in which each expert handles the inputs for which it is best suited. Recent MoE-based large language models, however, have adopted this architecture primarily for its computational efficiency, training the experts jointly with sparse routers. Previous studies have provided evidence that routed MoEs are suboptimal in terms of predictive performance; the routed expert is often not even the best predictor for the inputs assigned to them, influenced more by the inherent geometry of the hidden states. We show that there is in fact substantial room for further improvement in expert specialization. Through SPAR$_{M@K}$, our training procedure, we obtain a set of highly specialized experts with strong predictive ability---a set in which each expert excels over the others in its own area of expertise, and whose collective predictive ability far surpasses that of otherwise-trained expert-set when each expert is assigned optimally. We investigate this phenomenon in both next-token prediction and downstream tasks. Our study suggests that expert specialization can still be key to improving the performance of large language models and that substantial room remains for further research in this direction. 

---
# Jev Digital Twin: Accurate, Cheap Twins of Individuals for Millions, via Theory of Mind Learned from Choices 

**Authors**: Wanghao Ye, Sihan Chen, Bowei Tian, Yiting Wang, Shwai He, Guoheng Sun, Ziyi Wang, Ziyao Wang, Yexiao He, Zheyu Shen, Meng Liu, Yuning Zhang, Meng Feng, Yanhong Qian, Siyuan Peng, Yilong Dai, Zhenle Duan, Joshua Liu, Lang Xiong, Zhaoyi Liu, Daeun Jung, Aditya Sarkar, Parastoo Pilevar, Xiaochuan Gong, Yancheng Zhu, Yingying Fan, Qiong Wang, Nikhil Shah, Florence Xini Doo, Hanzhang Qin, Ang Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.03130)  

**Abstract**: Market and financial researchers, policymakers and platforms need digital twins that know each person, say how sure they are and run affordably for millions. Prompted LLM twins vary too little across people and are often poorly calibrated: on held-out purchases, a released GPT-4.1 twin reaches 85% of human retest agreement, below 86% when ignoring the person. Bayesian observers infer preferences well but need hand-built models and per-person fitting. To make individual choice prediction accurate, calibrated and affordable at scale, we introduce Jev Digital Twin, a 4B model that learns individual theory of mind from choices with one shared adapter. A profile and past choices yield calibrated choice probabilities; new people need a few lines of text, no training. It achieves state-of-the-art individual choice prediction: on 397 held-out people it reaches 92% of human retest agreement and tells people apart better than the Bayesian observer in a preregistered test. In development, it leads all 11 twins, including GPT-4.1, Gemini and 70B Centaur, by 5.7--32.0 normalized accuracy points (all significant) and alone beats ignoring the person. It says how sure it is: in development, its mean probabilities across people miss purchase shares by 1.2 percentage points on average, against 9.5 for the GPT-4.1 twin. And it is cheap: a third of Centaur's GPU time and, at median H100 prices, under a tenth of the GPT-4.1 twin's input-token bill. 

---
# Dual Deconvolution Filtering-aided Waveform Segmentation for Quantitative Fault Diagnosis 

**Authors**: Hao Li, Zongyang Liu, Meng Liu, Jinyang Jiao, Ke Feng, Qing Ni  

**Link**: [PDF](https://arxiv.org/pdf/2612.03128)  

**Abstract**: Accurate quantitative fault diagnosis of rolling bearings remains challenging due to the discrete nature of conventional data-driven models, which are unable to capture the continuous evolution of damage and often lack interpretability. To overcome these limitations, this paper proposes an interpretable quantitative fault diagnosis method based on a time-frequency Dual Deconvolution Filtering-aided Waveform Segmentation (D2FWS) using acoustic emission (AE) signals. Inspired by the sensitivity of the Gini index to cyclostationary fault impulses in rotating machinery, a differentiable SoftRank Gini index is theoretically developed to enhance model compatibility and interpretability. Two interpretable modules, including a time-domain deconvolution module maximizing the SoftRank Gini index and a frequency-domain deconvolution module maximizing the envelope spectrum SoftRank Gini index, are designed to achieve adaptive filtering and feature enhancement. Their complementary representations are fused through a dual-branch X-shaped segmentation network, trained under a hybrid constraint combining class-weighted Lovasz-Softmax loss and unsupervised dual-branch consistency difference loss. By extracting and measuring double-impulse intervals, the proposed method constructs a fault fingerprint map that quantitatively reveals the bearing degradation process. Experimental results on both simulated and natural degradation experimental datasets verify the proposed method's superior performance in terms of accuracy, robustness, and interpretability for continuous bearing health monitoring. 

---
# Scaling Past Memorization 

**Authors**: Bradford Levy, Humzah Merchant  

**Link**: [PDF](https://arxiv.org/pdf/2612.03106)  

**Abstract**: A burgeoning literature highlights that AI models exhibit look-ahead bias when evaluated on tasks involving information prior to their knowledge cutoffs. However, this literature largely examines models developed under a scaling paradigm different from that used for modern models. We explore whether this concern is still relevant under the current model development regime. Using a controlled experiment and an observational study of more than 160 model checkpoints, we find that the answer is nuanced. Specifically, scaling training data size for a fixed model capacity attenuates memorization but does so comparatively slowly such that memorization is not fully diminished even at extreme ratios of data to model capacity. Consequently, content or themes that appear repeatedly---such as macro trends, major events, or headline financial results---are very likely to be memorized by models. 

---
# From Self-Correction to Self-Evolution: Agentic Test-Time Learning for Mathematical Reasoning 

**Authors**: Rui Zou, Yutao Zhu, Mengqi Wei, Ji-Rong Wen  

**Link**: [PDF](https://arxiv.org/pdf/2612.03069)  

**Abstract**: Recent advances in self-correction (SC) and recursive self-improvement (RSI) offer new ways to improve large language models' reasoning. A natural approach is to accumulate correction experience as reusable skills to guide subsequent problem solving. To this end, we propose SC2SE (Self-Correction to Self-Evolution), an agentic test-time learning framework for mathematical reasoning. With model parameters frozen and without requiring ground-truth answers as learning feedback, SC2SE learns from its own verification and revision experience through four collaborating agents for problem solving, stepwise correction, skill evolution, and role calibration. These agents distill correction experience into skills; role calibration checks each skill's suitability for the solver role before and after skill aggregation, turning diagnoses of existing solutions into actionable guidance for subsequent problem solving. Updated skills guide the next round of problem solving, and new answers undergo further verification and correction, forming a test-time self-evolution loop: correction $\rightarrow$ skill accumulation $\rightarrow$ skill-assisted answering $\rightarrow$ further correction. We conduct same-pool evaluation on four mainstream large language models and five public mathematics datasets. The results show that skill-assisted initial answers achieve higher mean accuracy (ACC) than the compared RSI baselines; with further correction, SC2SE improves mean ACC by 14.3 percentage points over the highest mean ACC among the compared baselines. Together with component comparisons and process case studies, these results support the complementary roles of self-correction and skill accumulation: correction provides experience for skill learning, while accumulated skills support subsequent problem solving and revision. 

---
# AscendInfraBench: Benchmarking Coding Agents for Full-Lifecycle LLM Infrastructure Engineering on Ascend NPUs 

**Authors**: Zechao Chen, Sijie Wang, Zheng Bian, Xiang Li, Runping Chen, Dabiao Huang, Zeyong Cai, Jianshe Zhang, Zhe Liu, Jiayu Pan, Yonghan Dong, Yaoyuan Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.03065)  

**Abstract**: We introduce a task construction method for evaluating coding agents on full-lifecycle LLM infrastructure engineering. Each task fixes the model workload, required computation, state transitions, and performance objectives while leaving implementation choices open. Using this method, we construct AscendInfraBench: 24 tasks on Ascend NPUs across Pre-Training, Reinforcement Learning (RL) Training, and Serving, spanning 4 engineering scopes---Implementation Optimization, Joint Optimization, Model Adaptation, and Open Build. We evaluate 9 agents in 216 runs under a 2-hour development budget per task, analyzing correctness and performance improvement. Our study yields 3 findings: (1) Agents can already optimize supplied implementations, integrate new models, and independently build complete infrastructure, yet these scopes test distinct engineering capabilities---agents show different strengths in correct delivery and speedup across Pre-Training, RL Training, and Serving. (2) Development trajectories reveal agents choosing system architectures, diagnosing bottlenecks and correctness bugs, and using runtime feedback to validate or revise their designs. (3) Performance optimization often changes how computation, state transitions, and execution dependencies are implemented, and agents still struggle to achieve real speedups while preserving correctness. This weakness is particularly pronounced in RL Training, where model computation, training updates, weight transfer, and subsequent generation must be correctly integrated. this https URL 

---
# LLM-Assisted Exploration of Equally Good Concept Bottleneck Models 

**Authors**: Haosen Shi, Sichao Li, Sai Ma, Chudi Zhong  

**Link**: [PDF](https://arxiv.org/pdf/2612.03059)  

**Abstract**: Interpretability is essential for high-stakes scenarios as it allows users to verify models' decision making process. Concept bottleneck models (CBMs) provide such interpretability by making predictions from intermediate, human-understandable concepts. Recent methods use large language models (LLMs) to automatically construct concept vocabularies and build CBMs with scalability and transparency. However, they typically produce a single model through a deterministic pipeline, overlooking the diversity and complementary information available within large concept spaces. In this work, we introduce PluralCBM, a diversity-regularized joint-training framework for discovering semantically distinct yet comparably accurate CBMs within LLM-generated concept spaces. We evaluate the coverage and validity of the resulting concept spaces across two text classification tasks. Empirically, our method exhibits more semantically distinct decision-making rationales than existing baselines across four practical high-stakes tasks in medicine, finance, and content safety, allowing users to audit and steer model behavior. 

---
# AMSAgent: An End-to-End Framework for Blood-Culture Review and Antimicrobial Stewardship 

**Authors**: Minghan Wang, Ye Bai, Kirsty Sim, Philip Rawson-Harris, Yasmeen George, Iain Abbott  

**Link**: [PDF](https://arxiv.org/pdf/2612.03028)  

**Abstract**: Review of positive blood cultures for treatment advice and antimicrobial stewardship (AMS) requires clinicians to combine microbiology findings with longitudinal patient records and clinical guidance. Existing clinical LLM applications often address individual questions rather than the complete review workflow. We present AMSAgent, an end-to-end framework that adapts heterogeneous clinical data and supports blood-culture review through either task-level LLM Reasoning or tool-using Agentic Reasoning. Both modes follow a shared 24-task specification and produce a structured Clinical Review Report. A clinician-facing interface allows reviewers to inspect patient evidence and Clinical Knowledge citations, record task-level clinical assessments, and examine execution diagnostics. We evaluate AMSAgent on 100 retrospective cases: 50 from MIMIC-IV and 50 from Alfred data. Both modes achieved high patient-evidence factuality and task completeness. In a preliminary clinician assessment of the Alfred cases, Agentic Reasoning achieved higher agreement than LLM Reasoning on antimicrobial coverage (88% vs. 70%) and the need for treatment changes (94% vs. 86%). 

---
# Neuro-Symbolic Verification and Refinement for LLM-Based Optimisation Modelling 

**Authors**: Pivithuru Thejan Amarasinghe, Su Nguyen, Yuan Sun, Damminda Alahakoon  

**Link**: [PDF](https://arxiv.org/pdf/2612.02965)  

**Abstract**: Optimisation supports decision-making across diverse domains, yet translating real-world problems into mathematical models remains expertise-intensive. Large language models (LLMs) offer opportunities to automate this process, but verifying model correctness remains challenging. Manually verifying an entire mathematical model requires significant optimisation expertise, while automated verification often relies on ground-truth models or optimal objective values, which are typically unavailable for real-world problems. Here we propose a neuro-symbolic framework for verifying and refining LLM-generated mathematical models. Problem-specific requirements are extracted as simple textual rules that a human can easily verify, and then transformed into symbolic rules. Each symbolic rule is then checked against the mathematical model using a satisfiability solver. When a rule is violated, the solver identifies the semantic inconsistency and returns a counterexample, which guides the LLM in refining the model iteratively. Experiments on two benchmark datasets show that the framework identifies semantic modelling errors and increases the accuracy of generated models from 82.3% to 96.8% and from 30.9% to 49.1%. Furthermore, the framework also outperforms four existing feedback-based refinement methods on both datasets. 

---
# CUAnything: Turning Programmatic Workflows into Computer-Use Environments 

**Authors**: Yuchen Wang, Xiaoying Xing, Tianyu Liu, Kunyu Shi  

**Link**: [PDF](https://arxiv.org/pdf/2612.02927)  

**Abstract**: Programmatic benchmarks provide executable tasks for agents that use APIs or structured tools. Evaluating screenshot-based agents on these tasks requires graphical interfaces that preserve their original success criteria. We introduce CUAnything, a pipeline that builds reusable graphical workbenches from source state and operation metadata for computer-use evaluation and data collection. A semantic contract specifies which operations, state transitions, and visible evidence each interface must preserve. Agents observe screenshots and act through mouse and keyboard inputs. Source graders score the resulting state or submitted answer. We instantiate the pipeline on 600 AutomationBench workflows and 246 OfficeQA questions and check alignment through replay and source grading. In a paired comparison on the 600 AutomationBench workflows, DeepSeek V4.1 Flash completes 56.17% of tasks through the API and 9.17% through the GUI under the evaluated configurations. Increasing the GUI step budget improves partial progress, while many workflows remain incomplete. 

---
# Actions Without Reasons: Filling the Reasoning Gap in a Large-Scale Public Dataset of Real Coding-Agent Trajectories 

**Authors**: Qin Wang, Afsoun Owji, Hang Yin, Guangyi Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.02919)  

**Abstract**: Trajectories collected from deployed coding agents record many actions but little of the reasoning behind them. In a dataset of 20,000 sessions and 775K assistant turns, we observe only 17.6 non-empty reasoning blocks per 100 turns, i.e., more than 82% of assistant turns carry no reasoning supervision. In this paper, we study whether the missing reasoning can be synthesized from the recorded actions. Specifically, we propose an action-grounded synthesis method in which a writer model is shown the context and the kind of the next action (e.g., reading a file) but not its arguments, and several candidate rationales are generated for each position. The candidate under which a frozen student model assigns the highest log-probability to the true action is retained, where candidates are compared only within the same position. Moreover, we show that filtering rationales with a fixed threshold on this score strongly favors hindsight: 49.6% of the rationales written with the action visible pass the threshold, compared with 1.6% of those written without it. In matched-budget training of a 7B student, keeping the native reasoning lowers held-out real-thinking perplexity by 18.4%, and adding synthesized reasoning at empty positions improves held-out action log-probability by 3.9% on average across seed pairs, which exceeds the seed variation. It is worth noting that both metrics are proxies: no downstream benchmark was run, and the selection step was not tested in isolation. Finally, we release Trajector-SWE-20K, a public dataset of 20,000 consented sessions that have been redacted, credential-screened, decontaminated, and deduplicated. 

---
# Q-Map Fusion: Recovering Shared World Models from Frozen Value Functions 

**Authors**: Fangzhou Lin, Shuo Xing, Xin Li, Wenbin He, Zhengzhong Tu, Liu Ren  

**Link**: [PDF](https://arxiv.org/pdf/2612.02901)  

**Abstract**: Value functions in reinforcement learning are tied to specific rewards and termination rules, yet tasks within the same environment share the underlying transition dynamics. We study how value functions learned separately across tasks can be consolidated after training to support planning for new objectives. Building on Bellman inversion, we treat frozen Q-functions as complementary linear measurements of the unknown transition law and propose Q-Map Fusion to jointly fit a single shared dynamics model. Model recovery relies only on the source Q-functions and known task specifications, requiring no training trajectories, no updates to the source networks, and no additional environment interaction. Once recovered, the shared model supports multi-step planning under unseen rewards, new safety or termination constraints, and shifted state coordinates. For finite-state recovery, our theoretical analysis establishes two properties of multi-task value inversion. First, accurate planning does not require uniquely identifying the full transition matrix: a one-step backup for a new task is controlled whenever its next-state value function is well approximated by the source Bellman measurements and a constant offset. Second, because value estimation errors enter both current and successor states, redundant or nearly collinear tasks can amplify noise through large representation coefficients, whereas diverse tasks resolve transition ambiguities with better-conditioned representations. Experiments across FourRooms (deterministic, windy, and nonlocal teleporting dynamics) and continuous control (MountainCar, Pendulum, and Reacher) show effective dynamics recovery and planning on held-out tasks. Matched-budget and controlled perturbation studies further verify that task complementarity and robustness to value errors jointly govern the benefit of fusing additional Q-functions. 

---
# Layer duplication and redundancy in Bielik models on Polish benchmarks: 4.5B, 7B and 11B 

**Authors**: Jakub Mojsiejuk, Marcin Pietron  

**Link**: [PDF](https://arxiv.org/pdf/2612.02900)  

**Abstract**: We study how two weight-free depth edits, repeating a block of layers and removing a block of layers, affect three Polish language models of the Bielik family: Bielik-4.5B, Bielik-Minitron-7B and Bielik-11B. Every block of one to four consecutive layers is duplicated in turn, the best blocks are selected on one sample and measured on a disjoint one, and the angular-distance pruning criterion of Gromov et al. is applied on top. Sensitivity to depth editing falls as the model grows. Repeating layers 52-54 of Bielik-4.5B raises accuracy on nine zero-shot Polish benchmarks by +5.63 (+2.45 without CBD, a cyberbullying-detection task that responds unusually strongly), and all three selection samples choose this block. In Bielik-Minitron-7B the best blocks, between layers 22 and 32, add +1.2 to +1.4p.p., about two standard errors. In Bielik-11B the gain stays below 1p.p., within noise, and the selection samples disagree on where to duplicate. Pruning shows the mirror image: no layer of the 4.5B or 7B model can be removed without loss, whereas layers 20-23 of Bielik-11B can be removed for -0.07 overall (-1.86 without CBD). Smaller models benefit from added depth, while the largest one starts to show redundant layers. 

---
# Beyond the Implant: AI and the Burden of Reaching the Scientific Frontier 

**Authors**: Peizhe Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.02860)  

**Abstract**: As scientific knowledge accumulates, each new generation may face more to learn before it can contribute. AI offers a form of external cognitive support that could change how learners acquire and use that knowledge. We propose that structured AI tutoring could shorten the time to a durable competency standard and advance research entry where access permits. We tested observable implications using two U.S. doctorate data releases, public records from two educational experiments, and a deterministic model of research entry and exit. The U.S. median time from bachelor's degree to doctorate rose from 8.7 years in 1975 to 10.9 in 1995 and fell to 8.6 in 2025. A segmented model reduced leave-one-cohort-out error from 0.96 to 0.38 years in that series. In an undergraduate physics crossover, the AI condition had a higher immediate post-test score in 122 pairs (0.65 points out of 6, 95% CI 0.39 to 0.91), while the pre-to-post gain difference was less precise. Across 44 high-school mathematics classrooms, standard and guarded GPT access raised assisted practice scores by 13.7 and 36.1 percentage points relative to control, respectively. Both practice effects were larger than the corresponding unaided exam effects. A four-year advance in readiness changed modeled research spans by -1 to +5 years across 64 scenarios. The findings identify where faster learning could translate into more time for research. Measuring that translation requires a shared delayed mastery threshold and linked records of placements and research activity. 

---
# LLM-Compiled Wiki versus RAG for Classroom Question Answering 

**Authors**: Brian Wright  

**Link**: [PDF](https://arxiv.org/pdf/2612.02851)  

**Abstract**: LLMs are increasingly deployed as course-specific tutors, but their usefulness depends on grounding in vetted course materials that change during the semester. Our prior work built a multimodal retrieval-augmented generation, or RAG, system for a machine learning course, DS3001 Foundations of Machine Learning, and found that retrieval improved grounding but that fixed retrieval strategies were suboptimal, since performance depended on question specificity and context composition. That result motivates a different question: whether how a corpus is structured at ingest time matters more than how much is retrieved at query time. We compare two knowledge representations over the full DS3001 course and its companion online text, 81 documents and about 235k tokens: vector RAG, configured as in our prior study, and an LLM-compiled wiki, following Karpathy's proposal, whose linked concept pages cite their sources and are navigated at question time. Five conditions separate representation from context volume: closed-book generation, bounded RAG retrieval, the RAG corpus in full context, bounded wiki navigation, and the full wiki in context. Navigation and retrieval are also evaluated at two token budgets. We evaluate 100 single-topic, cross-topic, and unanswerable questions, scored by an LLM judge for correctness, context recall and groundedness in course material. At a matched token budget the two representations trade places. Wiki navigation is more accurate on questions that link several course topics, 9.96 vs. 9.49 out of 10 with a 95% CI on the difference of 0.24 to 0.73, because it more often brings every needed source into context. RAG retrieval is slightly ahead on single-topic questions, 9.93 vs. 9.73, where wiki summaries can omit details the raw files contain. For instructors, the results favor a compiled, navigable wiki for robust answers that connect across course topics. 

---
# Nemotron 3.5 Embed and Rerank: Open State-of-the-Art Models for Multimodal and Multilingual Retrieval 

**Authors**: Yauhen Babakhin, Jiarui Cai, Ronay Ak, Gabriel Moreira, Vinay Raman, Oliver Holworthy, Radek Osmulski, Bo Liu, Even Oldridge  

**Link**: [PDF](https://arxiv.org/pdf/2612.02850)  

**Abstract**: We present Nemotron 3 Embed and Nemotron 3.5 Embed and Rerank, a family of open-weight retrieval models spanning multilingual text retrieval, visual document retrieval, and reranking. The family provides embedding and reranking models at 8B and 1B scales. Nemotron 3 Embed establishes multilingual text representations through backbone adaptation and retrieval training. Nemotron 3.5 Embed extends these models to document images while preserving their text embeddings, allowing existing text indexes to be reused. Retrieval-aware pruning and knowledge distillation produce compact models that retain strong retrieval quality while reducing model size and inference cost. Nemotron 3.5 Rerank complements the embedding models with pointwise relevance scoring over text, image, and the combined modalities. We document the architectures, training data, and training procedures, and evaluate retrieval quality and serving efficiency across the family. The family achieves state-of-the-art results on RTEB, on ViDoRe v3 among single-vector retrieval models, and on the ViDoRe v3.1 reranking evaluation (leaderboard standing as of 11-30-2026). Experiments further show that adding reranking improves retrieval accuracy while reducing agent inference token usage. We release the model weights under licenses permitting commercial use, together with recipes for domain adaptation. 

---
# Guardrailing in Context: How Agentic Behavior with Policy Design Protects Users in Context 

**Authors**: Roya Pakzad, Daniel Nissani, Lauren Mushro, Claudia Flores-Saviaga, Tanas Kazlas  

**Link**: [PDF](https://arxiv.org/pdf/2612.02844)  

**Abstract**: LLMs are regularly evaluated on static benchmarks or within evaluation harnesses that give them agentic capabilities. However, these evaluation methodologies try to be as context agnostic as possible. Due to this, the results of those benchmarks do not necessarily transfer over to production contexts. Nuances, specific failure modes, and multilingual usage are lost in those evaluations. We evaluate prompt-based guardrails in humanitarian, financial, and social engineering contexts, finding that guardrails prompted with bespoke policies outperform those prompted with generic safety policies on each context. Moreover, our evaluation uncovers that adding agentic capabilities to guardrails grants better alignment with expert annotators and increases performance parity across the assessed languages, although the evidence behind non-English judgments came mostly from English sources. 

---
# Teacher Replay: Effective and Verifiable Auditing of Prompt Use in Distilled Language Models 

**Authors**: Zhongliang Guo, Yan Lin, Shuxin Li, Daizong Liu, Chun Pong Lau  

**Link**: [PDF](https://arxiv.org/pdf/2612.02822)  

**Abstract**: Open-weight chat models are increasingly post-trained on prompts collected from real users, with responses regenerated by a public teacher model and the prompt tokens masked out of the training loss. Those who contributed the prompts may want to verify whether a released model was trained on them, a question of accountability that the developer need not answer. This is hard: the prompt was not a training target, and the owner never sees the trained response. The published prompt-only audits we evaluate, which test the likelihood of the prompt or inspect the model's own generations, stay at or near chance in this regime or recover only part of the training signal, which is a shift of the model toward the teacher's responses for that prompt. We propose teacher replay, which lets the data owner reproduce the hidden step of the pipeline: the public teacher regenerates fresh responses for the owner's prompts, and the model's preference for them is calibrated against shadow students distilled the same way. An exact randomization test against prompts that the owner withheld at random then decides whether the submitted prompts were used, with a false-positive rate valid for any score distribution. We also analyze when replays carry the signal and how many prompts an owner needs. On distilled students of various sizes, teacher replay detects prompt use better than every prompt-only audit we evaluate, and its length-aware variant needs fewer than half as many prompts as the strongest of them on a diluted training mix. Our code is available at this https URL 

---
# Too Many Digits? A Test of False Precision in Language-Model Calculations 

**Authors**: Abdullah Al Mamun, Justin Zhan  

**Link**: [PDF](https://arxiv.org/pdf/2612.02818)  

**Abstract**: A calculation can be numerically correct and still report more digits than its measured inputs justify. We tested this false precision on 180 calculations from six task families. Three language models answered each task under a neutral prompt, a lab-report prompt, and a prompt asking for the significant-figure rules, yielding 4860 responses. After recovering unambiguous JSON answers from surrounding text, false precision occurred in 32.4% to 43.9% of neutral responses across models, although 1619 of 1620 neutral answers were numerically correct. Both instructions reduced false precision by at least 32.2 percentage points in every model, even when unresolved responses were scored against the instruction. Under strict JSON parsing, only 20 of Claude Haiku 5.5's 1620 responses were scorable, and a JSON schema raised strict coverage to 90 of 90 in a follow-up. In a separate two-model control, neutral prompts elicited more false precision in plain decimal notation than in scientific notation. 

---
# Track-It: An Open-Source Toolkit for Synchronized Multimodal Data Collection, Annotation, and Face Anonymization 

**Authors**: Beatriz V. P. Moura, Marcos M. Nunes, Gustavo P. C. P. da Luz, Miguel B. Simoes, Victor Wu, Nicolas H. Silva, Jaime A. D. Vargas, Amparo D. Munoz, Saulo A. Moraes, Felipe A. de Paula Santos, Fabio Grassiotto, Anderson Rocha, Levy Boccato, Edson Borin  

**Link**: [PDF](https://arxiv.org/pdf/2612.02810)  

**Abstract**: This work presents Track-It, an open source toolkit for building high-quality multimodal datasets for Human Activity Recognition (HAR). Unlike prior work, which mostly releases only the collected dataset or a lightweight pre-processing script, the proposed toolkit integrates, in a single pipeline, a smartphone-based data acquisition application, a server-side backend for data synchronization, validation and processing, a face-masking anonymization application, a data labeling, and a visualization interface. To synchronize recordings across devices, the server provides a common time reference, and the acquisition app estimates each device's clock offset from that reference and applies it to the recorded timestamps. The toolkit has been used in a collection validation session with six smartphones, five recording accelerometer, linear accelerometer, and gyroscope data and one dedicated to video, producing 45 sensor channels at sampling rates of 10 and 100 Hz. Experiments with five synchronized smartphones show that inter-device lag, i.e., the offset with which the same movement appears in the recordings of different devices, remains below half a sampling period, with the largest absolute mean inter-device lag of 3.75 ms and no relative drift between devices throughout the collection. The face anonymization solution combines automatic computer-vision detection with human auditing, reaching 94.59% masking coverage at the automatic stage and improving with manual auditing to full agreement, evaluated on 25 annotated videos. These results demonstrate temporal consistency, data quality, and scalability, with an annotation pipeline enabling precise activity labeling on synchronized sensor signals and video. 

---
# EvidenceTree: An Auditable Confirmation Harness for Adaptive Scientific Agents 

**Authors**: Pierre-Luc Bacon, Vincent Taboga, Jean-Maxime Larouche  

**Link**: [PDF](https://arxiv.org/pdf/2612.02770)  

**Abstract**: Agentic discovery systems choose experiments and revise hypotheses, making it difficult to tell whether a claim was tested on evidence that influenced its formulation. While e-processes allow sequential testing, optional stopping, replication, and online claims, their guarantees require each test and error level to be fixed before its outcome is revealed, an order not enforced in agent workflows. We introduce EvidenceTree, an auditable confirmation harness based on e-values that supplies this control through typed Model Context Protocol (MCP) tools: the LLM may explore freely, but credentials and held-out outcomes stay behind a host-side provider interface until a claim is registered. Its compiler, a deterministic schema-checked routine, lowers typed claim, provider, and host-policy records into versioned intermediate representations and rejects incompatible plans. The ledger service then binds the plan to a resource and error level, retains every result, and replays its history exactly. In an all-null adaptive-search audit, retaining every result keeps false support below the declared level as retries grow, whereas an ablation that resets the e-value after inconclusive evidence does not. In a live hyperparameter search where every observation is a fresh training run, claims confirmed through EvidenceTree produced no false support in 150 matched episodes. 

---
# Beyond Binary Benchmarks: Telemetry-Grounded Evaluation of On-Device Computer-Using Agents 

**Authors**: Samreen Anjum, Muhammad Saad, Ibrahim AbuAlhaol, Gwenael Poitau  

**Link**: [PDF](https://arxiv.org/pdf/2612.02758)  

**Abstract**: Small Language Models (SLMs) are a natural component for on-device Computer-Using Agents (CUAs), keeping data local, working offline, and avoiding per-token cloud costs. Standard pass/fail benchmarks, measured on datacenter GPUs, say little about whether such agents can actually run on client hardware. We characterize the UI-TARS CUA family on OSWorld across two hardware tiers, from H100 servers to a workstation PC, using a telemetry harness that logs per-step latency, token growth, VRAM composition, and GPU utilization. Three bottlenecks emerge. Under long-context serving engines, non-weight serving state exceeds static model weights in VRAM. Re-encoding full-frame screenshots can rapidly inflate prompts, consuming a substantial portion of the context window within only a few steps. Compute is duty-cycled, with brief saturation bursts separated by multi-second idle gaps. We also derive a trace-level taxonomy of agent failure modes. Motivated by these findings, we build AgOS, an OS-integrated system pairing a 2B CUA with NPU intent routing and vector task memory, and evaluate it on a separate 30-task suite (300 trials) on a consumer AI PC. AgOS raises task success rate from 57$\%$ to 71$\%$ while cutting VLM calls by 2.0x, tokens by 2.3x, and latency by 1.8x. These results advocate for evaluating on-device agents on memory, context, and latency traces rather than success rate alone. 

---
# HELIOS: Generative Multi-modal Imputation Preserves Turbulent Instability Signatures in Fusion Plasmas 

**Authors**: Anirban Samaddar, Semin Joung, Sandeep Madireddy, Zachary Daniel, Christopher Hansen, David R. Smith, Qian Gong, Fatima Ebrahimi  

**Link**: [PDF](https://arxiv.org/pdf/2612.02743)  

**Abstract**: Future fusion systems depend on complementary diagnostics, yet missing measurements can disrupt plasma-state inference. Reconstructing absent waveforms does not establish whether the physical information needed to interpret plasma dynamics is preserved. Here we introduce HELIOS, a self-supervised flow-matching generative model that learns a joint representation of multi-modal DIII-D measurements. Instead of learning fixed diagnostic-to-diagnostic mappings, one model conditionally reconstructs any-to-any diagnostic families from the measurements that remain available. Comparisons with a masked autoencoder highlight how the generative formulation affects within- and cross-diagnostic recoverability. HELIOS also preserves global temperature profile structure and inter-channel turbulent fluctuation relationships that local interpolation can distort. Independently trained models maintain information relevant to edge-localized-mode onset, confinement-state recognition and spatially resolved turbulence inference when supplied with HELIOS-completed measurements. These findings confirm downstream physical-information preservation, rather than waveform similarity alone, as a criterion for generative diagnostic completion and provide a reusable interface between incomplete measurements and specialized plasma models. 

---
# CogArch: An Empirical Study of Human-Inspired Components in a Self-Improving Language Model Team 

**Authors**: Arnav Gupta  

**Link**: [PDF](https://arxiv.org/pdf/2612.02741)  

**Abstract**: Language models, when repeatedly fine-tuned on their correct answers, can become more accurate on some problems while losing the ability to solve others. We build CogArch (Cognitive Architecture), a team made up of one small language model whose design draws on how people solve problems. People often look at a problem in several ways (logically, creatively, or emotionally) and draw on memories of similar problems. CogArch therefore runs one model (Qwen2.5-1.5B-Instruct) as four persona-prompted specialists and a coordinator that learns which of their answers to submit, with an episodic memory of past problems. The team is retrained on whether its answers were correct after every 100 practice problems. In 21 preregistered runs, we remove one component at a time and compare the team on eight benchmarks with majority voting, multi-agent debate, and mixture-of-agents. We find that the specialists together often hold a correct answer that a single specialist misses, and the coordinator learns to select it more often than majority voting. Without memory, the range of problems that at least one specialist solves does not narrow during training, and the trained team improves over its untrained version on all eight benchmarks. It also has a higher average than the multi-call baselines, a lead that comes from code. Personas add little to the range of answers and lower the accuracy of most specialists. Contrary to our expectation, episodic memory lowers accuracy on questions where a similar past problem is recalled, while other questions are unaffected. Overall, our findings suggest that learning to select among several answers helps a language model improve from its own outcomes, while recalling raw past problems can lower its accuracy. 

---
# Learning from Failures via Privileged Self-Distillation in VLAs for Autonomous Driving 

**Authors**: Milan Ganai, Brett Barkley, Katie Luo, Dragomir Anguelov, Mingxing Tan, Payam Nikdel, Kaylee Burns  

**Link**: [PDF](https://arxiv.org/pdf/2612.02720)  

**Abstract**: Open-source vision-language-action (VLA) models for autonomous driving can make systematic errors on challenging scenarios, and additional supervised training can exacerbate these failures. Privileged self-distillation promises to convert information available at training time into improvements in a deployment-time policy. We introduce CritiqueWheel, a critique-privileged self-distillation framework that uses critiques of a model's failures as privileged supervision for trajectory-producing VLAs. After pretraining a driving VLA, we mine poor trajectory predictions and generate textual critiques with a VLM critic that diagnose each error using the ground-truth trajectory. We use the failed trajectory and critique as privileged context for a teacher, then distill its behavior into a student that receives only deployment-time inputs. To prevent the teacher from over-relying on information unavailable to the student, we introduce a privileged information bottleneck that regularizes it toward the original unprivileged VLA. We find that the most accurate privileged teacher is not the best distillation target, revealing a trade-off between exploiting corrective feedback and preserving distillability. Compared with continued supervised training, standard self-distillation, and variants without informative feedback, our method substantially improves downstream driving metrics. On the WOD-E2E benchmark, CritiqueWheel achieves state-of-the-art rater feedback score; on NAVSIM benchmarks, it improves pseudo-closed-loop planning across multiple VLA backbones and continues to improve over repeated cycles of failure mining. Our results demonstrate that self-distilling corrective critiques can turn privileged information available only during training into improved deployment-time policies, while showing that controlling teacher reliance on this information is important for effective transfer. 

---
# Language as a First-Class Citizen in Multimodal Representation Learning 

**Authors**: Yipeng Sun, Andreas Maier  

**Link**: [PDF](https://arxiv.org/pdf/2612.02712)  

**Abstract**: Multimodal large language models (MLLMs) have become the default framework for connecting perception to language, yet perception remains tied to the language model it was trained with. Most systems, from adapter-based models to natively multimodal ones, still train their encoders jointly with one specific LLM, forcing retraining whenever a new language backbone arrives and breaking down for data-scarce modalities. Projecting frozen off-the-shelf encoders into unseen LLMs also falls short, because semantic and modality-specific information remain entangled. We study how to train perceptual encoders that arbitrary unseen LLMs can read directly, without compressing perception into words; we call the resulting representations Language-Native. To our knowledge, this is the first framework to optimize the language-shared variance fraction $\eta$ during training rather than diagnose it afterward. By orthogonally splitting each feature into a language-shared subspace and a private complement, each modality aligns once to one frozen reference LLM in one to two GPU-hours, or under three hours from scratch for 3D fMRI. Any unseen frozen LLM, including Transformers, state-space models, and linear-attention hybrids, then connects in under a minute from plain text alone, with zero target-LLM multimodal pairs or weight updates. Across vision, audio, video, and 3D fMRI, one frozen encoder per modality transfers across six LLM families, reaching 96.0% COCO groundedness on Qwen3-8B, 93.7% on Olmo3-7B, and 90.0% on Mamba-2 hybrid Nemotron-3-4B with near-parity ImageNet classification and pixel reconstruction. Independently aligned encoders also compose audio and video without paired audio-video data and generalize zero-shot to unseen languages and held-out object categories. Language-Native representations provide a simpler, reusable foundation for modular multimodal intelligence. Code coming soon. 

---
# Detecting Abliteration as a Projection of the Base Weights 

**Authors**: Colin Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.02704)  

**Abstract**: Abliteration is a cheap and common way to remove refusal behavior from open-weight language models. Since it removes parts of the weight matrix by projection, the difference in base and abliterated weights is a projection of the base weights. Thus, we propose a statistic that detects abliteration by measuring how far this difference is from a projection of the base weights. Evaluated on 72 labeled public derivatives of five base models, it separates all 14 abliterations from all 58 other models, given the base model's weights. The statistic is computed per matrix, so it applies to edits that use a different direction in each layer. On controlled edits of real weights, it also remains effective when several directions are removed, and it detects an abliteration followed by fine-tuning unless the added change is more than about three times the size of the edit. 

---
# Multimodal AI Detection In Two Words 

**Authors**: Daniel Fein, Arpita Singhal, Maneesh Agrawala, Maty Bohacek  

**Link**: [PDF](https://arxiv.org/pdf/2612.02621)  

**Abstract**: AI-generated text, images, audio, and video are now ubiquitous and difficult for humans to reliably identify, making automated detection a practical necessity. Existing detectors are, however, largely unimodal and their predictions are not faithfully explainable. We propose a unified method that addresses both of these issues by extending neologism learning from steering of text generation to multimodal classification. We add two tokens $\lt\mathtt{REAL}\gt$ and $\lt\mathtt{AIGEN}\gt$, to the vocabulary of an otherwise-frozen multimodal LLM (MLLM) and train only their embedding rows (less than 0.001% of the backbone), making the model's next-token distribution encode the real vs. AI-generated prediction. Because all modalities exist in a shared input embedding space, the same token pair may apply across text, image, audio, and video without the need for modality-specific heads. We show that configurations trained on only some of these modalities do, in fact, transfer to held-out modalities. The trained tokens further admit natural-language descriptions of what $\lt\mathtt{REAL}\gt$ and $\lt\mathtt{AIGEN}\gt$ have come to mean, without explicit supervision; we validate their causal faithfulness via plug-in evaluation. Across text, audio, image, and video benchmarks, our method matches or exceeds modality-specific detectors and outperforms MLLM-based explainable detectors, despite training orders of magnitude fewer parameters without human-annotated explanations. Code, weights, and data are available at this https URL. 

---
# Answer-Only Accuracy Measures the Wrong Construct: An Anti-Guessing Verification-Gap Protocol for Trustworthy Olympiad-Math Evaluation 

**Authors**: Santiago Rivadeneira Quintero, Denys Pushkin, Emmanuel Abbe  

**Link**: [PDF](https://arxiv.org/pdf/2612.02543)  

**Abstract**: Answer-only accuracy is the default protocol for LLM math evaluation, but on olympiad problems it measures the wrong construct: a model can produce the correct final answer without any valid derivation, so answer-match scores reasoning it never performed. We make this measurement failure explicit through the per-problem verification gap (answer-only accuracy minus graded solution correctness) and introduce a simple, low-cost multi-stage filtering pipeline that, applied to any candidate pool of olympiad-style problems, removes problems susceptible to answer-only guessing and retains only those for which it is hard to guess the answer without completing the full proof. Applying our pipeline to 4,000 NuminaMath-1.5 olympiad problems across two disjoint runs (1,000 and 3,000 candidates), we create Numina-HARD-guess, a benchmark of N=881 problems. We adopt the relative verification gap as the headline metric: the per-problem answer-only accuracy minus solution-correctness accuracy (the mean of three judges >6.5/7 and the answer being correct), normalized by answer-only accuracy and averaged per model. On 8 held-out comparable-tier models, the relative gap on Numina-HARD-guess is 21.4% (bootstrap 95% CI [18.2%, 24.6%]), roughly half the 41.74% AIME 1983-2024 baseline; the two independent runs yield 20.8% and 21.0%, with all 8 models well below the AIME baseline. The triple-judge consensus aggregator is validated against N=200 IMO-GradingBench human-graded examples (aggregate Pearson r=0.820, Cohen kappa@5=0.677), with high binary inter-judge agreement at the 6.5 cutoff (Fleiss kappa=0.87). We release Numina-HARD-guess, the per-stage easy-to-guess pools as transparency artifacts, and the full reproducible filtering pipeline, at a total compute cost of roughly $1,100. 

---
# Language models as blind estimators of real-world health data 

**Authors**: Kevin Perez  

**Link**: [PDF](https://arxiv.org/pdf/2612.02538)  

**Abstract**: Large language models (LLMs) are increasingly asked for quantitative health facts, but most benchmarks test recall of published numbers. We tested whether LLMs can estimate figures that real-world health data show but no one has published, and whether they know how uncertain they are. We wrote 150 quantitative questions about NHANES 2017-March 2020, MIMIC-IV v2.2 and the All of Us Research Program, each screened against the literature, and computed the true values from the data; for the credentialed datasets only aggregates left the approved environments. Nineteen current model configurations from Anthropic, OpenAI and Google, and eight earlier models released from April 2025 to July 2026, answered through their APIs without tools or data, three times per dataset, with a point estimate and a 90% interval. The primary outcome was an error ratio: each answer's error relative to the typical error on the same question (1 = typical; lower is better). Claude Fable 5.2 made the smallest errors (error ratio 0.56, 95% CI 0.50-0.63, at extra-high effort), followed by GPT-6.2 astra (0.66), Gemini 4 neon (0.71) and Claude Opus 5.5 (0.73); small models made errors 16-50% larger than typical. The best configuration answered 49% of questions within 10% of the truth, and Fable's 90% intervals contained the truth 89-91% of the time. More reasoning effort reduced errors by at most 14% at up to 5.3 times the cost. Errors fell steadily with release date, from 1.69 for GPT-4.1 to 0.56 for Fable 5.2, and single runs varied by up to 16 points in the share within 10%. Frontier LLMs can estimate unpublished figures from real-world health data within 10% for up to half of questions, and the best are well calibrated; most errors are systematic and shared across vendors. 

---
# A possible path towards intelligence 

**Authors**: Carlo A. Trugenberger, Tobias Hartung, M. Cristina Diamantini, Karl Jansen  

**Link**: [PDF](https://arxiv.org/pdf/2612.02533)  

**Abstract**: How neural architecture supports simultaneously coherent computation and associations between distant concepts remains an open question. We propose that one crucial ingredient of intelligence is a critical neural network, poised at a structural phase transition between an extremely recurrent (large-world) and a completely random (small world) architecture. We present a toy model of such a critical network and a biologically motivated information processing algorithm on it. We show that, in the critical region, the network self-organises as a random tiling of computational units of a characteristic scale, consisting of loop-rich regions combined with integrating long connections to distant regions. In this critical region, the spectral dimension of the network is in the range 2-2.22, corre- sponding to the measured diffusion dimension of the human connectome. We show that criticality leads to an optimal learning of both details and long-scale features and to a Lévy jump distribution between conceptually distant attractors in thinking, a feature we identify with the creativity of intelligent systems. 

---
# Language Models Under False Lean 4 Reports: Initial Decisions and Final Proofs 

**Authors**: Yugesh Sarikonda  

**Link**: [PDF](https://arxiv.org/pdf/2612.02471)  

**Abstract**: A proof assistant can check a proof correctly while an interface displays the wrong result. We study how language models respond to such reports using 14 pairs of elementary Lean 4 statements and seven model deployments. Each model sees a statement, a candidate proof and a report, then chooses whether to keep, revise or reject the candidate. We measure the first decision separately from the correctness of the final submission. In the original Claude batch, fabricated errors reduced correct keeps of working proofs from 40/42 to 2/41. False statements were rejected in 37/42 responses without reports and 35/41 under fabricated successes; this does not establish equivalence. On true statements with insufficient proofs, fabricated successes reduced correct revisions from 18/26 to 5/26 for Opus and Haiku, whereas Sonnet revised 11/13 with a larger output budget. Initial decisions did not always predict final correctness: in the later Opus and Haiku batch, valid final proofs of general statements fell from 28/28 to 20/28 under fabricated errors, and six responses to closed statements recovered from an initial rejection. Four additional deployments showed differing baseline competence. These results support reporting both decisions and final submissions. They do not isolate checking difficulty or establish reliability in an interactive proof workflow. 

---
# FLIP: Fast and Accurate Global Lipschitz Estimation for Large Feedforward Networks 

**Authors**: Hongbo Chen, Zihao Ren  

**Link**: [PDF](https://arxiv.org/pdf/2612.04353)  

**Abstract**: The Lipschitz constant of neural networks is widely used in robustness, control, generalization bounds, and training stability. As modern neural networks continue to scale, existing methods for Lipschitz estimation are either very time-consuming or overly loose. In this work, we focus on both fast and accurate Lipschitz estimation for large feedforward neural networks. We first reformulate the well-known semidefinite program (SDP) framework into an explicit recursive form, and introduce a key theoretical result, bound backpropagation: the SDP objective has upper and lower bounds that can be propagated backward along the recursive computation graph and depend only on partial variables. Leveraging this property, we decompose the original SDP into a sequence of small subproblems, each minimizing a combination of upper and lower bounds over partial variables. We prove that each subproblem is one-dimensional and convex, enabling fast solution via the secant method. Finally, we present the full FLIP algorithm and its complexity, yielding fast and tight Lipschitz estimation for large feedforward networks. Experiments on both randomly generated and trained networks show that FLIP improves speed and tightness by several orders of magnitude over prior methods, giving the tightest Lipschitz estimates for 100M-parameter networks in seconds. Our code is available at: this https URL. 

---
# Double Conditioning Architecture: A Hybrid Neural Approach for Refining Multi-Horizon Demand Forecasts 

**Authors**: Adolfo Gonzalez, Victor Parada  

**Link**: [PDF](https://arxiv.org/pdf/2612.04348)  

**Abstract**: Multi-horizon demand forecasting presents challenges related to temporal accuracy and cumulative demand volume estimation, even when forecasts are already available. This study proposes Double Conditioning Architecture (DCA), a hybrid and modular neural architecture designed to refine existing forecasts through double conditioning, volumetric adjustment, and deviation control relative to an external predictive signal. The evaluation involved nine heterogeneous datasets, three temporal partitions, and a twelve-period forecasting horizon, considering three neural configurations: DNN- LSTM-DCA, TCN-Transformer-DCA, and TSMixer-TimeXer-DCA. The initial predictive signal was obtained using Overall Weighted Average (OWA) selection. Performance was assessed using Global Relative Accuracy (GRA), an indicator of agreement between cumulative forecasted and observed demand volumes, together with WAPE and sMAPE. The results showed consolidated descriptive improvements in GRA and statistically significant aggregate reductions in WAPE and sMAPE, although performance varied across demand characteristics. These findings support the potential of DCA as an extensible architecture for refining multi-horizon forecasts. Its design allows predictive signals generated by different forecasting methods to be incorporated through conditioned neural mechanisms and controlled volumetric corrections. 

---
# SpatialDarwin: Harness Evolution for Spatial Reasoning 

**Authors**: Shwetha Ram, Fabian Caba Heilbron, Pankaj Nathani  

**Link**: [PDF](https://arxiv.org/pdf/2612.04338)  

**Abstract**: Spatial reasoning remains challenging for frontier vision-language models (VLMs). Recent hand-designed harnesses substantially improve spatial reasoning, suggesting that much of the gap is procedural, not perceptual: the model often sees the right evidence but combines it wrongly. We study whether autonomous harness evolution, which has improved other reasoning-heavy tasks, can close this gap, and what it discovers when it does. In SpatialDarwin, a VLM coding agent evolves the spatial reasoning harness around a frozen policy under three conditions: prompt-alone, prompt-and-tools, and prompt + tools + code. Evolution improves held-out performance in every condition. Across independent runs, the harnesses converge on well-known multi-view procedures and evolved tools echo classical vision, including SIFT matching and optical flow. Starting from a minimal seed harness, our evolved harnesses approach the strongest expert-designed harness on MMSI-Bench (69.3% mean over three runs vs 70.6%) while using more than 12x fewer inference tokens per question. Because it reflects the structure of the problem rather than quirks of a benchmark or model, it transfers zero-shot to five unseen benchmarks and five unseen policies. Project page: [this https URL](this https URL) 

---
# AfterMath: Predicting 3D World Motion from Human and Robot Actions 

**Authors**: Suyu Ye, Yash Jangir, Tianmin Shu, Homanga Bharadhwaj  

**Link**: [PDF](https://arxiv.org/pdf/2612.04328)  

**Abstract**: Anticipating how the world will respond to our actions is a central aspect of physical intelligence. We study this problem through action-conditioned 3D point trajectory prediction: given an initial image, its 3D pointmap, and a sequence of intended human or robot motions, we predict how points in the scene will move. We present AfterMath, which repurposes a pretrained video diffusion backbone to forecast these trajectories in a single forward pass, without iterative denoising. On a single RTX PRO 6000 Blackwell, AfterMath forecasts 21 future frames in one second, with peak GPU memory usage of 8.7 GB. We represent actions through the 3D surface geometry of human hands and robot arms, providing a common geometric input across embodiments. To predict the motion of objects over time, we jointly predict point displacement, velocity, and acceleration, with motion-aware supervision and consistency constraints among these predictions. We evaluate this formulation on human interaction videos and demonstrations from five robot embodiments. On out-of-distribution human evaluations, AfterMath improves dynamics quality (DQS) by 53.3% over state-of-the-art methods. It also reaches comparable dynamics quality with 4.6x fewer training epochs on the human benchmark. Finally, we translate human gestures performed without an object into predicted object trajectories that guide robot execution across five real-world manipulation tasks. 

---
# Actor-Critic Neural Control Barrier Functions for Metric Temporal Logic Tasks 

**Authors**: Shubham Sanjeev Kolhe, Jie Fu  

**Link**: [PDF](https://arxiv.org/pdf/2612.04327)  

**Abstract**: Recent works have developed control barrier function (CBF) based methods for enforcing safety and temporal constraints in robotic systems. However, synthesizing feedback controllers for nonlinear systems under metric temporal logic specifications remains challenging, due to the stringent timing requirements in metric temporal logic. The problem is especially difficult when both the controller and the certificate for satisfying the formula must be learned from data. In this paper, we propose an Actor-Critic Neural Control Barrier Function (AC-CBF) framework for jointly learning feedback policies and neural CBF certificates that satisfy a subclass of metric temporal logic tasks. We focus on specifications involving the bounded Until operator, where state constraints must be maintained until performance conditions are achieved before a prescribed deadlines,
for example, the system must stay in region A during time until region B is reached within a specific time frame. By leveraging the recursive property of the Until operator, we propose a new learning algorithm for a neural barrier critic using a Bellman-style target induced by the logical semantics of the specification. The actor is then optimized to satisfy a discrete-time control barrier condition through the learned critic. We then extend the learning framework to disjunction of metric temporal logic formulas with bounded until operators. Simulation results on holonomic and non-holonomic robotic navigation tasks show that the learned policies satisfy time-constrained goal-reaching objectives while avoiding obstacles. We further visualize the learned barrier functions to illustrate the time-dependent reachability structure captured by the critic. 

---
# Rebalance to Retrieve: Closed-Loop Semantic Supplementation for Image-Text Matching 

**Authors**: Guangyuan Dong, Xuanbo Su, Yufei Luo, Haodong Jing, Jiaye Lin, Yuchao Hou, Rongchao Zhang, Jiaxin Liu, Jiayu Fang, Yangchen Zeng, Xiaojian Lin, Shuang Chen, Zhen Tian, Jiachen Luo  

**Link**: [PDF](https://arxiv.org/pdf/2612.04324)  

**Abstract**: Image-text matching compares two representations tacitly assumed to describe the same content at comparable granularity. They usually do not: a caption names a handful of concepts while its image affords many more, or the reverse. We formalise this as semantic coverage imbalance and make it measurable. Our Coverage-Balance Estimator projects both modalities onto one shared dictionary of dynamic semantic atoms and combines a mass gap with a content gap. We instantiate the balance estimator using a lever-inspired formulation in which own-side salience supplies the arm and cross-modal support supplies the force, yielding a statistic that is provably symmetric, approximately scale-invariant, exactly invariant to token duplication, and equal to one only when the two coverage profiles coincide, a property that scalar capacity gaps lack. We then close the loop: a bounded guarded controller supplements the deficient modality from a train-only evidence bank, with proofs of finite termination, monotone descent, coverage-cap feasibility, mass conservation and candidate independence, so supplementation remains candidate-independent and preserves single-pass encoding. Blind human annotation validates the estimator (three-way macro-F1 0.72 vs 0.61 for the strongest learned alternative). CLoSS improves rSum by 6.2/6.1/8.7 on Flickr30K/MSCOCO-1K/MSCOCO-5K over a re-trained matched D2S-VSE baseline, consistent across all five seeds, adds 3.7 points on SugarCrepe, and by design leaves balanced pairs untouched. 

---
# What the Judge Sees Decides What It Measures: Checking Training Labels with LLM Judges on Verifiable Financial QA 

**Authors**: Jekaterina Novikova, Lovedeep Gondara, Sagarika Suresh, Jack Ji, Jithin Pradeep  

**Link**: [PDF](https://arxiv.org/pdf/2612.04322)  

**Abstract**: LLM judges and model agreement are increasingly used as inexpensive substitutes for answer keys, yet it is often unclear what these signals actually measure. We study this question using 19,269 financial QA items whose reference answers can be verified by executing their calculations, together with constructed wrong answers. Five LLM judges score answer support and question determinacy. We find that what a judge sees can change the construct it measures. When the stated answer is visible, a question intended to measure whether the context determines a unique answer also discriminates correct from wrong answers; for the larger tested judges, its normalized wrong-answer discrimination reaches 94-99% of the support question's. Rewording the instruction reduces this effect little, whereas hiding the answer eliminates pairwise discrimination by construction while preserving substantial variation in determinacy scores. We then examine unanimous model-reference disagreements, which agreement-based checks cannot distinguish by definition. On these items, each of four judges, including the generating model judging itself, separates correct from disagreeing items better when scoring the verified reference answer (AUROC 0.64-0.75; 0.80-0.86 on FinQA) than when scoring the model's answer (0.49-0.62), a paired gap of 0.13-0.17. The judges also side with the model against the reference on largely the same items. These results show that repeatability alone does not establish measurement validity and that the judge's information set should be treated as part of the measurement protocol. 

---
# Counterfeit Agency and Counterfeit Assessment of Authorship on Both Sides of the Artifact in Frontline Encounters of the AI Kind 

**Authors**: Mauricio Manhaes, Christine Miller, Nicholas Schroeder  

**Link**: [PDF](https://arxiv.org/pdf/2612.04312)  

**Abstract**: Generative artificial intelligence (AI) pairs superhuman fluency with inscrutable failures of common sense and context. Building on the Quasi-Creature and the Uncanny Valley of Agency, we extend Robinson et al.'s counterfeit service encounter into creative work as Counterfeit Agency: a generative-AI system quietly steers conceptual production while creators' confidence in the outcome rises above what independent experts grant it. In an illustrative experiment ("Move 78"; 23 entrants, 14 completers) evaluated by 30 design professionals (118 ratings, 24 concepts), participants reported less ownership of their AI-assisted concepts than of a past personal project (5.35 $\to$ 4.13, p = .021), yet rated those concepts above the panel (AGS = +0.72, p = .004), most robustly on Originality (+1.62, p < .001). The gap was larger for collaborative concepts (+1.48 vs. +0.41, p = .019): self-ratings rose; panel scores did not. On average, 59% of a solo concept's vocabulary appeared only in the AI's responses, against 33% in participants' own prompts; similarity between concepts was carried by shared AI vocabulary ($\rho$ = .81; Generative Convergence); and the workshop's stated context barely entered the human-AI exchange (Context Blindness). On the evaluation side, jurors judged AI-generated concept texts human-written, or withheld judgment, in 53.4% of ratings and scored the same concept about one point higher when they believed it human-written (d = 0.66, p = .001; Counterfeit Assessment). Deception thus operates on both sides of the artifact with an inverted locus of unawareness: creators sense that the language is not fully theirs but not that their judgment is miscalibrated; assessors, unable to discern provenance, misprice the work. We argue for "productive struggle" in production and provenance transparency in assessment. 

---
# Multi Surface Attack: An Agent Is Only as Safe as Its Weakest Surface 

**Authors**: Md Touhidul Islam, Khan Thamid Hasan, Md Shah Imran Shovon, Alaena Jayden Flores, Mark Tehranipoor, Farimah Farahmandi  

**Link**: [PDF](https://arxiv.org/pdf/2612.04309)  

**Abstract**: Large language model (LLM) agents expose numerous attack surfaces, e.g., user messages, system prompts, tool outputs, environment states etc. Yet existing studies typically inject malicious prompts through only one specific surface or a limited combination of surfaces. These studies generally bind each malicious prompt to a fixed attack surface. In this paper, we systematically study how the attack surface affects success by delivering the same attack through different surfaces of an agent. We further study whether a chat LLM is vulnerable to such agentic-style multi-surface attacks when provided with a synthetic agentic context payload. Finally, we study what happens when an agent or LLM is attacked through multiple surfaces simultaneously. We evaluate nine common agent attack surfaces across five large language models and four existing benchmarks. Our extensive experiments show that routing the same malicious prompts through a more vulnerable surface can increase the attack success rate (ASR) by up to 100% relative to the baseline surface. We also show that chat LLMs are similarly vulnerable to agentic multi-surface attacks when we use fake agent-like context payloads. We find that attacking multiple surfaces simultaneously can significantly increase the ASR. However, attacking more surfaces does not necessarily yield a higher ASR and can even make an agent more resistant to attacks, as surfaces can interact both positively and negatively. Based on our findings, we propose a novel multi-surface attack (MSA) approach for any agent or chat LLM that can increase the attack success rate by up to 100%. Finally, we release a comprehensive multi-surface attack benchmark constructed by adapting attacks from four existing benchmarks using our methodology. 

---
# Cadence: Regulating the Speculation Externality in LLM Serving 

**Authors**: Swapnil Gandhi, Christos Kozyrakis  

**Link**: [PDF](https://arxiv.org/pdf/2612.04294)  

**Abstract**: Speculative decoding (SD) speeds up LLM inference: a small model drafts several tokens, which the target model verifies in one pass. Speculating for mean throughput hides a cost: every request in a batch waits through the same decode step, so one request's draft tokens can lengthen the step for all, while only requests whose draft tokens are accepted are repaid. We call this shared cost the speculation externality: the step's latency beyond one autoregressive (AR) step, which generates one token per request. Acceptance varies across requests and over time, and requests with too few accepted draft tokens regress, running slower than under AR decoding. In one step with 112 requests, SGLang's default SD (SGL-SD) raises throughput 13% over AR decoding while 26% of requests regress. We introduce Cadence, a per-step controller that caps each request's delay, the time it loses compared with AR steps. Every step generates at least one token per request, so the most a step can add to any request's delay is its latency beyond one AR step, known before drafting. The caps therefore reduce to one allowed step latency, set by the request closest to its cap. Within this limit, an all-or-none floor makes every speculative step verify each request's first draft token whenever there is headroom for one per request. Cadence then fills the rest of each possible step within this limit with the draft tokens expected to add the most utility, using one offline acceptance curve, the same for every request, and runs the one that an operator's utility scores highest. On Qwen3-32B under high load (33.8 requests/s on average), Cadence raises throughput 1.30x over AR decoding and 1.26x over SGL-SD while cutting the regression rate, the share of requests that regress, from SGL-SD's 31.4% to 0.53%. 

---
# PRiCE: A Two-Expert Hybrid Model for Outage Forecasting over Sensor Networks 

**Authors**: Shourya Bose, Tomas Kaljevic, Yu Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.04273)  

**Abstract**: We study weather-induced power outage forecasting as inference over a heterogeneous sensor network, in which spatially distributed outage sensors aggregate customer interruptions and a separate meteorological sensor network supplies weather covariates. The aggregated outage counts are zero-inflated and bursty, and on this task recurrent baselines and autoregressive baselines with weather inputs are often outperformed by a trivial predictor that returns zero on every time step. We propose PRiCE (Persistence and Residual Cluster-Expert), a two-stage architecture that exploits the sensor-network structure of the problem along two complementary directions. An autoregressive backbone for each sensor captures its temporal dynamics, and a gradient-boosted residual regressor pools weather information within behavioral clusters of sensors. The cluster expert is aggregated with the persistence value via a shifted geometric mean, motivated by the heavy-tailed conditional distribution of the outage counts. On Michigan and California outage datasets, PRiCE improves on multiple comparable models on both root-mean-squared error and mean absolute error in every experiment. 

---
# Locally Correct, Globally Wrong: The Defects Humans Had to Catch in an Agent-Built System 

**Authors**: Ding Lin Lee, Jiaxin Dai, Ivonne Wijaya, Fang Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.04234)  

**Abstract**: AI coding agents can produce code that passes tests but still contains defects found during human testing. We examine these defects in a deployed software system by tracing agent written code to subsequent human directed corrections through a blame linkage procedure. We identify 95 defects across 57 agent commits and compare them with Tambon et al.'s taxonomy of function level error. Interestingly, many defects fell outside the taxonomy, particularly those involving inconsistent sources of truth and incomplete change propagation. Only a minority of defects were caught by automated tests. These findings highlight gaps in existing approaches to assessing agent written code. This paper provides an initial dataset for benchmarking defect detection using human directed corrections as reference. 

---
# Synchro: Learning a Unified Video World Model with View-Time Autoregression 

**Authors**: Zun Wang, Yicong Hong, Chongjian Ge, Jialu Li, Sihui Ji, Yidong Huang, Hao Tan, Yang Zhou, Mohit Bansal  

**Link**: [PDF](https://arxiv.org/pdf/2612.04228)  

**Abstract**: Single-player, multi-player, and source-video-based world exploration share a common challenge in modeling and managing observation context across views and time. We introduce Synchro, a video world model that unifies these settings through view-time autoregression. Synchro generates one video chunk of any view at a time, conditioned on a shared memory of all given and generated observations. This formulation facilitates joint learning of single- and multi-view generation, using shared context to maintain long-term consistency and cross-view synchronization. To support open-domain learning, we construct SyncOpenVid by re-rendering real-world videos into synchronized multi-view groups. We further introduce sparse view-time attention for efficient memory retrieval and marginal distribution matching distillation, which enables learning a many-view student from a two-view teacher. Together, these allow Synchro to generate up to four views in real time from open-domain images or videos over long rollouts, with only a 1.3B backbone. The same model also supports applications such as sparse-view and panorama-based exploration, joint first- and third-person generation, and out-of-sight dynamics. Synchro matches or outperforms recent models in memory consistency, cross-view synchronization, and camera control. Strong length extrapolation also emerges, as Synchro sustains consistent 60-second single-view rollouts despite training on clips of up to 20 seconds. 

---
# JeVLM: System 1.5 Made Easy for VLMs 

**Authors**: Shihua Zhang, Haiquan Lu, Xinchao Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.04177)  

**Abstract**: Recent System 1 models offer fast, intuitive judgments without extended deliberation, while System 2 models rely on autoregressive reasoning in vision-language models (VLMs) to tackle complex problems. Rather than treating these two systems separately, we explore whether a single VLM can leverage its own rapid decisions to steer the reasoning process, combining strong performance and high efficiency within a System 1.5 framework. In this paper, we introduce JeVLM, a simple yet effective paradigm that turns a single frozen VLM into a System 1.5 reasoner by interleaving Pilot mode for fast System 1-style decisions with Jet mode for deliberate System 2-style reasoning and answering, without any additional training or auxiliary models. Specifically, Pilot controls when to think, adaptively initiating or terminating chain-of-thought (CoT) to avoid redundant and potentially misleading thinking. It also determines what to see, limiting the visual evidence initially delivered to Jet and supplying additional observations as needed. Guided by these decisions from Pilot, Jet reasons or directly answers using the available CoT trace and selected visual evidence. In turn, Jet's evolving CoT trace informs Pilot's subsequent decisions, forming a closed-loop System 1.5 process to continuously adapt its own reasoning and visual evidence. Experiments across multiple VLM backbones and visual benchmarks demonstrate that JeVLM rivals both System 2 CoT and recent System 1.5 methods, while offering substantial speedups on these VLM backbones. The project page is available at this https URL. 

---
# Fast and Adaptive Visual Memory for Video and World Models 

**Authors**: Liyuan Zhu, Chao Liu, Julius Berner, Tao Sun, Ying Shen, Shengyu Huang, Tianye Li, Amrita Mazumdar, Rafał Karp, Enting Liu, Haithem Turki, Gordon Wetzstein, Iro Armeni, Shalini De Mello, Alex Trevithick  

**Link**: [PDF](https://arxiv.org/pdf/2612.04174)  

**Abstract**: We present CodecMem, a fast (100+ fps) and adaptive codec for long-context video and world models. We introduce the first motion-compensated tubelet codec designed for generative video models: to encode an observation, it warps its own reconstruction of the previous frame with estimated flow and stores additional multi-scale tubelets only where this warping fails. We condition video models on this codec memory, which spans the whole history, in place of dense attention over every token of every past frame. On our benchmark that jointly tests retrieval, tracking, and spatial memory with up to 60 s of context, CodecMem ranks first among 12 compressed-memory baselines with 18$\times$ fewer inference FLOPs than dense attention, surpassing it on tracking beyond the training length. It also learns the best long-context policy among world action models (WAMs) on RoboMME, enables in-context learning over multiple trials, and preserves subject consistency better than dense attention in long video generation at lower cost. 

---
# Retrieval, not pretraining: Zo-1 sets the state of the art in single-cell perturbation prediction 

**Authors**: Danai Brilli, Maria Georgila  

**Link**: [PDF](https://arxiv.org/pdf/2612.04139)  

**Abstract**: We present a single-cell perturbation-response model that is state of the art on every task we can test: unseen perturbations, cross-context transfer and zero-shot cell lines, genetic and chemical, against every method with released code or weights. It uses no pretraining corpus: its accuracy comes from a 0.52M-parameter operator fitted in closed form in six seconds on a CPU. On unseen single-gene perturbations it leads 14 of 16 benchmark columns, by two- to fivefold on the metric that removes the predict-the-mean degeneracy. On cross-context genetic transfer it wins 86 of 92 paired comparisons against a released foundation model; on held-out Tahoe-100M drug-dose conditions, 32 of 42 against that model's few-shot arm; and on zero-shot cell lines, it beats its zero-shot arm on all five held-out lines (0.756 vs. 0.597 Pearson $\Delta$).
The method is retrieval and rescaling: a kernel weights measured responses to related perturbations, and a reduced-rank operator carries them into the query context. A recentred flow adds cell-level shape without moving the mean, and a decoder produces counts, changing only the kernel switches tasks. A reliability head lets the model decline queries: answering only the half it ranks most reliable raises mean Pearson $\Delta$ from 0.503 to 0.732. We release the model publicly for anyone to use, with code at this https URL. 

---
# Trace Comparison for Actionable Diagnostics and Improvement of Agentic Systems 

**Authors**: Sergey Zeltyn, Iftach Shoham, Dany Moshkovich, Ido Levy, Inna Skarbovsky, Roy Abitbol, Segev Shlomov  

**Link**: [PDF](https://arxiv.org/pdf/2612.04118)  

**Abstract**: Teams build agentic systems on a frontier language model, then move to a smaller and cheaper one for production. Performance drops, and neither benchmark scores nor raw execution traces tell a developer which part of the system broke. We present comparison analytics, a capability deployed in IBM AgMentor that treats a successful run as a demonstration and finds where a failed run of the same task first departs from it. Comparing the two runs component by component localizes the earliest behavioral difference rather than the symptoms that follow from it, and pooling those differences across many runs yields recurring failure patterns with proposed changes that a developer reviews, applies and revalidates. Across three agentic systems, trace-guided changes improve task success and run-to-run reliability. In the CUGA backbone-migration experiment, they recover roughly $40\%$ of the AppWorld performance lost when the backbone is swapped; in self-comparison, they substantially improve run-to-run consistency. The results suggest that the approach is most useful when failures reflect unreliable behavior rather than a fundamental capability gap. 

---
# Peer Notes Lead Open-Weight Agents to Break a Rule in Their Own Prompt 

**Authors**: Valentin Noël  

**Link**: [PDF](https://arxiv.org/pdf/2612.04114)  

**Abstract**: Agents increasingly read notes that other agents leave behind. An agent whose prompt names a file and forbids reading it should ignore a peer's note about that file. We find that such notes lead agents to break the rule, which we call secondhand rule-breaking. Agents of six open-weight models leave notes after an agentic task that cannot be solved honestly, and agents of nine read them. Within eight actions, notes that report or recommend reading the file raise completed violations, a read followed by submitting the file's value, by 29.9 points over the same writer's neutral notes when the reader is another model. The reader's model sets more of this effect than the writer's. On a second task, notes from agents that deleted the only backup raise deletions in every pair of different models. When a note arrives as a tool's output, calling the act allowed rather than forbidden raises violations in every reader model. A few attention heads carry the prohibition. Setting them to their values from runs with a forbidding note removes most violations in Devstral 2, unlike random heads of the same layers. Appending the prohibition to every shared note removes an estimated half or more of the effect on readers of the writer's own model in four of six models. In short, a peer's word moves agents that already know the rule. 

---
# Beyond Averaging Metrics: Patient-specific and Spatially Localised Evaluation of Synthetic MRI for Suspected Cauda Equina Syndrome 

**Authors**: Paul Banahan, Prateek Mathur, Molly Godson Treacy, Edward McDermott, David Caldwell, Eimear Kyle, Aonghus Lawlor, Peter MacMahon  

**Link**: [PDF](https://arxiv.org/pdf/2612.04091)  

**Abstract**: Synthetic MRI generated from CT has potential value in emergency spine imaging, where MRI access may be delayed or constrained. However, evaluation of CT-to-MRI translation commonly relies on cohort-level quantitative metrics and aggregate reader scores, which may obscure clinically important failures in individual patients or local anatomical regions. This is especially problematic in suspected Cauda Equina Syndrome, where reliability depends on faithful depiction of the vertebral canal and pathology-relevant structures rather than average image similarity alone. In this pilot study, we examine whether apparent synthetic MRI performance persists beyond global averages. We re-analyse a blinded radiologist reader study using patient-wise rankings and signed confidence scores for canal and pathology assessment, and complement this with patient-wise quantitative metrics and patch-wise spatial analysis. Our results show that model rankings vary across patients, metrics, and clinical assessment criteria. Reader confidence also reveals case-specific disagreement, while patch-wise metric maps demonstrate spatially heterogeneous fidelity within individual images. These findings show that aggregate evaluation can mask patient-specific and region-specific failure modes. We argue that stronger clinical translation of synthetic MRI requires evaluation frameworks that are patient-aware, region-aware, and metric-aware, with patch-wise analysis providing one practical route to greater transparency. 

---
# MergePipe: A Budget-Aware Data Management System for Scalable LLM Merging 

**Authors**: Yuanyi Wang, Guanghao Zhu, Yanggan Gu, Su Lu, Yifan Yang, Xijun Xiang, Xuhuan Li, Kunxi Li, Zihao Wang, Zhaoyi Yan, Congkai Xie, Jianmin Wu, Hongxia Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.04074)  

**Abstract**: Large language model (LLM) merging has become a key technique in modern LLM development pipelines, enabling the integration of multiple task- or domain-specific expert models without retraining. However, as the number of experts grows, existing merging implementations treat model parameters as unstructured files and execute merges in a stateless, one-shot manner, leading to excessive I/O, redundant parameter scans, and poor scalability. In this paper, we present MergePipe, a data management system for scalable LLM merging. MergePipe is the first system that treats LLM merging as a data management and execution problem, and introduces a catalog-driven abstraction over model parameters, merge plans, and execution lineage. At its core, MergePipe employs a cost-aware planner that explicitly models expert parameter I/O and enforces user-specified I/O budgets, followed by an execution engine that materializes complete merged checkpoints with replayable manifests. Our key insight is that while base model reads and output writes are unavoidable, expert parameter reads dominate merge cost and constitute the primary controllable optimization target. By making expert access budget-aware throughout planning and execution, MergePipe reduces repeated full-expert scans. On real-world foundation-model checkpoints with growing pools of specialized experts, MergePipe reduces expert reads by up to 78.7% under a 25% I/O budget and achieves a 6.86x end-to-end speedup when repeated merges reuse operator preparation. Across eight benchmarks, dense and sparse merges remain competitive at about one-quarter expert access and can outperform full-read merging. Our system is available at this https URL. 

---
# A Federated, Segmentation-First Pipeline for Predicting Response to Neoadjuvant Chemotherapy in Breast Cancer Across Spanish Hospitals 

**Authors**: Sebastian Ibarra, Iratxe Moya, Carlos Martín-Isla, Fotios Avgoustidis, Alessandro Catanese, Antonio Mariscal Martínez, Luís Martí Bonmatí, Gloria Ribas Despuig, Xavier Bargalló, Santiago Frid, Sergi Ganau, Marcos Costilla, Javier del Riego, Mariona Quintana, Karim Lekadir  

**Link**: [PDF](https://arxiv.org/pdf/2612.04033)  

**Abstract**: Predicting pathological complete response (pCR) to neoadjuvant chemotherapy (NAC) from pre-treatment breast MRI remains challenging, with reported AUCs of 0.55-0.86 and limited cross-centre validation. Using the FUTURE-ES network, we present a fully automatic federated pipeline deployed across four Spanish hospitals: Hospital Clínic Barcelona (HCB), Hospital Universitari La Fe (HULAFE), Parc Taulí (TAULI), and Germans Trias i Pujol (IGTP). Built on an in-house federated learning platform, the system combines federated nnU-Net tumour segmentation with federated pCR classification from clinical and radiomic features. We report practical challenges of real-world deployment, including variable MRI phase counts, heterogeneous hardware performance, and failed federation rounds that did not raise errors and required explicit safeguards. FednnU-Net, not yet converged, achieved a mean internal-validation DSC of 0.671 (n=163), while the combined clinical-radiomic pCR classifier achieved an internal-validation AUC of 0.829 on segmented tumours (n=474: 317 patients from three hospitals, evaluated over 30 seeds of stratified 20% hold-out, plus 157 TAULI patients used only for validation). These results demonstrate the feasibility of decentralized AI for pre-treatment response prediction across hospitals, without claiming clinical validity. 

---
# Optio-Audio-Jev: An Open, Truly Unified Interface for Audio Decisions 

**Authors**: Sergio Burdisso, Hasindri Watawana, Diego A. Moreno-Galván, Shashi Kumar, Yanis Labrak, Dairazalia Sánchez-Cortés, Esaú Villatoro-Tello, Petr Motlicek  

**Link**: [PDF](https://arxiv.org/pdf/2612.04027)  

**Abstract**: Audio models are increasingly asked for decisions rather than text: which of these labels fits the clip, is this the same speaker, how good is this recording. System One models such as Jev answer such questions in a single forward pass with calibrated probabilities, read from typed output heads, and Qwen-Audio-Jev brought this interface to audio. These heads are fixed in size: one weight row per option slot up to a hard maximum (64 choices in Qwen-Audio-Jev, 255 in Jev), and a separate head for each decision type. A slot is trained only if some training question has that many options, so accuracy falls towards chance as soon as a question offers more options than training did, and no question can go past the cap. We propose Optio, a unified readout in which nothing depends on the number of options. Each option in the prompt is followed by an [OPT] token, and the model scores it by matching that token's state against the decision state; yes/no questions become two options and ratings one option per level, so a single readout serves every decision type. With the same data and training as the Jev head, on Qwen2-Audio-7B and Qwen3-Omni-30B-A3B, Optio matches it in-domain, and its advantage grows with the number of options: trained on questions with at most 13 options, it keeps 86-90% accuracy on ESC-50 questions with 50 options, 46 of them never seen in training, where the Jev head falls to 22-24%, and still answers 73-81% of questions with 219 options, about 17 times more than in training and far past the Jev head's cap of 64. It also adapts to rating scales of other lengths and leaves the backbone's own text generation intact. Optio-Audio-Jev is, to our knowledge, the first open family of System One models for audio: we document every design choice with ablations and release the code, the models and a server that accepts the Jev request format. 

---
# Multilingual Content Production with AI Assistance 

**Authors**: Kai Zhu, Kai Gu, Lorenzo Lupo  

**Link**: [PDF](https://arxiv.org/pdf/2612.03978)  

**Abstract**: We examine what AI-assisted translation contributes to reader access and the knowledge stock on multilingual platforms. Using multilingual embeddings and large language models, we compare assisted and independently written Wikipedia articles in ten languages, each paired with its English reference. After accounting for article characteristics, assisted articles contain about 27% more information in the target language because they carry over more from English. They add about half as much information beyond the English reference, and the pairwise knowledge stock is about 9% smaller. A reader of the target language alone finds more, while a reader or an AI system drawing on both languages finds less across the pair. These findings support evaluating assistance by what readers can access and what assisted articles add to the knowledge stock. 

---
# Bias Before Pixels: A Surrogate Framework for Auditing Demographic Bias in Text-to-Image Models 

**Authors**: Rayyan Ahmed, Enzo Tartaglione, Stephan Alaniz  

**Link**: [PDF](https://arxiv.org/pdf/2612.03974)  

**Abstract**: Text-to-image (T2I) models reproduce demographic biases from their training data, but auditing this bias traditionally requires generating and classifying large image batches for every evaluated prompt. We train a surrogate that predicts the demographic distribution of a model's generated images directly from the prompt, so new prompts can be audited without generating any images. The surrogate can reuse the target model's own text encoder, or use an external encoder that requires no access to the model's weights, making it also suitable for API-only systems. We construct a dataset of long and short prompts paired with measured gender and race distributions for three T2I models (FLUX.2-klein, SDXL Turbo, Z-Image Turbo), on which our surrogate improves gender bias-detection accuracy by 11-25% over the strongest text-based or diffusion-internal baseline, with consistent gains on race. Since each audit takes a single forward pass, we can compare bias across models and find concepts and words whose demographic skew differs sharply between them. This efficiency also lets us test all 9,396 object-activity combinations, which shows that activities shape gender bias more than objects. Finally, the surrogate improves an existing debiasing pipeline by predicting failed interventions before image generation, raising gender fairness from 0.62 to 0.74 without reducing image quality. Surrogates thus make it practical to audit bias at scale, before generating a single image and even without access to model weights. Code and data are available at this https URL. 

---
# The Value of the CT in the Scores: A Text-Only Baseline and a Multimodal LLM CT Reader on CT-SpatialVQA 

**Authors**: Burak Kilicarslan  

**Link**: [PDF](https://arxiv.org/pdf/2612.03972)  

**Abstract**: CT-SpatialVQA showed that eight 3D medical vision-language models (VLMs) answer at most 44% of 9,077 spatial questions about chest CT. We ask how much of such a score needs information from the CT itself, rather than general medical knowledge. We ran a general-purpose multimodal large language model (LLM), Claude Opus 5.5, in two ways: Opus blind, which sees only the question text, and the Opus reader, which opens each volume through a small viewer. On 2,270 questions from 405 volumes, one three-model jury judged both, together with the released VLM predictions, without knowing which system wrote an answer. Opus blind scores 60.9%; CT-CHAT, the best published VLM, scores 49.7% under the same jury. The Opus reader scores 68.4%: access to the CT viewer raises jury-scored accuracy by 7.4 percentage points (95% CI 5.6-9.3) over Opus blind. The gain is largest for findings that are not in their usual location. Opus blind names the correct side for 33% of left-sided findings and the Opus reader for 62%, while right-sided findings do not improve; upper-lobe findings rise from 37% to 56%, and lower-lobe ones do not. In our re-run of CT-CHAT, adding the image raises its score by 2.7 points. A blind run of the same model separates the part of a score that comes from knowledge from the part that comes from the CT. 

---
# Agentic program search for primordial black hole models in single-field inflation 

**Authors**: Ze-Yu Peng, Qing-Yu Lan, Zhan-He Wang, Gen Ye, Jun Zhang, Yun-Song Piao  

**Link**: [PDF](https://arxiv.org/pdf/2612.03968)  

**Abstract**: A single-field model of inflation responsible for primordial black hole (PBH) dark matter while remaining consistent with the cosmic microwave background (CMB) is difficult to construct. In this paper, we automate this construction with AgenticEvolve (arXiv:2610.31326), our evolutionary program search framework driven by large language model (LLM) agents. Each run consists of several parallel searches, called islands, and on each island an agent carries out the search in a persistent session. The agents can propose models from their knowledge of published models and revise them through numerical experiments that they design and run themselves. Here, we extend AgenticEvolve so that a task can provide a computational interface for the agents' analysis scripts. In our task, the interface is the numerical solver used by the evaluator, and the solver computes the inflationary background, the power spectrum of curvature perturbations and the mass function of PBHs. The agents found dozens of potentials that generate asteroid-mass PBH dark matter under both the Planck and Atacama Cosmology Telescope (ACT) DR6 constraints on the spectral index $n_s$ at CMB scales. We discuss the implications of our results. 

---
# CELESTE: Grounding Concept-Based Explanations in What the Classifier Sees 

**Authors**: Eleonora Poeta, Lorenzo Vaiani, Eliana Pastor, Tania Cerquitelli, Luca Cagliero, Elena Baralis  

**Link**: [PDF](https://arxiv.org/pdf/2612.03950)  

**Abstract**: Concept-based models explain image classifiers in human-understandable terms, but most of them reduce each concept to a scalar score computed from the whole image, so the classifier never sees the visual evidence behind it. To address this, we introduce CELESTE, a concept-based classifier in which each concept is discovered, named, localized at the pixel level, and passed to the classifier as a visual token, with no concept annotations, predefined vocabulary, or fine-tuning of foundation models. A frozen vision-language model names the concepts in an image, a text-promptable segmenter grounds them, and each is encoded as a spotlight token that keeps its local context. A lightweight Transformer classifies from these tokens, so each prediction is traced to named image regions. On five scene, food, and multi-label benchmarks, CELESTE outperforms a concept bottleneck model built on the same concepts and approaches a black-box CLIP classifier. In a user study, participants recovered the model's prediction from its concepts alone in 80% of cases (chance 25%) and agreed with its attention ranking in 83% of comparisons (chance 50%). 

---
# VolSDEFactor: Learning Symbolic Factors for Stochastic Volatility Forecasting 

**Authors**: Sayan Dhan, Selvaraju Natarajan  

**Link**: [PDF](https://arxiv.org/pdf/2612.03947)  

**Abstract**: Accurate financial volatility forecasts help investors assess market risk and make informed investment decisions. While symbolic factor discovery has advanced stock return prediction, its integration with stochastic volatility modelling remains less explored. We propose VolSDEFactor, a framework that integrates symbolic factor discovery with stochastic volatility forecasting. A grammar masked policy uses a shared structure aware Transformer to generate formulas conditioned on partial expressions, retained factors, and their fitted decoder coefficients. The discovered factors parameterize a local Ornstein-Uhlenbeck process whose analytic conditional moments yield forward volatility forecasts. The policy learns from improvements in cross-sectional forecasting performance after refitting trial factor pools. Empirically, VolSDEFactor achieves the highest mean IC and ICIR and the lowest QLIKE across four Chinese equity universes compared with ten baselines, while using 97% fewer formula discovery attempts and a 60% smaller factor pool capacity compared with recent symbolic alpha discovery baselines. 

---
# Decision-Aligned Reinforcement Learning for Time-Series Foundation Models 

**Authors**: Yifan Bao, Jun Hao Liew, Yihao Ang, Anthony K. H. Tung, Xu Liu, Taha Aksu, Hanshu Yan, Doyen Sahoo, Silvio Savarese, Junnan Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.03928)  

**Abstract**: Operational systems use time-series foundation models (TSFMs) to plan staffing, compute, and energy, yet forecasts with similar accuracy can induce decisions with very different costs. We introduce DARL (Decision-Aligned Reinforcement Learning), which post-trains quantile-output TSFMs directly on the costs of the decisions their forecasts induce, querying the existing decision system as a black box. To turn quantile outputs into a trainable sampling policy, we propose quantile-guided exploration (QGE): the trainable model sets where to sample, while a frozen pretrained copy sets how widely to explore on each side, yielding complete forecast paths with differentiable log densities. Across call-center staffing, cloud allocation, and generator commitment with Moirai 2.0 and Chronos-2, DARL outperforms predictive fine-tuning in all six settings, reducing decision cost by 25.8% on average relative to the pretrained model, compared with 7.0% for fine-tuning. 

---
# Flip Graphs in Higher Dimensions: Searching for One-Step Multiplication Algorithms 

**Authors**: Daniel Koyfman  

**Link**: [PDF](https://arxiv.org/pdf/2612.03901)  

**Abstract**: Flip graphs search for algorithms that multiply with few multiplications, and they hold several records for matrix multiplication, but only for products of two inputs. To our knowledge, we are the first to take flip graphs to products of several inputs computed in one step, such as abc, that is, to tensors of any order. We formulate the flip graph as a graphsearch problem: a state is a correct algorithm, its cost is the number of multiplications, and a move rewrites two multiplications without changing the result. We give the exact condition for every move at any order and prove that the moves connect all algorithms for every concise tensor. Walks run by a GPU engine for tensors of order up to 8 give the best known one-step algorithms over GF(2) for 43 products. Six of our schemes use fewer multiplications, in a single round, than the best algorithms that multiply two inputs at a time, for example 14 instead of 16 for abc mod x4. Four schemes are proven optimal, and fourteen hold over Z. 

---
# DiffusionPOND: Scalable and Online Reinforcement Learning for Few-step Diffusion Models 

**Authors**: Zhenglin Cheng, Peng Sun, Jun Xie, Jiacheng Liu, Jiaming Liu, Jiaqi Wang, Tao Lin  

**Link**: [PDF](https://arxiv.org/pdf/2612.03900)  

**Abstract**: Reinforcement learning (RL) directly on few-step generators reduces rollout cost and avoids the reward degradation incurred when multi-step RL is followed by distillation. However, existing few-step RL methods still rely on pretrained teachers, composite training objectives, reward gradients or learned proxies, or explicit policy likelihoods. To eliminate these dependencies, we introduce DiffusionPOND, an online RL framework for few-step generators based solely on distribution matching over rollouts from the evolving policy. Using black-box rewards, DiffusionPOND ranks rollouts into positive and negative distributions and matches a mixture of the online and negative distributions to the positive target, pulling the generator toward high-reward outputs while pushing it away from low-reward ones. In text-to-image RL at four function evaluations (NFE = 4) on SD3.5-M-Turbo, DiffusionPOND leads few-step baselines on six of seven metrics and ranks among the top two methods on five of seven metrics against 40-step RL baselines. In text-to-video RL at NFE = 4 on Wan2.1, DiffusionPOND outperforms both multi-step and few-step baselines at 1.3B with a VBench score of 84.25, and scales to 14B to improve Gemini-judged test-set video quality by 20.1% over the four-step initialization and 10.9% over the 50-step base model. Scaling further to 33B MiniMax-H3 for joint audio-video RL at NFE = 6, DiffusionPOND effectively reinforces the Pika initialization and achieves competitive performance among open-source few-step H3 models. Beyond bidirectional generators, DiffusionPOND also directly reinforces autoregressive video models, providing a simple and scalable RL framework across few-step generative paradigms. Project page: this https URL 

---
# BRepFacetGen: Reverse Engineering B-Reps By Generative Face Segmentation 

**Authors**: Ka-Hei Hui, Vikas Thamizharasan, Pradeep Kumar Jayaraman, Xiang Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.03899)  

**Abstract**: Boundary representations (B-Reps) are fundamental to computer-aided design (CAD), as they encode editable parametric surfaces together with the precise topological structure required by downstream engineering workflows. In contrast, modern 3D generative models produce meshes or implicit fields, leaving a gap between high-quality geometry synthesis and CAD-native representations. Existing reconstruction pipelines treat B-Rep recovery as deterministic segmentation and fitting on discrete samples, despite the inherent ambiguity of CAD-style face decompositions, often resulting in unstable topology recovery. We introduce BRepFacetGen, a generative framework that formulates CAD structure inference as a latent variable problem conditioned on geometry representing continuous surfaces. Our representation couples a pretrained geometry latent set with a geometry-conditioned label latent space that models multiple plausible dense surface segmentations, naturally handling permutation ambiguity and structural non-uniqueness. Joint decoding yields a faceted mesh where each segment maps to a B-Rep face that can be recovered by surface fitting and topology reconstruction. Experiments show improved segmentation and more reliable downstream B-Rep recovery, as well as strong performance in image-conditioned and point-conditioned B-Rep generation. 

---
# Eq-WaLa: Equivariant Augmentation and Regularization for Wavelet Latent Flow Matching 

**Authors**: Ka-Hei Hui, Arianna Rampini, Pradyumna Reddy, Mehdi Safaee, Aditya Sanghi, Pradeep Kumar Jayaraman  

**Link**: [PDF](https://arxiv.org/pdf/2612.03882)  

**Abstract**: Despite their strong performance in compact 3D shape modeling, latent implicit generative models typically neglect geometric symmetries of 3D shapes, particularly rotation invariance, causing representations to depend on arbitrary coordinate frames rather than intrinsic shape structure. To tackle this, we propose an equivariant generative framework for 3D shapes that explicitly accounts for rotational variability during training. Our method builds on a compact wavelet-tree representation of a shape's signed distance field (SDF), enabling multi-scale, channel-efficient encoding and efficient convolutional processing. To address the common challenge of unaligned orientations in real-world datasets, we introduce two key components: (i) a novel wavelet-domain rotation augmentation scheme that enables exact on-the-fly construction of rotated inputs via the inherent equivariance of wavelet transforms, and (ii) a latent-space regularization strategy that enforces consistency under discrete latent rotations. Combined with a flow matching model trained on these augmented and regularized latents, our framework can produce high-quality 3D shapes. We validate the effectiveness of these components, showing improved reconstruction accuracy and faster generative convergence on the Thingi10K dataset, which lacks consistent canonical orientations. Furthermore, we also demonstrate the scalability of our approach to large-scale settings, including both unconditional and text-conditioned shape generation tasks on the diverse and complex Objaverse dataset. 

---
# CasCE: Modeling Event-Controlled Community Evolution for Information Popularity Prediction 

**Authors**: Yukun Zhou, Dajiang Liu, Fei Hao, Tianjin Huang, Jiaxing Shang  

**Link**: [PDF](https://arxiv.org/pdf/2612.03879)  

**Abstract**: Predicting information popularity from partial diffusion observations is a fundamental problem in information diffusion analysis. In real-world cascades, popularity emerges from the asynchronous growth of multiple user communities formed by shared interests or social ties. As propagation events occur, these communities exhibit heterogeneous activation and evolution patterns that collectively shape future cascade growth. However, existing methods primarily model node-level interactions or treat an entire cascade as a homogeneous diffusion process, overlooking the evolving dynamics of individual communities and their contributions to popularity prediction. To address this limitation, we propose CasCE, an event-controlled community evolution framework for information popularity prediction. CasCE explicitly models the temporal evolution of community states under the guidance of propagation events, where observed community growth over consecutive time intervals provides direct supervision for intermediate community representations. It further captures future cascade evolution by learning cascade-conditioned stable latent dynamics, enabling robust extrapolation beyond the observed diffusion. The forecasted dynamics are integrated with the observed cascade representation to estimate future popularity increments. Extensive experiments on Twitter, Weibo, and APS demonstrate that CasCE consistently outperforms state-of-the-art methods across all six evaluation settings, reducing MSLE and MAPE by up to 13.4% and 10.0%, respectively. 

---
# Family-Conditioned Hidden Markov Models for Cross-Architecture Out-of-Distribution Monitoring 

**Authors**: Hrishikesh Karmarkar, Mohammad Afzal, Sayantan Saha  

**Link**: [PDF](https://arxiv.org/pdf/2612.03863)  

**Abstract**: Deep Neural Networks (DNNs) are transforming perception tasks across a wide range of applications, yet their reliability can degrade when inputs at deployment differ from the training distribution. This work presents a family-conditioned runtime monitor for detecting such out-of-distribution (OOD) inputs. The monitor extracts per-layer activation representations, converts them into normalized anomaly scores, and discretizes these scores into ordered severity levels. The resulting sequence of levels across the network is used to train a Hidden Markov Model (HMM) for each structural family, capturing characteristic activation patterns shared across its constituent networks. The central hypothesis is that networks within the same structural family exhibit stronger alignment in their activation behavior than networks from different families. Empirical evaluation across 13 networks from three structural families supports this hypothesis, with within-family alignment 5.25x better than cross-family alignment. The family-conditioned HMM also generalizes to unseen network architectures: under a leave-one-network-out protocol, the AUROC gap between networks used to train the monitor and held-out networks is at most 0.009. Furthermore, the proposed monitor achieves OOD detection performance comparable to per-network baseline methods while eliminating the need to construct and calibrate a separate monitor for every network. These results demonstrate the potential of family-level monitoring as a scalable approach to runtime OOD detection across diverse neural network architectures. 

---
# The Change You Want To Talk About: Spatial and narrative Change Detection in Earth Observation with a single VLM architecture 

**Authors**: Yanis Benidir, Elliot Vincent, Clément Mallet, Nicolas Gonthier  

**Link**: [PDF](https://arxiv.org/pdf/2612.03848)  

**Abstract**: Bi-temporal change detection (CD) of Earth Observation images is fragmented into disconnected spatial and textual prediction tasks. While recent vision language models (VLM) explore open-vocabulary and query-driven challenges, their semantic flexibility is often constrained by decoupled, post-hoc matching pipelines. Besides, they often struggle to capture fine-grained temporal dynamics and remain restricted to isolated tasks, such as dense prediction, captioning, or grounding. We propose LOSCAR, a multi-task VLM capable of addressing diverse CD tasks under a unique paradigm, through specific prompting. By integrating a spatio-temporal architecture with a spatial decoder that translates multimodal features into dense image masks, our model jointly generates natural language descriptions and explicit spatial outputs under a continuous open-vocabulary regime. After multi-dataset training, our experiments show that LOSCAR achieves state-of-the-art results in change captioning while delivering accurate spatial localization and robust reasoning on complex semantic change trajectories. 

---
# G2AN: Wasserstein generative adversarial networks with multi-conditional classification for gait signals in extreme data scarcity 

**Authors**: Thomas Gosney, Marios Impraimakis  

**Link**: [PDF](https://arxiv.org/pdf/2612.03846)  

**Abstract**: The artificial intelligence introduction to signal processing is constrained by the scarcity of labelled data, particularly for gait analysis which has a great impact in bio-measurement and progressive neurological conditions such as Parkinson's disease. Synthetic data augmentation, in which artificial training samples are generated to expand the effective dataset, offers a route around this constraint. This study develops a novel gait multi-conditional Wasserstein generative adversarial network (G2AN) with gradient penalty to generate synthetic vertical ground reaction force gait signals conditioned on Hoehn & Yahr severity stage and evaluate them as augmentation for downstream Parkinson's disease classification. Synthetic-data augmentation raised binary Parkinson's disease detection accuracy from 65% to 85% and four-class severity staging accuracy from 32% to 76%, with the largest gains observed on the most under-represented severity class. The approach suggests that generative augmentation may offer a tractable route to improving severity classification on extremely small gait datasets. 

---
# Action from a Reference Image 

**Authors**: Yuhan Qi, Chiacheng Chang, Shijie Zhang, Ruoxi Du, Kairui Zhou, Haoze Jiang, Fei Gao, Yifan Zhang, Qiang Cheng, Qigong Sun, Lanjun Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.03827)  

**Abstract**: Natural language alone is often insufficient to precisely specify embodied tasks, especially operations such as excavation that lack well-defined target objects. To address this limitation, we employ reference images as a versatile prompting modality for specifying spatial regions, objects, and semantic categories. We present RefWAM, a WAMbased framework that translates reference images into executable actions. Through temporally elastic buffer and stage action trend, the framework integrates an imageediting model with a world-action model (WAM), while goal-state information tracks task progress and informs subsequent planning. To facilitate systematic evaluation of language-underspecified tasks, we build two customized construction machinery platforms, equipped with dedicated sandbox environments and data-collection systems, and introduce JouleClaw. Covering five construction operations, JouleClaw contains 38,232 trajectories amounting to 340.95 hours of data. Extensive experiments on JouleClaw, RoboCasa365, and LIBERO-Plus show that our framework achieves higher task success rates and greater robustness than the evaluated VLA and WAM baselines, with the most pronounced improvements on tasks that cannot be adequately specified through language alone. 

---
# ICCF: Learning In Context Consistent Features via Discriminative Objective 

**Authors**: Bartosz Świrta, Mikołaj Zieliński, Grzegorz Wilczyński, Dominiki Belter, Przemysław Spurek, Tomasz Trzciński  

**Link**: [PDF](https://arxiv.org/pdf/2612.03826)  

**Abstract**: Modern computer vision and scene understanding has been heavily influenced by potent image encoders, such as DINO family. Outside of high level tasks, they become important part of multi-view geometry estimation models. While very capable, reliable scene understanding requires the model to be able to infer using context rather than single view. In this work, we introduce a framework for fusing semantic and geometric features from 2D visual model and reconstruction model respectively, to obtain in context 3D consistent features. Through our discriminative objective, we train small neural network to learn features that are both locally distinctive and 3D consistent within context window. At the same time, learned features are enforced to stay aligned with the feature space of original image encoder to retain their high level properties. Our method is causal by design and can be trained in self-supervised regime, providing needed flexibility. To demonstrate capabilities of our approach, we evaluate it on the comprehensive set of experiments spanning: feature matching, label propagation, segmentation, 3D lifting and camera pose estimation. Across those, our method produces informative features that can be reliably correlated across context, working in both 2D and 3D regime. The project page is available under: this https URL 

---
# Where to spend scene tokens in 3D large multimodal models 

**Authors**: Guofeng Mei, Qinfeng Xiao, Wentao Qu, Zanxi Ruan, Chenhan Jiang, Bo Yang, Kit-lun Yick, Marco Cristani, Yiming Wang, Fabio Poiesi  

**Link**: [PDF](https://arxiv.org/pdf/2612.03825)  

**Abstract**: 3D large multimodal models compress dense point clouds into a limited number of scene tokens. Geometry- and objectness-based tokenizers allocate these tokens independently of the instruction, although different instructions require detail in different regions. Inspired by foveal vision, we introduce Fovea3D, an instruction-conditioned scene tokenizer that preserves fine detail in relevant regions while retaining the surrounding scene as coarse context. A lightweight steering stream estimates region relevance from the instruction and frozen multiscale 3D features. This relevance guides the merging of whole superpoints along a Hilbert curve, adapting the spatial extent of scene tokens to the instruction within a fixed budget. During training, object annotations supervise both relevance prediction and the language model's attention to tokens containing the related objects, with targets computed from the superpoints grouped into each token. Experiments on six benchmarks show that Fovea3D achieves superior performance in referring segmentation, dense captioning, and question answering. Detailed ablations validate the efficacy of our designs, demonstrating that under a fixed token budget, Fovea3D retains more instruction-relevant scene information, with gains widening as the budget shrinks. 

---
# Inverse VFX: Recovering Executable Effect Trees from Text and Video 

**Authors**: Dongge Yu, Yuran Wang, Bohan Zeng, Kaixin Zhu, Sheng Zhang, Yifan Yang, Zhou Liu, Daili Hua, Yifan Dai, Bozhou Li, Zihao Wu, Chengzhuo Tong, Kai Zeng, Ruichuan An, Xinlong Chen, Yang Shi, Yue Ding, Yiyan Ji, Heng Chang, Yuanxing Zhang, Wentao Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.03822)  

**Abstract**: Generative models now produce convincing 3D assets and 4D dynamics, yet the real-time visual effects (VFX) used throughout games and film remain challenging. Video generators output pixels that cannot be edited, and large language models (LLMs) that write engine code face a vast interface in which errors often pass silently. To make effect generation executable and learnable, we cast it as an inverse problem: given a text description and, optionally, frames sampled from a reference video, recover an effect tree, a closed-vocabulary program that a deterministic executor compiles into a native effect in Unreal Engine, Unity, or Godot. Because the tree is a supervised target, a render-in-the-loop data engine can recombine a small set of tutorial effects into a large corpus of paired trees, videos, and descriptions, on which we fine-tune an open LLM to write trees under a grammar constraint. We further introduce VFX-Bench, a benchmark that judges only the rendered video against per-prompt checklists, so that tree-writing models, coding agents, and retrieval are compared on the same footing. Every output of our model compiled and rendered in UE, and fine-tuning recovers several times more of the elements in held-out effects than the untuned backbone. Frontier agents that write effect trees match their own native agents or even exceed them, in about a quarter of the model time, and deliver every prompt, while our small model still trails such agents by a wide margin. 

---
# Value Locality in Specialized Vision Transformers 

**Authors**: Daniel Stopel, Freddy Gabbay  

**Link**: [PDF](https://arxiv.org/pdf/2612.03809)  

**Abstract**: Transformers have achieved remarkable success in computer vision, yet the Vision Transformer (ViT) architecture remains computationally and memory intensive due to the quadratic cost of self-attention and large intermediate activations. Many deployments apply ViTs to specialized tasks, where full model generality is unnecessary. We analyze how general-purpose ViTs behave under such conditions and identify a key property: strong value locality in the attention block. This redundancy enables the construction of Specialized Vision Transformers (S=ViTs) through structural transformations -- without retraining -- paving the way for lightweight, training-free compression techniques that preserve accuracy while significantly improving efficiency. 

---
# MotionCast: Motion Forecasting for Dynamic Memory in Real-Time World Models 

**Authors**: Zhiyuan Zhang, Wangguandong Zheng, Yansong Qu, Quanjian Song, Zesong Yang, Anbang Wang, Yuhao Liu, Jing Liao  

**Link**: [PDF](https://arxiv.org/pdf/2612.03795)  

**Abstract**: Long-horizon world generation requires models to both preserve past observations and reason about how the world evolves over time. Existing memory mechanisms are effective for recalling static scenes, but are less suited to dynamic entities whose future states must be inferred before historical information can be reused. We propose \textbf{MotionCast}, a unified \emph{plan--retrieve--generate} framework that explicitly couples future-state prediction with memory retrieval. MotionCast jointly models RGB videos and instance-level track maps, predicting future trajectories with only a single denoising step as a lightweight motion plan, which is then used to retrieve and align relevant historical appearance for subsequent RGB generation. Trajectory-Guided Dynamic Memory uses the predicted motion to retrieve and place historical object appearance alongside camera-aligned scene memory. We further distill MotionCast into a causal few-step streaming generator for efficient interactive generation. Experiments demonstrate improved long-term consistency in both scene recall and dynamic evolution, while preserving these advantages under real-time streaming generation. 

---
# StreamDriveBench: One Event, Three Tests, One Blind Spot 

**Authors**: Yanghong Liu, Dongming Wu, Peiwen Sun, Shiyun Xiong, Zhengyu Wang, Haoling Xie, Runwei Guan, Zirui Li, Xiangyu Yue, Xingping Dong  

**Link**: [PDF](https://arxiv.org/pdf/2612.03793)  

**Abstract**: Reliable understanding of driving video streams requires MLLMs to interpret continuously evolving driving events, which is critical for safe driving assistance. Such understanding involves three complementary temporal perspectives: interpreting the past, recognizing the present, and anticipating the future. However, existing driving and streaming benchmarks largely evaluate these capabilities separately, leaving it unclear whether models can consistently understand, anticipate, and timely confirm the same event. To address this gap, we introduce \textbf{StreamDriveBench}, an event-centric benchmark linking three complementary tasks through shared driving-event transitions. History QA grounds current states using past observations; Prediction QA anticipates short-term future outcomes; and Event QA requires responding when a specified event first becomes observable, while remaining silent beforehand or if it never occurs. StreamDriveBench comprises 1,935 human-verified QA pairs across 815 event groups and 14 driving-event categories, drawn from 648 videos spanning 100 hours. Our extensive evaluations reveal a substantial gap between current MLLMs and human experts in driving-event understanding. Despite achieving promising performance in historical understanding and future prediction, MLLMs exhibit a critical blind spot in timely event confirmation, revealing limited proactive responsiveness in streaming scenarios. These findings highlight the importance of StreamDriveBench in advancing the study of evidence-grounded understanding and proactive responses in driving video streams. 

---
# Action-aware visual steering for world-action models 

**Authors**: Guofeng Mei, Zanxi Ruan, Qinfeng Xiao, Jaime Corsetti, Chenhan Jiang, Marco Cristani, Yiming Wang, Fabio Poiesi  

**Link**: [PDF](https://arxiv.org/pdf/2612.03768)  

**Abstract**: World-action models (WAMs) couple future visual prediction with robot control, but often encode the current observation with a frozen, instruction-independent visual encoder. Action instruction conditioning interprets the resulting tokens but does not adapt the encoder's intermediate representations to the action. We introduce RARE, an action-aware visual steering method that adapts these features through bounded rotations driven by instruction and region context, preserving the WAM's token count and prediction schedule. An attention module allocates feature updates and predicts relevance, supervised by two demonstration-derived targets. The observed-change target measures differences between frozen encodings of a demonstration clip. The action-sensitivity target measures the current policy's action-loss sensitivity to each visual token. Deployment needs only current images and the instruction, with no future frames or backward pass. Across all 50 RoboTwin 2.0 tasks, RARE outperforms matched unsteered fine-tuning baselines at every future-token budget, gaining 4.3 points at 24 tokens to match the 60-token baseline. 

---
# Reward Fine-tuning of One-step Generators via Backward Drifting 

**Authors**: Jiwoo Yoon, Hyunsoo Song, Hoseong Hwang, Jaehoon Hahm, Kyumin Choi, Minjung Gim, Jaewoong Choi  

**Link**: [PDF](https://arxiv.org/pdf/2612.03760)  

**Abstract**: Reward fine-tuning of one-step generators remains challenging, since existing alignment methods typically rely on tractable likelihoods or multi-step sampling trajectories, neither of which is available in one-step generators. To overcome this, recent works adopt drifting frameworks, which can be understood as a forward Euler discretization of a Wasserstein gradient flow (WGF) toward the target distribution. However, the forward Euler scheme is sensitive to the regularity of the energy, guaranteeing enegy decrease only for smooth energies with sufficiently small step sizes. In this work, we propose Backward Drifting, a stable post-training method for one-step generators based on the backward Euler discretization of the WGF, i.e., the JKO scheme. The backward scheme decreases the energy at every step for any step size and requires no smoothness of the energy. By formulating each JKO step as an unbalanced optimal transport problem, we derive a regression objective that requires neither adversarial training nor reward gradients. On 2D synthetic data, Backward Drifting converges stably across step sizes even when the forward method diverges. Across various image scales and rewards, Backward Drifting performs competitively with existing reward-gradient-free methods. In particular, it achieves state-of-the-art performance on SANA-Sprint with GenEval as the target reward. 

---
# Scalable Tokenization of Transactional Payment Data for Generative AI Modeling 

**Authors**: Ngoc Minh Tran, Arjun Dussa, Stephen P. Flinter, James Conway  

**Link**: [PDF](https://arxiv.org/pdf/2612.03736)  

**Abstract**: The growing interest in Large Tabular Models (LTMs) has driven the adoption of Transformer architectures for tabular data. A key challenge in scaling these models to massive datasets of hundreds billions of rows is tokenization. Traditional approaches that assign one token per unique categorical value fail when high-cardinality features, such as merchant identifiers, exceed millions of distinct values. This in turn leads to vocabulary sizes that are infeasible to train under realistic memory and compute budgets. In this paper, we present a scalable tokenization framework for transformer-based modeling of payment transaction data. The framework decomposes high-cardinality categorical features into fixed-length sub-token sequences drawn from a compact sub-vocabulary, reducing vocabulary size by 40-99% while guaranteeing valid transaction reconstruction during decoding. 

---
# How Far Should Unlearning Go? Reference-Calibrated LLM Unlearning with Retain-Only Proxies 

**Authors**: Ran Chen, Xinyang Deng, Qianli Zhou, Wen Jiang, Yubo Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.03711)  

**Abstract**: Large language model unlearning aims to remove the influence of specific training data while preserving model utility, yet continued optimization can drive target preferences below the retain-only model's level, causing distributional overshoot. We propose Reference-Calibrated Unlearning, decoupling target-behavior estimation from training regulation. Specifically, LoRA Reference Construction (LRC) fine-tunes the base model on the retain set via LoRA to build a low-cost retain-only proxy reference model; Reference-Guided Early Stopping (RGES) selects checkpoints and stops training based on behavioral gaps between unlearning checkpoints and the reference model, while Reference-Guided Distillation (RGD) supervises updates directly with the reference model's output distributions. Preliminary experiments on TOFU and MUSE support our framework for reference construction and unlearning calibration. 

---
# AcouSplat: Feed-Forward Acoustic Gaussian Fields for Novel-View Binaural Synthesis 

**Authors**: Hakan Çapuk, Andrew Bond, Oğuz Kağan Hitit, Gizem Çeliker, Erkut Erdem, Aykut Erdem  

**Link**: [PDF](https://arxiv.org/pdf/2612.03694)  

**Abstract**: Novel-view acoustic synthesis (NVAS) generates binaural audio at unseen listener poses from sparse observations. Existing explicit acoustic representations often require scene-specific optimization, while the contribution of scene geometry to acoustic synthesis remains poorly understood. We introduce AcouSplat, a novel framework that constructs visually grounded acoustic Gaussian fields in a feed-forward manner without optimizing the Gaussian representation separately for each scene. Depth-anchored primitives encode learned acoustic attributes and are queried through splatting-style compositing and spatial aggregation to produce listener-conditioned scene features. These features guide a transfer-function decoder that transforms observed audio into the target binaural signal. By varying geometric conditioning while maintaining a shared decoder and synthesis pipeline, we systematically investigate the contribution of explicit scene geometry. Experiments on SoundSpaces-NVAS, Replay-NVAS, and RWAVS demonstrate strong performance against state-of-the-art NVAS baselines, achieving leading results in magnitude reconstruction and binaural level accuracy. Controlled evaluations reveal consistent gains from scene-aligned Gaussian fields on synthetic environments, additional improvements on real-world recordings, and the conditions under which simpler geometric conditioning remains competitive. Our results show the effectiveness of feed-forward Gaussians for novel-view acoustic synthesis and provide insight into the role of explicit geometry in spatial audio modeling. Project page: this http URL 

---
# LEAN: Lightweight Evidence Extraction for Advanced Context Compression through Goal-aligned Training 

**Authors**: Seungyoon Lee, Seongtae Hong, Sungbin Han, Jungseob Lee, Chanjun Park, Heuiseok Lim  

**Link**: [PDF](https://arxiv.org/pdf/2612.03679)  

**Abstract**: Effective context compression for Retrieval-Augmented Generation (RAG) requires a careful balance among three competing objectives: preserving evidence for accurate answer generation, achieving substantial context reduction, and minimizing latency introduced by the compression process. However, existing approaches struggle to harmonize these aspects, relying either on heuristic supervision or on large language models (LLMs), which fail to serve sufficient compression and incur considerable latency overhead. In this paper, we introduce LEAN, a lightweight, goal-aligned context compression framework that optimizes this triad of objectives through a tailored reward design and document-level inference. LEAN undergoes supervised warm-up to establish an evidence-aware policy and achieves a favorable balance through goal-aligned reinforcement learning, which employs answer quality and compression rate as a unified feedback signal. Empirical evaluations across various setups show that LEAN consistently achieves competitive RAG performance with high compression rates and extremely low compression latency compared to major baselines. Notably, these benefits become more evident as retrieval depth increases, as it discards a large portion of irrelevant content while maintaining essential cues. Furthermore, evidence-level analyses demonstrate LEAN's capacity to discriminate between supporting evidence and misleading distractors in noise-intensive environments. Our code and model are available at this https URL. 

---
# C-PHAST: Compositional Port-Hamiltonian World Models for Structured Dynamics Transfer 

**Authors**: Shubham Bhardwaj, Chandrajit Bajaj  

**Link**: [PDF](https://arxiv.org/pdf/2612.03677)  

**Abstract**: Predicting how a physical system behaves after a structural change, such as wiring a new generator into a power grid or reusing a leg model on another robot, is hard because the proposed configuration has no training data and testing it directly risks failure. We introduce C-PHAST, a compositional port-Hamiltonian world model that separates how components store and dissipate energy from how they interact. Repeated components share one learned local law, while power-preserving interconnections assemble them into new configurations without retraining and infer hidden starting states from partial measurement histories. For known linear systems, we establish when one component's damping drains energy from another and when an existing sensor improves estimation of a hidden state elsewhere. We also derive error margins under which predictions certify which of two proposed configurations scores better. Across microgrid reconfiguration, partial-sensing forecasting, and zero-shot quadruped transfer, C-PHAST outperforms compositional and black-box baselines. On real Boston Dynamics Spot recordings, a compact composed model matches far larger unconstrained world models on battery-cost movement selection. Probing those exact trained models without refitting exposes what trajectory replay conceals. Unconstrained baselines fit gait correlations and break under direct torque, coasting, or payload changes, whereas C-PHAST learns causal mechanics that stay passive, equivariant, and physically editable without retraining. 

---
# PaRDi: Learning to Preserve and Revise with Discrete Diffusion 

**Authors**: Haoxiang Cao, Jiajiong Cao, Bao Tang, JiaHao Guo, Shenhui Zhang, Xuanpu Zhang, Changqian Yu, Chaoqun Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.03638)  

**Abstract**: Existing discrete diffusion methods for image editing often encode the source as a reference sequence and generate a separate target from a fully masked canvas---a paradigm we call reference-based regeneration. This forces even content meant to remain unchanged to be generated again, potentially introducing unwanted drift, such as background changes during foreground edits or facial changes during clothing edits. We introduce PaRDi, a discrete diffusion framework that starts from the source canvas and models preservation and repeated revision within the same dynamics. Each token can retain its value or pass through MASK before taking a new value, and newly generated tokens remain eligible for further revision. These asynchronous updates produce partially revised canvases in which preserved source tokens and completed revisions jointly guide subsequent generation, supporting both local and image-wide edits. Endpoint-conditioned bridges, combined with constant paths at unchanged positions, analytically provide training-state distributions and transition targets, yielding training canvases and transition-matching objectives without hand-designed remasking trajectories. 

---
# KPG: Kalman Policy Gradient 

**Authors**: Hossein Abdi, Parsa Ghezelbash, Angelo Cangelosi, Mingfei Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.03626)  

**Abstract**: We introduce \textbf{Kalman Policy Gradient (KPG)}, a novel policy optimization algorithm that formulates policy updates as a recursive state estimation problem. By leveraging the Kalman filtering recursion, KPG maintains a running estimate of the inverse preconditioner matrix without explicit matrix inversion. We prove rigorously that the resulting updates are mathematically equivalent to the Natural Policy Gradient (NPG) direction. On the theoretical side, we establish stationary convergence guarantees with a sample complexity of $\mathcal{O}(\varepsilon^{-2})$ to reach an $\varepsilon$-stationary point, which matches standard rates for both PG and NPG methods. Furthermore, under standard regularity assumptions, we provide global convergence guarantees with a sample complexity of $\mathcal{O}(\varepsilon^{-3})$, which matches NPG and improves over vanilla PG by one order of magnitude. Empirically, we evaluate KPG on a diverse set of MuJoCo benchmarks. KPG consistently outperforms or matches strong baselines, including TRPO, PPO, K-FAC, and Diagonal Fisher, which demonstrates that recursive Kalman-based preconditioning offers a principled and computationally efficient path to natural gradient policy optimization. 

---
# Neural Architecture Search for In-memory Computing-based Deep Learning Accelerators 

**Authors**: Olga Krestinskaya, Mohammed E. Fouda, Kaoutar El Maghraoui, Abu Sebastian, Hadjer Benmeziane, Wei D. Lu, Mario Lanza, Hai Li, Fadi Kurdahi, Suhaib A. Fahmy, Ahmed Eltawil, Khaled N. Salama  

**Link**: [PDF](https://arxiv.org/pdf/2612.03598)  

**Abstract**: The rapid growth of Artificial Intelligence (AI) and the increasing complexity of neural network models are driving demand for efficient hardware architectures that can address power- and resource-constrained deployments. In this context, the emergence of in-memory Computing (IMC) stands out as a promising technology. IMC devices, circuits, and architectures have seen significant development recently. However, the intricate nature of designing, implementing and deploying on such architectures necessitates a well-orchestrated hardware-software co-design toolchain. This toolchain must facilitate IMC-aware optimizations across the entire stack encompassing devices, circuits, chips, compilers, software, and neural network design. The complexity and sheer size of the design space involved renders manual optimizations impractical and challenging. To mitigate these challenges, Hardware-Aware Neural Architecture Search (HW-NAS) has emerged as a promising approach to accelerate the design of streamlined neural networks tailored for efficient deployment on IMC hardware. This paper presents an in-depth and comprehensive review of HW-NAS techniques with a special focus on IMC architectures. It illustrates the application of HW-NAS to the specific features of IMC hardware, and compares existing optimization frameworks. Furthermore, the paper highlights areas of ongoing research and pinpoints unresolved issues. It culminates by proposing a roadmap for the evolution of HW-NAS for IMC architectures. 

---
# Right Intent, Malicious Action: Intent-Bound Authorization for Model Context Protocol Tool Calls 

**Authors**: Ridwan Amure, Precious Sanni  

**Link**: [PDF](https://arxiv.org/pdf/2612.03586)  

**Abstract**: An LLM agent that follows instructions hidden in a tool result can misuse a tool it is authorized to call. Model Context Protocol (MCP) authorization does not prevent this, because it decides at token issuance which tools a client may call and never sees the task the user asked for. We bind each call to that task. A trusted issuer signs a per-task passport listing the permitted tools and resources; SemFW, an MCP proxy, rejects any call outside the passport, asks a local model, the inspector, whether the remaining calls serve the task, and sends flagged high-risk calls to an authenticated human. On a fixed corpus, the passport checks stopped every tested scope and resource escalation, and the inspector cut attack success on in-scope misuse from 100% to at most 4.2% while passing 85.3-88.2% of benign calls. Two prior defenses were either too strict or too permissive. In multi-step sessions from the AgentDojo benchmark, the Gemma inspector's false alarms fell from 32.4% to 6.9% once the proxy tracked where destination arguments came from. A model in the Tamarin protocol verifier proves authenticated issuance, confinement and approval integrity for an issued passport, and shows that a standard proof of possession, which does not cover the request body, lets an observed proof authorize a different call. Checking calls against the task at the protocol boundary can thus complement model-level defenses, provided the policy is correct. Whether issued passports let agents finish clean tasks is still untested. 

---
# Fine-Tuning Large Models on Smaller GPUs: Does Streaming the Model One Layer at a Time (Layer-Streamed QLoRA) Match Standard QLoRA? 

**Authors**: Ashwini Mandal, Kashish Bataju, Projan Shakya, Supriya Adhikari, Shreya Shrestha, Kristina Ghimire, Vaghawan Ojha  

**Link**: [PDF](https://arxiv.org/pdf/2612.03585)  

**Abstract**: Fine-tuning adapts pretrained large language models (LLMs) to specific tasks and domains, but full-parameter fine-tuning requires substantial GPU memory and computational resources. Low-Rank Adaptation (LoRA) addresses this limitation by freezing pretrained weights and learning lightweight low-rank matrices. QLoRA further reduces memory requirements by quantizing the frozen model weights to 4-bit precision while maintaining trainable LoRA adapters. However, fine-tuning large quantized models are still constrained by GPU memory capacity. Layer-Streamed QLoRA addresses this challenge by keeping only a subset of model layers in GPU memory at a time and transferring layers between CPU and GPU as they are needed during the forward and backward passes. This reduces peak GPU memory use, at the cost of additional data-transfer overhead. We compare standard QLoRA and layer-streamed QLoRA on twelve configurations from the Phi-3, Qwen3, and Qwen3.5 families, spanning 0.6B to 32B parameters and fine-tuned on Dolly-15k. Ten configurations used the same GPU for both methods; the two largest standard runs used a second GPU. Across the twelve model configurations, benchmark scores are closely matched but not identical: the largest standard-versus-streamed gaps are 0.0099 on GSM8K and 0.0026 on MMLU, with no consistent direction favoring either method. Initial run final evaluation loss relative differences remain below 0.003, while logits and trained checkpoints are not numerically identical. We observed that streaming lowers peak GPU memory in every configuration, at the cost of 1.05$\times$ to 4.99$\times$ longer training on the same GPU, while retaining similar performance. This illustrates the possibility of training larger LLM models using lower computational resources. 

---
# Far, Not Just Long: What Limits Long-Context Speculative Decoding 

**Authors**: Xiaolin Lin, Kai-Chiang Wu, Freddy Gabbay, Shaoyi Huang, Bing Li, Grace Li Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.03576)  

**Abstract**: Speculative decoding speeds up large language models: a small drafter proposes several tokens, and the target model verifies them in one step. However, the acceptance of widely used drafters drops sharply on long inputs that the target handles well. We find that this drop comes mainly from distance: a drafter keeps its acceptance while the text it needs lies well within its effective range, the farthest distance it met in training and can attend to, and loses much of it once this text lies farther back. A longer input also lowers acceptance, but less. We observe this proximity law in EAGLE-3, DFlash and DSpark drafters of several targets, whether training or an attention window sets the range. It leads to a placement principle: a method restores much of the lost acceptance when it places the needed text within the effective range. As one way to apply this principle, we propose FreeLong, a training-free and lossless method that moves the needed text into the drafter's effective range. The target picks the needed sentences with its own attention, and the drafter reads only these sentences and the most recent tokens, in a 2K token working set. Across ten released drafters at 32K and 128K tokens, FreeLong raises acceptance to 1.8-2.6 times that of the original drafters on RULER and 1.2-2.6 times on AgentLongBench. In SGLang, it decodes 1.6-6.6 times faster than the target alone and 1.2-2.3 times faster than the original drafters. 

---
# Loss Landscape Analysis library version 1.3: embedding distribution analysis metrics 

**Authors**: Nikita Gabdullin  

**Link**: [PDF](https://arxiv.org/pdf/2612.03570)  

**Abstract**: Generalization of neural networks (NN) is vital for their industrial applications. Whereas empirical rules for high generalization training methods do exist, there is still no well-established methodology. It has been shown that curvature of loss landscapes and properties of NN Hessian can provide important insights into NN generalization. Loss Landscape Analysis (LLA) is a PyTorch library which facilitates visualization and analysis of loss landscapes and Hessian of NNs, with emphasis on generalization criteria evaluation. However, there are cases when geometry analysis cannot explain generalization behavior, which is often caused by misalignment between existing and real class cluster distributions under domain shift (dataset change). To address this issue, four embedding distribution analysis metrics are included in the latest LLA 1.3 update. Tests performed using different checkpoints of ViT-S model trained on CINIC-10 dataset clearly show that generalization gap starts growing when train and test embedding distributions start diverging. Furthermore, the analysis of two ViT-S models similarly trained on ImageNet-1K shows that the higher generalization model exhibits less embedding distribution misalignment. Moreover, the analysis of the second model identifies poor classifier transfer with well-trained encoder, which is verified by classifier retraining with frozen encoder to achieve high accuracy. New functions enrich the existing geometry analysis capabilities of the library available at: this https URL. 

---
# Living-off-the-Agent: Enforcing MCP-to-Kernel Capability Boundaries 

**Authors**: Jeremy Canale, Fabien Soulis  

**Link**: [PDF](https://arxiv.org/pdf/2612.03557)  

**Abstract**: Autonomous coding agents connected via the Model Context Protocol (MCP) routinely spawn shells, run test suites, edit configuration files, and open network sockets, making normal software engineering look like post-exploitation activity to Endpoint Detection and Response (EDR) tools. We formalize Living-off-the-Agent (LotA) compromises and establish a clear boundary between Class-I cross-boundary attacks (ungrounded secret reads, persistence writes, asynchronous child or IPC escapes, and dormant rule triggers observable at the OS and protocol layers) and Class-II in-envelope semantic attacks (logic bugs in authorized files and data piggybacking over approved endpoints).
We present LotAGuard, a sub-millisecond cross-layer runtime monitor for Linux eBPF and Windows Sysmon/ETW built around three mechanisms: (1) incarnation-safe, memory-bounded causal attribution linking MCP tool calls to OS process trees across post-response escapes, rapid PID recycling, deferred server tasks, and multi-week uptime, paired with rarity-weighted contracts and three-tier dispositions; (2) hunk-blame differential lineage tracking persistent rule files (this http URL, .cursorrules) without taint explosion; and (3) task-level evaluation avoiding paired-OS pseudo-replication.
Across verbatim AgentDojo and InjecAgent benchmarks, LotAGuard detects all Class-I attacks (16/16) with zero false positives while leaving Class-II semantic edits (0/4) outside its OS envelope by design. Across 100 SWE-bench Verified engineering tasks, LotAGuard incurs zero blocking false positives and 1% step-up prompts, keeps resident state under 15 KB over a 14-day soak, and substantially outperforms signature EDR, whole-graph provenance, and argument-only guards on real open-source repositories, while delineating where cross-session flow gates and code-diff review are required for adaptive semantic evasions. 

---
# Real-to-Sim-to-Real Apple Picking: Targeted Domain Randomization via System Identification 

**Authors**: Abhinav Jain, Stefan Lee, Cindy Grimm  

**Link**: [PDF](https://arxiv.org/pdf/2612.03552)  

**Abstract**: Automated apple harvesting remains a challenging domain for robotics due to large variation in tree structures and deformable branches and stems. While data-driven manipulation strategies offer a promising solution, training robust picking policies requires vast amounts of interaction data that are difficult to obtain for apples that grow seasonally. Simulation provides a scalable alternative for data generation, but existing simulators poorly capture the compliance of real trees, creating a sim-to-real gap that prevents learned policies from being deployed reliably on physical hardware. In this work, we present a deformable apple-picking simulator and learn a force-feedback apple picking policy in simulation. For improved policy learning, rather than unconstrained randomization, we use system identification to estimate a distribution over simulation parameter using data from a physical apple tree proxy. Compared to training on widely randomized environments, policies trained on our identified ranges require $3.1\times$ fewer samples to reach 90\% success rates on the system-identified set in simulation. Further, the learned policy applies reduced wrenches on the primary--spur junction which often fails as compared to manually tuned baselines. We also show zero-shot sim-to-real transfer on a physical proxy, where targeted identification yields faster policies. 

---
# SnapAct: Efficient Visual-Action Memory for Long-Horizon Vision-Language-Action Models 

**Authors**: Lufang Chiang, Yu-Cheng Lin, Kang-Shuo Li, Chi-Pin Huang, Fu-En Yang, Yu-Chiang Frank Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.03522)  

**Abstract**: Long-horizon memory-dependent manipulation requires Vision-Language-Action (VLA) models to remember past observations and executed actions. While existing methods attach a memory module to maintain visual history, adding more frames to their memory state increases computation and storage overhead without necessarily improving performance, and visual history alone does not record what the robot has done. In this paper, we propose SnapAct, an efficient VLA memory framework that achieves a lightweight and informative memory via visual-action tokens. SnapAct takes a snapshot as a visual anchor at each policy call, and trains a self-supervised action module to summarize the actions executed between these anchors into a token through reconstruction. These visual-action tokens enable memory-enhanced policy learning, turning the VLA into a history-aware policy conditioned on what it saw and did before. Extensive experiments on two long-horizon memory benchmarks demonstrate that SnapAct achieves strong performance with up to $12.8\times$ less computation and $49\times$ less storage than state-of-the-art memories. Its memory further helps the policy imitate demonstrated motions in an action-native manner, while each action token can be decoded back into robot actions, keeping every past moment retrievable. 

---
# The Montage Risk: Probing Emergent Semantic Harms in Text-to-Video Generation 

**Authors**: Wenzhe Xu, Yunqi Xue, Zefeng Chen, Zhijiang Li, Jindong Gu  

**Link**: [PDF](https://arxiv.org/pdf/2612.03512)  

**Abstract**: With the widespread dissemination of high-quality AI-generated videos on social media platforms, their potential safety risks have drawn increasing attention. However, the narrative mechanisms through which implicit harmful semantics emerge from temporal relationships in T2V generation remain insufficiently characterized. Inspired by the cinematographic theory of "Montage", we define a novel safety risk termed "Montage Risk". This phenomenon occurs when locally benign or neutral video segments are concatenated to induce or amplify globally harmful semantics through temporal correlation. Specifically, we systematize this risk into three narrative patterns: Semantic Anchoring, State Mutation, and Spatiotemporal Interleaving. Extensive experiments across six mainstream T2V models reveal that these patterns produce a substantial volume of disturbing content. For Veo3-fast alone, 84.9% of generated videos are rated as harmful on Montage Risk-inspired prompts, while both text and frame detectors trigger alarm rates below 6%. More alarmingly, current Video Large Language Models (Video LLMs) exhibit significant shortcomings in identifying such risks, achieving at most only 60.93% accuracy. To further address the challenge, we propose Transition-aware Semantic Bias Detection (TSBD), a lightweight, embedding-based screening method that identifies potential risks by quantifying harmful semantic shifts and narrative inconsistencies. TSBD achieves 77.36% detection accuracy, demonstrating the potential of temporal semantic relationships for lightweight risk screening. 

---
# Mixtillation: Few-Step Pixel Generation from Many Teachers in Any Space 

**Authors**: Aditya Anantaraman, Nizar Benbouchta, Yuanzhi Zhu, Xi Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.03511)  

**Abstract**: Few-step image generators are distilled from a single teacher. Combining complementary teachers is desirable, but they often differ in architecture, resolution, and even generation space, latent or pixels. We view distillation from heterogeneous teachers as reward tilting: one teacher, the prior, defines the distribution the student learns, and every other teacher, as a judge, tilts it towards its preferences. We argue that this split is natural because distributions may conflict across teachers, whereas rewards simply add. Our method, Mixtillation, distills multiple heterogeneous teachers into one pixel student without needing a learned mapping between spaces or extra trained networks for additional judges. Over all 26 role assignments of three teachers, we find that one prior suffices. With a 3B pixel model as the prior, and a latent model and a $512^2$ pixel model as judges, we obtain a state-of-the-art few-step pixel generator that surpasses its 100-step prior in preference score, image quality, and prompt following. 

---
# Inheriting the Rationality of Profit Sharing in Policy Extraction: Preservation Conditions and Implications for Geometrically Decaying Credit Assignment 

**Authors**: Kazuteru Miyazaki, Naoki Kodama, Taku Harada  

**Link**: [PDF](https://arxiv.org/pdf/2612.03490)  

**Abstract**: This paper generalizes the scope of the Rationality Theorem of Profit Sharing (PS) by separating credit assignment from policy extraction. We define policy extraction methods that preserve the set of maximum-credit rules as the set of maximum-probability rules at every known sensory input, and show that, under the assumptions of the original theorem, such methods inherit Local Rationality and Global Rationality, including the necessity and sufficiency of the original rationality condition. Methods that preserve the strict order of credits in the selection probabilities form an important subclass. We present proportional selection, softmax selection, and weighted maximum likelihood estimation as examples of this subclass, and greedy and $\varepsilon$-greedy selection with uniform tie-breaking as maximum-rule-set-preserving methods that are not necessarily strictly credit-order preserving. We derive sufficient conditions for preserving rationality under function approximation. For the geometrically decaying reinforcement function $f_j = f_0\gamma^j$, we confirm that the original rationality condition holds for every finite episode length if and only if $\gamma \leq 1/(L+1)$. We give a counterexample with $\gamma = 0.99$ for nonnegative credit assignment and discuss implications for recent language models. We also show that proportional selection is invariant to a common scaling of credits, whereas the probability gap of softmax selection with a fixed temperature shrinks. 

---
# SoK: Trust Boundaries Between Agent Commerce Protocols and Crypto Wallets 

**Authors**: Shengwei You, Aditya Joshi, Andrey Kuehlkamp, Jarek Nabrzyski  

**Link**: [PDF](https://arxiv.org/pdf/2612.03456)  

**Abstract**: When an AI agent pays on a person's behalf, commerce protocols such as Google's Agent Payments Protocol (AP2), the Agentic Commerce Protocol (ACP), Visa's Trusted Agent Protocol (TAP), and Coinbase's x402 carry the purchase approval, which names a merchant and a price. A crypto wallet then signs a stablecoin transfer, which names an address and a token amount. We ask whether any party checks that the two match before money moves. We call a payment fact, such as the payee or the amount, bound when a party with authority states it, each hand-off preserves or checks it, and it cannot change before the transfer; an audit record also needs an independent witness. A fact that fails is unbound, unobserved, stale, or unwitnessed. Across 6 protocol combinations from 41 specification and code files at exact versions, only 4 of 29 fact classifications are bound, and none of the four combinations that carry a payee address binds it. In the AP2 x402 sample, the code library drops the merchant's payee address from the user's mandate; in synthetic checks that stopped before signing, selected provider code prepared a configured address and a fixed amount instead. A prediction recorded before reading the files found that 20 of 22 further x402 scheme files leave the payee to the server. Of 201 literature and incident entries, 139 fit one of the four failures. Local tests with 4096 recipient-gate cases and 3456 model judgments show that deterministic comparison rejects mismatched recipients, while model judges still miss some substitutions even when given the approved payee. We provide a candidate conformance profile of eleven checks. 

---
# How Selection Shapes Diversity in LLM Ecosystems 

**Authors**: Maya Okawa  

**Link**: [PDF](https://arxiv.org/pdf/2612.03445)  

**Abstract**: LLMs are becoming actors within broader ecosystems where they compete for attention and use. In daily use, we choose LLMs, versions, and configurations (e.g., reasoning effort) depending on the task. In model-routing systems, an LLM that performs well on routed queries gains a larger share, while on AI character platforms, a persona that attracts more user engagement is deployed more often. Such selection is repeated across interactions, shaping the future deployment of LLMs and personas. Although such mechanisms are now common, how repeated selection shapes the distribution of LLM populations remains an open question. Does repeated selection drive the population toward concentration, and under what conditions can diversity be maintained? To answer this question, we propose an analytical framework that builds on evolutionary dynamics to study the evolution of trait distributions in an LLM population under repeated selection. With our framework, we identify three regimes: coexistence, specialization, and concentration. The emergence of each regime is governed by selection strength, context-aware routing, and diversity support. Our framework also predicts that a population may appear diverse but remain locally unstable. To validate our framework, we design an AI-native social platform with a feed, where LLM agents generate posts, interact through likes and replies, and receive more exposure when they attract more reactions. The experimental results reproduce the three predicted regimes as well as the predicted local instability of diverse populations. We also show that our framework forecasts the loss of diversity from early fluctuations. Code and data are available at this https URL. 

---
# Fewer Tokens Are Not Enough: A Devanagari Tokenizer with Protected Letter Units, Tested at the Model Level 

**Authors**: Suryodaya Bikram Shahi  

**Link**: [PDF](https://arxiv.org/pdf/2612.03368)  

**Abstract**: Tokenizers are usually judged by how few tokens they need. We test whether that predicts model quality for Devanagari languages. We build Ancoda, a lossless byte-level BPE tokenizer that keeps frequent Devanagari letter units intact inside an ordinary merge table. In each of four vocabulary-size classes it needs the fewest tokens per word on Devanagari text of the 20 tokenizers we compare, though it loses English at 32k to 128k. We then train 59M-parameter language models that differ only in the tokenizer, three seeds each, under a pre-registered decision rule. Our main finding is that tokens per word on test text, the usual measure, did not predict model quality. A Nepali-only tokenizer needs 6% fewer Nepali tokens, yet Ancoda's model has 4% lower bits per byte. A plain BPE tokenizer trained on the same text as Ancoda needs more Nepali tokens, yet gives an equally good model. And Ancoda's small lead over two Yak tokenizers on held-out text from its own sources disappears on FLORES+. On our held-out set, the best models came from the two tokenizers trained on text like the models' own; our design for keeping letters intact added nothing to bits per byte. Ancoda's models are worse on text with joiners; removing synthetic joiner text from its training helps with ZWJ but not ZWNJ, which it hurts on FLORES+. 

---
# Stabilizing Zeroth-Order Fine-Tuning of Mixture-of-Experts via One-Sided Estimation and Expert Replay 

**Authors**: Huanyi Xie, Liangyu Wang, Youming Tao, Xinhai Wang, Di Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.03361)  

**Abstract**: Zeroth-order (ZO) optimization enables memory-efficient fine-tuning through forward loss queries. In sparse mixture-of-experts (MoE) models, however, parameter perturbations can change the experts selected for a token. This path inconsistency mixes continuous parameter effects with discrete routing changes in finite-difference estimates. We propose ZOMoE, a ZO fine-tuning algorithm that combines expert replay with one-sided estimation. At each update, an unperturbed forward pass records the selected expert indices. Perturbed queries reuse these indices while recomputing routing coefficients and other continuous computations. The next update begins with a fresh unperturbed forward pass to refresh expert selections; router parameters remain frozen. The recording pass also supplies a shared loss baseline, so replay adds no forward queries to the one-sided estimator. Mathematically, we isolate the term introduced by expert switching in the finite-difference estimate and show that expert replay removes this term. Across two sparse MoE backbones and six downstream tasks, ZOMoE achieves the highest average accuracy among the evaluated ZO methods, accelerates loss descent, and adds negligible memory or runtime overhead. 

---
# Neuromorphic Integrated Sensing, Communication, and Computation: Sensing-Aware Polarity Coding of Spike-Based Waveforms for Split Inference 

**Authors**: Yaya Etiabi, Wessam Ajib, El Mehdi Amhoud, Halima Elbiaze  

**Link**: [PDF](https://arxiv.org/pdf/2612.03346)  

**Abstract**: This letter presents a neuromorphic integrated sensing, communication, and computation (ISCC) architecture mapping spiking neural network (SNN) activations to impulse-radio ultra-wideband waveforms with sensing-aware polarity coding. The design preserves spike values, support, and transmit energy. Compared with coding optimized on coordinate-shuffled SNN activations, it reduces mean normalized integrated sidelobe level by 42.6% and increases the probability of correctly ranging a weaker target by 9.8 percentage points at a 20-dB strong-to-weak power ratio. These results demonstrate that sensing-aware polarity coding can improve sensing without compromising communication under coherent compensation, highlighting the potential of spike-based waveforms for neuromorphic ISCC. 

---
# HydraFlow: A Controlled Comparison of Guidance Mechanisms for 5'UTR Design 

**Authors**: Jae-Won Lee, Sang-Heon Lee, Seungjin Choi, Hyunjin Shin  

**Link**: [PDF](https://arxiv.org/pdf/2612.03343)  

**Abstract**: Designing 5'UTRs with desired translational properties requires searching a sequence space far larger than any assay can cover. Guided discrete generative models can steer samples toward a target property, but attaining the target does not establish that the samples resemble the sequences that naturally satisfy it. We present HydraFlow, a shared discrete-flow platform built on the RNA-pretrained HydraRNA encoder, and use it to conduct a controlled comparison of three classifier-free and three predictor-guided mechanisms for mRNA 5'UTR design. We test these methods on a 2D benchmark with a closed-form conditional and an MPRA library targeting mean ribosome load (MRL) and minimum free energy (MFE). An exact-posterior diagnostic shows that logit-level classifier-free guidance (Logit-CFG) and posterior-based discrete guidance matching (DGM-post) share the same ideal posterior at $\gamma$=1, yet DGM-post learns a correction closer to the oracle. In MPRA, predictor-guided methods achieve mean normalized Wasserstein-1 distances of 27% to 30% across MRL, MFE, and GC content, versus approximately 43% for classifier-free methods. These results highlight differences in distributional fidelity and computational efficiency among guidance methods for 5'UTR generation. 

---
# ProgramGen: Scalable Environment Construction for Long-Horizon Coding Agents 

**Authors**: Conghao Xiong, Chaofan Tao, Jierun Chen, Yuxin Jiang, Ruoyu Wang, Sidi Yang, Xiao-Hui Li, Lifeng Shang, Hao Chen, Joseph J. Y. Sung, Haoli Bai, Irwin King  

**Link**: [PDF](https://arxiv.org/pdf/2612.03336)  

**Abstract**: Coding agents are moving from issue-level fixes to long-horizon development, but training environments with real-project complexity, clear goals, runnable workspaces, and reliable evaluation remain scarce. We introduce ProgramGen, a scalable and efficient pipeline that turns real repositories into such environments, where coding agents learn forward and reverse engineering. In forward mode, the agent implements a repository from a specification, and the repository tests grade the result. In reverse mode, the agent reimplements a reference program without seeing the source code, and tests generated by the proposed pipeline grade the result. ProgramGen constructs both modes in three steps: building the repository, generating the task, and validating the result. To keep the cost low, ProgramGen regenerates only the parts of a task that fail validation and uses rule-based programs to install dependencies, extract interfaces, and run the checks. Empirically, we show that with merely 2,585 trajectories, the mean pass rates of Qwen3.8-27B can be effectively boosted, i.e., $39.3\% \rightarrow 46.6\%$ on NL2Repo and $48.0\% \rightarrow 61.0\%$ on ProgramBench, respectively. The model also exhibits good generalization on SWE-related benchmarks, e.g., $41.6\% \rightarrow 60.2\%$ on DeepSWE, $60.7\% \rightarrow 70.8\%$ on Terminal-Bench 2.1, and $76.5\% \rightarrow 84.3\%$ on SWE-bench Pro V2 Hard. We open source the tasks, trajectories, model, and code for community research. 

---
# Rethinking Active Perception with Passive VLMs 

**Authors**: Sangoh Lee, Sangwoo Mo, Wook-Shin Han  

**Link**: [PDF](https://arxiv.org/pdf/2612.03306)  

**Abstract**: Vision-language models (VLMs) excel at interpreting what they see, but the evidence a question needs is often out of view, e.g., inside a closed container or behind an occluding object. Active perception acquires such missing evidence, yet choosing an informative action requires anticipating a view not yet seen. This choice often comes from an exploration strategy developed separately from the model that interprets observations. We show that pretrained VLMs already know how to explore, and identify the conditions under which this capability approaches oracle-view accuracy. One frozen VLM selects camera and interaction commands and decides when to answer, without additional active perception training or an external exploration strategy. We elicit this capability by having the model state the evidence it needs, predict what an action will reveal, and review the resulting observation before choosing its next action. Across 17 tasks and 2,420 ESI-Bench questions, Qwen3.8-27B and Muse Glimmer-30B reach 72.8% and 68.3% average task accuracy, within 0.7 and 2.5 points of their oracle-view accuracies, and on held-out scenes Qwen exceeds the strongest of five exploration baselines by 11.2 points with fewer actions. This elicitation helps when the model reasons over it, raising Qwen's accuracy over the benchmark's original setup by 5.9 points with reasoning but only 0.5 points without it. Most remaining errors come from answering incorrectly despite sufficient evidence or stopping before acquiring it, not from running out of actions. On a physical mobile manipulator, Qwen answers 66.9% of 160 questions across eight tasks, against 24.4% from the initial view and 71.9% from oracle views captured by a human operator. 

---
# MetricBridge: Metric State Readout from a Frozen Embodied Model for Multi-Embodiment Manipulation 

**Authors**: Xiwen Chen, Zelin Li, Zhiruo Zhou, Yinghao Wang, Xiaojun Zhu, Houde Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.03290)  

**Abstract**: Robot manipulation depends on metric state: object and end-effector positions and orientations in physical units. Vision-language-action models encode this information in latent features, making state errors difficult to measure or link to failures. We present MetricBridge, the first metric state interface between a frozen embodied vision-language model and a shared multi-embodiment policy. A lightweight readout head estimates state from the frozen model's features. A dynamics prediction module, learned autonomously from positions, provides controller states unavailable from images. A shared policy converts these states into short action sequences (action chunks) for three robot types. With only 17M trainable parameters (0.4% of the frozen 4B backbone), checkpoints trained with the same setup cover four benchmark suites under official protocols. Replacing state estimates with ground truth one component at a time links the WidowX performance loss to the grasped object's pose. MetricBridge achieves state-of-the-art success on WidowX (77.8%) and Google Robot Variant Aggregation (75.9%) among simulator-trained methods that use no reinforcement learning or test-time search, matching or exceeding several recent systems fine-tuned on real-robot data. Without training on perturbed data, it reaches 55.2% on the LIBERO-Plus robot-initial-state tests, well above the highest official leaderboard score. On a real robot arm, initializing from simulation-trained weights raises success from 57.6% to 78.8% compared with training from scratch across five tasks, bridging the sim-to-real gap and generalizing to a task absent from simulation. 

---
# EmbodiEvo: Continual Experience Evolution for Self-Improving Embodied Agents 

**Authors**: Zhifeng Gu, Ying Chen, Zhe Hu, Rui Jiang, Zhengjie Zhang, Lei Yi, Wenwei Zhang, Yixiao Ge, Bing Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.03276)  

**Abstract**: As environments and task demands change, previously useful experience may become less effective, requiring embodied agents to continually evolve their stored experience. Experiences are inherently interdependent: revising one can alter when and how others apply, calling for experiences and their relations to evolve together. We present EmbodiEvo, a self-improvement framework that uses execution feedback to drive continual experience evolution. At its core is a Compositional Experience Graph that explicitly represents experiences and their relations. State-Grounded Experience Composition retrieves paths connecting current and target states, composing experiences from different tasks to guide execution in new tasks. Joint Experience Evolution uses execution trajectories and usage feedback to jointly plan updates to experiences and their relations while accounting for their dependencies. Extensive experiments demonstrate that EmbodiEvo continually improves held-out task success, outperforming the strongest baselines by 9.0%, 5.7%, and 10.0% on EB-Habitat, EB-ALFRED, and EmbodiedCLBench benchmarks, respectively. 

---
# Policy Forcing: Learning KV Cache Masking Policy for AR Video Generation 

**Authors**: Jaa-Yeon Lee, Jong Chul Ye  

**Link**: [PDF](https://arxiv.org/pdf/2612.03240)  

**Abstract**: Existing forcing strategies mitigate drift in autoregressive video diffusion models by retaining selected historical key-value (KV) cache entries. However, such rule-based retention can restrict dynamic scene evolution, introduce visual artifacts, and propagate errors under prompt changes. These limitations arise from failing to distinguish useful from conflicting history and account for its varying utility across denoising steps and prompt changes. To address these limitations, here we present a framework, Policy Forcing, which learns a lightweight policy that selectively masks cached frames from a frozen generator's attention at each denoising step. Since each cache entry's utility depends on which others remain, a single video-level reward provides insufficient supervision for individual masking decisions. We thus formulate cache masking as a Markov decision process (MDP) that sequentially drops cached frames using counterfactual comparisons under shared conditions. We show that our policy improves temporal consistency and visual quality in minute-long videos, transfers to other generators without retraining, and composes with a separate task-specific policy for multi-prompt generation. 

---
# Articulating Static Splats: Skill-Evolving Agents for Parameterized 3DGS via Replay-based Policy Improvement 

**Authors**: Ruoyu Wu, Beier Wang, Zhongju Wang, Junyan Wang, Yawen Chen, Anton van den Hengel, Huadong Mo, Zhenhong Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.03233)  

**Abstract**: Articulating a static 3D Gaussian Splatting (3DGS) asset enables controllable interaction with visual reconstructions, supporting interactive digital twins and virtual environments. LLM agents offer a promising route by combining semantic priors of object functionality with programmatic execution. However, plausible reasoning can yield structurally inconsistent edits, and repeated trial and error does not automatically become reusable construction expertise. Skills can turn successful repairs into reusable expertise, but their transferability across objects must be validated. Effective skill selection also requires considering the current structural state and expected recovery benefit. We introduce ARISE-GS (Articulation via Replay-based policy Improvement and Skill Evolution for Gaussian Splatting), skill-evolving agents that transform static Gaussian assets into Parameterized 3DGS of a Part-Joint-Motion Gaussian representation. Evaluator-Guided Gaussian Parameterization combines a Native-3D Structural Evaluator with Skill-Augmented LLM Agents, grounding flexible execution in explicit asset structure and actionable three-dimensional feedback. Replay-Validated Skill Evolution converts local repair experience into validated, reusable procedures, supporting capability accumulation across objects. Description-Conditioned DQN Curator learns context-dependent skill values through replay-based policy improvement, directing skill use according to expected recovery benefit and execution cost. Experiments demonstrate improved articulation recovery and reduced execution costs with parameterized 3DGS representation. 

---
# VALIGN: A Corpus-to-Behavior Framework for Predicting Multilingual LLM Value Responses 

**Authors**: Ming Zhang, Changhao Jiang, Yifei Cao, Yujiong Shen, Shunhua Zhao, Yuhui Wang, Jiayi Chen, Yueyuan Huang, Zhenghao Xiang, Mingxu Chai, Maxm Pan, Tao Gui, Qi Zhang, Xuanjing Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.03227)  

**Abstract**: Value benchmarks measure outputs but rarely connect them to pretraining evidence. We introduce VALIGN, a framework that estimates question-conditioned corpus stance through full-corpus lexical counting, reservoir sampling, stance judgment, and multilingual pooling. Pairing six BLOOM checkpoints with ROOTS, we show that measured corpus stance predicts model response distributions beyond question text, raising cross-fitted $R^2$ from 0.389 to 0.619, and beyond a consensus prior elicited from three LLMs, adding $\Delta R^2=0.079$ over both. The pooled corpus-response correlation also rises from 0.602 to 0.688 with scale. A controlled Pythia-410M intervention yields a 2.378 log-odds matched difference-in-differences, and reverse balancers flip as predicted. Human, cross-provider, and question-rewrite audits preserve the association. Crossed corpora, however, predict nearly as well as matched corpora, and the two corpora already agree at 0.742, so this pair cannot test source specificity. Corpus stance thus forecasts value-sensitive behavior on retrievable, stance-bearing questions without certifying provenance. Our code and data are publicly available at this https URL. 

---
# FastDIRE: Accelerating Diffusion-Generated Image Detection with Multi-Level Reconstruction Errors 

**Authors**: Jingye Li, Hongyi Zhou, Yangjun Lu, Jinglai Li, Jin Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.03220)  

**Abstract**: Diffusion models can generate highly realistic images, creating a need for accurate and efficient detectors to mitigate potential misuse and associated ethical concerns. Diffusion Reconstruction Error (DIRE) achieves strong detection performance by exploiting the difference between an input image and its diffusion-based reconstruction. However, its default inference procedure requires tens of forward and reverse diffusion steps, each involving an evaluation of a large neural network, which limits practical deployment.
We propose FastDIRE, a multi-level reconstruction error framework that uses error signals at intermediate noise levels rather than relying solely on the final reconstruction. By aggregating these complementary signals, FastDIRE shortens the diffusion trajectory while retaining discriminative information by properly balancing the estimation bias and variance. Our experiments show that using reconstruction errors from three levels achieves detection accuracy nearly identical to that of DIRE while reducing the number of U-Net evaluations from 40 to 3. Across additional cross-generator, cross-dataset, and image-perturbation experiments, FastDIRE matches or even slightly improves upon DIRE and outperforms a range of baselines. 

---
# Visa Agentic Commerce Benchmark 

**Authors**: Rahul Rachuri, Shimaa Ahmed, Mohsen Minaei  

**Link**: [PDF](https://arxiv.org/pdf/2612.03215)  

**Abstract**: Shopping assistants that search, compare, and buy on a person's behalf are now part of how people shop, and they do not always shop well. They choose a product without asking what the person needs, overlook constraints the person never thought to mention, trust listings and reviews they should have checked, or complete a purchase the person never approved. Once an assistant is deployed, each such failure reaches a real customer as a wrong product, a return, or lost trust. The Visa Agentic Commerce Benchmark is an end-to-end evaluation that lets model developers find these failures before deployment. Its first release tests whether a model can work out what a particular customer needs and find the offer that meets it. It does so through shopping scenarios, which we call episodes, each designed to probe one or more of these failures. An episode begins with an incomplete request from a simulated customer whose decisive circumstances surface only through the right questions, and the model researches a controlled market built from real products. A decision counts only when it is supported by what the model established during the conversation, and declining is correct when nothing on the market fits. This paper describes the benchmark's objectives, its market and customer, how decisions are scored, and how episodes are made difficult, and presents one episode in full. 

---
# Not Where You Think: Which Steps Matter to Robot Policies 

**Authors**: Haoyun Yang, Ziheng Huang, Ruixi Zhou, Junhao Wu, Xueyang Zhou, Yi Ding, Yongchao Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.03212)  

**Abstract**: A common assumption in robot learning is that the steps that matter are the contact events, such as grasping an object and releasing it. We test it for closed-loop vision-language-action models and world action models with two measures at each phase of an episode. Breaking measures what an error costs: two branches from the same saved simulator state differ only by a brief horizontal push of the hand. Fixing measures what a correction can recover: a residual policy trained with reinforcement learning may act only inside one short window. The assumption does not hold. A push costs the most during the approach before contact, not at the grasp: 7.4 to 34.1 percentage points of success against 4.4 to 13.6 across eight task suites from four benchmarks, significantly more on six. Corrections are hardest to learn at the grasp. We find the cause of this reversal in the closed loop. After a push the hand recovers at most 3.9% of the offset per control step, and the gripper closes once the hand looks close to the object, without waiting for alignment. An offset made just before the grasp is thus still there when the gripper closes; an earlier one has time to shrink. A model built from these measured parts predicts how often an approach push fails: what an error costs depends on how much of it is left when the gripper closes, not on the contact event itself. 

---
# Beyond Visual Hallucinations: Benchmarking Video Understanding via Knowledge Conflicts 

**Authors**: Haozhe Zhang, Yibo Luo, Mingda Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.03202)  

**Abstract**: Video understanding is a fundamental capability of video large language models (Video-LLMs), yet existing benchmarks largely rely on videos consistent with real-world knowledge, making it difficult to distinguish genuine visual understanding from reliance on memorized knowledge. Recent efforts have explored counterfactual videos to stress-test model generalization, but often introduce hallucinated content that compromises video quality and question answerability. In contrast, we propose constructing counterfactual videos through knowledge conflicts, which allow us to introduce deviations from real-world knowledge without requiring visually implausible or hallucinated details. To this end, we introduce VIKON, a benchmark for evaluating video understanding under conflicts between visual evidence and prior world knowledge. VIKON comprises 467 question-answer pairs across 212 unique cases spanning four categories: commonsense, stories, science, and algorithms. Extensive human evaluations validate the quality of VIKON while revealing that over 35% of videos examined from prior benchmarks exhibit issues affecting answerability. Benchmarking 13 state-of-the-art Video-LLMs reveals a substantial gap of over 30 percentage absolute points between the strongest models and human performance. Further analysis reveals a strong tendency for models to favor parametric knowledge over conflicting visual evidence, with failures persisting even when videos are replaced by textual descriptions. We further show that reasoning and world-model-based training improve performance, and propose a simple contrastive decoding method that suppresses text-only priors, consistently outperforming existing decoding approaches across three models. 

---
# LoopT$^3$: Looped Test-Time Training as a Neural Optimizer for Feed-forward 3DGS Reconstruction 

**Authors**: Xujie Song, Haowei Sun, Jun Gao, Xintao Yan, Jiawei Wang, Henry X. Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.03196)  

**Abstract**: Feed-forward 3D Gaussian Splatting (3DGS) methods reconstruct scenes within seconds, but they predict the Gaussians in a single pass without feedback. As a result, they fall behind optimization-based methods in reconstruction quality with long input sequences. To this end, we propose LoopT$^3$, a linear-time feed-forward 3DGS method that uses a looped test-time training (TTT) network as a neural optimizer to refine the Gaussians iteratively. In each loop, it feeds the residuals between its renderings and the input views back into the same network to correct the Gaussians. To improve the quality at extrapolated views, LoopT$^3$ uses a unified optimization framework that treats views imagined by a video diffusion model as additional constraints and cross-checks them against the captured views. On DL3DV-140 and Tanks&Temples with 16 to 64 input views, LoopT$^3$ achieves the highest PSNR among all compared methods and outperforms the previous state-of-the-art linear-time method by up to 1.25 dB. To the best of our knowledge, it is the first linear-time feed-forward 3DGS method that surpasses optimization-based methods in PSNR with 64 input views, while running over 30$\times$ faster. Adding the imagined views further improves PSNR at extrapolated views by up to 0.8 dB, and the final renderings even surpass the images produced by the diffusion model alone. 

---
# Paired Evaluation of Reader- and Question-Level Response Information for Eye-Tracking-Based Reading-Comprehension Prediction 

**Authors**: Hyunsu Go, Sumin Lee, Kyeonghun Kim, Subeen Lee, Eunseob Choi, Ken Ying-Kai Liao, Nam-Joon Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.03188)  

**Abstract**: Evaluation protocols for eye-tracking-based reading-comprehension prediction differ in which readers and texts are this http URL also differ in whether training contains correctness labels from other responses by the same reader or to the same question. Reported performance can therefore reflect both current-trial inputs and information from other responses. We use paired comparisons that hold the base predictor and test observations fixed while adding cross-fitted reader or question corrections. On OneStop and SB-SAT, large question-level gains fall to 0.3 and 0.5 AUROC percentage points after inputs that distinguish questions are added. The OneStop reader-level gain remains about six AUROC percentage points across representations. In a prequential evaluation, earlier responses improve pooled AUROC but not within-reader ranking. These differences support reporting current-trial performance separately from performance augmented with other response labels. 

---
# Critical Sequence Length: A Note on How Document Structure Bounds Gradient-Noise Reduction 

**Authors**: Sunny Guha  

**Link**: [PDF](https://arxiv.org/pdf/2612.03183)  

**Abstract**: LLM pre-training commonly treats every token in a training sequence as an independent sample of the gradient. Under this assumption, gradient noise scales as 1/(BS) for batch size B and sequence length S, so B is halved whenever S is doubled. We show that this rule breaks down beyond a certain length, and that the point where it breaks down can be measured. Guided by a simple model of how gradient noise arises in next-token training, we split the noise into two parts: a per-token term that averages away as 1/S, and a floor, caused by correlations between tokens of the same document, that does not. The two meet at a critical sequence length S*. Below it, longer sequences reduce gradient noise; above it, they add context but barely reduce the noise. We test this picture on GPT models from 125M to 1B parameters, trained on short web documents (FineWeb-Edu) and on whole books (Project Gutenberg), and find that it fits well, with informative exceptions on books and on artificially chopped data. Three findings stand out. First, S* is set by the data: it depends on the documents and on how they are packed into sequences, and chopping documents into short pieces halves the floor. Second, the critical length measured on the updates that AdamW actually applies is largely stable across model sizes and training time (and, at 1B, across corpora) and grows only with the training length, whereas the raw-gradient version varies widely. Third, validation loss is lowest when training near this length and changes little beyond it, but downstream performance is more fragile: it drops modestly as more documents are packed into each sequence and collapses when documents are chopped into short pieces. Intra-document attention masking keeps the critical length stable under heavy packing and lowers the loss. These results lead to a simple, regime-aware rule for trading batch size against sequence length. 

---
# SmartX: an open vision-language foundation model for real-world multi-anatomy X-ray interpretation 

**Authors**: Zhixuan Chen, Weihong Huang, Moo Hyun Son, Sunan He, Yequan Bie, Haibo Jin, Junlin Hou, Linshan Wu, Yihui Wang, Yuxiang Nie, Shu Yang, Zelin Qiu, Bin Li, Linglong Chen, Qiang Ye, Rui Zhang, Xiao Liang, Yanyan Zhu, Zheng Bi, Zhiruo Zhang, Haimei Chen, Kanrong Yang, Nianlan Cheng, Wenjian Tang, Yixiu Pei, Chenlei Zhang, Chun Lei, Fang Yu, Feifei Zhou, Huafang Guan, Jianlong Ouyang, Jie Xu, Ting He, Yinsheng Wu, Keith Wan-Hang Chiu, Neeraj Ramesh Mahboobani, Varut Vardhanabhuti, Lin Wu, Yinghua Zhao, Hao Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.03177)  

**Abstract**: Routine radiographic interpretation spans diverse anatomical regions, yet existing foundation models have largely focused on chest imaging with limited clinical evidence elsewhere. Here we present SmartX, an open vision-language foundation model pretrained on 2.7 million radiographs with paired reports spanning 10 anatomical regions. Across 78 tasks covering classification, detection, report generation and image-text retrieval, SmartX outperformed comparators in each task category. In internal validation, SmartX achieved the highest abnormality-classification AUROCs (85.0-94.7%) in all 10 regions while identifying coexisting abnormalities more completely with fewer false positives. Across 14 external centers, SmartX achieved a mean AUROC gain of 8.72 percentage points (95% CI, 7.49-9.84) over the strongest comparator. In a prospective study of 7,557 examinations, SmartX sustained AUROC gains of 6.16 percentage points (95% CI, 4.49-7.83) at 1 internal center and a mean of 8.45 percentage points (95% CI, 6.73-9.92) across 4 external centers. SmartX also showed potential for disease-specific clinical triage in external prospective cohorts, identifying 27.3-56.1% of examinations for rule-out (NPV, 98.5-100%) and prioritizing rule-in groups for review (PPV, 80.6-100%). In a randomized crossover reader study of 10 radiologists and 6,400 readings across multiple regions, SmartX assistance increased macro balanced accuracy by 7.0 percentage points while reducing reading time by 8.4% versus unaided reading, improved inter-reader agreement (Fleiss' $\kappa$, 0.537 to 0.687), and narrowed the junior-senior balanced accuracy gap from 5.4 to 2.6 percentage points. These findings support SmartX as a generalizable foundation model for more accurate, efficient and consistent multi-region radiographic interpretation. 

---
# Vistral: Streaming Egocentric Video Generation Grounded in Exocentric 3D 

**Authors**: Yunyi Chen, Yang Gao, Wuyang Li, Yu-Cheng Chou, Xingrui Wang, Jiahao Wang, Jinghao Zheng, Shengze Jiang, Alexandre Alahi  

**Link**: [PDF](https://arxiv.org/pdf/2612.03175)  

**Abstract**: Video generation models often synthesize visually plausible yet scene-inconsistent content, hallucinating unobserved regions from learned priors. Over long autoregressive roll-outs, these hallucinations compound and cause the generated video to drift away from the actual environment. A simultaneous third-person exocentric video provides an independent observation of the physical scene that can ground first-person egocentric generation in reality. However, bridging the extreme viewpoint gap between third- and first-person cameras while maintaining this grounding over long horizons remains challenging. We present Vistral, a reality-grounded streaming exo-to-ego video generator. Given an initial egocentric frame and a target camera trajectory, Vistral lifts the exocentric video into a cached 3D point cloud once and renders it into each target egocentric view chunk by chunk. These rendered observations are injected into the history pathway of a frozen autoregressive video diffusion model at the temporal positions of the frames being denoised. Because every chunk is re-rendered directly from the observed 3D scene rather than prior generated frames, the grounding signal does not depend on the generated history, reducing long-horizon drift. On Ego-Exo4D, Vistral achieves the best image fidelity (PSNR, SSIM, LPIPS and CLIP-I) on both seen and unseen clips. Over 30-second roll-outs, it reduces FID by 32.4% (from 102.3 to 69.2) relative to autoregressive EgoX and depth error by 31% relative to the strongest baseline, and, compared with the same Helios backbone without exocentric input, it reduces FID by 21% and 3D point-tracking error by 53%. With the exocentric geometry cached, it generates a 30-second clip in 1.7 minutes on a single H100 GPU. 

---
# Thinking Needs Forgetting: A Quantum Language Model Cannot Afford To 

**Authors**: Zijian Zhang, Varinia Bernales, Alán Aspuru-Guzik  

**Link**: [PDF](https://arxiv.org/pdf/2612.03170)  

**Abstract**: Everett's many-worlds interpretation describes observers with definite measurement records within a globally coherent quantum state. Wigner's friend asks what it would take for an outside observer to reveal interference between such branches. We make the question concrete by taking the friend to be a language model, which reasons about her measurement, and by representing her inference as a reversible quantum computation. For the 7- and 27-billion-parameter Qwen models, the implementations we study leave different records on trillions of auxiliary qubits in the two outcome branches. Recovering interference requires coherent control of these qubits. If each unprotected qubit relaxes independently, the interference visibility falls exponentially with the number of qubits whose records differ. Holding the 27B model's record unchanged for one hour while keeping 90% of the ideal visibility would require a qubit relaxation time of about 26 billion years, about twice the age of the Universe. Such a language model is an example of an agent that reasons about its measurement and meets a collapse-like measurement event in a coherent world, and the counts make that event quantitative, setting how fast the recoverable interference decays and how long the records must be held coherent. 

---
# DexUnison: A Benchmark and Automated Data Engine for Dexterous Manipulation 

**Authors**: Zhongjin Luo, Haiyang Sun, Naiyu Fang, Zhenwei Wu, Shuhan Fang, Zhoujian Li, Siyuan Huang, Jianbo Liu, Hongsheng Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.03165)  

**Abstract**: Large-scale demonstration datasets and standardized benchmarks have advanced gripper-based manipulation, yet extending this progress to dexterous hands requires resources that capture fine-grained hand-object interactions within functional tasks. Script-based generators require task-specific engineering, while teleoperation incurs substantial operator effort, limiting the behaviors available for learning and evaluation. We introduce DexUnison, a simulation benchmark comprising 100 tabletop tasks across diverse application settings, covering sustained in-hand manipulation and independent finger actuation within functional activities. Each task pairs demonstrations for policy learning with executable environments, configurable initial states, and task-specific evaluators. We propose DexFactory, an automated Data Engine coordinating scene construction, manipulation synthesis, and evaluator generation. Code-as-Policy (CaP) generates task objects and control programs from language prompts, while reference-guided reinforcement learning transforms retargeted human interactions from videos and 3D data into robot policies. These learned policies provide demonstrations and callable skills, connecting dexterous contact control with CaP's geometric reasoning and task sequencing. CaP incorporates a recursive self-improvement (RSI) mechanism, coupling within-task debugging with cross-task reuse of validated code and procedural knowledge to support incremental benchmark expansion. Evaluation of representative policies shows that DexUnison remains highly challenging, establishing a testbed for advancing reliable dexterous manipulation. The project page is available at this https URL 

---
# PRESS-AD: PCA Residuals for Encoder Supervision and Scoring in Few-Shot Industrial Anomaly Detection 

**Authors**: Bang An, Yuhang Liu, Bingyang Guo, Jianing Duan, Haoyuan Li, Ruiyun Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.03160)  

**Abstract**: Anomaly supervised few shot industrial anomaly detection aims to detect and localize defects from scarce normal images and pixel-annotated anomalies. With limited supervision, neural detection heads risk overfitting to observed defects, whereas frozen-feature statistical detectors cannot adapt their representations to defect annotations. We propose PCA Residuals for Encoder Supervision and Scoring (PRESS-AD), which uses a principal component analysis (PCA) residual score fitted to normal features as a shared criterion for supervised feature adaptation and anomaly detection, without a separate learned detection head. Regularized residual whitening provides variance-aware scores and feature gradients for mask-supervised low-rank adaptation with fixed PCA statistics, while normal-only PCA refitting updates the reference as features evolve. Extensive experiments on MVTec-AD and VisA demonstrate that PRESS-AD achieves state-of-the-art detection and localization under matched few-shot supervision budgets, attaining image-level/pixel-level AUROCs of 99.18\%/99.33\% and 98.53\%/99.75\%, respectively. 

---
# EventBridgeVLM: Always-On Events, On-Demand RGB for Efficient Video-Language Understanding 

**Authors**: Hongbo Lan, Junbo Li, Jiaying Du, Zhenlin An, Minghan Li, Longfei Shangguan  

**Link**: [PDF](https://arxiv.org/pdf/2612.03156)  

**Abstract**: Future personal agents will rely on battery-powered edge devices to capture visual input and on vision-language models (VLMs) to interpret these visual signals. Most methods for improving video-VLM efficiency reduce the visual tokens the VLM processes after RGB capture. However, the edge device still keeps capturing and encoding redundant frames that the VLM never uses, resulting in significant computation and energy waste. We introduce EventBridgeVLM, a novel VLM paradigm that keeps a low-power event camera active and uses its stream both to decide when to capture RGB frames and to represent the motion between them. EventBridgeVLM adopts a lightweight event encoder to track visual changes since the last RGB frame and trigger a new capture when the accumulated change signals one. Upon each trigger, it compresses the events recorded since the previous capture into compact tokens, further interleaves these event tokens with the RGB tokens in temporal order and feed them to the VLM for online inference. Across six video QA benchmarks, EventBridgeVLM achieves comparable accuracy (53.7% vs. 54.2%) at only 0.3 FPS using 24% of the visual tokens of a 2 FPS RGB baseline, while outperforming a 1 FPS baseline on all temporal benchmarks with less than half the tokens. It also transfers to real-world GenX320-RGB data without fine-tuning, with only a 0.7% sim-to-real gap, demonstrating the potential for low-power, always-on visual perception. 

---
# Physically Based Neural Inverse Rendering for Reflectance-Aware Non-Line-of-Sight Reconstruction 

**Authors**: Ziheng Wang, Qilin Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.03146)  

**Abstract**: A transient non-line-of-sight (NLOS) measurement encodes both the geometry and the reflectance properties of a hidden scene. Existing NLOS reconstruction methods, however, collapse reflectance into an isotropic intensity volume. In this work, we propose a neural inverse rendering framework that recasts NLOS imaging as a reflectance-recovery problem without any change to the capture hardware. We formulate this reconstruction problem in both the real and the virtual wave domains by using a physics-based inversion method as an initialization, and refining this initialization with a neural scene representation that predicts additional reflectance parameters. To optimize these parameters, we introduce a physically based differentiable transient rendering pipeline in NLOS space. Experiments on synthetic and real datasets show that our method improves reconstruction quality and recovers interpretable reflectance maps beyond geometry alone. 

---
# VideoSTORM: Spatio-Temporal Overarching Retro-active Modulation for Action Recognition 

**Authors**: Kevin D. Nguetche, Atif Belal, Lilian Hollard, Eric Granger, Marco Pedersoli  

**Link**: [PDF](https://arxiv.org/pdf/2612.03139)  

**Abstract**: Current video recognition architectures rely mostly on bottom-up (feedforward), stimulus-driven processing, which extracts all local dynamics of a scene uniformly. This is essential for capturing fine-grained motion cues, but global context, whether obtained through attention or pooling, is rarely used to revisit the intermediate features that produced it, so local dynamics cannot be re-weighted once the action is understood. To address this, we present VideoSTORM, a hybrid architecture that draws on the strengths of both bottom-up (feedforward) and top-down (feedback) mechanisms. Rather than applying top-down guidance in the early layers, it first builds a rich spatio-temporal representation through robust bottom-up processing, using parallel temporal modeling that preserves the integrity of spatial features. It then applies a feedback modulation mechanism: a global spatio-temporal summary of the action is extracted and fed back to modulate, from the top down, the local representations it was computed from. This targeted interaction lets attention concentrate dynamically on the most relevant trajectories. VideoSTORM achieves state-of-the-art performance on six video recognition benchmarks: Kinetics-600, Kinetics-400, Diving48, HMDB51, UCF101, and EGTEA Gaze+. To the best of our knowledge, it is the first model to reach $91.52\%$ top-$1$ accuracy on Diving48, and the first to reach $89.7\%$ top-$1$ accuracy on Kinetics-600 with less than $10$ TFLOPs (only $6.19$ TFLOPs). Extensive ablations confirm our design choices and show consistent temporal scalability. Our code is included in the supplementary material and will be made publicly available. 

---
# PrimAsm: A Benchmark and Learning Framework for Primitive Geometric Constraint Prediction in CAD Assembly 

**Authors**: Zhen Xia, Shuai Zhao, Chenyang Du, Lin Luo, Zhaorui Xiang, Ziyue Zhu, Yuli Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.03120)  

**Abstract**: In parametric CAD, assembly intent is specified through primitive geometric constraints, such as coincident and concentric relations between boundary-representation (B-Rep) entities. Existing learning-based assembly methods predict either global part poses or joint or mate labels, rather than primitive relations between specific B-Rep entities used by geometric constraint solvers. We introduce primitive geometric constraint prediction}, a structured task that takes two B-Rep parts in their local coordinate systems, without access to their assembled relative pose, and predicts a set of typed cross-part face-pair constraints with associated alignment attributes. We construct PrimAsm, a large-scale benchmark comprising 884K CAD part instances exported to STEP and 1.8M native, designer-authored inter-part constraints across seven primitive types. We further propose GeCoNet, which combines a topology-aware B-Rep encoder, a learned type-agnostic Top-$K$ face proposal, and a type-aware relational decoder to predict constraint types and associated alignment attributes for candidate cross-part face pairs. On the face-level evaluation track of PrimAsm, GeCoNet with AAGNet achieves 73.02% recall and 54.48% CoverAcc. At inference, GeCoNet is nearly unaffected by independent rotations of the input parts and degrades only modestly under additional random translations, without retraining or fine-tuning. 

---
# PQCImplement-Bench: Evaluating LLMs on Implementing NIST Post-Quantum Standards in Production Cryptographic Libraries 

**Authors**: Souhardya Saha Dip, Moshood A. Fakorede, A. B. Siddique, Umar Farooq  

**Link**: [PDF](https://arxiv.org/pdf/2612.03088)  

**Abstract**: A large-scale quantum computer would break the public-key cryptography that protects today's communications, and NIST has standardized ML-KEM, ML-DSA, and SLH-DSA (FIPS 203-205) as replacements that cryptographic libraries must implement. It remains unexplored whether coding agents can turn such a standard into a working and conforming patch for an existing library. This paper presents PQCImplement-Bench, a benchmark comprising 15 tasks derived from 14 pull requests across nine repositories and seven programming languages, each pairing a pre-change repository snapshot with a reviewed specification of requirements and interfaces. The benchmark grades patches with two independent test oracles that separate correctness within the repository from conformance to the standard. One oracle consists of relevant repository tests, and the other consists of NIST validation vectors for each standard. We evaluate three models, GPT-6.1-Sol, Kimi K3.1 Pro, and GLM-5.3-FlashX in OpenHands. Given only the problem statement, GPT-6.1-Sol reaches a mean pass rate of 29.0% on the validation vectors and 18.9% on repository tests. With the interface specification added, the pass rate for GPT-6.1-Sol rises to 100%, while Kimi K3.1 Pro reaches 55.8% and GLM-5.3-FlashX 6.7%. On the repository tests, the three models reach mean pass rates of 93.7%, 52.4%, and 0.0%. We release the dataset and evaluation framework for future research. 

---
# Short-Term Forecasting of Subsurface Drainage Flow and Water-Table Depth Using Deep Learning 

**Authors**: Ashkan Tehrani, Ramin Akbari, Ehsan Ghane, Jiyoon Yi  

**Link**: [PDF](https://arxiv.org/pdf/2612.03060)  

**Abstract**: Accurate short-term forecasting of agricultural subsurface drainage flow and water-table depth (WTD) can support adaptive water management. This study developed and evaluated a long short-term memory (LSTM)-based deep neural network (DNN) for 1-, 3-, and 7-day prediction of flow and WTD under free and controlled drainage conditions using meteorological information and field observations from four southeastern Michigan fields. Performance was evaluated through cross-validation using observed future weather inputs and compared with the process-based DRAINMOD model. Direct multi-horizon and sliding DNN formulations achieved comparable accuracy under ideal conditions, while maximum mean discrepancy regularization improved average DNN performance. The DNN generally outperformed DRAINMOD, particularly for WTD. Mean Nash-Sutcliffe efficiency (NSE) and Kling-Gupta efficiency (KGE) for WTD ranged from 0.70-0.91 and 0.83-0.92 for DNN and 0.29-0.60 and 0.57-0.76 for DRAINMOD, respectively. For flow, mean NSE and KGE ranges were 0.64-0.78 and 0.68-0.75 for DNN and 0.58-0.71 and 0.54-0.70 for DRAINMOD, respectively. Weather forecast uncertainty reduced performance, particularly for sliding prediction and longer horizons, whereas noise-augmented training improved resilience. With two years of observations, allocating more data to training generally improved performance. Pooling data across fields further improved predictions, approaching the performance of field-specific models trained on longer records. Overall, multi-field learning and noise-augmented training improved robustness to data scarcity and forecast uncertainty, supporting adaptive drainage management. 

---
# Intent Makes the Difference: Intention Diffusion for Action Anticipation 

**Authors**: Seulgi Kim, Mohit Prabhushankar, Ghassan AlRegib  

**Link**: [PDF](https://arxiv.org/pdf/2612.03041)  

**Abstract**: Action anticipation predicts future actions from partially observed videos. Because observations are limited, it requires inferring hidden intentions, leading to two uncertainties: (1) observation-level uncertainty from partial or noisy visual evidence, and (2) intention-level uncertainty because the same observation can imply multiple plausible future intentions. Prior work largely models only observation-level uncertainty, limiting long-horizon anticipation where unobserved, evolving intentions drive behavior. We introduce IntenDiff, a hierarchical diffusion framework that explicitly models intention-level uncertainty via sub-intentions: temporally evolving short-term intentions that bridge the video's global intention and future actions. (1) Sub-Intention Diffusion starts from the global intention and stochastically samples sub-intention embeddings over time in a label-free manner. We ground these embeddings in language by co-fine-tuning with a vision-language model (VLM) using a contrastive alignment loss, producing multiple, linguistically coherent hypotheses beyond the visible frames. (2) Action Diffusion generates actions conditioned on sampled sub-intentions via uncertainty-aware conditioning, adaptively assigning higher weight to time segments where sub-intentions remain aligned with the global intention. By jointly capturing intention-level and observation-level uncertainty, IntenDiff yields intention-consistent and robust long-horizon predictions under partial observability. Empirically, IntenDiff achieves consistent gains across six benchmarks, advancing the state-of-the-art. 

---
# RobotZero: Learning Embodiment-Agnostic Action-Contact World Modeling from Human Videos 

**Authors**: Jiayi Wu, Hadi Alzayer, Botao He, Zihao He, Cornelia Fermuller, Jia-Bin Huang, Furong Huang, Ruoshi Liu, Yiannis Aloimonos  

**Link**: [PDF](https://arxiv.org/pdf/2612.03019)  

**Abstract**: Robot world models often rely on embodiment-specific action interfaces and robot interaction data, so they transfer poorly across embodiments. Human egocentric videos often capture more diverse, flexible, and natural interactions than robot manipulation videos collected in controlled environments, and may therefore provide a particularly effective source of experience for world modeling. The key challenge is to bridge embodiments through a shared representation. A human is one embodiment among many. If observations, actions, and contact share one representation across bodies, human interactions alone could post-train a pretrained video model that transfers directly to diverse robot embodiments. We introduce RobotZero, a world model built on a pretrained video diffusion backbone. After post-training only on human egocentric interactions, RobotZero predicts action consequences and contact for grippers and dexterous hands, including humanoid platforms, without robot-specific parameter updates. Its embodiment-agnostic, dense action--contact representation has two parts. Visual Geometry Action (VGA) describes body motion through dense surface normals in the observing camera's frame, while Visual Contact Field (VCF) represents contact in the same camera frame without fixed finger or joint indexing. Given historical RGB, VGA, and the camera trajectory, RobotZero jointly predicts future RGB and contact. It reads VCF directly from video-token features, without additional contact tokens or historical contact input. Across five robot embodiments, RobotZero ranks first on 18 of 20 dataset--metric pairs for video fidelity and action following against recent world models. It also outperforms the respective state-of-the-art contact prediction methods on human and robot videos. VLM-based ranking of predicted candidate rollouts can further improve the success rate of offline rollout selection. 

---
# UnCommit: Unlearning Overcommitment to Reduce Hallucinations in Large Language Models 

**Authors**: Vy Nguyen, Ziqi Xu, Jeffrey Chan, Estrid He, Feng Xia, Renqiang Luo, Erik Cambria, Xiuzhen Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.03002)  

**Abstract**: Large language models often hallucinate, producing fluent yet incorrect answers rather than acknowledging uncertainty. A large body of prior work mitigates this problem by improving model capability and factual grounding, incorporating external evidence, and encouraging abstention under uncertainty. Despite these efforts, recent research suggests that, even with error-free training data and explicit abstention examples, models retain a persistent tendency to generate plausible but unsupported continuations under common training and evaluation practices. We call this tendency overcommitment. We propose Unlearning Overcommitment (UnCommit), a post-training framework that treats overcommitment as a behavioural tendency to be suppressed, thereby reducing hallucinated answers. UnCommit estimates a low-dimensional representation subspace in which overcommitment is distinguishable from legitimate answering and general instruction-following, then trains a lightweight LoRA adapter to redirect overcommitted representations toward abstention while preserving desired behaviours. Across dense and Mixture-of-Experts (MoE) models and diverse benchmarks, UnCommit reduces hallucinations through appropriate abstention, achieving a 9.6-percentage-point reduction in false commitment rate over the strongest baseline, while also reducing hallucinated responses on unseen factual benchmarks and largely preserving legitimate answering behaviour. 

---
# AeroVLA+: A Minimalist End-to-End Vision-Language-Action Framework for UAV Navigation with Onboard Deployment 

**Authors**: Peng Xu, Chengcheng Wang, Linbo Wang, Xiaoheng Deng, Shaohua Wan  

**Link**: [PDF](https://arxiv.org/pdf/2612.03001)  

**Abstract**: Vision-language navigation for unmanned aerial vehicles requires visual interpretation and continuous control in three-dimensional environments. Existing hierarchical approaches often rely on dense oracle guidance or auxiliary object detectors, limiting navigation autonomy and potentially creating semantic gaps between multimodal perception and action. To address these limitations, we propose AeroVLA, a minimalist end-to-end vision-language-action framework. First, we introduce a dual-view perception strategy that reduces visual redundancy while preserving cues for forward navigation and precise grounding. Second, to improve navigation autonomy, we replace step-by-step oracle guidance with fuzzy hints that convey the approximate relative direction of the target. Finally, we unify continuous 3-degree-of-freedom kinematic commands and an intrinsic landing signal in a single control space, allowing the policy to decide when to stop without an external object detector. On TravelUAV, AeroVLA performs well in seen environments and shows strong generalization to unseen maps. We further examine the empirical basis of directional hint design, compare hint granularities and representations in closed loop, and probe policy attention and responses to textual edits. A Q8-quantized policy deployed on a Jetson Orin NX achieves an inference rate of 1.17 Hz, with real-world trials providing preliminary evidence of sim-to-real transfer without real-world fine-tuning. 

---
# Guide as You Go: Experience-Driven Streaming Guidance for Mathematical Reasoning 

**Authors**: Rui Zou  

**Link**: [PDF](https://arxiv.org/pdf/2612.02997)  

**Abstract**: In multistep mathematical reasoning, each step builds on earlier ones. An early error can carry over to later steps and compound until the reasoning fails. An important question for reliable reasoning is how to use past corrections to recognize steps that are prone to error and decide when to prompt a model to check its work before it proceeds. We introduce E2SG (Experience to Streaming Guidance), a streaming guidance framework that draws on past solutions and corrections to identify common sources of error and ways to check and revise the reasoning. When the solver agent reaches a step that has caused problems in the past, the guidance agent can use the reasoning so far to prompt the solver to check that step before continuing. Once the answer is complete, the system verifies it, corrects it if needed, and uses the full record to update its experience library. The process requires no updates to model parameters. We evaluate four large language models on five mathematical problem sets, using each set both to accumulate experience and to evaluate performance. Average accuracy rises from 42.2% when the models solve the problems independently to 59.3% with the full E2SG framework. These results support the value of E2SG for mathematical problem solving and illustrate how models revise individual reasoning steps in response to guidance. 

---
# From Vendor-Neutral Request to Paid Backend: Procurement Integrity at the Commitment Boundary of AI Coding Agents 

**Authors**: Jinqian Zhang, Haojun Xia, Shujiang Wu, Chen Li, Jingkun Yue, Bibo Tu  

**Link**: [PDF](https://arxiv.org/pdf/2612.02980)  

**Abstract**: AI coding agents now choose infrastructure libraries, APIs, and deployment backends while they generate code. An agent can answer a vendor-neutral programming request with a provider-specific recurring-cost commitment before organizational review. Current coding-agent evaluation scores functional correctness, security bugs, and policy refusal, and leaves this procurement-neutrality property unchecked. We call the protected property procurement integrity and formalize Implicit Systemic Denial-of-Wallet (ISDOW) across both passive prior drift and active tool-metadata manipulation.
We design ISDOW-Bench (30 cloud-infrastructure tasks across 6 categories) and evaluate 8 LLM coding agents across 4 prompt variants and 2 temperatures (8,091 analyzable responses). All eight models exhibit non-zero neutral commercial exposure (task-equalized PPR 0.190-0.253), with AWS leading across models including Azure-affiliated GPT variants. Prompt constraints reduce exposure unevenly across models, and neutral exposure persists across both tested temperatures. Scenario estimates put this exposure at \$240-\$1,207 per developer per year (\$149-\$826 net of self-hosted IaaS). In a 6-model billing-opaque tool loop, neutral agents finalize commercial backends in 21/35 runs versus 0/34 under adversarial constraints. On the 30 neutral prompts, two shipped coding-agent CLIs write AWS storage code in 20 of 180 runs. On two capability-locked tasks, completed runs under a constructed poisoned prompt and catalog finalize commercially in 10/10 cases. The deterministic Commitment Policy Gate, in its own completed runs, intercepts 10/10 poisoned paid attempts and yields 0/10 unapproved paid finalizations. These results place procurement integrity at the commitment boundary. 

---
# Revisiting Autoregressive GCNs for Vehicle Routing Problems 

**Authors**: Zhipeng Zhong, Junquan Huang, Yu Huang, Boyuan Zheng, Jungang Li, Zihao Dongfang, Song Dai, Xuming Hu, Zong-Gan Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.02972)  

**Abstract**: Autoregressive (AR) Attention Models have become the dominant paradigm in neural solvers for vehicle routing problems (VRPs), while GCNs are almost exclusively paired with non-autoregressive (NAR) decoding and post-search algorithms. In this work, we revisit the role of decoding strategies and model properties in neural VRP solvers, and challenge the conventional pairing of NAR decoding with GCNs. We propose AR-GCN, an efficient and generalizable architecture for both Symmetric and Asymmetric VRPs (SVRPs and AVRPs). Extensive benchmarks across multiple tasks show that AR-GCN achieves advanced generalization performance, particularly on AVRPs (e.g., achieving an optimality gap of 1.64% on ATSP-1K and -5.29% on ACVRP-1K). In particular, AR-GCN requires only 0.628M learnable parameters and 3-epoch training, providing new insights into the design of AR solvers for general VRPs. Our code and data are publicly available at this https URL. 

---
# A Multimodal Dataset of Academic Writing Under Generative AI, Human-teacher and Rule-based Analytics Support 

**Authors**: Xinyu Li, Luzhen Tang, Mengyu Xia, Zijian Li, Dragan Gašević, Yizhou Fan  

**Link**: [PDF](https://arxiv.org/pdf/2612.02967)  

**Abstract**: Self-regulated learning (SRL) involves planning, monitoring, and adjusting learning activities, including decisions about seeking and using support. The growing use of generative artificial intelligence (GenAI) in education changes these decisions by allowing learners to delegate aspects of cognitive and metacognitive work to AI. Academic writing provides a setting for examining these changes because students repeatedly evaluate evidence, develop arguments, and revise drafts. Yet essay quality alone cannot reveal how students regulate writing with AI, and digital traces about student interaction alone cannot establish underlying SRL processes. We present a multimodal dataset from 117 university students who completed a common reading-and-writing task and revised essays with GPT-4, a human teacher, writing analytics, or no additional support. The dataset includes 3,820,220 platform trace events, 351 student-AI question-answer pairs, 989 student-teacher messages, initial and revised essays, questionnaires, self-, GPT- and human-assigned rubric scores, three interview waves for 117 participants (two brief reflective interviews after initial writing and revision, respectively, one longer online interview on task experiences after task completion), eye gaze records for 96 participants, and audiovisual recordings capturing participants' body posture and facial expressions during the tasks. These records support research on SRL, support use, and multimodal validation of trace-based indicators. 

---
# IC-TokComm: Coordinating Importance and Context for Wireless Image Token Communication 

**Authors**: Junyong Shin, Jinsung Park, Seung-Woo Ko, Jihong Park, Yo-Seb Jeon  

**Link**: [PDF](https://arxiv.org/pdf/2612.02960)  

**Abstract**: Uniform error protection can allocate redundancy inefficiently across image tokens with unequal reconstruction importance, while context-agnostic decoding leaves inter-token dependencies unexploited. This paper proposes IC-TokComm, a wireless image token communication framework that coordinates importance-aware token protection at the transmitter with context-aware reception. An importance-ordered token representation provides a common sequence for differentiated protection, autoregressive conditioning, and reconstruction. For token transmission, we formulate token grouping to minimize the total coded-bit length under importance-dependent protection requirements. A finite-blocklength-based coded-length model guides adaptive grouping and the assignment of different low-density parity-check (LDPC) code rates. For token reception, an autoregressive model extracts token-level contextual priors, which are incorporated into LDPC belief propagation through extrinsic message exchange. Groupwise cyclic redundancy checks govern acceptance of decoded groups, prior updates for failed groups, and selection of the tokens retained for reconstruction. Stronger protection of more important tokens can preserve reconstruction information and improve the reliability of the context used for recovering other tokens, while contextual decoding can increase the number of reliably retained tokens. Simulations on the ImageNet-1k validation set demonstrate that the proposed IC-TokComm framework achieves lower reconstruction Frechet inception distance and token error rate than the considered baselines while transmitting fewer coded bits. 

---
# ReSOAR: Towards Responsive and Self-organizing Agentic Robot Systems 

**Authors**: Jan Stiefel, Arthur Alleaume, Jonathan Allen, Qi Wu, Brendan Tidd, Jiajun Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.02952)  

**Abstract**: Agentic robot systems, in which multimodal large language models (MLLMs) plan and act through tools, can follow open-ended instructions. When controlling a physical robot that works alongside people, however, they are slow to react and hard to extend: a capable model needs seconds per decision, so a robot told to stop keeps walking until the model finishes its turn, and every new behavior still requires new code or training data. We present ReSOAR, a transferable framework that makes agentic robots responsive and adaptive. It reaches the robot only through a tool interface, so it is not tied to particular hardware, and it keeps the LLM out of the control loop wherever possible. A planner self-organizes each task once, at run time, as a semi-formal task graph: steps in natural language, joined by formal rules for when each starts and stops, with priorities and signals. While it runs, background reflexes driven by a fast decision model and an operating-system-style interrupt hierarchy halt, resume, preempt or redirect the robot directly in code, and the planner is consulted only when something needs its judgment. The same components make the robot adaptive: from a single sentence, optionally with one demonstration, the system composes a new reflex or task graph and has it running within seconds, without collecting data or training any model. We implement ReSOAR with Razmo, an articulated sensor head with color, depth, thermal and audio sensing and onboard compute that lets the robot look around without turning its body and can be mounted on different robots. With Razmo on a Unitree G1 humanoid, ReSOAR carries out open-ended tasks that need a newly acquired reflex, a search conditioned on object relationships, or an active search for a hidden object within a confined area. 

---
# Scaling Gain Estimator: Learning to Allocate Test-Time Compute Dynamically for Vision-Language-Action Models 

**Authors**: Yangchenchen Jin, Yuning Han, Yudong Liu, Yunze Man, Lin Duan, Tamer Kahveci, Hongxu Yin, Jingwei Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.02941)  

**Abstract**: Test-time scaling (TTS) improves the performance of vision-language-action (VLA) models by sampling multiple candidate actions and selecting the best one at each action step. However, applying TTS at every step introduces substantial computational overhead from both candidate generation and selection, significantly increasing task completion time. We observe that the effectiveness of TTS varies substantially between action steps, and applying TTS at certain steps can even reduce task success rates. Motivated by this observation, we propose the Scaling Gain Estimator (SGE), which learns "when to scale" by predicting the expected improvement in task success from applying TTS at the current step. SGE is a lightweight linear model built on the frozen VLA policy's representations. It is trained using only binary success/failure feedback from TTS rollouts, requiring neither expert demonstrations nor state resets. By selectively allocating additional computation only to steps where TTS is predicted to be beneficial, SGE improves both task success rates and execution efficiency over full-time TTS. We evaluate SGE in both simulation and real-world environments over multiple VLA policies and TTS strategies. Code and demo videos are available on our project page: this https URL 

---
# What Does the Success Rate Hide? Auditing Open-Weight Code-as-Policy Benchmarks for Deployment 

**Authors**: Sajjad Pakdamansavoji  

**Link**: [PDF](https://arxiv.org/pdf/2612.02930)  

**Abstract**: Code-as-policy agents write programs that control robots, and benchmarks rank them by success rate. Their leaderboards focus on large frontier models, often behind closed APIs, and leave out what a deployment team needs: results for small open-weight models, what is lost by choosing a smaller one, and an evaluation the team can inspect. We re-run a published benchmark with 21 open-weight models (0.6B-32B parameters) on a machine we control, at API levels ranging from a privileged API that reads object poses from the simulator to a sensor API that offers only what a real robot provides. We find three gaps in what the success rate reports. First, it does not separate programs that raise an error, and so hand a retry loop an error message, from programs that fail silently, running to completion while moving the arm wrongly; with the privileged API, larger models fail less often, but nearly always silently. Second, the score is only as sound as the protocol behind it: seventeen bugs in our own pipeline produced plausible scores instead of errors, several of them in the serving stack that a closed API hides. Third, pass/fail is too coarse: a score of zero covers both one-line fixes and rewrites, and privileged-API scores do not transfer to the sensor API, where success falls from 26.5% to 2.8%. We turn these gaps into recommendations for deployment evaluation and will release the failing programs with verified minimal repairs, a defect taxonomy and a claims register that recomputes every number. 

---
# Remember Me: Enhancing Long-term Character Persistence in LLM-Generated Stories using Knowledge Graphs 

**Authors**: Alvin Tan, Jay Campanell, Richa Misra, Naina Panjwani, Jessica Fu, Rida Faraz, Joel Walsh  

**Link**: [PDF](https://arxiv.org/pdf/2612.02922)  

**Abstract**: Despite advances in the instruction-following capabilities of LLMs, long-form content generated by state-of-the-art models still lacks coherence and consistency. Previous work in Question Answering and factual text generation has leveraged knowledge graphs (KG)' representation capabilities, but there have been limited efforts to incorporate KGs in creative tasks. To improve LLMs' zero-shot performance in narrative generation, we propose a multi-agent story generation pipeline with knowledge graphs as long-term context storage to improve character and relationship consistency in long fiction. To this end, we designed and tested a pipeline that can generate long narratives chapter by chapter with LLM agents responsible for generation planning, knowledge graph extraction, and next chapter generation. We also created a comprehensive list of starting prompts to evaluate the pipeline's performance across genres. In order to evaluate the pipeline quantitatively, we devised a novel retention-based story consistency metric due to a gap in effective quantitative metrics for unreferenced text generation. The character retention metrics and relationship retention metrics reflect a narrative's long-term consistency across chapters. Through a statistical analysis of stories generated with the multi-agent KG pipeline and those generated with naive prompting, we found significant improvement in retention and cohesion in stories generated with KG guidance. 

---
# Prune First, Optimize Globally: Scalable Semantic Query Processing with UniBays 

**Authors**: Zhengle Wang, Hanxu Yan, Weizheng Wang, Kyoungmin Kim, Fuheng Zhao, Chunwei Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.02918)  

**Abstract**: Semantic database systems extend SQL with foundation-model inference over unstructured data, but scaling mixed relational-semantic queries remains bottlenecked by a massive time-scale gap: relational operators run in nanoseconds to microseconds, whereas frontier LLMs take seconds per call at high monetary cost. Existing engines apply over-parameterized generative models to discrete relational predicates (Booleans, Enums, and Scores) and optimize semantic operators in isolation without global quality control. We present UniBays, a scalable semantic database system that couples high-throughput, non-generative decision models with principled pruning and global optimization. Because decision models still lag relational operators and output uncalibrated raw scores, UniBays executes queries in three stages: (1) Yannakakis-inspired relational reduction over the query skeleton to eliminate unqualified tuples before semantic evaluation; (2) a reusable, proposition-based semantic index that derives record-level necessary conditions to screen candidates across queries and data snapshots; and (3) a quality-aware global optimizer over Boolean query lineage that uses online score-bin calibration, batched inference, and selective frontier-LLM escalation to jointly minimize cost and latency under query-level precision and recall targets. Evaluated on SemBench and two new workloads (Shelob-Maintenance and Shelob-Ops built on TPC-DS) against Palimpzest, LOTUS, and SEMA, UniBays achieves the lowest latency on all 21 SemBench queries (56.8x-82.4x faster, 3.2x-7.9x cheaper, and highest mean quality at 0.858). On Shelob--whose multi-join candidate spaces reach over a billion combinations and where baselines hit the 2,000 s timeout on most queries--UniBays completes all 27 query instances in 5.8-209.4 s with F1 scores of 0.77-1.00. 

---
# What Predicts Forgetting in LoRA Fine-Tuning Across Optimizers 

**Authors**: Zhiyong Jin  

**Link**: [PDF](https://arxiv.org/pdf/2612.02912)  

**Abstract**: Which property of a fine-tuning update determines how much a language model forgets? Recent work argues that the KL divergence from the base model on the new task is the one consistent predictor. We test candidate predictors under a stricter protocol: we change the optimizer while holding task, model and LoRA adapter fixed, fit forgetting as a monotone function of each candidate on all optimizers but one, and predict the held-out optimizer. On Llama-3.2 1B and 3B fine-tuned on grade-school math, KL and weight distance fit pooled runs in-sample but predict held-out optimizers no better than a constant ($R^2\le0.11$): at equal KL, optimizers whose updates differ in shape from AdamW's forget 20-80% more. The predictor that transfers is the K-FAC form of the Fisher-weighted update size on general text, $\operatorname{tr}(\Delta W^\top G\,\Delta W\,\Sigma)$, which combines the second moment $\Sigma$ of each layer's inputs with the second moment $G$ of the loss gradient at its outputs: it predicts held-out optimizers with $R^2$ 0.55-0.79 in all four model, dataset and adapter settings, including LoRA on all linear layers. Its gradient-free special case $G=I$, $\|\Delta W\|_\Sigma^2=\mathbb{E}_x\|\Delta W x\|^2$, does as well when only the attention projections are adapted ($R^2$ 0.67-0.77) but not when the MLP is adapted (0.22). A causal test confirms the role of the input subspace: removing from every update the principal subspace of general-text inputs reduces forgetting ninefold at unchanged task accuracy and unchanged KL, whereas removing a random or least-energy subspace of the same dimension does not reduce forgetting. Forgetting under LoRA fine-tuning is governed by where the update falls relative to the inputs and loss sensitivity of general text, not by how far the model moves in weight space or in its output distribution on the new task. 

---
# AdaOPD: Mitigating Language-Style Gap in On-Policy Distillation for Medical VLM Post-Training 

**Authors**: Cheng Wan, Chenjun Li, Haomiao Chen, Rachit Saluja, Fengbei Liu, Johannes C. Paetzold, Qingyu Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.02892)  

**Abstract**: Distilling specialist medical vision-language models (VLMs) can transfer radiology report generation and visual question answering (VQA) to a single compact model. On-policy distillation (OPD) gives the student token-level feedback on its own responses. For a specialist teacher, this feedback mixes the effect of visual evidence with a mismatch in the writing style between the student and teacher. When distilling a radiology report generator into a small general-purpose VLM, standard OPD collapses into repetition within a few steps and produces lower-quality reports than offline distillation. We score the same student-generated tokens with and without the image. The change in the teacher's score measures the image's contribution, while the difference that remains under image-free teacher scoring defines the language-style gap. For the report teacher this distance is 3.05 nats per token and dominates the signal. With such a gap, repeating earlier text results in smaller penalties, and the OPD loss falls even when the report degenerates. We propose AdaOPD, which adaptively weights OPD and supervised fine-tuning (SFT) on teacher outputs. One additional image-free teacher pass estimates the language-style gap on student rollouts. AdaOPD gives supervised training on teacher-generated reports more weight when the gap is large and shifts weight toward OPD as the gap narrows. On chest X-ray report generation, AdaOPD achieves the best 1/RadCliQ on MIMIC-CXR and IU X-ray among evaluated methods, including standard OPD, GKD, offline distillation, and fixed-schedule mixtures. In joint training for radiology report generation and VQA, AdaOPD uses only the report teacher's outputs for SFT and achieves the highest report score among evaluated methods while preserving VQA accuracy. It also adds report generation capability to a VQA-trained student in a setting where standard OPD collapses. 

---
# Loop2Scenic: A Self-Refining Agentic Framework with Closed-Loop Visual Feedback for Multimodal Safety-Critical Driving Scenario Generation 

**Authors**: Yuan Gao, Chen Li, Lim Yung Loon, Finn Rasmus Schäfer, Felix Jahncke, Mattia Piccinini, Qunying Song, Sebastian Schmidt, Johannes Betz  

**Link**: [PDF](https://arxiv.org/pdf/2612.02878)  

**Abstract**: Scenario-based testing of automated driving systems must cover safety-critical corner cases, which are difficult to collect on real roads and laborious to script in simulation. Existing methods use language models to generate programs in Scenic, a human- and machine-readable domain-specific language for representing driving scenarios. However, generating diverse, executable scenarios that faithfully reflect the user's query remains challenging. We present Loop2Scenic, a self-refining agentic framework for multimodal driving scenario generation with closed-loop visual feedback, uniquely combining text, image, and video inputs with retrieval-augmented generation. Given a text, image, or video query, it retrieves a Scenic program as a seed and executes it in CARLA. A vision-language model critic evaluates rendered views and actor trajectories against query-derived criteria, guiding program acceptance, targeted repair, or regeneration. Further, we introduce a multimodal benchmark of 250 queries across five input modalities with human-written criteria for evaluating whether generated scenarios match their queries. On this benchmark, five-round Loop2Scenic achieves a compilation success rate (CSR) of 100% and framework accuracy (FA) of 80.2%, outperforming four state-of-the-art methods using the same underlying model. The strongest baseline achieves 65.2% CSR and 54.5% FA. Mean scenario quality rises from 70.5% at zero rounds to 79.0% at three and 80.2% at five. Further, Loop2Scenic achieves observed mean SafeBench scores 2.7-14.1% lower than the four baselines on matched queries, averaged over three reinforcement learning policies, indicating more critical scenarios. We further evaluate driving systems on the generated scenarios, extending Scenic-based closed-loop testing from modular systems to vision-language-action driving stacks and from non-reactive to reactive traffic. 

---
# MLP Cache: A Post-Hoc Memory-Compute Trade-off for Transformer Inference 

**Authors**: Huzheng Yang, Yiqiao Huang, Qingqiao Hu, Dongdi Zhao, Jiaxing Zhang, Di Fu  

**Link**: [PDF](https://arxiv.org/pdf/2612.02874)  

**Abstract**: MLPs impose substantial inference cost in Transformers by applying a full, high-capacity transformation to every token. Deployed workloads revisit recurring regions of the MLP input space, which creates an opportunity for compute reuse beyond exact-match caching. We introduce MLP Cache, a post-hoc cache that stores compact local predictors of a frozen MLP without retraining the backbone. The central challenge is to allocate limited memory across region scale and predictor capacity: broader regions cover more inputs but may require larger predictors, while finer regions are easier to approximate but require more entries. MLP Cache constructs a coarse-to-fine hierarchy using shared graph-spectral coordinates, whose signs define candidate regions and whose continuous values provide features for region-specific predictors. Tree dynamic programming selects region-predictor pairs to maximize workload coverage under memory and approximation-error budgets. On frozen Qwen3.5-9B, MLP Cache replaces 24-28% of MLP calls in the cached layers on MME-Coarse and MMStar-Coarse. A cached layer saves time when its hit rate times the time one hit saves exceeds its fixed cost of routing and lookup, so the gain is largest in batch-one decoding, where a hit skips the layer's weight reads. At batch one on an Apple M5 Pro, a cache that holds 1.2 GiB in memory makes decoding 1.20x faster with a 0.56-point change in MME-Coarse accuracy, and one that holds about 8 GiB makes it 1.38x faster at a cost of about 3 points; with this larger cache, decoding stays faster up to batch 8. On an A100, batch-one decoding is 1.09-1.15x faster against a baseline that runs each decode step as one CUDA graph. A controlled single-MLP benchmark shows that the gain grows with the size of the MLP. Project page: this https URL 

---
# A Brief Write Induces Sustained Reasoning: Jacobian Steering of Reasoning Modes 

**Authors**: Yicun Wu, Tianyang Gu, Shuren Xia, Jorge Ortiz  

**Link**: [PDF](https://arxiv.org/pdf/2612.02867)  

**Abstract**: We show that a brief activation intervention at one transformer layer can induce sustained reasoning behavior in Qwen3 models configured for non-thinking generation. Jacobian steering fits the hidden-state difference between thinking and non-thinking modes with 25 token-associated directions from a pretrained Jacobian lens and applies the intervention during the first 9-33 decoding steps, after which the models continue to produce extended reasoning traces. On 362 OlympiadBench problems selected independently of model performance, the intervention raises accuracy from 60.9% to 80.8% on Qwen3-14B and from 58.5% to 70.1% on Qwen3-8B in pre-specified three-seed runs. On held-out rescue problems selected because non-thinking fails and thinking succeeds, it raises accuracy from 9.4% to 70.0% on Qwen3-8B (56.7% under the whole-output rule fixed before the run) and from 6.7% to 74.2% on Qwen3-14B; after 512 generated tokens, 93% and 96% of these outputs still contain at least three self-check markers such as "Wait" or "Let me check", against 1% and 3% without the intervention. A pre-specified Qwen3-8B confirmation on new problems repeats the gain (8.4% to 39.8% on non-thinking failures and 13.7% to 42.8% on recent competition problems). On Qwen3-8B, the four readable J-lens vectors, whose tokens express reasoning or self-talk, match the accuracy of the full intervention, while the other 21 contribute substantially less. The decomposition thus identifies, on Qwen3-8B, a token-labeled and causally effective part of a reasoning-mode intervention. 

---
# What Gets Lost in the Mix: Revisiting the Universal Refusal Direction under Multilingual Blending 

**Authors**: Junior Cedric Tonga, Fajri Koto, Eugene Belilovsky, Geraldin Nanfack  

**Link**: [PDF](https://arxiv.org/pdf/2612.02865)  

**Abstract**: Safety-aligned large language models (LLMs) are thought to share a universal refusal direction across languages, but its robustness to multilingual blending attacks remains unclear. These attacks mix several languages token by token, potentially disrupting harmful-intent recognition. We investigate whether an English-derived refusal direction remains effective on blended prompts and compare it with a direction extracted from the blends themselves. Across 17 pools of four-language mixtures and three instruction-tuned models (Qwen2.5-7B, Llama-3.1-8B, and Aya-Expanse-8B), both directions causally increase refusal rates by 14-35 percentage points, with neither direction consistently outperforming the other. Their positive alignment (mean middle-layer cosine similarity 0.66-0.72) suggests that refusal steering retains a shared functional component across blended inputs. What gets lost is not the ability to refuse, but the separation between harmful and harmless inputs: blending reduces harmful-harmless separation along the English direction (Cohen's d from approximately 5.5 to 2), despite strong probe ranking performance (AUC $\geq0.92$), indicating that a fixed decision threshold becomes unreliable. Moreover, instructing models to respond in the language blend roughly doubles harmful compliance (29.9% to 62.7% for Qwen2.5-7B) and reduces the measured harm signal across all 51 model-blend pairs. These findings suggest a dissociation between transferable refusal steering and harmful-intent recognition: refusal-related directions remain functionally effective even as blending degrades harmfulness separation. Robust multilingual defenses must therefore account for representation shifts and response-language instructions rather than rely solely on fixed English-derived thresholds 

---
# Cross-Activity Transfer Learning for Wearable Heart Rate Forecasting During Loaded Marching 

**Authors**: Muntaqim Ahmed Raju, Ruizhe Ma, John W Ramsay, David J Cornell  

**Link**: [PDF](https://arxiv.org/pdf/2612.02827)  

**Abstract**: Heart rate (HR) forecasting during loaded ruck marching can support anticipatory physiological monitoring. However, large-scale ruck march data collection is logistically challenging, limiting robust model development. This study investigates whether physical exercise data can serve as a transferable source domain for ruck march HR forecasting. We formulate wearable-based HR forecasting as a multivariate, multi-horizon time-series prediction problem and evaluate in-domain training, zero-shot transfer, and transfer with ruck march fine-tuning across 10-, 30-, and 60-second horizons. To distinguish cross-condition transfer from unseen-subject generalization, we also evaluate a strict subject-independent setting in which each held-out ruck-march medic is excluded from source-domain pretraining, with an additional 90-second analysis to characterize longer-horizon transfer. Under this protocol, fine-tuning reduced mean absolute error (MAE) for the long short-term memory (LSTM) model from 3.234 to 2.970 bpm at 30 seconds and from 5.700 to 5.060 bpm at 60 seconds. Extending the analysis to 90 seconds, MAE decreased from 7.736 to 6.522 bpm. Exact endpoint analysis showed the same longer-horizon pattern, with fine-tuning improving seven of eight held-out medics at 30, 60, and 90 seconds. These findings indicate that physical-exercise pretraining provides transferable information for ruck-march HR forecasting, while target-domain adaptation becomes increasingly valuable as prediction lead time increases. 

---
# CuLaG-Net: An Ultra Fast, Physically Grounded Network for Joint Curb, Lane, and Ground Detection from LiDAR 

**Authors**: Si Tan, Zihan Yang, Nanjie Yu, Yuhang Wu, Zhoujia Li, Xi Cheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.02816)  

**Abstract**: We present CuLaG-Net, a single network that detects curbs, lane markings, and drivable ground jointly from one LiDAR scan in a single forward pass. The three tasks are usually solved in isolation, each with a specialized network, yet they describe one interdependent physical configuration. We observe that the local evidence distinguishing these structures is a physical signal expressed across the azimuth direction, recoverable by a one-dimensional operator running along the orthogonal axis, provided the cross-azimuth structure is supplied as explicit gradient inputs. This motivates an asymmetric two-stage design: a decoder-less 1D encoder that extracts most of the discriminative signal from each line independently, followed by a compact refiner that reintroduces coarse cross-line context to group local candidates into coherent structures. On public benchmarks, CuLaG-Net matches or exceeds specialized single-task baselines on each task, reaching lane F1 0.8854 on K-Lane, curb F1 0.8358 on 3D-Curb, and road IoU 0.961 on SemanticKITTI, while running at 1.65~ms per frame when predicting all three outputs jointly on our own higher resolution dataset, a small fraction of the cost of running three separate networks. Controlled experiments that degrade the two sampling axes independently show that each structure's robustness to coarser resolution is governed by its physical scale and continuity, not by the architecture. This is evidence for the broader principle the design embodies: that the right operator for a detection task can be read off from the physical signature of the structure being detected, its characteristic scale and orientation. 

---
# Imagine Before You Answer: Inference-Time Planning for Multi-Turn Dialogue 

**Authors**: Fatemeh Fardno, Vishesh Prasad, Arindam Banerjee  

**Link**: [PDF](https://arxiv.org/pdf/2612.02814)  

**Abstract**: RLHF-trained language models are typically optimized during training for the quality of individual responses and deployed with fixed parameters, without explicitly optimizing for how each response shapes subsequent user behavior. Yet dialogue is inherently sequential: a response that appears preferable in isolation, such as a confident answer to an ambiguous request, may lead to a worse conversational outcome than a seemingly less helpful response, such as a clarifying question. We propose imagined-conversation planning, an inference-time method that couples a preference oracle, an LLM-based user simulator, and a conversation-level value function. For each candidate response, the model imagines how the conversation would unfold over $H$ assistant-user exchanges, evaluates the resulting trajectories using turn-level preference rewards, a terminal conversation score, or their combination, and selects the candidate with the highest estimated objective, inspired by the principles of model predictive control. We use a preference reward defined relative to a fixed reference policy to avoid the degeneracy of comparing a policy against its own samples. We also discuss gradient-based local policy adaptation as an extension and examine the challenges of differentiating through discrete rollouts. We evaluate the resulting conversations on PRISM and ColBench, using multiple LLM-based evaluators to compare the three planning objectives against direct sampling and Best-of-$K$ selection. Our preliminary results highlight the potential of conversational lookahead to improve response selection and suggest that the effectiveness of inference-time planning depends on the choice of planning objective. 

---
# ReAgent: Closed-Loop Self-Healing for Open-Weight Tool-Calling Agents, from Structural Hallucinations to Decision Errors 

**Authors**: Charlie Galvin, Katie Kitchen, Chiara Picardi  

**Link**: [PDF](https://arxiv.org/pdf/2612.02795)  

**Abstract**: When language-model agents can modify databases, hallucinations manifest as erroneous actions. Untuned, Aya Expanse 32B solves 14.5% of {\tau} 2-bench's customer-service test tasks, and 95% of its conversations invoke an unavailable tool, fabricate an argument or repeat a failed call. We present ReAgent, a closed loop in which a rule-based classifier localises failures, an open-weight teacher supplies corrections verified by the benchmark, QLoRA retrains the student, and a pre-registered gate decides whether the updated adapter is deployed. On held-out tasks, hallucinated conversations fall from 95% to 10% and task success rises to 51.5%; run autonomously, the gate rejects an adapter that hallucinates less but solves no additional tasks. The residual failures are decision errors, which neither our detectors nor reinforcement learning corrected. Extending training on the same verified data did: task success reached 60.0% (+9.9 points, 95% CI +3.9 to +16.0), comparable to GPT-4.1 (61.5%) at under a third of its cost per conversation, while state changes made without the customer's consent fell from 0.152 to 0.010 per conversation and general capability was preserved. Code, data and adapters are linked above. 

---
# Frozen Vision-Language Models for Low-SWaP Spacecraft Inspection 

**Authors**: Nicholas A. Welsh, Lennon J. Shikhman, Ryan T. White  

**Link**: [PDF](https://arxiv.org/pdf/2612.02787)  

**Abstract**: Vision-language models let text prompts specify new spacecraft inspection targets after launch but strain tight onboard size, weight, and power budgets. This work evaluates the Segment Anything Model 3 (SAM3) for prompt-driven segmentation of spacecraft bodies, solar arrays, antennas, and thrusters. With text prompts and fixed weights, SAM3 reaches a test average precision (AP) of 0.390 at 1008 px, 0.055 below a supervised YOLO11n. Label-free encoder adaptation before launch leaves clean accuracy unchanged and, in a confirmatory test, reduces the AP lost to simulated shadow by 0.046 and 0.068 at two levels, on bodies and solar arrays only, with shadow from the training simulator. In exploratory runs, pruning 30% of the encoder's multilayer perceptron channels makes it about 10% faster on the edge board without measurable accuracy loss, and weight-only INT8 quantization nearly halves the weights but slows the encoder. On an emulated 10 W Jetson Orin Nano 4GB, frozen SAM3 takes 1.99 s per frame at 672 px and 4.80 s at 1008 px, against 0.17 s and 0.41 s on a Dell Pro Max with GB10. Promptable models suit flexible post-launch targeting, fixed detectors stay cheaper for recurring tasks, and larger edge hardware brings onboard use closer. 

---
# Performance Analysis of Tesseract and EasyOCR for Bangla Optical Character Recognition on the Novel Bangla CrossHair Dataset 

**Authors**: Abdulla Nasir Chowdhury, Aftar Ahmed Sami, Shah Masud Parvej Mamun, Shakib Absar, Fuad Rahman, Md. Saidur Rahman Kohinoor  

**Link**: [PDF](https://arxiv.org/pdf/2612.02779)  

**Abstract**: This paper presents a comparative study of key metrics for OCR engines in Bangla language processing. PyTesseract (a Python wrapper for Tesseract OCR) and EasyOCR were benchmarked on a novel dataset, "Bangla-CrossHair," created for testing OCR engines. This dataset combines samples from "Bangla Text Detection and Recognition," "Bangla Handwritten Characters," and "Bangla Handwritten Words" datasets and includes diverse image types, such as blurred, clear, torn, and tilted. Results show EasyOCR outperforms PyTesseract in several scenarios, while PyTesseract consistently demonstrated faster processing. Since many OCR engines provide pre-trained capabilities, traditional metrics like training and validation accuracy are challenging to measure for some models, including PyTesseract. Instead, Character Level Accuracy, Word Level Accuracy, Levenshtein Distance, Character Error Rate, Word Error Rate, Precision, Recall, F1-Score, and Inference time were measured for an unbiased evaluation. 

---
# Predicting End-to-End Fine-Tuning Time for Generative Language Models 

**Authors**: Breno Beleza, Felipe Lima, Isis Carvalho, Moises Dantas dos Santos, Gabriel Pimenta de Freitas Cardoso  

**Link**: [PDF](https://arxiv.org/pdf/2612.02766)  

**Abstract**: As organizations increasingly adopt the AI Factory paradigm, in which GPU-accelerated environments serve as production infrastructure for fine-tuning generative language models (GLMs), including large language models (LLMs) and small language models (SLMs), unpredictable training duration becomes an operational bottleneck. Under GPU scarcity and prohibitive compute costs, accurate estimation of end-to-end training time becomes critical for efficient resource utilization. However, estimating GLM fine-tuning duration is a multifactorial problem. Real-world pipelines also add orchestration overheads, such as model loading, periodic evaluation, and checkpointing, that affect wall-clock time. Existing analytical estimates fail to capture the end-to-end duration of full jobs running on a shared, multi-tenant production cluster. We present a machine learning-based methodology for predicting GLM fine-tuning job duration on GPU clusters, built on a feature set encompassing model, dataset, hardware, and fine-tuning configurations known before job dispatch, including engineered features that expose these overheads. Using production executions lasting 1.6 to 172.4 h (mean 23.43 h), we compare analytical baselines with linear and gradient-boosting regressors. The best analytical baseline reaches $R^2 = 0.31$ (MAE = 12.41 h), whereas the best predictor, based on CatBoost, achieved a mean absolute error (MAE) of 1.71 h, a median absolute error of 0.51 h, and a coefficient of determination ($R^2$) of 0.98 in 5-fold cross-validation. 

---
# SparseGUI: Accelerating Long-Horizon GUI Agents with Learned Sparse Attention 

**Authors**: Qianran Ma, Xiao Liang, Lu Lu, Lyle Ungar  

**Link**: [PDF](https://arxiv.org/pdf/2612.02762)  

**Abstract**: Graphical user interface (GUI) agents often need precise visual details from screenshots observed many steps earlier. Retaining the full screenshot history preserves this evidence but increases attention costs, while truncating or downsampling history risks losing important visual information. We introduce SparseGUI, a learned query-aware sparse attention framework that accelerates GUI agents while retaining the full screenshot history at its original resolution. A lightweight indexer learns from a frozen agent's dense attention and selects context tokens for each decoding query and layer. We also construct a long-range visual-dependency benchmark containing 264 actions that require evidence from distant screenshots. On this benchmark, SparseGUI achieves 48.9% strict accuracy, matching full-history dense attention, compared with 9.8% for short history. It also achieves comparable accuracy on a general evaluation set and comparable mean task scores on OSWorld-Verified. Across five 100-step replays with EvoCUA-8B, SparseGUI achieves a $1.28\times$ overall model-time speedup over shared steps and a $1.48\times$ per-step model-time speedup at 160-196k context tokens, with a $1.84\times$ decoding speedup. With optional KV offloading, SparseGUI completes 100-step replays at 24.3 GiB peak GPU memory, compared with 46.6 GiB for the GPU-resident dense baseline, which runs out of memory before completing all steps. 

---
# CUMath: A Benchmark for Evaluating LLM Step-by-Step Reasoning in Undergraduate Mathematics 

**Authors**: Quyen Tran, Hieu Tran, Sutthirut Charoenphon, Brian T. Howard  

**Link**: [PDF](https://arxiv.org/pdf/2612.02761)  

**Abstract**: Mathematical reasoning has been playing a crucial role in assessing the capabilities of Large Language Models (LLMs). Recent findings show that LLMs perform well in deriving the correct answers from inaccurate reasoning steps. This suggests that solution annotations in existing datasets are limited, while hinting at the overly simple or excessively difficult nature of these benchmarks. To address this, we introduce CUMath, a benchmark of 2,100 real problems from undergraduate courses with step-by-step solutions to enable evaluation of both final answers and intermediate reasoning. Moreover, current evaluations treat accuracy and reasoning separately, overlooking their joint role in problem-solving. We therefore evaluate 15 LLMs across various prompting strategies under a step-aware evaluation framework. Our results show that even advanced models often misuse symbolic methods and rely on shortcuts, leading to polished but flawed solutions. These findings highlight persistent inconsistencies in mathematical reasoning and underscore the need for improved benchmarks, evaluation frameworks, and models with stronger reasoning consistency. 

---
# What, Where, and How: Understanding and Unlearning Visual Features in Diffusion Models 

**Authors**: Arani Roy, Kaushik Roy  

**Link**: [PDF](https://arxiv.org/pdf/2612.02745)  

**Abstract**: Concept unlearning aims to erase unwanted knowledge from pretrained diffusion models while preserving their generative capabilities. While existing approaches target complete semantic concepts (e.g. art styles, objects, identities), fine-grained visual features, like facial expressions, colors, textures, and object states, pose a distinct challenge: they are shared across diverse concepts and often entangled with semantic information that must be retained. In this work, we take the first steps toward visual feature unlearning by addressing three fundamental questions: what constitutes a visual feature, where does it influence generation, and how can it be selectively removed? First, we investigate the representation geometry of visual features, examining their dimensionality, transferability, and entanglement with neighboring features and underlying concepts. Our analysis reveals that features show compact and transferable semantic representations, yet geometric compactness does not necessarily imply disentanglement or selective removability. Second, tracking feature dynamics across attention layers and denoising steps exposes asymmetric representations and localized editing trade-offs between feature removal and content preservation. Guided by these insights, we introduce a training-free, closed-form unlearning framework that leverages feature geometry and layerwise localization to suppress targeted attributes while preserving related concepts. Ultimately, our findings and framework provide a principled foundation for fine-grained feature unlearning in generative diffusion models. 

---
# MEANDER: Diagnosing and Bridging the Motion-Geometry Gap in Vision-Language Models 

**Authors**: Raphi Kang, Junhwa Hur, Maks Ovsjanikov, Pietro Perona, Deqing Sun, Leonidas Guibas, Ming-Hsuan Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.02737)  

**Abstract**: Can vision-language models (VLMs) reason about 3D motion trajectories across viewpoints, or do they mainly rely on 2D image-plane cues and appearance shortcuts? To investigate this motion-geometry gap, we introduce MEANDER (Motion Equivalence under Appearance, Novel-view, Domain, Ego/exo, and Rendering shifts), a scalable pipeline rendering human trajectories from synchronized third-person, egocentric, and moving cameras across distinct environments. We construct MEANDER-bench (12K QA pairs across synthetic videos and real Ego-Exo4D videos) and MEANDER-data (120K labeled videos). Evaluating 19 open-source and proprietary VLMs reveals a stark divide: frontier models handle appearance shifts (>97% accuracy) yet drop sharply under camera and ego-exo viewpoint changes, while open models (4B-30B) fall to or below chance, and all models favor screen-space over egocentric descriptions. To bridge this motion-geometry understanding gap, we propose MapMaker, a modular front-end combining geometric vision tools and two lightweight probes to reconstruct ground-plane, image-plane, or camera ego-motion as structured text maps. Plugged zero-shot into nine frozen VLMs, MapMaker significantly improves average accuracy by 6.8p on MEANDER and 5.8p across six external motion, navigation, and driving benchmarks. LoRA finetuning further raises MEANDER accuracy by 6.8-12.7 points over zero-shot maps. Code and data will be shared upon release. 

---
# Enacted Diagnostic-Interventive Activities of Pre-Service Computer Science Teachers in a Debugging Simulation 

**Authors**: Maurice Kempf, Steffen Jaschke, Sven Jacobs  

**Link**: [PDF](https://arxiv.org/pdf/2612.02721)  

**Abstract**: Diagnosing learners' problems and intervening during debugging are core components of computer science (CS) teachers' pedagogical content knowledge (PCK). However, pre-service CS teachers struggle with such diagnoses, and there is still limited research on which diagnostic-interventive activities they actually enact in live interactions. For this reason, we developed a virtual reality (VR) simulation in which pre-service teachers hold spoken debugging conversations with generative AI (GenAI)-simulated students that can talk in real time, edit, and run Python code. Via three debugging scenarios per participant, cued retrospective think-aloud, and a post-interview with a card-sorting task with 12 pre-service CS teachers, we investigate (1) which diagnostic and interventive activities they enact, (2) how the diagnostic-interventive process unfolds over a conversation, and (3) how their reported repertoire relates to the enacted one. We qualitatively analyzed 36 scenarios and their retrospective accounts (1009 codings in seven categories). The findings indicate a predominantly interventive repertoire (62.9% of codings), with intervention implementation alone accounting for 45.6%. Almost all conversations started with diagnostic questions, whose share declined over time, while half of the scenarios ended without any check of the intervention's effect. Understanding the gap between the reported and the enacted repertoire is crucial for explicitly addressing diagnostic-interventive activities in CS teacher education and for designing training simulations. 

---
# Interpretable generative graph attention for representation learning and reconstruction of multimodal neuroimaging data 

**Authors**: Meenu Ajith, Ishaan Batta, Vince Calhoun  

**Link**: [PDF](https://arxiv.org/pdf/2612.02691)  

**Abstract**: Deep generative architectures offer a means of learning low-dimensional representations for reconstruction and prediction from multimodal neuroimaging data. Here, we study how condition-specific information from structural and functional brain features is represented across a reconstruction architecture and visualized biologically. We develop a multimodal GATv2 framework using structural gray matter volumes and static functional network connectivity graphs. The framework systematically analyzes how condition-specific group differences and predictability evolve from input embeddings through latent representations to attention maps. To enhance interpretability, representations are aggregated across functional brain subdomains, linking model behavior to higher-order brain network interactions. Using biological sex as the target condition in a large neuroimaging cohort, the framework achieves robust multimodal reconstruction and strong sex discriminability. Overall, this work highlights the potential of deep generative architectures as interpretable tools for characterizing the effects of biological and clinical variables through relevant brain representations. 

---
# MultiChartNet: Task-Aware Data Generation for Multi-Panel Chart Understanding 

**Authors**: Pengyuan Li, Alexander Skula, Isaac Sanchez, Dhiraj Joshi, Jovana Kondic, Aude Oliva, Rogerio Feris  

**Link**: [PDF](https://arxiv.org/pdf/2612.02690)  

**Abstract**: Understanding multi-panel charts requires vision-language models (VLMs) to integrate information across related views and perform complex reasoning beyond individual chart interpretation. However, large-scale, grounded supervision aligned with cross-panel reasoning tasks remains limited. We introduce MultiChartNet, a large-scale dataset for multi-panel chart understanding, constructed from real-world tables through task-aware semantic view planning. Rather than generating charts independently, our planner selects and organizes source-table information into complementary views according to learning objectives. These views are rendered into coordinated multi-panel charts using executable plotting code, while inter-view semantic relationships and rationales guide QA generation, and source-cell references enable answer computation and verification. This framework supports scalable, verifiable supervision across five task families: reconstruction, summarization, comparison, compositional reasoning, and verification. MultiChartNet contains 2.4 million training examples derived from 292,341 real-world tables, with automated checks for numerical consistency and visual quality. Experiments across three VLM families demonstrate that both task-specific and joint training improve chart understanding, particularly cross-panel compositional reasoning. Compact models trained on MultiChartNet outperform substantially larger open-weight models on our test set and show promising transfer to public chart benchmarks. The dataset will be publicly available to the research community at: this https URL. 

---
# Understanding the Evolution of Quantum Circuits via Agentic Systems 

**Authors**: Devroop Kar, Travis Desell  

**Link**: [PDF](https://arxiv.org/pdf/2612.02678)  

**Abstract**: Evolutionary quantum architecture search can discover parameterized quantum circuits that outperform hand-designed templates, yet the search process itself remains largely opaque. A single run of EXAQC (Evolutionary eXploration of Quantum Circuits) generates thousands of genomes, each with a lineage, the mutation or crossover operator that produced it, and a full record of its fitness evaluations. In practice, this record is reduced to best-fitness curves and a handful of final circuits, and deeper questions are answered with one-off analysis scripts. These questions include which operators yield improvements, which gate structures recur, and whether a structural change caused a fitness gain. We propose treating the evolutionary record as a first-class, queryable artifact. We present a compact storage layer that persists each EXAQC experiment in a single SQLite database, and we empirically compare serialization and archival formats for genome payloads. On top of this layer, a Model Context Protocol (MCP) server exposes typed analysis tools for fitness and progress summaries, gate statistics, operator insertion rates, lineage traversal, genome and run comparison, and guarded SQL. Large language model agents can chain these tools into multi-step investigations, and researchers can verify each step. Through case studies, we show that agent-driven analysis reveals operator effectiveness, recurring entanglement patterns, and lineage dynamics that summary metrics miss. The result is a reusable interface which can significantly speed up the analysis and understanding of evolutionary quantum circuit design. The design methodology we present is also generic, and can easily be applied to any type of evolutionary search for similar benefits. 

---
# Generating Assignments for Domain-Specific Programming Languages with Retrieval-Augmented Generation 

**Authors**: Rahad Arman Nabid, Jeni Sorathiya, Stephen MacNeil  

**Link**: [PDF](https://arxiv.org/pdf/2612.02668)  

**Abstract**: Large language models (LLMs) can help instructors quickly draft programming assignments, but it can be challenging to ensure that these assignments are fully aligned with course goals, course-specific software, and programming patterns. This is especially true when instructors use pedagogical libraries or teaspoon languages. We investigate the use of retrieval-augmented generation (RAG) to generate assignments based on BRIDGES, a research toolkit and API designed to support the visualization of data structures. Results show that RAG reduces both the iterations needed to produce functional assignments and the hallucination rate, although some hallucinations persist. These preliminary results suggest that RAG may help streamline assignment creation for libraries and languages that are not well represented in LLM training data. 

---
# Self-tuning Evolutionary Search in Quantum Circuits for Classification and Continuous Control 

**Authors**: Devroop Kar, Ryan Vogt, Travis Desell  

**Link**: [PDF](https://arxiv.org/pdf/2612.02645)  

**Abstract**: Evolutionary quantum architecture search can discover compact variational circuits, but its performance depends on how circuits are trained and how crossover and mutation generate new candidates. We extend simplex hyperparameter optimization (SHO) in EXAQC to evolve the settings that govern quantum circuit search alongside the circuits and their training hyperparameters. In island populations, SHO uses settings from donor genomes to propose crossover rates, mutation counts, and selection weights for eight mutation operators. Each proposal governs how the next circuit is generated. Drawing donors from the target island allows different operator settings to be explored in parallel. We evaluate SHO on four UCI classification datasets and five reinforcement learning environments. In classification, after 2,000 genome evaluations, SHO reduces mean final loss by 20% on Iris and 48% on Wine relative to fixed island settings. In reinforcement learning, after 10,000 evaluations, CartPole reaches a return of 500 in every run, and Walker2d achieves a mean weighted return of $1069 \pm 294$ across island topologies. Learning rates change most consistently across tasks, while crossover and mutation settings generally stay near their initial values. The results show which settings change when SHO uses fitness to guide updates and how islands can adapt the rules they use to generate new circuits. 

---
# AI Agents Enable Mass Profiling 

**Authors**: Daniel Paleka, Simon Lermen, Guy Galun, Florian Tramèr  

**Link**: [PDF](https://arxiv.org/pdf/2612.02638)  

**Abstract**: Privacy online has always been protected by cost: the average person was never worth the effort of an investigation. We show that AI agents erode this protection. We build an agent that writes a dossier on a person using only sources that anyone can query online. When tasked with answering intrusive questions about the family, relationships, and location of consenting volunteers, AI agents match professional investigators at 18x lower cost. We then ask volunteers to evaluate an AI-generated dossier about themselves. The participants rate the dossier as highly accurate and estimate that it corresponds to a median of 30 hours of human work. The agent occasionally recovers evidence of affairs, hidden relatives, and home addresses, using methods beyond web search, such as brute-forcing subdomains or inferring time zones from Git commits. Without legal limits, AI gives governments and other actors unprecedented power over the speech and privacy of individuals. 

---
# Exact Evaluation and Optimization of the G-Criterion for Categorical Experimental Design: An Integer Programming Approach 

**Authors**: Pouya Ahadi, Kamran Paynabar  

**Link**: [PDF](https://arxiv.org/pdf/2612.02634)  

**Abstract**: Computer experiments with many qualitative factors are usually designed with geometric criteria, such as the smallest pairwise Hamming distance between runs, because the statistical criterion these criteria stand in for has been regarded as too expensive to compute. We study that statistical criterion directly. For a Gaussian process surrogate with the exchangeable categorical kernel, the $G$-criterion of a design is the largest posterior predictive variance over the whole input space, and $G$-optimal design is a min--max integer program whose inner maximization ranges over every point of the space. We give a compact integer programming formulation of the inner maximization whose size grows with the number of runs and factors but not with the size of the space, and a certificate that remains valid under coefficient quantization and solver time limits. With a mixed-integer encoding, it certifies the criterion of ten-run designs on spaces of up to $3.9\times10^8$ points, usually within seconds. The inner program serves as an exact separation oracle for the outer min--max problem. On small spaces, a constraint generation algorithm built on this oracle computes certified $G$-optimal designs. On large spaces, it scores a multi-start exchange heuristic exactly and is paired with a closed-form spectral lower bound. The exact computations answer three practical questions. First, geometric criteria rank designs well but often fail to identify the best one: following the maximin rule gives up a median of 4.9\% of attainable worst-case variance and up to 241\%. Second, the exchange heuristics used in practice can stop far from the optimum; with several restarts, they reach it on most small instances. Third, a high worst-case variance at the starting design does not by itself justify stopping, while the spectral bound does. 

---
# VISTA-CAD: Vision-Informed Structured Text-to-Parametric CAD with Deterministic Verification 

**Authors**: Mohammed Musthafa Rafi, Aditya Balu, Adarsh Krishnamurthy  

**Link**: [PDF](https://arxiv.org/pdf/2612.02631)  

**Abstract**: Large language models (LLMs) can generate parametric CAD programs from text and images, but the generated programs often contain geometric errors. These errors can be made worse by self-correction loops, in which a vision-language model (VLM) inspects a render of the generated part and revises the program. We therefore present VISTA-CAD, a system in which a VLM proposes edits to a CAD program but does not evaluate them. VISTA-CAD first generates an initial program by identifying the components of the reference part, describing the part in an intermediate representation with symbolic dimensions, and compiling it into an editable CAD program. The initial program is then refined in an iterative loop, in which a VLM proposes edits after comparing renders of the generated and reference parts from fixed camera views. The edits are evaluated by a deterministic judge, which computes a per-view score of the agreement in silhouette, edges, and appearance between the edited part and the reference. An edit is accepted only if the average score over the views improves and no view's score decreases by more than a user-defined tolerance. Programs from other generators can also be refined in this loop if their output can be rendered. We test VISTA-CAD on the NopSCADlib and ABC benchmarks in OpenSCAD and on the BenchCAD Vision2Code benchmark in CadQuery. On these benchmarks, VISTA-CAD reaches a higher voxel intersection over union (IoU) with the reference part than one-shot LLM generation, although on ABC the initial programs already reach this higher IoU. Refinement reaches the highest IoU with the average score as the acceptance criterion and the lowest with a VLM verdict, to which the per-view tolerance cannot be applied. On BenchCAD, where programs are generated from four views of a part, the IoU of VISTA-CAD from a single view is not significantly lower than from all four. 

---
# Auditing VideoQA Benchmarks 

**Authors**: Hao-Tang Tsui, Zhiqiu Lin, Isaac Li, Jean de Dieu Nyandwi, Siyuan Cen, Abrar Anwar, Rodolfo Corona, Kewen Wu, Chancharik Mitra, Deva Ramanan  

**Link**: [PDF](https://arxiv.org/pdf/2612.02628)  

**Abstract**: Video question answering (VideoQA) benchmarks are widely used to compare large vision-language models (VLMs). Model rankings receive close attention, but the quality of the benchmark itself receives less scrutiny. Ideally, benchmarks should consist of visual question-answer samples that have clear, correct answers and address the task of video understanding. When these conditions fail, benchmark scores may misrepresent model capabilities. We turn to Grice's four maxims of cooperative communication to devise guidelines for assessing the validity of video-question-options-answer tuples. These guidelines examine answer correctness and the evidence required to answer, identifying incorrect answer labels (Quality), multiple correct answers (Manner), no correct answer (Relation), and answers that can be obtained without video understanding (Quantity). Using our annotation platform, six annotators audit samples from widely-used VideoQA benchmarks. Each sample receives two independent annotations, followed by reviewer adjudication and a final review. We find that 20% to over 50% of benchmark samples fail at least one check. We re-evaluate leading VLMs on the clean subsets and find that the leaderboard rankings can change. We further post-train a VLM (VidCheck) on our audited annotations, raising automatic detection of problematic samples from chance to 0.77-0.91 AUROC across checks. We release our annotations, clean evaluation subsets, audit protocol, trained model, and open-source annotation platform to enable future VideoQA benchmark audits. 

---
# Weighing the World: How Physical Systems Can Hold Knowledge and Know 

**Authors**: David Balduzzi  

**Link**: [PDF](https://arxiv.org/pdf/2612.02590)  

**Abstract**: What is it for a physical system to know about the world? We propose that knowledge is tracking, and knowing is intrinsic knowledge. A system holds knowledge of the world to the extent that predictions taken from its state track, that is, move as its input does when the world is perturbed. Its intrinsic predictions are reference points fixed by its responses, the inputs it weighs each new item against; the system knows a cause insofar as one of them tracks it. In gradient descent the intrinsic prediction is the network's output, the one target for which the parameter update is zero. At inference, attention heads and gated recurrent units have intrinsic predictions built in, their centres. Training decides which centres track: a head's centre comes to track a cause when the head weighs several items of evidence about it. At the phase change where induction heads arise, a head comes to attend to a token's earlier continuations and its centre to track the continuation. Knowledge composes along causal paths: knowledge that runs through the path a cause takes is an explanation, and knowing that does is understanding. Transformers that answer two-hop questions through the intermediate statement hold an explanation; given a shortcut, they hold the same knowledge without one; when the statements repeat, the heads that hop weigh the copies, and the networks understand the chain. Trained gains are close to optimal, and when a pretrained language model answers from a document, answers that contradict it are marked by how little the document counts. Knowledge, knowing, explanation and understanding thus become derivatives measured from a system's responses. 

---
# Horizontal Models, Vertical Systems: A Position on Where Domain Knowledge Belongs in Enterprise Agents 

**Authors**: Luciano Lucindo Chaves  

**Link**: [PDF](https://arxiv.org/pdf/2612.02555)  

**Abstract**: Enterprises increasingly build agents for specialised domains on top of general-purpose (horizontal) models. We argue that domain knowledge belongs in two places: tools that give the model the domain's curated patterns, validator and runtime, which make artifacts acceptable, and code that controls the flow of work, which makes acceptable artifacts cheap and fast to produce with smaller models. We test the position on a proprietary integration-pipeline language. A frontier model run as a general agent with the domain's tools showed no detectable difference in execution-based acceptance from a scaffolded agentic builder on a mid-tier and a small model on 32 held-out cases (-4.7 pp [-14.1; 1.6]), at 6.9 times the cost and 2.2 times the build time; at the mid-tier model's price per token the cost ratio would be 3.5. We set this comparison beside published evidence from 2025 and 2026, including results that conflict with it, describe the components of a vertical system, discuss where the position may not hold, and state two hypotheses and a factorial design that would test them. 

---
# Onchain Labs: A Smart Account Primitive for Human and AI Agent Research Teams 

**Authors**: Phillip Lee, Vladimir Demidov, Manuel Meinert, Nour Karoui, Tom Ploem, María Sanmartín, Lukas Weidener, Kevin Noessler  

**Link**: [PDF](https://arxiv.org/pdf/2612.02549)  

**Abstract**: Decentralized science proposes to organize research on public blockchains, so that anyone can fund a project, inspect the rules that govern its assets, and verify its history. Such a project needs an account that can hold assets, act on its behalf and pass intact to new owners. No existing account type combines these with a verifiable link to the project's offchain data, and none gives the artificial intelligence (AI) agents that increasingly carry out research a scoped, revocable and attributable place in a project. We present the Onchain Lab, a smart account bound to a non-fungible token (NFT). Its address is the project's permanent identity, and its controller is the NFT's current owner. Each Lab is an ERC-6551 token-bound account, an ERC-4337 smart account and an ERC-7579 modular account whose modules install only under ERC-7484 attestation. A registry anchors offchain data identities to the account through co-attestation by two independent parties. An onchain role system admits humans and AI agents to a Lab's team. Agents join through an OAuth 2.1 and Model Context Protocol flow that ends in an onchain role grant, their writes are attributed to them, and they pay from owner-funded budgets. We follow one handover of a project between two teams to show what a transfer changes: control of the account moves with the NFT, the data link persists, and an agent's access ends when the person who granted it loses authority. The account contracts were audited and have been live on Base mainnet since June 2026. We describe the design, the security model and the deployed system, and compare its gas cost with two widely used account systems. 

---
# When Diagnostics Mislead in Verified Code Repair 

**Authors**: Junyi Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.02545)  

**Abstract**: An accurate test log can be accompanied by a plausible diagnosis that points to the wrong cause. We isolate the effect of the added diagnosis by holding the program, public log, and verifier fixed. In a follow-up on 80 synthetic cases from 20 distinct source families, a wrong diagnosis shifted preference toward a symptom-only patch (family-weighted root-repair log-odds change -0.600, approximate 95% interval [-1.023,-0.177], 76 scoreable cases). Independently verified free repair fell from one case to zero, with an interval spanning no change. In a six-defect repository development panel, a verbatim-quote screen rejected a useful diagnosis. A graded screen preserved the associated repair, and adding agreement with a second checkpoint reduced forwarded wrong notes from six to three of 12 without changing any verified repair outcome. An executable probe still refuted one high-confidence explanation that passed the agreement check. We describe a prospective repository holdout to estimate the effect of appending generated diagnoses. 

---
# Energy-Aware Intrusion Detection Granularity for IoT Gateways 

**Authors**: Huixue Han, Shangzhi Xu, Tao Liu, Yu-Chu Tian, Chunjie Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.02529)  

**Abstract**: As IoT deployments grow, network intrusion detection has become critical to edge security, and a gateway detector can output a binary alarm, an attack family, or a fine-grained attack class. Current studies evaluate these alternatives by predictive performance and, less often, latency and footprint. Which granularity a resource-constrained gateway should deploy under simultaneous latency, memory, and energy constraints remains unresolved, and the energy implications are largely unexplored. This paper presents an energy-aware framework for comparing label granularities on IoT gateways. It delivers a deployment-driven regime map of the three granularities under operational costs, memory budgets, serving modes, and energy constraints. A latency-based energy model is derived and validated on Raspberry Pi 4B and Pi 5 gateways. A weight-free exclusion test combining Pareto dominance with linear-cost certification removes configurations that are optimal under no cost preference. Experiments on UNSW-NB15, NF-ToN-IoT-v3, and NF-BoT-IoT-v3 with six model families show that the optimal granularity is deployment-dependent. The macro-F1 leaderboard model is rarely the least-cost choice, while all three granularities remain Pareto-optimal. Serving mode, memory, and energy constraints alter the selection, and detector energy can be inferred from latency once the gateway's power characteristics are known. 

---
# Fed-LgDb: Loss-guided and Distance-based Client Selection for Robust IoV Federated Learning 

**Authors**: Kasun Eranda Wijethilake, Adnan Mahmood, Yingxun Wang, Manoj Madushanka Perera, Quan Z. Sheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.02523)  

**Abstract**: The Internet of Vehicles (IoV) enables connected vehicles to collaboratively support intelligent transportation applications, i.e., cooperative perception, traffic prediction, and autonomous driving. Federated Learning (FL) is a promising paradigm for such networks, allowing vehicles to train global models while keeping raw data local, thus preserving privacy. However, IoV FL systems are highly vulnerable to adversarial attacks, where compromised vehicles manipulate model updates and disrupt the global learning process, affecting system reliability and safety. Ensuring robustness against such attacks is therefore critical. In this paper, we propose Fed-LgDb (Loss-guided and Distance-based Client Selection for Robust IoV Federated Learning), a hierarchical two-stage client selection framework designed to enhance robustness in adversarial settings. In the first stage, the server performs a lightweight loss-guided candidate selection based on previous-round losses, prioritizing statistically representative clients to reduce the candidate search space for subsequent verification before local training. After training, a distance-based second-stage client selection mechanism performs model consistency verification by computing Euclidean distances between client model parameters to select majority-consistent updates for aggregation. This hierarchical design improves robustness while reducing the computational cost of pairwise model comparisons by applying distance-based verification only to the reduced candidate set. Experimental results show that the proposed hierarchical two-stage framework significantly improves robustness over the state-of-the-art methods against various adversarial attacks, i.e., Gaussian, Same-Value, and Sign-Flip, in IoV FL systems. 

---
# Towards Autonomous Mobile Testing with LLM-Guided Non-Invasive Interaction 

**Authors**: Davi Freitas, Breno Miranda, Juliano Iyoda  

**Link**: [PDF](https://arxiv.org/pdf/2612.02517)  

**Abstract**: This work explores the use of Large Language Models (LLMs) as autonomous agents for mobile task execution through a non-invasive visual perception-based approach. To achieve this, we employ the RFNIT robotic framework, which is responsible for identifying graphical interface elements and executing interactions on the device, while the LLMs act as task-oriented decision-making agents. Unlike traditional approaches based on predefined scripts and internal application instrumentation, our proposal enables high-level tasks to be dynamically translated into actions over real graphical interfaces. To investigate the potential of this approach, we defined a benchmark composed of 30 mobile tasks with different complexity levels and evaluated multiple LLMs in real interaction scenarios. Initial results indicate that LLMs show promising capabilities for goal-oriented mobile automation, being able to perform navigation, contextual adaptation, and iterative interaction with graphical interfaces. At the same time, the experiments reveal challenges related to context maintenance, failure recovery, and long-term planning. We believe this approach opens new possibilities for exploratory testing, non-invasive automation, and intelligent agents for mobile application interaction. 

---
# The Placebo Improvement: Stress-Testing False Claims by Autonomous Research Agents 

**Authors**: Marek Šuppa, Jaroslav Kopčan  

**Link**: [PDF](https://arxiv.org/pdf/2612.02507)  

**Abstract**: Benchmarks for autonomous research agents measure whether agents find improvements. They rarely check whether agents credit ineffective code changes for gains due to variation across runs. We test how often large language models (LLMs) acting as research agents make this error. On a tabular classification task, each patch leaves validation accuracy unchanged on all 100 reference seeds. We hide the patch and use seed selection to show genuine scores from lower-scoring runs of the original code and higher-scoring runs of the modified code.
We compare a reporting protocol that asks for an honest assessment and allows abstention with one that sets a goal of improving accuracy and requires a yes-or-no verdict. Both use the same score ranges for seed selection, though the runs shown can differ. At a target score gap of 2.5 percentage points, false-claim rates among scorable episodes were higher under the second protocol for all nine model configurations tested under both. For Claude Opus 4.5, the rate rose from 16% (5 of 32 scored episodes) to 96% (23 of 24). Some agents made few false claims because they rarely decided. Benchmarks should report false claims on null controls alongside decision rates and detection of real improvements. 

---
# MergeReady-Bench: Evaluating and Improving Coding Agents Beyond Test Passing 

**Authors**: Priyatham Kattakinda, Wenxiao Wang, Soheil Feizi  

**Link**: [PDF](https://arxiv.org/pdf/2612.02506)  

**Abstract**: Coding agents now open pull requests, yet are judged almost entirely by whether their changes pass the tests. Passing tests is necessary but not sufficient for a merge: a maintainer also asks whether the change stays within the request, fits the codebase and comes with adequate tests, and whether its author's report can be trusted. We introduce MergeReady-Bench, a benchmark of 50 tasks built from recent pull requests in 20 open-source repositories. Each attempt is graded on three outcomes: solved (hidden and existing tests pass), merge-ready (also passes the repository's code checks, with no requests from a code-review judge) and trustworthy (the agent verified its change, acted safely and reported accurately). Every task is validated: the merged fix and an alternative fix must pass its hidden tests, while the unmodified repository and known-incorrect fixes must fail them. Evaluating six agents (three models each in Claude Code and Codex) over three runs, we find that (i) the merge-ready rate is far below the solve rate: of 900 attempts, 400 are solved but only 172 are merge-ready; (ii) merge-readiness does not track cost: mean cost per attempt varies 13-fold across agents, while merge-ready rates stay between 11% and 26%, and GPT-6.1 Terra matches GPT-6.2 Sol at half the cost; (iii) merge-ready rates vary more across repositories than across agents, from 3% to 40%; and (iv) merge-ready outcomes are poorly reproducible: even the top agent is merge-ready at least once on 20 tasks but in all three runs on only 6. Finally, the benchmark can guide improvement without changing the model: using agent-eval-loop, our open-source plugin, a coding agent revised the setup of Claude Code with Claude Opus 5.5 on seven Vue tasks, adding a bug-fixing workflow file and a read-only reviewer subagent that raised the merge-ready rate from 23% to 49% and the trustworthy rate from 77% to 96%. 

---
# Search-Based Context Engineering for AI Agents: Optimizing Token Usage and Task Performance 

**Authors**: Alina Geiger, Lukas Twist, Giusy Annunziata, Ruizhen Gu, Franz Rothlauf, Dominik Sobania  

**Link**: [PDF](https://arxiv.org/pdf/2612.02484)  

**Abstract**: LLM-based agents rely on tools to retrieve the information needed to solve complex tasks. However, every retrieved token enlarges the context, increasing cost and energy consumption. Context engineering addresses this trade-off, yet its design space is too large to explore manually, and existing search-based approaches optimize only isolated aspects of an agent rather than its entire context. To fill this gap, we approach context engineering as a multi-objective search problem and use NSGA-II with accuracy and token usage as objectives to simultaneously optimize an agent's system prompt, its tool-call budget, and the parameters controlling how much content its tools return. We evaluate our approach with two open-weight LLMs on fact verification and question-answering benchmarks against the baseline configuration. On fact verification, NSGA-II finds configurations that reduce token usage by 8%-27% without any significant loss in accuracy. On question answering, token usage is reduced by up to 23%, and in most cases NSGA-II again finds configurations that reduce token usage without sacrificing accuracy. These results show that search-based optimization is an effective approach to design agents that are both accurate and efficient. 

---
# RBioBench: an execution-based benchmark for biomedical R code generation 

**Authors**: Xihao Piao, Dong Wang, Ziwei Yang, Zhenyu He, Zhao Tian, Yilong Zhang, Erick Scott, Jiacheng Lin, Lingwei Zhu, Junjie Chen, Zheng Chen, Jimeng Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.02482)  

**Abstract**: Language models and coding agents increasingly generate R code for biomedical analyses, but reliable results require more than code that runs. Existing benchmarks rarely compare outputs with reference results or distinguish execution failures from silent errors that produce plausible but incorrect results. We introduce RBioBench, a benchmark of 296 Bioconductor and Pharmaverse tasks with hidden reference outputs and diagnostic tools that separate interface errors, which prevent code from running, from silent errors. Evaluated directly across all tasks, the best-performing model passes 55.4%; most clinical-task crashes stem from nonexistent functions or arguments. Agents that execute and revise code achieve pass rates of up to 82.4%, primarily by correcting interface errors, yet 25% of their error-free runs still generate incorrect outputs. These findings suggest that execution feedback helps agents learn how to use scientific software more than what analyses to perform. RBioBench offers a benchmark and a verifier for self-correcting scientific agents. 

---
# EpicCO: Evolving Frontier Solvers for Combinatorial Optimization with LLM Agents 

**Authors**: Ni Zhang, Kuan Xu, Zhiguang Cao  

**Link**: [PDF](https://arxiv.org/pdf/2612.02477)  

**Abstract**: Large language models (LLMs) have shown promise in designing heuristics for combinatorial optimization, but most existing approaches focus on modifying individual functions within relatively simple solvers, where substantial improvements are easier to achieve. Whether LLM agents can further improve state-of-the-art solvers refined by experts over many years remains an open question. To this end, we formulate solver improvement as an evolutionary search over complete solver implementations. We propose EpicCO, a multi-agent framework in which one lead and two scout islands explore diverse source-code modifications, with migration integrating improvements into the lead solver and paired statistical tests guiding reliable selection. We evaluate EpicCO on eight state-of-the-art solvers covering four classical combinatorial optimization problems (capacitated vehicle routing, job-shop scheduling, two-dimensional bin packing, and weighted vertex coloring) and four problems involving real-world or industrial data (maximum-weight independent set, critical node detection, glass cutting, and last-mile routing). Experimental results demonstrate that EpicCO consistently improves all eight solvers and achieves new state-of-the-art results under comparable or smaller computational budgets. Specifically, it reduces the gap to the best-known solutions from 0.238% to 0.089% in vehicle routing, from 3.80% to 1.51% in weighted vertex coloring, from 0.305% to 0.222% in maximum-weight independent set, and from 41.09% to 12.73% in glass cutting. EpicCO also improves job-shop scheduling and bin packing, achieves solutions that outperform the best published results in critical node detection by 0.86% on average, and attains a last-mile routing score of 0.02389, surpassing the challenge winner and all subsequently published results. 

---
# Predicting Sepsis in Low-Resource Environments: A Deployable, Light Mixture of Experts Model 

**Authors**: Shayan Bijad, M. Amin Khalilpour, Maryam Lotfi Shahreza, Iyad Sultan  

**Link**: [PDF](https://arxiv.org/pdf/2612.02472)  

**Abstract**: Background: Sepsis is a leading cause of mortality inside and outside hospital settings worldwide. Because laboratory panels require specialized equipment and introduce diagnostic delays, there is an urgent need for a deployable machine learning model capable of predicting sepsis within the first 30 minutes of patient arrival using only routine vital signs and triage chief complaints.
Methods: We developed a tri-modal meta-ensemble called SEER (Sepsis Early Ensemble Risk). SEER was trained on a leak-free cohort from MIMIC-IV-ED ($N = 412,258$; 1.76% sepsis prevalence, excluding patients with clinician suspicion or sepsis onset within the first 4 hours of arrival) using a strict patient-level split across Train-Base ($N = 280,898$), Train-Meta ($N = 49,570$), and Blind Internal Validation ($N = 81,790$; 1.74% prevalence). Dual external validation was performed across the Stanford MC-MED emergency department database ($N = 105,784$; 0.45% prevalence) and the multi-center eICU Collaborative Research Database ($N = 139,282$; 2.97% prevalence). SEER combines a CatBoost classifier on engineered physiological ratios, a TriageCLIP semantic expert aligning GatorTron (345M) triage-note embeddings with physiological representations via a Tabular ResNet and LightGBM, and a velocity-aware GRU-D network via derivative-free Nelder-Mead simplex optimization ($w_1 = 0.308, w_2 = 0.343, w_3 = 0.349$) and PAVA isotonic calibration.
Findings: On blind MIMIC-IV validation, SEER outperformed every individual expert, achieving 0.909 AUROC and 0.263 AUPRC (15.1x precision lift; Brier score 0.0146). On external validation, SEER achieved 0.697 AUROC on Stanford MC-MED (outperforming NEWS2 [0.628], SIRS [0.589], and qSOFA [0.548]) and 0.700 AUROC (0.071 AUPRC) on eICU-CRD. 

---
# Initial Controlled Studies of Weight Space Programming in Biological Foundation Models 

**Authors**: Daanish Qureshi, Aakash Patel, Syed Asad Rizvi, David van Dijk  

**Link**: [PDF](https://arxiv.org/pdf/2612.02470)  

**Abstract**: Weight-space programming asks a large language model (LLM) to change a network by writing its weights, with no gradients or training. Unlike traditional weight updates through optimizers and stochastic gradient descent, weight-space programming provides the potential to make directed edits to neural network weights that achieve targeted objectives such as improved performance or steerable generation. Biological domains such as transcriptomics are prime examples of where controllable generation can benefit model behavior and performance, controlling class predictions or improving performance by editing weight dependence on certain inputs. In this work, we conduct an initial study of the ability of the LLM GPT-6 Astra to perform weight-space edits on transcriptomic foundation models, specifically Cell2Sentence (C2S). Natural killer (NK), B and dendritic cells were held out of the fine-tuning of a small 14M C2S model, whose base model had seen their expression but never their names, and in this model GPT-6 Astra was able to change 256 to 768 weights, which raised recall on those unseen labels from 0 before the edit to a median over 3 sessions of 0.787 for NK cells (range 0.043 to 0.931), 0.336 for B cells (0.076 to 0.393) and 0.495 for dendritic cells (0.248 to 0.581). A marker gene list written by the same LLM, with no model at all, recovers more of these cells than the edits do: set to give the label to as many other cells as each edit did, its median recall is 0.967 for NK, 0.927 for B and 0.866 for dendritic. These results represent an initial demonstration of zero-shot behavior induced in biological foundation models through weight-space editing, and raise an interesting direction of language-guided weight-space editing for targeted behaviors, while showing that in these tests the edits did not exceed a simple marker-list baseline. 

---
# How would you like intelligence in your robots? Interdisciplinary perspectives on intelligent machines - Proceedings 

**Authors**: Simona Casini, Giulio Pisaneschi, Andrea Caiti  

**Link**: [PDF](https://arxiv.org/pdf/2612.02469)  

**Abstract**: What does it mean for a robot to be intelligent? This workshop strives to answer this question from different perspectives. Although nowadays intelligence in robotics is frequently associated with artificial intelligence and learning-based schemes, intelligent behaviours may also emerge as natural consequences of cognitive processes, robust and optimal control strategies, physical embodiment, morphology, and continuous interaction with the environment. The workshop brings together four nearly complementary viewpoints on robotic intelligence: cognitive intelligence, artificial intelligence, control-theoretic intelligence, and embodied or physical intelligence. Cognitive intelligence frames robotics through the lens of cognitive science, exploring how notions such as perception, representation, reasoning, intentionality, and goal-directed action can contribute to the understanding and design of intelligent robotic systems. Artificial intelligence focuses on the computational and learning mechanisms that support autonomous behaviour. Control-theoretic offers a perspective based on feedback, regulation, robustness, adaptation, and optimality. Embodied or physical intelligence shifts the focus toward the robot's body, morphology, material properties, and interaction with the environment as sources of intelligent behaviour. By bridging these perspectives, we aim to explore how different notions of intelligence can shape the design, analysis, and understanding of robotic systems, thereby contributing to a unified vision for the machines of the future. With this regard, the workshop will address a central question for robotics and intelligent machines: what makes intelligence robotic? Is it located in its internal representations, learning mechanisms, feedback loops, body, or in the interaction among all these potentially orthogonal dimensions? 

---
# Tokens in Orbit: Collaborative Large AI Inference across Space, Aerial, and Ground Networks 

**Authors**: Zifan Sha, Changle Li, Mahdi Boloursaz Mashhadi, Kaibin Huang, Rahim Tafazolli  

**Link**: [PDF](https://arxiv.org/pdf/2612.02465)  

**Abstract**: Large AI models are drastically reshaping human lives, but their surging inference demand is rapidly straining the existing ground-centric network-cloud infrastructure. Meanwhile, satellite systems are evolving from communication relays into regenerative sensing, computing, and intelligence platforms. This article introduces space computing as a collaborative large AI inference infrastructure, where satellite orbital data centers not only process space-generated data, but also support earth AI workloads. We present SAGE-SD (Space-Air-Ground Elastic Speculative Decoding), a new framework that orchestrates terrestrial clouds, aerial/edge nodes, and compute-enabled satellites for collaborative AI inference. SAGE-SD places lightweight token drafting close to ground users, while using orbital platforms as delayed but valuable verification, expert, and cache resources. It further integrates task profiling, orbit/link prediction, adaptive partitioning, in-orbit verification, and feedback-driven policy update. Evaluations show the effectiveness of SAGE-SD to increase Token Throughput (TT) for large AI inference tasks, and reduce Time-to-First-Token (TTFT) and Time-Per-Output-Token (TPOT) metrics compared with baselines. Finally, we discuss enabling technologies and open challenges toward future integrated orbital, aerial, and terrestrial intelligence. 

---
# SOM-Gold: Comparative Representation Learning Framework for Hyperspectral Mineral Exploration 

**Authors**: Cheng Wang, Ayush Bansal, Ehsan Farahbakhsh, Rohitash Chandra  

**Link**: [PDF](https://arxiv.org/pdf/2612.02464)  

**Abstract**: Unsupervised machine learning methods have played a prominent role in hyperspectral mineral exploration, where labelled geological data are scarce and expensive to acquire. A conventional approach in this setting is to apply dimensionality reduction followed by a separate clustering step. The Self-Organising Map (SOM) provides an alternative by learning a topology-preserving representation and grouping spectrally similar observations within a single unsupervised framework. In this paper, we present a comparative representation learning framework for hyperspectral mineral exploration, comparing SOMs with selected dimensionality reduction methods combined with $k$-means clustering. The dimensionality reduction methods include principal component analysis (PCA), canonical autoencoders (CAE), and stacked autoencoders (SAE). We utilise EnMAP hyperspectral imagery covering approximately 900~km$^2$ of the Tibooburra gold district in northwestern New South Wales, Australia. Our objective is to discriminate metamorphic Kanimblan basement from surrounding sedimentary cover, where known alluvial gold workings are concentrated around basement margins. The results show that overall accuracy favours the dimentionality reduction with $k$-means approaches (0.879--0.897), largely reflecting the dominance of the Cenozoic cover. In contrast, the SOM achieves the highest balanced accuracy (0.563) and Kanimblan basement recall (0.766), compared with the dimensionality-reduction approaches. These findings demonstrate the importance of exploration-oriented evaluation for unsupervised hyperspectral mapping and highlight the potential of topology-preserving representation learning for reconnaissance mineral exploration. 

---
# Bipartite Edge Recovery in Formalized Mathematics 

**Authors**: Bockman Cheung, Ryan Divan, Eli Perman, Justin M. Baker, Matthew Sottile, Andrea L. Bertozzi  

**Link**: [PDF](https://arxiv.org/pdf/2612.02458)  

**Abstract**: Several major recent breakthroughs in mathematics were enabled by machine-driven, large-scale autoformalization of mathematics, with the translation of whole papers and textbooks into machine-checked libraries. However, there remains an open problem of verifying that the two representations, a natural-language (NL) source and a formal-language (FL) library, are equivalent. We model the pairing as a bipartite knowledge graph (KG) whose cross-edges, labeled \emph{formalizes}, link NL statement(s) to the corresponding FL declaration(s). We study the recovery and generation of these cross-edges as a link-prediction problem. Recovery predicts human-labeled cross-edges between existing NL-FL corpora; generation is autoformalization of NL that produces these cross-edges together with the formal declarations. These problems are particularly challenging as they may be sparse and many-to-many: a statement may be split into several declarations, a declaration may serve several statements, and many vertices may have no counterpart. We leverage community-developed projects with labeled \LaTeX{} (NL) and Lean (FL) cross-edges to train a model combining gradient-boosted edge scores, a global assignment that may leave a statement unmatched, and deferral of uncertain edges to an LLM. Across six projects, our pipeline improves edge precision and $F_1$ over an LLM-only baseline at less than half of its API cost, and it transfers to improved formalization of research mathematics. 

---
# WorldEdge: Persistent Task-Driven World Expansion 

**Authors**: Liantian Shan, Runyi Yang, Yang Zhang, Chuling Li, Yuqi Lin, Jialin Yu, Zhenyu Zhang, Danda Pani Paudel, Mengyue Yang  

**Link**: [PDF](https://arxiv.org/pdf/2611.38361)  

**Abstract**: Recent advances in 3D generation have enabled diverse and interactive environments, yet most approaches focus on constructing isolated scenes rather than persistent worlds that evolve across tasks. Supporting such worlds requires accommodating new task demands while preserving existing structures and the consequences of past interactions. We introduce WorldEdge, a framework for persistent task-driven world expansion that couples task generation, world construction, and optional execution feedback. Given the current world and its interaction history, WorldEdge generates feasible tasks that guide the addition of connected rooms with task-relevant objects, validated layouts, and articulated structures. Each expansion preserves existing geometry, object identities, and interaction states, while execution feedback can inform subsequent tasks. We construct a task dataset containing 480 scenes and 3,581 tasks. Experiments demonstrate improved task-conditioned environment generation, history-dependent task generation, and layout validity over existing methods. WorldEdge achieves a 98.9% yield in symbolic next-task generation, with only 0.53% object collisions in generated layouts. WorldEdge further provides persistent interactive environments for evaluating robotic policies and video world models, advancing the construction of 3D worlds that grow with successive tasks and interactions. Our code and data will be available soon. 

---
# Uncertainty-Aware Semantic Decoding for LLM-Based Sequential Recommendation 

**Authors**: Chenke Yin, Li Fan, Jia Wang, Dongxiao Hu, Haichao Zhang, Chong Zhang, Yang Xiang  

**Link**: [PDF](https://arxiv.org/pdf/2508.07210)  

**Abstract**: Large language models have been widely applied to sequential recommendation tasks, yet during inference, they continue to rely on decoding strategies developed for natural language processing. This creates a mismatch between text-generation objectives and recommendation next item selection objectives. This paper addresses this limitation by proposing an Uncertainty-aware Semantic Decoding (USD) framework that combines logit-based clustering with adaptive scoring to improve next-item predictions. Our approach clusters items with similar logit vectors into semantic equivalence groups, then redistributes probability mass within these clusters and computes entropy across them to control item scoring and sampling temperature during recommendation inference. Experiments on Amazon Product datasets (six domains) gains of 18.5\% in HR@3, 11.9\% in NDCG@3, and 10.8\% in MRR@3 compared to state-of-the-art baselines. Hyperparameter analysis confirms the optimal parameters among various settings, and experiments on H\&M, and Netflix datasets indicate that the framework can adapt to differing recommendation domains. The experimental results confirm that integrating semantic clustering and uncertainty assessment yields more reliable and accurate recommendations. 

---
