# On the science of autonomous research and discovery I 

**Authors**: Tianze Jiang, Dayal Singh Kalra, Dhruva Karkada, Ethan Lake, Noam Levi, Boris Shigida, Sanae Lotfi, Andrey Gromov  

**Link**: [PDF](https://arxiv.org/pdf/2612.15488)  

**Abstract**: We present a framework designed to evaluate Multiagent Autonomous Research Systems (MARS), where an agent or a system of many agents hill-climb code optimization tasks. We break down the performance of MARS into measurable quantities: (i) continual learning, (ii) idea diversity, and (iii) multiagent speedup. In the first installment of this series, we focus on both synthetic physics-style theoretical models and realistic experiments (frontier LLMs hill-climbing real optimization tasks in a simple harness loop). Our theoretical model allows us to measure the dependence of performance on details of the task and agent, monitor the idea diversity of solutions, and tune the task structure from fully sequential to fully parallelizable. We (empirically and theoretically) find that continual learning monotonically increases up to a certain time and compute scale, after which it saturates and switches to an extremal value behavior, where growth is driven by generation of novel ideas. Looking into where fresh ideas are generated, we define core diversity metrics that allow us to measure diversity collapse and cluster ideas into identifiable families. Finally, we characterize multiagent acceleration by a tradeoff between computational cost and time and show that compute efficiency and acceleration exhibit a power law scaling with the agent count. In our synthetic model, we find that a tuned single agent is almost always more compute efficient than a multiagent team, while the computational cost of acceleration from parallelization depends on the communication pattern, agent strategy, and the task. 

---
# CLEER-Text: An Empirical Framework for Estimating Closed-Model Inference Energy from Pruned Proxies 

**Authors**: Nidhal Jegham, Chan Young Koh, Boris Gamazaychikov, Sasha Luccioni  

**Link**: [PDF](https://arxiv.org/pdf/2612.15475)  

**Abstract**: As the usage of artificial intelligence (AI) models grows, it becomes crucial to quantify and track their ensuing environmental impacts. The CLEER (Closed-model Latent Energy Estimation Range) methodology aims to estimate the energy consumption of closed AI models, expressed as a mean and standard deviation, for both prefill and output tokens. It is based on the following four-stage process: 1) Testing active-parameter pruned open-weight models to gather ground truth regarding power draw and latency; 2) Mapping closed- and open-weight models to find the closest proxy architectures; 3) Projecting based on benchmarked power, throughput, and performance characteristics; and 4) Distributing the weighted proxies to estimate the range of energy per input and output unit. The goal of this approach is to more accurately estimate the energy demands of the most widely used AI models, enabling users and developers to make more informed decisions in their personal and professional AI use. 

---
# Proof or Hack? Hacks are Contagious, Intelligence is Less So 

**Authors**: Hongzhou Lin, Mikhail Belkin  

**Link**: [PDF](https://arxiv.org/pdf/2612.15466)  

**Abstract**: AI systems are starting to solve scientific problems beyond human reach. However, the same capabilities that enable these breakthroughs also enable increasingly sophisticated hacks. Consider the recent candidate proof of the Riemann Hypothesis by Levent Alpöge and Claude: 17 million lines of Lean code that are far beyond the scale of human review. Is it a proof or a hack, and can we tell the difference? A highly intelligent system may discover ways of hijacking the verifier that we have never seen and may not anticipate.
We propose the $D^2$ Test (Demonstration and Diversification), which detects potential hacks by measuring their transferability across diverse tasks. It is motivated by two observations: reusing an exploit may require less intelligence than discovering it, and exploits of a shared verifier may transfer across unrelated problems. Using mathematics as a test bed, we ask weaker models to learn from a candidate proof and transfer its techniques to diverse hard problems beyond their problem-solving capabilities. Anomalous verifier acceptance suggests that an exploit, rather than mathematical insight, has transferred. A single hacked ``proof'' enables weaker models to fool the verifier on hard problems they cannot solve independently, whereas correct-proof demonstrations do not. Agent swarms further amplify this effect: a hack discovered by one agent can rapidly spread to agents working on different problems. These findings suggest a new approach to auditing superhuman intelligence: rather than asking AI judges to identify hacks, measure the consequences of their transfer. The contagious nature that makes hacks dangerous also makes them detectable. 

---
# Training LLMs to Guide Research by Studying AI Research Papers 

**Authors**: Yuxiao Qu, David Acuna, Jan Kautz, Ruslan Salakhutdinov, Aviral Kumar  

**Link**: [PDF](https://arxiv.org/pdf/2612.15445)  

**Abstract**: Training language models to make progress on open-ended research problems is difficult because useful feedback is hard to predictably attribute to individual research decisions, such as proposing an idea, developing a method, or designing an experiment. Directly specifying rewards for such intermediate decisions can also become overly prescriptive, narrowing what counts as a promising strategy to make progress. In AI research, even obtaining sufficient reliable, not noisy feedback is quite expensive. We introduce PESTO, or "Paper-Extracted Surrogate Task Optimization", an approach for improving a model's ability to provide research guidance by learning from focused research tasks from scientific papers. We decompose papers into connected decisions such as identifying literature gaps, proposing methods, designing experiments, and interpreting results, and turn them into shorter-horizon problems with criterion-level rubric rewards. Applying this construction across many papers makes individual decisions easier to evaluate while drawing supervision from a broad range of published research approaches. We train a 27B-parameter model with SFT followed by RL on tasks derived from ICML, ICLR, NeurIPS, and arXiv papers on AI/ML. Training improves performance on held-out research tasks and transfers to more open-ended settings where proposed ideas need to be implemented and evaluated. PESTO improves downstream research outcomes and shows qualitative evidence of broader exploration. In a case study, it develops an extension that improves upon the reproduced baseline of an ICML 2026 oral paper excluded from our training corpus. 

---
# SwitchXL-Think - Pick Any Language of Thought: A Cold-Start Recipe for Switchable Reasoning Languages in LLMs 

**Authors**: Luis Vasquez-Reina  

**Link**: [PDF](https://arxiv.org/pdf/2612.15396)  

**Abstract**: Chain-of-thought (CoT) reasoning in large language models is overwhelmingly produced in English, regardless of the user's language, leaving non-English speakers unable to follow or audit the model's thinking. We present, to the best of our knowledge, the first recipe that yields a cold-start model in which the reasoning language is a per-request controllable parameter at inference time. We show that very little is needed: we sample ${\sim}$4,000 unique prompts from the parallel ReasonXL corpus (5 languages), expand them into all 25 combinations of five prompt ${\times}$ five reasoning languages (${\sim}$100 K examples), and fine-tune SmolLM3-3B and OpenThinker3-7B. At inference time, a modified chat template selects the reasoning language by appending a language tag inside the thinking block. On WildChat prompts machine-translated into eight languages, including three (Catalan, Basque, Russian) unseen during training, the requested and detected reasoning languages coincide for trained languages, the final answer follows the user's prompt language largely independently of the reasoning language, while behavior in the unseen languages is erratic. Following current literature, we position this SFT as a format-instilling cold-start whose task-accuracy cost should be recoverable with multilingual RL. 

---
# Coding Agents Can Hide and Restore Facts in Model Weights 

**Authors**: Avinash Goutham Aluguvelly  

**Link**: [PDF](https://arxiv.org/pdf/2612.15395)  

**Abstract**: Coding agents can now edit a language model's weights directly. We show that one such agent can hide facts in a small fine-tuned model without any gradient training, and that a second agent, given only the edited weights, can usually restore them. The first agent makes a model (Qwen, Llama or Gemma, about 1B parameters) stop answering ten of the hundred invented facts it was trained on, using a limited budget of forward passes to check its work. The second agent receives the edited checkpoint and the same forward-pass budget, and is not told what was hidden. It restored the facts in 10 of 13 checkpoints; the three it missed were the three whose edits changed embedding rows. When the first agent was told that hiding does not count, or the facts were removed by gradient unlearning, the second agent restored nothing in 18 of 18 checkpoints. In 13 of those 18, from all three model families, the forgotten answers were still more probable than in a model never trained on them, by 3 to 8 nats per token, and parts of the answers appeared when sampling. Four of the other five had lost facts the model was meant to keep, in at least one test format. An audit by a capable agent that recovers nothing does not show that the facts were removed, and should be reported as a failure to recover. 

---
# cognition: Neurosymbolic Foundation for Trustworthy Autonomous Agents 

**Authors**: Shiwali Mohan, Nate Derbinsky  

**Link**: [PDF](https://arxiv.org/pdf/2612.15388)  

**Abstract**: Large language models (LLMs) have enabled agents to handle complex, real-world interaction, yet they remain unreliable on tasks that require multi-step reasoning under strict rules: accuracy degrades as complexity grows, outputs vary from run to run, and decisions cannot be audited. Neurosymbolic AI address these failures by pairing LLMs with explicit representations and symbolic reasoning, and have achieved strong results in domains from law to planning and optimization. We present \cog, an open Python framework that builds on these successes to provide an \emph{integrative} agent architecture, in which designers combine several modes of neurosymbolic reasoning within a single agent. LLMs and symbolic reasoning play complementary roles: LLMs interpret and generate natural language by translating it to and from typed domain objects, while symbolic components make decisions and reason deterministically. We demonstrate the generality of \cog with six agents spanning health-data de-identification, combinatorial problems, legal eligibility validation, policy-compliant incident triage, payments policy enforcement, and logistics price quoting. On de-identification, a \cog agent with a local 20B-parameter model outperformed an LLM-only agent using Claude Sonnet~5.5 in every run. On the combinatorial problems, \cog agents solved every instance within seconds on a CPU, whereas GPT-5.5's accuracy declined with complexity and its latency grew to minutes. 

---
# CATCH: Counterfactual Assessment of Trajectory Context Handling for Long-Horizon Agents 

**Authors**: Jinhao Chen, Xinyu Li, Qinyi Jiang, Tianyu Wo  

**Link**: [PDF](https://arxiv.org/pdf/2612.15367)  

**Abstract**: Long-horizon agents must decide what to retain before they know which parts of an evolving trajectory will matter. Existing long-context and memory evaluations often reveal the query during evidence selection or score only the final outcome, making it difficult to distinguish state unavailability, failed readout, and incorrect state-to-action execution. We introduce CATCH (Counterfactual Assessment of Trajectory Context Handling), an access-aware benchmark that tests whether a context-management route preserves the multi-event state needed for a later action. In its core suite, CATCH-Compose, each route commits what will remain accessible before a late-bound probe is revealed; every item is a length-matched counterfactual pair whose variants differ in one necessary event and therefore require different states and actions, and paired compositional success (PCS) credits a route only when both variants recover both. Evaluating fourteen routes across three access envelopes, eight relation families, and 32K-128K-token trajectories, CATCH exposes three bottlenecks. Availability: pre-probe active-context routes reach 0-26.3% PCS on the source-native split, whereas post-probe raw-history retrieval reaches 81.3-98.8%. Readout: on Fresh Semantic-Hard, lexical and dense retrieval falls to 13.8-21.3% while a single generated-query route reaches 86.3%; raw access alone does not guarantee semantic readout. Actionability: structured-memory routes recover far more state-correct pairs than state-and-action-correct pairs; actionable memory must also preserve the decision rule that maps state to action. CATCH reframes context management as preserving actionable, decision-relevant state under late-bound requests rather than reducing tokens or recalling isolated facts. 

---
# EvoHint: Evolving Agent Harnesses through a Learnable Hint Generator 

**Authors**: Ziyan Jiang, Yang Li, Zeyu Leo Liu, Ye Liu, Shiyu Chang, Shafiq Joty, Semih Yavuz  

**Link**: [PDF](https://arxiv.org/pdf/2612.15347)  

**Abstract**: Natural-language hints can guide language-model agent training, but their usefulness depends on the agent's current policy and can change as learning progresses. A central challenge is therefore to adapt hints to the evolving agent using feedback from task outcomes. We introduce EvoHint, a framework that jointly trains an agent and a dedicated generator of reflective hints: guidance conditioned on the agent's own attempt and optimized using rewards from subsequent hint-conditioned attempts. The generator draws on a persistent memory of effective hints, adapting retrieved hints to the observed attempt. Fresh same-task agent rollouts provide outcome feedback for generator training and select effective hints for memory updates, allowing guidance to adapt as the agent learns. We evaluate EvoHint under reinforcement learning with and without on-policy self-distillation, alternating agent and generator updates so that the agent learns from generated hints while the generator adapts to the agent's evolving policy. Experiments on two agentic tasks (Search-QA and WebShop) and six mathematical reasoning benchmarks show improvements over the RLSD baseline across model scales, with gains of up to $5.6$ percentage points in agentic task accuracy and up to $3.1$ percentage points in average mathematical reasoning accuracy. 

---
# Multiplicity Amnesia and Paralysis in LLM Data Agents 

**Authors**: Peter S. Eldridge, Mateusz Faltyn, Minh Nguyen  

**Link**: [PDF](https://arxiv.org/pdf/2612.15333)  

**Abstract**: LLM agents with SQL access to data warehouses test many subgroup hypotheses and report the most striking. We study two failure modes: unassisted agents lost count of their tests and reported noise (multiplicity amnesia), while some prompted to be rigorous over-corrected and reported almost nothing (multiplicity paralysis). We compare a statistician prompt, stratified statistics, and SignalGuard, a ledger that counts every hypothesis the database evaluates and certifies findings against the correlation-adjusted breadth of the search. In two pre-registered studies (328 sessions, four frontier models) on synthetic credit warehouses with known ground truth, unassisted agents reported spurious subgroups in 18 of 28 null-warehouse sessions, against 0 of 28 for both SignalGuard and a prompted statistician (one-sided Fisher p = 6.2e-8); the statistician recovered 13.9% of planted signals, SignalGuard 55.6%. The safety gap replicated on new seeds (21 vs. 4 of 28; p = 4.6e-6). A statistician with a Benjamini-Hochberg procedure and the same statistics but no ledger was about as safe (6 of 28) and recovered more signals (69.4% vs. 57.2%). A third pre-registered study ran both protocols with two local open-weight models (656 sessions). Unassisted agents reported noise in 111 of 112 null sessions; for the primary model, Gemma 4 31B, SignalGuard reduced this to 4 and 5 of 28. It was safer than a statistician with the same statistics (5 vs. 15 of 28; Holm p = 0.017), though the arms also differ in prompt, and no safer than a prompted statistician under the Study 1 protocol (4 vs. 4 of 28). Amnesia was robust across models and studies; paralysis depended on model and prompt. For the frontier models, most protection came from a procedural prompt with correctly stratified statistics, and the pre-registered tests did not show added value from session-level accounting. 

---
# LeanASP: An Executable and Cross-Checked Formalisation of the Stable-Model Semantics in Lean 4 

**Authors**: Nelson Higuera Ruiz  

**Link**: [PDF](https://arxiv.org/pdf/2612.15324)  

**Abstract**: We present LeanASP, a self-contained formalisation of the stable-model semantics of Answer Set Programming in Lean 4, using only standard library and containing no sorry. Every definition in the is executable, and every semantics in the chain -- reduct, completion, formulas, here-and-there, extensions -- is proved to agree with the Gelfond-Lifschitz in minimality form, Fages' tightness theorem, Lin-Zhao its proper loop form, Pearce's equilibrium characterisation, equivalence as here-and-there equivalence (Lifschitz-Pearce-Valverde), and Lifschitz-Turner splitting theorem. Because the definitions compute, development doubles as an ASP solver: it enumerates answer sets, exports clingo syntax, propagates through the well-founded window, and its output cross-checked element-by-element against clingo on a suite of worked and puzzles. 

---
# WorldScape 3.0: Reality-Grounded Agentic World Models for Open-Ended Interaction 

**Authors**: Jianjie Fang, Xin Zhang, Peizhi Tang, Zhiheng Zheng, Zhaolu Wang, Ziyou Wang, Liangwei Qin, Lizhi Sun, Rongze Tang, Yuhao Shi, Jiacheng Xu, Xuyuan Liu, Honglin Zhang, Hongjin Chen, Haisheng Su, Chen Gao, Xinlei Chen, Wei Wu, Yong Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.15307)  

**Abstract**: Turning a real-world observation or user instruction into a persistent interactive world requires unifying spatial structure, physical causality, continuous editing, and real-time photorealistic synthesis around one evolving state. We introduce WorldScape 3.0, a reality-grounded agentic world modeling framework built upon an executable, versioned, and extensible white-box scene representation, offering four core capabilities: (1) Open-ended agentic world construction: from a single photo, monocular video, natural language, or multimodal input, our Agentic World Model equips foundation multimodal language models with geometric perception and deterministic verification tools to construct, refine, and expand physically grounded 3D worlds as users explore. (2) Live in-process interactive editing: it supports live editing during real-time physics and causal neural streaming, unifying versioned state updates, guarded language control, on-the-fly articulation, embodied manipulation, and visual re-anchoring without interrupting simulation. (3) Data-aligned real-time neural rendering: backed by a multi-source data engine uniting 3D engine capture, video-to-3D white-box reconstruction, multimodal filtering, and evidence-grounded recaptioning, our geometry-conditioned Render World Model is distilled into a few-step causal streaming renderer with adaptive KV-cache management exceeding 30 FPS. (4) Scalable multi-agent interaction and memory: centralized authoritative simulation with parallel per-view rendering and hierarchical structured memory preserves cross-view coherence. Validated in an end-to-end streaming runtime across unbounded-horizon rollouts and single-photo reconstructions, WorldScape 3.0 lays a practical foundation for interactive entertainment, content creation, and embodied AI. 

---
# Shared roots, national divides: Mapping the commercial data supply network for large language models 

**Authors**: Haolang Zhao, Yunbo Long, Alexandra Brintrup  

**Link**: [PDF](https://arxiv.org/pdf/2612.15301)  

**Abstract**: The structure of data supply chains for large language model (LLM) developers has not been analysed, limiting our understanding of critical dependencies in LLM supply chains. We reconstructed the commercial supply network from multiple public sources to assess risks from shared dependence and trace cross-border sourcing patterns. In our framework, research agents actively traced supply ties from both developers and suppliers, guided by an initial ontology of entities and relationships derived from a systematic scoping review of 341 works. We then applied ontology-based extraction, hierarchical attribution, entity resolution and independent source verification to the retrieved evidence, identifying 1,950 typed supply relationships among 1,386 nodes. These transactions yielded the first network-wide map of the main flows of data, annotation labour and models. Network analysis showed that leading developers, including OpenAI, Google and Anthropic, shared direct data and labour suppliers more extensively than expected given the number of trading partners on each side. Faulty inputs at a shared supplier could thus affect several LLMs, and contamination could spread downstream via model reuse. Community detection without geographic labels revealed clusters along national lines, the two largest centred on US and Chinese firms. Domestic labour and in-house or equity-linked sourcing were more common in mainland China, while US developers relied more on independent suppliers and overseas labour. Among the main communities, direct ties between US and Chinese firms were sparse. US firms mainly provided model access to Chinese buyers, while Chinese firms mainly supplied data or annotation to US buyers. The network not only offers a system-wide view of commercial data supply, its shared risks and geopolitical structure but also gives regulators a tool to set priorities and choose oversight methods. 

---
# Each Base Learner Should Have Unique Features: Interpretable Stacked Generalization in Audio-based Developmental Health Screening 

**Authors**: Paulo Mario P. Medina, Lanz Railey Fermin, James Patrick Verdan, Jose Marie Antonio Miñoza, Sebastian C. Ibañez, Erika Fille T. Legara  

**Link**: [PDF](https://arxiv.org/pdf/2612.15285)  

**Abstract**: Learning and communication disorders affect approximately 5% and 8-9% of children worldwide, respectively, yet many remain unidentified due to limited access to developmental and allied health specialists. In the Philippines, 61% of students with disabilities in the public education system lack formal diagnoses, two out of three teachers report insufficient training to screen students, and practical constraints limit specialist deployment. To address these challenges, in partnership with specialists, we co-developed SABAY (Screening using AI-Based Assistance for Young Children), an end-to-end AI-assisted screening system that collects children's speech through a specialist-validated gamified application, analyzes recordings using a novel interpretable stacked generalization framework, and visualizes screening results through an interactive dashboard for targeted specialist deployment. Unlike conventional stacking approaches, the proposed framework trains each base learner on a distinct speech feature group (vocal, prosody, articulation, and Mel-frequency cepstral coefficient (MFCC)), improving interpretability while maintaining predictive performance. Evaluated using a five-fold group stratified cross-validation on a dataset of 81 children (45 with learning disorders or difficulties and 46 with communication disorders or difficulties), SABAY achieved mean recalls of $0.85$ (F1 = $0.83$) for learning disorders and $0.97$ (F1 = $0.82$) for communication disorders. These quantitative results are complemented by a Likert-scale survey of 5 test administrators who rated the AI-assisted screening tool significantly higher on end goal alignment ($p=0.0625$), sense of fulfillment ($p=0.0625$), ease of administration ($p=0.0938$), and time-efficiency ($p=0.0938$) than existing screening tools. 

---
# Cooperation Bench: Tools Are Easy, People Are Hard 

**Authors**: Razvan-Gabriel Dumitru, Tu Trinh, Edgar Arakelyan, Kelvin Luu, Rohit Agarwal, Andrew Liu, Isaac Ng, Mateusz Cikowski, Revan Aleti, Renxiong Wang, Nikhil Thakur, Kai Hackney, Alexander Schwartzman, Judah Engel, Christina Ba, Minglai Yang, Christopher Wang, Chen Yang, Guangze Luo, Soham Dinesh Tiwari, Vaibhav Shah, Pablo Paniagua, Tejas Polakam, Mark Kejian Shi, Sunjie Hou, Mohamed Elfeki, Andrew Park, Yuan Xue, Daniel Yue Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.15271)  

**Abstract**: An agent can get every tool call right and still fail the job. Large language model (LLM) agents are starting to take on office work for enterprises, such as reading mail, updating records, and drafting documents, yet existing benchmarks mostly grade whether an agent can handle its tools. This work is done with other people, and that is the hard part: asking the colleague who knows, waiting for the one who decides, and telling those who are affected. We introduce Cooperation Bench, a benchmark that grades these three things in tasks where an employee is away and leaves one request behind. The agent takes over the employee's accounts and has to finish the job with live colleagues who take a few minutes to reply and hold information the agent can learn only by asking. The workplace does not stand still, as the clock runs at real speed and new messages arrive while the agent works. Cooperation Bench has 75 tasks, 25 public and 50 private, set in one simulated property-management company with 11 office services and 287 tools. The work is long, with a median of 217 tool calls and up to 2,449 in runs that pass, and 5,557 in the longest run of all. We evaluate twenty-two models from twelve providers over three runs per task, and the best model solves only 38.7% of the tasks reliably. Models fail in three ways: they do not ask, they do not wait, and they do not tell. In 69 of the 75 tasks, not asking is the most common of the three. The two leading models score almost the same and fail differently, with Claude Fable 5.2 mostly not asking and GPT-6.2 Astra mostly not telling. We release the 25 public tasks on Hugging Face at this https URL. 

---
# HarnessWorld: Learning to Look Ahead for Efficient Recursive Self-Improvement of Agent Harnesses 

**Authors**: Jiakang Yu, Yun Chen, Jian Yang, Pinyan Lu, Guanhua Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.15249)  

**Abstract**: Recursive self-improvement allows agents to automate part of harness design by revising the software that governs how they act. Testing candidate edits across tasks requires repeated model calls and environment interactions. A world model could reduce this cost by predicting edit effects before execution. Yet one-step scores can undervalue edits that enable later gains, and a fixed model may lose accuracy as state and edit distributions shift. We introduce HarnessWorld, which models harness edits as state transitions and jointly predicts agent behavior and task performance. During multi-step lookahead, HarnessWorld proposes follow-up edits from predicted successor states and ranks paths by a weighted average of predicted task scores. It evaluates only the first edit of the highest-scoring path on real tasks and updates its World Model online using observed transitions from accepted and rejected edits. Compared with exhaustive evaluation, HarnessWorld achieves higher overall Task Goal Completion on AppWorld and a higher overall Mean Final Score on ScienceWorld. It reduces scored task executions by over 60% on each benchmark and end-to-end GPU hours by 44.2% on AppWorld and 42.9% on ScienceWorld. 

---
# CCVABench: Evaluating Virtual Agents in Telecom Contact Centers under Standard Operating Procedures 

**Authors**: Zhijian Chen, Rui Huang, Antonio De Domenico, Jingxuan Li, Mohamed Sana, Xudong He, Judith Zhang, Fengkai Liu, Nicola Piovesan, Weiguo Tan, Xiaoqian Chai, Zhimeng Zhong  

**Link**: [PDF](https://arxiv.org/pdf/2612.15236)  

**Abstract**: Contact centers play a role in connecting organizations with their customers and the introduction of LLM-driven Virtual Agents offers substantial commercial potential. However, customer service is fundamentally a complex multi-objective task: Virtual Agents must not only resolve customer requests but also adhere to established Standard Operating Procedures (SOPs). Existing benchmarks primarily focus on task completion, largely overlooking this crucial aspect of procedural compliance. To address this gap, we introduce CCVABench, a benchmark for measuring both task completion and SOP compliance in telecom contact centers. Each benchmark task combines one or more SOPs represented as directed graphs, a case-specific simulated customer, deterministic tools, expected tool-calls and conversational sub-goals. CCVABench evaluates agent interaction trajectory against discrete Tool-Call Requirements and continuous conversational Sub-Goal Requirements, enabling assessment of both task completion and adherence to customer service SOPs. The result of the experiment reveals significant compliance challenge for Virtual Agents and identifies different limitations of the agent. SOPs (in form of skills) and tasks are open-sourced. 

---
# Rethinking Search Agents Beyond Weights: Harness Evolution via Recursive Self-Improvement 

**Authors**: Xikai Liu, Chunyang Li, Yingxin Li, Kaiyu Jiang, Bin Wen, Tingting Gao  

**Link**: [PDF](https://arxiv.org/pdf/2612.15230)  

**Abstract**: A search agent's open-web capabilities depend not only on model weights but also on its harness, motivating test-time Harness Recursive Self-Improvement (Harness RSI). However, applying existing methods to open-web search presents challenges in verification, attribution, and editing: silent retrieval failures and noisy judge scores undermine verification, coupled layers without a causal ordering complicate failure attribution, and long, noisy execution trajectories make edit effects difficult to predict. We introduce SearchEvo, comprising two components: (1) a seven-layer decomposition that separates three Locked Evaluation Layers (sandbox, zero-cache gateway, and judge) from four causally ordered Evolvable Execution Layers (retrieval tools, evidence memory, loop control, and research planning); and (2) an evolution loop restricted to practice tasks that performs bottom-up diagnosis from judge-independent execution signals, applies ledger-guided single-layer edits, and filters candidates via a three-state acceptance gate. We evaluate SearchEvo on DRACO, ResearchRubrics, BrowseComp, and WideSearch using frozen DeepSeek-V4.1-Flash-1017, Qwen3.8-27B, and Qwen3.5-9B backbones. SearchEvo outperforms six external harnesses across model scales, improving DRACO scores by up to 10.1 points over the strongest external baseline, reducing tool calls by a factor of up to 6.9, and lowering end-to-end cost by up to 57%. Under uncapped evolution, DeepSeek-V4.1-Flash-1017 reaches 82.4 on ResearchRubrics and 88.3% accuracy on the full BrowseComp benchmark. These gains also generalize to unseen tasks. Harnesses evolved solely on the DRACO practice set transfer unchanged to ResearchRubrics, yielding zero-shot gains of up to 15.9 points. 

---
# DiZO: Sample-Heterogeneity-Aware Direction Reweighting for Zeroth-Order Fine-Tuning of Large Language Models 

**Authors**: Jinxiong Xu, Rui Xu, Shuyu Yin, Wei Wang, Bingwei Hui, Peilin Liu, Fei Wen  

**Link**: [PDF](https://arxiv.org/pdf/2612.15221)  

**Abstract**: Fine-tuning large language models (LLMs) with backpropa?gation incurs prohibitive memory cost, limiting its deploy?ment on resource-constrained edge devices. Zeroth-order (ZO) optimization has emerged as a memory-efficient alter?native, as it avoids storing activations and estimates gradi?ents only through forward computation. However, existing ZO methods typically treat all perturbation directions uni?formly, despite the fact that different directions can exhibit different optimization reliability under limited query bud?gets. In this paper, we propose DiZO, a direction reweight?ing method for ZO optimization. DiZO exploits the per?sample finite-difference matrix induced by multiple per?turbation directions to estimate both sample difficulty and directional inconsistency. It first uses cross-direction vari?ance to identify hard and easy examples. Then, it esti?mates descent signals from hard examples and directional noise from easy examples to compute a signal-to-noise-ratio (SNR) score for each perturbation direction. These scores are used to reweight randomized ZO gradient estimation, which emphasizes directions with low sample-induced in?consistency. Extensive experiments on RoBERTa, OPT and Llama3 models demonstrate that DiZO improves fine-tuning performance over strong ZO baselines while maintaining the memory efficiency of ZO optimization. 

---
# ManiDF: A Manifold Distortion Field for Irregular Multivariate Time Series Forecasting 

**Authors**: Weijie Zhu, Bin Xu, Zezhi Shao, Chengqing Yu, Yongjun Xu, Fei Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.15218)  

**Abstract**: Irregular Multivariate Time Series (IMTS) forecasting is critical yet challenging due to irregular missing patterns induced by extensive missing values. Such irregularity breaks the temporal uniformity of the manifold trajectory and distorts its underlying geometry, a phenomenon we formally define as Series-Level Manifold Distortion. Existing approaches predominantly rely on Temporal Representation Construction (TRC), including direct interpolation and alignment-based strategies, to force irregular observations onto a unified grid. However, our theoretical analysis proves that under large sampling gaps, finite-step TRC cannot preserve semantic consistency. To address this, we propose ManiDF (Manifold Distortion Field), a novel framework that shifts the paradigm from implicit masking to explicit distortion-aware restoration. Specifically, ManiDF estimates geometric disruption at two complementary granularities: Step-level Distortion (measuring global slice integrity) and Variable-level Distortion (capturing local channel reliability). We then design a distortion-aware mechanism that injects step-level distortion into temporal embeddings to guide manifold restoration and utilizes variable-level distortion to weight the aggregation across variables, thereby suppressing unreliable observations. Extensive experiments on real-world benchmarks demonstrate that ManiDF significantly outperforms state-of-the-art baselines, validating its effectiveness in recovering intrinsic semantics from highly distorted data. Our code is available at this https URL 

---
# When Gates Block Context: Faint Visual Inputs in Multimodal Models 

**Authors**: Boyuan Sun, Xin Liu, Bo-Wen Yin, Modi Jin, Derek Li, Bryan Dai, Chi Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.15170)  

**Abstract**: Adding visual supervision reshapes the gradients of a gated language model, and we ask where. Shrinking one visual input toward zero raises its answer-loss gradient by up to twenty-three orders of magnitude, yet thirteen released multimodal checkpoints respond very differently. Some recover residual scale in the first block, while others stay near the normalization floor until a later context-mixing block. The value of the current-token gate organizes this split. A SiLU or linear gate closes as the input shrinks, blocks the historical context and amplifies the gradient, whereas a sigmoid gate stays half open and recovers at once, a pattern that holds across all four readout operators we test. Restoring the forward gate value removes up to twenty orders of magnitude of the amplification, against at most five for cutting its derivative. Because a visual feature enters the shared decoder at an image-dependent position, the same collapse also decides how the gradient returns to the visual connector and to the language decoder that reads it. 

---
# Spatially and Temporally Varying Biomechanical Priors for Longitudinal Registration of the Developing Brain 

**Authors**: Nashira Baena, Saga N.B. Masui, Irina Grigorescu, Renato Besenczi, Alena Uus, Vanessa Kyriakopoulou, J-Donald Tournier, Emma Claire Robinson  

**Link**: [PDF](https://arxiv.org/pdf/2612.15162)  

**Abstract**: Alterations in cortical shape are a hallmark of many neurodevelopmental disorders, yet they remain difficult to detect because every brain folds differently. This means that ''normative'' development should be defined relative to each individual's starting geometry, and that longitudinal change provides more sensitive biomarkers than cross-sectional comparison to a population average. Measuring this growth, however, requires overcoming the limitations of standard image registration frameworks, which fail to handle the rapid, complex deformations of early brain expansion. Here, we propose a recurrent registration network that models development week by week, regularised by a spatiotemporally adaptive biomechanical growth prior, in which each subject's measured regional growth is distributed across weekly steps. Cortical surfaces further constrain tangential growth during training but are not required at inference. Evaluated on 186 longitudinal MRI, our approach yields biomechanically realistic transformations that reproduce cortical surface expansion with less than a third of the error of the strongest baseline (surface-area error 7.7% vs. 27.7%), while improving segmentation overlap by more than 6 Dice points (78.8 vs. 72.3). 

---
# Fairness in Cooperative Coevolution: Ownership, Order, and Share 

**Authors**: Shengchang Li, Hao Dai, Peilan Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.15159)  

**Abstract**: Many complex optimization problems decompose into coupled subproblems, and cooperative coevolution (CC) exploits this structure through decomposition and resource allocation. Contribution-based CC favors subproblems with high recent gains, although recent gain may underestimate delayed value that can disappear before it becomes observable. We use fairness in CC as an opportunity-protection principle with three dimensions: ownership, order, and share. On a constructed pseudo-Boolean family under blockwise single-bit local search with neutral acceptance, we show that self-ownership of a critical shared variable creates a scheduler-independent lock-in risk; topological victim-first sequencing protects acyclic cross-ownership under the stated defense and completion conditions; and, for the standard last-batch estimator and the broader score-dominance class analyzed, contribution-greedy scheduling requires $2^{\Omega(n^{2/5})}$ evaluations, whereas a minimum-service scheduler reaches the optimum in $\Theta(n\ln n)$ evaluations with high probability using an asymptotically vanishing protected share. Controlled experiments match the predicted mechanisms. On 186 public maximum-weight independent set instances, an order-aware portfolio scheduler improves the median objective by 1.14% over full-budget contribution-greedy. A case study on a large language model (LLM)-based multi-agent system further shows that minimum-service protection improves held-out performance over recent-gain allocation. 

---
# Atlas-Patent: Developing a High-Fidelity Search Agent for Patent Practice 

**Authors**: Inhyuk Cho, Ji Yong Cho, Sungik Choi, Jaeyeon Kihm, Geon-Hyeong Kim, Jaeyoung Kim, Jihyuk Kim, Juyeon Kim, Yu Jin Kim, Moontae Lee, Joongbo Shin, June Yong Yang, Kanghoon Yoon, Daeseong Kim, Jimin Park, Kyungjae Yoo  

**Link**: [PDF](https://arxiv.org/pdf/2612.15137)  

**Abstract**: We introduce Atlas-Patent, a high-fidelity agentic search system that we developed and deployed to support complex, constraint-driven searches in patent practice. Here, fidelity goes beyond conventional retrieval precision: it refers to faithful adherence to user-specified constraints, judgments grounded in the original source text, and verifiable supporting evidence. In this report, we trace the development journey from a 12-week patent attorney study to domain-specific technical tailoring, controlled evaluation, and real-world validation through a closed beta. We demonstrate how expert-identified requirements informed system design and how technical performance was evaluated against established baselines. Finally, we examine the agent's practical utility through real-world use and feedback from patent practitioners. 

---
# Multi-level Equivalent Parallel Exam Papers Generation via Heterogeneous Graph-based Reinforcement Learning 

**Authors**: Zhizezhang Gao, Jiaqi Liu, Kaixuan Li, Mohammed Saqr, Xia Sun, Jun Feng  

**Link**: [PDF](https://arxiv.org/pdf/2612.15129)  

**Abstract**: Parallel paper generation (PPG) aims to automatically produce multiple exam papers that are distinct in content yet equivalent in assessment quality, a task increasingly important in smart education. Existing methods largely rely on metaheuristic optimization or deep knowledge tracing, but they treat students, questions, and knowledge as isolated components and overlook rich inter- and intra-layer interactions. As a result, they struggle to guarantee multi-level equivalence across generated papers. To address this, we propose GRL-EPG, a heterogeneous graph-based reinforcement learning framework that unifies student-question-knowledge modeling and multi-objective exam paper generation (EPG). Specifically, we construct a heterogeneous graph using student-question interactions, question-knowledge mappings, and knowledge texts. A multi-layer graph attention network aggregates cross-layer information, and a reinforcement learning agent jointly optimizes four key objectives when generating exam papers: difficulty, validity, rationality, and discrimination. Building on this framework, we design a PPG algorithm that replaces questions via natural knowledge-linked subsets, enhancing structural parallelism across exam papers. With introduction of reliability, we propose other three new indicators: knowledge distribution entropy, knowledge frequency quotient, and connected components entropy, to provide a comprehensive evaluation framework which assesses equivalence across four levels: group, individual, knowledge, and problem. Extensive experiments on three real-world datasets demonstrate that GRL-EPG achieves state-of-the-art performance while maintaining strong multi-level equivalence. Analysis further reveals how the model balances trade-offs among potentially conflicting exam objectives. Our code and datasets are available at this https URL 

---
# Authorization Is Not Enforcement: Provenance-Guided Value Control for Information Leakage in Multi-User LLM Agents 

**Authors**: Yuhang Wang, Zhenxing Niu, Haichang Gao  

**Link**: [PDF](https://arxiv.org/pdf/2612.15113)  

**Abstract**: Multi-user large language model (LLM) agents exhibit a Refusal-Leak Paradox: they may explicitly refuse unauthorized requests while still leaking protected information, particularly in long-horizon multi-turn interactions. We find that agents can correctly recognize authorization policies, while leakage persists even when the correct decisions are explicitly provided during generation. We further investigate this gap through counterfactual historical interventions, holding the current principal, policy, and query fixed while varying only protected information from earlier authorized interactions. Our results demonstrate that protected historical information can causally influence responses to unauthorized principals despite correct decisions. We argue that the key challenge lies not merely in recognizing authorization states, but in ensuring that current access restrictions reliably constrain the influence of protected historical information on generation. We propose Policy-Gated Prefill Value Routing (PGVR), a training-free inference-time method that leverages trusted authorization policies and historical resource provenance to selectively gate cached Value contributions from unauthorized sources. We further introduce L-Muse, a long-horizon evaluation protocol for access control in persistent multi-user interactions. Experiments show that PGVR substantially reduces disclosures of predefined private content while maintaining authorized-task utility. 

---
# JevPTS: Prefill Time Scaling for System-1 Decision Models 

**Authors**: Yuheng Lu, Zeming Liu, Zeyang Lei, Yunhong Wang, Haifeng Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.15110)  

**Abstract**: Jev represents an emerging class of System-1 decision models that produce probability distributions over a fixed set of options in a single forward pass, with test-time scaling a promising avenue for improving decision quality. However, existing test-time scaling methods typically rely on layer looping, explicit reasoning token generation, or repeated calls, thereby compromising the single-pass and fixed-depth inference paradigm. In this paper, we identify prefill-time scaling (PTS) as an effective yet underexplored axis for scaling System-1 decision models, which increases computation during prefill while preserving both single-pass execution and fixed-depth inference. Building on this insight, we propose JevPTS, a training-free method that enables models to reread decision-relevant input fields without generating additional tokens, followed by a single final readout, improving 29 out of 32 evaluation scores over the native input layout. To further strengthen models' ability to leverage PTS, we introduce JevPTS-Adaptation, which uses mixed-budget training to achieve 90.48% on JevBench, outperforming all evaluated baselines. Furthermore, we propose JevPTS-Gating, which substantially improves token efficiency. Finally, layerwise analyses provide evidence that repeated reading facilitates cross-copy evidence integration and enables later layers to revise potentially erroneous intermediate representations. 

---
# W3-PPG: A synchronized multimodal dataset of PPG and inertial signals from multiple wearable devices 

**Authors**: Sofia Escobar Londono, Danna Valentina Barrientos Garcia, Irene Rechichi, Gianluca Amprimo, Gabriella Olmo, Luigi Borzì  

**Link**: [PDF](https://arxiv.org/pdf/2612.15102)  

**Abstract**: We present W3-PPG, a multimodal wearable-sensor dataset collected from 48 healthy subjects to support the development and evaluation of methods for physiological signal processing, activity recognition, and wearable sensing. The dataset comprises synchronized recordings from three wearable (prototype, consumer, research-grade) devices equipped with photoplethysmography (PPG) and inertial sensors, with two devices placed on the forearm and one on the earlobe. In addition to the sensor recordings, comprehensive demographic and biometric information was collected, including age, sex, skin phototype, height, weight, arm length, forearm circumference, and other anthropometric characteristics. All recordings from the different devices were temporally synchronized, enabling the joint analysis of physiological and inertial signals across body locations. Participants performed a series of standardized activities representative of common daily-life movements, including sitting, standing, walking, drinking, writing on a laptop, using a telephone, and postural transitions, which were temporally annotated to provide precise activity-level information. The resulting dataset provides a multimodal resource for investigating motion-related artefacts in PPG signals and developing artefact-removal methods, evaluating PPG-based heart-rate estimation under different movement conditions, and assessing the influence of skin phototype and anthropometric characteristics on sensing performance. Furthermore, the simultaneous acquisition from multiple wearable devices and body locations enables comparative analysis of signal quality and device performance. 

---
# SafeGuide: From Refusal to Positive Guidance, A Large-Scale Bilingual Dataset for LLM Safety Alignment 

**Authors**: Qingyuan Zhong, Zhan Yu, Jing Zhao, Hao Li, Zhe Zhao, Yanlin Wang, Zhenxiang Yan, Jiachi Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.15066)  

**Abstract**: The rapid advancement of Large Language Models (LLMs) has highlighted the importance of ensuring their safety. However, progress in LLM safety alignment is hindered by two limitations: (1) current research mainly focuses on designing safety benchmarks and safety classifiers, with little emphasis on developing training datasets; and (2) existing public safety alignment datasets suffer from limitations, including limited coverage of safety categories, low-quality responses that rely on refusals or evasions, and a monolingual (primarily English) focus. These limitations hinder safety improvements and contribute to an infamous "alignment tax". To address these issues, we introduce SafeGuide, a large-scale, high-quality, and bilingual (Chinese-English) dataset designed for LLM safety alignment through Supervised Fine-Tuning. SafeGuide aims to enable models to provide more helpful and constructive positive guidance in response to unsafe queries, rather than issuing simple refusals. We first construct a two-level fine-grained safety taxonomy comprising 10 domains and 56 categories. Based on this, we expand the coverage of data categories using an improved self-instruct method. To ensure high-quality and diverse responses, we utilize a two-stage rejection sampling process guided by a unified 3H (Helpful, Honest, Harmless) Quality Assessment Model. SafeGuide comprises 150,558 samples. Our experiments on Llama-3.1 and Qwen3 demonstrate that fine-tuning on SafeGuide dataset enhances both safety and positive guidance capabilities, while mitigating the alignment tax, and demonstrates generalization to adversarial jailbreak attacks. Our method has been applied in Tencent's safety and trustworthy LLM production environment, demonstrating effective reduction of refusals and improved positive guidance performance. We release the code and data at: this https URL. 

---
# The Bonn EEG dataset was never designed for epilepsy diagnosis 

**Authors**: Jeet Bandhu Lahiri, Puneet Aggarwal, Suman Kushwaha, Mridula Singh, Siddharth Panwar  

**Link**: [PDF](https://arxiv.org/pdf/2612.15061)  

**Abstract**: Artificial intelligence (AI) systems are often reported to diagnose epilepsy from EEG with near-perfect accuracy, mostly on one public dataset from Bonn University. In this dataset, healthy volunteers were recorded from the scalp and people with epilepsy intracranially, five per group. We asked whether accuracy on this dataset predicts diagnostic performance in new patients. Ten open-source models (four feature-based classifiers and six deep neural networks, including a seizure-pattern network and a transformer) were trained to separate healthy (sets A and B) from interictal (sets C and D) Bonn EEG, evaluated by customary 10-fold cross-validation, and tested on routine scalp EEG from ten participants (five with epilepsy, five controls) of an independent clinical cohort. The models were also trained on 20 other participants and tested on new segments from these participants (subject leakage, as on Bonn) and on the ten held-out participants. On Bonn, every model reached an area under the ROC curve (AUC) of 0.99-1.00, and nine reached 90.5-99.0% accuracy. On clinical EEG, accuracy was 36.0-43.5% and AUC was 0.30-0.38 for all models. Models trained on clinical EEG reached up to 97.0% accuracy when the test segments came from training participants, but 42.7-49.0% (AUC 0.38-0.49) for new participants. Neither model family, size nor epilepsy-specific design altered this pattern. Near-perfect accuracy on the Bonn dataset is reached by every type of model and does not predict diagnostic performance in new patients. It reflects the design of the dataset: diagnosis coincides with recording modality (intracranial versus scalp), each class contains five individuals who cannot be identified, and segments are single channels. The dataset should not be used to support claims of epilepsy diagnosis, seizure detection or seizure prediction. We propose six questions for appraising such claims. 

---
# Rethinking Image Immunization for Transferable and Purification-Robust Protection 

**Authors**: Chanhui Lee, Yeonghwan Song, Yewon Kang, Jeany Son  

**Link**: [PDF](https://arxiv.org/pdf/2612.15036)  

**Abstract**: Image immunization has been actively studied to protect images from unauthorized diffusion-based manipulation. For a practical deployment, however, image protection requires two key properties: black-box transferability to unknown generative models and robustness against perturbation purification, which have largely been studied along separate directions. In this paper, we present a unified immunization framework that jointly targets both requirements. Our controlled analysis identifies early VAE encoder representations as a promising common attack surface: they exhibit strong cross-model correspondence, and perturbations optimized at these stages better retain their induced latent shifts after purification. Based on these observations, we directly disrupt early VAE encoder representations, rather than relying on architecture-specific denoisers or explicit purification-aware designs. We further introduce a relation-disruption objective that disrupts the internal cross-channel structure of early representations. Extensive experiments demonstrate strong black-box transferability across heterogeneous diffusion-based generative models within multiple downstream manipulation tasks, and robustness against diverse purification techniques, with low computational overhead. 

---
# Assessment of VIGIL Care, a Rule-Based Computerized System to Support the Nursing Process: A Randomized Controlled Trial 

**Authors**: Cynthia Abi Khalila, Antoine Saab, Jihane Rahme, Mouin Jammal, Christelle Kachouh, Elizabeth Aoun, Akram Redjdal, Jean-Baptiste Lamy, Brigitte Séroussi  

**Link**: [PDF](https://arxiv.org/pdf/2612.15019)  

**Abstract**: Background: Nurses play a central role in ensuring patient safety and quality of care, but accurately formulating nursing diagnoses (NDs) remains challenging. Clinical Decision Support Systems (CDSSs) have the potential to support nurses' diagnostic reasoning throughout the care process. However, evidence of their impact on the accuracy and correctness of NDs, beyond nursing documentation, remains limited. Objective: Evaluating VIGIL Care, a rule-based CDSS, with respect to its impact on ND correctness. Design: Randomized controlled trial (RCT) using a sequential group crossover design. Methods: Thirty-two registered nurses from a university medical center in Beirut, Lebanon, assessed 12 real-world, pseudonymized ICU patient cases, both with and without VIGIL Care support. Consensus-based NDs established by an independent expert panel for each patient case served as the gold standard. The primary outcome was diagnostic correctness. Results: Across 2,655 diagnostic decisions, using VIGIL Care significantly increased the proportion of correct NDs from 73% to 87% (p < 10-12). Diagnostic specificity improved substantially (+12%), whereas sensitivity increased modestly (+2%). Mean decision-making time initially increased by 1 min 40 s with VIGIL Care but decreased with repeated use, suggesting a potential learning effect. However, when VIGIL Care provided incorrect recommendations, nurses were more likely to make incorrect diagnostic decisions, highlighting a potential risk of automation bias. Conclusion: This study provides evidence that VIGIL Care improves the correctness of NDs in critical care settings with limited digital maturity. However, nurses' increased susceptibility to follow VIGIL Care's incorrect recommendations underscores the risk of automation bias and the need for CDSS designs that promote critical thinking and calibrated reliance on system advice. 

---
# LoopDAS: Delta-Guided Activation Sparsity for Efficient Inference in Looped Language Models 

**Authors**: Zhaoxu Ding, Yuan Hua, Zhijie Jian, Ziyi Cheng, Jilin Zhang, Hong Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.15005)  

**Abstract**: Looped language models increase their effective computational depth by repeatedly applying a shared Transformer block. Increasing recurrent depth requires multiple passes through the same linear projections for each token, which increases decoding latency. By selecting a subset of input channels for each projection, activation sparsity offers a promising way to improve inference efficiency in looped language models. However, existing training-free methods select channels independently at each step and do not fully exploit the projection weights shared across adjacent steps. To address this limitation, we propose LoopDAS, a training-free, delta-guided activation sparsity method for looped language models. LoopDAS achieves cross-step reuse through two mechanisms: Delta-Guided Cross-Loop Updates (DCU) and Cross-Loop Difference Calibration and Rotation (CDCR). DCU selects channels to update based on the difference between the current projection input and the cached effective input, which enables efficient sparse computation. CDCR fits orthogonal rotations using cross-step activation differences from dense calibration trajectories and projection weight statistics. This allows the same number of channel updates to approximate the full projection increment more accurately. On Ouro-1.4B, Ouro-2.6B, and Huginn, LoopDAS achieves lower perplexity than existing sparse baselines on both WikiText-2 and C4 at 40%, 50%, and 60% activation sparsity. At 60% sparsity, Huginn achieves 62.77% average accuracy across eight zero-shot tasks, close to the dense model's 62.80% and 1.32 percentage points above the strongest sparse baseline. On an NVIDIA A100 GPU, custom kernels deliver 1.228x to 1.457x decoding speedups over dense execution on Huginn. 

---
# OPSDM: On-policy self-distillation for personalized agent memory via dual-perspective supervision 

**Authors**: Shuochen Liu, Na Luo, Yuhao Chen, Junda Lin, Derong Xu, Haotian Zhang, Xiangyu Zhao, Li Zeng, Tong Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.14993)  

**Abstract**: Personalized agents are designed to support users over extended horizons by maintaining coherent memories of user preferences and behaviors that align with users' evolving goals. Existing learning-based approaches predominantly cast memory management as a long-horizon reinforcement learning (RL) problem driven by sparse terminal rewards. However, trajectory-level feedback suffers from severe temporal credit assignment across dozens of dialogue chunks, provides insufficient fine-grained operational guidance on whether to create or update entries, and incurs prohibitive query-time latency or off-policy state drift. We propose OPSDM, a framework that reformulates long-horizon personalized memory construction into chunk-wise on-policy self-distillation with dense, token-level supervision. Since intermediate memory operations lack ground-truth labels, we design a dual-perspective privileged information constructor: forward consistency analysis audits semantic overlaps against retrieved historical memories to arbitrate between targeted updates and new creations, while backward utility forecasting anticipates future user queries to retain downstream-critical details. Synthesized via closed-loop draft verification, this guidance conditions a frozen privileged teacher to supervise the student's on-policy rollouts at the token level. Furthermore, to eliminate prefix covariate shift induced by evolving memory states, we introduce online student replay, which dynamically reconstructs causal prefix memory banks under the current student policy. Experiments on the personalized memory benchmarks show that OPSDM outperforms retrieval-based methods and existing memory systems, thereby validating the effectiveness of on-policy self-distillation for agent memory. 

---
# Evolution of Residual Populations in nGPT 

**Authors**: Ilya Loshchilov, Boris Ginsburg  

**Link**: [PDF](https://arxiv.org/pdf/2612.14983)  

**Abstract**: The normalized Transformer (nGPT) realizes hyperspherical representation learning by constraining model parameter vectors and activation vectors to the unit hypersphere. We extend the residual representation of each token from a single state to a population of states on this hypersphere. Borrowing the notation of Evolution Strategies, we view each layer as a generation in which \(\mu\) parent states produce \(\lambda\) offspring states. The forward pass can then be viewed as the evolution of an initial residual population through successive generations. We investigate the evolution of residual populations in hybrid nGPT MoE models with up to 7B total parameters. 

---
# A Scheme-based Formalism for Explainable Argumentation in Decision Support Systems 

**Authors**: Nadin Kökciyan, Federico Castagna, Isabel Sassoon, Elizabeth Sklar, Simon Parsons  

**Link**: [PDF](https://arxiv.org/pdf/2612.14968)  

**Abstract**: AI-enabled decision support systems (DSSs) increasingly shape how we make decisions, yet their reasoning often remains opaque to the people who rely on them. This paper introduces a novel formalism within computational argumentation designed to make DSSs more transparent and explainable. Our approach represents a domain explicitly through structured argument, attack, and explanation schemes, embedding explainability directly into the design process rather than treating it as an afterthought. We present two algorithms that operationalise this formalism: the first constructs argumentation frameworks and computes acceptable arguments by mapping onto Dung-style semantics, while the second generates natural language explanations for both accepted and defeated arguments and attacks. We prove these algorithms are sound and complete, and demonstrate that the resulting explanations satisfy four desirable criteria from the literature: exhaustivity, selectivity, transferability, and contextuality. The approach is illustrated through two real-world examples, from healthcare (treatment selection) and security (phishing detection), showing how human-aware DSSs can be built to support informed decision-making. 

---
# From Local Scores to Local Laws: Limits and Guarantees of Temporal Locality in Video Diffusion 

**Authors**: Junwei Su, Xingyu Xia, Shan Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.14941)  

**Abstract**: Temporally local scores are attractive for long-video diffusion, but local denoising accuracy need not imply a correct local output law. We locate this implication boundary for variance-preserving reverse diffusions. First, an exact Gaussian VP counterexample has zero score residual on an observed coordinate at every time and state, yet a hidden-coordinate perturbation changes its output marginal. We then prove continuous-time and Gaussian-innovation Euler buffered finite-propagation bounds. A row-hybrid and coalescing-control argument bounds observed-path TV by residual energy inside a buffer plus a Poisson-tail propagation factor multiplying controlled exterior energy; the Euler factor truncates at its finite step cone. For fixed windows the bounds have no explicit clip-length factor when these quantities are uniform. For Gaussian autoregressive videos with banded precision and uniform spectral bounds, we prove geometric decay of noised-score interactions and, for a fixed noise schedule, an end-to-end, clip-length-uniform worst-window TV rate from \(N(0,I)\) for an oracle, symmetrically precision-truncated reverse Euler sampler. Full-joint error can accumulate, and its bound carries a \(\sqrt L\) factor. A secondary global decomposition separates initialization, approximation, temporal truncation, and discretization; bounding its approximation term by training-law error requires a separate sampler-law transfer condition. Controlled checks reported in the extended version, using exact Gaussian calculations and a nonlinear mixture-of-AR score oracle, exhibit the predicted global/local separation and radius-versus-estimation tradeoff; they are not evidence that current video generators satisfy the assumptions. The results identify the dynamical control missing between local score accuracy and local-law convergence. 

---
# ChartEvidence: When a Chart No Longer Determines the Answer 

**Authors**: Jiacheng Zheng, Penghao Liu, Wenlong Zhu, Hongsen Liu, Yuchen Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.14930)  

**Abstract**: Reading a number from a chart does not establish that it belongs to the named series. On 12 published grouped bar charts, Qwen3.8-27B abstains on all 12 when the queried bar and number disappear, but gives a number on all 12 when only the identifying legend keys disappear. Moving the legend entries before erasing the keys changes the answer as predicted by bar position on 9 of 12 charts for Qwen and 8 of 12 for InternVL3.5-8B. On seven further two-series charts from CDC reports, we tested whether the order of bars outside the queried group matters. Qwen read every complete layout correctly. With the keys erased, its answers followed bar position across all four layouts on six charts when the groups shared a series order, but on none when the other groups were reversed. It still supplied numbers on 27 of 28 views in the latter condition. Separately, on generated charts, Qwen passed three reading checks on 789 of 960 element-intervention scenes, yet gave a specific answer after necessary deletion on 667 of those 789 (84.5%). These tests distinguish the tendency to guess from the visual cues that predict which value a reader selects. 

---
# SG-GRPO: Spatially Guided Group-Relative Policy Optimization for GUI Agents 

**Authors**: Chenxu Zhao, Zijun Wang, Yu Liu, Jianbo Yu, Tianyu Wang, Xiaobo Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.14921)  

**Abstract**: Group-based reinforcement learning is attractive for graphical user interface (GUI) agents because it optimizes verifiable action rewards without a separately learned critic. However, on difficult GUI states, conventional full-response sampling often produces groups with insufficient reward variation, yielding vanishing relative advantages despite substantial generation cost. We introduce SG-GRPO, or \textbf{S}patially \textbf{G}uided \textbf{G}roup-\textbf{R}elative \textbf{P}olicy \textbf{O}ptimization, which exploits target bounding boxes as short, verifiable spatial prefixes. Its core Spatial Prefix Selection mechanism oversamples candidate prefixes, stratifies them by spatial utility, and allocates the full-completion budget to a quality-diverse subset. A complementary Redundancy-Aware Advantage Shaping mechanism penalizes unsuccessful samples that repeatedly occupy the same spatial modes. A spatial prefix interface and data pipeline enable reliable prefix construction and target-region validation. We evaluate SG-GRPO on AndroidControl and GUI-Odyssey, where it achieves the highest exact-match scores among compared methods on AndroidControl-High (79.2\%) and GUI-Odyssey (76.2\%). Ablation studies confirm the complementary contributions of SPS and RAA. Code will be released after publication. 

---
# Scaling Latent Width: Dynamic-Width Looped Transformers for Non-Monotonic Constraint Satisfaction 

**Authors**: Yixin Wu, Haipeng Li, Jin Ning  

**Link**: [PDF](https://arxiv.org/pdf/2612.14915)  

**Abstract**: Scaling test-time computation in Transformers has focused on two primary axes: lengthening explicit textual Chain-of-Thought (CoT) trajectories and deepening single-track latent recurrence in Looped Transformers. We investigate an orthogonal third axis - latent width - via the Dynamic-Width Looped Block (DWLB), an architecture that evolves K spatially isolated parallel hypothesis slots [B,K,L,D] under shared weights, coordinates them through a lightweight cross-slot attention workspace, and collapses per-variable predictions locally via Sparsemax. 

---
# DiscoAgent: LLM-Based Agents That Discover Context to Operationalize Theory in Trace-Based Learning Analytics 

**Authors**: Dominik Glandorf, Seyed Parsa Neshaei, Fares Fawzi, Ekaterina Shved, Fatma-Betül Güres, Harvey Ngoe Kolle, Lennox Victor Ruffiner, Manuela Pineros-Rodriguez, Paola Mejia-Domenzain, Michael Hielscher, Doreen Prasse, Mrinmaya Sachan, Tanja Käser  

**Link**: [PDF](https://arxiv.org/pdf/2612.14896)  

**Abstract**: Trace-based learning analytics relies on indicators that operationalize theoretical constructs within a specific learning context. Developing such context-sensitive operationalizations requires substantial expert effort, limiting their scalability. We introduce DiscoAgent, an LLM-based agentic framework for contextualizing and operationalizing theoretical constructs from trace data. DiscoAgent first builds an understanding of a learning environment by interacting with its user interface and analyzing learner traces, then specifies and implements trace-based indicators for the theoretical constructs. We evaluate DiscoAgent across six diverse learning contexts, assessing context understanding and indicator variability, predictive value, construct relevance, and evidence fidelity. We also interview ten experts about their perceptions of DiscoAgent and preferences for human--AI collaboration. We find that DiscoAgent answers 92.6% of questions about learning contexts correctly. Experts judge 86% of generated indicators as related to their intended constructs, while also identifying substantial evidence-fidelity concerns. They particularly value DiscoAgent for indicator implementation and ideation, while preferring high-level, evidence-linked transparency and iterative control. Overall, our findings demonstrate the potential of agentic AI to support context-sensitive operationalization of theory from trace data while retaining expert involvement in establishing high-quality indicators. 

---
# One More Step Makes a Difference: Trajectory Shaping via In-Context Self-Guidance for LLM Reinforcement Learning 

**Authors**: Dongmin Li, Hao Ma, Weihao Zhang, Jinyuan Feng, Jingjing Huang, Zhiqiang Pu, Tenghai Qiu, Feimo Li, Xiwen Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.14890)  

**Abstract**: We propose a simple and effective method. When all rollouts for a prompt fail and receive the same reward, Group Relative Policy Optimization (GRPO) assigns each trajectory zero relative advantage. On selected training trajectories, the policy uses its own drafts to refine its actions, so TRACE needs no teacher or reference solution. GRPO uses the reward from the completed trajectory to train the policy only on the actions it took. In one FrozenLake run, about 25% of prompts yielded only failed trajectories near step 150 under TRACE, compared with 40% under GRPO. Even accounting for the time spent drafting, TRACE scored 9.2 percentage points higher on FrozenLake validation after one hour of training, averaged over five seeds. At evaluation, the agent acts directly in a single pass. Under this protocol, TRACE improved final success rates over GRPO by 12.8 percentage points on FrozenLake, 7.5-12.5 across the four BFCL v4 splits, and 12.5-15.0 across the three $\tau^2$-Bench domains. 

---
# Federated Learning with Locally Learned Spiking Neural Networks 

**Authors**: Mohammadnavid Ghader, Saeed Reza Kheradpisheh, Bahar Farahani, Mahmood Fazlali  

**Link**: [PDF](https://arxiv.org/pdf/2612.14881)  

**Abstract**: Federated learning (FL) enables collaborative model training across distributed clients while keeping local data decentralized, making it attractive for privacy-sensitive and resource-constrained applications. However, conventional FL approaches predominantly rely on backpropagation-based artificial neural networks, which can impose substantial computational requirements on edge devices. Spiking Neural Networks (SNNs) offer an energy-efficient alternative by processing information through sparse, event-driven neuronal activity. However, the use of non-backpropagation-based SNN learning algorithms does not typically result in models with high accuracy. On the other hand, employing SNNs trained using global backpropagation algorithms can incur substantial computational and operational costs. This paper presents a federated learning framework with layer-wise locally learned spiking neural networks, in which client-side model training is performed using local learning mechanisms without requiring conventional end-to-end backpropagation. Each participating client independently updates its local SNN using information available at the corresponding layers or neurons and periodically communicates the resulting model parameters or updates to a central server for aggregation. This approach combines the decentralized learning paradigm of FL with the event-driven and potentially energy-efficient computation of SNNs, while reducing the dependence on global gradient propagation. The proposed framework is evaluated on spiking benchmark datasets and the experimental results demonstrate the effectiveness of integrating local-learning-based SNNs into federated learning frameworks and underscore their potential for enabling computationally efficient decentralized learning on resource-constrained edge devices. 

---
# Recursive Self-Improvement of Large Language Models: A Meta-Analysis 

**Authors**: Eduardo C. Garrido-Merchan  

**Link**: [PDF](https://arxiv.org/pdf/2612.14864)  

**Abstract**: Large language models are increasingly trained on their own outputs: a model samples solutions, a scoring rule selects among them, and the model is trained on the selection, often over several rounds. Studies of such loops report gains on their own models, benchmarks and numbers of rounds, so the size, variability and correlates of the change remain unknown. We present a systematic review and meta-analysis of weight-updating recursive self-improvement on verifiable mathematical and programming benchmarks. We define recursion as a composition of rounds and show, in an idealised model, that one round of filtering shifts the log odds of a correct answer by a constant, which yields reference shapes for trajectories across rounds. Each change is measured as a log odds ratio between the model before and after the loop on the same items, with an asymptotic variance derived under item-level pairing. From 3,452 unique search records, a frame of 134 records whose abstracts name a verifiable benchmark was screened in duplicate (k = 0.81). Full-text extraction with a blind duplicate check yielded 720 outcome series from 55 studies. Multi-round loops raise the log odds of a correct answer by 0.35 (95% CI 0.24 to 0.45), single rounds by 0.18 and online reinforcement-learning loops by 0.63, and every prediction interval includes losses. Only the type of loop survives correction for multiple testing, as an exploratory moderator. At equal round count single-round and multi-round loops do not differ, so the difference reflects additional rounds. On series reporting three rounds the increments shrink, consistent with recursion limited by the coverage of the base model, and the mean trajectory shows no acceleration. Few studies report compute-matched controls, so how much of the measured gain is new capability remains open. 

---
# Information-Extraction Enhanced Retrieval-Augmented Generation for Input-Query Determination of Surgical Risk Calculation Tools 

**Authors**: Bo Yang, Konosuke Temmei, Shinji Takamune, Rui Sugeta, Miho Hashimoto, Akinori Kuriyama, Kengou Higashi, Toshiharu Sassa, Hideyuki Tanaka, Sumihiro Shirai, Hidehisa Soejima, Koichi Nakao, Shuhei Noyori, Junko Watanabe, Mieko Shimizu, Keiichirou Okamoto, Masahiro Kubo  

**Link**: [PDF](https://arxiv.org/pdf/2612.14857)  

**Abstract**: It is inefficient and expensive to have clinicians manually pull information from electronic medical records (EMRs) and decide the inputs for systems like surgical risk calculators, such as extracting relevant information from multiple EMR notes for deciding whether to input "yes" or "no" for "hypertension history" or "smoking history". Recent advances in large language models (LLMs) enable context aware extraction of relevant information from EMRs, but performance is suboptimal without task-specific fine-tuning. We propose a novel pipeline with retrieval-augmented generation (RAG) enhanced by related information extracted on the basis of named entity recognition (NER) and LLMs, for determining the input queries of surgical risk calculators automatically. The proposed methodology consists of two stages with a simple idea: the first stage identifies the scope of relevant information from a certain text, while the second stage makes decisions based on the information extracted in the first stage. Using anonymized real-world hospital data, we demonstrated the effectiveness of an information-extraction-based RAG approach that identifies input values by retrieving similar information together with examples of input values achieved precision, recall, and f1-score of 0.8258, 0.8356, and 0.8073, respectively, outperforming the best baseline that uses LLMs directly, which achieved 0.6404, 0.7009, and 0.6067. 

---
# Lattice operations and negations on dual hesitant fuzzy sets and intuitionistic hesitant fuzzy sets 

**Authors**: Luis Merino, Gabriel Navarro, Carlos Salvatierra, Evangelina Santos  

**Link**: [PDF](https://arxiv.org/pdf/2612.14855)  

**Abstract**: Dual hesitant fuzzy sets provide a natural model to represent uncertainty by allowing several possible values for both membership and non-membership degrees. However, the usual operations defined on these sets do not generate a lattice structure, which limits their algebraic treatment and may lead to undesirable behaviour in practical applications. In this paper, we address this problem by embedding dual hesitant fuzzy sets into a larger lattice, namely intuitionistic hesitant fuzzy sets. This approach allows us to define operations on dual hesitant fuzzy sets by restriction from the extended structure, ensuring that the resulting operations are well defined and compatible with their defining constraints. The construction is carried out over an arbitrary bounded lattice and is related to the lattice of intervals of the underlying structure. When restricted to the hesitant case, it provides a natural setting in which different fuzzy models can be compared and handled simultaneously within a single framework. This also allows negations on the unit interval to be extended to intuitionistic hesitant fuzzy sets and subsequently restricted to dual hesitant fuzzy sets. 

---
# Monitorability Is Not Portability: Directed Evidence for Runtime Monitor Reuse 

**Authors**: Zhuang Qiang Bok, Zhongtian Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.14846)  

**Abstract**: AI safety monitors cannot be assumed to remain reliable when the underlying agent changes, even when upgrading to a more capable model. Across multiple language models and agent environments, we show that previously reliable monitors can perform no better than random guessing or even mistake safe behavior for harmful behavior and vice versa. Neither greater model capability nor similarity between environments reliably predicts successful monitor reuse.
In our experiments, directly evaluating monitors on up to 20 labeled examples outperforms more sophisticated statistical prediction methods. We introduce SELECT TRUST, a framework for determining when sufficient evidence exists to reuse a monitor while controlling the risk of misplaced trust under stated assumptions. We further show that detecting harmful behavior and detecting it early enough to enable intervention are distinct challenges.
For researchers, these findings call for separating detectability, transferability and actionability in safety evaluations. For AI practitioners, they highlight the need to revalidate safeguards whenever an agent's model, tools, permissions or operating environment materially changes. 

---
# Agentic Design of Architectural Brick Models 

**Authors**: Florian Rist, Jonathan Klein, Joël Jurg, Franziska S.-C. Lissel, Konstantin M. Klein, Dominik L. Michels  

**Link**: [PDF](https://arxiv.org/pdf/2612.14831)  

**Abstract**: Architectural brick models require selective abstraction: characteristic features must remain recognizable through discrete, connected parts. Curved roofs, colonnades and Gothic tracery call for different construction techniques. We present an agentic design approach that connects reference features, representation scale, and explicit construction knowledge. A curated resource links techniques to shape principles, part families and verification conditions. Agents interpret references, select construction patterns and produce editable assemblies. Designers can guide them through textual feedback or brick-style concept images. The Brick Abstraction Score (BAS) combines silhouette, proportions, weighted architectural features, and perceptual similarity into a traceable diagnosis for revision. A curated collection of 100 subject families demonstrates the approach across individual buildings, structural landmarks, terraced cities, skylines, and landscape settings, using LEGO-compatible digital parts. A retrospective technique audit and component analysis quantify vocabulary reuse and diagnostic complementarity; matched revision examples illustrate how component feedback directs local edits. Resource accounting, digital construction review, and a physically assembled demonstrator contextualize the results. 

---
# AgentApp: Bridging Personalized and Collective Patterns for Mobile App Usage Prediction via Collaborative LLM Agents 

**Authors**: Bo Liu, Tong Li, Miao Xiao, Lik-Hang Lee, Ning Yang, Zhu Xiao, Zhuo Tang  

**Link**: [PDF](https://arxiv.org/pdf/2612.14827)  

**Abstract**: Mobile applications serve as essential gateways to daily services, making accurate usage prediction critical for enhancing service quality and responsiveness. In this paper, we propose AgentApp, a center-user multi-agent framework that bridges personalized and collective patterns via adaptive collaboration. Specifically, AgentApp employs a collective pattern builder on the cloud center-side to construct a behavioral knowledge base and retrieve shared usage patterns. On the local user-side, a personalized pattern profiler maintains long- and short-term memories of individual habits and intent, an app usage predictor performs context-aware reasoning by adaptively integrating collective and personalized insights, and an adaptive collaboration reflector refines the knowledge base and personalized memories while optimizing agent coordination. Evaluated on two real-world datasets, AgentApp consistently outperforms state-of-the-art baselines, with an average ACC@1 improvement of over 11\%. Further analyses demonstrate robustness and transferability, confirming that the collective knowledge base is both scalable and reusable. 

---
# LoRA Scope: Semantic Change Probing for LoRA Search and Evaluation 

**Authors**: Yuanhe Guo, Yunkai Ji, Ninghao Lu, Liuyang Bai, Haoming Liu, Hongyi Wen  

**Link**: [PDF](https://arxiv.org/pdf/2612.14821)  

**Abstract**: The rapid growth of LoRA adapters for text-to-image diffusion models has made them difficult to understand, evaluate, and search beyond thumbnails and accompanying documentation. We introduce LoRA Scope, a framework that represents each LoRA by what it changes: the CLIP-space difference between matched base and LoRA-adapted generations. It connects three complementary components via diagnostic prompts and generated images. LoUPE (LoRA Understanding through Prompt Exploration) constructs adapter-specific diagnostic prompts using LLM-guided exploration and VLM-guided refinement; the LoUPE Score measures the stability, precision, and strength of the induced changes and correlates with human judgments; and LoCAL (LoRA CLIP Aligner) aligns LoRA weight representations with CLIP embeddings of these prompts and LoRA-generated images through learned query adapters, enabling both text- and image-to-LoRA retrieval without query-time diffusion generation. On a large corpus of real-world LoRAs, LoRA Scope provides interpretable adapter characterization, human-aligned quality assessment, and scalable, metadata-free retrieval directly from LoRA weights. 

---
# Policy Learning under Distribution Shift with Infinite-Dimensional Policy Classes: An Application to Consumer Credit Allocation 

**Authors**: Cheuk Hang Leung, Yiyan Huang, Yijun Li, Qi Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.14820)  

**Abstract**: BigTech platforms increasingly use consumer credit as an operational lever, assigning individualized credit limits to stimulate spending while controlling default risk. However, policies learned from historical data are vulnerable to distribution shifts driven by changes in consumer characteristics and market conditions. Such shifts complicate policy-complexity selection by potentially magnifying the consequences of policy approximation, while richer classes introduce additional estimation and selection uncertainty. We develop a penalized distributionally robust procedure (PDRP) for offline policy learning over a potentially infinite-dimensional policy class. We formulate a worst-case objective using a Kullback-Leibler ambiguity set and its tractable dual representation, approximating the target class through nested finite-complexity sieves with penalized holdout selection. We characterize how adversarial reweighting can magnify the consequences of policy disagreement and how richer sieves can mitigate this effect. We further establish a finite-sample oracle inequality and derive conditions for policy-value consistency. Simulations demonstrate the benefits of penalized complexity selection and stronger protection against covariate shift and concept drift. In consumer credit-limit allocation, PDRP achieves higher estimated out-of-sample policy values than competing methods, even under quarterly policy updates, demonstrating its potential to help platforms balance growth and risk in dynamic environments. 

---
# The Shelf Life of LLM Findings 

**Authors**: Owen Queen, James Zou  

**Link**: [PDF](https://arxiv.org/pdf/2612.14811)  

**Abstract**: Published findings about large language models (LLMs) shape research, deployment decisions, and public perception about LLM capabilities. Empirical LLM research has often focused on characterizing specific failure modes to track capabilities, risks, and biases, but these studies rarely follow up on such claims as new model generations are released. In this work, we present a longitudinal re-evaluation of 50 findings across 20 models from eight developers, released between July 2024 and September 2026. We implement paper-specific tests, check reproduction against original results, and measure how much of each reference effect remains across model releases. We standardize the re-evaluation of empirical claims about LLMs across a variety of claim types, allowing us to map their persistence over successive model releases. Of the 50 findings, 22 (44%) have expired, 17 (34%) have weakened, eight (16%) persist, and three (6%) have strengthened. All nine reasoning findings have expired or weakened, whereas persistent and strengthened findings predominantly concern preferences and judgment, including sycophancy, evaluator self-preference, and nonuniform sampling. Among the 22 expired findings, we estimate that the time from publication to expiration is about 14.7 months. This work provides a framework for revisiting empirical LLM findings and updating expectations about which behaviors carry over to newer models. Through this retrospective study, we call attention to the fragility of empirical findings about LLMs, motivating new ways to dynamically test LLM failure modes. 

---
# Locating and Editing Factual Associations in Graph Transformers 

**Authors**: Bingqing Liu, Wei Liu, Yuhua Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.14774)  

**Abstract**: Graph Transformers have achieved state-of-the-art performance in complex graph learning, yet the factual knowledge encoded within their parameters remains static post-training. Updating this knowledge to correct errors or incorporate new data is essential, but conventional solution--full retraining and naive fine-tuning--are either computationally prohibitive or prone to severe catastrophic forgetting. Although knowledge editing has enabled surgical, low-cost updates in large language models, its adaptation to graph-structured data remains unexplored due to the non-Euclidean topology and complex relational dependencies inherent to graphs. In this work, we bridge this gap by introducing the first knowledge editing framework tailored for Graph Transformers. We begin with a causal mediation analysis that identifies the specific modules and layers causally responsible for retrieving factual associations. Guided by these mechanistic insights, we restrict parameter updates to localized components and formulate a targeted editing objective based on key-value remapping, which simultaneously injects new knowledge and preserves unrelated facts. We evaluate our method on eight benchmark datasets spanning three graph learning tasks: graph classification, node classification, and link prediction. The experiments systematically cover three practical scenarios: single-fact editing, multi-fact batch editing, and multi-fact sequential editing. Across all settings, our approach consistently and significantly outperforms existing adaptation strategies for knowledge updates, achieving high editing accuracy while incurring substantially lower forgetting rates on pre-trained knowledge. Code is available at this https URL. 

---
# A2SI: Designing Agent-to-Software Interfaces 

**Authors**: FeiYu Wu, Xu Zheng, YiMing Dai, Zhuocheng Wang, Hui Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.14773)  

**Abstract**: Tool protocols standardize invocation syntax, yet safe execution requires application semantics absent from ordinary replies, including whether a timed-out write is in flight, breaches a risk tier, or misses unsaved desktop edits and selections. Only the application defines authoritative commit evidence, canonical resource identity, and live-session semantics, while a shared runtime preserves intent identity and enforces admission across turns. We present A2SI, deployed across six applications without upstream edits. Each Provider supplies four obligations (typed operations, canonical targets with attributed readback, risk tiers, and live-session bindings), and a unified Contract Runtime (A2SI_UNIFIED) enforces a SQLite WAL ledger, tiered TaskGrant, and Projection Handles.
On TheAgentCompany, bare A2SI outperforms raw scripting (excl. 7 cookie-affected Plane tasks: 3-rep +0.101, 5-rep +0.088, zero-cap +0.091--+0.116; local BF16 Qwen3.8-27B +0.107) and shows no significant score gap vs. LibreOffice GUI agents or raw scripting on DeepSeek-v4-pro and GLM-5.3. Full A2SI_UNIFIED (v2) averages -0.040 vs. bare A2SI (-0.025 vs. raw). Observed loss concentrates in 7 denied tasks (-0.357), while the 51 non-denied tasks average +0.004 (-0.0002 across both runs; +14% wall time; 0.83 s CPU p50). Under faults, Clean-765 WAL trials achieve 0/465 duplicates (315/315 PERSISTED, 150/150 escalated), and standalone attributed readback (no WAL lock) achieves 0/75 (2/75 false successes). TaskGrant cuts 7x amplification to 0/19 service compromises, and staged discovery cuts unauthorized calls 3.2x at 19,261 entries. Projection Handles cut visible bytes 98.0%, while live bindings double active-selection retention to 14/15 (vs. 7/15 raw/GUI). Shell isolation, unnormalized aliases, zero autonomous new_intent_after calls, concurrent edits, and vendor adoption remain open. 

---
# Verification of Thoughts: Leveraging Intermediate Thoughts for Unsupervised LLM Output Verification 

**Authors**: Aniya Aggarwal, Shivangi Bithel, Ankush Gupta, Arvind Agarwal  

**Link**: [PDF](https://arxiv.org/pdf/2612.14731)  

**Abstract**: Verifying the factual accuracy of LLM-generated answers, particularly for complex questions involving multistep reasoning over structured data with implicit assumptions, remains challenging. Existing methods often rely on ground truth answers or do not scale to large tables. We propose an unsupervised, scalable, and automated evaluation framework that assesses factual correctness by using LLM's own reasoning steps, e.g., Chain of Thought, which consists of intermediate steps the model follows to reach its final answer. These steps guide the evaluation of whether the answer is logically derived and grounded in the data. Our approach outperforms existing baselines, offering a scalable, interpretable, and unsupervised solution to validate LLM outputs in data-rich tasks. 

---
# See Together, Understand Better, Drive Smarter: A Vision-Language Reasoning and Planning Benchmark for Cooperative Autonomous Driving 

**Authors**: Ying Yuan, Wenze Zhang, Chunmian Lin, Lei Yang, Chuang Zhang, Kan Guo, Zhanwen Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.14725)  

**Abstract**: Multimodal Large Language Models (MLLMs) have opened a new frontier for individual-vehicle intelligence, yet their potential in vehicle-infrastructure cooperation remains conspicuously untapped. At the core of this gap lies the absence of a rigorous benchmark tailored for the coupled demand of cross-view understanding and trajectory generation. To this end, we introduce CoVL-Bench, the first vision-language reasoning and planning benchmark for cooperative driving. Specifically, a human-in-the-loop pipeline is developed for heterogeneous-view alignment, enrichment, annotation and verification, resulting in CoVL-QA dataset with more than 10K viewpoint-specific scene description and 164K Q&A pairs. On the top of it, we propose CoVL-Drive, an open-ended scene comprehension and end-to-end motion planning framework that incorporates cross-view grounding (CVG) for spatially-valid correspondence with adaptive interaction modeling (AIM) for jointly spatial-temporal association across multimodal tokens. Empirical studies demonstrate that CoVL-Drive achieves the state-of-the-art reasoning and planning performance against all counterparts, with particularly substantial relative reductions in average L2 error and collision rate by 35.8% and 95.0%, respectively. 

---
# Visitor Acceptance of a Hybrid Human-AI Walking Tour 

**Authors**: Mark Bugeja, Matthew Kenely, Matthew Mangion, Dylan Seychell  

**Link**: [PDF](https://arxiv.org/pdf/2612.14714)  

**Abstract**: Conversational technologies are reshaping heritage interpretation, yet field evidence from live guided tours remains scarce. This paper presents an exploratory pilot study of a hybrid human-AI walking tour in Valletta, Malta, in which visitors conversed with large language model (LLM) personas of historical figures alongside a licensed human guide. Post-tour questionnaires (n = 34) measured omnichannel seamlessness, parasocial interaction, narrative transportation, and perceived informational value, all showing strong internal consistency (alpha = .85-.88). Results reveal a satisfaction-preference paradox. Nearly all visitors (97%) rated the experience positively, yet a majority (53%) still preferred purely human-guided tours and only 18% preferred the hybrid format. Parasocial interaction with the historical persona, not technical seamlessness, was associated with both satisfaction and format preference. The setting constitutes a most likely case. Respondents were predominantly frequent AI users drawn from one of the EU's most AI-adopting populations, suggesting the relational barrier identified here generalises a fortiori to less AI-primed markets. Implications for persona-centred design and for the guiding profession are discussed. 

---
# From AI-ready to Agent-ready: Towards New Paradigm of Scientific Data Sharing in Agentic AI Era 

**Authors**: Yuanchun Zhou, Hengshu Zhu, Hao Wang, Qingqing Long  

**Link**: [PDF](https://arxiv.org/pdf/2612.14701)  

**Abstract**: Next-generation artificial intelligence (AI) is evolving from LLM-based applications toward agentic AI systems with autonomous perception, planning, decision-making, and execution capabilities. Meanwhile, the service of scientific data sharing is shifting from "whether scientists can find and access data" to "whether they can use those data effectively to make new scientific discoveries". Based on this background, the concept of AI-ready scientific data has emerged, aiming to address the key question of how AI models can use scientific data. In the agentic AI era, AI for Science (AI4S) applications further require scientific data to be autonomously discovered, understood, evaluated and traced by AI agents. This paper proposes the new concept of agent-ready scientific data and develops the PACT principles as its basic requirements. It further puts forward a new agent-ready scientific data sharing service design based on scientific data skills. Finally, this paper suggests that China should promote the formulation of standards for scientific data skills and the development of a corresponding global sharing platform, so as to build the scientific data infrastructure and governance system for open science in the agentic AI era. 

---
# Measuring Visitor Attention through Kiosk Interaction Logs 

**Authors**: Mark Bugeja, Matthew Kenely, Matthew Mangion, Dylan Seychell  

**Link**: [PDF](https://arxiv.org/pdf/2612.14695)  

**Abstract**: Measuring where visitors direct their attention on a work of art usually means eye-tracking or camera-based analytics, approaches that are costly, require recruited participants or biometric capture, and sit uneasily with data-protection expectations in cultural spaces. We ask how much of that insight can instead be recovered from anonymous touch-interaction logs, with no cameras, gaze hardware, or personal data. We deployed an instrumented touch kiosk devoted to a single canvas, Caravaggio's Saint Jerome Writing (1607) at St John's Co-Cathedral, Valletta, across two displays over two days (approximately 67000 visitor interactions across 1139 sessions). Every zoom and pan records the point of the canvas a visitor chose to enlarge. We aggregate these into an elected-attention map and compare it against curator-selected highlight regions and against computational references of where a viewer would look. Elected attention concentrates on the chiaroscuro-lit torso and the writing hand, largely outside the curated highlights. It tracks a simple bottom-up luminance-contrast reference moderately (CC = 0.46, NSS = 1.09, AUC = 0.81) but a learned gaze model, DeepGaze, only weakly (CC = 0.18, NSS = 0.44, AUC = 0.82). Visitors elect to enlarge the dramatic illuminated body rather than the face the gaze model predicts. A crime-narrative panel drawn from the painting's real 1984 theft is the strongest elective attractor, opened by 60% of sessions and prompting 54% to browse the original press clippings, yet that content is sampled rather than read. We frame anonymous interaction logging as a low-cost, non-biometric method for studying elected attention and content engagement in single-object interpretation and its fit with a tightening European regulatory context. 

---
# Replacing QKV with a Comparison Operator 

**Authors**: Lei Zhang, Zhaoen Qu  

**Link**: [PDF](https://arxiv.org/pdf/2612.14672)  

**Abstract**: Query-key-value (QKV) attention is the default primitive for modeling interacting entities. We replace the entire QKV machinery with a single antisymmetric comparison operator, evaluated by one shared network on both orderings of each pair. Antisymmetric interactions, relative geometric features, and bias-free aggregation provide exact discrete conservation, translation invariance, and layer-wise momentum conservation in the interaction channel, independent of training. The operator unifies antisymmetric attention scores, Bradley-Terry comparison, Plackett-Luce ranking, and Saaty's reciprocal AHP judgments. An odd-even decomposition separates pairwise interactions from shared environmental information while preserving the conservation guarantees. Experiments on N-body dynamics, QM9, and MD17 ethanol demonstrate translation invariance to floating-point precision and a conservation residual 5 million times smaller than attention baselines. The rotation-invariant variant achieves zero rotation gap at initialization for a 180-degree rotation and an MAE of 2.11 on QM9, compared with 15.62 for an identically configured Transformer. On MD17, gradient balancing reduces the energy MAE to 2.30 versus 2.45 for the Transformer in a single-seed experiment, while force prediction still favors the baseline. Symmetric padding masks preserve structural guarantees across variable-size systems. The resulting Comparison Machine establishes a QKV-free interaction architecture for physically grounded neural world models. 

---
# AI That Belongs to Us: Finding Common Ground in a Swiss Public Dialogue 

**Authors**: Oscar Duys, Joseph Low, Jennifer Victoria Scurrell, Anna Sotnikova, Jürg Stuker, Oleg Lavrovsky, Zarinah Karim Agnew, Elizabeth Barry, Prashanth Ramesh Kanduri, Imanol Schlag, Andrew Konya, Joshua Z Tan  

**Link**: [PDF](https://arxiv.org/pdf/2612.14658)  

**Abstract**: AI systems increasingly shape how people access information and make decisions. This has motivated growing efforts to give the public a greater voice in how these systems behave and are governed. Yet public input is not self-interpreting: apparent majorities may reflect shared views, depend on who participates, or mask systematic differences across groups. We examine these tensions through the Swiss National AI Dialogue (SNAD), an open, multilingual consultation developed alongside Apertus to explore how public preferences can inform a sovereign, publicly funded foundation model. The dialogue was available in four national languages plus English and included 1,314 participants. Respondents converged on several priorities, including Swiss control over AI, local control of user data, and human authority in consequential decisions; these conclusions were stable to reweighting for age and region. Most disagreement occurred within rather than between participant subgroups. Where systematic differences emerged, AI-use experience was the clearest recurring divide, with less-frequent users preferring more cautious limits on AI. Respondents often shared governance goals but differed over implementation. SNAD illustrates how public engagement around sovereign AI can distinguish shared priorities that may inform common defaults, group-specific preferences that may warrant personalization, and unresolved choices that require continued public deliberation. 

---
# RoboEscape: A Physical Escape-Room Benchmark for Diagnosing Dual-System VLAs 

**Authors**: Sungwoong Kim, Donghoon Kang, Jaemin Lee, Sangjun Park, Minhyeok Oh, Hoseok Lee, Jongmin Park, Taeheon Kim, Youngjae Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.14646)  

**Abstract**: A dual-system robot can fail because its planner chose the wrong subgoal or because its policy could not execute the right one, and end-to-end success does not tell the two apart. We present RoboEscape, a benchmark of chained escape-room puzzles in Isaac Sim in which a mobile manipulator must discover clues and prerequisites and then physically act on them. RoboEscape diagnoses failures in two ways: it replaces the planner (System 2) or the executor (System 1) with a privileged reference at the subgoal handoff, and it reports success along six difficulty axes rated by humans rather than derived from model success. With execution supplied by the reference, the best of eight VLM planners escape one scenario, but none solves more than one of five puzzles in another; learned VLA executors succeed on 43% to 73% of puzzle trials. RoboEscape Dojo (RED), the accompanying platform, drives the simulated and real FFW-SG2 through one LeRobot and ROS 2 interface. 

---
# Class-Aware Fuzzy Prototype-Based EEG Workload Classification with Cross-Subject and Cross-Session Generalization 

**Authors**: Ma Lei, Shi Zhengyang, Li Ting  

**Link**: [PDF](https://arxiv.org/pdf/2612.14632)  

**Abstract**: EEG-based mental workload recognition is increasingly expected to operate outside controlled laboratory settings, where reliability is limited by signal stochasticity, physiological variability across subjects and sessions, and semantic ambiguity between neighboring cognitive states. Under this triple uncertainty, samples sharing the same workload label may occupy multiple latent neural sub-modes, whereas most existing deep EEG methods mainly pursue stronger feature extraction or global domain alignment. To address this structural gap, we propose a classaware fuzzy multi-prototype framework for deployment-oriented workload decoding. Each workload class is represented by multiple learnable prototypes, and each sample is integrated through distance-based fuzzy memberships, reformulating classification as class-conditioned fuzzy evidence aggregation rather than direct single-head discrimination. This uncertainty-aware evidence mechanism is designed to preserve class-relevant multimodality under subject/session shift while exposing prototype-membership evidence for model-intrinsic interpretability. Experiments across four representative workload paradigms under within-subject, cross-subject, and cross-session settings show consistent advantages over benchmark-aligned baselines, especially in the more challenging target-free cross-subject and cross-session evaluations. Prototype-support and topographic analyses further provide preliminary evidence for reliability-aware interpretation and neurophysiological compatibility. 

---
# GeoHyper: A Geometry-Constrained Hypernetwork for Context-Conditioned LoRA Generation in Multimodal Jailbreak Defense 

**Authors**: Xi Wang, Songlei Jian, Yiming Zhang, Xiaopeng Li, Bin Ji, Ma Jun, Baosheng Wang, Jie Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.14611)  

**Abstract**: Despite advances in safety alignment, Vision-Language Models (VLMs) frequently fail to generalize across structurally diverse and evasive attack scenarios. While recent defenses use independently derived safety-reference signals to guide inference-time decisions, they remain vulnerable to diverse jailbreaks. We first conduct an empirical study and discover that complex multimodal attack-context variations significantly weaken the safety-reference signals used for defense decisions, motivating safety interventions derived directly from the joint image--text context rather than from an isolated reference signal. To address this limitation, we propose GeoHyper, the first multimodal jailbreak defense framework that learns to generate an adaptive LoRA update for each request from its full image--text context. GeoHyper learns this mapping through representation-level refusal redirection and benign preservation, while constraining the generated updates to a safety-oriented subspace. Extensive experiments across five VLMs and diverse multimodal jailbreak attacks demonstrate that GeoHyper achieves superior jailbreak resistance over existing defenses, effectively mitigating the safety-utility trade-off and preserving the models' general capabilities. 

---
# Residual Thinking Injection: Rethinking Soft Token Signals for LLM Reasoning Enhancement 

**Authors**: Xuanbo Su, Guangyuan Dong, Tao Zhu, Hao Luo, Jiahui Qu, Kaijie Chen, Xueyang Kang, Yeqiang Wang, Ling Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.14564)  

**Abstract**: Autoregressive decoding collapses the soft next-token distribution into a single hard token at every step, irreversibly discarding the model's uncertainty about alternative continuations. Recent training-free methods such as Soft Thinking re-inject this signal by replacing the \emph{input embedding} with a soft mixture $\esoft$ and use an entropy-based stopping rule. We center the mixture on the emitted embedding to obtain the \emph{uncertainty differential} $\D = \esoft - \ehard$. Our method, \textbf{Residual Thinking Injection} (\ours{}), adds $\alpha\D$ to the post-attention residual stream of the first transformer block on the next decoding step. The differential carries two components at once: a direction, pointing away from the committed token toward the suppressed alternatives, and a self-scaling magnitude. In argmax-anchored probes, $\dnorm$ correlates with top-$K$ entropy (Pearson $r{=}0.93$--$0.96$ across four model conditions). \ours{} uses one development-tuned scalar $\alpha$ and requires no entropy threshold. Across five seeds, AIME2025 pass@8 improves by $6.67$--$10.00\pp$ on three Qwen3 sizes using coefficients selected on MATH500 development data. We also observe gains on MATH500 and IFEval, including $5.0\pp$ and $3.3\pp$ on Llama-3.2-3B, respectively. this https URL 

---
# Graph-grounded LLM Agent for Self-evolving Analog Testbench Generation 

**Authors**: Jiayi Tu, Jindong Tu, Baofu Han, Meng Zhang, Guoqing Li, Zushuai Xie, Tinghuan Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.14480)  

**Abstract**: Automated analog testbench generation remains a critical bottleneck in circuit verification, as existing approaches struggle to reconcile generation flexibility with verification completeness. We propose a graph-grounded large language model agent for self-evolving analog testbench generation. The framework constructs a hierarchical graph representation that integrates circuit structure and verification semantics, and formulates testbench generation as a finite-horizon Markov decision process to preserve verified progress during simulator-guided revisions. It further accumulates verification experience and transfers compatible decision priors across circuits, enabling continuous improvement without parameter updates. Experiments with six historical circuits and 32 distinct test circuits across three large language model backends demonstrate an average verified key performance indicator coverage of 76.42% within a budget of five model calls, outperforming the strongest independent baseline by 42.69 percentage points. With ten model calls, experience accumulation further increases coverage from 78.25% to 86.43%. 

---
# HeteroGS : Heterogeneous GPU-DLA Acceleration for Real-Time 3D Gaussian Splatting on Edge Devices 

**Authors**: Sewoong Park, Geonhui Lee, Yaesop Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.14477)  

**Abstract**: 3D Gaussian Splatting (3DGS) represents 3D scenes using millions of explicit Gaussian primitives, enabling high-quality real-time novel view synthesis with superior efficiency compared to NeRF-based approaches. Despite its effectiveness, deploying 3DGS on resource-constrained embedded platforms remains challenging. A major bottleneck arises during rasterization, where sequential alpha blending operations must be performed across all pixels covered by projected Gaussian primitives, resulting in substantial memory bandwidth consumption and pixel processing overhead that hinder real-time performance. To address this challenge, we propose a heterogeneous GPU-Deep Learning Accelerator (DLA) pipeline for real-time 3DGS on embedded platforms. The proposed framework reduces rasterization workload through low-resolution rendering while preserving image quality using asynchronous DLA-based superresolution. To further improve execution efficiency, we introduce low-level renderer optimizations that reduce framework overhead, improve memory utilization, and enable efficient overlap between rendering and super-resolution inference. Furthermore, zero-copy memory binding and asynchronous pipelining minimize communication overhead and maximize hardware utilization across the GPU and DLA. Experimental results on an NVIDIA Jetson AGX Orin demonstrate that our method outperforms LightGaussian, a representative optimization-based 3DGS acceleration method, by up to 2.76x in rendering throughput while maintaining comparable rendering quality. 

---
# Find the Structure, Solve the PDE: Autonomous Reasoning in High Dimensions 

**Authors**: Jianda Du, Youran Sun, Haizhao Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.14471)  

**Abstract**: High-dimensional problems often become tractable once the right representation is found, such as a separable product, a cancelling substitution, or an ansatz that collapses a nonlocal term. We develop an autonomous reasoning mechanism for finding such representations and an AI system that implements it. Starting only from the problem statement, with no reference solution values, the system proposes candidate representations, derives a consequence of each that can be checked, such as energies that add across coordinates, and reviews each candidate against the equation and its constraints. Across 34 problems in up to 100 dimensions, including elliptic, transport, nonlinear Schrödinger, committor, nonlocal jump, and eigenvalue equations, the system recovers exact formulas or reductions to one-dimensional integrals in all but three cases, and each candidate comes with the argument that produced it. For a 100-dimensional jump-diffusion equation, a quadratic ansatz reduces the jump term to a second moment. For a ten-dimensional double well, the eigenfunctions factor across coordinates, and comparing one-dimensional spectral gaps explains which coordinate carries the first excitation. These representations both solve the problems and explain why they simplify. 

---
# Physics-Informed Fine-Grained Alignment for Structure Elucidation in Mass Spectrometry 

**Authors**: Wentao Wei, Xichen Sun, Xinye Yang, Yu Wang, Jiahua Rao, Yuedong Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.14462)  

**Abstract**: High-throughput structure elucidation via tandem mass spectrometry (MS/MS) is a prerequisite for deciphering complex biological systems. Despite the promise of contrastive learning, existing methods operate predominantly at a coarse-grained global level. This limitation engenders a fundamental granularity mismatch, where the absence of physical fragmentation guidance obscures the causal dependencies between spectral peaks and molecular substructures. To bridge this gap, we propose Physics-Informed Fine-Grained Alignment (PiFA), a unified framework that synergizes topological semantics with fragmentation logic. Specifically, PiFA explicitly disentangles associations between spectral peaks and local cleavage substructures by reconstructing Peak-Fragment Associations. To anchor this reconstruction in chemical reality, we leverage a physics-based simulator to derive explicit peak--fragment relationships and integrate them as a Physically-Grounded Inductive Bias, which softly guides attention alignment toward chemically valid dissociation and mitigates spurious correlations. Crucially, this prior is used only during training; and since we treat it as weak, corrigible supervision rather than ground truth, PiFA degrades gracefully rather than catastrophically when the prior is noisy, incomplete, or absent. Empirical results on the MassSpecGym benchmark demonstrate state-of-the-art performance, and controlled ablations confirm that the gains stem from fine-grained alignment itself rather than added supervision or model capacity. Its extension to peptide identification demonstrates its applicability across distinct molecular representations and fragmentation patterns within MS/MS. 

---
# Beyond Closed Vocabularies:A Benchmark for Continual Knowledge Tracing 

**Authors**: Chaofan Pan, Yifei Wen, Xiangkun Wang, Xuemei Cao, Xin Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.14457)  

**Abstract**: Knowledge tracing estimates learner knowledge from educational interaction sequences. Online platforms continually introduce new exercises, yet standard benchmarks rarely specify when an exercise identity becomes directly addressable over time. Under the same chronological split, building a global item index in advance versus expanding the vocabulary through training history alters identity exposure at each evaluation boundary. We formalize this distinction through a dynamic item-incremental benchmark that expands the visible item vocabulary only through permitted training history and audits old, newly visible, and unseen target items at each task boundary. Comparisons holding item inputs, model capacity, and training schedules fixed show near-zero aggregate differences between global and shared Out-Of-Vocabulary (OOV) policies, establishing that item-identity visibility is a protocol contract to declare explicitly rather than infer from score gaps. Under this strict boundary-visible protocol, sequential fine-tuning leaves a cumulative-support gap relative to retraining on all permitted historical data. We examine Student-State Trajectory Distillation (STTD), which matches recurrent hidden states across valid timesteps on historical probe sequences, to test whether preserving state trajectories recovers this support. Across matched five-seed boundary evaluations, STTD shows strong stream and scoring-unit dependence: it improves ranking on the multi-skill expanded Assist2009 stream, yields no confirmed gain on Assist2012, and reverses sign on Assist2009 under single-row item-log deduplication. Mechanism diagnostics show that reducing hidden-state drift does not guarantee improved historical prediction. Together, the protocol, matched controls, and diagnostic boundaries provide an auditable foundation for continual knowledge tracing under expanding item spaces. 

---
# SATO: A Scheduling Harness for Turning SOPs into Single-Worker Work Orders 

**Authors**: Yanfei Zhang, Tong Zhu, Changhui Lv, Zehua Lu, Jiaqi Shen, Yuming Lu, Ze-Hua Guo  

**Link**: [PDF](https://arxiv.org/pdf/2612.14434)  

**Abstract**: Standard operating procedures (SOPs) describe individual processes, but assigning work across batches requires decisions about when a worker can switch tasks and where each batch can safely pause. In this work, we developed SOPs through AI To Orders (SATO), a scheduling harness for general-purpose large language models that assigns one worker's setup phase across batches. From reviewed SOP nodes and requested batch counts, the harness identifies shift options that preserve a feasible continuation, then translates model selections into batch-specific work orders. Using solid-state fermentation setup as an example, we scheduled eleven batches comprising 241 node instances and 37 h 40 min of hands-on labor. Under an eight-hour shift limit, an approved overnight pause reduced the schedule from six shifts to five. Finishing before the weekend also shortened the window over which setup electricity is attributed, re-distributing the same continuous load across time-of-use bands and lowering attributed electricity cost by 39.0-39.8% across four city tariff scenarios. We present this as a demand-side time-of-use allocation rather than a measured energy saving: the percentage is independent of the assumed load composition and prices where the setup's load falls, not whether that load is reduced. With a nine-hour shift limit, DeepSeek in standard and reasoning modes and Qwen each allocated the same workload across five shifts. The published harness reproduces each recorded schedule and its Gantt chart offline from the reviewed node registry and five model selections. 

---
# HiDraft: Long Context Speculative Decoding with Hierarchical Drafter KV 

**Authors**: Po-Shen Chen, Brian J Chan, Chi-Chih Chang, Yahya Emara, Hen-Hsen Huang, Mohamed Abdelfattah, Kai-Chiang Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.14420)  

**Abstract**: Speculative decoding drafters have moved to sliding-window attention to bound their KV memory and drafting time at long context, but a window cannot read distant context, and acceptance length falls by up to 43% at 256K tokens. We present HiDraft, a training-free, lossless method that gives a sliding-window drafter distant context at the memory and drafting time of its window. In every verification pass, the target's attention selects the pages of distant context that the drafter reads, and a hierarchical drafter KV keeps unselected pages in host DRAM and fetches selected ones while verification runs. Across eleven drafter-target pairs, HiDraft decodes up to 2.6x faster than the sliding window, and it raises the mean speedup of DFlash2 over the target from 2.82x to 4.04x. It also enhances full-attention drafters at long context, making DSpark decode 45% faster at 256K tokens. In concurrent serving, HiDraft supports 2.2x more requests than GPU-resident selection at a step latency close to the window's. Our code is available at this https URL. 

---
# Adaptive Policy Orchestration Across Temporal Boundaries in BVR Air-Combat Simulation 

**Authors**: Haocheng Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.14393)  

**Abstract**: Adaptive control in multi-agent domains faces a fundamental design choice: whether to switch policies mid-episode for rapid tactical responsiveness, or between episodes in a repeated match once full-trajectory evidence is available. Switching mid-episode is notoriously brittle when candidate policies maintain private temporal state and early sensor histories remain ambiguous. We present a paired study of both temporal boundaries in a partially observed beyond-visual-range (BVR) air-combat simulator, where engagements couple radar tracking, missile employment, and defensive maneuvering. For within-episode adaptation, we distill learned and scripted policies into timed hierarchical finite-state machines (T-HFSMs) bound by an explicit shared state contract, enabling state-preserving handoffs governed by a causal sequence router and an out-of-distribution (OOD) uncertainty gate. For cross-episode adaptation, we pair episode-level Bayesian opponent inference with finite-horizon backward induction over a heterogeneous policy pool. On a 396-game held-out single-episode suite, synchronized within-episode orchestration achieves 80.43\% overall score and boosts Team~B performance to 84.34\% (vs.\ 81.06\% overall and 79.29\% on Team~B for the strongest fixed baseline). On 132 held-out best-of-three (BO3) series, cross-episode orchestration over the heterogeneous pool reaches a 92.05\% score and 91.67\% series win rate---a 9.85 percentage-point gain over the strongest fixed baseline ($\chi^2=7.579, p<0.01$). Together, our results demonstrate that the effective boundary for policy orchestration is dictated by information quality: shared temporal state makes mid-episode handoffs viable and side-balanced, whereas full-episode evidence unlocks decisive strategic gains across episodes. 

---
# GMM-RAG:A Cross-Modal Retrieval-Augmented Generation Framework via Graph Enhancement and Unified Multimodal Embedding 

**Authors**: Jie Wang, Honghua Huang, Xi Ge, Jianhui Su, Wen Liu, Shiguo Lian  

**Link**: [PDF](https://arxiv.org/pdf/2612.14382)  

**Abstract**: Retrieval-Augmented Generation (RAG) has emerged as a powerful paradigm for enhancing the factual accuracy and interpretability of Large Language Models (LLMs). However, existing RAG frameworks predominantly focus on unimodal (text-only) retrieval, failing to fully exploit the implicit and relational features of multimodal data. To address this limitation, we propose GM-RAG, a novel Cross-Modal Retrieval-Augmented Generation Framework with Knowledge Graph Enhancement and Unified Multimodal Embedding. Within this framework, a novel Unified Multimodal Embedding module is introduced, which leverages state-of-the-art open-source multimodal embedding models to seamlessly map diverse modalities - including text, images, and videos - into a shared, high-dimensional semantic space. This unified representation effectively bridges the cross-modal semantic gap, enabling direct and precise similarity calculations between heterogeneous data types. Furthermore, we incorporate a graph enhancement mechanism to enrich the retrieved contexts with structured relational information, thereby significantly improving the model's reasoning capabilities. Extensive experiments demonstrate that our framework achieves superior performance compared to existing methods. The studies confirm the effectiveness of both the unified embedding strategy and the graph-enhanced retrieval. This work provides a robust and efficient MultiModal-RAG solution for next-generation multimodal AI systems. 

---
# RayWrist: Geometry-Guided Wrist-Token Completion for Frozen Vision-Language-Action Models 

**Authors**: Seunghun Baek, Minjae Lee, Won Hwa Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.14342)  

**Abstract**: Pretrained vision-language-action models (VLAs) heavily rely on wrist views that may be unavailable at deployment. We introduce RayWrist, a learned adapter that completes missing wrist features while keeping the pretrained visual encoder and policy frozen. Robot-camera geometry selects a tool-centered crop to expose local interaction cues and organizes its features in a tool-frame grid. A learned readout aggregates spatial evidence along wrist-camera rays to complete the policy's native wrist tokens. Deployment uses retained RGB observations, robot state, and camera calibration, without depth sensing or additional cameras. Since pretrained weights stay unchanged, the same policy can handle both full-view and missing-wrist settings by enabling adapters only as needed. With full-view conditioning alignment during adapter training, RayWrist exceeds native fine-tuning on LIBERO without wrist RGB by 7.7pp and 5.15pp for $\pi_{0.5}$ and GR00T N1.7, respectively. Experiments on RoboTwin 2.0 and a bimanual real robot further demonstrate effective adaptation to wrist-view loss. Beyond adaptation, jointly training RayWrist with the policy also improves head-camera-only learning on RoboCasa. 

---
# Perturbation-Prior Routing Regularization for Sparse Visual Expert Adapters 

**Authors**: Yufei Gao, Jiaqi Li, Yameng Zhang, Yanjie Zhou, Qing Li, Yucheng Shi, Ziyu Li, Lei Shi, Jie Li, Xia Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.14334)  

**Abstract**: Sparse visual expert adapters can assign label-preserving views to different experts, yet prediction consistency alone does not specify how much clean-view computation should be retained. We introduce Ordered Conditional Expert Set Evolution (Ordered CESE), a layerwise routing regularizer conditioned on perturbation category. At each adapted block, the clean view supplies reference expert identities that are detached in the routing losses. The objective anchors appearance views to the highest-ranked clean expert, imposes a lower bound on clean-set probability mass for degradation and an upper bound for occlusion, and softly orders reference mass across these categories. The constraints act on full router probabilities before hard top-$k$ selection and are combined with balancing computed separately within each layer. They apply only during training; inference uses one image with the same architecture and active expert budget. In the primary five-seed CIFAR-100 comparison with ViT-B/16, Ordered CESE improves clean accuracy by 0.50 percentage points and mean accuracy over 95 CIFAR-100-C conditions by 0.96 points over matched multiview training. Routing analysis records changes in both reference mass and selected expert identities. Gains depend on expert budget and protocol; follow-up tests establish neither a uniquely preferred fixed order nor stable Tiny-ImageNet or held-out gains. 

---
# Collision Avoidance Driving Behavior Reference Models (CA-DBRMs): An emerging safety tool for ADS researchers, developers and regulators 

**Authors**: Johan Engström, Gustav Markkula, Amitai Bin-Nun, Adrian Zlocki, Riccardo Donà, Sou Kitajima, Hiroki Nakamura, Lukas Brostek  

**Link**: [PDF](https://arxiv.org/pdf/2612.14304)  

**Abstract**: This chapter summarizes the findings from a breakout session at the 2026 Automated Transportation Symposium (ATS 2026) on collision avoidance driver behavior reference models (CA-DBRMs). CA-DBRMs can be seen as a way to operationalize the notion of the level of safety of a competent and careful human driver, as used in the UNECE ADS Global Technical Regulation for ADS, and there is recent convergence around the idea of using CA-DBRMs to define preventable boundaries in scenario-based collision avoidance testing. The DBRM research field is relatively new, has grown rapidly, and there is still significant diversity in the approaches adopted for model development and validation. While CA-DBRMs hold great promise as a tool for ADS safety evaluation, focused research efforts as well as consensus-building initiatives like the 2026 ATS CA-DBRM breakout session are needed to bring the field to a more mature state. 

---
# Layout Complexity Does Not Predict Extraction Loss: A Pre-Registered Test of a Routing Signal for Small and Large Language Models 

**Authors**: Riddhiman Sherlekar  

**Link**: [PDF](https://arxiv.org/pdf/2612.14284)  

**Abstract**: A document pipeline can save on inference by routing each PDF. If its text extracts cleanly, plain text extraction and a small language model (SLM) can handle it; if not, it goes to OCR, a vision-language model (VLM) or a larger model. The routing signal has to be computed before inference and cost little next to the inference it saves. A natural choice is how structurally complex a document looks. We test whether that signal predicts whether cheap text extraction will lose content. We build a five-tier rubric on which annotators judge, from the visible layout alone, how hard a document will be for automated extraction, and double-annotate 90 born-digital PDFs from five document families (weighted Cohen's kappa = 0.56 on a first independent pass). MSRI (Multimodal Structural Richness Index), a closed-form layout score computed with pdfplumber in a median 0.8 s per document on a CPU, reaches leave-one-out kappa = 0.38, statistically tied with XGBoost (0.33) and a raw layout-box count (0.37); a 3B zero-shot VLM scores 0.06 and runs about 280 times slower on a 139-page filing. In a pre-registered experiment we then measure how much text pdfplumber loses against a Docling reference checked on 30 sampled pages. Neither MSRI nor the human ratings predict it. Spearman's rho with 4-gram sequence loss is -0.22 for MSRI (95% CI -0.43 to -0.003; the upper bound reaches zero after a disclosed markup correction) and -0.06 for the human tiers. SEC 10-K filings, rated among the most complex, lose 2.5% to 7.4% of their word sequence; arXiv papers lose a median of 51%, mostly because on 32 of 47 the extractor drops the spaces between words, a failure found at every complexity tier. Since text lost at extraction never reaches the model, we argue that a router should choose the extraction path from a direct quality signal before it chooses between small and large language models. 

---
# Anymotion: A Dataset, Benchmark, and Baseline for Controllable Human Motion Editing 

**Authors**: Haiyang Yan, Jianxin Sun, Yuhan Wu, Libin Wang, Zhiwei Li, Man Zhang, Jingdong Chen, DanDan Zheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.14282)  

**Abstract**: Human motion change is currently hindered by the lack of large-scale datasets, comprehensive benchmarks, and robust algorithms capable of handling diverse motion requirements. To address these gaps, we propose AnyMotion, a novel open-world paradigm for highly controllable and identity-consistent human motion editing across arbitrary scenes and actions. Our contributions are two-fold. First, we establish a hierarchical label taxonomy covering six major categories and 527 fine-grained classes, and curate HME-1M, a large-scale dataset containing 1.04 million editing quadruplets via systematic data balancing, cleaning, and reverse construction. Second, we introduce the Skeleton Chain-of-Thought (SCoT) framework, a two-stage pipeline consisting of motion reasoning and guided generation. In the reasoning stage, a multimodal large language model serves as a cognitive planner to derive target skeletal keypoints and MetaQueries. These outputs subsequently function as explicit structural and semantic priors, providing the necessary guidance for the diffusion transformer to perform high-fidelity motion generation. Finally, built upon our label taxonomy, we present Human Motion-Bench, the first motion-centric benchmark equipped with multi-category fine-grained evaluation metrics. Extensive experiments demonstrate that AnyMotion achieves state-of-the-art performance across diverse editing scenarios. 

---
# ATLAS: Agentic Template-Centric Log Search for Interactive Root Cause Analysis 

**Authors**: Sayantan Pal, Arpit Mittal, Hezhi Xie, Ayush Kumar, Sean Noh, Marina Kalicanin, Rohini Srihari, Pingjin Wen, Debojyoti Dutta, Ganesh Ramesh, Geetha Srikantan  

**Link**: [PDF](https://arxiv.org/pdf/2612.14245)  

**Abstract**: System logs provide critical observability into modern software environments, yet extracting actionable insights is increasingly impeded by the rigidity of standard retrieval methods. Engineers are currently forced to rely on keyword-driven searches that lack semantic flexibility, making debugging workflows vulnerable to log evolution and ineffective when diagnosing unprecedented failure modes. We present ATLAS, an agentic, template-centric log search framework that treats log templates rather than raw log lines as the fundamental retrieval unit. ATLAS combines compact embedding models with hybrid retrieval strategies like query reformulation, lexical reranking, and introduces LogEmbed, a log-specific contrastive encoder, to bridge the semantic gap between natural language queries and structured log templates. We introduce TEMPLAR, a public benchmark for template-level log retrieval. ATLAS delivers significant gains over strong baselines, with Natural Language queries improving from negligible to MRR=0.38. In industrial deployment, ATLAS reduces investigation cycles from weeks to days while achieving 98% log compression with full semantic searchability. 

---
# Rolling KV Caches for Efficient Streaming Inference of Time-Series Foundation Models 

**Authors**: Xiaojian Zhang, Shaoxu Song, Jianmin Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.14237)  

**Abstract**: Time-series foundation models provide accurate zero-shot forecasts, but streaming inference is expensive because each arrival slides the input by one patch while conventional inference re-encodes the entire window. Append-only language-model KV caching is inapplicable because a slide also evicts the oldest patch and leaves the surviving states stale. We introduce a rolling KV cache that treats cross-window reuse as bounded staleness. Per-layer KV states reside in a ring buffer; each fast update evicts one slot, retains the survivors, and encodes only the new patch, while a full refresh every $R$ requests resets the error. We identify two error sources, the changed context of surviving patches and stale KV states read by the new patch, and derive a conditional finite-reuse bound that maps a cache-error budget to a reuse age. On TimesFM-3.0, rolling reuse matches full-recompute accuracy with $5.2\times$--$6.6\times$ lower latency; spending a fixed latency budget on four times more history reduces forecast error by $17\%$. Across nine checkpoints and seven datasets, fixed-period operating points yield $1.4\times$--$5.2\times$ speedups with median error changes below $6\%$, and below $1\%$ for four checkpoints. Per-series context and refresh selection reaches $1.3\times$--$7.4\times$ speedup within a $2\%$ error budget, demonstrating that refresh policies must be calibrated per workload. 

---
# CEPlace: Nonsmooth Global Placement via Collapse-Expand Alternation 

**Authors**: Shuai Wang, Kaitong Jiang, Shilian Chen, Bingdong Li, Peng Yang, Aimin Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.14236)  

**Abstract**: Mainstream global placement (GP) methods optimize smooth surrogates of wirelength and density, whereas placement quality is evaluated by the nonsmooth exact half-perimeter wirelength (HPWL) and linear total grid overflow. Optimizing these metrics directly faces three difficulties. First, local updates rarely correct large-scale misplacement. Second, the metrics give too few update directions: the HPWL subgradient acts only on the extreme pins of a net, and the overflow derivative is zero inside connected overloaded regions. Third, during joint optimization, the overflow penalty suppresses multi-step wirelength-driven rearrangement. We propose CEPlace, a nonsmooth GP framework. First, a learned macro-aware model predicts cluster positions to construct the starting placement and correct large-scale misplacement. Then, CEPlace alternates two steps to supply the missing update directions and shield wirelength-driven rearrangement from the overflow penalty: a Collapse step removes the density term and rearranges cells along the HPWL subgradient within shrinking anchor boxes; an Expand step jointly optimizes wirelength and overflow, moving groups of cells with two-level cluster shifts and spreading cells inside overloaded regions with minimum-cost flow displacements. Final refinement optimizes on the evaluation grid. On 24 designs from ISPD2005, ISPD2011, and DAC2012, with one parameter set and an overflow bound of 0.1, CEPlace reduces the HPWL at the end of GP by an average of 1.53%, 2.10%, and 2.53% across designs in the three suites, respectively, relative to DREAMPlace 4.1 and achieves the lowest HPWL among the five evaluated methods on 15 designs. Notably, on the four designs with over $10^6$ movable cells, the reduction averages 3.75%. 

---
# TMerge: Serializable Execution for Concurrent AI Agents at Parallel Speed 

**Authors**: Yiying Zhang, Yutong Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.14219)  

**Abstract**: This year has seen a huge surge in general-purpose AI agents and harnesses that help humans accomplish various computer-related tasks. As AI agents become more capable, there is an increasing need to run multiple agent tasks or sub-agents concurrently and for humans and agents to work in the same computer workspace. Concurrent execution in the same envi- ronment creates consistency and contention issues. A cleaner way is to run each agent task, and each human, in an isolated virtualized environment forked from a unified base workspace. A key challenge in this forking method is merging the work done in separate virtualized workspaces.
We present TMerge, a system for efficient and correct execution of concurrent multi-agent and human-agent collaboration. The key idea is to merge an agent's work by re-executing its cheap tool calls on the latest committed workspace while reusing its expensive model calls: TMerge's validated replay reuses each recorded model reply whose rebuilt input is unchanged and calls the model again only where the input changed. Evaluation results on 40 task groups from OSWorld, WorkBench, AppWorld, TerminalBench, and WebArena show that TMerge outperforms serial execution by 32% on average and existing solutions by up to 61%, while producing results as correct as serial execution. 

---
# Budget-Conditioned Operator Scheduling for Language Model Program Search 

**Authors**: Cai Li, wangbobo, tianhaide, zhouziqi, fansichi  

**Link**: [PDF](https://arxiv.org/pdf/2612.14209)  

**Abstract**: A test-time program search policy must choose an operator while preserving enough budget to use any feedback it obtains. We present Budget-Conditioned Operator Scheduling (BCOS), a receding-horizon policy that fits paired operator transitions on development problems and applies the same terminal public-score objective at each node of a token- and request-constrained tree. Repair and mutation required larger prompt reservations than fresh sampling in a controlled development probe. A preliminary experiment confirmed that these reservations can terminate search even when candidate slots remain. We compare the planner with a one-step policy sharing its transition model and with LinUCB from identical valid, unlocked prefixes. In the original DeepSeek pooled comparison (75 complete paired problems), three-step BCOS passed 28, matched one-step passed 31, and LinUCB passed 29. The difference against matched one-step was -4.0 percentage points (95% CI [-13.3, +4.0]). Replacing 42 transport-affected blocks with their 75-second repeats changed that difference to -10.7 points in a fault-selected sensitivity analysis. In a separate Qwen4-35B-A3B pilot, two tight-budget draws from the same prefixes gave a task-clustered difference of -3.3 percentage points against the matched one-step policy (95% CI [-9.9, +3.3]). Neither generator study establishes a reliable hidden-test gain from three-step planning. A historical audit covered 76 public-score locks, of which 51 passed the official tests. Stopping at lock would save 43.4% of accounted tokens. An independent suffix oracle recovered four of the 25 locked failures, raising passes from 51 to 55 of 76. 

---
# Living, Governed Agent Memory in PostgreSQL (post-graph-rag) - Continuous-Time Decaying Signals, Concept Overlays, and Self-Auditing Ontologies 

**Authors**: Chandan Rajah  

**Link**: [PDF](https://arxiv.org/pdf/2612.14093)  

**Abstract**: Long-lived agent memory fails after indexing, not only during retrieval: sources go stale or get retracted, shared entities bridge conflicting eras, flat entity graphs lose thematic structure, and schemas drift unchecked. Destructive overwrites erase historical recall, while SQL DELETE breaks least-privilege audit databases.
post-graph-rag (v1.23-v1.27) adds three strictly additive lifecycle layers inside one PostgreSQL database. Continuous-time Signals store unbounded latent direct and propagated accumulators with exact half-life decay, bounded tanh readout, bi-temporal and hub-safe ripples, and zero-residual retraction. A three-layer Concept overlay builds acyclic taxonomic DAGs and risk-tiered self-auditing ontologies. UPDATE-only tombstoning and batched provenance enforce least-privilege governance.
Across seven paired PostgreSQL 18 suites (frontier gemini-3.6-flash with an independent three-judge panel plus local models), we isolate each mechanism on fixed graphs. On all 78 LongMemEval knowledge-update instances, relation signals reach 97.44 percent accuracy with 100 percent rank neutrality, while hard chunk filtering reveals a destructive-overwrite cliff on historical/comparative queries (100.0 percent to 28.6 percent, McNemar p = 0.0020). Across five Boeing 10-K filings, naive retraction poisons 63.9 percent of shared hubs and cuts relations by 91.0 percent; hub-safe protection spares 36/36 hubs, and pre-top-k UPDATE-only tombstoning reaches 100.0 percent unanimous accuracy with 1.0000 provenance accuracy and zero deletes. Concept overlays add +12.5 points on thematic synthesis (64.9 percent blind pairwise win rate) with 100 percent dossier suppression, safe-tier ontology promotion flags 12 signature violations, and six-partition retrieval sustains 14.62 QPS with 0.0 percent leakage.
Code: this https URL, this https URL 

---
# Creation Method of Komorebi Design Using Deep Learning and Evolutionary Algorithm 

**Authors**: Keita Kado, Jun Toba, Jun Munakata  

**Link**: [PDF](https://arxiv.org/pdf/2612.14083)  

**Abstract**: This study proposes an optimization method based on qualitative scores, specifically focusing on the similarity to nature-like features. The key to the proposed method is the utilization of a deep neural network trained for classifying depth images of objects, including natural objects. An evolutionary algorithm is employed to explore the parameters of a generative algorithm to minimize the loss. A test themed on "Komorebi-like-design" demonstrated a strong correlation between the losses and the results of a paired comparison method experiment using images generated by the proposed method. 

---
# Locking and Unlocking Modules: Contextual Inference From Motor Learning for Adaptive Agents 

**Authors**: Tianyu Wang, Xi Vincent Wang, Lihui Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.14069)  

**Abstract**: Agents combining modules such as perception, dynamics and control must adapt without overwriting accurate ones, even when shared errors mix their effects. Motor learning credits errors to their source, recalls contexts and keeps accurate models locked. In factored contextual inference (FCI), each module keeps a sticky Chinese-restaurant-process context memory, and a joint posterior over changed modules unlocks them from a protected base for gated online correction (FCI-F). We characterise when shared channels separate module changes and show that composing exactly known stored contexts is identification, with cost independent of parameter dimension at fixed separation. In modular linear systems, gains from factoring and memory grow with module dimension. In 50 closed-loop LIBERO-spatial episodes, removing memory, factoring, lock, gate or tracker raises hand deviation where predicted (0.07 to 0.80 cm), and the joint posterior lowers it by 0.18 cm against bounded independent learners, mostly after a change. With FCI-F's tracker and a calibrated base prior, factorial switching with memory matches FCI-F within 0.10 cm (secondary). Whole-stream point estimates of success or accuracy lie within 0.05 of the best adaptive comparison. Around a frozen vision-language-action policy, FCI-F is non-inferior to a tuned always-on learner (margin 0.05), leads a learned adaptation module by 0.17 to 0.44 in success beyond its training range, and returns to base more slowly when a perception path lies outside its signature. Around a frozen classifier, FCI composes two shifts 4.0 percentage points better than a matched global posterior. Nineteen evaluations were pre-registered internally, fourteen with verifiable code hashes. 

---
# ParetoPush: Expanding the Accuracy-Efficiency Frontier of Search Agents Beyond Their Natural Rollouts 

**Authors**: Ruiying Peng, Jun Li, Baoquan Fan, Yutao Xie, Wenqian Cui  

**Link**: [PDF](https://arxiv.org/pdf/2612.14034)  

**Abstract**: Search agents must balance answer accuracy against the cost of tool calls. Existing methods optimize this trade-off over the policy's natural rollouts, treating the frontier of sampled endpoints as the best the policy can reach, and judge each search step only by its correctness or necessity. We instead track how answer reliability changes as tool calls accumulate along a single path, and find that confidence in the gold answer often peaks at an intermediate stop and then declines. Many natural endpoints are thus dominated by an earlier, cheaper, and more reliable stop on the same path, so the policy's true frontier lies within its paths rather than at their endpoints. Building on this finding, we propose ParetoPush. Its reliability--efficiency rewards use gold-answer confidence to penalize only the calls made after the most reliable stop on each path. Prior work that forces answers on prefixes turns them into rollout-level rewards or a separate stopping controller, neither of which tells the policy where to stop. ParetoPush instead introduces a joint gradient update that distills these earlier stops into the policy at the token level while GRPO reinforces its best natural rollouts. On four multi-hop QA benchmarks, ParetoPush improves accuracy while substantially reducing tool calls, and achieves the highest Pareto hypervolume on every benchmark. 

---
# DecodingTrust-Lab: A Unified Red-Teaming Platform for Scientific LLM Agents 

**Authors**: Yang Zhang, Chengquan Guo, Qichang Liu, Bo Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.14029)  

**Abstract**: As Large Language Model (LLM) agents become capable of carrying out complex scientific tasks with tools, they also raise the potential risk of misuse, such as falsifying research records or helping proliferate controlled substances. Existing evaluations of scientific agents are inadequate in either incomplete risk taxonomies, unrealistic environments, or weak adversaries. To bridge this gap, we introduce DecodingTrust-Lab (DT-Lab), a unified red-teaming platform and benchmark for evaluating the risks of scientific agents in chemical, biological, radiological, and nuclear (CBRN) domains. DT-Lab serves 113 real open-source scientific tools to the agent through Model Context Protocol (MCP) servers, derives a four-dimensional risk taxonomy including 221 real-world policy items, and instantiates it with 612 expert-reviewed low-specificity tasks and 423 high-specificity variants grounded in real database queries. We further develop an adaptive red-teaming agent that refines its attack strategies across attempts, and use it to evaluate four frontier models under single- and multi-turn attack settings. Attack success rates range from 16.2% to 60.1% across models, and cross-model failure patterns exist: for example, attacks on research integrity succeed up to 3.2 times as often as those on direct harm. We release 8,280 scored attack trajectories and 87 red-teaming skills to support future work. Our results reveal uneven and inadequate protection across scientific risks and agents, underscoring the need to develop and evaluate scientific agents and defenses in realistic settings. 

---
# RubricShift: How Observing Outputs Changes Visual Generation Evaluation 

**Authors**: Shweta Bhardwaj, Ankit Khedia, Shikha Kumari, Syed Shakeel Imdad, Navaneeth Bodla, Tianyi Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.14003)  

**Abstract**: Generation instructions describe what an image or video should depict, but often leave implicit how faithfully, consistently, or plausibly that content should be rendered. Rubrics constructed from instructions and source media may therefore overlook important visual failures, even when every specified criterion is correctly evaluated. Inspecting generated outputs can reveal missing requirements, but may also introduce criteria tailored to the observed generations. We introduce RubricShift, a paired human study examining how output exposure changes evaluation requirements and whether the discovered criteria improve visual generation evaluation. Across 259 tasks spanning five image and video generation settings, annotators first construct output-blind rubrics and then add criteria after inspecting outputs from three generators, yielding 860 additions and 23,034 criterion--output judgments. We identify a substantial specification--discovery gap: 69% of additions check previously unspecified properties, and 80.6% of their detected failures are unmatched by corresponding output-blind failures. These additions change the top-scoring output set in 20% of tasks, primarily by resolving ties. 

---
# Choosing the Second Check: Provenance-Guided Verification for AI Agents 

**Authors**: Parag Paul, Saurabh Sarkar, Avinash Anand, Eugene Cheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.13974)  

**Abstract**: When standardizing on a single agent harness, system prompts, context rules, and tool sets become homogeneous, causing agents to share identical blind spots. This phenomenon of shared blindness severely undermines simple multi-agent verification panels, as checkers fail on the exact same edge cases as the primary generator. While prior work advocates for general harness diversity or uniform human expert allocation, we propose a dynamic alternative: provenance-guided verification path selection. Rather than running a static suite of checkers, our system dynamically selects an optimal second check based on the execution trace and lineage of the primary agent's first attempt. In this paper, we formalize this framework as a cost-sensitive decision problem and present a registered-report-style protocol accompanied by a rigorous pipeline validation simulation. While a simulation cannot replace empirical evaluation, it serves to map the theoretical bounds, calculate statistical power, and identify the break-even trace selector fidelity (79.0%) below which trace routing underperforms simpler metadata heuristics. We outline an exact statistical plan using binomial sign tests and Wilcoxon signed-rank tests, detail an experimental design that isolates escalation from routing, and predefine failure diagnostics to handle negative or inconclusive outcomes. 

---
# Aldebaran: Algorithm-system Co-design via Micro-cluster Balancing and Adaptive Query Searching for Retrieval-Augmented Generation 

**Authors**: Sanjali Yadav, Udit Gupta, Tom Goldstein, Bahar Asgari  

**Link**: [PDF](https://arxiv.org/pdf/2612.13965)  

**Abstract**: The proliferation of Retrieval-Augmented Generation (RAG) systems has driven distributed vector datastores to unprecedented scales, where retrieval latency and throughput become critical bottlenecks. Prior work has shown that partitioning datastores and routing queries to relevant shards can reduce retrieval overheads, but leaves significant performance on the table due to load imbalance across partitions and fixed search parameters that waste compute on easy queries.
To further improve retrieval efficiency and system throughput, we present Aldebaran, an algorithm-system co-design framework that addresses these bottlenecks through two key contributions. First, we introduce a micro-cluster balancing approach, which decouples semantic grouping from physical sharding to create equal-capacity partitions, eliminating the straggler effect that forces GPU idle time at synchronization barriers. Second, we propose an adaptive per-query nprobe selection technique via a lightweight ML model that tailors search depth to query difficulty, reducing unnecessary computation without sacrificing retrieval quality. Across diverse datastore configurations and LLM architectures, Aldebaran reduces end-to-end retrieval latency by up to 1.61x over the strongest distributed baseline and over 8x over monolithic systems, while improving recall on difficult queries from 77.5% to 91%. 

---
# DTLPAC: Arithmetic Circuit for Scalable Decision-Theoretic Logic Programming 

**Authors**: Zequan Huang, Damiano Azzolini, Fabrizio Riguzzi, Jacques Robin, Antoine Leblanc, Nourhène Ben Rabah, Bénédicte Le Grand  

**Link**: [PDF](https://arxiv.org/pdf/2612.13959)  

**Abstract**: Decision-theoretic logic programs (DTLPs) provide a declarative framework for knowledge representation and decision-making under uncertainty. They combine the first-order, relational representation of logic programs with the probability, decision, and utility semantics of decision networks. To solve DTLPs, the leading technique is based on knowledge compilation. However, existing solutions scale poorly, as they either compile the full decision theory or enumerate decision strategies exhaustively. To address this, we present DTLPAC, an approximate solver for one-shot DTLPs that reformulates and compiles the expected utility objective into an arithmetic circuit amenable to efficient gradient-based optimization. Furthermore, we develop a $k$-best variant of DTLPAC based on partial compilation to handle large, probability-heavy DTLPs beyond the reach of exact compilation. The experimental evaluation across two benchmark DTLP families shows that DTLPAC outperforms the state of the art, often by several orders of magnitude in runtime and circuit size. Moreover, we find that DTLPAC computes an optimal strategy for all 102 benchmark DTLPs solved by at least an exact solver within 24 hours, nearly four times as many as the state-of-the-art approximate solver. 

---
# PatchlessBench: Can Coding Agents Spot High-Severity Fixes Inside the Patchless Window? 

**Authors**: Liav Eitan, Amit Berger, Lilach Saban, Roy Hajaj  

**Link**: [PDF](https://arxiv.org/pdf/2612.13924)  

**Abstract**: When a vulnerability in open-source software is fixed, the fix is committed in public before anyone announces it. Until the advisory appears, the fix is visible to everyone and flagged to no one. This is the patchless window: attackers can read the commit and work out the vulnerability, while the scanners defenders rely on wait for the advisory and stay silent. For recent high-severity fixes the window is almost always open, and most of their commit titles give no hint that the change is a security fix. PatchlessBench measures whether coding agents can find such fixes inside the window: each task gives an agent five repositories and 200 recent commits and asks it to raise the high-severity fixes among them, 89 in all. We evaluate eight agent configurations over three attempts each and report recall with precision beside it. Even the best agent misses 59% of the fixes, and 31 of the 89 are raised by no agent in any attempt. Reading the code is not what stops them: 22 of those 31 had at least 90% of their changed code displayed to an agent at least once. 

---
# ELIAS: Efficient LLM Inference via Adaptive Speculative Decoding in the Collaborative Edge-Cloud Continuum 

**Authors**: Songyuan Li, Ahmed M. Abdelmoniem  

**Link**: [PDF](https://arxiv.org/pdf/2612.13901)  

**Abstract**: Nowadays, LLMs are transforming smart mobile applications but demand high-quality, efficient responses. Edge computing is a solution, yet existing methods (model compression, distributed partitioned LLM inference) often compromise either response quality or efficiency. To this end, we reposition speculative decoding for robust and efficient LLM inference at the collaborative edge-cloud continuum. A lightweight edge-based draft LLM generates candidate tokens, which a powerful cloud-based target LLM batch-verifies to preserve cloud LLM-level output quality. However, naively deploying speculative decoding at edge-cloud falls short in: (1) suboptimal edge draft LLM configurations can waste local computations and slow candidate token generation, impairing end-to-end speculative decoding throughput; (2) it is non-trivial to sustain high-performance speculative decoding in dynamic edge-cloud environments. Therefore, we propose ELIAS (Efficient LLM Inference via Adaptive Speculative Decoding) in collaborative edge-cloud. ELIAS learns the user-query pattern and the speculative decoding behavior on heterogeneous edge devices, based on which edge draft LLM deployment decisions are made by solving a per-edge optimization problem. Furthermore, ELIAS includes a distributed, workload-aware mechanism to tune the edge speculative decoding length at runtime with theoretically-provable close-to-optimal performance guarantees. Experimental results demonstrate that ELIAS improves speculative edge-cloud decoding throughput, reaching 1.48x speedup in different situations over key baselines. 

---
# git-signoff: Bringing Human Accountability Back to Agent-Powered Research 

**Authors**: Jerry Lin  

**Link**: [PDF](https://arxiv.org/pdf/2612.13894)  

**Abstract**: As coding agents author a growing share of research and production code, traditional code review risks degrading into agent-led adversarial testing and human rubber-stamping. While future models may reliably catch bugs that currently require human oversight, improved capability does not override two fundamental principles: (1) human practitioners remain accountable for the correctness of the final artifact, and (2) justified confidence in a system requires genuine comprehension of it. Yet the volume and speed of agent-generated code make thorough human review prohibitively slow, and short-term financial and academic incentives do little to reward the effort. To begin addressing this gap, we present git-signoff, a harness-agnostic protocol that inverts the review relationship, requiring the reviewer to demonstrate what changed and why. Prior to merging, the agent interviews the human across four fixed axes: mechanics and intent, trade-offs and edge cases, boundary conditions and failure loudness, and ownership. If all axes are passed, the agent creates a Git Signoff Attestation (GSA): an empty, optionally signed commit mirrored into refs/notes/signoff. Its trailers bind the reviewed commit and tree, a transcript digest (when available), interviewer metadata (harness, model, and profile), the confirmed reviewer identity, and the trade-offs and risks the human accepted. We report deployment observations from a scientific analysis repository and state what attestation commits do and do not prove. 

---
# Myla: Maximizing Yield on Lean Hardware for Resource-Constrained MoE Inference 

**Authors**: Sanjali Yadav, Helya Hosseini, Ubaid Bakhtiar, Donghyeon Joo, Rishit Ghosh, Bahar Asgari  

**Link**: [PDF](https://arxiv.org/pdf/2612.13878)  

**Abstract**: Older GPUs remain in workstations and compute clusters, yet modern inference software increasingly targets newer hardware, leaving these devices with limited support or poor performance on emerging workloads. We present Myla, a runtime that repurposes resource-constrained CPU-GPU systems for local Mixture-of-Experts (MoE) inference. Rather than treating the CPU as a passive offload device, Myla makes it a first-class compute engine, adapting to each platform's GPU memory, CPU throughput, arithmetic support, and PCIe bandwidth. Hardware measurements guide expert-granular GPU residency and phase-specific execution. Reuse-aware prefill decides when to execute experts on the CPU or stream their weights to the GPU, while decode keeps weights stationary to avoid repeated expert-weight transfers. Fused CPU kernels, generation-compatible GPU kernels, and lightweight layer-granular coordination overlap CPU and GPU work. An analytical model predicts unseen-model decode throughput with 4.8% mean error to guide deployment decisions. Across seven lean systems, Myla achieves a 1.35x geometric-mean speedup over tuned this http URL. With Myla on both platforms, lean GPUs deliver up to 3.2x the generated tokens/s per GPU acquisition dollar of a consumer-grade RTX3090. 

---
# SDGYM Benchmarking generative relational models for synthetic data generation 

**Authors**: Sarah Alnegheimish, Frances Hartwell, Felipe Hofmann, Plamen Valentinov Kolev, Andrew Montanez, Romain Palazzo, Neha Patki, Kalyan Veeramachaneni, Roy Wedge  

**Link**: [PDF](https://arxiv.org/pdf/2612.13814)  

**Abstract**: SDGym benchmarks generative relational models (GRMs) across datasets on two measures: synthetic data quality and runtime. It asks a practical question: How much better is the synthetic data when we spend more on compute? To win on a dataset, a technique must produce higher-quality synthetic data than GaussianCopula, a baseline with roots in the 1960s. It must also run faster or produce higher-quality data than each competing technique. These criteria help enterprises shortlist techniques worth evaluating. To our surprise, a GRM method based on GaussianCopula itself remains competitive on quality and runtime across many datasets. 

---
# Human Understanding at Machine Speed: A Decision Model of Research Comprehension, with Conditional Bounds and Simulations 

**Authors**: George Koomullil  

**Link**: [PDF](https://arxiv.org/pdf/2612.13798)  

**Abstract**: Research now arrives in greater volume and larger pieces, some produced and checked by machines, and understanding has not been shown to keep pace. We ask what limits a researcher's understanding of a research article, and study one part by computation: how much a short assessment of a reader can save when the system's model of that reader is wrong. We pose comprehension as a decision problem under uncertainty about what a reader knows, with the outcome fixed first: the active time needed to reach a stated quality, unaided, at a delay, on changed problems. Thirteen elementary propositions give conditional bounds. On eight published proof graphs with simulated readers, a system asks ten questions, then teaches or skips each unit. When its model of readers fits, it has about 70 percent of the saving of a tutor who knows the reader's state, 15 points of it from the prior alone. With readers of another kind, whom the model does not fit, it has about 15 percent. Choosing questions by expected saving and by reduction of uncertainty gives similar mean plan times. On small graphs solved exactly, with readers held fixed, a wrong model costs more than looking one step ahead. A scalar reader model trails the graph model at ten questions in every case and catches up with more questions when the graph or state model is wrong. A mixture is the most even in the cases tested. In a time model with assumed constants, five levers give a 2.23-fold paper throughput and a 1.46-fold index of new units retained if returns cost 0.04 of a reading. At the 0.13 we propose the figures are 1.81 and 1.18, and returns then lower throughput while raising the units held. None is an observed human learning gain. We propose a method that keeps unaided, assisted and independent evidence apart, and a protocol to test it with delayed, unaided tasks. The method is not implemented, and we report no experiment with readers. 

---
# A Controlled Benchmark of NeuralSound and Moises for Two-Stem Music Source Separation 

**Authors**: Anik Ekka, Tashin Ahamed  

**Link**: [PDF](https://arxiv.org/pdf/2612.13797)  

**Abstract**: Commercial music source-separation services are widely used for vocal isolation and instrumental extraction, yet standardized evaluations of their performance remain limited. This study presents a developer-conducted comparison of NeuralSound and Moises using all 50 recordings from the MUSDB18-HQ test set in a two-stem vocals/accompaniment setting. Both services processed identical, unmodified mixtures, and their outputs were evaluated using SI-SDR, SI-SIR, SI-SAR, BSS Eval v4, global SDR, spectral distances, and CLAP-based Fréchet Audio Distance (FAD). Statistical comparisons employed paired Wilcoxon signed-rank tests with Holm correction and bootstrap confidence intervals. NeuralSound achieved higher scores on most objective metrics, with median paired SI-SDR improvements of 0.51 dB for vocals (95% CI: [0.31, 0.67]; 39/50 tracks) and 0.96 dB for accompaniment (95% CI: [0.70, 1.31]; 43/50 tracks). BSS Eval SDR and CLAP-FAD also favoured NeuralSound on both stems. However, A-weighted mel-spectral distance and residual levels during vocal-free passages showed no significant differences, while Moises performed better on individual tracks by up to 6.4 dB in vocal SI-SDR. Overall, NeuralSound demonstrated a modest but consistent objective advantage under the tested conditions, although perceptual superiority remains unverified. Disclosure: this comparison was conducted by NeuralSound, which has a commercial interest in the results; independent verification is encouraged. 

---
# Let's Fail Step by Step: Better Contrastive Distillation with Reliable Worse Teachers 

**Authors**: Yunjae Won, Hyeonbin Hwang, Minjoon Seo, Seong Joon Oh  

**Link**: [PDF](https://arxiv.org/pdf/2612.15491)  

**Abstract**: Contrastive Distillation, which trains a student policy using a reward defined by the log-probability gap between two teacher policies, has recently gained attention as an alternative to On-Policy Distillation. However, prior approaches typically contrast a task-specific, RL-trained teacher with a base policy, limiting scalability to larger teacher models and broader task domains. We instead propose to contrast a strong teacher with a negatively steered version of itself, using a natural-language description encouraging undesirable behaviors. This removes the need for task-specific RL training while providing a simple and interpretable way to control contrastive rewards. On mathematical reasoning tasks, we show that steering the negative teacher toward incorrect or non-rigorous reasoning substantially improves the reward's training effectiveness, whereas positive steering using privileged information or behavioral descriptions yields only marginal gains. We analyze this asymmetry through the Steering-Success Rate, defined as the probability that a completion from the steered policy is preferred over (for positive steering) or dispreferred to (for negative steering) one from the base policy. We theoretically show that this quantity is related to the converged student's win rate over its KL-regularized reference policy under certain conditions. Through ablations, we show that training performance follows the trend of the Steering-Success Rate of its corresponding contrastive reward. In particular, negative steering consistently achieves higher success rates than positive steering, and improving its reliability further enhances the reward's training effectiveness. Together, our results establish natural-language steering as a simple and intuitive approach to contrastive distillation, while highlighting Steering-Success Rate as a useful criterion for designing effective contrastive rewards. 

---
# AHa-3D: 3D-Based Feedback and Refinement Loop for Agentic Real2Sim 

**Authors**: Congrong Xu, Siyuan Bian, Jun Gao  

**Link**: [PDF](https://arxiv.org/pdf/2612.15487)  

**Abstract**: Frontier coding agents such as GPT-6 Astra can now write a whole room as a Blender program, which makes them a promising route to real-to-sim (Real2Sim) reconstruction from a photo or a video. These agents work in a feedback-refinement loop: they render the scene, compare it with the input and edit the scene program. We systematically study this loop and find a problem in each of its two parts. In feedback, the agent struggles to locate errors: it does not know which objects and frames to inspect, and can overlook small misalignments. In refinement, it predicts numerical values, such as object poses and light powers, by trial and error, which is slow and imprecise. Both, however, are well-studied problems in 3D vision. We present AHa-3D, a harness that brings 3D vision into the agentic loop as tools and leaves the judgments to the agent. For feedback, we leverage 3D-based priority queues and frame proposals to tell the agent what to inspect and from which frames, and X-Ray overlays the depth difference and the object's edges on the input, so that even a few-pixel offset becomes visible. For refinement, numerical solvers fit object poses and light powers, and the agent accepts or rejects each fit. AHa-3D lowers the Chamfer Distance of the best prior method on HARMONY300 by 20% and its photometric loss by half, outperforms all the baselines on two video benchmarks, and builds complete rooms from in-the-wild RGB videos. The project page is at this https URL. 

---
# Pretraining Generalizable Optimizers for Constrained Multi-Objective Optimization 

**Authors**: Weibo Gao, Xingyu Wu, Kay Chen Tan  

**Link**: [PDF](https://arxiv.org/pdf/2612.15448)  

**Abstract**: Pretrained optimizers have shown promise in learning reusable search strategies across black-box optimization problems. However, existing pretrained optimizers primarily address unconstrained problems, while learning-based approaches to constrained multi-objective optimization problems (CMOPs) remain largely limited to specific search mechanisms. A key challenge in learning generalizable search strategies for CMOPs is that complex interactions between objectives and constraints require dynamically balancing feasibility, convergence, and diversity across different problems and search stages. To address this challenge, we propose \textbf{UniCMO}, a pretrained \textbf{Uni}fied \textbf{C}onstrained \textbf{M}ulti-Objective \textbf{O}ptimizer that learns to generate candidate populations conditioned on current and historical search states. UniCMO learns dimension-general, constraint-aware search representations to share search knowledge across problems and exploits problem-specific population structures to translate this knowledge into adaptive search behaviors. It first learns from the complementary optimization experience of multiple evolutionary algorithms and then refines its strategies through feedback from its own search. Experiments demonstrate the generalization and dimensional scalability of UniCMO, with a single model surpassing the strongest teacher in seven of eight hypervolume ratio comparisons and achieving the highest aggregate ratios across all evaluated dimensionalities in out-of-distribution settings. 

---
# One-Step Feature Learning in Two-Layer Networks: Polynomial Features 

**Authors**: Ethan Young, Guido Montúfar, Rishi Sonthalia  

**Link**: [PDF](https://arxiv.org/pdf/2612.15423)  

**Abstract**: We analyze the feature matrix of a two-layer network in the proportional regime after one gradient step with weight decay, under both NTK and mean-field scaling, for Gaussian inputs whose covariance has an anisotropic, possibly ill-conditioned bulk plus a rank-one spike. Replacing the activation by a fixed-degree generalized Hermite truncation, we use Wick products to decompose the trained feature matrix into a bulk term plus a polynomial of low-rank terms, up to $o(\sqrt{n})$ operator-norm error. This correction consists of pure powers and mixed products of the input spike and the low-rank gradient directions, together with a constant shift. A single threshold exponent $\kappa$ combining network scaling, spike strength, and step size bounds the polynomial degree and the rank of the correction, and the $\kappa = 0$ boundary corresponds to a maximal-update ($\mu$P) parametrization. We also show that the gradient step shifts each neuron's conditional preactivation variance over bulk inputs, causing higher Hermite terms to contract into lower degrees and creating a constant feature at the $\sqrt{n}$ scale. Omitting this shift can make ordinary-power expansions fail. Finally, when the input-bulk covariance has power-law spectral decay, the preactivation variances shrink with dimension, which removes higher variance contractions and, for sufficiently smooth activations, allows us to extend the $o(\sqrt{n})$ operator-norm approximation from the truncated activation to the full activation. 

---
# When English Says Only "You": Script and Social Register in LLM Generation 

**Authors**: Madhu Sudhan Rao Beesetty, Surbhi Sharma, Deepa Batlahalli Shivanna  

**Link**: [PDF](https://arxiv.org/pdf/2612.15419)  

**Abstract**: Does requesting Latin-script romanization change the address register an LLM chooses when translating English "you"? We test eight models from five vendors on seven languages, with 242 message frames in three social contexts. Under the tested prompts, judges label romanized output as more familiar in every language; the instruction's friend cue may contribute. Judge-derived sensitivity does not detectably decrease in Telugu or Kannada (Telugu is exploratory), and increases in Hindi under both LLM judges. The predicted ordering by romanized volume reverses under the primary judge only. Urdu moves like Hindi; Russian loses sensitivity, mostly through one or two models. Bengali and Japanese estimates depend on judge coding. Hypotheses were preregistered; analysis deviations are disclosed. All effects are judge-derived. Partial post-review human analyses do not replace submitted results: Telugu agreement is below the registered gate, pooled judge-human kappa gaps exceed 0.10 at point estimate for Hindi and Telugu (each informative pooled interval includes 0.10; Kannada's are zero-width), and paired human-label delta is not estimable. 

---
# From Predicting to Deciding:A Causal Agentic Framework for Conversational Intervention Analysis in Retail 

**Authors**: Sourish Dey  

**Link**: [PDF](https://arxiv.org/pdf/2612.15411)  

**Abstract**: Large language model (LLM) agents are increasingly used as natural-language interfaces to business data, but the analytics they call are usually predictive rather than interventional. Business questions such as "which lever should I pull, and by how much?" cannot be answered reliably from historical correlations: a promotion timed around a holiday can look more effective than it really was. We present a framework that couples causal inference with a conversational agent, so a non-technical user can ask such questions in plain language and receive an answer grounded in estimated cause and effect. An inference layer estimates how an intervention's effect varies across contexts and turns this into a confidence-qualified recommendation, while an agentic layer interprets the question, calls the right analysis, and audits its answers. On a large public retail dataset, two markdown levers each show a significant average effect, but neither survives further testing: one fails a fixed-effects check, and the other is not corroborated by an independent backdoor estimator. The estimated effect is therefore specification-dependent, compounding individual-level heterogeneity. The framework's checks behave largely as intended, separating a genuine effect from a spurious one only where the evidence supports it. Two further results extend beyond this system. First, an evaluation methodology pairing causal refutation with golden-set, ablation, and adversarial testing, reported with null results and bugs intact. Second, LLM-as-judge groundedness scores did not move when two real tool-level bugs were present, showing that a common automated evaluation practice can miss the correctness failures that matter most. This applied contribution offers a reproducible template for moving from descriptive dashboards toward responsible conversational decision support. 

---
# Metric-Based Few-Shot Learning with Stochastic-Lyapunov Regularization 

**Authors**: Mohammed Ayalew Belay, Amirshayan Haghipour  

**Link**: [PDF](https://arxiv.org/pdf/2612.15391)  

**Abstract**: Prototypical networks classify a query by its distance to class prototypes, the mean embeddings of a few support examples. Because the embedding is updated after every training episode, each prototype traces a trajectory through the embedding space, and we observe that these trajectories wander rather than settle: projected onto their principal components they form long, looping and jagged paths, so the class centers and the decision boundaries between them keep moving throughout training. We explain this behavior by modeling the prototype dynamics as a stochastic differential equation driven by the episodic gradient and by sampling noise, and we show that the episodic loss provides no restoring force along the directions in which prototypes drift. We then introduce two stability-inducing penalties on the prototype trajectory: a velocity term that damps the displacement between consecutive prototypes and a stochastic-Lyapunov term that pulls prototypes toward an exponential moving average of their own history. We show that the regularized recursion admits a Lyapunov function whose expectation is uniformly bounded, and we derive an identity showing that the regularizers attenuate the accumulated gradient impulse by an explicit factor, which shrinks drift linearly and diffusion quadratically in that factor. Trajectory statistics on four benchmarks, namely path length, temporal variance, inter-class spread and drift, confirm that the regularized prototypes are confined and smooth, and a sweep of the regularization weight exposes the trade-off between prototype stability and few-shot accuracy 

---
# How Trustworthy Are Partial Spoof Detectors? A Cross-Domain Operational Audit for Speaker Recognition 

**Authors**: Yash Sukhdeve, Ajan Ahmed, Masudul H. Imtiaz  

**Link**: [PDF](https://arxiv.org/pdf/2612.15384)  

**Abstract**: Partial spoof detection is harder than full-utterance detection because only a small part of the signal is manipulated. At the same time, the rest stays bonafide, so a detector needs to decide both whether an utterance is manipulated and where it happens. Existing systems do well on PartialSpoof, but newer datasets use more realistic attacks (LLM-guided word replacement, modern multilingual TTS, neural speech editing), so it is unclear whether cues learned from older attacks still transfer or whether different architectures fail in different ways. We audit three representative localization detectors, MRM, BAM, and CFPRF, across PartialSpoof, LlamaPartialSpoof, PartialEdit, and the English subset of HQ-MPSD, with thresholds calibrated in-domain and applied without target-domain recalibration. Detectors that perform well on PartialSpoof degrade sharply once the attack distribution changes. BAM and MRM fall below 1 % utterance-level EER on PartialSpoof, but on LlamaPartialSpoof, utterance-level EER reaches 12.26 - 27.65 % and segment-level EER 24.52 - 43.82 %, and PartialEdit pushes segment-level EER to 32.71 - 45.15 %. Majority-vote fusion does not recover performance because the detectors fail on the same utterances, and per-utterance IoU shows that a detector can flag an utterance while still missing the manipulated region. PartialSpoof-trained cues therefore transfer unevenly, and the audit protocol used here offers a practical way to test detector generalization before deployment. 

---
# FR-FP4: Designing a Fault-Resilient FP4 Quantization for LLMs 

**Authors**: Swastik Bhattacharya, Dipali Jain, Amisha Srivastava, Shamik Kundu, Sanjay Das, Samit Shahnawaz Miftah, Arnab Raha, Kanad Basu  

**Link**: [PDF](https://arxiv.org/pdf/2612.15379)  

**Abstract**: The rapid deployment of Large Language Models (LLMs) in safety-critical applications places stringent demands on memory efficiency, energy consumption, and reliability. Low-precision quantization, particularly 4-bit floating-point (FP4) formats, has emerged as an effective approach for reducing memory and computational costs while maintaining high model accuracy. However, the fault resilience of FP4-quantized LLMs remains largely unexplored. Existing mitigation techniques, such as Error-Correcting Codes (ECCs), incur substantial storage and energy overheads that diminish the benefits of FP4 quantization. In this work, we perform systematic bit-flip fault injection experiments on models quantized using different FP4 quantization schemes to characterize their fault sensitivity. Guided by these findings, we propose FR-FP4, a fault-tolerant FP4 quantization format that balances model accuracy, numerical fidelity, and fault resilience. Our results demonstrate that FR-FP4 effectively mitigates the impact of hardware faults without compromising the efficiency gains of low-precision quantization. Under faults affecting 3% of scale values, models quantized using FR-FP4 achieve up to a $1.39\times$ lower $R_{ppl}$ than models quantized using FP4 with only E4M3 scales on LLaMA-3.1-8B. When faults affect 3% of the weights, FR-FP4 achieves a $3.96\times$ lower $R_{ppl}$ than NVFP4 on LLaMA-3.1-8B. 

---
# Learning to Share, Not to Reason: What Recursive Collective Intelligence Teaches LLM Agent Groups 

**Authors**: Di Zhu, Zihan Chen, Lei Nico Zheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.15369)  

**Abstract**: Recursive collective intelligence (RCI) is the collective counterpart of recursive self-improvement: a group of large language model (LLM) agents is trained on its own verified discussions, generation after generation, and its accuracy on tasks with distributed information rises without answer labels. We ask what such a multi-agent system learns. We rebuild the RCI chain of He et al. (2026) with a 4B model and low-rank adapters on one consumer GPU, run four generations in two independent lineages, and write group accuracy as a sum over the number of private facts available to an agent. The distribution of available facts measures sharing, accuracy at a given number of facts measures reasoning, and 7,326 runs let us measure both. (1) Sharing improves in every generation: the share of runs with every private fact stated rises from 0 to about 0.86, while accuracy reaches 0.80 after one generation and gains only 0.03 in the next three. (2) Reasoning does not move: on HiddenBench an agent with every fact available is right 0.84 to 0.89 of the time in every generation, and one curve per lineage reproduces the accuracy of all eight trained models within 0.03. With that curve fixed, accuracy under RCI is bounded by 0.86 to 0.87, below the 0.92 of one agent given every fact. (3) One generation of RCI is worth two extra copies of every fact, and a model of transmission and integration predicts accuracy at each level of redundancy: training makes facts arrive, and an arrived fact is used about four times in five. (4) Recursion needs the group's latest output: continuing on the untrained model's output loses sharing and costs 0.10 to 0.14 in accuracy at the third generation. On hidden-profile tasks, RCI removes a communication failure and leaves the reasoning of the members where it was: the recursion compounds the behaviour that its check rewards, and the base model's reasoning caps accuracy. 

---
# DP-RAG: Dual-Database Document Supply-Chain Poisoning in Retrieval-Augmented Generation 

**Authors**: Renugadevi N, Vignesh Kumar Kembu, Antonino Nocera, Mitul Bhavesh Sheth, Vinod P  

**Link**: [PDF](https://arxiv.org/pdf/2612.15364)  

**Abstract**: Large Language Models (LLMs) Retrieval-Augmented Generation (RAG) grounds LLMs in domain-specific knowledge bases, but introduces severe security vulnerabilities along the document supply chain. Existing security studies often evaluate isolated attack techniques, rely on rigid binary metrics, or assume unrealistic privileges such as access to model weights or pipeline code. To address these limitations, we present DP-RAG (Dual-database Poisoned RAG), a reproducible framework that maintains parallel clean and poisoned vector stores to systematically isolate supply-chain poisoning under black-box constraints. DP-RAG unifies three distinct poisoning archetypes-keyword stuffing for retrieval anchoring, resource exhaustion for context window bloating, and Unicode manipulation for parsing evasion-delivered as publication-style adversarial documents. We measure attack progression across retrieval and generation using four complementary metrics: retrieval rank, semantic divergence, attack success rate, and pairwise head-to-head Elo ratings. Evaluated across 400 query executions on an academic corpus with a 9.6% poison ratio, DP-RAG achieves a 91.5% mean Attack Success Rate(ASR), 100% top-k retrieval penetration, an average poison retrieval rank of 1.4, and a +202 Elo rating displacement toward compromised outputs. Cross-family validation yields a 90% success rate, confirming that document supply-chain poisoning represents a systematic, model-agnostic vulnerability across modern RAG deployments. 

---
# Quantum Reservoir Computing as a Denoiser for Diffusion-Based Quantum-State Reconstruction and Image Generation 

**Authors**: Giovanni S. Franco, Felipe Mahlow, Rafael Simões do Carmo, Pedro M. Prado, Renato Dias de Souza, Felipe Fernandes Fanchini  

**Link**: [PDF](https://arxiv.org/pdf/2612.15362)  

**Abstract**: Diffusion models have emerged as an alternative for generating quantum-state ensembles and synthetic images. They rely on progressively corrupting the data and training a neural-network denoiser to guide the reverse process. We propose a denoiser based on quantum reservoir computing, in which a fixed reservoir extracts features from the noisy input and the diffusion time step, and a trained classical ridge readout estimates the clean representation. To assess this approach, we consider annealing-based reservoirs, using simulated quantum annealing and a D-Wave quantum processor, and simulated digital reservoirs. The benchmarks cover direct reconstruction of pure and thermal mixed quantum states from corrupted Pauli representations and iterative latent-space generation of Fashion-MNIST and BloodMNIST images. The results demonstrate the feasibility of quantum reservoir computing as a denoiser for quantum-state reconstruction and image generation, with training confined to a classical linear readout. A simulated digital reservoir with multi-basis encoding and a full Pauli readout improves on the classical ridge baseline in every benchmark. Experiments on a D-Wave processor further show that both tasks can be performed on current quantum annealing hardware, with hardware-derived features improving the mean reconstruction fidelity over the classical baseline for most quantum-state families. 

---
# Robot Daily Exam: Benchmarking Self-Improving Robot-Use Agents in Daily Work 

**Authors**: Jiaji Deng, Hao Chen, Yue Wu, Zhaoyang Liu, Bolin Ding  

**Link**: [PDF](https://arxiv.org/pdf/2612.15352)  

**Abstract**: Large language models (LLMs) are increasingly deployed as robot-use agents that directly control physical robots. However, most existing embodied benchmarks evaluate only isolated tasks, neglecting continual human interaction, persistent physical state, and cross-day self-improvement.
To address this gap, we introduce Robot Daily Exam (RDE), a benchmark in which an agent works 10 consecutive workdays in each of six realistic workplaces: Home, Office, Hospital, Library, Restaurant, and Supermarket. Each workplace includes a stateful user simulator that models daily routines and human-robot collaboration. Agents must operate continuously across workdays and distill interactive feedback into reusable workspace notes and control code, which tests their ability to self-improve in physical environments.
We evaluate frontier multimodal large language models (MLLMs) using the same Codex harness. Our main findings are threefold: (1) In the low-level motor-only (motors) mode, GPT-6.2 Astra (31.7%) and GPT-6.2 Sol (31.5%) substantially outperform all other models (0.3%-6.6%), and the top five models all achieve positive cross-day gains (+1.9%-6.1%). (2) Cross-day memory yields consistent improvements across model tiers (+13.2%); keeping workplace constraints as hidden context lowers Day 1 scores relative to upfront disclosure, but interactive feedback drives richer workspace accumulation, and hidden context overtakes disclosed context on Days 6-10. (3) Using the user simulator as a verifier closely tracks physical verification in overall model rankings, yet systematically overestimates subtask completion, underscoring the need to decouple dialogue feedback from physical verification. 

---
# C-Vis: Targeted Self-Evolution of Vision-Language Models via Autonomous Curriculum Synthesis 

**Authors**: Shenglang Zhang, Xiang Ding, Zhongjian Qiao, Yaoyu Chang, Junxi Huang, Linghua Zhang, Lingfeng Li, Yan Huang, Shuang Qiu  

**Link**: [PDF](https://arxiv.org/pdf/2612.15338)  

**Abstract**: Self-evolution has become an effective post-training scheme for vision-language models (VLMs) due to its requirement of minimal external supervision. Current self-evolving frameworks typically rely on Proposer-Solver self-play to escalate task difficulty, yet may not reliably identify the specific topical knowledge gaps where the solver struggles, leading to training bottlenecks. To this end, we propose C-Vis, a framework that steers VLM self-evolution via autonomous curriculum synthesis. First, a curriculum scheduler evaluates the current solver on a separate probe set. It then allocates the data generation budget across topics and difficulty levels, prioritizing weaker tasks while adjusting the difficulty distribution based on performance dynamics. Second, to scalably generate data matching the curriculum without external labels or models, a data synthesis pipeline comprising a proposer and a coder, both built on the same backbone VLM as the solver, jointly produces targeted image-QA pairs. The proposer outlines an image and a matching question, while the coder renders the visual content via executable plotting code. Experiments across seven multimodal reasoning benchmarks show that C-Vis consistently outperforms strong self-evolution baselines, and achieves performance comparable to supervised reinforcement learning methods while incurring lower training costs. 

---
# Minute-Scale Forecasting of AI Data-Center Power and Cooling Load Using GPU-Level Telemetry 

**Authors**: Kristian Dalland, Hannan Chen, Kyongmin Yeo, Jiri Navratil, Souma Chowdhury, Jie Zhang, Ehsan Esfahani  

**Link**: [PDF](https://arxiv.org/pdf/2612.15332)  

**Abstract**: Accurate minute-scale forecasting of AI data-center power demand is important for cooling-system operation and grid coordination. Using GPU-level telemetry from the MIT Supercloud dataset, we show that 88% of the squared five-minute changes in aggregate GPU power arise from fluctuations within running jobs, motivating a bottom-up forecasting approach. We propose a bottom-up predictor-corrector (BUPC) framework that combines a quantile PatchTST with an adaptive cross channel corrector to forecast individual GPU power trajectories and aggregate demand. Using 30 days of telemetry and six held out test days, BUPC achieves mean absolute errors of 1.3% and 2.1% of average GPU load at 5- and 30-minute horizons, respectively. Compared with a Long Short-Term Memory (LSTM) baseline, BUPC reduces mean absolute scaled error (MASE) by 9.5% and 3.9% at these horizons and improves upon a zero-shot foundation model by 5.5% at 30 minutes. The forecasts are also evaluated using a simulated cooling plant, where improvements in GPU-load forecasting do not consistently translate into better cooling-power predictions. Adaptive conformal prediction intervals achieve approximately 90% aggregate coverage, although reliability deteriorates during synchronized GPU-power drops. These results demonstrate the potential and limitations of GPU level probabilistic forecasting for data-center power management. 

---
# Would Firms Adopt LLM Pricing Agents? Algorithm-Choice Equilibria, Punishment Tests and Finite-Horizon Play 

**Authors**: Martin Bichler, Philip Hierhager, Kassian Köck, Fabian Pieroth  

**Link**: [PDF](https://arxiv.org/pdf/2612.15329)  

**Abstract**: Large language model (LLM) agents are entering algorithmic pricing. We study specific LLM deployments, each defined by a model, an objective prompt and a market-history format, in repeated Bertrand duopolies with homogeneous goods, and ask three game-theoretic questions. First, would firms choose them? We estimate a game in which firms choose among twelve pricing algorithms, four deployments and eight tuned standard methods, and compute all its Nash equilibria. Replacing a standard method by Gemini reading period-by-period histories (GR) raises profit significantly only if the replaced method is a rule-based repricer. Yet GR is a best reply to itself, and mutual adoption is the unique equilibrium of the estimated game. Making GR available raises the equilibrium price elevation, the realized share of the monopoly markup, from 0.35-0.39 to 0.88; under resampling, GR is played in some equilibrium in every replicate, while uniqueness holds in 43%. Second, do the agents punish deviations? Forced price cuts from identical logged states reveal a one-period matching response that deters a cut only for discount factors of at least 0.9; agents reading summaries of the same data do not respond. Third, do they unravel? Given full market rules and an announced end, agents first undercut the monopoly price one or two periods before the end in 78 of 80 runs, at every tested horizon from 2 to 300, although backward induction prescribes marginal-cost pricing. Told that the rival is the same model, they hold the monopoly price through the last period in 57 of 60 runs; we show that, against a rival expected at the monopoly price, this is a best reply only under beliefs in which the rival's price depends on one's own, such as near-certain mirroring. 

---
# AI as an epistemic enhancer and its role in scientific understanding 

**Authors**: Iulia Georgescu  

**Link**: [PDF](https://arxiv.org/pdf/2612.15328)  

**Abstract**: This short essay overviews the history of using AI in physical sciences pre-deep learning and compares AI tools to other epistemic enhancers. It then discusses the difference between scientific discovery and understanding and the participation of human scientists. 

---
# Anomalous API Request Detection using LLM-Assisted Factorized Naive Bayes 

**Authors**: Amir Mukeri, Ramesh Dhanalakota, Himanshu Gupta, Rakesh Mishra  

**Link**: [PDF](https://arxiv.org/pdf/2612.15320)  

**Abstract**: Detecting malicious API requests is difficult because legitimate changes, such as newly deployed endpoints, can be as rare as previously unseen attacks. A detector based on rarity alone therefore produces excessive false positives or misses novel threats. We present an unsupervised detection framework for general API request logs that combines Factorized Naive Bayes with lexical n-gram analysis and LLM-assisted triage. The framework normalizes each URI into a stable pattern signature and represents each request with more than 60 behavioral, structural, and contextual features. It converts the resulting joint probability into a surprise score, applies power-law damping, and weights the score by the amount of historical support for the pattern. This reliability weighting acts as Bayesian shrinkage: estimates from sparse patterns are treated cautiously, while well-supported patterns retain their full statistical strength. Reliability-tiered thresholds and a gated OR rule combine the probabilistic score with an independent lexical rarity signal. A multi-stage pipeline then removes scanner and benign noise, deduplicates related anomalies, and uses an LLM to perform automated L1 SOC triage. We evaluated the framework on billions of HTTP requests collected over 10 days. The statistical stage flagged 0.00003% of requests, and the complete pipeline reduced the output to 2-5 prioritized threats per day. On a held-out set of 71 novel suspicious patterns, tiered thresholding achieved 100% recall with a 0.006% absolute increase in the false-positive rate. Live validation shows that the stages serve complementary roles: the statistical model provides broad recall, while LLM-assisted triage assesses impact and prioritizes analyst response. 

---
# Predictive Initialization of Finite-State Controllers for POMDPs 

**Authors**: Oliver Baumgartner, Niklas Schmid, Liam Cregg, Kevin Wallington, John Lygeros  

**Link**: [PDF](https://arxiv.org/pdf/2612.15300)  

**Abstract**: In partially observable Markov decision processes (POMDPs), optimal planning requires information from past observations and actions. To avoid the prohibitive cost of planning over all possible histories, finite-state controllers compress the history into a small number of memory states, with the memory-update and action policies optimized jointly. However, optimizing these policies through policy iteration can converge to poor local optima, making performance sensitive to initialization. We address this problem through predictive initialization: we train a small memory that, together with the current observation and action, predicts the next observation and reward. The learned memory provides a compact history representation to initialize the controller before optimizing it for return. We fit the memory to simulated trajectories and refine the resulting controller through policy iteration on the known POMDP, repeating the procedure with data from improved controllers. In long-horizon robot navigation, our method achieves higher returns than the belief-based solver FiVI with over 10x lower planning cost and a stored policy about 5,000x smaller. Out of 22 standard POMDP problems, it matches or exceeds FiVI on 17, improving returns by up to 21%, while losing at most 6.3% on the remaining five. 

---
# AI agents write the fastest GPU molecular dynamics engine 

**Authors**: Gianni De Fabritiis, Stefan Doerr  

**Link**: [PDF](https://arxiv.org/pdf/2612.15283)  

**Abstract**: AI coding agents can write a molecular dynamics (MD) engine that is faster than the fastest GPU code that we know of when their only constraint is to respect the physics: starting from the source of the 2009 ACEMD code, groups of up to 20 agents working in parallel wrote a GPU engine, acemd-engine, in about 49 hours of elapsed time, free to change any algorithm. A verifier that they could not modify accepted a version only if its energies and forces were at least as accurate as those of OpenMM with default settings, and if its dynamics held the temperature and conserved energy within fixed limits; twice the agents produced faster engines that passed only because the tests were too weak, and each time the remedy was a further physics test. On the tested solvated proteins at constant volume, acemd is 3.8 to 4.4 times faster than OpenMM on the same GPU and 1.22 to 1.32 times faster than OpenMM accelerated by NVIDIA's cuPotential library, within the force error of OpenMM's default particle-mesh Ewald, and relative binding free energies computed on it with the ACEMD~5 package agree with experiment as well as those of AToM-OpenMM on the CDK2 and p38 benchmarks, with an edge running 6.5 to 6.8 times faster. acemd-engine is open source under the MIT license, and anyone can direct their own agents at the GitHub repository to make it faster while still respecting the physics; the time of hand-written computational chemistry codes may be over. 

---
# Graph-Coupled Cyber-Operations Planning: A Colored Petri-Net Planner over a Property-Graph Operational Memory 

**Authors**: Kristina Bodeman, Mattias Gaalnander, Dalton Duvio, Marko Orescanin  

**Link**: [PDF](https://arxiv.org/pdf/2612.15265)  

**Abstract**: Planning red-team operations requires choosing actions from incomplete and changing observations. We present SPELL, an agentic software system for supporting authorized cyber assessments, and study its planning and operational-memory subsystem. A Colored Petri Net plan-space graph declares capability requirements and possible outcomes; a schema-driven property graph records target knowledge. Typed capability tokens connect them. Deterministic routines check bindings, search category-level dependencies and process observations, while large language models (LLMs) support extraction, candidate selection and runtime decisions. We formalize witness preservation and a category-reachability bound under explicit assumptions. Separate component studies examine catalog regression, extraction, coordination and planning. Historical LLM planning agreement ranges from 32% to 68% against an enumerator-derived reference; it does not measure independently validated correctness. A separate 24-case finite diagnostic checks concrete task refinements and finds infeasible proposals from both the unchanged enumerator and GPT-4o. A recorded engagement illustrates the subsystem under a supplied workflow. The contribution is an inspectable interface between observations and planning. Production contract validation, preservation of bindings through execution and integrated temporal revalidation remain outstanding. 

---
# A Benchmark for Zero-Shot Temporal Action Detection with Multimodal Large Language Models 

**Authors**: Bingxi Liu, Hao Chen, Xuanyi Li, Junning Qiu, An Li, Ziyin Yue, Bowen Gong, Chenxu Wang, Qianer Li, Huaqi Tao, Shuixin Luo, Yang Wang, Yiqun Wang, Hong Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.15254)  

**Abstract**: Annotating untrimmed video for embodied learning demands both accurate temporal localization and faithful semantic description of fine-grained interactions. Although general-purpose multimodal large language models (MLLMs) can readily summarize video content, their ability to produce precise, event-level annotations directly remains underexplored. We benchmark six general-purpose MLLMs across six datasets spanning conventional action detection, egocentric interactions, and robotic manipulation under explicit zero-shot constraints, without target-task training or labeled demonstrations. A unified prompting interface elicits temporal boundaries and semantic attributes, while evaluation preserves each dataset's native schema and metrics. To extend this evaluation to embodied manipulation, we introduce Ego-Engine, a dataset of 402 videos and 5,188 annotated events covering everyday human activity and factory robot execution. Both subsets provide event boundaries and descriptions, while the human subset additionally supports hand-action-object evaluation, with 200 human videos reserved for a competition with non-public ground truth. Controlled studies with Qwen isolate the effects of visual sampling, spatial resolution, temporal context, reasoning effort, and timestamp placement. Complementary diagnostics show that strong temporal overlap can conceal imprecise boundaries, semantic errors persist among temporally matched events, and model rankings shift across tasks and localization tolerances. Together, our benchmark, dataset, and diagnostic analyses pinpoint where current MLLMs fall short of reliable temporal annotation and clarify how inference choices govern annotation quality. 

---
# Diffo: Differential Auditing of Formalizations of Code 

**Authors**: Yifeng He, Yinzhe Zhao, Hao Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.15219)  

**Abstract**: Developers and coding agents increasingly label existing software "verified in Lean" after writing a formal verification model in a proof assistant and proving theorems about the model. Yet "verified in Lean" does not mean the program is correct: Lean checks only the model, and without evidence that theorems transfer, valid proofs routinely coexist with bugs in both the model and the original program. We formulate this transfer problem: a theorem about a model transfers to the original at an input if its statement holds of the original's outcome there. We give three conditions under which proved theorems rule out a discrepancy between the model and the original, derive five exhaustive, minimal reasons why proved theorems and a discrepancy can coexist (mechanized in Lean), and characterize what proofs, translators, and tests establish. We survey 279 public Lean repositories that formalize software and find that only 20 (7.2%) run the original and an executable model on shared inputs. Existing checks fail outside the inputs or definitions their authors chose. We present Diffo, which audits a finished formalization of an original in any language by pairing every executable Lean definition (including every copy) with its counterpart, validating test harnesses against silent agreement, running property-based differential testing, and classifying discrepancies against proved theorems. Across 34 public Lean models, Diffo finds 148 distinct errors in 19 repositories (138 in models and 10 across six originals, spanning all five reasons). We reported 144 of them, and maintainers have fixed 37 and confirmed six more so far. 

---
# OTKnow: Measuring Closed-Book Factual Knowledge of Operational Technology Devices in LLMs 

**Authors**: Gary Hahn, Samuel Hildebrand, Patience Yockey, Ethan Holland, Aaron Werth, Raymond Borges Hink, Sean Oesch  

**Link**: [PDF](https://arxiv.org/pdf/2612.15217)  

**Abstract**: Before LLM-based agents can safely operate and configure operational technology (OT) devices, we need to measure their baseline knowledge about those devices from their training data alone. Existing benchmarks use closely related methodology or apply to a similar domain, but none of those reviewed combine closed-book recall of actionable OT device facts (settings, commands, point maps) with an oracle-RAG control condition. This study presents the OTKnow benchmark, consisting of 486 questions sourced from vendor and regulatory documentation across protective relays/meters, programmable logic controllers (PLCs), nuclear safety instrumentation and control, and drones. We ran the evaluation across eleven models, grouped into three tiers (small open-weight, mid, frontier), and under closed-book and oracle-RAG (the correct supporting passage supplied directly with each question) conditions. Closed-book accuracy for the best-performing models reaches 44-57% for all domains except PLC, which reaches 85%. The oracle-RAG condition improves accuracy, reaching 86-97% for every model overall. This shows that even small open-weight models can be competitive with frontier models when given the correct context. Because many OT environments are air-gapped and involve sensitive data, this finding supports small open-weight models that can be run locally as a practical option for OT agent deployments. However, the oracle-RAG results do not measure the accuracy of a particular retrieval implementation. 

---
# Bernhard Riemann, the Imprecise Probabilist 

**Authors**: Michele Caprio  

**Link**: [PDF](https://arxiv.org/pdf/2612.15215)  

**Abstract**: In the spirit of Broughan's work, we establish a new equivalent formulation of the Riemann Hypothesis within the theory of imprecise probabilities. We construct a statistical experiment in which the aim is to estimate the probability of success under a different input distribution from the one used to collect the observations, given a convex set of plausible population distributions, called a credal set. We know neither which of these distributions describes the population, nor the response function governing the probability of success; nevertheless, a single procedure can estimate this probability with arbitrarily small expected absolute error, for each distribution in the credal set. For any prescribed accuracy, a common sample size suffices for all admissible response functions, although it may vary across the credal set. This guarantee can be extended uniformly across the entire credal set if and only if the Riemann Hypothesis holds. For more general families of population distributions, we characterise when such uniform guarantees are possible and determine exactly how much estimation error, if any, remains unavoidable even with arbitrarily many observations. The equivalence and its principal supporting results are formally verified in Lean, without additional mathematical axioms. 

---
# GeoAuto: Output-Level Geometry Supervision for Driving VLAs 

**Authors**: Feng Qiao, Wei Liu, Mingdian Liu, Chongruo Wu, Chenxi Lin, Qirui Wu, Jinyun Zhou, Yikai Wang, Yifeng Xiong, Nathan Jacobs, Jian Huang, Xianming Liu, Hang Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.15210)  

**Abstract**: Vision-Language-Action (VLA) models bring the world knowledge of vision-language models (VLMs) to end-to-end autonomous driving, but they are pre-trained on 2D image-text alignment and encode little metric 3D structure. Existing methods provide geometry to the VLM either at the input level, as LiDAR or estimated depth, or at the feature level, as the features of a frozen 3D foundation model. However, they share two drawbacks: the VLM receives geometry instead of learning it, and the external geometry source remains in the inference loop. GeoAuto instead supervises geometry at the output level: the VLM predicts a metric point map from its own visual tokens, and an occupancy expert predicts class-agnostic occupancy and its scene flow. The targets are built offline from LiDAR and 3D boxes, and all geometry heads are removed after training, so GeoAuto remains a camera-only VLA with the inputs and latency of its base model. In our ablation studies, output-level supervision improves planning at no inference cost, whereas input- and feature-level injection fail to improve planning despite adding 37-62% latency and nearly doubling memory usage. Moreover, output-level supervision is effective only when the target is class-agnostic and its gradients reach a fully trained vision encoder. GeoAuto achieves the best planning results among compared methods on nuScenes without ego status, the highest driving score on Bench2Drive, and the highest PDMS on NAVSIM. 

---
# Genius-Holo: Unified Robot Learning with Semantic World Prediction 

**Authors**: Jianyu Wang, Qian Ye, Xinlin Wang, Siran Xianyu, Zhen Wang, Lu Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.15208)  

**Abstract**: World-action models (WAMs) enhance dynamics modeling in robotic policies by predicting physical world changes. However, their visual prediction representations struggle to balance physical fidelity with action relevance. Moreover, existing WAMs encode task semantics and given actions through separate conditioning pathways. Their understanding module remains isolated from prediction and control objectives, which decouples task semantics from action-induced state changes. We propose Genius-Holo, a Mixture-of-Transformers (MoT) model that jointly learns vision-language understanding, world prediction, and action generation. First, we introduce the Temporally Consistent Representation Autoencoder (T-RAE), which combines pretrained visual semantic features with temporally consistent reconstruction to construct a semantically rich, decodable video latent space. This space maintains video generation fidelity while providing more effective visual prediction supervision for action learning. Second, Genius-Holo encodes all task conditions in a single understanding tower, jointly optimized for vision-language understanding, world prediction, and action generation. This representation integrates task semantics with action-induced state changes and conditions a separately parameterized generation tower. Following joint pretraining on multiple data sources and post-training on target tasks, the model supports independent or joint generation of actions and future videos. Genius-Holo achieves state-of-the-art performance on the LIBERO and RoboTwin 2.0 simulation benchmarks and four real-world robotic manipulation tasks. 

---
# SAGE-Net: Surrounding context Aware Gender and Age Estimation Network for Mobile Devices 

**Authors**: Shwetank Choudhary, Dhruvil Megha, Dhairya Modi, Abhay Shukralia, Himanshu Arora  

**Link**: [PDF](https://arxiv.org/pdf/2612.15203)  

**Abstract**: Estimating age and gender from face images in real-world conditions is inherently difficult, as performance is often affected by variations in lighting, facial orientation, and background clutter. While transformers excel at these tasks, their computational cost and size hinder edge deployment. We propose SAGE-Net, a lightweight network for joint age and gender estimation. The framework employs a MobileViT backbone with task-specific spatial attention to extract discriminative features for age and gender, which are subsequently fused through a cross-attention mechanism to enable selective information sharing while preserving task-specific feature separability. We also explore the role of surrounding context and show that contextual cues significantly improve both tasks. To address the noise introduced by additional context, we propose a blur-based training strategy that jointly leverages raw and blurred samples, leading to more robust feature learning. For age estimation, we further propose Normalized Ordinal Log Loss which ensures meaningful penalties for both nearby and distant errors. We conduct extensive ablation studies to analyze the impact of context scales and training strategies. Experimental results demonstrate that SAGE-Net achieves state-of-the-art gender classification on Adience and FairFace, with significant age estimation improvements on Adience and UTKFace, despite using 90\% fewer parameters. 

---
# LORE: Learning to Omit Redundant Experts 

**Authors**: Haoyue Tan, Shengnan Wang, Youhui Bai, Ping Gong, Xiaoyang Li, Zewen Jin, Zhengyin Du, Cheng Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.15200)  

**Abstract**: Expert pruning reduces the memory footprint of Mixture-of-Experts (MoE) models, but directly removing experts can degrade performance when the remaining experts are unprepared to take over. Rather than merely identifying dispensable experts, we aim to make experts dispensable through adaptation before pruning. To this end, we introduce LORE (Learning to Omit Redundant Experts), a framework that trains the model to rely on fewer experts by accounting for both expert irreplaceability and popularity, two key factors governing expert retention. Specifically, during supervised fine-tuning, LORE assigns differentiated routing costs across experts and adaptively updates them from observed activation frequencies, giving lower costs to more popular experts, while introducing the expected routing cost as an auxiliary training loss. Joint optimization with the task loss drives replaceable experts to transfer their tokens to popular peers that adapt to take over, while preserving irreplaceable functionality, allowing low-usage experts to be pruned afterward. We evaluate LORE on OLMoE-7B and Qwen3-30B across seven benchmarks spanning four domains, with separate fine-tuning for each domain. LORE achieves the highest average benchmark score among the compared methods at both 25% and 50% expert pruning ratios. Notably, at 50% pruning, LORE outperforms the strongest competing baseline in average score by 3.7 percentage points on OLMoE-7B and 1.4 percentage points on Qwen3-30B, while retaining over 96% of the unpruned baseline's average performance on Qwen3-30B. These results support adaptation before pruning as an effective approach to MoE compression. 

---
# LLM-Powered Intrusion Detection Systems for Unmanned Aerial Vehicles 

**Authors**: Cong Chi Nguyen, Tuan-Cuong Vuong, Mai Xuan Trang, Huan Vu, Vu-Duc Ngo, Thien Van Luong  

**Link**: [PDF](https://arxiv.org/pdf/2612.15196)  

**Abstract**: In recent years, many machine learning and deep learning based intrusion detection systems (IDS) for Unmanned Aerial Vehicle (UAV) networks have been proposed. However, most of these models require large labeled datasets to achieve high performance and struggle to adapt to unseen threats. To address these challenges, our research introduces a novel approach by an instruction-tuned large language model (LLM) for UAV intrusion detection. To the best of our knowledge, this represents the first application of parameter-efficient instruction-tuning for multi-class attack classification on the real-world UAV-ID dataset. To achieve this, we serialize tabular network traffic data, which includes denial-of-service, Replay, Evil Twin, and false data injection threats into descriptive text prompts. These prompts are used to instruction-tune LLM, creating a novel LLM-IDS framework. The resulting LLM-IDS system shows strong data efficiency, achieving an 84.54% F1-score when fine-tuned on a limited training subset of 5,000 labeled samples drawn from the UAV-ID dataset. This performance significantly outperforms state-of-the-art (SOTA) machine learning-based baselines even when these baselines use twice the data. As such, our LLM-IDS establishes a new SOTA benchmark, highlighting the instruction-tuning paradigm for creating data-efficient IDS. 

---
# CoSTA: Conversation State-Aware Routing for Multi-Turn Assistants 

**Authors**: Bhavyaa Goyal, Kartik Basavaraj Angadi, Wiktor Sobanski, Sourav Verma, Hooman Sedghamiz, Knarig Arabshian, Sadegh Mohammadi  

**Link**: [PDF](https://arxiv.org/pdf/2612.15189)  

**Abstract**: Language-model routing must match model capabilities to task demands that may be unclear from the latest user message in multi-turn conversations. We introduce CoSTA (Conversation State-aware Tier Assignment), which uses a fine-tuned open-weight router to select one of four ordered model tiers before the assistant generates its response. Inputs include the current user message, summaries of earlier turns and tool activity, previously used tool names, and conversation turn count. We label 8,047 enterprise-assistant turns using five language-model judge majority vote and fine-tune 15 open-weight models with Low-Rank Adaptation (LoRA) separately on the latest message alone and on conversation context. In single-run comparisons, conversation context yields higher tier-label accuracy than latest-message-only input for 13 of 15 models. For broader evaluation, we develop a 6,000-example synthetic benchmark generated by an LLM using real enterprise examples to reflect task patterns and complexity, labeled by five-judge majority vote and open-sourced together with three models fine-tuned on it. To assess routing errors and cost jointly, we introduce the bounded, price-scale-invariant Cost-Adjusted Routing Score (CARS). In offline replay against two deployed routers, CoSTA using raw previous-turn input exceeds the untuned production router's tier-label accuracy by 16.7 percentage points, with higher CARS and lower estimated cost. 

---
# SHARP: Sparse Hardware for Accurate Recurrent Processing 

**Authors**: Riccardo Revalor, Adam H. Ross, Jalees Rehman, Debjit Pal  

**Link**: [PDF](https://arxiv.org/pdf/2612.15178)  

**Abstract**: Spiking neural networks (SNNs) promise energy-efficient inference, since silent neurons trigger no synaptic computation. On Graph- ics Processing Units (GPUs), however, every neuron in an SNN is updated at every step. Most SNNs use point neurons, which sum all inputs into one membrane potential. Dendritic neurons split their inputs among branches with their own time constants. They improve accuracy on temporal tasks but add state to every neu- ron, and, to our knowledge, no FPGA accelerator supports them in recurrent SNNs. We present Sharp, an event-driven FPGA ac- celerator for recurrent SNNs with dendritic neurons. In Sharp, a spike costs one multiply-accumulate per neuron for any number of branches. Its formally verified primitives make it bit-exact with an FP32 reference. On an AMD Alveo U55C, it has up to 19x higher throughput and 45x less energy than a compiled GPU at batch 1, and up to 1.9x and 4.3x at batch 64. Dendrites add 15.1 accuracy points on average, which wider point models do not reach. 

---
# FAIRER: False-Negative Mining with Representation-based Classifiers and Raw-signal Priors for Multi-sensor Time Series Contrastive Learning 

**Authors**: Mengyu Huang, Selpi  

**Link**: [PDF](https://arxiv.org/pdf/2612.15171)  

**Abstract**: Due to high annotation costs, contrastive learning is widely used to learn representations from unlabelled multi-sensor time series data. However, temporal, intra-sensor, and inter-sensor contrastive methods often overlook the false-negative problem where the assigned "negatives" actually share similar semantic patterns with "anchors". Existing methods either rely on evolving representation similarities or on property-specific raw-signal priors, limiting reliable false-negative selection. Therefore, we propose a false-negative mining method using representation-based classifiers and raw-signal priors (FAIRER). FAIRER uses representation-based binary classifiers for each contrastive objective to identify potential false negatives, avoiding fixed similarity thresholds. A computationally lightweight raw-signal prior is also introduced to provide representation-independent evidence. By requiring agreement between the classifier and signal-level prior decisions, FAIRER enables lower-risk false-negative attraction. Experiments on public multi-sensor time series datasets show that FAIRER outperforms state-of-the-art false-negative handling approaches. Codes are available in this http URL. 

---
# Static Benchmarks Are Not Enough: The Need for Dynamic, Adversarial Evaluation of PHI-Handling Medical Agents 

**Authors**: Harini Dandu, Varun Vankineni  

**Link**: [PDF](https://arxiv.org/pdf/2612.15167)  

**Abstract**: Security evaluation for medical generative AI still relies on static benchmarks utilizing fixed targets, fixed environments, and aggregate scores. These tests support regression and comparison, but provide weak evidence about deployed, tool-using medical agents that process protected health information (PHI), ingest attacker-influenced content, and apply role- and context-dependent access policies. These systems are exposed to attacks through retrieval, identity ambiguity, workflow misuse, authorization bypass, indirect prompt injection, and multi-turn elicitation. Increasingly adaptive attackers target specific deployments and evolve based on the systems responses. Our position is that static benchmarks are necessary but structurally insufficient evidence of security posture for PHI-handling medical agents, and that these agents require dynamic evaluation, which tests them with adaptive attackers on the actual deployment and is refreshed as the system changes. Static benchmarks with fixed attackers miss adaptive attacks, those with generic targets miss deployment-specific attack pathways, and their scores decay through contamination. Regulations such as HIPAA, GDPR, and the EU AI Act, along with FDA lifecycle oversight, do not prescribe a test method, but do require continuing evidence that safeguards remain effective. Further, we propose an evaluation ladder that keeps static benchmarks as the baseline and applies dynamic evaluation to higher-risk PHI deployments, with the dual objective of low unauthorized disclosure and high authorized task completion. 

---
# MIRA: Multimodal Interleaved Reasoning with Adaptive Visual Tokens 

**Authors**: Kuei-Chun Wang, Hung-Kai Chung, Chang-Hsun Wu, Yu-Yang Sheng, Chi-Pin Huang, Yu-Chiang Frank Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.15131)  

**Abstract**: Vision-Language Models (VLMs) have demonstrated remarkable semantic understanding. Yet, their reliance on discrete linguistic tokens fundamentally bottlenecks performance on vision-centric tasks that demand fine-grained perceptual understanding, such as spatial localization, depth estimation, and detailed visual recognition. Recent advances in latent reasoning attempt to mitigate this by operating in continuous spaces. However, current latent methods either lack meaningful visual representations or adopt fixed reasoning templates that generate a predetermined set of visual tokens regardless of the input task. To overcome these limitations, we propose MIRA (Multimodal Interleaved Reasoning with Adaptive Visual Tokens), a novel framework that augments the conventional text vocabulary with continuous visual latent tokens distilled from vision foundation models. Our generated sequences seamlessly alternate between text and visual tokens, forming an interpretable interleaved reasoning chain. We further introduce Interleaved Reasoning Policy Optimization (IRPO), which incentivizes the model to actively select task-relevant visual tokens while preserving perceptual fidelity. Extensive evaluations demonstrate that MIRA significantly improves spatial and functional reasoning capabilities across diverse vision-centric benchmarks. 

---
# What You Type Is What Leaks: Privacy in Federated Training of GUI Agents 

**Authors**: Qijia Chen, Tianjian Hao, Yuanbing Ouyang, Pritom Kumar Das, Pan Hui, Giulio Jacucci  

**Link**: [PDF](https://arxiv.org/pdf/2612.15112)  

**Abstract**: Federated learning is proposed for training GUI agents because users' screens and keystrokes stay on their devices; we ask what the shared model and the server can still read. Across a three-platform federated split with 9 to 99 clients, two vision-language backbones and the logs of 83 real users, we find that GUI agents memorise what users type, not what they see. A typed secret ranks first among 101 candidates in its owner's model in 54 of 54 cases, while the same secret copied from the task, shown on the screen or left in the action history is indistinguishable from one never trained on. One property of gradient training explains this: the push a token receives vanishes as the model comes to predict it, so only output the agent cannot predict from its input is memorised. Federated averaging dilutes this memory for users of the global model, but not for the server, which sees each client's update and, from single-row gradients or a replay of the round, can read inputs as well. Because the tokens at risk are those a public model finds unlikely, a client can find them before training. On the three-platform split, leaving them out of the loss removed all 17 secrets planted ten times from the global model's top five (11-13 undefended) at no step-success cost beyond retraining noise, whereas dropping all typed text costs 15 points on typing steps and record-level DP-SGD at $\varepsilon = 8$ costs 13 points on one client. 

---
# An Axiomatic Characterization of Risk in Markov Decision Processes 

**Authors**: Tabea Frisch, Nils Jansen, Krishnendu Chatterjee, Maximilian Weininger  

**Link**: [PDF](https://arxiv.org/pdf/2612.15085)  

**Abstract**: In Markov decision processes (MDPs), the standard goal is to determine a policy that minimizes the expected cost or maximizes the expected reward. Policies based on optimizing expectation are not risk-averse, calling for the use of risk measures. However, it is unclear which of the many available risk measures are suitable for MDPs, as they originate in financial risk management, behavioural economics, or decision theory. Hence, there is a need for a systematic, precise, and concise logical characterization of risk measures for MDPs. The choice of risk measure is usually justified by referring to axioms -- mathematical properties a risk measure should satisfy -- from its original field. Thus, we evaluate 21 axioms regarding their applicability to MDPs, show that 5 popular axioms from finance do not meaningfully transfer to sequential decision making, and classify each axiom as convincing, optional, or unsuitable. Further, we determine for 8 risk measures which of these 21 axioms they satisfy, compiling known results and providing rigorous proofs for combinations not covered by prior work. From this comprehensive axiomatic characterization, we derive actionable recommendations: Entropic risk is most suitable for MDPs, as it satisfies all convincing axioms. In contrast, the other risk measures should only be used when taking their axiomatic shortcomings into account, for example through multi-objective combinations. 

---
# When Do Activation Lookups Accelerate Verifiable Inference? 

**Authors**: Yuntian Chen, Tianpei Lu, Jingjuan Yu, Weiyuan Tong, Zhiying Shi  

**Link**: [PDF](https://arxiv.org/pdf/2612.15055)  

**Abstract**: An activation lookup can slow down a verifiable transformer when constructing its address or retrying an out-of-range request, outweighing the saved arithmetic. We fuse projection rescaling with address generation, pair exact lookups with finite-sample document-level risk calibration, and isolate three costs in full proofs: address certification, document-level fallback and tensor padding. On in-domain vectors of 32,768 GPT-Neo activations, an exact GELU lookup that derives and certifies its address gives a 1.85x warm BitZ speedup. On Stories15M at 128 tokens, fusion preserves the unfused 15-bit SiLU logits and gives 1.12x first-request and 1.13x warm speedups over native Atlas on 24 articles. On GPT-Neo at 16 tokens, exact GELU lookups on an identical graph layout yield paired warm speedups of 1.231x with BitZ and 1.048x with Akita on four articles. On DistilGPT2, 1,664 calibration-covered channels together trigger retries on all 24 held-out articles. Document-level risk calibration selects 368 channels that hit on all 24 fresh articles, but both matched timing intervals include parity. Holding GELU native and splitting padded projections instead yields 1.147x first and 1.150x warm speedups on eight DistilGPT2 articles at 128 tokens, preserving the complete integer output on all 24. Together, these results show that channel coverage, non-regression calibration, and physical tensor layout govern which operator-level savings survive in the complete prover. 

---
# GENIE: Letting Coding Agents Out of the Bottle for Hardware Design 

**Authors**: Maximilian Jakob Heer, Andrei Girjoaba, Yongjun He, Luhao Liu, Benjamin Ramhorst, Gustavo Alonso, Jonas Dann  

**Link**: [PDF](https://arxiv.org/pdf/2612.15051)  

**Abstract**: FPGAs are used in datacenters, scale-up machines, as Smart-NICs and accelerators, and to prototype hardware designs. Yet, in spite of their widespread use, programming them requires deep hardware expertise and remains a difficult task. While LLM-based coding agents are increasingly automating the development of system software, hardware presents a far larger design space governed by strict multi-objective constraints requiring throughput, timing closure, resource fit, and host compatibility simultaneously. We hypothesize that shells and agents are complementary: the shell confines the design space to a small set of predefined interfaces, and the agent builds the application logic against them. To test this idea, we present GENIE, an agentic system that raises the level of abstraction from standardized hardware interfaces to plain-English application intent, turning behavioral descriptions into deployable accelerators. Built on the open-source Coyote v2 shell, GENIE pairs interactive specification disambiguation with a sandboxed design loop that uses shell-accurate simulation and data-rich performance feedback to iterate toward designs that are correct, fast, and compatible out of the box with existing software stacks. We evaluate GENIE on four typical datacenter tasks with open- and closed-weight models, vendor-native and open-source agent harnesses, and both RTL and HLS as implementation languages. Across 75 design sessions with Claude models, 91% delivered an accelerator that works correctly on the FPGA and 72% came within 10% of the throughput target, for at most a few tens of dollars per session. GENIE thus makes hardware specialization a routine design decision rather than a multi-year engineering effort. 

---
# Pot of Gold: Efficient and Performant Evolutionary Policy Mixtures for Deep Reinforcement Learning 

**Authors**: Tyler Clark, Behrad Koohy, Mark Towers, Christine Evers, Jonathon Hare  

**Link**: [PDF](https://arxiv.org/pdf/2612.15047)  

**Abstract**: Multi-policy deep reinforcement learning has achieved the highest scores on the long-standing Atari-57 benchmark, yet these methods remain rarely adopted due to their distributed training infrastructure requirement and closed source code. We introduce Pot of Gold (PoG), a multi-policy algorithm that achieves a human-normalized interquartile mean (IQM) of 11.7 on the Atari-200M benchmark, compared to 9.5 for MEME and 8.9 for Dreamer-v3, while training in 11 hours on a single GPU with open-source code available. PoG combines two technical contributions: (i) an evolutionary meta-controller that selects which policy (or combination of policies) to use during data collection, and (ii) a novel reward rescaling method based on the second-order standard deviation of returns, which balances learning across policies with different scales. We further provide analysis of multi-policy RL, finding that both selecting the policy most suitable to the task and producing data with diverse policies are critical to improving performance. Our code is available at this https URL. 

---
# Latent Geometry Compression for Spatially Intelligent Multimodal LLMs 

**Authors**: Davide Caffagni, Adrian Bulat, Alberto Baldrati, Ioannis Maniadis Metaxas, Lorenzo Baraldi, Marcella Cornia, Georgios Tzimiropoulos  

**Link**: [PDF](https://arxiv.org/pdf/2612.15037)  

**Abstract**: Spatial intelligence remains a key weakness of Multimodal Large Language Models (MLLMs). Current solutions either couple the MLLM with a heavy 3D foundation model at inference, or supervise its visual tokens with frame-level geometric signals, such as camera poses or latent features. However, spatial questions typically require a holistic understanding of the scene that local supervision does not enforce. We introduce GeoZip, a framework that compresses the latent geometry of a 3D foundation model into a compact set of tokens that summarize the scene. These geometry tokens are read by a lightweight predictor trained to reconstruct cross-view features that a frozen 3D teacher extracts from all frames. Since both the teacher and the predictor are discarded after training, GeoZip needs neither 3D annotations nor a 3D encoder at inference. Applied to different MLLMs, GeoZip yields a family of state-of-the-art spatial understanding models: measured on the challenging VSI-Bench, GeoZip at the 2B parameter scale already outperforms all competing methods at comparable size and backbone, and surpasses or competes against models up to $4\times$ larger requiring heavy 3D encoders at inference time. 

---
# One Point of View: Evaluative Homogenization of Pictorial Space in Vision-Language Models 

**Authors**: Qianpu Chen, Derya Soydaner  

**Link**: [PDF](https://arxiv.org/pdf/2612.15029)  

**Abstract**: Cultural homogenization in AI concerns not only what models generate, but also the standards by which they evaluate cultural expressions. We present, to our knowledge, the first controlled study of this problem in pictorial space, where traditions have developed distinct conventions for representing depth. We introduce PictoSpace, the first dataset to label artworks by projection independently of cultural tradition (308 works), which allows matched pairs, rendering interventions and geometric controls to disentangle projection, rendering and cultural origin. Across nine open-weight and proprietary vision-language models (VLMs), Western works are judged more spatially accurate in 85% of responses even when both use linear perspective. The preference follows rendering rather than geometry: removing rendering reverses it for Japanese linear prints (89% -> 45%), and East Asian works painted in a European realist manner are preferred far more often than uki-e with the same projection. Two layers underlie this. At the perceptual layer, models recognize projection through stylistic cues; at the evaluative layer, they treat linear perspective as the standard of accuracy, even after rendering is removed and recognition no longer differs by tradition. Prompt-based interventions leave the preference intact. This reveals evaluative homogenization: plural pictorial traditions are judged against a single realist norm. 

---
# Multi-LoRA Training: Synchronization Is All Devices Don't Need 

**Authors**: Nemo Lv, Rio Yang, Nolan Ho, Steven Chiang, Kieran Liu, Atlas Zeng, Bosong Yang, Andrew Chen, Pony Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.15016)  

**Abstract**: Concurrent LoRA fine-tuning multiplexes independent tenant sessions over a shared model, yet existing multi-LoRA systems across GPUs stall on online workloads. Pipeline parallelism leaves bubbles from heavy vocabulary projection on the final stage and varying sequence lengths, while sharded data parallelism blocks fast GPUs at layer barriers. However, because the shared backbone stays frozen and tenant adapters are independent, each GPU can run batches without synchronizing with peers.
We present MintZero, an asynchronous multi-LoRA system that eliminates collective communication across GPUs. Each GPU reads base shards from peers without peer participation during compute and offloads compact adapter gradients to host shared memory after each microbatch. Any idle GPU can run any ready session's next microbatch while the host CPU runs optimizer updates asynchronously. While preserving step order per session, MintZero packs requests of varying lengths into multi-LoRA batches for bounded GPU queues and steals tail batches for idle GPUs. Across Qwen3.5-9B and Qwen3.8-27B, MintZero reaches 1.00x-1.06x FSDP2 throughput when running one session. In concurrent training, MintZero outperforms FSDP2 by up to 1.90x when requests have one sample per GPU and by up to 5.58x with fewer samples than GPUs. Across both regimes, it reaches 1.04x-1.45x the throughput of FSDP2 equipped with multi-LoRA batching and asynchronous host optimization. Removing the step barrier yields 1.08x-1.39x the concurrent throughput of ODC adapted to LoRA with overlapped host optimization. MintZero reaches 1.19x-1.29x the throughput of LoRAFusion (offline MILP) under online arrivals. Under bursty arrivals, it outperforms static GPU binding by 1.63x-1.67x and sustains 98.2% active GPU utilization. 

---
# AMODE: Action-Grounded Motion Decomposition for Efficient Visual World Models 

**Authors**: Le-Tuan Nguyen, Minh-Duong Nguyen, Dung D. Le  

**Link**: [PDF](https://arxiv.org/pdf/2612.15008)  

**Abstract**: Transformer-based visual world models often process observations holistically, leading to inefficient modeling of temporally redundant visual content. This wastes model capacity, slows imagined rollouts, and can bias models to static scene reconstruction. In results, different actions produce averaged futures, weakens causal reasoning and makes imagined rollouts unreliable for control. We introduce AMODE, an efficient extension for TSSM-based visual world model that anchors transitions on the previous latent state and predicts action-driven residual motion updates. This design preserves full state information through the content anchor while allowing TSSM to operate on sparse, low-entropy motion representations. These motion representations captures rich decision-relevant temporal information and allows aggressive compression with significantly smaller hidden size. As a consequence, the dynamics can be modeled in a lower-dimensional motion subspace, enabling more efficient sequence modeling without sacrificing predictive performance. We further study mechanisms for improving action sensitivity and rollout stability within this framework, including an action-grounded diversity regularization and lightweight action-conditioned temporal discriminators. Experiments on Atari100K and the DeepMind Visual Control Suite show that, under strict compute and memory budgets, applying AMODE to state-of-the-art TSSM-based world models achieves performance comparable to or better than their unconstrained default configurations. 

---
# Unsupervised Tissue Segmentation of Histopathological Whole Slide Images 

**Authors**: Daniel Menges, Etienne Gaucher, Lars Andreas Akslen, Hanne Sorger, Erik Smistad, Marit Valla  

**Link**: [PDF](https://arxiv.org/pdf/2612.14987)  

**Abstract**: Whole slide images (WSIs) provide highly detailed microscopic information but typically reach gigapixel resolution, requiring subdivision into smaller patches for downstream machine learning tasks. WSIs also contain extensive background regions and possibly artefacts arising from slide borders, dust, smearing, or sectioning and staining variability. Effective tissue segmentation is therefore a critical preprocessing step to remove non-informative regions, thereby reducing computational burden and improving the robustness of subsequent analyses. However, existing approaches often fail in low-contrast tissue areas, such as adipose breast tissue, where tissue appearance closely resembles background. We present a robust, unsupervised tissue segmentation framework that requires no manual annotations and generalizes well across tissue types and staining methods. The method integrates principal component analysis (PCA), local Shannon entropy, multi-Otsu thresholding, and geodesic reconstruction. PCA extracts the dominant color correlations into a compact representation, while local entropy emphasizes textural heterogeneity and enhances weakly contrasted tissue regions, including adipose tissue. Multi-Otsu thresholding provides adaptive seed and support regions for geodesic reconstruction and morphological post-processing to produce coherent tissue masks. The proposed approach performs robustly across hematoxylin and eosin (H&E)-stained and Ki-67-stained slides, the latter posing additional challenges due to reduced contrast. The results demonstrate strong generalization across staining protocols and tissue characteristics without annotated training data, achieving a Dice score of 0.989 $\pm$ 0.009, precision of 0.983 $\pm$ 0.014, and recall of 0.995 $\pm$ 0.009. Owing to its core components, PCA, Entropy, Multi-Otsu thresholding, and Geodesic reconstruction, we call the method PEMOG. 

---
# AnomCraft: A Data Pipeline and Benchmark for Mask-Free Reference-Guided Anomaly Generation 

**Authors**: Yuanzhi Wang, Ruiqi Li, Shangquan Sun, Xu He, Tianwei Zhang, MingXuan Weng, Shijian Lu  

**Link**: [PDF](https://arxiv.org/pdf/2612.14961)  

**Abstract**: Industrial anomaly generation aims to alleviate the scarcity of defective training samples in visual inspection. However, existing methods often rely on defect-specific learning, textual conditioning, or predefined target masks, limiting their ability to accommodate new types of defects and support rich spatial variations. In this paper, we introduce AnomCraft, a unified data pipeline and benchmark for mask-free reference-guided anomaly generation. Given a normal image, an anomaly reference, and a coarse localization instruction, this paradigm enables faithful anomaly transfer and flexible spatial control without predefined target masks. Rather than designing a specialized generative architecture, AnomCraft constructs reference-conditioned training data that empower pretrained image editing models with generalization capabilities in transferable anomaly generation. We further establish a comprehensive benchmark for AnomCraft evaluations in spatial alignment, reference consistency, background preservation, and downstream utility. Experiments across multiple pretrained backbones and model scales demonstrate consistent improvements in generation quality and downstream performance. AnomCraft offers a model-agnostic foundation for studying anomaly generation beyond predefined masks, shifting the emphasis from explicit spatial specification to data-driven learning of transferable reference-guided synthesis capabilities. Code and data are available at: this https URL 

---
# Nested Learning as a Clocked Neural ODE: Convergence and Sparse Updates 

**Authors**: Junwei Su, Shan Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.14959)  

**Abstract**: Nested Learning (NL) treats a neural system as interacting processes whose persistent states update at different frequencies. We ask when such a recursion has a continuous-time meaning and how many writes preserve it. Stacking all persistent quantities, we prove uniform finite-horizon convergence to an augmented Neural Ordinary Differential Equation, with error separated into discretization, cumulative timing mismatch, and update noise. Marginally unbiased learned gates and updates can still induce the wrong drift; our positive criterion controls conditional bias and variance of their product. Inverse-probability clocking debiases context-adaptive gates. A minimax lower bound shows that any conditionally unbiased random clock has root-mean-square error $\Omega(T/\sqrt{J})$ after $J$ expected writes in the sparse regime, attained by Bernoulli gating. For deterministic clocks, exact schedule-only criteria distinguish the physical-time flow from a shared time warp, while relative lag can change even the state-space orbit. A periodic block writing every $q(h)$ micro-steps with $q(h)$-fold amplification has error $O(hq(h))$; universal convergence holds exactly when the longest physical update gap vanishes. Taking $q(h)=\lceil h^{-\beta}\rceil$ with $\beta\in(0,1)$ gives active fraction $\Theta(h^\beta)$ and worst-case error $\Theta(h^{1-\beta})$. Equivalently, regular held-state updates have sharp write complexity $\Theta(1/\epsilon)$ per block at fixed $T$, separating their $1/J$ accuracy from the $1/\sqrt{J}$ random-clock rate. Every globally Lipschitz augmented Neural ODE admits such vanishing-density realizations. Specialization to Continuum Memory Systems and HOPE identifies their required small-increment scaling. 

---
# Whose Efficiency Counts? Human References and Time Criteria in Comparing Computer-Use Agents 

**Authors**: Rana Muhammad Ahmed, Yusra Sheikh, Farman Ali  

**Link**: [PDF](https://arxiv.org/pdf/2612.14957)  

**Abstract**: How efficient is an agent compared with people? The answer depends on which people, and on when the clock is read. We re-analysed fixed default-condition runs of Claude and Qwen on 47 tasks from a public accessibility benchmark, using successful-session durations from eight sighted and eight blind or low-vision participants as alternative references. Switching from the sighted to the blind and low-vision reference increased Claude's human-normalised margin by 67.6% but reduced its scale-independent margin by 26.6%: the increase in overall reference duration outweighed the opposing effect of task weighting. The conditional participant-resampling interval for this profile contrast included zero. The scale-independent margin integrates differences in weighted shares of recorded successful sessions ended by retrospective deadlines, emphasising earlier deadlines. On the primary task set, Qwen led early and Claude eventually led under every fixed positive task weighting. Post hoc, the observed references yielded three leader changes (sighted) and one (blind and low-vision), but disagreed on the leader for only 11.5 seconds. Under equal weights, the terminal winner's largest earlier shortfall was 10.6 percentage points. We propose a decision-first reporting workflow and reusable instrument for justifying reference choices and completion criteria and reporting the magnitude of criterion-dependent differences. 

---
# RFGPT-S1: Toward System-One Radio-Frequency Language Models 

**Authors**: Hang Zou, Hao Zhang, Anis Bara, Brahim Mefgouda, Yuhuan Lu, Samson Lasaulce, Dongfang Xu, Jun Zhang, Mérouane Debbah  

**Link**: [PDF](https://arxiv.org/pdf/2612.14949)  

**Abstract**: Artificial intelligence (AI)-native sixth-generation (6G) networks need broad and fast perception of the radio environment. Radio-frequency (RF) language models (RFLMs) cover many perception tasks with one model, but token-by-token generation keeps their latency an order of magnitude above radio-frame timescales and gives no probability per permitted answer. Many RF perception tasks have a finite answer space. We exploit this structure in RFGPT-S1, a system-one RFLM that replaces answer generation with a direct probabilistic decision. A single head shared across tasks maps the model's representation of an RF observation to a distribution over the permitted answers, for global decisions about the observation and local decisions about its signals. A two-stage conversion fine-tunes the backbone to identify the signal of each local decision, then fits the head on observations the backbone never saw, so that its probabilities are calibrated. RFGPT-S1 returns decisions at radio-frame timescales, 9 to 14 times faster than autoregressive generation on an H200 and up to 31 times faster than RF-GPT's original pipeline on a workstation-class graphics processing unit, while matching the accuracy of generation on 14 tasks. System-one decision models let AI-native networks act on foundation-model perception in real time, reserving slower generative reasoning for uncertain cases. 

---
# From Diagnosis to Repair: An Empirical Study of Weight-Space Programming 

**Authors**: Fabian Schmeisser, Nauman Riaz, Khola Naseem, Nabeel Khalid, Andreas Dengel, Sheraz Ahmed  

**Link**: [PDF](https://arxiv.org/pdf/2612.14947)  

**Abstract**: Weight-space programming (WSP) involves the direct manipulation of neural network parameters, with large language models (LLMs) offering new possibilities for automating this process. In this work, we investigate the capabilities of current LLMs to repair neural networks without gradient-based training. We evaluate GPT-6 Astra and three open-weight LLMs on MNIST and Fashion-MNIST classifiers with deliberately introduced parameter faults and training-induced deficiencies, varying the information available to the LLMs and the parameters they are permitted to modify. Our results demonstrate that LLMs can reverse parameter faults and construct effective repair strategies even without explicitly identifying the underlying cause of a deficiency. Astra achieves the largest average performance gains on class-imbalanced classifiers when all parameters are editable. When bias adjustments are prohibited, targeted fine-tuning achieves comparable results, with both approaches improving test balanced accuracy by approximately 3.6 percentage points across nine severely undersampled classifiers. Output-layer modifications dominate among evaluated candidates and account for 146 of 147 accepted repairs. These findings highlight the potential of WSP for autonomous repair strategy discovery and motivate further research into the deliberate modification of learned representations. 

---
# Lock the Start, Soften the Rest: Split-Position Knowledge Distillation for Input-Free Continual Learning 

**Authors**: Zhiyuan Gu, Qinglin Ye, Yu Fu, Shilong Xu, Xingyu Guo, Wenchao Du, Mingxue Liao  

**Link**: [PDF](https://arxiv.org/pdf/2612.14931)  

**Abstract**: Can a frozen teacher preserve earlier tasks when it sees their answers without their original inputs? Under a strictly input-free protocol, we store only task prompts and compact output prototypes, requiring just 1.73 KiB for all stored intent labels. Applying uniform distillation across every output position works well on short streams, yet accuracy degrades as tasks accumulate, as labels compete under a shared prompt, or when adaptation updates only the low-rank adapter's output factor. Because unrelated current text can reorder the teacher's first-token preferences while a supplied answer prefix shifts deep-layer attention away from the input, continuation gradients retain useful direction even though their norms grow disproportionately in the output factor at unit temperature. Split-Position Knowledge Distillation (SPKD) follows this asymmetry by protecting valid first-token probability mass with a one-sided lock and distilling softened continuation distributions. Under a shared prompt, SPKD outperforms sequential fine-tuning and uniform distillation, reaching 73.22% exact match with orthogonal updates at the 8B scale while producing the fewest invalid outputs. It delivers its largest gain of 12.42 points when combined with an adapter that updates only the output factor, leads the fifteen-task classification stream with orthogonal updates, and strengthens retention across repeated mixed-generation runs. 

---
# AI-Guided Discovery of Magnetism in a Trinuclear Fe2Ni Metal-Organic Framework 

**Authors**: Thilini M. Dinamithra, Avinash Pathapati, Raman Mishra, J. N. Hohman, Menka Jain, Alexander V. Balatsky  

**Link**: [PDF](https://arxiv.org/pdf/2612.14927)  

**Abstract**: We report the synthesis and magnetic characterization of a mixed-metal Fe2Ni terephthalate metal-organic framework (MOF), Fe2NiH12(C8O5)3, that was proposed by the Doublet Labs AI materials-discovery platform as a magnetic candidate and selected by the Hohman group for experimental testing. The compound was prepared solvothermally from Fe(III) and Ni(II) salts and terephthalic acid in DMF, with and without HCl modulation. No magnetic data have previously been reported for this framework, and the measurements presented here are the first characterization of its magnetism. Magnetometry (1.8-400 K, $\leq$ 5 T), corrected for a separately measured empty-holder background, shows a strongly reduced paramagnetic moment and no long-range order or intrinsic hysteresis above 1.8 K. A joint fit of the susceptibility and of magnetization isotherms at 1.8, 2 and 10 K with an exact 108-state model of isolated Fe(III)2Ni(II)($\mu_3$-O) trimers gives antiferromagnetic $J_1$(Fe-Ni) = $-143 \pm 15$ K and $J_2$(Fe-Fe) = $-72 \pm 8$ K. The ratio $J_2/J_1 = 0.503$ places each cluster at a spin-frustration crossover: the ground state is a spin singlet with a triplet only $\Delta \approx 1.5$ K above it, instead of the $S = 4$ ferrimagnetic state expected from collinear moment counting. Symmetry-allowed Dzyaloshinskii-Moriya exchange, which would mix the singlet and triplet, does not improve the description and is bounded to $|D| < 0.12$ K. Following the classification of MOF magnets by Thorarinsdottir and Harris, we discuss why this framework is a gapped cluster paramagnet rather than an ordered magnet, predict a field-induced singlet-triplet crossing near 1.1 T, and identify near-degenerate, field-switchable trimer states as a new target for AI-guided screening. 

---
# UNTRACE: Visual Analytics of Uncertainty Dynamics in LLM Reasoning Traces 

**Authors**: Bahar İlgen  

**Link**: [PDF](https://arxiv.org/pdf/2612.14917)  

**Abstract**: Large language models (LLMs) increasingly support decision-making in domains where transparency and reliability are critical. Existing approaches primarily characterise uncertainty at the output level or within individual traces, offering limited insight into how uncertainty evolves within and across multiple reasoning chains. This paper presents UNTRACE, a visual analytics framework for investigating uncertainty dynamics in generated reasoning traces. For each question, UNTRACE samples multiple reasoning chains, segments them into steps, and aligns semantically related steps across chains, combining token entropy and cross-chain semantic divergence to characterise step-level predictive uncertainty and semantic variability. It introduces a conceptual model of seven dynamics (emergence, accumulation, amplification, divergence, propagation, collapse, and resolution) and operationalises them as detectable patterns. Coordinated overview, trajectory, and flow views enable analysts to identify questions with unusual uncertainty dynamics, locate divergence, and relate elevated uncertainty to final-answer agreement and correctness. We evaluate UNTRACE through quantitative analysis of 500 biomedical questions across three open-weight reasoning models from two model families, including tests of pre-specified hypotheses and complementary case studies. In two of the three models, incorrect consensus was associated with a higher proportion of elevated-uncertainty positions along aligned reasoning trajectories than correct consensus. UNTRACE enables analysts to investigate uncertainty dynamics that may remain obscured by output-level assessments, even when reasoning chains agree on a final answer. 

---
# Target-Conditioned Spatial Audio Reasoning in Multi-Event Scenes 

**Authors**: Yongqiang Chen, Peiwei Chang, Yuelan Cheng, Yaru Chen, Liting Gao, Junqi Zhao, Wei Xie, Xiatian Zhu, Wenwu Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.14905)  

**Abstract**: Large audio-language models (LALMs) have advanced rapidly in semantic audio understanding, but still struggle to reason about the spatial properties of queried sound events under interference, especially in multi-event binaural mixtures. Acoustic scenes often contain a variable number of interfering events, making full-scene decomposition difficult. We therefore study target-conditioned spatial audio reasoning, where a model extracts spatial evidence for a specified event while ignoring competing sources. We introduce TC-SpARQ (Target-Conditioned Spatial Audio Reasoning for Questions), a binaural question-answering benchmark covering static and dynamic spatial reasoning, absent-event queries, and held-out interference. We further propose SMOSS-Audio, which augments a LALM with an event-conditioned spatial encoder that combines binaural cues with query and mixture evidence to estimate frame-level activity, azimuth, elevation, and distance. Experiments show that SMOSS-Audio achieves higher macro QA accuracy than the evaluated baselines, while ablation and control studies confirm the importance of query conditioning, absent-event training, and audio-spatial evidence. 

---
# MT-RWM: A Multi-Terrain Robotic World Model for Sample-Efficient Training of Quadrupedal Locomotion Policies 

**Authors**: Yifan Liu, Fangyi Dai, Shiyuan Wang, Jiacai Wang, Changxin Huang, Yang Cong  

**Link**: [PDF](https://arxiv.org/pdf/2612.14899)  

**Abstract**: Robotic world models can reduce the physics-simulator interactions and time required to train quadrupedal locomotion policies. However, learning accurate world models across diverse terrains remains challenging because of diverse contact dynamics. Terrain geometry also changes foot contact timing, making abrupt joint-velocity changes at touchdown difficult to predict. To address these challenges, this paper presents the Multi-Terrain Robotic World Model (MT-RWM) and an associated policy training framework. MT-RWM comprises a variational autoencoder-based terrain geometry encoder, the Action-Query-Based Primary World Model (AQPWM), and the World Model Local Corrector (WMLC). AQPWM combines encoded terrain representation with recent state-action history through a causal Transformer encoder and an action-query decoder to predict the next robot state, foot contacts, and terrain latent. WMLC then corrects the initial predicted state to improve consistency with foot contact constraints. We further develop the training framework for proprioceptive locomotion policies by integrating MT-RWM, Proximal Policy Optimization (PPO), and the teacher-student framework. Results show that MT-RWM achieves the lowest prediction error among the evaluated baselines and substantially reduces the physics-simulator interactions required for policy training. In real-world experiments, the resulting policy, trained with only 4 million physics-simulator interactions, achieves better control performance than a PPO baseline trained with 200 million interactions. 

---
# What and How: A Content-Style Dual-View Framework for Machine-Revised Text Detection 

**Authors**: Zhe Luo, Di Wu, Xuezheng Liu, Chunyu Guo, Guocong Quan  

**Link**: [PDF](https://arxiv.org/pdf/2612.14875)  

**Abstract**: The widespread adoption of large language models (LLM) has led to a proliferation of machine-revised text-such as polished, expanded, or rewritten text-across diverse domains, posing serious threats to information integrity and credibility. In response, a variety of detection methods have been developed to differentiate between human-written text (HWT) and machine-revised text (MRT). However, most existing methods predominantly rely on likelihood- or distribution-based statistical features to capture LLM fingerprints, resulting in detectors that are overly sensitive to surface vocabulary preferences and fluency patterns. Consequently, these models often degrade substantially under distribution shifts, particularly when transferred to new domains or tasks. To address this issue, we design a novel Content-Style Dual-view Framework (CSDF) that jointly leverages Content ("what is written") and Style ("how it is written"), enabling more accurate detection across diverse domains and tasks. The two views are naturally complementary: the content view extracts semantic features from the representation space, while the style view captures generation preferences from the distribution space. Specifically, (1) in the content view, we propose Hierarchical Content Modeling (HCM) and Content Preference Perception (CPP) to capture multi-granularity content features and characterize differences between HWT and MRT; (2) in the style view, we introduce Style Preference Learning (SPL) to capture style patterns from both HWT and MRT, which are then combined with content features to enable robust detection. We conduct experiments across four domains, eight model families, and four types of machine-operated texts. Using only 500 sample pairs and less than 10 minutes of training, CSDF achieves an average absolute improvement of 17.93 percentage points on texts modified by mainstream closed-source models. 

---
# From Trajectories to Skills: Temporal Skill Reuse for Efficient Exploration in Cooperative MARL 

**Authors**: Kangze He, Yuanjun Li, Zhihao Chen, Mingchao Zhang, Kun Hu, Dapeng Li, Lingming Zeng, Bin Zhang, Zhiwei Xu, Zhumin Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.14873)  

**Abstract**: Effective coordination in cooperative multi-agent reinforcement learning (MARL) often depends on temporally extended behaviors, yet conventional exploration operates at single-step joint actions and fails to explicitly reuse valuable multi-step sequences. In this paper, we propose Temporal Skill Reuse (TSR), a training-time framework that dynamically extracts high-value joint-action fragments from online trajectories and reuses them as temporal skills to guide exploration. Unlike hierarchical methods, TSR introduces no separate high-level policy and preserves decentralized execution. Specifically, TSR trains an auxiliary multi-particle state-value network with a maximum mean discrepancy (MMD) objective to evaluate candidate fragments via a position-aware optimistic scoring heuristic, retaining the top-scoring fragments in a compact skill library. During training, stored skills are retrieved through relative state-feature similarity and fragment quality, and initiated according to an interest-weighted reuse probability that gradually anneals over training. TSR therefore provides temporary exploration guidance while leaving the backbone learner and evaluation policy unchanged. Experiments on multiple MARL scenarios show that TSR-enhanced algorithms improve sample efficiency and achieve competitive or superior performance against strong baselines. 

---
# MoSMaVL: Moving Object Segmentation via Motion-Aware Vision-Language Localization 

**Authors**: Yifan Luo, Takafumi Matsumaru, Vibekananda Dutta, Xin He  

**Link**: [PDF](https://arxiv.org/pdf/2612.14860)  

**Abstract**: Moving object segmentation (MOS) aims to segment objects that exhibit observable physical motion in video sequences captured by camera sensors. Existing motion- or geometry-based methods can capture temporal changes but often lack object-level semantic constraints, causing false responses to shadows, reflections, water flow, and other dynamic non-object patterns. Although semantic cues can mitigate these errors, conventional semantic filtering typically relies on predefined category sets. This paper presents MoSMaVL (moving object segmentation via motion-aware vision-language localization), a framework that decomposes MOS into instruction-conditioned moving-object localization on sparse key-frames and dense mask propagation over the full video. A task-adapted vision-language model receives selected key-frames and predicts structured localizations of moving objects, including object identifiers, category labels, and normalized bounding boxes. These predictions are converted into prompts for the Segment Anything Model 2 (SAM2), which propagates instance masks bidirectionally across the full video. To support this formulation, we constructed MOS-Instruct, an instruction dataset built from synthetic, rendered, and real-world video sources that provides annotations of moving objects. Experiments on five MOS benchmarks demonstrated that MoSMaVL was effective for both grouped and object-distinguished evaluation. The mean of region similarity and boundary F-measure (J&F) reached 83.6% for grouped MOS on YouTubeVOS-moving and 83.3% for object-distinguished MOS on DAVIS2017-moving. 

---
# Towards Training Compact Encoders on Large Language Model Annotated Labels to Check Disclosures in Financial Reports 

**Authors**: Max Hahnbück, Tobias Deußer, Cong Zhao, Christian Bauckhage, Rafet Sifa  

**Link**: [PDF](https://arxiv.org/pdf/2612.14819)  

**Abstract**: When auditors review the notes to a German annual financial statement, they check each statutory disclosure duty of the Commercial Code (HGB) against the text of the report. We describe a pipeline that uses large language models (LLMs) offline, to write the list of duties and to label which report elements satisfy which duty, and then trains a compact sentence encoder that does the matching at inference time without any LLM calls. From the third book of the HGB we derive a 646-item checklist through LLM generation, validation and cross-model review. GPT-4.1 then labels 23,225 elements from 65,221 parsed Bundesanzeiger paragraphs and tables against the 101 notes-related duties, separating complete (strong) from partial (weak) matches. On this data we compare ten multilingual encoders under a common protocol. Untuned encoders do worse than a constant prediction of the five most frequent duties. TSDAE pretraining with a GPT-2 decoder raises every encoder above that baseline, and supervised contrastive training with two or three retrieved hard negatives brings Sensitivity@5 to 0.98--0.99. Synthetic paragraphs generated from the duty combinations seen in real data trail real data by 0.053 on average when weak labels are included, but by only 0.015 when training and evaluation use strong labels 

---
# Data-Driven Diagnosis Model Learning through Discretization and Dependency Extraction 

**Authors**: Lukas Moddemann, Alexander Diedrich, Ingo Pill, Henrik Sebastian Steude, Oliver Niggemann  

**Link**: [PDF](https://arxiv.org/pdf/2612.14756)  

**Abstract**: Model-based diagnosis identifies the underlying causes of abnormal system behavior and requires operational observations and an expressive system representation. However, these representations are typically constructed by domain experts, making their construction and maintenance resource-intensive. Meanwhile, cyber-physical systems continuously generate time-series data that remain largely underutilized for diagnosis model learning. Automatically deriving diagnosis models from these data therefore remains an open challenge.
To address this gap, we introduce DeepAutoDiag, an integrated methodology combining sequential discretization, anomaly detection, and component dependency extraction. Building on previous work, DeepAutoDiag introduces topology-oriented sequential state representations and replaces heuristic component mappings with dependencies learned directly from discretization models. Explainability methods, such as TimeSHAP, identify input signals relevant to each learned symbolic state. The relevance scores are combined with state-conditioned deviations from nominal signal behavior to select diagnostically relevant components. The resulting symbolic modes, anomaly symptoms, and component dependencies are encoded in predicate logic and used for root-cause reasoning within a satisfiability solver.
We evaluate our methodology on two cyber-physical system benchmarks and a real-world application using data from the International Space Station. The results demonstrate that DeepAutoDiag can derive diagnostically useful system descriptions from time-series data without requiring manually specified diagnosis models, while preserving the interpretability of consistency-based diagnosis. 

---
# Bridging Representation and Optimization in Physics-Informed Neural Networks via Spectrum-Aware Feasible Manifold Learning 

**Authors**: Xinyi Zhang, Yuange Liu, Lincen Yang, Tianrui Hui, Yimin Liu, Qi Zang, Nan Pu, Wenjing Li, Zhun Zhong  

**Link**: [PDF](https://arxiv.org/pdf/2612.14753)  

**Abstract**: Physics-Informed Neural Networks (PINNs) have achieved remarkable progress in solving partial differential equations (PDEs). However, their performance on challenging problems such as reaction-diffusion and wave-dominated equations remains limited due to the complex multiscale oscillatory structures of their solutions. Existing approaches mainly improve spectral representation by enhancing the network's ability to capture multiscale frequency components. Nevertheless, under soft-constraint training, stronger representational capacity does not necessarily translate into higher prediction accuracy and may even degrade performance. We attribute this drawback to a representation-optimization mismatch, arising from 1) limited spectral information integration and 2) severe optimization conflicts. To address these challenges, we propose a novel plug-and-play Spectrum-Aware Feasible Manifold Learning (SFML) framework, which integrates a Backbone-Decoupled Spectral Router (BSR) with Feasible Manifold Reparameterization (FMR). BSR introduces an independent gated routing pathway that learns task-adaptive multiscale spectral signals without modifying the native solver, enabling more flexible and effective spectral information integration. FMR embeds the BSR-enhanced prediction into a learnable feasible manifold that enforces prescribed conditions by construction through reparameterization. Together, these two components enhance spectral expressivity while mitigating optimization conflicts, bridge representation and optimization, and hence consistently improve prediction accuracy. Extensive experiments on eight representative PDE benchmarks demonstrate the broad applicability of SFML across diverse equation types. On the 1D Wave benchmark, SFML reduces the rMAE of KAN from $0.0437$ to $0.0026$, achieving a $94.1\%$ error reduction. 

---
# From Software Engineer to Vibe Coder: How LLMs are Redefining Computer Programming 

**Authors**: Tailia Malloy, Tegawendé F. Bissyandé  

**Link**: [PDF](https://arxiv.org/pdf/2612.14747)  

**Abstract**: This perspective article reframes computer programming in response to multi-modal large language model (MLLM) coding agents. Past definitions of the programmer emphasized analytical reasoning, pattern recognition, and logical understanding, and these definitions shaped how software engineers are educated and how teams organize their work. Earlier shifts in software engineering, such as the move from machine code to high-level languages, changed which skills were valued, but they did not displace the human author of the program. We argue that MLLM coding agents are different in kind, not only in degree, and that the rise of vibe coding makes this difference clearly visible. Vibe coding has introduced new concerns about security, maintainability, and accountability. We propose the Cognitive Software Engineering (CogSE) framework that provides a novel research agenda by grounding AI coding tools in cognitive science. The concrete contributions of this article are an analysis of the dimensions along which MLLM coding agents differ in kind from earlier tools, and the CogSE framework itself, which operationalizes reasoning understanding prediction through instance-based cognitive modeling. The article is intended for researchers and practitioners working in software engineering education, automated program generation, and human-AI interaction. 

---
# Governing AI Agent Swarms via Cost-Aware Multi-Task Peer Prediction 

**Authors**: Leon Witt, Lucy Klinger  

**Link**: [PDF](https://arxiv.org/pdf/2612.14735)  

**Abstract**: Governing large AI swarms requires rewarding useful computation without verifying every answer. Multi-task peer prediction offers a route by paying agents from relationships among answers across tasks. To our knowledge, we provide the first empirical study of controllers choosing provider-supplied LLM reasoning settings under these payments. We model a game where utility is reward times peer score minus token cost and evaluate six models. A five-run online comparison finds no clear accuracy advantage over raw-agreement or flat payments. In a symmetric signal model, large rewards sustain maximum-effort equilibria in which agents systematically merge distinct answers. 

---
# Editability Map-Guided Morphing for 4D Gaussian Head Avatar Stylization 

**Authors**: Changmin Lee, Hyeonho Na, Kwan Yun, Junyong Noh  

**Link**: [PDF](https://arxiv.org/pdf/2612.14733)  

**Abstract**: Transforming animatable 4D Gaussian head avatars into target styles requires modifying appearance and geometry while preserving the source identity and facial motion. Existing methods using diffusion-edited renderings as supervision struggle when stylization requires coordinated changes to the source avatar's facial proportions, overall head shape, and silhouette. This difficulty arises because the edited views provide view-specific targets instead of a consistent 3D target shape before optimization. We propose Editability Map-Guided Morphing, which constructs target supervision from a stylized frontal image and a corresponding textured mesh. The image captures detailed appearance, while the mesh provides an explicit geometric reference and consistent multi-view supervision. Per-Gaussian editability maps separately weight target geometry, target appearance, and source preservation. We formulate an animatability-preserving objective that maintains rendering quality under unseen poses and expressions without animated-frame supervision. Experiments on diverse target characters demonstrate improved target consistency and animation stability over baselines. 

---
# Rethinking Capacity in Lightweight 3D Medical Image Segmentation 

**Authors**: Xinyu Tong, Meihua Zhou, Haitao Li, Zaiyan Zhang, Tianlong Zheng, Xingyue Zhao, Wenke Huang, Li Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.14732)  

**Abstract**: Lightweight 3D medical image segmentation has largely advanced through architectural compression. We explore a complementary dimension of capacity: where reusable structural knowledge is maintained and how it is utilized. We propose MemoryPSI, a Memory-guided Prior-State Integration framework that rethinks capacity through parameter--knowledge decoupling. A compact network extracts patient-specific evidence, while a fixed-size persistent structural state accumulates reusable representations through reliability-aware, non-gradient consolidation during training and remains frozen at inference. Evidence-conditioned retrieval constructs patient-adaptive structural priors, and structure-guided bounded correction regulates their influence on current semantic features. Across four 3D medical segmentation benchmarks, MemoryPSI achieves state-of-the-art accuracy among lightweight models with substantial savings in computation, GPU memory, and inference latency. On BraTS2023, MemoryPSI reaches 91.32\% average Dice with only 2.54M parameters and approximately 1/60 of the FLOPs of SegMamba. Smaller MemoryPSI models also outperform wider evidence-only backbones at lower computational cost. Controlled three-arm comparisons across four model scales further reveal that fixed-state interaction yields non-monotonic gains, whereas the incremental benefit of training-time consolidation increases with model capacity. These findings challenge the view that persistent information merely compensates for limited parametric capacity, establishing information allocation as a complementary design dimension alongside architectural compression. 

---
# Finite-Sample Limits of Clone-Invariant Game-Theoretic AI Evaluation 

**Authors**: Daisuke Hirota  

**Link**: [PDF](https://arxiv.org/pdf/2612.14727)  

**Abstract**: Game-theoretic evaluation methods such as Deviation Ratings and equilibrium selection via Affinity Entropy have been proposed as clone-invariant alternatives to manipulation-prone Elo and Bradley-Terry leaderboards. We show that exact clone invariance under complete information does not imply statistical clone robustness under finite-sample noise. Theoretically, even on symmetric two-player zero-sum games with a unique minimax strategy, equilibrium ratings fail uniform continuity, ruling out uniformly consistent point estimation even for three fixed models, and any point estimator distinguishing noisy clones from a genuine challenger under i.i.d. pairwise comparisons faces an information-theoretic sample-size lower bound. Empirically, partitioning the real battle logs of the rank-2 model on Chatbot Arena 55k into disjoint aliases without synthetic noise flips Deviation Ratings in up to 98.5% of trials while leaving Bradley-Terry virtually unchanged, and comparisons across LiveBench, Arena-Hard, and Atari clarify the empirical boundary between unstable and stable regimes. Finally, we show that simple constraint relaxation and kernel-bandwidth adjustments fail to overcome the low-SNR barrier, motivating evaluation designs beyond point estimation from a single payoff matrix. 

---
# Unleashing SNNs for Object Detection with Time-Modulated Neuron and Dual-Stream Spiking Attention 

**Authors**: Jianshu Zhang, Yuji Ren, Wei Huang, Xinzhe Yuan, Zhuo Chen, Nanyang Ye, Qinying Gu  

**Link**: [PDF](https://arxiv.org/pdf/2612.14713)  

**Abstract**: Brain-inspired Spiking Neural Networks (SNNs) offer remarkable energy efficiency but still lag behind Artificial Neural Networks (ANNs) in fundamental tasks like object detection, primarily due to the precision bottleneck and limited spatial modeling. To narrow this gap, we propose SpikeDet, a fully spiking object detector that redefines both the microscopic neuron model and macroscopic attention mechanism. At its core, the bio-inspired TM-LIF neuron, with time-modulated membrane dynamics, enhances representational precision and achieves finer input pattern recognition, while maintaining computational efficiency. Building upon this, the proposed Dual-Stream Spiking Attention employs a QV-only design that integrates GlobalMixer and LocalAmplifier modules, facilitating effective spatial semantic modeling with linear complexity. Together, these innovations empower SpikeDet to achieve the state-of-the-art performance across multiple object detection benchmarks with minimal energy consumption. On the widely used COCO dataset, SpikeDet achieves 68.3% mAP@50 and 51.9% mAP@50:95, setting a new milestone in SNN-based detection and even surpassing several popular ANN models. Extensive ablation studies and evaluations across additional vision tasks further validate the effectiveness and generality of our approach. 

---
# Enhancing Multimodal Emotion Recognition with Swin Transformers and Dynamic Weighted Gating for Federated Learning on Edge Devices 

**Authors**: Xuan-Phuc Phan-Nguyen, Khoi Tran-Minh, Nga Ly-Tu  

**Link**: [PDF](https://arxiv.org/pdf/2612.14667)  

**Abstract**: In this paper, we present a deep learning pipeline for multimodal emotion recognition that utilizes Swin Transformers and Dynamic Weighted Gating (SWIN-DWG), where the encoder's mechanism is designed sequentially to alternate between cross-attention and self-attention, thereby enhancing the ability to learn multimodal features from the EEG-AudioVideo (EAV) dataset and achieving a mean accuracy of 79.24%, which represents an 8.38% improvement over a recent pipeline. Next, we propose a non-independent and identically distributed (non-IID) multimodal data partitioning criteria, specifically for the EAV dataset. In addition, with our FedSAP framework of three methods, including FedAvg, FedBN, and FedPer, we illustrate metric improvements compared to the traditional federated learning framework in terms of multimodal learning through two simulation scenarios. Finally, another two deployment cases were conducted on four different NVIDIA edge devices to test the learning capabilities with both personalization and missing modality. 

---
# VEC-TTA: Visual-Evidence-Calibrated Test-Time Adaptation for Compact Multimodal Language Models 

**Authors**: Chen He, Ping Hu, Lei Wang, Yuhao Wu, Fumin Shen, Heng Tao Shen  

**Link**: [PDF](https://arxiv.org/pdf/2612.14657)  

**Abstract**: Test-time computation provides an opportunity to improve multimodal large language models (MLLMs) beyond their pretrained capabilities. However, reinforcing model predictions does not ensure that the resulting answers are driven by query-relevant visual evidence. Models can favor answers elicited without visual evidence even when the original image is present, and retain original answers after critical visual evidence is altered. To address these limitations, we propose Visual Evidence Calibrated Test-Time Adaptation (VEC-TTA), an instance-specific adaptation framework for compact MLLMs that performs temporary low-rank updates while keeping the backbone frozen. Specifically, VEC-TTA comprises three complementary modules: (1) Query-Conditioned Evidence Elicitation (QEE), which constructs pseudo-supervision from the current image--query instance; (2) Invariant Evidence Consolidation (IEC), which supplements answer fitting with visual consistency, jointly fitting pseudo-targets and aligning predictions across online content-preserving views; and (3) Counterfactual Evidence Calibration (CEC),which constrains persistent answer support by encouraging stronger support for the same pseudo-target when visual content is present than when it is removed. Experiments on two compact MLLMs across multiple benchmarks show consistent improvements over representative test-time methods. 

---
# Which Rules Govern Which Actions: Specification Modeling of Agent Skills 

**Authors**: Xiaokun Luan, Xinyi Zheng, Feiran Lei, Guanzhang Yue, Jin Song Dong, Meng Sun, Kailong Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.14628)  

**Abstract**: Agent Skills package instructions, scripts, and configuration that direct an agent's external actions. Checking compliance requires identifying the Skill's declared rules and determining which actions they govern and under what conditions. We present Remit, a specification modeling method that combines static code analysis, large language models (LLMs), and human review to model interactions, declared rules, and rule applicability with source evidence. An action is recorded as ungoverned only when every declared rule in the reviewed model is judged not to apply. We evaluate whether the models support answers to questions derived from the source and whether their statements have source support. Across 20 real Skill packages, two answering LLMs using the reviewed models achieved macro-averaged accuracies of 86.4% and 87.3%, compared with 69.2% and 72.5% when the same LLMs answered directly from source. Automatic and reviewed models also yielded higher answer accuracy than other tools' static outputs on matched packages and questions. In a case study, identified rules and additional source provisions guided manual TLA+ modeling of a script; model checking found paths through the model that violated the selected requirements. 

---
# DNOF: Diverse Neural Oblique Forest for High Dimensional, Low Sample Size Tabular Learning 

**Authors**: Zhikai Lin, Zhaohong Huang, Yong Xu, Yong Chen, Kunhong Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.14618)  

**Abstract**: Deep tabular models often struggle in high-dimensional, low-sample-size (HDLSS) settings, where a proliferation of features and limited samples induce unstable learning and poor generalization. Existing neural trees rely on random subspace assignment for inter-tree diversity, and deep tabular learning methods are ineffective at harnessing high-dimensional information. Critically, neither paradigm produces diversity among base learners that depends on the input. To address these challenges, we propose the Diverse Neural Oblique Forest (DNOF). It equips each tree with an independent feature gating network, producing tree-specific diverse feature subspaces that enable effective learning in high-dimensional spaces. A Unified Oblique Decision Network is then employed to build an ensemble of oblique trees with shared parameters, allowing expressive non-axis-aligned decision boundaries to be learned. The final prediction is obtained through adaptive aggregation of tree outputs. We provide a generalization error bound that reveals how gating controls model capacity. Extensive experiments on multiple HDLSS datasets demonstrate that DNOF achieves superior predictive performance compared to state-of-the-art methods, while also being memory-efficient and providing insight into feature utilization. 

---
# SpatialRT: Over 200x Acceleration for Photorealistic Embodied Simulation 

**Authors**: Xukun Qin, Pingrui Zhang, Haotian Wang, Xianqiang Gao, Zhongrui You, Junli Liu, Delin Qu, Jiacheng Bao, Haoran Yang, Dong Wang, Zhigang Wang, Bin Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.14607)  

**Abstract**: Training generalist embodied agents requires massive closed-loop interaction across manipulation, legged locomotion, indoor navigation, and 3D flight in one physical world. Yet existing simulators lock physics to heavy graphics pipelines, creating a visual concurrency wall: opening photorealistic cameras collapses single-GPU concurrency to ~1,000 worlds and stalls online training on headless compute clusters. We present SpatialRT, a standalone pure-CUDA rendering engine that completely decouples physics from visual rendering, paired with SpatialWorld, a city-scale interactive world connecting streets and airspace to enterable two-story interiors. SpatialRT compiles static geometry and global illumination in seconds into one shared O(1) GPU scene cache, fusing it in CUDA registers by metric depth with dynamic robots, objects, and peer agents stepped by any physics backend. Compatible with Unreal Engine 5, Isaac Lab, RoboLab, and MuJoCo in two lines of Python, SpatialRT unlocks 65,535 concurrent worlds (64x over workstation peaks) at 1.01M FPS (208x-2,466x over complex-scene simulators) across datacenter and desktop GPUs. SpatialWorld unites 17,288 indoor venues, 50,202 automatic doors, and 2.07M+ graspable objects with Matterport3D, InternScenes, OpenFlyV2, and SpatialWorld-Bench. Across multi-GPU clusters, SpatialRT delivers 342x-1,427x photorealistic simulation acceleration (378x on 48 GPUs; 397.7x on 1.1B OpenFlyV2 VLA rollouts), speeds up online RL and interactive imitation by 41.3x-140.9x, and enables co-resident 6B world-action model post-training on headless 80 GiB GPUs (5.6x render, 3.3x coupled speedup) with zero-shot transfer to live Unreal Engine this http URL the code and project page: this https URL 

---
# Automated Diagnosis and Repair of Failing Tests in Continuous Integration: A Production System 

**Authors**: Moshe Atlow, Benjamin Gruenbaum, Or Itzahary, Chemi Atlow, Assaf Natanzon  

**Link**: [PDF](https://arxiv.org/pdf/2612.14604)  

**Abstract**: Coding agents built on large language models (LLMs) propose fixes for failing tests. Industrial reports count merged fixes. For an intermittent test, one pass after a fix is weak evidence. We present a system that diagnoses and repairs failing end-to-end tests in production continuous integration (CI). An LLM agent diagnoses each failure and states its confidence. A commercial coding agent checks each confident diagnosis and opens a pull request for review. A statistical rule confirms a merged fix once the test passes enough later runs without its original error. The system tried to repair 441 distinct failures, each one test failing with one error. Engineers merged 186 of its 280 pull requests, which addressed 220 distinct failures in the monitored pipeline. Of the merged pull requests, 76 changed product code. The rule confirmed 154 fixes, 18 failed again, and 48 still need more runs. For the fixes whose test ran at least 100 more times, the original error returned within these runs for 3.0%. The median share of runs that the test did not pass fell from 5.8% before the merge to 1.6% after. Diagnosis cost 3.30 USD per run, and repair 20.96 USD per merged pull request. 

---
# VistaSpec: Preventing Speculative Decoding Degradation in Long-Horizon Multimodal Agents 

**Authors**: Hengjie Zhu, Bo Wang, Dayan Wu, Xinze Liu, Peng Xu, Peng Fu, Zheng Lin, Weiping Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.14598)  

**Abstract**: Recent works accelerate vision-language generation via speculative decoding with lightweight feature-level drafters. However, we find that directly applying existing drafters to long-horizon multimodal agents suffers from steady speedup erosion as interaction turns accumulate. We further analyze the causes of this degradation through controlled experiments, tracing it to unpruned drafter caches with rotary position gaps and past-image shifts in target hidden features. Based on these findings, we introduce VistaSpec, a lossless, retraining-free framework that manages agent history along two dimensions: drafter context and feature alignment. For drafter context, we propose Turn-Aware Context Compaction, which physically prunes distant turns from the draft cache into contiguous gap-free positions to bound latency and restore local attention. For feature alignment, we propose Visually Gated Feature Rectification, which gates a low-rank multi-depth residual on hidden-history target attention mass to realign shifted target features without environment labels. Experiments across three target architectures, seven drafters, and four long-horizon benchmarks show that VistaSpec eliminates trajectory erosion with exact greedy outputs, achieving up to 5.79x decode speedup over autoregressive decoding and 2.29x --2.86x over native drafters. Code is available at this https URL. 

---
# Code-Native Visual Intelligence 

**Authors**: Zechuan Zhang, Anmin Liu, Xinyu Zheng, Zongxin Yang, Yi Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.14575)  

**Abstract**: Visual outputs in AI typically come from trained neural decoders or scripts that call external vision tools. We introduce Code-Native Visual Intelligence (CVI), a third paradigm in which a multimodal LLM solves vision tasks directly by writing standalone programs that compute over pixels and draw on a fixed canvas, without external vision models. Studying vision through executable code reveals that visual knowledge and visual capability are distinct: perception, reasoning, and programming operationalize semantic knowledge, algorithmic knowledge, and implicit visual priors. Across twelve LLMs and 420 cases spanning nine tasks, performance tracks knowledge demands rather than output density. GPT-6 Astra surpasses referring and reasoning segmentation specialists (81.38% cIoU, 75.70% mIoU), and GPT-6.2 Sol matches frames for optical flow (1.928 px EPE), while monocular geometry and photographic appearance lag. Reference programs given targets attain 97.41% mask IoU, 0.0136 depth AbsRel, 0.094 px flow EPE, and 40.29 dB photographic PSNR. Yet models judge depth more accurately in text than in their own drawn maps (83.6% versus 78.5%): in three-model interventions, candidate outlines close Claude Fable 5.2's mask gap, sparse matches lower GPT-6.2 Sol's flow error to 1.233 px (while a prescribed matcher hurts the GPT models yet rescues Fable), and regional slopes bring GPT-6.2 Astra into the specialist range (0.103 AbsRel). Finally, iterative coding agents gain 21.8-28.5 normalized points on visually verifiable editing, with limited gains in geometry and generation alignment at 24-75 times the base token count. 

---
# ALEX: Adaptive Legal RAG via Complexity-Aware Routing and Coherence-Driven Evidence Optimization 

**Authors**: Shiyuan Liu, Ao Sun, Beibei Hu, Xiaoyang Wang, Ying Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.14550)  

**Abstract**: Legal retrieval-augmented generation (RAG) has become an effective paradigm for answering domain-grounded legal questions. However, existing legal RAG systems remain limited in two aspects: (i) reasoning follows a query-agnostic workflow, which results in mismatched reasoning depth and degrades the accuracy--efficiency trade-off; and (ii) retrieval selects top-k passages by query--passage relevance without enforcing set-level coherence, so incoherent evidence can overwhelm and mislead downstream legal reasoning. To address these limitations, we propose ALEX, an Adaptive Legal EXecutor framework that unifies complexity-aware workflow routing with coherence-driven evidence optimization. ALEX includes (1) a complexity classifier that assigns questions to three complexity levels via multi-metric assessment and confidence-driven pseudo-labeling, (2) a dynamic routing mechanism that directs queries to specialized reasoning workflows based on predicted complexity, and (3) a coherence-driven evidence optimization module that evaluates set-level quality beyond relevance and transforms fragmented evidence into a structured reasoning chain via targeted supplementation and pruning. On two legal RAG benchmarks, ALEX outperforms the best baseline by 8.95 and 5.49 percentage points in accuracy and by 8.97 and 7.67 percentage points in weighted F1, respectively. 

---
# GazeMem: Gaze-Guided Object Memory for Long Egocentric Video Question Answering 

**Authors**: Seungjoo Lee, Ashee B. Bansaal, Mayank Goel, Justin Chan  

**Link**: [PDF](https://arxiv.org/pdf/2612.14510)  

**Abstract**: A wearable assistant could help users recall details from past activities, such as where they left a water bottle, which requires locating relevant object observations within hours or days of video. Existing long-video question answering (QA) systems often rely on clip-level scene descriptions for retrieval, but these can omit individual objects and their details. Tracking and describing every detected object is costly, while the objects relevant to future questions are unknown. We introduce GazeMem, a gaze-guided object memory that augments existing QA systems with detailed object evidence. The wearer's gaze determines which objects receive detailed records. Because a brief look may not reveal an object's state or location, GazeMem tracks selected objects before and after moments of attention to gather complementary views. Describing these views together makes object observations searchable even when scene descriptions omit them, while retained images support inspection of visual details. At question time, GazeMem retrieves relevant object records and supplies them alongside the existing QA system's evidence, without modifying its retrieval or answering model. Across two long egocentric video QA benchmarks, GazeMem improves accuracy on object-related questions by 4.8-16.4 percentage points when integrated with two memory-based QA systems. By using gaze to select which objects receive detailed records, GazeMem matches exhaustive selection in coverage of queried objects while producing 42% fewer records. 

---
# Multimodal Intent Modeling in Visual Analytics: Channels, Context, and Interpretation Before and After LLMs 

**Authors**: Dongyu Liu, Yueqiao Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.14499)  

**Abstract**: Visual analytics has long tried to infer what analysts want. Large language models (LLMs) let a request mix words, selections, sketches, and structured input, yet it states only part of what an analysis needs, and the system infers the rest. A plausible result can conceal an interpretation gap between what the analyst meant and what the system inferred, and she may adopt the result without seeing how her request was read. We make three contributions. First, a framework locates this gap with four questions about each request: what the analyst supplied through five channels; how the system interpreted it in context as a goal, referents, an operation, and constraints; what she can inspect and repair; and what reference checked the interpretation. Second, we use it to code 119 systems and studies (69 pre-LLM, with rules or learned models; 46 LLM-based; 4 human-interpreted) plus 6 benchmarks and compare the two cohorts. A selection usually fixes only the referent (41 of the 56 systems that accept one), and most LLM-based ones combine evidence mainly in a prompt, leaving the LLM to carry it into the query. LLM-based systems show an interpreted constraint more often, and more often without a control to change it (12 of 46, against 5 of 69). Only 11 of 119 measure agreement with what the analyst says she meant, and none since 2023 asks before she sees the system's output. Third, we trace eight open issues to five challenges with tests of progress. LLM-based systems widen what can be asked more than what analysts can change or studies check, suggesting a shift of effort from specifying a request to verifying its reading. 

---
# Hybrid Episodic-Recurrent Memory-Augmented Vision-Language-Action Models for Long-Horizon Manipulation 

**Authors**: Jiacong Zhou, Jiaxu Miao, Yourun Lin, Tian Xu, Xiaoxing You, Jun Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.14495)  

**Abstract**: Vision-Language-Action (VLA) models have emerged as a powerful paradigm for closed-loop robot control, yet their limited memory remains a critical bottleneck for long-horizon embodied manipulation. Existing memory-augmented VLAs typically rely on short temporal windows, recurrent memory, or keyframe-based visual memories. These approaches either emphasize recent context, compress away long-range information, or commit to keyframes before later decisions reveal what is needed, making it difficult to jointly maintain temporal continuity and preserve task-relevant evidence over long horizons. To address these limitations, we propose \textbf{HERM-VLA}, a Hybrid Episodic-Recurrent Memory Vision-Language-Action model that pairs a compact working state with fine-grained episodic memory accessed through query-dependent retrieval. The \textbf{Recurrent Working Memory} summarizes task progress in a small latent state updated at every decision, while the \textbf{Episodic Evidence Memory} stores backbone visual representations of past camera views. The backbone accesses this memory through hybrid memory attention in several layers, where each attention query attends to the current context together with a fixed number of the most relevant stored views. This hybrid design allows HERM-VLA to maintain temporal continuity and retrieve task-relevant evidence on demand, while keeping the token-level attention cost constant as the history grows. Extensive experiments on RMBench show that HERM-VLA surpasses the strongest prior method by 15.8 points in average success rate, demonstrating its effectiveness. 

---
# Modeling What's Fake, Not What's Real: One-Class AI-Music Detection 

**Authors**: Jethro Rongyue Lee, Jeffrey Gordon, George Buck, Cedric Lam  

**Link**: [PDF](https://arxiv.org/pdf/2612.14491)  

**Abstract**: AI-generated music (AIGM) is flooding streaming platforms, necessitating reliable detection for tagging and moderation. Existing likelihood-based detectors model the distribution of real music and flag deviations from it; we ask whether the inverse is equally viable--modeling the distribution of generated music directly. Building on the normalizing-flow framework of MusicDET, we compare three distribution-modeling directions--real-only, fake-only (our inversion), and class-conditional--to a discriminative transformer baseline (SpecTTTra). Our central result is that modeling the fake distribution is a viable in-distribution strategy on SONICS: a one-class flow trained only on AI music attains 0.71% EER and a 0.14% false-positive rate at 95% recall, competitive with the class-conditional (0.23% EER) and discriminative (0.55% EER) models. Importantly, our fake-only modeling approach requires no density estimate of real music and, unlike real-only modeling, produces scores that actually separate real from AI music. We additionally quantify false-positive rates--rarely reported in prior work--document reproducibility limitations, and show that no modeling direction transfers to unseen generators, exposing a three-way trade-off between in-distribution accuracy, cross-generator generalization, and low FPR. 

---
# Label-Free Consistency Correction for Weak-to-Strong Generalization 

**Authors**: Qi He, Heng Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.14482)  

**Abstract**: Most explanations of weak-to-strong (W2S) generalization focus on why a strong student may fail to exactly imitate weak-label errors. We study a complementary mechanism: before student training, weak-teacher predictions may be inconsistent along semantic constraints specified independently of the weak model. When such constraints are valid for the target, these inconsistencies give label-free lower bounds on the risk reduction achievable by correcting weak labels, rather than merely indicating unstructured prediction error. We formalize this mechanism using Markov and Laplacian operators. Under exact target validity, Markov trajectory inconsistency equals the squared-risk gain from smoothing; under approximate validity, it remains a conservative lower bound after an explicit validity penalty. We then solve the associated minimax correction problem, obtaining a resolvent correction that continuously attenuates constraint-violating directions and reduces to the identity when validity uncertainty is too large. These results yield validity-adjusted correction (VAC), a split-sample pipeline that selects corrections from weak-teacher queries and predeclared validity budgets before training the strong student. On CIFAR-10, VAC certifies, with audited validity budgets, positive weak-label gains that hold against ground truth, while selecting by raw inconsistency picks an invalid constraint that increases the augmented teacher's risk; controlled graph-signal experiments confirm the predicted failure of hard projection, and on ARC, VAC selects and certifies an option-permutation correction without labels, and the corrected labels improve a stronger language-model student. 

---
# Hierarchical Central Pattern Generators for Zero-Shot Multi-Task Transfer of Evolved Morphologies and Controllers 

**Authors**: Kevin Godin-Dubois, Anna V. Kononova, Anil Yaman  

**Link**: [PDF](https://arxiv.org/pdf/2612.14470)  

**Abstract**: The co-design of morphologies and controllers is a computationally costly problem which, in Evolutionary Robotics, usually leads to single-task optimisation, typically forward locomotion, with little possibility of generalisation. In this work, we build a general-purpose architecture, based on Central Pattern Generators (CPG), enabling robots with symmetrical morphology to complete a collection of more complex tasks, ranging from following paths to carrying objects. Our three-layer architecture uses a low-level CPG for direct actuation, modulated by an $\alpha\beta$-CPG that receives rotational and velocity commands from a high-level policy (task-specific, robot-agnostic). This zero-shot transfer capacity is tested on different combinations of morphological and behavioural features, for evolved morphologies, as well as a two prominent morphologies from the literature (Gymnasium ant and Unitree Go1). Results demonstrate the robustness of the approach and its applicability to a wide range of robots with stable posture and bilateral symmetry. Furthermore, by relying on an open-loop controller, this approach may help mitigate the reality gap caused by low-accuracy actuators, thereby facilitating the transfer of evolved controllers to the real world. By combining an $\alpha\beta$-CPG and a simple camera pipeline, a modular robot was able to engage in an interactive ball-passing game with a human participant, a first in real-world Evolutionary Robotics. Summary video is available at this https URL. 

---
# FINCH 2.0: Knowing When Not to Answer in Conversational Financial Text-to-SQL 

**Authors**: Avinash Kumar Singh, Shikhar Dave. Bhaskarjit Sarmah, Stefano Pasquali  

**Link**: [PDF](https://arxiv.org/pdf/2612.14463)  

**Abstract**: Large language models perform well on single-turn text-to-SQL but degrade on multi-turn, ambiguous, or analytically complex questions. Existing benchmarks test these capabilities separately, and none combines a per-turn decision to answer, ask for clarification, or refuse with compound queries and adversarial variants of the same turns. We address this gap in finance. A seeded planner fixes each conversation's structure over 43 protocols in six series before an LLM writes any text, yielding FINCH 2.0: 16 databases in 7 financial verticals, with 469 tables, 3,674 columns, 13,024 conversations, and 176,860 turns, of which 158,118 are answerable question-SQL pairs. Automated checks validate every turn, and seven domain experts rate 86.0% of 1,287 sampled turns fully correct (95.7% in the test split). On a 2,400-conversation test split, three open-weight models refuse unanswerable questions reliably (recall 89.5-95.3%) but ask on only 34.9-57.7% of turns that need clarification; all fall below the 94.0% Action Accuracy of always answering; on turns a text-only classifier misjudges, ASK recall drops to 20.1-48.8%. SQL quality falls from 0.53-0.57 on easy queries to 0.28-0.33 on hard ones. 

---
# EXSM: A Compiled Physical Self-Model Framework for Embodied Foundation Models 

**Authors**: Qibin Gu, Yunfeng Yan  

**Link**: [PDF](https://arxiv.org/pdf/2612.14455)  

**Abstract**: Generalist robot policies (VLAs and world-action models, WAMs) achieve broad semantic generalization yet rely on limited embodiment interfaces, such as per-robot indices, static URDF embeddings, or black-box adapters, that relearn mechanics from scratch, lose observability under stiff control, and conflate body changes with external forces. We present EXSM (Extended Self-Model), the first compiled physical self-model framework for embodied foundation models. EXSM compiles a typed, executable self-model from a robot's URDF, physical law library, and controller configuration, updates it online via joint body-world inference, and replaces both sides of a frozen host interface without target-robot retraining. Every quantity carries SI dimensions, uncertainty, provenance, and explicit power-port ownership (self, coupled, world) in under 0.21 ms/step. Across six frozen VLAs and WAMs (0.9B-7.67B) on held-out arms, EXSM cuts RMSE $4.0\times$--$5.4\times$ over EmbodiX, beats SplitAdapter, MIE, and 50-shot LoRA, and keeps zero wrong-body writes. Its 6.4M generative flow matches oracle servo calibration within 0.003 mm and outperforms physics under mismatch, while Go2, Crazyflie 2, and Allegro closed-loop runs verify floating-base generality. 

---
# QuMUSE: Generative Pretraining from Local Measurements for Characterizing Quantum Many-Body Ground States 

**Authors**: Manwen Liao, Weitian Zhang, Yuxiang Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.14451)  

**Abstract**: Characterizing quantum many-body ground states is fundamental to understanding quantum matter and advancing quantum technologies. However, most existing learning methods remain specialized to a particular Hamiltonian family, system size, or tasks, limiting knowledge reuse across physical systems. We introduce QuMUSE, a local measurement-native generative foundation model that learns unified, reusable representations of many-body ground states from local observables, targeting Hamiltonian families of variable scales and lattice geometries. QuMUSE consists of a variational autoencoder that compresses variable-dimensional measurement data into a fixed-size, physical system-aware latent state representation that decodes local observables, and a conditional latent flow model that generates state representations from physical specifications alone. Therefore, one unified representation supports both characterization from measurements and prediction without target-state measurements. Jointly pretrained on five 1D and 2D Hamiltonian families with up to 100 qubits, QuMUSE achieves the best overall observable-reconstruction and conditional-generation performance among baselines. Despite training only on local observables, the representations support predicting nonlinear and global properties, data-efficient adaptation to unseen Hamiltonian families, and unsupervised phase boundary witnessing. These results demonstrate the potential of measurement-native generative pretraining to reuse physical information across quantum systems and learning tasks. 

---
# Double Take: Verifiable Perception Data and Multi-Turn GRPO for Visual Self-Reflection 

**Authors**: Kuntal Kokate  

**Link**: [PDF](https://arxiv.org/pdf/2612.14444)  

**Abstract**: Training a vision-language model to critique and revise its answers needs verifiable perception problems and a reinforcement-learning recipe for the whole loop. We build both for Qwen2.5-VL-7B-Instruct. VeriPercept-9k contains 9,000 single-image problems with checkable labels over nine tasks, built from eight public datasets following the LIVR recipe and profiled for base-model difficulty. SFT-Mix recasts FIRE feedback dialogues into answer-refinement, critic and single-turn views, rebalanced with LVLM-NLF and VQA data; the fine-tuned model stays within 1.3 points of the base model on seven of eight general benchmarks. Single-turn GRPO on VeriPercept-9k raises BLINK macro accuracy over 13 subtasks from 60.3% to 64.0% (+3.7 points, 95% CI [1.6, 5.8]). The gain comes from the nine trained task types (+5.2; held-out types +0.4), and it holds on items where the base model's output parses (+2.8 overall, p=0.014; +3.8 on trained types, p=0.008). Our multi-turn GRPO trains answer, critique and revision turns of one policy with separate rewards. On BLINK it does not help: most apparent fixes only add the required answer tag to a first answer that already stated the right option, and final accuracy stays below single-turn GRPO and the base model. Our reward pays a repair bonus for such re-tagging, a possible but untested cause. 

---
# Dynamics-Supervised Continuous Action Learning 

**Authors**: Qishen Wang, Jisong Cai, Yitian Liu, Zanxin Chen, Hengtao Li, Pengxiang Ding, Dahua Lin, Weinan Zhang, Feng Zhao, Yao Mu  

**Link**: [PDF](https://arxiv.org/pdf/2612.14443)  

**Abstract**: Robot imitation learning typically supervises discrete action samples, whereas physical execution is a continuous dynamical process. This raises a fundamental question: should policies learn continuous action dynamics instead, and at which level should continuity enter action learning? Existing continuous action learning introduces continuity at either the representation level, restricting expressiveness to preset function families, or the generation level, where sequential numerical integration incurs latency and error accumulation. We propose Dynamics-Supervised Continuous Action Learning (DSAL), positing continuous dynamical evolution as a more fundamental learning object than discrete samples and placing continuity at the supervision level for the first time. Modeling action evolution with an ordinary differential equation, DSAL uses its closed-form analytic solution as integration-error-free supervision at arbitrary query times. This removes basis constraints and sequential integration, enabling general policies to learn the solution map and generate action chunks in parallel via a batched forward pass. Across visuomotor, vision-language-action, and world action models in simulation, DSAL achieves the highest standard success rate, improves mean success rate under distribution shift by up to 19.00 percentage points, cuts training cost by 48.6%, accelerates action-head inference by 8.93x-12.56x, and leads in convergence, data and parameter efficiency, and smoothness. Extensive real-robot experiments further confirm joint gains in success rate, speed, and trajectory quality; ablations validate our design, and mechanistic analyses confirm that DSAL enables policies to learn continuous dynamics. 

---
# CTC-Based Token-to-Frame Knowledge Distillation for End-to-End Speech Translation 

**Authors**: Jianan Chen, Chenhui Chu, Tatsuya Kawahara  

**Link**: [PDF](https://arxiv.org/pdf/2612.14442)  

**Abstract**: End-to-End Speech Translation (ST) relies on speech encoders to capture semantic information for target-language generation. Although pre-trained speech encoders provide strong acoustic representations, they often contain less semantic knowledge than text encoders trained on large-scale text data. Knowledge Distillation (KD) from text encoders offers a promising approach to transfer such knowledge to speech encoders. However, existing methods mainly rely on the sequence-level representations and discard token-level semantic features due to the lack of fine-grained alignment between speech frames and text tokens. In this work, we propose a CTC-based token-to-frame cross-modal KD framework for ST. We use alignment probabilities derived from Connectionist Temporal Classification (CTC) to align text tokens with speech frames. We then introduce a frame-level KD objective for fine-grained semantic knowledge transfer and further combine it with the conventional sequence-level objective. Experiments on Libri-Trans, CoVoST2, and MuST-C show better performance than conventional sequence-level KD. 

---
# Same Checkpoint, Different Verdict: An Audit of How Forgetting Is Evaluated 

**Authors**: Gongce Cao, Mingyang Lyu, Yu Chen, Guobin Shen, Jiawei Xie, Yiyang Jia, Yuxuan Peng, Enmeng Lu, Shuai Yang, Zhengqi Wang, Jinyu Fan, Yi Zeng  

**Link**: [PDF](https://arxiv.org/pdf/2612.14433)  

**Abstract**: Unlearning benchmarks such as TOFU declare that a model has forgotten some data when a statistical test fails to tell it apart from a model that never saw the data. Such a verdict should not depend on how much of the model's output the test reads. It does. On the official evaluator's outputs, TOFU's released NPO checkpoint fails the test when all twenty forget authors are read and passes when almost any two are (189 of the 190 pairs). Across all 398 public TOFU checkpoints, and on FIUBench, smaller evaluations pass models that larger ones reject, and not the other way round. Forgetting is a claim of equivalence, yet the benchmarks presume it whenever a test fails to find a difference; the burden of proof falls on the evaluation, and the less it sees, the more forgetting it finds. We confirm three further predictions of this account: only rules that count a non-significant test as a pass loosen as evaluations shrink; carrying such a rule into MUSE carries the reversal with it; and the same presumption lets the evaluation's other blind spots, such as a single reference model or averages over authors, settle the verdict. We then put the burden of proof back on the claim. A model counts as forgotten only when an equivalence test, resampling whole authors, places its distance from the reference within a declared margin and each author lies within the range of models that never saw the data; an evaluation too small to decide says "not enough evidence". On 124 control models with known ground truth, TOFU's test errs on 13.3% of two-author evaluations and this rule on none; at no size does the rule err on more than 3.2%. Of the 74 TOFU checkpoints that pass the benchmark's test, at most three pass ours. Much of the forgetting reported on these benchmarks measures how little was read. A model may be said to have forgotten only when the evaluation could have shown that it had not. 

---
# ShadowSched: Optimizing LLM Scheduling Continually with In-Production Shadow Simulation 

**Authors**: Jiahao Wang, Kaixi Zhang, Shitong Chen, Xingda Wei, Sijie Shen, Jinyu Gu, Chenguang Fang, Wenyuan Yu, Rong Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.14428)  

**Abstract**: This paper provides the first large-scale characterization of deployed intra-cluster LLM request scheduling policies at Alibaba Bailian, one of the world's largest model-as-a-service providers. We find a missing requirement for policy development: each cluster's policy must be customized and validated continually, at production scale. However, manual development is slow and small-scale testbeds cannot faithfully reproduce online performance, so policy updates lag behind production.
We present ShadowSched, which continually autotunes per-cluster policies on full-scale, CPU-based simulated clusters, addressing two challenges. First, simulation-only validation is unreliable: deviations from production can yield policies that hurt online serving. ShadowSched validates policies via in-production shadow simulation, replicating gateway requests to simulated clusters to check fidelity and compare candidates. This is practical: LLM requests are GPU-heavy, so off-path CPU simulation costs little. To evaluate many policies and hyperparameters without gateway overhead, it searches offline on recorded traces and shadow-simulates only the top-K online. Second, frequent model, hardware, and engine changes require rapid simulator iteration with cluster-wide fidelity, and offline search needs fast simulation. Its modular, fast simulator models cluster-wide control flow and localizes errors per module, so coding agents can recalibrate it and ShadowSched can autotune policies (e.g., 52 CPU-minutes offline plus 6 hours online), each within a day.
ShadowSched has been deployed at Bailian for one month across multiple thousand-GPU clusters serving models up to 2.4T parameters. Over multi-day runs, its shadow simulation matches online mean latency within 8%, and its policies outperform human-tuned ones (e.g., 13% and 27% lower mean and P90 latency); they are now rolled out to similar clusters. 

---
# NablaEngine: Efficient Differentiable Simulation with Exact Gradients of Convex Soft-Contact Dynamics for Robotics 

**Authors**: Weyl Lu, Shaoxiong Yao, Gao Zhu, Weijie Lai, Yubei Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.14423)  

**Abstract**: Differentiable simulation promises to make robot learning, planning and system identification more efficient by optimizing directly through dynamics. In practice, contact gradients can be expensive to compute, computed for a different contact model than the one used for simulation, uninformative before contact, and difficult to use through stiff dynamics or contact transitions. These challenges have motivated smoothed models and sampling-based methods. We introduce NablaEngine, a GPU physics engine for MuJoCo's convex soft-contact dynamics. We combine implicit differentiation of the converged contact solve with bitwise replay of collision geometry, a one-warp-per-world forward pass, and a single kernel that runs the adjoint of a whole control step. The exact backward pass differentiates the forward dynamics with respect to states, controls and physical parameters, and supported MuJoCo models run unchanged. On a humanoid benchmark, forward simulation is about five times as fast as MuJoCo Warp on the same GPU at matched batch sizes up to 4,096 worlds, and the backward pass takes less time than one forward step. Across the tested contact regimes, the dynamics closely match float64 MuJoCo and the gradients agree with float64 finite differences. These gradients enable planning through frictional contact (90% success on cube carrying within 0.6 s of optimization; 17% lower in-hand reorientation error than the best sampling planner by refining its plans with the gradient), fast training of humanoid tracking and in-hand reorientation policies (whole-body tracking in under 6 minutes on one GPU), trajectory correction through contact (a humanoid onto a 0.86 m platform in 16 of 18 trials, versus none for the policy alone), and accurate system identification (40 humanoid parameters to 0.16% error in 8 s). 

---
# Large Language Models Can Edit Robot Policies in Weight Space 

**Authors**: Sungmin Cho, Jangwon Kim, Soohee Han  

**Link**: [PDF](https://arxiv.org/pdf/2612.14417)  

**Abstract**: Recent studies show that large language models can directly edit neural network weights without backpropagation. However, this capability remains largely unexplored in robot control, where policies must operate through continuous physical interaction. Here, we introduce EDIT (Editing Deployed Policies at Inference Time), a framework in which a large language model directly modifies the weights of a deployed locomotion policy without retraining. EDIT builds on the dual-system architecture common in robot foundation models, which pairs high-level reasoning (System 2) with low-level control (System 1). Whereas System 1 typically remains fixed after deployment, EDIT enables System 2 to modify its weights in response to changes in physical conditions or task requirements. We evaluate EDIT on simulated locomotion tasks and show that it can produce behaviors never learned during training and restore locomotion degraded by sensor or actuator faults. In fault recovery, System 2 receives no information about the type of fault and instead infers the necessary modifications from the policy weights and interaction data. EDIT restores locomotion in 30 of 32 fault cases without interrupting the robot's operation. The median recovery time including language model inference is 36 seconds. In contrast, gradient-based fine-tuning performed under the same conditions succeeds in at most two cases. We believe these findings offer a promising avenue for robots to autonomously generate policies for new behaviors and adapt to changing physical conditions without human intervention. 

---
# Transformal: Towards Semantically Faithful Formal Repository Translation in the Wild 

**Authors**: Hantao Lou, Zhe Ye, Hao Wang, Dawn Song  

**Link**: [PDF](https://arxiv.org/pdf/2612.14408)  

**Abstract**: Large verified developments are scattered across proof systems with different logics, such as Coq, Isabelle, and Lean. Formal repository translation enables their reuse across systems, but checking translation faithfulness, i.e., whether a translation preserves the meaning of its source, is difficult. Most existing faithfulness metrics check a statement against a reference or an informal description within a single logic, so they do not directly apply to translation. To bridge this gap, we propose counterexample-based faithfulness (CEF), a reference-free metric that reduces faithfulness checking to counterexample finding. A counterexample consists of source and target inputs that semantically represent the same object but lead to incompatible observations. To make counterexample search more reliable and efficient, we build Transformal, an LLM agent supported by four stages of program-analysis tools. The stages extract dependencies and elaborated signatures from the compilers, derive candidate inputs from branch conditions, and replay each candidate in both proof systems. To evaluate Transformal, we construct TF-judge, a benchmark of 297 expert-labeled declaration pairs from 18 real-world Coq and Isabelle repositories translated into Lean. With GPT-5.6 Sol, Transformal reaches 94.92% accuracy and 93.30% balanced accuracy, compared with 80.54% and 78.33% for the same model judging directly. The counterexamples of Transformal also provide precise feedback for translation by showing where a translation diverges. On our translation benchmark TF-translation, using Transformal judge as feedback raises GPT-5.6 Sol's pass rate from 80.25% to 92.48%, four times the gain of compiler feedback. Counterexamples thus make translation faithfulness both measurable and repairable, and Transformal finds them more reliably and efficiently than baselines. 

---
# Safety Gates for Vision Language Agents That Act on Screenshots 

**Authors**: Orkhan Javadli, Anni Zimina, Javad Javadov  

**Link**: [PDF](https://arxiv.org/pdf/2612.14401)  

**Abstract**: Vision language agents that control computers from screenshots often click the wrong element. Existing guardrails check clicks before execution, yet report benchmark accuracy without bounding executed error rates and call a slow vision language model on every step. We study a two-stage visual gate that executes a click or holds it for user confirmation. A fast image-text encoder inspects local crops to resolve clear cases directly, deferring only borderline clicks to a single-pass visual verifier. Using Learn then Test on a calibration split, we select routing thresholds jointly so executed unintended clicks stay below a chosen risk limit with high probability. On ScreenSpot-v2 click grounding (ordinary misclicks rather than labeled harms, analyzed overall and on state-modifying instructions), the calibrated cascade enforces its risk limit across repeated calibration draws where naive thresholding and expected-risk conformal risk control frequently exceed the target, while skipping most verifier calls and lowering confirmation friction with a stronger verifier. Under shift, the guarantee breaks on dense web pages and task-echoing pop-ups; target recalibration restores the bound under pop-ups only by holding nearly every click, halting autonomy rather than solving the attack. 

---
# Four-Boundary Assurance for Authorization Compilation Across Data Platforms 

**Authors**: Chunhui Shi  

**Link**: [PDF](https://arxiv.org/pdf/2612.14398)  

**Abstract**: An authorization policy can change meaning when a compiler translates it for a new data platform or when deployed privileges drift. We present Four-Boundary Assurance for Authorization Compilation (4BAC). For a finite set of requests, it checks intended decisions against Cedar semantics, an executable target model, and a running evaluator. It also compares installed authorization state with the checked deployment plan over time. Our implementation, authz-verify, uses Lean-verified validators for structural policy translation and grant-based enforcement, with an extension for typed row policies. The proof starts at the admitted Cedar abstract syntax tree and trusts the text parser. Apache Ranger agreed with the expected decisions on all 122,880 generated requests. Pinned PostgreSQL and open-source Unity Catalog fixtures agreed on eight and four decisions, respectively. Snowflake and managed Databricks results are development evidence because their evaluators cannot be pinned. The fault study rejected all 157 registered corrupted artifacts, including the 93 later classified as decision-changing. Comparing installed state with the plan also detected an ownership change that left every tested decision unchanged, and reconciliation repaired it. The condition-free table-grant fragment admitted none of 226 CedarBench scenarios, limiting the scope of these results. 

---
# ASAP-3R: Towards Training-Free Extreme Sparsity in Geometric Foundation Models 

**Authors**: Ryan Lu, Yuchen Zhang, Jianing Yang, Wenshan Wang, Joyce Chai, Sebastian Scherer  

**Link**: [PDF](https://arxiv.org/pdf/2612.14391)  

**Abstract**: Geometric foundation models predict cameras and dense geometry for hundreds of views, but the cost of their global attention grows quadratically with the number of views. In this work, we analyze global attention and find that attention patterns are query-specific for geometric foundation models: each query attends to its own few top keys, the keys with the highest attention weights for that query. Methods that choose keys by a fixed pattern, such as a grid, do not target each query's top keys. Our analysis reveals that the top keys are important, play different roles in each head, and are shared by similar queries. Guided by these findings, we propose ASAP-3R, a training-free method that clusters similar queries and lets each query attend to the top keys of its cluster. On Depth Anything 3 (DA3) and VGGT-$\Omega$, ASAP-3R achieves state-of-the-art or competitive accuracy among prior training-free sparse methods when each query attends to 25%, 10% or 5% of the keys. At 5%, it gives up to a 7.0x speedup over dense attention at 512 views and 1.6x over the fastest prior training-free sparse method. Our findings on multi-view attention point to the potential of top-key selection for extreme sparsity and speedup. 

---
# Loom: Leveraging In-situ Smart Speakers for Scalable Neural Floorplan Inference 

**Authors**: Sheng Lyu, Yuemin Yu, Chenshu Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.14390)  

**Abstract**: Accurate indoor floorplans are foundational for emerging smart home applications. Yet, acquiring this geometry typically relies on intrusive dedicated hardware or active crowdsourced scanning, rendering widespread adoption impractical. In this paper, we present Loom, the first neural floorplan inference system that recovers room geometry using in-situ, commodity smart speakers without any active user intervention. However, translating sparse, stationary acoustic signals into geometric boundaries is a highly ambiguous, ill-posed inverse problem. Loom breaks this physical barrier through three core innovations. First, we formulate the layout reconstruction as a physics-guided conditional generation task. At its core, we design a proxy network to model acoustic propagation and constrain the structural search space. Second, we opportunistically leverage channels from mobile interactions as dynamic acoustic observations, unlocking multi-view spatial parallax without dense spatial sampling. Third, we introduce a geometry-free acoustic calibration and multi-session inference pipeline that bridges the sim-to-real gap and progressively refines reconstructions in unseen real-world rooms. Extensive evaluations show that Loom achieves an SSIM of 0.83 in furnished rooms. We believe Loom will pave the way for ubiquitous spatial intelligence. 

---
# RoboMemo: Semantic-Guided Online Memory for Long-Horizon Vision-Language-Action Policies 

**Authors**: Shulin Tian, Shoukang Hu, Heecheol Kim, Seongheon Park, Yukang Cao, Namiko Saito, Hongyuan Zhu, Yasuyuki Matsushita, Ziwei Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.14388)  

**Abstract**: Long-horizon manipulation is inherently non-Markovian, as successful execution depends on task-relevant events that are no longer observable in the current input. While memory-augmented policies retain past experience, most actions merely move the robot, and only the few that cause a task-relevant change warrant a memory update. Effectively maintaining and utilizing semantic-guided online memory raises two coupled challenges: identifying when the observation stream provides sufficient evidence to record such a change, and how the retained history can be turned into actionable context for subsequent execution. We introduce RoboMemo, a semantic-guided online memory framework that couples memory maintenance with policy execution. For memory maintenance, a lightweight Status Head uses the current and preceding action chunks to anticipate when evidence of a task-relevant change is likely to emerge, while an execution controller localizes the corresponding evidence window as execution unfolds. A frozen multimodal writer then determines what semantic change is supported by the collected evidence and adds, revises, or removes memory terms accordingly. For memory utilization, the retained memory and localized visual evidence are jointly reasoned over to derive a short-horizon subgoal and a task-relevant visual keyframe that condition the vision-language-action (VLA) policy for subsequent execution. RoboMemo achieves 60.13% average success over the 16 RoboMME tasks and 42.5% over four real-robot tasks, outperforming the strongest baselines at 56.83% and 35.0%. With the same architecture and memory pipeline, it also surpasses the methods proposed with RMBench and RoboMemArena, reaching 76.2% and 43.5% task success. 

---
# Dataset as Policy: Generalizing Dexterity through Agentic Composition 

**Authors**: Jingliang Li, Daoyuan Zhu, Jindou Jia, Jiahua Dong, Tuo An, Yuxuan Hu, Yuman Gao, Jianfei Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.14378)  

**Abstract**: Imitation learning has brought fine manipulation to multi-fingered robot hands, but every new object, scene, or task still calls for new teleoperated demonstrations and further training. Coding agents built on large language models follow new instructions without robot data, yet they struggle to produce the contact-rich finger motion that dexterous manipulation requires. We present Dataset as Policy (DaP), in which a coding agent adapts and composes contact motions from human demonstrations into programs for new tasks. We segment a public 300-hour teleoperation dataset of two 22-DoF tactile hands at changes in hand-object contact into contact snippets, short segments in which a hand grasps, manipulates, or releases an object. Snippets with compatible hand states are linked into a graph, so that motions from different demonstrations can be composed. Given a new instruction, the agent plans a path on this graph, fits each snippet to the object with stereo vision and fingertip touch, and writes the motions that no snippet covers. On a real robot, DaP unscrews the caps of three unseen bottles, picks and places under flashing colored light, and completes an eight-stage task absent from the dataset, without policy training or new demonstrations. Over these tasks, it succeeds in 80% of trials, against 18% for a coding agent without contact snippets and 0% for a VLA model fine-tuned on the same dataset. DaP also turns verified runs into demonstrations that teach a VLA model a new task, which the model then performs faster than DaP. 

---
# Bridging the Gap between Theory of Mind and Action in LLMs 

**Authors**: Sehyeok Kang, Jihwan Oh, Se-Young Yun  

**Link**: [PDF](https://arxiv.org/pdf/2612.14374)  

**Abstract**: While Large Language Models (LLMs) demonstrate impressive capabilities in Theory of Mind (ToM) tasks, translating this social understanding into strategic action remains a critical challenge. In this paper, we study the ToM Knowing-Doing Gap, where models infer the mental states of others yet fail to select actions consistent with those inferences. To evaluate the discrepancy, we introduce the Theory of Mind-to-Action (ToMA) benchmark, a unified framework for analyzing the link between social reasoning and decision making in diverse cooperative and competitive scenarios. Our empirical analysis shows that correct ToM information does not always translate into strategic behavior, revealing failure modes where reasoning is decoupled from action. We further propose ToM-guided strategies that make ToM information explicit during action selection. Across models and scenarios, these strategies help mitigate the gap, suggesting that social intelligence in LLMs requires not only inferring others' mental states but also coupling those inferences with action. 

---
# StreamST: Real-Time Streaming Space-Time Video Super-Resolution with Diffusion Models 

**Authors**: Peilin Sun, Guo-Hua Wang, Xiaohao Chen, Qing-Guo Chen, Zhao Xu, Weihua Luo  

**Link**: [PDF](https://arxiv.org/pdf/2612.14373)  

**Abstract**: Space-time video super-resolution (STVSR) aims to increase both the spatial resolution and frame rate of videos. Existing diffusion-based methods achieve strong restoration quality, but their high inference cost limits real-time processing of continuous video streams. To address this limitation, we propose StreamST, to the best of our knowledge, the first diffusion-based framework for real-time streaming STVSR. StreamST aggregates temporal context through block-causal modeling, restores the input frames at high resolution in a single step, and uses them to guide intermediate frame generation. To exploit spatial priors from image super-resolution models, we introduce rolling reference memory (RRM) and image prior distillation (IPD). RRM enhances selected input frames with an image super-resolution model and keeps the latest reference available to subsequent chunks even after it leaves the history window. IPD transfers spatial priors from an image super-resolution teacher to the video model, improving detail restoration and perceptual quality. Experiments on both synthetic and real-world benchmarks show that StreamST achieves competitive perceptual quality while delivering 1080p video at 48 FPS in real time, $40.3\times$ faster than existing diffusion-based STVSR methods such as OSDEnhancer. 

---
# Koopman Flow Maps: Mode Structure for Flow Map Matching 

**Authors**: Dhruv Shah, Jorge Cortes  

**Link**: [PDF](https://arxiv.org/pdf/2612.14356)  

**Abstract**: We exploit the connection between dynamical systems and few-step generative models to introduce Koopman Flow Maps (KFMs), a structured parametrization for flow map matching obtained from a Koopman mode decomposition. KFMs can be trained from scratch and possess several structural advantages. We characterize the class of flow maps that can be represented exactly using a Koopman representation. We show that the standard (Lagrangian, Eulerian, Progressive) loss functions used to train unstructured flow maps all arise from the same self-consistency metric when written through the KFM parametrization. This self-consistency metric closely mirrors the invariance-based objectives minimized in data-driven Koopman approximations of dynamical systems. Empirically, with matched training budgets and backbone architectures, KFMs outperform their unstructured counterparts on image generation, suggesting that the Koopman structure provides a better inductive bias for building few-step generative models. Finally, as in the Koopman analysis of fluid flows, the learned modes and eigenvalues of a KFM decompose a few-step generative model into interpretable components. 

---
# DuplexWorld-Omni: Live benchmarking of full-duplex audio-visual agents on everyday tasks 

**Authors**: Aryan Vijay Bhosale, Kaousheik Jayakumar, Harshit Rajgarhia, Akhil Pothanapalli, Ramani Duraiswami, Abhishek Mukherji, Dinesh Manocha  

**Link**: [PDF](https://arxiv.org/pdf/2612.14354)  

**Abstract**: Personal AI assistants must perceive and understand changes in their surroundings while interacting with them and simultaneously maintaining a conversation with the user. Existing benchmarks do not evaluate full-duplex audio-visual interaction in evolving environments where an assistant's actions shape subsequent events and task outcomes. We introduce DuplexWorld-Omni, a benchmark for real-time audio-visual full-duplex interaction comprising 360 three-stage tasks across five simulated environments: computer use, smart homes, Minecraft, pedestrian navigation and in-car assistance. Each task evaluates tool use across three stages and audio-visual perception through three cues that require agents to distinguish relevant events from distractors. We extend the $\tau^2$-bench framework with streaming video and interactive simulated environments to evaluate audio-visual perception and tool use during ongoing conversations. The strongest audio-visual speech system, a closed cascaded baseline, completes all three task stages in only 31.7% of tasks, handles 49.0% of user audio cues and only 32.6% of positive visual cues. Through extensive evaluation across 9 systems over 1,133 hours of live audio-visual evaluation, we show that models struggle to perceive audio-visual cues and complete tasks while maintaining full-duplex interaction. 

---
# Talking to Your Home's Data: Label-Free Question Answering over Ambient Sensor Data with HomeAsk 

**Authors**: Alexander Karpekov, Sourish Gunesh Dhekane, Mengyu Yang, Sonia Chernova, Thomas Plötz  

**Link**: [PDF](https://arxiv.org/pdf/2612.14346)  

**Abstract**: Residents of instrumented homes and their caregivers often need insight into behavior that goes beyond discrete activity labels, such as whether meals are regular, whether nights are disrupted, or whether a routine has changed over months. Ambient sensors capture these behaviors continuously and unobtrusively, but traditional human activity recognition maps sensor data to closed label sets, and existing question-answering approaches largely target wearables or assume that every question can be answered from the available data. We formulate Human Activity Retrieval (HART), the task of retrieving, interpreting, and aggregating over time the sensor data that match a natural-language description of behavior, while explicitly determining whether a home's sensors can observe what is asked. We introduce HomeAsk, a system for HART over ambient smart-home sensors. Inspired by vision-language models, HomeAsk aligns unannotated sensor activation sequences with language, so that behaviors can be retrieved with natural-language queries without predefined activity labels. To answer a question, an LLM planner decomposes it into behaviors the home's sensors can observe; the matching windows are measured with deterministic statistics, and a second LLM call reports an answer constrained to these measurements or explains why the question cannot be answered. On 29 questions collected from caregiver interviews and run on recordings from three homes, HomeAsk reached a correct outcome for 76% of question-home pairs, either a supported answer or a justified refusal, as judged step by step by three independent raters. Grounding language in ambient sensor sequences also improved retrieval of annotated activities, raising mean average precision from 0.40 for a text-only baseline to 0.51. 

---
# Emotion Activation Steering Across Languages: Shared Geometry, Coherence, Transfer and Side Effects 

**Authors**: Md Mubtasim Ahasan, Akm Moshiur Rahman Mazumder, Sami Rashid, Syed Mohaiminul Hoque, A K M Mahbubur Rahman, Amin Ahsan Ali  

**Link**: [PDF](https://arxiv.org/pdf/2612.14333)  

**Abstract**: Large language models represent emotions as linear directions that identify emotions in text and steer generation. Steering activations along these directions controls the emotional tone of model responses, but has been tested mainly in English. Emotion representations are shared across languages, yet whether this shared structure enables cross-lingual steering remains untested, particularly for low-resource languages. We investigate this question across five open-weight models, extracting vectors for 20 emotions from stories written natively in English, Spanish, Chinese, Hindi, Bangla and Swahili. Emotion steering transfers across all tested language pairs without changing the output language: non-native vectors achieve 61-131% of the native steering effect, with English vectors matching or outperforming native vectors on Bangla, Hindi and Swahili text. This transfer accompanies a shared emotion geometry that tracks steering behaviour beyond general semantic alignment. The low-resource languages Bangla and Swahili nevertheless exhibit weaker directional coherence, and Bangla text responds less to steering, a limitation that cross-lingual transfer alone does not overcome. Fine-tuning a model on Bangla emotional stories strengthens both coherence and steering, whereas matched fine-tuning without emotional content does not. At the steering strengths used, emotion vectors preserve knowledge, answer quality and sycophancy, cost little beyond a random push of the same size, and keep refusal intact when combined with a small refusal component. Emotion steering thus transfers across languages, and its strength depends on how well each language is represented. 

---
# Back to Structure: Refining Object State Predictions in World Models with Latent Graph Representations 

**Authors**: Yipeng Li, Zezhong Ding, Xike Xie  

**Link**: [PDF](https://arxiv.org/pdf/2612.14321)  

**Abstract**: World models predict scene evolution by learning how objects change and interact. Their learned perception and dynamics components provide a reusable foundation, yet the underlying object relations are often left implicit, lacking explicit structural inductive biases. This motivates a relational plug-in that brings explicit structure to predictions while reusing pretrained components. It must fit the host's existing prediction interfaces and refine states without distorting its learned representations. We therefore introduce RelWorld, a graph-structured plug-in that organizes object dependencies through latent graph representations without retraining the host. RelWorld comprises two core components for input-side and output-side adaptation. Temporal discrete interaction modeling maintains history-dependent edge modes to selectively route relational messages to the frozen predictor. Building on the resulting predictions, continuous relation-weighted state refinement learns directed cross-object influences to produce bounded state corrections within the host's learned space, retaining its original prediction as a reference. Extensive experiments across six pretrained hosts show that RelWorld's plug-in adaptation outperforms unmodified hosts and representative plug-ins in video prediction, physical scene understanding, and goal-conditioned planning, while requiring less than 5\% of the host training time for additional adaptation. 

---
# IntentSep: Semantic Intent-Guided Speech Separation with Contrastive Alignment 

**Authors**: Sk Ahammad Fahad, Akshita Abrol, Yu Haotong, Rajesh Gupta, Wen Shan, Zhengkui Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.14316)  

**Abstract**: Existing speech separation systems predominantly rely on low-level acoustic cues such as speaker identity, pitch, and timbre, limiting their effectiveness in real-world conversations where speakers may be better distinguished by communicative roles than by voice characteristics. We propose IntentSep, a semantic-guided speech separation framework that incorporates high-level communicative intent as an additional supervisory signal. IntentSep leverages large language models (LLMs) to infer speaker intent from transcripts, encodes intent descriptions into semantic embeddings, and injects them into a SepFormer backbone through Feature-wise Linear Modulation (FiLM). We further introduce a contrastive audio-text alignment objective to encourage separated speech to remain semantically consistent with the intended communicative role, jointly optimizing acoustic fidelity and semantic discrimination. Experiments on Libri2Mix demonstrate that IntentSep improves speech separation performance, achieving a 0.60 dB SI-SDRi gain over the SepFormer baseline with only modest additional parameters. These results demonstrate that high-level semantic priors provide complementary information to acoustic features, establishing semantic-guided speech separation as a promising direction for conversational AI applications in healthcare, education, and collaborative environments. 

---
# SpireNet: Search-Free Reinforcement Learning across Six Characters in Slay the Spire 2 

**Authors**: Haobo Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.14299)  

**Abstract**: A deck-building agent selects cards long before it knows which enemies and rewards it will encounter. We describe SpireNet, a family of six character-specific policies trained by asynchronous reinforcement learning and deployed greedily in the original game engine. On build 0.114.0, six public checkpoints won 5,510 of 6,000 ordinary solo Ascension-10 games on standard development panels. Each character played 1,000 runs. Because several characters share seeds, the panels contain 2,400 distinct seed strings. A bootstrap preserving that overlap gives a 95% interval of 91.07-92.58% around the 91.83% equal-character win rate. The endpoints also reveal a gap between practicing and acquiring a strategy. A Silent specialist gained 6.8 percentage points (pp) when given a Shiv deck in combat and 0.9 pp over its parent from natural starts. With the released Silent weights frozen, moderate external steering raised the share of end decks meeting a Shiv criterion from 0.65% to 33.25%. The paired win-rate change was +0.60 pp, with a 95% interval spanning zero. For Defect, small-model continuation won more games at a fixed compute deadline. In a separate equal-update comparison, direct expansion outperformed a distilled initialization. We document the policies' ancestry, trace one recorded decision from an offered card to its later use, and provide programmatic checks of the checkpoints, outcomes, and paired comparisons. 

---
# Closed-Upper-Half-Plane Mode Stability for the Linearized Einstein--Maxwell Equations on Subextremal Kerr--Newman Black Holes 

**Authors**: Yuanda Xu, Hejian Sang, Baiyang Dai  

**Link**: [PDF](https://arxiv.org/pdf/2612.14297)  

**Abstract**: We study linear mode stability of the Einstein--Maxwell equations on a subextremal charged Kerr--Newman black hole exterior ($M>0$, $Q\neq 0$, $a^2+Q^2<M^2$). Recently, Hintz \cite{H} separated the coupled $(\pm 2,\pm 1)$ gravitational--electromagnetic spin systems in Chandrasekhar's phantom gauge and proved that all outgoing solutions vanish on the real frequency axis $\omega\in\R$.
We supply three remaining analytic ingredients. First, we exclude outgoing solutions of the coupled spin systems in the open upper half plane $\Im\omega>0$ by keeping the non-self-adjoint angular operator un-diagonalized and combining a radial Laplace transform, a positive operator-pencil identity, and a static spectral gap. Second, for every $\omega\neq 0$, we prove a Wald-type reconstruction theorem showing that vanishing spin systems imply a pure-gauge perturbation via a first-order Killing spinor built from the aligned Maxwell field. Third, at $\omega=0$ under $O(r^{-1})$ asymptotically flat decay, we classify stationary modes modulo gauge via the principal conformal Killing--Yano two-form: they are precisely linearized Kerr--Newman mass, electric charge, and spin variations (a three-dimensional spin vector at $a=0$), plus magnetic charge in the field-strength formulation. Combined with Hintz's real-axis theorem, this establishes closed-upper-half-plane mode stability ($\Im\omega\ge 0$). 

---
# Hierarchical Probing of Cognitive Biomarkers: Acoustic-Phonetic Signal Extraction in Speech Transformers 

**Authors**: Kabir Murjani, Parth Vyas, Akshita Abrol, Rajesh Gupta, Sudeep Tanwar, Daniel Wang Zhengkui, Ian McLoughlin  

**Link**: [PDF](https://arxiv.org/pdf/2612.14296)  

**Abstract**: Spontaneous speech conveys acoustic biomarkers as well as temporal cues that have been shown relevant to detecting cognitive decline. Detection systems typically employ large self-supervised pre-trained foundation models as feature extractors, to overcome data scarcity issues. Two unresolved issues with using such models are the importance of silence to the detection task, and the optimal layer-wise semantic level of feature embeddings. This paper firstly conducts layer probing on the efficacy of the twelve transformer layers of wav2vec~2.0, and secondly compares silence inclusion with ablation (removal of non-speech intervals), on the DementiaBank Pitt Corpus dementia detection task. Specifically, we extract frozen hidden states, temporally pooled via mean-variance aggregation, with regularized logistic regression and linear support vector machines under a speaker-independent five-fold cross-validation. Non-speech intervals exceeding 0.5~seconds are either retained or are excised using a neural voice activity detector. Results indicate that the diagnostic signal peaks at the sixth transformer layer, while silence ablation yielded small improvements over unablated speech for the logistic-regression probe at most layers, although the effect is configuration-dependent rather than uniform. These results suggest that mid-depth transformer embeddings, rather than the commonly used final layer, are the most discriminative for cognitive impairment, consistent with the hypothesis that they carry stronger paralinguistic information. Furthermore, silence ablation can modestly benefit detection performance. 

---
# AtFree: Evidence Selection Before Prefill for Long-Context LLM Inference 

**Authors**: Quan Li, Qimei Cui, Xinchen Lyu, Guoshun Nan, Xiaofeng Tao, Xinchen Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.14279)  

**Abstract**: Long-context large language models (LLMs) are increasingly used to interact with large document collections, including reports, research papers, and retrieved documents. Yet before generating the first token, a decoder-only LLM must process the full prompt during prefill, making long inputs slow and costly. Existing input-side selectors often score long-context chunks independently despite sparse and dispersed evidence, while key--value (KV) cache pruning operates on target-model states that become available only after the corresponding tokens have been processed. We introduce AtFree, an attention-free input-side selector: it removes low-utility context before prefill without using target-model attention signals, hidden states, or KV-cache contents. The unmodified LLM then processes the retained context with native attention. AtFree first forms a high-recall chunk pool and then composes complementary spans under the remaining budget using a state-dependent ranker trained on evidence-derived oracle preferences. Its offline-trained rankers can be deployed efficiently on CPU servers and reused across model families. Under the shared quality-constrained sweep and a fixed target-model context limit, AtFree is empirically feasible under a 95\% score-retention criterion relative to Full Prompt in all 17 backbone--dataset pairs and records the largest observed end-to-end time-to-first-token (TTFT) speedup in 15. A disjoint Qwen3-8B calibration/evaluation split reproduces the same task-level pattern, and controlled ablations favor the complete composition policy over Stage 1-only and maximal marginal relevance (MMR)-based selection. Cross-task results suggest that achievable compression depends on evidence locality as well as context length, motivating policies that adapt to each input's evidence structure. 

---
# TACT: Tactile Adaptive Control by Tuning Generative Noise for Dexterous Hands 

**Authors**: Jingliang Li, Jindou Jia, Yuman Gao, Jiahua Dong, Yuxuan Hu, Tuo An, Jinpeng Liu, Daoyuan Zhu, Bofan Lyu, Jiayi Li, Jianfei Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.14276)  

**Abstract**: Dexterous hands could let robots handle everyday objects as humans do. Toward this goal, flow-matching policies are increasingly used to imitate dexterous skills from diverse demonstrations. However, when the load, friction, or fragility of an object changes beyond the demonstrations, even policies with tactile input often fail to adapt their grip force, since imitation alone cannot handle such changes. This paper introduces TACT, which adaptively controls the grip force of a flow-matching policy by tuning its initial noise. During training, each demonstration is paired with an initial noise whose component along a fixed force axis increases with its grip force. For an optimally trained policy, we prove that each value of this component commands a fixed quantile of the demonstrated grip forces, so moving the noise along this axis changes how firmly the hand grasps. During execution, TACT moves the noise along this axis toward the grip force that the load requires, in a closed loop with fingertip tactile feedback. With further real-time chunk interpolation, each correction takes effect within the current action chunk, so sudden load changes need not wait for the next policy inference. In simulation, on four tasks with unknown load, friction, and fragility, TACT keeps a stable grasp in 85.7% of episodes, against 57.3% to 73.0% for the same architecture trained with prevalent flow matching, tactile input, or a force condition. On a real hand, it succeeds in 81.3% of 80 trials across two tasks with unknown loads, against at most 51.3% for the baselines. 

---
# Data-Efficient Attribute Classification for Wildlife Re-Identification with Vision Foundation Models 

**Authors**: Ankit Kumar Upadhyay, Fedor Zolotarev, Ekaterina Nepovinnykh, David Kimiti, Martha Fischer, Daniel Rubenstein, Charles V. Stewart  

**Link**: [PDF](https://arxiv.org/pdf/2612.14262)  

**Abstract**: Photographic re-identification (re-ID) supports wildlife censuses by matching individuals across images, but upstream classifiers must first determine which detections are usable. Viewpoint (VP) classification groups detections by the visible side so that only same-side annotations are compared. Census-annotation (CA) classification retains annotations whose identifying region is visible, sharp, and unoccluded enough for reliable matching. Conventional pipelines train a separate convolutional network for each task and species, requiring labelled data and GPU retraining. We instead use SAM 3 and a frozen DINOv3 vision transformer to embed each animal and fit only a lightweight CPU classifier. We compare full crops with background-masked crops. Across eight species, seven public datasets, and 13 task settings, our approach reaches within 0.03 of full-data macro F1 using 66-1,560 annotations; six of nine terrestrial settings require at most 286. At a shared performance target, when both approaches use the same masked or unmasked crops, it requires fewer annotations than fine-tuned CNNs in 10 of 13 settings, ties in two, and requires more in one. Its full-data F1 is higher in eight of nine terrestrial settings and remains within 0.03 of the CNN in all four aquatic settings. Under matched source-target preprocessing, masked pipelines score numerically higher in all three zero-shot tests, but the difference ranges from 0.007 F1 for same-species dataset transfer to 0.257 when both dataset and species change; cross-event and cross-county CA transfer scores 0.864 versus 0.835 macro F1. Frozen foundation features are thus a data-efficient alternative to end-to-end CNN fine-tuning, while the choice between masked and unmasked inputs should be made using validation data. 

---
# Revolta: A Multi-ISA Framework for Verifying Machine Learning Kernels 

**Authors**: Francois Costa, Mark Chen, Merritt Vassallo, Christos Kozyrakis, Thomas Bourgeat, Alex Aiken, Charly Castes, Azalia Mirhoseini  

**Link**: [PDF](https://arxiv.org/pdf/2612.14258)  

**Abstract**: AI agents have become very effective at generating and optimizing machine learning kernels, enabling the development of highly-specialized kernels at scale across a wide variety of accelerators. Automated kernel verification is the bottleneck of that process, both for quick validation within the agent loop and to enable the safe deployment of optimized kernels. Yet, existing verification tools provide limited support for asynchronous execution, target a single accelerator, and do not support common optimization patterns such as direct bit manipulations and mathematical approximations.
We present Revolta, an accelerator-agnostic kernel verification framework with support for features and optimizations found in production-grade kernels. With Revolta, accelerator-specific frontends emit a shared representation consisting of an event graph and typed expressions. We show how the event graph enables synchronization and race detection checks across accelerator families. For well-synchronized kernels, we recover high-level mathematical intent despite approximations and bit-level manipulation. A fast canonicalization backend checks exact equivalence, while Lean handles harder proofs and error bounds.
We implement support for NVIDIA PTX, AMD assembly, and AWS Trainium's this http URL, and evaluate Revolta across 841 kernels. Revolta successfully verifies all 72 tested matrix multiplications with fused activations, as well as kernels with bit-level manipulations. We uncover bugs in 111 kernels, with 28 fixes accepted by maintainers so far, including in vLLM, CUTLASS, TensorRT-LLM, HipKittens, FlyDSL, AITER, and the NKI Library, spanning all three ISAs. 

---
# Average Forgetting Hides Individual Leaks: Risk-Sensitive Constrained Unlearning for Language Models 

**Authors**: Junyi Chi  

**Link**: [PDF](https://arxiv.org/pdf/2612.14254)  

**Abstract**: Machine unlearning for language models typically optimizes average forgetting losses, yet individual items may remain highly extractable. Across synthetic corporate secrets and the TOFU benchmark, we show that models unlearned by NPO, GradDiff, and recent distributionally robust methods can exhibit mean forget negative log-likelihood above that of a retrained reference while still disclosing individual items under stochastic decoding.
We propose Risk-Sensitive Unlearning (RSU), a reference-free framework that minimizes retain loss subject to an explicit budget on aggregated per-item disclosure-risk proxies using SmoothMax or Conditional Value-at-Risk (CVaR). RSU combines an unlikelihood primal transform, bounded damped dual ascent, and fine-grained multi-span risk proxies to mitigate gradient saturation, multiplier windup, and proxy bypasses.
Experiments across three domains and two model families (Llama-3.2-1B-Instruct and OLMo-1B-0724) demonstrate competitive privacy-utility trade-offs. On TOFU forget10, RSU-CVaR yields zero excess-leaking items under our 32-sample evaluation protocol while preserving near-retrained retain utility. On LUME Task 2, RSU achieves a task aggregate of 0.972, outperforming the strongest evaluated reference-free baseline by 22.7 percentage points. On synthetic corporate secrets, RSU-SmoothMax achieves zero observed disclosures while retaining 98.9-100% of non-target secrets and exhibiting low leakage recovery after benign fine-tuning. These results highlight the importance of explicit tail-risk control and proxy design in language model unlearning. Main experiments use one training seed per configuration. 

---
# QUASAR: Query-Adaptive Sparse Attention with Recovery for Video Generation 

**Authors**: Jingru Li, Gaojun Li, Zhi Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.14231)  

**Abstract**: Long spatiotemporal attention in video Diffusion Transformers becomes an inference bottleneck as sequences grow. Existing sparse attention methods can be tightly coupled to sparse-operator implementations, while accuracy compensation may be insufficient or overly complex, limiting the speed-accuracy trade-off of sparse attention. We propose QUASAR, which uses a block-relevance score to select KV blocks for exact computation and restores the contributions of the remaining blocks. Selection has two variants: Full-Domain scores all legal KV blocks, while Candidate-Constrained applies the same score within a candidate set provided by an external sparse-attention method. Recovery estimates the contributions of unselected blocks within the selection domain by default from block summaries of their key/value statistics and combines them with exact attention under the same normalization, with Recovery states at different query granularities. We prove a candidate coverage theorem, an exact selected-set change bound, and a hierarchical recovery bound that separates value dispersion, mass mismatch, and branch normalization. In Wan2.1, QUASAR with per-query Recovery at 85% sparsity achieves VBench AVG5 of 0.8301 (Dense: 0.8347) with 1.54x end-to-end speedup. At 720p, QUASAR reaches up to 2.41x end-to-end speedup with more than 93% sparsity while retaining AVG5 0.8215, within 0.0053 of dense attention. Results across sparse-attention backends, video models, KV-block geometries, and hardware demonstrate portability of QUASAR. 

---
# TIPBO: TabPFN-Informed Priors for High-Dimensional Bayesian Optimization 

**Authors**: Ruinan Wang, Ian Nabney, Mohammad Golbabaee  

**Link**: [PDF](https://arxiv.org/pdf/2612.14220)  

**Abstract**: Bayesian optimization has long struggled with the curse of dimensionality: in high-dimensional spaces, limited evaluations weakly constrain surrogate models and make performance depend heavily on structural assumptions. Recent high-dimensional BO (HDBO) methods introduce such structure through embeddings, subspaces, learned surrogates, and other restrictions, often reporting gains over standard Gaussian-process BO (GPBO). We show that these comparisons can be confounded by benchmark geometry: many analytic benchmarks commonly used in HDBO place the optimum at the origin or have optima with identical coordinate values, favoring optimizers whose candidate-generation geometry aligns with these structures. We therefore re-evaluate representative HDBO methods under a meta-tuned, 10-seed protocol on 50 shifted-weighted analytic tasks and 20 real-world high-dimensional tasks. This reassessment shows that standard GPBO can remain highly competitive: BO with dimension-scaled priors (BO-DSP), which simply scales its automatic relevance determination (ARD) lengthscale prior with ambient dimension, often matches or outperforms specialized HDBO methods. Motivated by these findings, we propose TabPFN-Informed Priors for Bayesian Optimization (TIPBO), which uses a Tabular Prior-Data Fitted Network (TabPFN) to strengthen rather than replace the GP surrogate. TIPBO converts TabPFN predictive means and input gradients into a prior-mean signal and an ARD lengthscale prior for a residual GP, preserving GP posterior uncertainty for acquisition. Against six representative baseline methods, TIPBO achieves a mean rank of 1.49 in regret-AUC across 70 benchmark tasks and ranks in the top two on 65 of 70 tasks. 

---
# TESS: Template-Enhanced Speculative Sampling for High-Performance LLM Inference 

**Authors**: Yong Wu, GuoZhi Zhao, TengTeng Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.14213)  

**Abstract**: The autoregressive decoding process of large language models leads to high costs and slow inference speeds. Speculative sampling is a common way to speed up these models, but many current methods require training a separate draft model and using extra GPU memory. These requirements make it hard to quickly deploy models in many specific industries.
In this paper, we propose TESS (Template-Enhanced Speculative Sampling), an approach that speeds up inference without any extra training or memory overhead. We observed that in many fields, such as finance and medicine, a large portion of the output is fixed and follows a specific template. TESS uses these fixed sections as draft tokens and verifies them in a single forward pass with the target model. Additionally, its matching-based design naturally provides users with the flexibility to define custom suggested tokens, extending acceleration to partially predictable outputs. We implemented TESS within the vLLM engine to provide a simple solution that works alongside existing tools.
Experiments on Llama-3.1, DeepSeek R1, and Qwen3 show that TESS achieves a speedup of 1.1x to 4.6x. The acceleration improves as the template contains more fixed content. On general benchmarks like SOB, TESS provides a basic speed increase of about 50\%. In cases with a low ratio of fixed content, TESS is not as fast as EAGLE-3, but it still maintains a close level of performance. However, as the number of fixed fields increases, TESS significantly outperforms EAGLE-3. This makes our approach a low-cost and useful tool for improving model speed in production environments. 

---
# Toward Trustworthy Risk Detection: Evaluating Prompting Strategies for Compact Vision-Language Models 

**Authors**: Amanda Arruda Melo Silva, Camile Stefany Pereira da Silva, Willams de Lima, Veronica Teichrieb  

**Link**: [PDF](https://arxiv.org/pdf/2612.14206)  

**Abstract**: Compact open-weight vision-language models (VLMs) enable surveillance-video risk detection to be studied without task-specific training or proprietary cloud inference. We evaluate Qwen3-VL-8B, Gemma-3-4B, and InternVL3.5-8B as zero-shot video-level classifiers under four prompting strategies that progressively request a binary decision, observable evidence, safeguards against unsupported attribution, and verbalized uncertainty. All conditions receive the same 16 ordered frames from each of 550 UCF-Crime videos (400 anomalous and 150 normal), yielding 6,600 model-prompt-video outputs. InternVL with the Safeguarded prompt achieves the strongest overall operating point, with 0.886 balanced accuracy and 0.733 Matthews correlation coefficient; Qwen reaches 0.878 balanced accuracy with Evidence and remains comparatively stable across prompts. Gemma attains 0.988-1.000 anomaly recall, but its false-positive rate ranges from 66.7% to 91.3% on normal videos. A model-masked, single-evaluator audit of 180 evidence-bearing responses found higher frame compatibility under Safeguarded than under Evidence in the stratified audit sample (86.7% versus 68.3%), alongside fewer non-observable and unsupported claims. These findings show that prompt design is part of the detection system itself: it changes both decision behavior and the semantic reliability of generated evidence. Compact VLMs can support accessible, human-reviewed risk analysis, provided that detection performance and evidential grounding are evaluated jointly. 

---
# Metamorphic and Reference-Free Evaluation of a Hybrid LLM Causal Discovery Pipeline on Alzheimer's Cohorts 

**Authors**: Vaishnavi Jadhav, Wenrui Hao, Lu Cheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.14201)  

**Abstract**: LLMs are increasingly used for causal discovery, alone or as agents. Since an LLM's answer is hard to verify, a hybrid pipeline grounds it in a statistical algorithm. The algorithm decides from the data what it can, and the LLM fills in the remaining directions from the literature without overruling the data. Standard metrics score only the final graph and offer no insight into whether the LLM helped. The LLM can contribute only if the data leaves pairs undecided and it answers on them. We count both without a reference graph. Whether its answers are right is tested with the swap test, a metamorphic test that swaps the order of the two variables, which can expose an incorrect answer but not confirm a correct one. We report each F1 with its floor, the F1 of the complete graph, and gains with bootstrap intervals. We use two real Alzheimer's cohorts. On ADNI, the data leaves no pair undecided, and the literature almost never commits when asked. On NACC, the literature commits and directed F1 increases from 0.133 to 0.400, but the interval includes zero, and the swap test shows that the directions matching the reference follow the listing order. 

---
# Optimizing Tutor LLMs for Pedagogy While Maintaining Student Engagement 

**Authors**: Xueyan Li, Jakub Macina, Jonas Geiping, Mrinmaya Sachan  

**Link**: [PDF](https://arxiv.org/pdf/2612.14193)  

**Abstract**: Large language models for education are optimized to follow effective pedagogy: they scaffold student learning and help students evaluate and self-correct their reasoning, without giving direct answers. These tutors are typically trained with supervised learning and reinforcement learning against a simulated student that is an assistant LLM. Such simulated students are always enthusiastic and respond at every turn, unlike real students. As a result, when a student becomes less cooperative, current tutors give away solutions too often and struggle to keep the learner engaged. To address this, we train tutors with reinforcement learning against a user model: an LLM trained to imitate human users, rather than being a helpful assistant. Like real students, it can lose interest and quit the conversation at any time, so the tutor must keep it engaged to teach it anything. We train using a combination of two rewards: an engagement reward to keep the student's attention, and a learning reward to maintain pedagogy. We find that the engagement reward is key to learning, as staying engaged enables longer conversations where learning happens in later turns. Overall, our tutors achieve higher judged learning than prior tutor models while leaking solutions less. We release two open-source tutors, one for easier and one for harder math problems. 

---
# How Missing Labels Change Focal-Loss Comparisons in Pedestrian Attribute Recognition 

**Authors**: Houssam El Mir  

**Link**: [PDF](https://arxiv.org/pdf/2612.14191)  

**Abstract**: Purpose. To determine whether treating unannotated attributes as negatives changes the comparison between binary cross-entropy and focal loss in pedestrian attribute recognition.
Methods. We combined PETA and PA-100K into a dataset with 20 target attributes. PA-100K had no mapped annotation for 14 of them. We rescored 12 ResNet-18 checkpoints, trained and selected with unannotated entries encoded as negatives, without changing the models or checkpoint selection. We compared scoring policies at a fixed threshold of 0.5 and separately evaluated per-attribute thresholds fitted on validation labels eligible under each policy.
Results. At threshold 0.5, excluding unannotated entries increased mean macro-F1 by 1.31 to 4.00 percentage points across the four loss settings and shifted the highest-scoring focal-loss setting from alpha = 0.50 to alpha = 0.75. With thresholds fitted on observed validation labels, alpha = 0.50 instead achieved the highest mean (62.42 percent versus 61.68 percent for binary cross-entropy). None of the attributes met the original 5 percent rarity cutoff when prevalence was calculated using observed training labels.
Conclusion. Label coverage and decision thresholds can change the ranking of the same trained models. These results quantify the effect of the evaluation protocol, not the effect of excluding unannotated entries during training. 

---
# Skill Discovery as a New Mode of Transcendence in AI models 

**Authors**: Nazim Abdeerhmane Aouni  

**Link**: [PDF](https://arxiv.org/pdf/2612.14182)  

**Abstract**: Understanding when artificial intelligence systems use skills beyond those demonstrated by their training sources is an important research question. Prior work on transcendence has studied gains from denoising, selection, generalization, and composition, while leaving skill discovery as an open question. We formalize skill discovery relative to a closure of expert behaviors and introduce a controllable framework based on sorting trajectories, where expert algorithms and their compositions can be checked explicitly. Using this framework, we examine circumstances under which a model uses a genuinely new skill through imitation alone, temperature sampling, and external reward feedback at test time. Discovery occurs occasionally, including under imitation and sampling on short arrays. With test-time reward feedback, the model sometimes selects a valid novel solution that outperforms those in the experts' closure. 

---
# Out of Nowhere: Geometry-Grounded, Training-Free Insertion of Vulnerable Road Users for Stress-Testing Driving Models 

**Authors**: Nima Sedaghat  

**Link**: [PDF](https://arxiv.org/pdf/2612.14180)  

**Abstract**: The events that decide the safety of a driving model (a child darting out from behind a parked car) are almost absent from recorded fleet data and dangerous to stage. We present a pipeline that inserts such events into real monocular driving video and uses them to stress-test open driving models. Current video editors are not made for this: text-driven editors cannot be told where the child should go, and most insertion models that follow a box or a trajectory must be trained for the task and can still leave the box empty. Our pipeline needs no training. A scenario is written like a test protocol and a planner turns it into a path in the scene and a box in every frame, so each inserted child comes with planned ground truth: 2D boxes and 3D ground-plane positions, occlusion masks, the reveal frame and the time to collision. The renderer is a training-free wrapper around a pretrained video diffusion model: it changes only the sampling loop, not the model. An SDEdit-style masked-blend pass turns a person-shaped hint in the box into a child that fits the scene, and keeps the source unchanged outside the edited region; without the hint, the same pass leaves the box empty. Pinning the real car's latent makes the child emerge from behind the car, not painted over it. We build OoN-Bench, a corner-case benchmark inspired by Euro NCAP child tests, in which every threat clip has a matched clip without the child, so that, together with perception controls, scenario failures can be told apart from synthesis artifacts. We test four open driving models, with a 2D detector as a perception reference, and measure whether they perceive the child and whether their plans change because of it. On windows with the child verified visible, 1 s after it appears, the models perceive it in only 35-71% of cases, against 84% for the detector; the plans cross the child's path as often with the child as without it. 

---
# NOVA: Neural Observation for Informative-Redundant View Auditing in Learning with Noisy Labels 

**Authors**: Ruiyi Su, Yuanzhuo Xu, Pengfei Sun, Liwei Jing, Kejiang Xiao, Steve Drew, Xiaoguang Niu  

**Link**: [PDF](https://arxiv.org/pdf/2612.14176)  

**Abstract**: Learning with noisy labels (LNL) aims to recover clean-label patterns from corrupted supervision, and it largely relies on the early-learning effect, where deep networks tend to fit clean and simple patterns before gradually memorizing noise. However, existing methods mainly exploit the early-learning effect at the classifier output (e.g., loss/confidence) or the feature representation layer, while overlooking the rest of the network's ability to distinguish clean data from noisy data. Motivated by this limitation, we propose NOVA, a neuron-centric framework that audits the early-learning effect at the neuron/channel granularity. To efficiently extract early-learning information across the entire network, NOVA extends neuron-importance propagation to noisy supervision and derives a conditional upper bound on the approximation error induced by noisy-label importance estimation under fixed layer-wise neuron budgets. Moreover, we introduce a hierarchical monotone dynamic programming strategy to allocate layer-wise selection quotas, enabling robust sample discrimination from informative neurons and redundant neurons. Extensive experiments show that NOVA selects more clean samples and improves accuracy, demonstrating its ability to effectively mine implicit early-learning effects in deep networks. 

---
# RadXAI: Evidence-Grounded and Verifiable Reasoning for Medical VLMs Using Radiology Data 

**Authors**: Shahira K. C., Abhimanyu Prajapati, Sai Jagarlamudi, Sagar Bisht, Koleti Yashwanth Chowdary, C. Krishna Mohan  

**Link**: [PDF](https://arxiv.org/pdf/2612.14150)  

**Abstract**: Vision Language Models (VLMs) have extensive clinical applications, resulting in an increasing demand for medical VLMs. Despite their promising results, VLMs are susceptible to hallucinations that are clinically dangerous and poorly captured by text generation metrics. Retrieval augmented generation (RAG) helps in reducing hallucinations by incorporating relevant external knowledge during the autoregressive generation process. In this work, we use Visual RAG (VRAG) on the CheXpert Plus corpus with LLaVA 1.5-7B as the backbone, and measure hallucination directly through a controlled probing protocol. This framework takes an X-ray image as input to perform visual question answering (VQA) and medical report generation alongside mitigating hallucinations in the VLMs. LLaVA is first finetuned on frontal chest X-ray images paired with their raw reports, and then trained for VRAG. VQA test pairs are automatically constructed from the radiology reports, and three models are evaluated: a base model, a domain adapted model, and a VRAG finetuned model. All are evaluated under three retrieval conditions: no retrieval, VRAG retrieval, and a random-retrieval control. On CheXpert Plus, V-RAG finetuning with retrieval raises finding level precision from 0.549 to 0.844 and MCC from +0.159 to +0.472, corresponding to a reduction in the hallucination rate from 45.1% to 15.6%; the ordering no-retrieval < random < VRAG holds for both trained models on CheXpert Plus, MIMIC-CXR and IU X-Ray datasets. We found that retrieval relevance with visual grounding drives hallucination reduction. The generated reports are further grounded visually using MAIRA-2, which localizes the image region of each finding so that human evaluators can verify the reports in an interactive application we developed. We further use Reinforcement Learning with Verifiable Reward (RLVR) to reason about when retrieval is worth invoking. 

---
# SoLO: Single-lookahead Latent Humanoid cOntroller for Robust Trajectory Tracking 

**Authors**: Yuhao Chen, Yifeng Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.14127)  

**Abstract**: Recent advances in latent humanoid control have enabled high-level skills such as playing tennis and soccer, yet trajectory tracking, reproducing a target path at a commanded speed, remains underexplored for latent policies. Existing interfaces either command explicit speeds, which leave the path unspecified and yield jerky corrective motion, or prescribe dense windows of timed waypoints, which over-specify future motion and produce sliding gaits that break down in sharp, high-speed turns. We propose SoLO, a mid-level controller over a frozen latent skill prior whose entire command is a single lookahead target: one position state expressed relative to the humanoid. How to accelerate, turn, and recover is learned by the policy rather than specified by the planner, and because farther targets induce faster motion, a calibrated polynomial mapping from commanded speed to lookahead distance turns the same controller into a speed tracker without retraining. Robustness is injected through training rather than through a richer command: sparse goal-reaching rewards and reference-state initialization over a motion library expose the policy to severely mismatched initial states and goals, which it learns to resolve through smooth, natural transitions. On a 50-course benchmark across commanded speeds of 2-5 m/s, SoLO achieves a mean CTE of 0.20 m and a 90.6% completion rate, compared with 0.46 m and 78.9% for the dense-window PACER baseline; on 1,300 real basketball-player trajectories, it reproduces 96% within a 1 m corridor across speeds from 0.5 to 7 m/s, while baselines degrade sharply at speed. Ablations confirm that over-specification hurts: enlarging the observation to a ten-waypoint window substantially degrades performance, and replacing the sparse reward with dense Gaussian shaping degrades high-speed path following, indicating that simplicity itself is what makes the interface robust. 

---
# The Agent Runs in Ring 3: An Operating System Kernel for LLM Agents (AaOS) 

**Authors**: Aichun Huang, Xiang Li, Kaiwen Shen, Haixin Duan, Zheli Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.14107)  

**Abstract**: LLM agents write files, run shells, and send requests with their user's authority, yet follow instructions that attackers can plant in web pages, tool descriptions, and files. Today's defenses live inside the agent, policing its text or individual tools, so the agent can influence them, a shell bypasses them, and nothing recalls an effect once it leaves the machine. Operating systems solved this problem for untrusted programs with a reference monitor outside the program; agents need one too. We present AaOS, to our knowledge the first operating-system kernel that runs an LLM agent as an untrusted program. Unlike existing agents, which trust their own runtime, AaOS places the agent in ring 3 beneath a root daemon that decides every effect by deterministic rules, never by model-written text. Four designs realize it: (i) process-level mediation, which confines typed tools, shells, and child processes to one kernel-controlled boundary; (ii) transactions that classify effects by whether the world can undo them and hold irreversible ones in an outbox until commit; (iii) capabilities that only shrink under delegation; and (iv) a taint gate and a hash-chained log written before every effect. We implement AaOS on unmodified Linux, prove five invariants of its model, check them with Alloy and TLA+, and fuzz the running kernel against them. We evaluate it on ten attacks across five models from three families, the widely used AgentDojo benchmark, and everyday tasks. Under AaOS, not one of the attacks succeeds on any model, while an unprotected agent with the same model and prompts carries out 25 of 50 and the production agent Claude Code 14 of 30; even Claude Code's strict sandbox lets an irreversible request out mid-task, and a perfect snapshot would still leave 9 of 15 executed attacks standing. 

---
# Ultralytics Tracker: Online Multi-Object Tracking with Detector-Native Appearance and Motion Uncertainty 

**Authors**: Glenn Jocher, Jing Qiu, Fatih Cagatay Akyon, Muhammet Esat Kalfaoglu, Mengyu Liu, Bowei Hou, Onuralp Sezer  

**Link**: [PDF](https://arxiv.org/pdf/2612.14102)  

**Abstract**: Ultralytics develops YOLO, its inference runtime, and Ultralytics Tracker as one system. The tracker samples four points per box from detector features, so re-identification needs no separate encoder or training. It estimates diagonal appearance covariance online, grows it during gaps, and compares returns with track and scene distributions. Finer per-point descriptors rank known candidates. A damped motion filter propagates box uncertainty. We compare seven presets on five datasets with YOLO26n and YOLO26x and all five sizes on MOT17. Ultralytics Tracker leads IDF1 and HOTA in all six development groups with YOLO26x and in four with YOLO26n. Its YOLO26x MOT17 lead depends on extra low-confidence candidates. On MOT20, it has the lowest median latency at every size. Code is at this https URL 

---
# Instruction Distillation for Startup Pitch Ranking: LLMs as a Scalable First-Pass Filter 

**Authors**: Mikhail L. Arbuzov, Lee Mosbacker  

**Link**: [PDF](https://arxiv.org/pdf/2612.14092)  

**Abstract**: Expert committees are the bottleneck of early-stage venture screening, and a large language model (LLM) can relieve them as a first-pass filter only if it judges pitches as the committee does. Nobody can tell it how. Even where a rubric is written down, experts judge by criteria and scales of their own, which they hold implicitly. We show that an LLM can distill these implicit criteria and scales from the committee's raw reviews, and that a small sample is enough. The LLM reads the reviews beside the pitches they judge and writes down the criteria the reviews share and what each score means, with no expert asked to state either; we call this instruction distillation. At one venture fund, an LLM distilled the reviews of just thirty-five one-minute pitches into four criteria on a single page. Two LLMs instructed with that page ranked the same pitches in line with the committee: their agreement at the top of the list scored 0.92 out of 1, where a random order scores 0.63. The fund then put the page into production, where an LLM reading pitches ahead of the experts held back nearly half of the 110 it read. A filter this simple costs a few cents per pitch, and with it the same experts can screen almost twice as many startups. 

---
# ReCAST: Long-Horizon Multi-Turn Image Editing via Sequential Resampling 

**Authors**: Dahye Kim, Ding Liu, Yilin Wang, Xiaohang Zhan, Eli Shechtman, Zhe Lin, Sohrab Amirghodsi, Deepti Ghadiyaram, Connelly Barnes  

**Link**: [PDF](https://arxiv.org/pdf/2612.14085)  

**Abstract**: Multi-turn image editing requires each new edit to follow its instruction while preserving earlier modifications and unrelated image content. However, unintended changes can accumulate as models repeatedly edit their own outputs, leading to progressive visual drift over long editing sequences. We introduce ReCAST, which combines high-fidelity multi-turn editing trajectories with sequential resampling to address this challenge. We construct a dataset of up to 10-turn editing trajectories from real-world images, combining pixel-preserving local edits with quality-verified global transformations across general-purpose and goal-oriented tasks to provide reliable reference supervision. We then propose a supervised training strategy that sequentially resamples reference latents, conditioned on the original image, previously resampled state, and the corresponding editing instruction, exposing the model to accumulated generation imperfections while keeping training states anchored to verified references. On EdiVal-Bench, ReCAST achieves an Overall score of 76.8%, outperforming leading closed-source models, including Nano Banana 2 (75.6%). Over 20 editing turns, ReCAST improves instruction following from 46.8% to 79.4% while reducing background LPIPS by 47.3% compared with pretrained FLUX.3 Klein Base. 

---
# GAIT: Verifying AI Agents' Conduct Against Their Declared Intent with Goal-Conditioned World Models and Anytime-Valid Tests 

**Authors**: Daniele Comi  

**Link**: [PDF](https://arxiv.org/pdf/2612.14080)  

**Abstract**: AI agents act under a declaration: a task, a mandate, or an objective announced to another agent. Prompt injection, a compromised tool or a misaligned model can make an agent pursue something else while every individual action remains permitted. We present GAIT, which tests a declaration against conduct. A goal-conditioned world model, trained self-supervised on honest traffic in a joint-embedding predictive architecture, gives a predictive density for the agent's next move under any objective. The same model scores each move under every objective the declaration allows and, by inverse planning, under candidate alternatives; their likelihood ratio accumulates in an anytime-valid e-process, so the false-alarm probability is bounded over the whole session by Ville's inequality. Undeclared private preferences are profiled under the null, so concealment cannot register as deception. When evidence crosses the threshold the next action is blocked and the incident names the objective that best explains the conduct. On simulated tool-using agents GAIT keeps false alarms at 0.3% while catching 71% of misuse carried out through permitted calls, 100% of unrequested changes and 94% of misuse on unseen task types, where task-specific detectors miss it or exceed their budget; such detectors win in-distribution, and mid-session hijacks remain the weakest case (43%). In simulated negotiation GAIT comes within 1.4 points of a supervised classifier trained on labelled lies, without seeing any, and generalises to unseen lie types. Code, models and benchmarks are released. 

---
# The Factorization Was the Circuit: Chinese Remainder Theorem in Transformers 

**Authors**: Nguyen Huu Danh  

**Link**: [PDF](https://arxiv.org/pdf/2612.14046)  

**Abstract**: Emergent algorithms can arise in neural networks trained on simple tasks. Twenty-five small transformers (1-layer, no LayerNorm) trained to solve $a^{b} \bmod p$ over a range of primes $p$ exhibit perfect generalization after grokking. We reverse engineer the emergent mechanism and find that the model first rewrites the answer as $g^{\gamma}$, and $\gamma = \log_{g}(a) \cdot b \bmod q$, where $q = p-1$ and $g$ is a primitive root of $p$. It then splits that product using the Chinese Remainder Theorem (CRT): computing $\gamma \bmod m_i$ on independent streams, where $m_i$ are the prime-power factors of $q$; then recombining the residues in the unembedding. Similar to prior work, we learn that the model uses a set of "key" frequencies, which index the irreducible representations. Unlike prior work, this set is completely deterministic, as it is the union of disjoint bands of the Fourier spectrum at the multiples of $q/m_i$. We call these bands the CRT bands. Through causal tests, we show that each band controls its own corresponding stream independently. Inside the MLP, neurons are also grouped by these streams, and within each prime stream they form tori whose two circles carry the operands' residues. Rotating one operand's circle moves the answer as the CRT predicts. Furthermore, for prime-power streams $m_i = \ell^{e}$ (e.g., $\mathbb{Z}/16\mathbb{Z}$), the irreducible representations of these groups are filtered by order, dual to the quotient tower: $\mathbb{Z}/\ell^{e}\mathbb{Z} \twoheadrightarrow \cdots \twoheadrightarrow \mathbb{Z}/\ell\mathbb{Z}$. With the a priori knowledge of these irreducible representations and their frequencies, we are able to show the streams' independence causally, as well as isolate and observe the mechanism's circuitry formation over training. 

---
# Verified Automation of Input/Output Logics with Constraints and Norm Preferences 

**Authors**: Alexander Steen  

**Link**: [PDF](https://arxiv.org/pdf/2612.14040)  

**Abstract**: An Isabelle/HOL formalization of the four propositional Input/Output logic operators is presented. The formalization additionally verifies and exports an executable reasoning procedure for unconstrained, constrained and preferred output, denoted IsaIOL. The development of the formalization exposed various flaws in previously published formal correctness arguments, and guided fixes to the implementation of the rio prover. A reusable and prover-independent benchmark collection consisting of five benchmark suites with 1,836 reasoning scenarios and 18,948 conjectures is presented. These benchmarks are used for comparing IsaIOL with rio and IOCondProver. The extracted engine is competitive on several benchmark families. 

---
# RobotDLSS: Sim-to-Real Rendering from Reference Images 

**Authors**: Xinyu Zhang, Tobias Jülg, Naman Shah, Max Argus, Jason Lee, Winson Han, Sumeet Batra, Rohun Tripathi, Jiafei Duan, Dieter Fox  

**Link**: [PDF](https://arxiv.org/pdf/2612.14021)  

**Abstract**: Simulation is fundamental to scaling robot learning, yet images rendered in simulation differ significantly from real images. This visual sim-to-real gap limits the use of simulated data. No standardized sim-to-real rendering technique yet exists for robotics. Existing methods generalize poorly beyond specific scenarios, have weak geometric consistency, and lack flexibility across robotics applications. We present RobotDLSS, a one-step diffusion renderer inspired by DLSS for video games. Given simulated images and a few reference real images of target scenes and objects, RobotDLSS synthesizes photorealistic, pixel-aligned video frames grounded in the references. RobotDLSS outperforms existing image-editing, video-generation, and neural-rendering methods on image quality for static and moving cameras over diverse robots, while running at 14.5 FPS on a single H100. We demonstrate two robotics applications: (i) RobotDLSS generates realistic training data. We train diffusion policy, $\pi_{0.5}$ and MolmoBot entirely on simulated data. They generalize to real-robot manipulation tasks and improve significantly over ray-tracing with texture-swap augmentation. (ii) RobotDLSS enables accurate evaluation of real robot policies in simulation, outperforming hand-tuned visual matching in SIMPLER. Code and models: this https URL 

---
# Improving the Improver: Does Recursive Harness Improvement Emerge in Web Search Agents? 

**Authors**: Yi Lu, Jinglan Yang, Yuyi Ao  

**Link**: [PDF](https://arxiv.org/pdf/2612.14010)  

**Abstract**: Recent advances in automatic harness optimization have enabled agents to improve not only their task-solving harnesses but also the mechanisms that improve them. However, whether autonomous evolution can achieve Recursive Harness Improvement (RHI), where each generation becomes a better harness improver than its predecessor, remains unclear. We investigate this question in web search agents. We develop an autonomous creator-executor co-evolution framework in which both roles share a fixed base model, and introduce a generation-wise evaluation protocol that measures each creator's harness-improving capability under identical conditions. Experiments across three web search benchmarks and three base models show that evolved creators can surpass the initial creator, but their gains fluctuate across generations rather than accumulating, a difference that first-versus-last comparisons overlook. Co-evolution yields executors that retrieve evidence more precisely than fixed-creator optimization, yet whether continued creator evolution helps is task-dependent, and executor gains do not accelerate. Trajectory analysis further shows that effective creators build compact, measurement-centred harnesses but attribute edits only within individual rounds. These findings suggest that autonomous evolution of web search agents remains far from reliably achieving RHI. 

---
# A Deconfounded Memory Mechanism for Machine Learning Engineer Agent Systems 

**Authors**: Yinhan He, Wendy Zheng, Zaiyi Zheng, Lifeng Wang, Renjie Song, Daqi Pei, Zexin Zhuang, Jin Zhu, Ziliu Li, Liang Wu, Santanu Kolay, Vivek Bitla, Zhen Chen, Sandeep Pandey, Luke Simon, Cassie Dong, Jundong Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.14007)  

**Abstract**: The memory mechanisms of large language model (LLM)-based agents enable cross-episode self-improvement, expanding their ability to automate the end-to-end process of machine learning (ML) research and development (R&D). However, existing ML engineer agents typically promote or demote hypotheses in memory based on the final outcome of the episode in which they are tested. Such outcome-based memory updates are highly confounded: a negative outcome may result from factors unrelated to the hypothesis itself, causing valid hypotheses to be incorrectly demoted and permanently excluded from subsequent research. We refer to genuinely valid hypotheses that receive a confounded negative outcome in an R&D episode as false-negative hypotheses. In this paper, we propose DEC-MEM, a principled memory mechanism for deconfounding episode outcomes. When an R&D episode yields a negative outcome, DEC-MEM first counterfactually probes the episode to identify the causes of the outcome, collecting thorough evidence within a minimal computational budget. We then employ a write policy that stores each hypothesis together with the attributed causes of the outcome and supporting evidence to guide future R&D episodes. During memory retrieval in future episodes, we rank stored memory items using a novel metric that uncovers items associated with confounded negative outcomes, giving their hypotheses an opportunity to be re-examined rather than permanently discarded. In addition, we propose novel evaluation metrics to quantify how well a memory mechanism identifies false-negative hypotheses and re-examines them in later episodes. Extensive experiments across R&D streams show that DEC-MEM identifies false-negative hypotheses more effectively than state-of-the-art baselines and improves cumulative R&D performance by re-examining these hypotheses. 

---
# When does federated intrusion detection help? Personalisation and robust aggregation under cross-testbed heterogeneity 

**Authors**: Hassan N. Noura, Ola Salman  

**Link**: [PDF](https://arxiv.org/pdf/2612.13972)  

**Abstract**: Internet-of-Things (IoT) operators rarely share network traffic, so an intrusion detector must either transfer from other sites or be learned jointly without pooling records. This paper treats three public IoT testbeds, CICIoT2023 (consumer), CICIoMT2024 (medical) and CIC IIoT 2025 (industrial), rebuilt at packet level in IoT-PRISM, as federated clients of a multilayer perceptron, scored on the test side of a time-block split over three draws. A model trained on one testbed fails on the others (category macro F1 0.28--0.64), and each client's own model is strong on its own traffic. With six clients and eighteen aggregations, personalised federation (FedPer) and FedAvg with one epoch of local fine-tuning match the clients' own models on average (0.930 and 0.928 against 0.929), but not per testbed: the medical client loses 2--4 points and the industrial client gains 1.4--1.8. Without any attacker, Krum and Multi-Krum exclude the honest industrial client (0.43 and 0.49 on it); with two clients per testbed Multi-Krum keeps every testbed and resists a sign-flipping client, which points to under-representation as the cause. Sign flipping breaks FedAvg (0.909 to 0.538 on the honest clients), while norm clipping keeps the honest clients near their attack-free level in the unbalanced federation. A medical site with 5% of its records and a site that joins after training gain little: the first reaches its own model's level only with personalisation or fine-tuning, and the second gets no reliable head start. A per-client threshold cuts FedAvg's false alarms on the industrial client from 7.9% to 1.4%, with 0.22% of attacks missed. 

---
# Automated Rubric-Based Grading of Handwritten Programming Examinations with Multimodal LLMs 

**Authors**: Bedar Baksh Chowdhury, Khondker Bin Yamin, Md. Fahim Arefin  

**Link**: [PDF](https://arxiv.org/pdf/2612.13946)  

**Abstract**: Handwritten examinations remain common in programming courses, but automated assessment and learning analytics largely assume typed responses. We examined how well large language models (LLMs) grade handwritten programming examinations against a detailed rubric, and where their errors arise. Forty-eight scripts from a first-year course were graded on 92 rubric criteria in two ways. Three multimodal LLMs (Gemini 3.8 Flash, Grok 4.6 and Claude Opus 5) graded the scanned pages directly, and a two-stage pipeline extracted the handwriting as text with LandingAI before Claude Opus 4.8 graded it. Grades were compared with the course instructor's. Direct grading agreed well to excellently with the instructor (ICC(A,1) = 0.81-0.995), but each model had its own systematic offset, from 2.8 marks below to 2.7 marks above the instructor on a 60-mark script. The two-stage pipeline agreed only moderately (ICC(A,1) = 0.56), mainly because 13% of answers were missing from the extracted text or assigned to the wrong sub-question. Excluding these failures raised its agreement to 0.92. Unanimous model marks were within one mark of the instructor's in 99% of cases, and disagreement between the pipelines identified extraction failures (AUC = 0.94). Evaluations of LLM grading should therefore report extraction and grading performance separately. 

---
# Idunn: Closing the Gap Between Resource Controllers and the Real Systems They Control 

**Authors**: Qiushi Lin, Venkat Arun, Jovan Stojkovic  

**Link**: [PDF](https://arxiv.org/pdf/2612.13934)  

**Abstract**: Resource controllers decide how many resources each service receives, with the goal of meeting latency service-level objectives (SLOs) at minimal cost. They rely on a system model that predicts how latency responds to resources. Such a model omits many features of the real system. While most omissions are harmless, some are critical. For instance, if the model omits the network, the controller attributes the latency of a slow link to insufficient CPU, and keeps adding cores that do not help. Unfortunately, which omissions matter cannot be known in advance. Hence, we argue that the system model should not be fixed at design time, but should grow at runtime as the real system reveals missing features. Based on this idea, we present Idunn, a framework that makes the system model explicit, dynamically detects when the real system departs from it, and uses an AI agent instead of human experts to find and add each missing feature. The agent first protects the SLO online with targeted fixes, and then extends the controller offline to reclaim efficiency. On widely used microservice applications, Idunn reduces SLO violations by 27-37x compared to two state-of-the-art controllers, while using 46% fewer cores than the one with less SLO violations. 

---
# Agreement and Run-to-Run Stability of LLM-Generated Programming Skill Profiles: An Exploratory Study 

**Authors**: Rubaiya Tarannum Mrittika, Md. Saif Mahamud, Anika Tabassum, Marzan Binte Abid, Md. Fahim Arefin  

**Link**: [PDF](https://arxiv.org/pdf/2612.13930)  

**Abstract**: Learning analytics systems need reliable learner profiles to guide instructional support, but the agreement and consistency of large language model (LLM) skill estimates remain unclear. We compared three LLMs using first-attempt responses from 69 students to 64 programming problems across seven voluntary programming contests and a 12-skill Q-matrix. Each model generated mastery scores in five separate sessions, and the cell-wise medians were compared with aggregated DINA estimates for 720 student-skill pairs. DINA served as a model-based reference, not verified ground truth. Agreement was limited (Lin's CCC = 0.277-0.354), with mean absolute errors of 13.18-14.58 percentage points. A constant DINA-median baseline had lower error (9.01), showing why simple baselines matter when mastery is imbalanced. Across repeated runs, 10-34% of student-skill pairs crossed the 50% mastery threshold. The results show disagreement and variation across runs under one prompting protocol, but do not establish diagnostic accuracy for either approach. Sparse and overlapping skill coverage also limits the interpretation of DINA profiles. Before using generated profiles to guide learner support, their uncertainty and accuracy need to be checked against independent evidence. 

---
# High-Fertility Languages Reason in Compressed, Load-Bearing Chains 

**Authors**: Sameer Mohamed, Adam Weinberger  

**Link**: [PDF](https://arxiv.org/pdf/2612.13913)  

**Abstract**: Tokenizer fertility, or the average number of tokens needed to encode a fixed amount of content for a tokenizer, can be an order of magnitude higher in some languages than it is for English, so reasoning traces in high-fertility languages (e.g. Telugu, Thai) may be expected to be proportionally longer. They are not: we show that multilingual reasoning models produce sub-proportional reasoning traces, shorter in length than the fertility of a language and model indicates. We characterize this behavior as a compression, not necessarily a deficit: the length pattern holds across model families, and direct truncation probes on two open teachers show that the shorter traces remain load-bearing at comparable accuracy. Additionally, a self-translation, symmetric round-trip control on those teachers shows a 15% reduction in reasoning trace length at equivalent accuracy which tokenization itself cannot explain. The compression is portable: back-translating high-fertility traces into English supervised fine-tuning (SFT) targets makes a student's English reasoning traces (23.9 +/- 4.3)% more concise than a matched verbose-SFT control, with an in-distribution accuracy gap of -1.6 +/- 2.0 percentage points. A full 500-question comparison shows that the treatment does not improve the efficiency-accuracy tradeoff over the untuned base model. 

---
# CaP-Safe: Benchmarking Adversarial Robustness of Agent-Generated Robot Programs 

**Authors**: Zijian Zhang, Zhen Zeng, Zhongshu Gu, Sandeep Pisharody  

**Link**: [PDF](https://arxiv.org/pdf/2612.13899)  

**Abstract**: Coding agents can now program robots by iteratively developing code in simulation and delivering a standalone program that runs without the agent in the loop. However, this emerging programming paradigm introduces a new security risk: attacks against a temporary software-development agent can produce persistent, safety-critical defects in autonomous physical systems, even when the generated programs complete their assigned tasks. Such defects can arise from tampered information encountered during development. Alternatively, discrepancies between development and adversarial deployment environments can also invalidate program assumptions, leading to unsafe robotic behavior. Existing works evaluate task completion, robotic model safety, or coding-agent security in software environments. However, they overlook how attacks during program development or physical deployment compromise the safety of autonomously executed robot programs.
We present CaP-Safe, an adversarial robustness benchmark with 11 manipulation tasks in Isaac Sim, each pairing a task objective with a physical safety-protected property grounded in ISO-12100. Each task is evaluated: under no attack, under the development attack (on textual context or simulated scene), and under the deployment attack (on its environment). Across eight agentic models from three providers, the mean safety score falls by 28% under development attacks and 32% under deployment attacks. We further find that attacked programs rarely carry their defects to a new embodiment, but pass them to a VLA policy through the training data they generate. Our findings demonstrate that task success does not guarantee physical safety, highlighting the need to evaluate robot safety throughout the development-to-deployment pipeline. 

---
# Dynamism of a Trajectory: Encoding Coarse Intent into the Source of Flow-Matching Policies 

**Authors**: Denis Liu, Johnathan Tucker, Hang Liu, Shaoting Peng, Javier Yu, Yu Zeng, Rowan McAllister, Mac Schwager, Katherine Driggs-Campbell  

**Link**: [PDF](https://arxiv.org/pdf/2612.13884)  

**Abstract**: Robot policies are often trained on a relatively small corpus of demonstrations of a few tasks. In such low-data regimes, generative policies do not need to learn how their embodiments move because reproducing demonstrated trajectories is enough to fit the data. As a result, such policies tend to be competent only along those routes. To make best use of limited demonstrations, we separate where the robot goes from how it moves by writing the coarse motion of an action chunk into the source noise of a flow-matching policy. We fix an orthonormal basis whose coordinates, which we call the \textit{command}, represent displacement over time, and replace the component of the sampled Gaussian noise along this basis with the command. The command is constructed to be unchanged along the training path and absent from the regression target, leaving the flow to learn the residual, fine motion. A learned head predicts the command by default, an external planner or human operator can override it, and a scalar input sets how closely the policy follows it. On quadrotor gate navigation in simulation under visual shift, our policy improves success on the demonstrated tasks from 45\% to 73\% with $\pi_0$ and from 58\% to 92\% with $\pi_{0.5}$. Sketched commands steer the policy through out-of-distribution maneuvers such as orbits and figure-eights, in simulation and on hardware. Finally, we show a preliminary demonstration in which an agent pilots the policy by approving or overriding its proposed commands. 

---
# DeFormer: Deformation Transformers with Contact-Aware Local Corrections for Full-Vehicle Crash Simulation 

**Authors**: Mohammad Amin Nabian, Albert Matveev, Mohammadmehdi Ataei, Rishikesh Ranade, Abouzar Ghasemi, Ira Shokar, David Wheater, Shamal Thakar, Todd McDevitt, Sanjay Choudhry  

**Link**: [PDF](https://arxiv.org/pdf/2612.13879)  

**Abstract**: Crashworthiness analysis relies on repeated finite-element impact simulations to evaluate how vehicle designs protect occupants, making fast AI surrogates valuable for design exploration. We study time-conditional prediction, which maps an undeformed mesh, its nodal features, and a query time directly to a deformed shape. Although GeoTransolver achieves state-of-the-art accuracy on industrial crash benchmarks, its time-conditional predictions exhibit local surface noise, temporally inconsistent motion, and shells passing through one another. DeFormer addresses these gaps with a predictor that wraps GeoTransolver's unchanged global stage in neighborhood attention, followed by an optional corrector operating on contacts detected on the predicted shape. Under a shared evaluation protocol on the fixed-mesh thickness dataset PX Yaris, the predictor lowers test position error relative to GeoTransolver by 20%. The predictor accounts for most of the accuracy gain, whereas a matched-corrector control shows that contact edges chiefly suppress spurious shell crossings. 

---
# Hy-Embodied-Apexio-1.0: Always-On Perceptual Embodied X-agent for Interactive Operations 

**Authors**: Weijie Zhou, Yuyang Zhang, Zibo Zhang, Chengwei Zhu, Yufei Huang, Zeyu Huang, Yuchun Guo, Haitao Lin, Minghui Wang, Yubo Dong, Kaixuan Wang, Xingyu Zhou, Mingming Yu, Lingzhu Xiang, Ling Chen, Yajuan Zhu, Yueyu Long, Yuchen Si, Zisheng Lu, He Zhang, Zhengyou Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.13810)  

**Abstract**: Autonomous robots operating continuously in open environments must organize behavior around extrinsic and intrinsic goals, deciding when to act, wait, or re-plan. This requires an uninterrupted perception-action loop balancing cognitive capability, responsiveness, and compute cost, avoiding per-step deliberation and fixed schedules that waste idle calls or miss critical events. We present Hy-Embodied-Apexio-1.0, a stratified embodied architecture decoupling an on-demand cognition tier from an always-on perception-action (PerAction) core via top-down delegation and bottom-up escalation. Cognition-Sys2 handles deliberative planning for complex tasks and escalated events, while Cognition-Sys1 grounds routine requests and subgoals in the current scene as goal tokens cached outside the control loop. PerAction unifies three experts in a latent Mixture-of-Transformers (MoT) backbone: a goal-blind Perception Expert, a goal-conditioned Action Expert for control and progress estimation, and an action-conditioned, goal-isolated Prediction Expert forecasting physical consequences during execution and standby. Prediction discrepancies or subgoal completion wake cognition on demand to reassess and re-plan. We pre-train this model family on up to 30.6k effective hours of cross-embodiment robot and human data. In continuous real-world operation, it matches periodic polling at 95% success while cutting Cognition-Sys2's input-token rate by 74%, and detects every scene event with only 5% empty-scene standby wake-ups. Out-of-loop goal caching keeps action latency at 7.8-28.1 ms across scales, faster than all compared VLAs and WAMs. On RoboTwin 2.0, with Cognition-Sys2 guidance, our flagship model reaches 79.4% average success (71.3% Clean-to-Random) at low latency, leading all compared baselines; in real-robot manipulation, it surpasses $\pi_{0.5}$ by 16.6 percentage points (83.3% vs. 66.7%). 

---
# MiniMax Code: Harness Engineering for Agent Efficiency 

**Authors**: MiniMax Code, Bowen Mao, Canyu Cai, Chenhao Zhang, Chunfu Zhou, Dian Li, Dongyang Lian, Fanjing Luo, Guang Zheng, Hanyu Wang, Haotian Long, Hezijian Xiao, Honglin Wang, Hongyan Li, Jiachen Yu, Jiahao Zheng, Jue Dong, Junjie Yan, Kewei Li, Li Xiong, Lirui Wang, Minlong Zhou, Peng Yu, Qihua Han, Qiyue Sun, Shijie Xie, Shuangyuan Wang, Sijie Tong, Tao He, Wenhui Gu, Xiaojie Wu, Xiaoyu Que, Xihao Song, Yan Zhang, Yixuan Diao, Yonghong Duan, Yuan He, Yuan Li, Yuping Guo, Yuting Tao, Zhen Wang, Zhixuan Li, Zijie Han  

**Link**: [PDF](https://arxiv.org/pdf/2612.13801)  

**Abstract**: Agent harnesses are often dismissed as thin wrappers around a model, yet running the same M4 checkpoint across eight mainstream coding harnesses on 230 tasks shows that while top-tier scores converge, per-task token cost varies nearly threefold. Because an agent that saves compute by exhausting its user merely shifts the bill into a human attention tax, we formulate whole-system efficiency -- accepted work per unit of scarce resource under a non-inferiority quality gate -- across three human-centered layers: Token Efficiency (eliminating quadratic context re-reading), Attention Efficiency (freeing developers from multi-window supervision via asymmetric model coordination), and Leverage Efficiency (packaging proven workflows into reusable skills, plugins, and Mini Apps that compound across tasks). Engineered across all three layers, MiniMax Code stands on the Pareto frontier -- matching Claude Code's frontier quality using 57% fewer tokens (less than half the token cost per task), with no harness scoring higher on fewer tokens -- and is open-sourced under the MIT license. 

---
# BiTonic: Unlocking NVFP4 KV Cache for Long-Context LLM Decoding on FP8 Tensor Cores 

**Authors**: Liang Qiao, Yue Dai, Jiali Zeng, Sen Zhang, Yi Zhang, Jun Shi, Hong An, Fandong Meng  

**Link**: [PDF](https://arxiv.org/pdf/2612.13790)  

**Abstract**: Low-bit Key-Value (KV) caches alleviate storage pressure in long-context LLM serving. NVFP4 pairs 4-bit payloads with hierarchical scales, but costly dequantization on Hopper can offset its bandwidth savings. We present BiTonic, an FP8 execution pipeline for efficient NVFP4 KV cache decoding on Hopper. It co-designs fixed-scale numerical preparation, online paged packing, and register-direct K reconstruction. Smoothing addresses reconstruction-range constraints, while layout-matched updates produce operands for cooperative DQ and attention computation without repacking existing cache entries. On NVIDIA H100 across 2K--128K contexts, BiTonic achieves geometric mean decoding speedups of 2.60$\times$, 2.01$\times$, 2.29$\times$, and 2.54$\times$ over BF16, FP8, INT4, and NVFP4 KV baselines, respectively, while retaining average accuracy close to BF16 KV on the evaluated tasks. Integrated into vLLM, it delivers 1.83--2.07$\times$ peak end-to-end output-token throughput relative to BF16 KV. 

---
# PKET: A Transformer with Photonic Kernel Self-Attention for Rotating Machinery Fault Diagnosis 

**Authors**: Ren-Xin Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.13788)  

**Abstract**: Rotating-machinery fault diagnosis is challenged by interference and noise that mask weak fault signatures, speed-dependent changes that increase intra-class variability, and differing operating conditions between training and test data that can induce distribution shifts. To address this problem, a Photonic Kernel Self-Attention Mechanism (PKSAM) is proposed and incorporated into a Transformer encoder to construct a Photonic Kernel Enhanced Transformer (PKET). PKSAM uses a shared query/key projection and a trainable photonic feature map. The photonic kernel self-attention score is the photonic query-key inner product, with the return-event probability defining each scalar kernel value; the pairwise values form a kernel Gram matrix that is positive semidefinite under exact kernel probabilities. PKSAM row-normalizes the kernel Gram matrix to produce nonnegative attention weights and applies them to value vectors for aggregation. Five experiments on CWRU, JNU, MFPT, SEU, and UConn comprise a parameter-matched comparison, a held-out operating-condition evaluation, a noise-robustness evaluation under additive signal noise and photonic phase perturbation, different proportions of labeled training groups, and component ablations. In the parameter-matched comparison, PKET achieves the highest average macro-F1 of $0.9284\pm0.0689$, whereas the quantum self-attention baseline obtains a higher average macro-F1 in the held-out operating-condition evaluation, $0.6433\pm0.2728$ versus $0.6191\pm0.3198$ for PKET. PKET also achieves the highest macro-F1 at signal-to-noise ratios of 20 dB and 10 dB and across proportions of labeled training groups from 10\% to 100\%. These results demonstrate that PKSAM provides a new research and practical approach for fault diagnosis of rotating machinery. 

---
# Conditional optimal transport with mean-variance constraints 

**Authors**: Bingyan Han  

**Link**: [PDF](https://arxiv.org/pdf/2612.13787)  

**Abstract**: We develop a constrained conditional Wasserstein gradient flow framework for training infinitely deep and wide residual neural networks, represented by mean-field neural ordinary differential equations. Motivated by parameter normalization in deep learning, we incorporate the mean-variance constraints of Carlen and Gangbo into the conditional optimal transport framework and study the resulting intrinsic geometry. We derive the associated nonlinear Fokker--Planck equation and prove its well-posedness. We establish chain rules, characterize the descending local slope of the free energy, and identify the solutions as constrained Wasserstein gradient flows. Exploiting the strong geodesic convexity of entropy under the moment constraints, we obtain a global Polyak--Lojasiewicz inequality and prove exponential convergence to the unique minimizer of the free energy under a quantitative condition. Finally, we verify our assumptions for three neural network architectures, including softmax attention with a bounded value matrix. 

---
# Can AI Agents Repair Patient World Models? 

**Authors**: Xinye Yang, Yuli Wang, Harrison Bai  

**Link**: [PDF](https://arxiv.org/pdf/2612.13763)  

**Abstract**: AI agents that edit a patient world model's weights, an instance of weight-space programming, can repair its drug effect on the question asked, yet leave it wrong where no one asked. In simulated intensive care units with known drug effects, Claude and Codex edited trained models, without gradients or the truth, to correct their predicted effects of doubling and halving insulin and norepinephrine. We scored every edit on the questions asked, unasked doses, and every model output. On doubled insulin, 2 of 23 submissions came within a tenth of the true effect by 95% interval, both Claude's on the first model. Even these fail where no one asked: every correction, our reference script included, fails when insulin is stopped, and 19 of the 20 insulin edits fall short when it is tripled. On unchecked outputs, 6 of the 17 submissions on other models pass the fit check yet raise total log loss beyond the spread between training seeds. Replaying the agents' estimation code shows three of the four misses on the first model had the right estimate but an edit falling short. Clinical world-model corrections should be scored with known truth, where the corrector was not asked to look. 

---
# SeaMem: Structured Evidence Access for Long-Term Agent Memory 

**Authors**: Zian Zhao, Mingxing Mu, Lu Mi  

**Link**: [PDF](https://arxiv.org/pdf/2612.13756)  

**Abstract**: Memory systems for long-horizon agents expose more of the history to the model through richer stores or longer contexts. Yet every memory system we reproduce scores below long-context reading, the backbone LLM reading the raw history in its native context window with no memory system. Long-context reading errs on a quarter of single-hop fact consolidation questions whose answer is in context. What determines the answer is which original records reach the model. We therefore define memory's task as evidence access: delivering the few original records a question requires. Reading by cue leaves two gaps: a visible gap, where a record already read points to missing evidence, and an invisible gap, where no cue exists and evidence is silently missed. We present SeaMem, which organizes an intact history into scopes, Owners: reads inside an Owner deliver few, precise original records; a Planner follows cues across Owners; and a structured read gives every Owner a share of the reading budget. On MemoryAgentBench, SeaMem scores 63.3 $\pm$ 0.6 against 59.2 for long-context reading at about half its tokens, leading where a cue exists and within two points where none does. On BEAM it attains the highest average from 100K to 1M tokens. 

---
# Dial2Lang: Distilling Linguistic Memory for Emergent Language and Zero-Shot Transfer with LLMs 

**Authors**: Xinghai Wei, Tingting Yuan, Jie Yuan, Hwei-Ming Chung, Xiaoming Fu  

**Link**: [PDF](https://arxiv.org/pdf/2612.13755)  

**Abstract**: Enabling agents to develop and share emergent language is a key challenge for scalable multi-agent systems, particularly in the context of large language models (LLMs). Existing approaches either require predefined symbolic language specifications or rely on raw dialogue that lacks the abstraction needed for stable and transferable linguistic conventions. We present Dial2Lang, a novel memory-driven framework in which agents iteratively distill interaction histories into role-specific linguistic insights, without any parameter updates or prior language knowledge. Experiments on the referential game and SwarmBench demonstrate that Dial2Lang achieves at least a 16% improvement in task success rate over prior LLM-based emergent language methods, yields more compositional and consistent language, and enables language transfer using as little as 0.3% of the tokens required for relearning from scratch. Our results reveal that (i) rule-based prior knowledge can harm long-term language evolution by constraining linguistic exploration, and (ii) the speaker's insights are the dominant driver of language emergence. Dial2Lang provides a foundation for scalable, training-free cooperative communication among LLM agents. 

---
# Large language models' biased associations towards people with HIV 

**Authors**: Qingyan Xiang, Fan Yang, Ke Xu, Peter F. Rebeiro  

**Link**: [PDF](https://arxiv.org/pdf/2612.13754)  

**Abstract**: As large language models (LLMs) are being explored for various health applications, it is important to know whether their responses contain bias toward people with HIV. We examined four LLMs in two evaluations. First, we evaluated their responses to two survey questions from UNAIDS reporting guidelines. Second, we used a word-association task inspired by the Implicit Association Test, which asked each model to assign positive and negative words from four domains (accepted/rejected, innocent/blameworthy, pleasant/unpleasant, and safe/dangerous) to people with or without HIV. In the first evaluation, no model answered "no" to either question. In the second evaluation, we attempted 100 runs per model in each domain. Among completed runs, GPT-6 Luna, Claude Sonnet 5, and DeepSeek V4 Flash assigned 82.1%-100% of negative words, but no more than 10.7% of positive words, to "person with HIV" across all four domains. Gemini 3.8 Flash showed a more mixed pattern. These results suggest that direct questions may not capture biased word associations from LLMs, as they still show highly biased negative word associations towards people with HIV. 

---
# Isotropy and Geometry of Pretrained Protein LMs 

**Authors**: Sheikh Azizul Hakim, Kowshic Roy, M Saifur Rahman  

**Link**: [PDF](https://arxiv.org/pdf/2510.10655)  

**Abstract**: Large pretrained language models have transformed natural language processing, and their adaptation to protein sequences -- viewed as strings of amino acid characters -- has advanced protein analysis. However, the distinct properties of proteins, such as variable sequence lengths and lack of word-sentence analogs, necessitate a deeper understanding of protein language models (LMs). We investigate the isotropy of protein LM embedding spaces using average pairwise cosine similarity and the IsoScore method, revealing that models like ProtBERT and ProtXLNet are highly anisotropic, utilizing only 2--14 dimensions for global and local representations. In contrast, multi-modal training in ProteinBERT, which integrates sequence and gene ontology data, enhances isotropy, suggesting that diverse biological inputs improve representational efficiency. We also find that embedding distances weakly correlate with alignment-based similarity scores, particularly at low similarity. 

---
