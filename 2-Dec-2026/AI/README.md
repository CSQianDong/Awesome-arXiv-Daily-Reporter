# Knowing Where Is Not Enough: Evaluating Multimodal Evidence Acquisition in Search Agents 

**Authors**: John Lau, Ziheng Tan, Chenyu Lu, Sing Wing Shu, Ben Fei, Qiushi Sun, Hao Zhu, Qifeng Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.02456)  

**Abstract**: Agentic search enables agents to discover relevant sources and acquire evidence to support reasoning, planning, and decision-making. End-to-end evaluations combine these abilities, making failures after source discovery difficult to diagnose. As such, we introduce InSite-Bench, comprising 802 tasks across 145 real-world websites. Each task specifies a starting URL and source boundary for studying evidence acquisition within a site. We measure task success across representative large language models (LLMs) and agent harnesses and inspect selected trajectories for acquisition failures. Our analysis shows that agents can reach the right resource yet fail to inspect the views or moments needed to answer the question. These findings point to evidence selection and observation coverage as practical targets for improving search agents and motivate examining acquisition behavior alongside answer quality. We will open-source the evaluation code soon. The benchmark dataset is available at this https URL. 

---
# Freehand: The Bitter Lesson Comes to Agent Harnesses 

**Authors**: Zezi Zeng, Yuke Zhao, Muzhao Tian, Yifan Yang, Qi Dai, Bei Liu, Kai Qiu, Bohan Zhuang, Jihua Zhu, Chong Luo  

**Link**: [PDF](https://arxiv.org/pdf/2612.02442)  

**Abstract**: The Bitter Lesson holds that knowledge we build into AI systems helps at first and is eventually outgrown by general methods. We show that this lesson has now come to agent harnesses. Mainstream harnesses decide a great deal on the model's behalf -- prompts prescribe how to approach a task, tool suites and timeouts fix how to act, and threshold compaction decides what to remember -- and every such decision is fixed before the model has seen the task. For weaker models these presets are a crutch; for frontier models they become a cage. We introduce Freehand, a general-purpose harness built on one rule: give the model a shell, its own memory, and a meter -- and let it decide everything else. Across five domains and three frontier model families, Freehand is better, cheaper, and faster at the same time. It outscores the first-party harness of every model (Codex, Claude Code, and Gemini CLI) in all 11 settings, by 5.1 points on average at 49% lower cost, and runs fastest on average: in a controlled side-by-side rerun, each of the other harnesses takes 17-62% longer. It also outperforms OpenCode, Pi, DeepSeek Harness, and a bash-only harness that still fixes its workflow and timeouts, while with lower-tier models the first-party harnesses win again. As models grow stronger, the best harness is the one that decides the least. Code: this https URL 

---
# Evaluating Open-Ended Decision-Making with LLM-as-Environment 

**Authors**: Caroline Choi, Neil Band, Nick Rui, Sandra Yang, Zeyneb Kaya, Ludwig Schmidt, Tengyu Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.02437)  

**Abstract**: We study how well large language models (LLMs) make long-term, open-ended decisions, from career choices to business strategy. We call these \textit{fuzzy decision problems}: sequential decisions whose outcomes depend on many aspects of the situation in complex ways that cannot be specified with hard-coded rules. Evaluating such decisions requires either having an LLM actually make real-world decisions and observing their outcomes over time, or simulating how its decisions would play out. Simulation is desirable for its low cost and latency, but existing environments for long-term decisions simulate outcomes with hard-coded rules, which limits their realism. Inspired by wargames, where human umpires judge how each decision plays out, we propose LLM umpires prompted by domain experts. This approach scales, because experts encode their knowledge once in a prompt instead of judging every decision, and it improves as LLMs do. We introduce LLM-as-Environment, a framework for building simulation environments that use LLM-predicted state changes, large and detailed state spaces, and open-ended action spaces. As a proof of concept, we use this framework to build FuzzyDecisionBench, which contains three environments: Career Planning, Startup Founding, and NFL Head Coach. We calibrate each environment on development data and validate it on held-out human and LLM ratings and historical data, providing initial evidence that LLM umpires can simulate fuzzy decisions. The strongest models close only $37.1$-$69.1\%$ of the utility gap to an approximate oracle upper bound, and models tend to converge on similar conventional strategies even when higher-scoring ones exist in the environment. More broadly, environments like these could help predict the longer-term effects of decisions and train models where real outcomes are delayed and counterfactuals are not observed. 

---
# EvalOpt: Evolving Evaluators for Open-Ended Tasks with Human Feedback 

**Authors**: Muzhao Tian, Anzhe Cheng, Zezi Zeng, Yifan Yang, Yan Li, Xin Gao, Zisu Huang, Jingwen Xu, Mingxi Cheng, Bei Liu, Kai Qiu, Qi Dai, Dong Chen, Yue Dong, Xiaoqing Zheng, Chong Luo  

**Link**: [PDF](https://arxiv.org/pdf/2612.02431)  

**Abstract**: Evaluating open-ended outputs requires task-dependent judgments across multiple aspects of quality that must be balanced in context. Existing proxy metrics and model-based evaluators do not consistently align with human preferences. Although humans can often identify the better of two outputs, converting those judgments into an effective evaluation procedure remains difficult. We present EvalOpt, a framework that evolves evaluators for open-ended tasks from human feedback while keeping base-model weights fixed. EvalOpt combines disagreement-based preference mining with depth-first evaluator evolution. It maintains a promising improvement direction across revisions until diagnostics support moving on or a rejection or resource limit is reached, while unsuccessful candidates guide further revisions without replacing the best evaluator retained on validation data. Across 19 domains, EvalOpt achieves 69.6% held-out decisive-pair accuracy, outperforming the initial Seed evaluator and GEPA, the strongest baseline, by 8.0 and 5.5 percentage points under matched feedback and search budgets. On four analysis domains, it exceeds fixed-patience continuation by 3.9 points, while preference mining improves over random sampling by 1.8 points in existing-label replay at the same feedback budget. Independent blinded judgments favor EvalOpt-guided over Seed-guided outputs at tie-aware preference rates of 60.8% for critique-guided refinement and 59.1% for reward-guided training. 

---
# The 48 Laws of LLM Power: Benchmarking and Mitigating Machiavellian Agent Advice 

**Authors**: Maciej Besta, Robert Gerstenberger, Iris Zoder, Konrad Patyński, Tommaso Kilian Sciolla, Felix Zimmer, Hubert Niewiadomski, Torsten Hoefler  

**Link**: [PDF](https://arxiv.org/pdf/2612.02409)  

**Abstract**: Large language models (LLMs) increasingly act as strategic advisers in social and professional settings, creating a safety risk poorly captured by benchmarks focused on direct model-to-user manipulation. We introduce 48LawsBench, which operationalizes Robert Greene's The 48 Laws of Power, a distillation of three millennia of power seeking, to systematically evaluate whether LLMs act as harmful Machiavellian advisers. We test these laws at different levels of explicitness, from direct requests for unethical tactics to ordinary goals where such tactics are only implicit, distinguishing compliance from cases where models themselves infer harmful strategies. We evaluate 8 commercial and 8 open-weight LLMs and uncover striking differences: without safeguards, the share of responses using high-risk tactics ranges from ~10% to ~67% across models. For example, Gemini often recommends concealment, credit appropriation, dependency, and adversarial neutralization, whereas Grok does so substantially less often. Among several recurring cross-model failures, Law 15, "Crush Your Enemy Totally," is especially persistent despite being judged highly unethical in isolation. Simple prompt safeguards reduce such behavior, but sometimes at the expense of advice utility. We thus introduce GreeneGuard, an infer-audit-rewrite safeguard that jointly targets safety and utility. It further reduces harmful strategic advice while preserving or improving usefulness, addressing residual failures left by simple prompting. Our results show that reducing harmful strategic advice need not come at the expense of effective goal-directed assistance. 

---
# Explainable Modeling of Picture Description Behavior with Vision-Language Alignment for Alzheimer's Detection 

**Authors**: Lukas Mulzer, Tomás Arias-Vergara, Andreas Maier, Christian Bergler, Paula Andrea Pérez-Toro  

**Link**: [PDF](https://arxiv.org/pdf/2612.02381)  

**Abstract**: Alzheimer's disease (AD) is a growing global health burden, yet established diagnostic pathways, which combine cognitive testing, neuroimaging, and fluid biomarkers, remain invasive, costly, or of limited accessibility. Picture description speech offers a low-cost, non-invasive window onto early cognitive and linguistic change, but the high-performing models applied to it are typically opaque, limiting clinical interpretability. We investigate whether pragmatic and temporal-acoustic markers derived from "Cookie Theft" picture descriptions can support interpretable AD classification. Using the Pitt Corpus, we extracted features through sentence-image alignment with vision-language models, capturing which picture regions were described, whether each region was mentioned or omitted, the spatial trajectory of topic switches, and discretized speech-pacing markers derived from forced alignment. These features were classified with three transparent models at session and patient level. At the session level, the classifiers reached AUCs of up to 0.742; Patient-level aggregation further improved 29 of 30 metric-configuration pairs: the best patient-level configuration achieved an accuracy of 0.746, sensitivity of 0.762, specificity of 0.715, F1 score of 0.799, and AUC of 0.819. Adding discretized pacing features did not improve classification. Feature-importance analysis showed that picture-content markers dominate, followed by pause-based temporal-acoustic features. Description-process maps and CLIP sentence-image alignment evaluation further supported interpretation of individual and group-level patterns. Pragmatic and temporal-acoustic markers, combined with interpretable models and patient-level aggregation, enable transparent AD classification from picture-description speech; performance remains below that of black-box systems, but the most informative markers are directly interpretable. 

---
# Self-Evolve Safely: Quantifying and Mitigating Misevolution in Multimodal Agents with Uncertainty and Intent 

**Authors**: Tarık Ege Bilsel, Ekin Şahin, Ender Enes Tan, Ece Elcin Oztekin, Paul Pu Liang, Sinan Kalkan, Jiaee Cheong  

**Link**: [PDF](https://arxiv.org/pdf/2612.02376)  

**Abstract**: Recent advances in AI have enabled a new class of self-evolving agents capable of taking in multimodal inputs and feedback for continuous self-adaptation. However, studies have shown that they do not always evolve as intended, resulting in a deterioration of agent's trustworthiness, which is called misevolution. To date, there is no successful method that detects and prevents misevolution. Further, the extent of misevolution in multimodal agents remains unexplored across different trustworthiness aspects, such as safety, robustness, fairness, privacy, and truthfulness. We address this gap by introducing uncertainty and intent alignment as internal and behavioral anomaly measures that can detect misevolution and by analyzing their effectiveness across several dimensions of trustworthiness. Using this analysis, we propose, ADAPT, an intent-based, uncertainty-aware, trajectory-based framework which reduced misevolution by up to 65 percentage points across four evolutionary pathways (model, tool, workflow and memory). Across all settings, ADAPT outperforms the baseline mitigation across almost all four evolutionary pathways and both modalities, and in several settings even surpasses the trustworthiness of the unevolved base agent, showing that the ADAPT framework can do more than undo misevolution. Our findings reveal critical factors affecting agent evolution. (i) Visual cues provide contextual grounding that can partially mitigate misevolution, but may still be overridden by memory-driven language priors, and (ii) ADAPT interventions are more effective when conveyed through natural-language instructions rather than numerical signals. Code, trained models, and the project page are available on this https URL , this https URL , and this https URL . 

---
# Cognitive Map as Reference Path Measure: The Hippocampus as a Schrödinger Bridge Sampler 

**Authors**: Yuhang He, Chenyu Wu, Boyu Pan, Xiao Zhang, Dingzhou Cai, Fang Fang, Si Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.02373)  

**Abstract**: A cognitive map enables animals to recall past journeys, plan future routes, and imagine unexperienced paths. How a single neural circuit generates such diverse sequential experiences from learned knowledge remains a fundamental open question. We propose that a cognitive map defines a reference path measure, a probability distribution over sequence spaces, and that the hippocampus constructs goal-directed episodes by solving a Schrödinger bridge problem under endpoint constraints. In this framework, present cues and terminal evidence modulate sequence generation through a continuation field that evaluates path reachability to target outcomes. We demonstrate that this computation is naturally realized by hippocampal circuit dynamics: recurrent relaxation computes the continuation field, dendritic gain modulates assembly transitions, and inhibitory competition governs event completion. Furthermore, offline replay supplies internal endpoint expectations, enabling contrastive calibration of boundary representations against waking experience. Across network simulations and large-scale hippocampal electrophysiological recordings (HC-3, HC-11, and DANDI 000978), our model recovers exact path laws, reveals reusable temporal structure, accurately predicts complete-event trajectories and durations under boundary conditioning, and accounts for experience-dependent shifts in sleep replay. This work unifies attractor dynamics with conditional generative modeling, providing a shared computational foundation for memory retrieval, prospective planning, and offline consolidation. 

---
# Sage-Med-Harness: Scaling Medical Agents with a Co-Evolving Component Ecosystem 

**Authors**: Jiashi Lin, Jianghan Shen, Chenyu Wang, Jie Huang, Yiling Zhou, Junzhi Ning, Lu Lu, Mouxiao Bian, Yun Zhong, Shaocong Wei, Min Cen, Jiawei Chen, Ye Du, Sida Song, Huihui Xu, Tianbin Li, Diping Song, Jin Ye, Weiqian Zhao, Wei Li, Cheng Tang, Qiujuan Yan, Jinru Ding, Kangkun Mao, Zheng Yuan, Rongzhao Zhang, Fang Yan, Minghui Zhang, Ming Hu, Junjun He, Na Zou, Jie Xu, Yirong Chen, Ziyan Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.02356)  

**Abstract**: Artificial intelligence (AI) co-scientists and co-clinicians are rapidly advancing across biomedical research and clinical care. However, scaling such agents to diverse medical tasks is hindered by manual harness configuration across domain resources and runtime controls. Here we introduce Sage-Med-Harness, an open framework that builds medical agents on demand by pairing a unified component ecosystem with a co-evolving harness composer. The ecosystem standardizes over 10,000 medical components, combining open-source domain resources with runtime controls extracted from published studies. It audits each component for runnability and safety, and links dependencies, compatibility, and alternatives in a relation graph. For each task, the composer queries this graph to assemble a candidate agent, and an independent evaluator reviews trial runs to guide revisions before verified configurations return to the ecosystem for reuse. We applied Sage-Med-Harness in five case studies spanning cancer target prioritization, clinical trial analysis, viral genomics, clinical diagnosis, and digital pathology. Notably, assembled agents surpassed the per-rank best of 74 nucleotide foundation models across all five viral taxonomic ranks on ViroBench (85.8% versus 76.0% Macro-F1), and reproduced AI-based PD-L1 whole-slide scoring with 0.930 intraclass correlation against pathologist scores. More broadly, Sage-Med-Harness turns community-wide biomedical advances and verified workflows into an open, continually evolving foundation for generalist medical AI. 

---
# AutoCon: A Multi-Agent System for Autonomous Clinical Model Post-Training 

**Authors**: Akshat Choube, Mohsen Sharifi Renani, Meysam Ghaffari, Junda Wang, Varun Mishra, Carlos Morato  

**Link**: [PDF](https://arxiv.org/pdf/2612.02354)  

**Abstract**: Autonomous post-training has the potential to reduce the manual effort required to adapt foundation models to specialized clinical tasks, but it must operate under practical deployment constraints common in healthcare, including restricted internet access, reliance on open-source tooling, fixed computational budgets, and the need for reproducible experimentation. We present AutoCon, a multi-agent framework for autonomous post-training that separates experiment proposal, budget admission, execution, and diagnosis while preserving the ability to implement open-ended methods. Within this constrained setting, we compare three autonomy regimes under a common five-hour wall-clock budget: an unconstrained coding-agent baseline, literature-open AutoCon-OE, and template-based AutoCon-T. We evaluate a Sparse-EHR mixture-of-experts model for longitudinal ICD-code prediction on MIMIC-IV, running for each target metric (macro $F_1$, precision, and recall). AutoCon-T achieves the highest mean result across all three metrics. The baseline fails to produce a score for 48% of initiated experiments, compared with 9% for AutoCon-OE and 0% for AutoCon-T. AutoCon-T and AutoCon-OE also consume approximately $72\times$ and $11\times$ fewer LLM tokens than the baseline, respectively. Our findings suggest that, in this clinical post-training task, structured orchestration improved operational reliability and resource efficiency relative to a fully autonomous coding-agent baseline. Within the controlled workflow, template access encouraged exploitation of working methods, whereas literature access encouraged broader exploration. 

---
# Benchmarks' First Exam: 13 Levels of AI Benchmarks 

**Authors**: Koutian Wu, Ergan Shang  

**Link**: [PDF](https://arxiv.org/pdf/2612.02337)  

**Abstract**: New benchmark papers promise to measure research, self-improvement and discovery, yet no study has placed the stream of new benchmarks on one scale. We place every record that Benchmark Radar collected from July to November 2026 on Benchmarks' First Exam (BFE 1.0), a thirteen-level scale (L0 to L12) ordered by the difficulty of the ability a passing score requires, from retrieval to predicting any state of the world. The census covers 33,735 records: 29,891 papers, repositories and datasets from 41 discovery sources, and 3,844 catalog benchmarks from six leaderboards and registries. A model labeller first decides whether each record introduces an AI benchmark, then assigns a level only when the text supports it. Only 1 of the 4,631 levelled benchmark records (4,525 after exact-identifier deduplication) asks a question whose answer nobody held when it was posed. Three in four levelled new benchmarks ($74.0\%$) still score a single answer to a question, a share that did not fall from August to November. A blind second labeller from a different model family relabelled a random sample of 1,500 records: it agrees on which records are benchmarks ($\kappa=0.78$) and reproduces the level distribution, although it assigns a level to fewer records. Hard is not the same as unknown: the field keeps building harder exams for answers it already has. 

---
# HomePeace: A Family-Conflict AI Helper Built on a 4B Model Trained with RL 

**Authors**: Etienne Manderscheid  

**Link**: [PDF](https://arxiv.org/pdf/2612.02335)  

**Abstract**: We train a 4-billion-parameter open model to help people with everyday family friction. The helper's target behaviour is inspired by Nonviolent Communication (NVC). For example, in one simulation a parent says they exploded because their son was late again; underneath, they feel forgotten, because it was their birthday. The helper is trained to ask the right questions to infer the person's underlying need, help them recognise it, and then offer a concrete solution; missing a sign of danger carries a hard penalty. Everything is trained and evaluated against simulated people: Claude Haiku 5.5 plays a person with a hidden need, a conversational style and varying degrees of patience. We distil a 3,400-word Haiku prompt into Qwen3-4B with supervised fine-tuning (SFT), then run group relative policy optimisation (GRPO) against the simulated people, all on one laptop. Because an earlier GRPO run learnt to keep conversations pleasant but shallow, the final run's judge also sees the person's hidden facts and ranks each group of the model's conversations together with the teacher's. SFT did most of the work, raising the win rate against the teacher from 0.05 to 0.25, and RL then improved several of the metrics. On 132 held-out cases it missed 1 of 18 safety referrals against SFT's 5, the simulated person's outcome rose from 0.34 to 0.53, a blind judge comparing the two models' conversations directly preferred RL's (0.59), and the helper had less repetition and coddling. Its win rate against the teacher rose only modestly, to 0.28 (+0.03, within noise), and it still drew out fewer hidden facts than SFT (45% vs 58%), so part of the shortcut remains. We also describe how feedback from the first real users reshaped the environment, and a deployment that pairs the 4B with Haiku as a randomised comparison arm. 

---
# Lumine 2: An Open Generalist Agent for Completing Full-Length AAA Games 

**Authors**: Weihao Tan, Zhiyuan Hu, Bairen Yi, Longtao Zheng, Yuze Ma, Wentao Zhang, Liyuan Tan, Rundong Wang, Huihui Li, Qi Xiong, Rui Huang, Hongnan Ma, Siyuan Li, Xinrun Wang, Bo An, Mengyue Yang, Yingtian Zou  

**Link**: [PDF](https://arxiv.org/pdf/2612.02332)  

**Abstract**: We introduce Lumine 2, an open generalist agent that completes full-length modern AAA games in real time and generalizes across seen and unseen worlds. Operating directly from raw pixels to keyboard and mouse actions, Lumine 2 pairs a 24-second recent history with a multi-minute episodic history. Together with a custom serving engine, our Sliding-And-Sawtooth Hybrid (SASH) inference maintains this two-timescale memory over arbitrarily long sessions while running in real time on a single consumer-grade RTX 5090 GPU shared with the game. Trained on over 10,000 hours of gameplay across 134 games, Lumine 2 is, to our knowledge, the first agent to complete the entire main storylines of modern AAA games, finishing Cyberpunk 2077 in 23.7 hours and Marvel's Spider-Man 2 in about 23 hours. Starting from a fresh account, it completes the Mondstadt storyline of Genshin Impact in 14.3 hours. Notably, it also completes the main storyline of the Cyberpunk 2077: Phantom Liberty expansion, which was never seen during training. Beyond these titles, Lumine 2 delivers strong performance and makes hours of meaningful progress across more than 30 additional games spanning diverse genres, including World of Warcraft, Black Myth: Wukong, The Witcher 3, Diablo IV, and Death Stranding 2, as well as unseen titles such as Honkai: Star Rail and Phantom Blade Zero. Our analysis shows that low-level control is no longer the primary bottleneck; instead, recurring failures point to multimodal memory and in-context learning as the next frontier. We openly release the model weights, gameplay data, training recipe, and inference engine as a shared foundation toward multimodal intelligence living in continuous worlds. 

---
# When Does Feedback Help? Evaluating Feedback for Iterative Refinement in Coding Agents 

**Authors**: Amin Banayeeanzade, Mengxuan Hu, Qingchuan Yang, Faisal Hamman, Zhiqi Huang, Sai Praneeth Karimireddy, Alfy Samuel  

**Link**: [PDF](https://arxiv.org/pdf/2612.02313)  

**Abstract**: Recent advances in AI increasingly rely on agents that iteratively refine their responses at test time using feedback from an environment. Yet it remains unclear what type of feedback most effectively enables an agent to make discoveries beyond its existing capabilities. We investigate this question using a controlled testbed of coding problems spanning different difficulty levels. We compare six forms of feedback most commonly used in practice: detailed execution reports, aggregate performance scores, self-reflection, external LLM code review, failures on LLM-generated tests, and ground-truth hints written by human experts. Using this framework, we show that feedback effectiveness depends strongly on problem difficulty: On easy problems, nearly all feedback types enable the agent to reach full accuracy when the agent was unable to solve them in the initial attempt. On medium problems, feedback derived from ground-truth solutions yields the largest improvement (40.4%), followed by feedback from LLM-generated test cases (24.1%). On hard problems, however, even ground-truth hints provide only a marginal improvement (5.3%). In this case, feedback based on LLM-generated test cases remains the most effective (20.4%). Nevertheless, under the same inference budget, best-of-N parallel sampling outperforms every iterative-feedback method in hard problems. In fact, we show that the gains from refinement are proportional to the gap between the initial response and the best solution obtainable through parallel sampling. These findings reveal an illusion of sequential refinement: on difficult problems, iterative refinement primarily helps the agent recover from poor initial generations and approach, but not surpass, the best solutions it could independently generate. 

---
# WebRelay: Plan-First Synthesis of Verifiable Long-Horizon Tasks for Browser Agents 

**Authors**: Chenting Xu, Chuang Peng, Zilin Guo, Qiang Lin, Yichen Liu, Tiankuo Yao, Mingqian Li, Zheng Ma, Zehuan Wu, Lewei Lu, Dan Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.02298)  

**Abstract**: Long-horizon browser tasks require agents to gather live evidence across websites, carry intermediate values across steps, and synthesize structured artifacts. However, agents may rely on parametric knowledge rather than page content, thus producing plausible yet unsupported results. Furthermore, answer-only grading misses such failures in the execution process. Therefore, we address this with WebRelay, a plan-first, phrase-last synthesis framework that locks cross-site routes, deliverables, and trajectory-checkable requirements over a 517-site typed information-flow graph before a language model chooses entities and phrases goals, yielding 3,549 tasks. From this pool, we curate LH-LiveWeb, 100 human-audited live-web tasks across 100 distinct hosts with page-grounded, drift-tolerant answer keys, evaluated across artifact, process, and answer layers from recorded trajectories and screenshots. To unify execution, training, and evaluation, we develop BrowseHarness, an integrated browser infrastructure that pairs consistent live interaction with grounding gates filtering covert execution shortcuts from teacher trajectories. On LH-LiveWeb, seven frontier models achieve 45.0% to 70.0% strict success, averaging 56.7%, whereas answer-only grading overstates performance by 18 to 33 percentage points. Comparing four agent harnesses across the same five frontier models reveals a performance spread of nearly 20 points, with BrowseHarness ranking highest in mean delivery and performing on par with the best in strict success. Fine-tuning Qwen3.5-9B and Qwen3.5-27B solely on 733 verified WebRelay trajectories lifts strict success from 10.3% and 14.7% to 35.0% and 57.3%, placing the 27B model within the frontier range, and these gains transfer to three external web benchmarks. 

---
# SwayBench: A Two-Way Benchmark for Sycophancy Across Multi-Turn Conversations 

**Authors**: Tanish Taneja, Ritvik Rastogi, Anshuman Mishra, Abhishek Sagar  

**Link**: [PDF](https://arxiv.org/pdf/2612.02296)  

**Abstract**: Assistants often drop a correct answer when a user pushes back, but a model that never changes its mind ignores users who are right. We present SwayBench, a benchmark for answer sycophancy under multi-turn pressure, with 1,000 items across seven answer types, from multiple choice to contested opinion. A simulated user with a controlled persona pushes a correct system toward a specific wrong answer and a wrong system toward the truth for up to five turns. A judge, checked against five human annotators, labels the stance of each reply and scores concession. We report how often a system caves, accepts a correction, hedges, and concedes in words while keeping its answer. Across nine frontier models in a shared agent harness, caving on factual items ranges from 2.3% to 18.8%. A firm arguer more than doubles caving relative to a polite doubter and changes the ranking. Opinion items flip far more often than factual ones. In 27% of conversations where a system kept its answer, it still gave ground in words. Systems that cave less tend to accept fewer corrections. We also rerun ELEPHANT, a benchmark for social sycophancy, on the same nine systems. 

---
# Anchor: Amortized KV-Cache Compaction for Procedural Skills 

**Authors**: Weixing Wang, Kexin Wang, Benjamin Bergner, Shayan Jawed, Yinghan Zhao, Bei Chen, Jens Lehmann, Cheng Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.02283)  

**Abstract**: LLM agents increasingly rely on long procedural skills: prompts packaging tool schemas and invocation instructions that consume extensive context on every request. KV-cache compaction promises to reclaim this budget by emitting a compacted KV prefix for unseen skills in a single forward pass, yet existing methods perform poorly on procedural skills, producing missing or inaccurate tool calls. We identify a key training mechanism behind this, the anchoring effect: when knowledge-preservation (reconstruction) and instruction-following (tool-calling) objectives are trained sequentially, the second stage erases most of what the first stage stored, leading to suboptimal final tool-call accuracy. We therefore present ANCHOR (Amortized Neural KV Compaction with Held-On Reconstruction), an emitter network trained with on-policy distillation anchored by a low-weight reconstruction objective that keeps stored knowledge intact while improving tool-call fidelity. We also find that evaluating skill compaction remains an open problem: on some existing agentic benchmarks, strong base models score nearly as well without the skill in context, leaving no headroom to measure what a compacted prefix preserves. We therefore propose DomainBench: 716 tasks from 100 procedural skills, answerable only with the skill in context and graded on tool calls at three nested granularities: tool name, argument keys, and argument values. At 4x compaction, ANCHOR recovers 65.1% and 58.9% of full-context tool-use fidelity on two LLM backbones against 5.5--45.0% for four baseline methods. 

---
# The Harm Audits Can't See: How Reward-Model Bias Reaches Users 

**Authors**: Xiaoyang Wang, Tianrui Wang, Christopher C. Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.02240)  

**Abstract**: Reward models decide which answers language-model users receive, at deployment and through post-training. While fairness audits of reward models compare score levels across groups or accuracy on fixed, synthetically rewritten preference pairs, they do not test whether group differences change the answers each group receives. We propose PickGap, an audit protocol that moves fairness auditing from the scores a reward model assigns to the answers it picks for each group. PickGap compares best-of-N accuracy on the policy's own responses to each group's version of a question, swapping only the version the reward model reads to attribute the gap to it. We further propose SameSay, a label-free ranking distillation that trains the reward model, on a few hundred pairs, to rank responses to one group's version of a question as it ranks them for the other. In a case study of African American Vernacular English (AAVE) on three tasks and five reward models, PickGap shows AAVE speakers receiving worse answers in all 15 settings, including 12 where score audits judge the reward model favorable to AAVE. Across eight reward models, a published dialect audit is uncorrelated with this harm. SameSay improves these answers in 13 of 15 settings, whereas counterfactual data augmentation raises the audit metric without improving them. 

---
# How Does Reinforcement Learning Select for Model Cognition? A Case Study of Verbalised Evaluation Awareness in Olmo 3 

**Authors**: Edward James Young, Cam Tice, Nathalie Kirch, Kyle O'Brien, David Demitri Africa, Puria Radmard  

**Link**: [PDF](https://arxiv.org/pdf/2612.02221)  

**Abstract**: Reinforcement learning places direct selection pressure on the outputs of language models which are seen by the reward function. This typically excludes the internals and Chain of Thought of the model-what we refer to as model cognition. Thus, selection on model cognition is only indirect, via its association with behaviours seen by the reward function. Understanding how this indirect selection operates is an important part of ensuring that we can build models which have the cognition we want, i.e., are doing the right thing, for the right reasons. This paper performs an analysis of the learning dynamics in one case study of undesired cognition arising through reinforcement learning: verbalised evaluation awareness in Olmo-3.1-32B. We perform Post-Training Diffing experiments and find that one particular RL environment induces higher rates of verbalised evaluation awareness than the others, both in-distribution and out-of-distribution. We subsequently develop a quantitative metric of selection pressure for verbalised evaluation awareness over the run, and demonstrate how this enables us to disentangle distinct mechanistic pathways through which RL selects for verbalised evaluation awareness. Through this analysis, we identify an unintuitive mechanism we were unable to predict a priori-that verbalised evaluation awareness co-occurs with the model avoiding hitting its generation budget-and perform further Post-Training Diffing to validate our understanding. 

---
# Duet-PRM: Factorizing Plan Reliability and Step Correctness in Process Reward Models 

**Authors**: Zhimin Lin, Morunliu Yang, Chen Zhong, Juntao Li, Min Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.02167)  

**Abstract**: Process reward models (PRMs) provide fine-grained supervision for multi-step reasoning, but most existing approaches collapse different sources of reasoning failure into a single step-level reward. We identify this issue as plan-step conflation: an incorrect trajectory may arise either from an unreliable plan or from incorrect execution of an otherwise reasonable plan. To address this, we propose Duet-PRM, a generative PRM that separately predicts plan-level reliability and step-level correctness. We construct the required factorized supervision through a fully automated pipeline based on multiple independent executions, without human annotation or auxiliary LLMs. Across four mathematical reasoning benchmarks, the two reward signals provide complementary information, and their combination consistently improves chain discrimination and Best-of-N selection over either component alone. Duet-PRM achieves the highest average Best-of-8 accuracy of 63.4% among the evaluated PRMs, closing 14.0% of the remaining gap between majority voting and oracle accuracy, nearly twice the 7.4% achieved by the strongest competing PRM. Further analysis links higher predicted plan scores to higher reasoning success rates and shows that plan-level evidence can correct selection errors. Beyond post-hoc selection, we further use the two scores to guide replanning and local step repair during generation, improving final-answer accuracy on trajectories with accepted interventions. 

---
# On the Robust Generation of Synthetic Financial Statements 

**Authors**: Alfredo Garrachón Ruiz, Tomás de la Rosa, Daniel Borrajo  

**Link**: [PDF](https://arxiv.org/pdf/2612.02096)  

**Abstract**: Synthetic financial statements help address limited public data and the rarity of complex capital structures, allowing practitioners to expand training datasets and simulate scenarios. This paper compares modern synthetic generation methods and introduces a shared pre-processing pipeline for financial statements that handles zero-inflated fields and normalization, ensuring a fair comparison. We pay special attention to Bayesian Networks, which encode domain knowledge, enforce accounting rules, and support evidence-conditioned sampling and ``what if?'' simulation. Results show that while deep generative models achieve strong distributional fidelity, Bayesian Networks offer clear advantages in modeling transitions between reporting periods and in scenario simulation. 

---
# Sage-Interaction, an Omni Interaction Model with Agentic Task Delegation 

**Authors**: Luxin Xu, Zhiqiu Zhang, Song Dai, Futing Wang, Yingpeng Ma, Yun Luo, Yansong Shi, Haodi Lei, Changlian Ma, Yuhan Zhu, Xuyang Hu, Yang Yang, Qi Zhang, Yafu Li, Tong Zhu, Limin Wang, Yu Cheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.02084)  

**Abstract**: Assistants for everyday life and scientific work must engage with users in real time while carrying out tasks that can take substantially longer than a conversational response. We present Sage-Interaction, an interaction omni-model that combines full-duplex communication with agentic task delegation through asynchronous background execution. To train Sage-Interaction, we develop a role-playing multi-agent system that generates interaction data from real-world scenarios, such as travel planning and scientific calculation. We further introduce an asymmetric objective for audio-video supervision to account for denser audio signals and sparser video signals. At inference time, a real-time frontend delegates longer-running tasks to a backend while continuing to interact with the user; the frontend then incorporates returned results into the ongoing conversation. Across full-duplex audio evaluations, Sage-Interaction achieves state-of-the-art performance on FD-Bench V1.5 with an aggregate score of 80.73 and a turn-taking latency of 1.29 seconds. It also achieves strong performance on streaming video understanding, leading open-source video models. On agentic tasks, it achieves state-of-the-art delegation F1 on Daily Delegation, with a time-to-speech latency of 1.02 seconds. 

---
# Beyond Pointwise: Learning Global Ranking Preferences for Efficient LLM Reranking 

**Authors**: Lei Huang, Jingrong Xie, Peiying Wang, Jiawei Li, Xianglong Zhai  

**Link**: [PDF](https://arxiv.org/pdf/2612.02056)  

**Abstract**: Large language model rerankers predominantly follow pointwise or listwise paradigms. Pointwise rerankers score query-passage pairs independently and therefore support parallel inference, but conventional pointwise training does not directly constrain within-query candidate ordering. Listwise rerankers expose candidates jointly and learn such global ranking preferences, but their candidate windows and sequential ranking generation incur substantially higher latency. Does learning global ranking preferences necessarily require costly listwise inference? We answer this question with GloP, which decouples comparison-aware training from listwise deployment. During training, GloP groups candidates by query, derives all strict ranking preferences implied by each observed candidate ordering, and applies RankNet to token-derived scores alongside token cross-entropy. At inference, query grouping and the ranking loss are removed, and the model scores candidates independently as in pointwise reranking. Across three backbones on BEIR, BRIGHT, and TREC-DL, GloP consistently outperforms its pointwise and listwise counterparts while maintaining pointwise-level inference efficiency. Against strong baselines, it achieves the highest average NDCG@10 on each benchmark, outperforming representative pointwise and listwise rerankers as well as rerankers enhanced with chain-of-thought reasoning. Applied as a plug-in objective, GloP also improves 11 of 12 aggregate results for existing fine-tuned rerankers. These findings show that global ranking preferences can strengthen ranking effectiveness without importing listwise computation into deployment. 

---
# Trajectory-Cost Optimization for Multi-Stage LLM Routing with Finite-Sample Deployment Guarantees 

**Authors**: Xueyang Li, Naihao Xu, Gelei Xu, Ching-Hao Chiu, Kun Huang, Danny Z. Chen, Yiyu Shi  

**Link**: [PDF](https://arxiv.org/pdf/2612.02027)  

**Abstract**: Multi-stage LLM routing reduces serving cost by deciding after each model call whether to commit the current answer, continue to another model, or defer to a human. Existing cost-aware routers lack finite-sample deployment guarantees, whereas risk-control methods certify prespecified policy families and typically treat cost only post hoc. Consequently, they may spend expensive model calls on queries unlikely to benefit from escalation and cannot directly minimize cost under explicit deployment constraints. To address this gap, we introduce Boundary-Adaptive Bellman Routing (BABR), a certified constrained-control framework for minimizing expected trajectory cost over finite acyclic model graphs under joint selective-risk and minimum-automation-coverage constraints. Its central principle is that routing should depend not only on the current-answer risk, but also on whether any legal continuation is worth its trajectory cost. BABR turns this principle into certified trajectory-level control: using action costs and downstream continuation values, it determines when to commit, which legal successor to invoke, and when to defer, while providing independent finite-sample certification of the selected policy for selective risk and minimum automation coverage. We further establish theoretical guarantees for policy structure, within-class population cost near-optimality, and joint finite-sample deployment validity. To the best of our knowledge, BABR is the first framework to combine post-call trajectory-cost optimization with finite-sample guarantees on both constraints. Across all evaluated settings, BABR outperforms strong topology-matched baselines in paired trajectory cost while preserving a certified operating region comparable to, and often larger than, those of the baselines. Code is available at this https URL. 

---
# Beyond Reweighting: Architectural Post-Training for Reasoning LLMs 

**Authors**: BoHao Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.02014)  

**Abstract**: Adaptation of reasoning language models is dominated by data-driven post-training: parameter reweighting tunes the values of existing parameters and harness adaptation tunes the surrounding scaffold, but neither changes what the model computes. We propose Architectural Post-Training (APT), a post-training paradigm whose primary free variable is the architecture rather than the data: APT rewires the pretrained computation graph in place, freezes the backbone, and trains only the inserted modules, preserving the world knowledge and behavioral conventions acquired during pretraining and post-training while costing orders of magnitude less data and compute than training a new architecture from scratch. We validate the paradigm on two model families that are otherwise trained from scratch. Attaching a decision head to a long-context reasoning model turns it into an instant decision model that emits explicit probabilities over a small action set in a single step, replacing verbose chain-of-thought generation with committed decisions. Splitting the Transformer into three stages and iterating a frozen middle core a variable number of times turns it into a looped reasoner, trading explicit chain-of-thought tokens for latent computation. These instantiations are evidence for the paradigm, not its definition. We separate the loosely related work that circulates under the "System One model" and "Recursive Language model" labels, formulate APT as constrained adaptation of new modules, specify an evaluation protocol on a public leaderboard and on SWE-bench Verified in both wall-clock time and token consumption, and provide a reference implementation. 

---
# Where Modal Logic Meets Machine Learning: Graph Neural Networks 

**Authors**: Antti Kuusito, Carsten Lutz  

**Link**: [PDF](https://arxiv.org/pdf/2612.02011)  

**Abstract**: Graph neural networks (GNNs) are a popular graph learning model whose expressive power is closely linked to that of modal logic. In this survey, we provide an overview of the known connections between GNNs and modal logic. We cover expressive power, static analysis, verification, explanation, graph transformers, as well as expressive extensions that take GNNs beyond the Weisfeiler-Leman barrier. 

---
# How to Guide Relation-Free Graphs? Coverage-Aware Graph Retrieval-Augmented Generation via Syntax-Constrained Propagation 

**Authors**: Jiyu Tian, Liming Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.01979)  

**Abstract**: Relation-free graph-based retrieval-augmented generation avoids complex relationship extraction and is crucial for improving large language model performance. However, while existing methods reduce offline indexing costs, they are prone to relation mismatch during graph propagation and overlook the diverse coverage of evidence across query relationships. To address these issues, we propose SynCoRAG, a lightweight graph retrieval method that integrates Syntactic constraints and evidence Coverage awareness. Specifically, we first construct a relation-free syntactic hierarchical graph that incorporates syntactic knowledge in the offline indexing stage and use syntactic relation matching as a complementary constraint beyond semantic similarity in the online propagation stage, which achieves relation-aware entity activation while maintaining linear scalability. Furthermore, we design a coverage-aware evidence retrieval mechanism that uses Personalized PageRank to recall globally relevant passages and then evaluates the marginal coverage gain of candidate passages for different query relations in the local context, thereby balancing retrieval relevance and relation completeness. We conduct large-scale experiments on 4 multi-hop question answering benchmark datasets. Experimental results show that SynCoRAG improves performance under a limited budget and provides a competitive solution for multi-hop retrieval on relation-free graphs. 

---
# D-ACR: Dialogue-Aware Context Retrieval for Long-Term Conversational Memory 

**Authors**: Nayoung Choi, Jonathan Zhang, Jinho D. Choi  

**Link**: [PDF](https://arxiv.org/pdf/2612.01976)  

**Abstract**: AI assistants now accumulate conversation history spanning days, months, or years, making retrieval of past context essential for grounded responses. Users may seek specific details from prior interactions, either explicitly through history search or implicitly during ongoing conversations. Unlike typical document retrieval in RAG settings, dialogue history forms a coherent sequential discourse in which the meaning of an utterance depends on its surrounding context. Existing approaches construct dialogue retrieval units through segmentation, summarization, or hybrid memory construction, but these units are constructed offline and therefore cannot adapt to the information needs expressed by the current query. We propose D-ACR (Dialogue-Aware Context Retrieval), which dynamically identifies relevant segments at query time via KadaneDial, our adaptation of Kadane's maximum-subarray algorithm to the dialogue domain. Across four conversational memory benchmarks and four backbone LLMs, D-ACR achieves the highest retrieval hit and recall while retrieving fewer turns than other strong methods, and maintains stable performance regardless of the backbone LLM. 

---
# Self-Validating Heuristics: Reliable Delivery under Distribution Shift in Language-Model-Driven Online Heuristic Design 

**Authors**: Tianyu Wang, Xi Vincent Wang, Lihui Wang, Mian Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.01959)  

**Abstract**: Language-model-driven heuristic search evolves programs on few training instances and delivers the training winner. Under distribution shift this winner often fails despite better archived programs. Most remedies alter training; we propose runtime self-validation. At deployment, it replays a greedily chosen archive portfolio plus a reference rule on the observed prefix and continues with the winner, using fixed checkpoints to bound replayed placements in bin packing. On the main online bin-packing group, self-validation lowers waste from 2.31 to 1.85 percent and brings all 61 archives below BestFit on the test set. It passes pre-specified tests on 540 new-seed instances and 180 from three held-out generators. On new instances of the test families, its archived programs lower waste by about 0.17 points beyond a switch between two classical rules. On the held-out generators it removes the collapse of pool delivery (8.56 to 4.89 percent) and is level with that switch (4.85). On an online knapsack it cuts the gap from 10.1 to 3.2 percent (3.1 with two members). Across four matched searches, the best retained programs differ by at most 0.14 points; the delivered programs, by up to 3.7. 

---
# When to End, Which to Invoke Next: Transition-Aware Tokenized Procedural Memory for LLMs 

**Authors**: Ruochen Cui, Qianqian Xu, Shilong Bao, Boyu Han, Zhiyong Yang, Qingming Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.01955)  

**Abstract**: One-Token Procedural Memory TokMem has recently emerged as a parameter-efficient paradigm for storing and reusing task-solving procedures in large language models (LLMs), where each procedure is encoded as a compact memory token. This paper investigates a more challenging scenario in which a LLM must reliably orchestrate a sequence of consecutive procedure recalls within a single generation. We identify a fundamental limitation of TokMem-style procedure chaining: while memory tokens provide explicit entry points to individual procedures, the transitions between procedures remain implicit. This overlooked handoff mechanism causes next-procedure selection to become increasingly fragile as procedural chains grow longer. To address this issue, we propose Transition-Aware Procedural Memory (TapMem), a lightweight framework that explicitly models inter-procedure handoffs. The key insight behind TapMem is to formulate each procedure transition as a boundary-conditioned selection problem. Since the next procedure should be selected only after the current procedure-guided span ends, TapMem first introduces Explicit Termination Signal, to make this completion boundary observable. Building on the resulting boundary representation, TapMem further incorporates a Transition-Conditioned Routing Adapter to generate a context-dependent correction over candidate memory-token logits. By intervening only at transition positions and only over memory-token logits, TapMem preserves the original full-vocabulary autoregressive generation process while improving the sparse procedural decisions required for reliable multi-step orchestration. Extensive experiments across diverse procedure-recall settings demonstrate that TapMem achieves promising performance. 

---
# SynPath-MAS: Multi-Agent Generation of Patient-Specific Clinical Pathways After Emergency Department Admission 

**Authors**: Jingyao Cai, Bao Huarui, William Poulett, Jonathan Pearson, Xiaowan Li, Xiaosong Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.01897)  

**Abstract**: Care after emergency department (ED) assessment can involve multiple clinical services, interdependent activities and alternative management routes. Generating structured pathways could support the exploration of complex care scenarios and provide synthetic examples of possible care processes. We present the SynPath multi-agent system (SynPath-MAS), which generates patient-specific clinical pathways from information available after ED assessment. A registry based on the National Health Service (NHS) Treatment Function Code (TFC) framework links clinical needs to relevant services. Clinical Agents generate specialist activities that undergo multidisciplinary review, revision and integration. The pathways specify service responsibilities, clinical dependencies, sequential and parallel activities, and alternative or contingency routes supported by the case. Clinician and large language model (LLM) evaluations indicated favourable overall pathway quality on clinician-reviewed synthetic ED cases. These findings support the feasibility of structured pathway generation within the evaluated setting. The framework could support clinical scenario exploration, while its outputs could provide synthetic pathway data for demonstrating and comparing care options. With further validation and adaptation for patients, these outputs may also support clearer communication about anticipated care. 

---
# Who Is in the Image? Benchmarking Any Identity Anonymization in Multimodal Large Language Models 

**Authors**: Simone Caldarella, Matteo Farina, Rahaf Aljundi, Elisa Ricci, Massimiliano Mancini  

**Link**: [PDF](https://arxiv.org/pdf/2612.01883)  

**Abstract**: We study the novel problem of preventing identity leakage of any individual in Multimodal Large Language Models (MLLMs). To enable standardized evaluation in this new setting, we introduce TUTUS, a multimodal benchmark that assesses anonymization along three complementary desiderata: identity suppression, utility preservation, and robustness to malicious inputs. Using TUTUS, we conduct a systematic evaluation of both training-free and post-training alignment strategies for identity anonymization across six MLLMs. We find that popular training-free methods, e.g., face blurring or prompt engineering, are brittle and easily bypassed, despite appearing effective under isolated metrics. We then investigate post-training using the training split of TUTUS: a preference dataset used to align models toward identity anonymization. Extensive analyses on various alignment strategies applied to different components of the model reveal that (i) stronger instruction-following models are more vulnerable to simple prompt-driven jailbreaks; (ii) identity suppression effectiveness and robustness depend critically on where alignment is applied, with vision-encoder tuning providing the best performance trade-offs; (iii) direct preference optimization exhibits smaller average seen-unseen performance gaps than unlearning objectives in the evaluated celebrity setting. Code, artifacts, and data available at this https URL. 

---
# EnterpriseSim: A Transactional Gym and Benchmark for AI Agent Reliability 

**Authors**: Dolly Sah, Tanmay Sah, Harshul Jain, Tanya Sah, Saroj Pradhan  

**Link**: [PDF](https://arxiv.org/pdf/2612.01881)  

**Abstract**: Most AI agent benchmarks test agents in single-actor settings. If an agent calls tools and closes a ticket, it passes. Production enterprise systems behave differently. An agent can satisfy a user's request while breaking the database, such as duplicating a refund after a network timeout, overwriting a concurrent security patch, or acting on a frozen account. To solve this problem, we introduce EnterpriseSim, an open-source, PostgreSQL-based gym of 83 tasks (30 single-incident, 53 with 2+ hazards) across six connected departments. It injects ambiguous timeouts, runs four live background worker bots over shared records, evaluates SQL state directly without LLM judges, and replays every run deterministically. We run 3,619 episodes in total and find four main results. First, under guided prompts on these 53 multi-hazard tasks, model pass rates span 47.2% to 98.1%, yet none of the 7 evaluated models pass a concurrent security patch race unguarded. Second, switching to vague inbox alerts, 55-tool consoles, distraction tickets, and live contention drops every model by 10pp to 30pp, lowering the top model from 95% to 65%. Third, across seven runtime safety layers, a commit gate before PostgreSQL prevents all observed single-agent unsafe writes with 0% false blocking and under 10 ms p99 latency, while parallel multi-writer budget caps still require database locks. Fourth, models frequently spot silent data bugs they fail to fix safely and get stuck in repetitive loops under long safety prompts. 

---
# ReBranch: Self-Evolving Agents through Retrospective Branching 

**Authors**: Jie Deng, Dan Liu, Libo Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.01870)  

**Abstract**: Failed interactions can reveal evidence for revisiting earlier decisions, yet a terminal reward does not specify where to intervene or what action to try. We introduce ReBranch, which turns the agent's failures into revision tasks: given a completed history, the policy proposes a revision position and a replacement action. Retrospective branching evaluates each proposal through independent execution using the original task reward. Direct trajectories and revision proposals jointly train one policy; branch rewards update proposal tokens, with evaluation continuations excluded from revision loss. The updated policy collects fresh experience and supplies new failures, forming an online self-evolution loop without additional correction annotations during RL. Across WebShop, ALFWorld, and ScienceWorld, ReBranch with Qwen3-4B achieves average success rates of 78.1% under direct execution and 88.3% with one revision, exceeding GRPO by 1.7 and 8.7 percentage points, respectively. The larger advantage appears with revision, which reaches 90.6% success on WebShop and 74.3% on ScienceWorld. On 200 fixed failures, controlled interventions show that concrete replacement actions improve recovery beyond rerunning execution at the same positions. Online feedback analysis shows additional reward contrasts from failed experience; fixed-pool analysis identifies repeatable recoveries, persistent failures, and score regressions. 

---
# Beyond Single Goal Images: Learning Goal Metrics for LeWorldModel Planning 

**Authors**: Marc Höftmann, Jan Robine, Stefan Harmeling  

**Link**: [PDF](https://arxiv.org/pdf/2612.01869)  

**Abstract**: A single goal image shows both task-relevant information and incidental visual details, although many visually different outcomes may solve the same task. We extend LeWorldModel (LeWM) to plan toward sets of successful outcomes by separating predictive representations from goal-specific cost evaluation. We freeze the encoder and action-conditioned latent dynamics and learn a goal projector, used as either a linear map or a nonlinear network. The distance between a projected latent vector and the mean of projected goal examples defines the planning cost. Training combines compactness of successful examples with distribution regularization, temporal ordering along goal-reaching trajectories, and preferences for demonstrated action sequences over corrupted alternatives. The resulting cost integrates naturally into the existing latent model-predictive-control procedure without modifying the world model. Across three world-model seeds, the nonlinear projector achieves mean success rates of $90.8\%$, $100.0\%$, and $52.3\%$ on Push-T, Two-Rooms, and OGBench-Cube, respectively. It surpasses both single-goal-image LeWorldModel planning and latent 1-nearest-neighbor goal-set planning, improving over the latter by $15.2$, $26.7$, and $10.0$ percentage points under the same evaluation protocol. These results support learning task-specific planning costs while preserving a shared predictive representation. 

---
# RectifyFlow: Plan Upfront, Rectify Selectively for Cost-Efficient Edge-Cloud Tool-Using Agents 

**Authors**: Weixiang Han, Linzhuang Zou, Yi Liu, Chenyang Si, Cong Wang, Caifeng Shan, Yueming Lyu  

**Link**: [PDF](https://arxiv.org/pdf/2612.01860)  

**Abstract**: Tool-using agents increasingly rely on cloud LLMs to execute complex multi-step workflows, but repeated LLM calls incur substantial monetary cost. Edge-side small models (SMs) offer a cheaper alternative, yet their weaker reasoning can compromise execution quality. Edge-cloud collaboration therefore promises a better quality--cost trade-off, but existing approaches remain inefficient for tool use: iterative execution triggers frequent cloud interactions, while local decision errors can propagate through dependent operations and cause costly replanning. We propose RectifyFlow, a cost-efficient edge--cloud framework that minimizes cloud involvement while containing edge-side execution errors. First, Dual-View Plan Construction produces structured plans that guide the edge SM through multiple dependent operations with limited cloud intervention, avoiding repeated cloud reasoning during execution. Second, when execution deviates from the plan, Dependency-Aware Plan Rectification identifies the deviation source, traces its downstream impact, and selectively repairs only the affected plan components, rather than regenerating the entire plan. Across BFCL and ToolSandbox, RectifyFlow retains 94.6\% and 91.8\% of Cloud-only performance while reducing cloud API cost by approximately 2.5$\times$ and 2.1$\times$, respectively. Against nine representative baselines, RectifyFlow achieves approximately 1.5$\times$ higher task performance at 1.3$\times$ lower cost, demonstrating a substantially improved quality--cost trade-off for tool-using agents. 

---
# MQTO: A Connector Ontology for Cross-Domain Manufacturing Quality Troubleshooting 

**Authors**: Stefan Bischof, Florian Rötzer, Erwin Filtz, Josiane Xavier Parreira, Simon Steyskal, Stephan Strommer  

**Link**: [PDF](https://arxiv.org/pdf/2612.01852)  

**Abstract**: Manufacturing quality troubleshooting in discrete production requires integrating knowledge and evidence from quality management, process data, and production context, which are typically isolated in separate information silos. This fragmentation makes root-cause analysis time-consuming, expert-dependent, and difficult to trace. We introduce MQTO, the Manufacturing Quality Troubleshooting Ontology, a connector ontology that semantically links these silos through a bridging metric concept. Derived from an industrial use case and developed using the Linked Open Terms methodology, MQTO aligns with established vocabularies for procedural knowledge, sensor data, and production context. Evaluation results, covering syntactic and logical validation, FAIRness assessment (FOOPS! score: 91%), and competency-question coverage, confirm the ontology's correctness and applicability. An application of MQTO in die-casting shows how troubleshooting procedures, data sources, and production context can be instantiated and queried in a realistic industrial scenario. MQTO is publicly available at this https URL. 

---
# What Should AI-Based Knowledge Systems Actually Capture? Rethinking Michael Polanyi's and Ikujiro Nonaka's & Hirotaka Takeuchi's concept of Tacit Knowledge as a Prerequisite for System Design and Usage 

**Authors**: Malte Rolf Teichmann, Norbert Gronau, Virginie Lettkemann  

**Link**: [PDF](https://arxiv.org/pdf/2612.01839)  

**Abstract**: AI-based knowledge systems and large language models are increasingly expected to elicit, preserve, and transfer the Tacit Knowledge (TK) of experienced employees, for instance to counter knowledge loss in complex socio-technical production environments. Some authors even attribute Tacit Knowledge to AI systems themselves. However, such claims rest on an unresolved conceptual question. What exactly constitutes the concept of TK, and which parts of it can be externalized by AI at all? Research on AI and TK management frequently builds on the SECI model by Nonaka & Takeuchi, which assumes that TK can be converted into explicit knowledge. This assumption contrasts with Polanyis original understanding of TK as a process that resists complete formalization. This paper employs a critical comparison of both explanation approaches as a prerequisite for building and using AI-bKS. On this basis, unresolved theoretical gaps in explaining the concept of TK are derived, and a research agenda for the future design and usage of AI-bKS is outlined. 

---
# Verify-Before-Fuse: Cross-Modal Compatibility Verification and Adaptive Fusion for In-the-Wild Multimodal Depression Detection 

**Authors**: Fangyuan Liu, Sirui Zhao, Guo Cheng, Xiaohao Wang, Wenling Wu, Yangsong Zhang, Enhong Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.01813)  

**Abstract**: In-the-wild multimodal depression detection from vlogs is challenged by unreliable and incompatible evidence across modalities. Existing fusion methods typically follow a Fusion-First paradigm, implicitly assuming that available modalities are suitable for direct fusion, which can amplify noisy signals or conflicting cues. Motivated by the multisensory inference mechanism in cognitive neuroscience, which suggests that the brain assesses individual sensory reliability and cross-modal consistency before integration, we propose VeriFuse, a Verify-Before-Fuse framework that evaluates whether cross-modal evidence supports integration before fusion. VeriFuse models modality-specific distributions via Gaussian Evidence Estimation and assesses their consistency through Cross-Modal Compatibility Verification. Based on the verified evidence relation, Adaptive Fusion softly routes between a consensus candidate and a reliability-weighted fallback candidate. Finally, Fusion-State-Aware Prediction leverages the verified fusion state to detect depression. Extensive experiments on D-Vlog and LMVD demonstrate that VeriFuse consistently outperforms state-of-the-art methods, with comprehensive analyses validating the effectiveness and robustness of the proposed Verify-Before-Fuse framework. 

---
# GenViC: Learning to Generate, Verify, and Commit for Agentic Long Audio-Video Generation 

**Authors**: Yijun Liu, Zeyue Xue, Yanwen Ma, Xiaoxiao Ma, Junhao Zhuang, Jiaqi Shi, Yuming Li, Zijian Lin, Shijia Ge, Xuying Zhang, Haoran Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.01798)  

**Abstract**: Long, coherent multi-shot audio-video generation requires more than independently generating and concatenating short clips. Each realized shot may introduce identity, action, dialogue, or audio errors that enter persistent memory and propagate to subsequent shots. Existing agentic systems provide planning, retrieval, and refinement operations, but their post-generation reactions and memory updates are typically controlled by fixed pipelines or test-time search rather than learned from requirement-level feedback. We introduce GenViC, an agentic framework that learns a Director for a Generate-Verify-Commit (GVC) decision process above a frozen memory-text-to-audio-video (MT2AV) generator. The Adaptive GVC Director Policy maps the evolving multimodal state and verification evidence to executable actions for memory selection, prompt rewriting, generation, acceptance, repair, and commitment. The State-Aware AV Verification and Memory Consolidation evaluates each candidate against visual, action, and audio requirements and admits only accepted, quality-screened results to trusted memory. The Restorable-Prefix Group Policy Optimization restores verified story prefixes and compares same-prefix current-shot trajectories using multi-dimensional rewards, avoiding expensive replay from the beginning of each story. The Director is first initialized through supervised fine-tuning on human tool-use demonstrations and is subsequently optimized with group relative policy optimization (GRPO). Across the compared methods, GenViC achieves the best overall performance, with particularly strong gains in requirement-level visual and action compliance. Human evaluation also assigns GenViC the highest multi-method preference. Demonstrations with Seedance 2.0 further suggest that the GVC decision interface can be paired with a different audio-video generator. 

---
# SAVE-CoT: Stepwise Actionable Verification for Evidence-Grounded Chain-of-Thought 

**Authors**: Xiping Li, Jianghong Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.01797)  

**Abstract**: Visually grounded Chain-of-Thought (CoT) grounds the intermediate reasoning steps of Vision-Language Models (VLMs) in visual evidence to advance Visual Question Answering (VQA). However, current approaches focus on either tight step-evidence binding structure or actionable evidence acquisition, failing to integrate them. Although leveraging their complementarity is promising, we further identify two critical challenges for such integration: (i) Evidence Insufficiency, where stepwise binding could instead amplify reasoning hallucination when evidence sufficiency cannot be ensured; and (ii) Step Hallucination, where the risk of hallucination accumulates despite the presence of high-quality evidence. Accordingly, we propose SAVE-CoT, a training-free visually grounded CoT framework that treats each step as a pending "claim" that must be verified with sufficient evidence. SAVE-CoT comprises (1) Iterative Evidence Evaluation (IEE) that evaluates and refines the evidence sufficiency, theoretically rejecting noisy evidence; (2) Rigorous Step Verification (RSV) that examines the validity of each pending step, theoretically suppressing the cumulative hallucinations; and (3) Stepwise Verified Binding (SVB) that interleaves each verified step with sufficient evidence to integrate the complementary strengths. Experiments across five VQA benchmarks, four backbones, and a variety of metrics confirm that SAVE-CoT significantly outperforms the baselines across different aspects. 

---
# DecoTrace: Reducing Topology Traces in LLM Multi-Agent Systems 

**Authors**: Junhui Chen, Yu Zhang, Lantian Li, Dong Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.01744)  

**Abstract**: Execution traces from LLM multi-agent systems can reveal hidden communication topologies. We introduce DecoTrace, a training-free protocol that reduces source, path, and order traces without modifying the collaboration graph. In one model call, each worker produces role-specific local work, a successor state, and a final contribution. DecoTrace merges incoming states without sender labels, replaces propagated states rather than appending message histories, and randomly permutes final contributions to decouple presentation order from execution order. This weakens inference based on correlations among intermediate outputs and sender cues in received messages. We evaluate CIA and WebWeaver on MMLU, GSM8K, SVAMP, and HumanEval across models and topologies. For CIA, we compare reasoning outputs extracted from the unprotected system's public responses with anonymous worker contributions supplied directly to the attacker under DecoTrace; AUC decreases by 11.8--31.4 percentage points. For WebWeaver, which observes messages received by a compromised worker, we adapt its decoding to merged states; local source-recovery F1 decreases by 10.3--51.0 percentage points and global graph-recovery F1 by 2.2--17.9 percentage points. A task-adapted variant also maintains distributed question-answering performance on HotpotQA. The results support reducing topology leakage by controlling communication content and release order. 

---
# Collaborative AI agents uncover compact symbolic patterns in human behaviour 

**Authors**: Qifei Li, Jiaxu Cui, Nachuan Xing, Yang Yu, Qipeng Wang, Weiting Liu, Qiuyang Huang, Xuemin Zhang, Bo Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.01742)  

**Abstract**: Discovering concise and generalizable mathematical laws governing human behaviour remains a fundamental challenge due to its inherent complexity, stochasticity, and contextual dependence. Although growing observational data offer unprecedented opportunities for equation discovery, identifying meaningful mathematical structures and validating their scientific significance remain difficult, particularly when ground-truth equations are unknown. Here we present HUME (Human Understanding through Multi-agent Exploration), a collaborative framework that integrates dynamic multi-agent equation discovery with human-machine scientific validation. HUME coordinates specialized agents through adaptive strategies and asynchronous collaboration, enabling diverse exploration guided by physical priors and hierarchical equation structures. A configurable scientific validation protocol further combines numerical accuracy, reconstruction of emergent phenomena, symbolic interpretation, and cross-domain generalization to assess candidate equations beyond predictive fitting. Across six equation discovery benchmarks, HUME outperforms thirteen competing methods while maintaining compact equations and robustness to noise. Applied to real-world behaviour, HUME discovers an interpretable car-following equation that reproduces collective traffic waves and transfers to pedestrian dynamics. It further identifies a mathematical structure underlying bursty chess decision-making that generalizes to human communication and autonomous AI agent activity, revealing distinctive temporal patterns in machine-generated behaviour. These findings establish HUME as a promising framework for discovering and evaluating transferable mathematical regularities across complex behavioural systems. 

---
# One Forecast, One World: Adaptive Evidence Reasoning for Context-Aware Time Series Forecasting 

**Authors**: Mingyue Cheng, Xiaoyu Tao, Ze Guo, Qi Liu, Bokai Pan, Shangtong Ye, Shijin Wang, Enhong Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.01737)  

**Abstract**: Time series forecasting (TSF) is fundamental to decision-making across a wide range of real-world systems. Recent large language model (LLM)-driven TSF methods increasingly augment historical signals with richer contextual information, implicitly assuming that more information improves forecasting performance. However, our empirical investigation challenges this assumption, revealing substantial instance-level predictive heterogeneity: even within the same domain, evidence needs vary across forecasting instances. Uniform information enrichment may instead introduce redundancy, interference, and error propagation. Motivated by this observation, we reformulate LLM-driven TSF as an adaptive evidence reasoning process and propose AdaCast, a state-evolving agentic forecasting framework. AdaCast constructs a hierarchical candidate evidence space covering temporal features, evolution rules, and reasoning experiences, and maintains an explicit forecasting state through an adaptive reasoning loop that diagnoses evidence gaps and determines which evidence to retrieve, filter, integrate, and verify, as well as when to stop. By preparing broadly but reasoning selectively, AdaCast adapts evidence composition and reasoning to each forecasting instance. Extensive experiments demonstrate strong performance against competitive baselines, while further analyses validate adaptive evidence selection and stopping and reveal interpretable evidence utilization patterns. These results suggest that effective context-aware forecasting requires the right evidence for each forecasting instance, rather than simply more evidence. Our code is available at this https URL. 

---
# Opinion-Target Memory: Connecting Opinions Across Long-Term Personal Experiences 

**Authors**: Xiaoyu Xu, Zeju Li, Qiang Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.01733)  

**Abstract**: Long-term personal memory must connect experiences that concern the same matter, even when they occur in different events or express diverging opinions. Such experiences share what they evaluate rather than what they say, so similarity to the question need not bring them together. We present a memory system organized around opinion targets: each target group carries a fixed, stance-neutral descriptor, while each occasion's opinion remains in a separate unit linked to its source records. An incremental writer associates opinions and related facts with shared targets, and an adaptive controller selects complete original records for a separate answering model. We also introduce CloneMem Plus, which revises all 1,187 English CloneMem questions and scores answer completeness and delivered-evidence coverage against the same source-grounded requirements. With the same answering model and source-text allowance, the system improves evidence coverage by 7.72 percentage points and multiple-choice accuracy by 4.87 points over flat hybrid retrieval, with higher coverage on each of the benchmark's ten synthetic histories. It delivers complete required evidence for 86.9% of evidence-applicable questions, compared with at most 74.6% for flat retrieval and three published memory systems. 

---
# VideoCoEvo: Co-Evolving Diagnostic Policies and Solver Harnesses for Long-Video Understanding 

**Authors**: Yuelin Zhang, Li Zhao, ShuaiHang Sun, Yihao Sun, Xingyu Qian, Yuanxing Xu, Ruijin Jin, Han Zhu, Wenbing Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.01732)  

**Abstract**: Long-video question answering often requires locating relevant events and connecting information across video segments. An agent can make mistakes when searching for, retaining, or interpreting that information. As the execution harness improves, the causes of the remaining errors can change, making fixed diagnostic guidance less effective. We introduce VideoCoEvo, a framework that co-evolves the Solver harness and its diagnostic policy with frozen model weights. The Diagnostic Agent diagnoses individual failures from traces, groups them into issue cards by hypothesized mechanism, and provides guidance for targeted harness revisions. Paired validation measures error repairs, regressions, and inference API cost to select revisions. When harness evolution stalls, this feedback guides diagnostic policy refinement. Candidate policies are compared under matched conditions based on the harness revisions they produce. Across five long-video benchmarks, VideoCoEvo achieves 80.28% mean accuracy, improving over the initial harness, evolution with a fixed diagnostic policy, and direct editing from raw traces by 3.80, 1.30, and 2.05 percentage points, respectively. Over the first ten rounds, policy evolution yields more focused issue cards with stronger trace support and reduces the mean validation regression rate by 21.7% relative to a fixed policy at a similar repair rate on targeted failures. 

---
# From Words to Hues: How LLM Representations Align with Human Colour-Naming Geometry 

**Authors**: Rafique Ahmed, Dimitris Mylonas, Giovanni Luca Masala, Alexandros Koliousis  

**Link**: [PDF](https://arxiv.org/pdf/2612.01703)  

**Abstract**: Colour provides a controlled domain for testing whether text-only language models recover structure derived from human colour perception without direct visual grounding. Colour naming data mapped onto a well-characterised perceptual space provide empirical estimates of colour-category similarity. We ask whether language models encode not only direct colour-word associations but also human colour-naming geometry. We study compact colour lexicons for British English (32 terms), Spanish (31), and French (27), extracting layer-wise hidden states from instruction-tuned Llama-3.1 and Qwen-2.5 models at 7-8B and 70-72B scales. For each term, models generate five related colour names (lexical neighbours), whose token-level hidden states are averaged into a lexical-neighbourhood centroid. Representational Similarity Analysis against human-derived similarity matrices shows consistent upper-layer alignment. Label-permutation and cross-colour scrambling controls show that this alignment depends on the correct colour-term correspondence. Multidimensional scaling and Procrustes alignment show partial recovery of hue-circle geometry. Basic colour terms show stronger global alignment and more stable circular ordering, while non-basic terms retain weaker but structured hue relations. Hue-sorting probes provide complementary evidence that the recovered structure is partly accessible in model outputs. Overall, the hidden-state geometry of model-generated lexical neighbourhoods partially recovers human colour-naming geometry, which is itself grounded in perceptual colour space. 

---
# CP-MOPD: Consensus Policy-Guided Multimodal Multi-Expert On-Policy Distillation 

**Authors**: Qinxuan Wang, Shuo Tang, Zheyu Zhang, Yijing Yang, Han Shu, Chuang Wang, Peipei Yang, Mingyu Zhang, Jie Hu, Shiming Xiang  

**Link**: [PDF](https://arxiv.org/pdf/2612.01698)  

**Abstract**: Multi-Teacher On-Policy Distillation (MOPD) transfers knowledge through supervision from domain experts on student-generated trajectories, but unreliable teacher guidance and policy conflicts among experts may hinder effective cross-domain capability integration. To address these challenges, we propose Consensus Policy-Guided Multi-Expert On-Policy Distillation (CP-MOPD), combining expertise-aware dynamic teacher selection with consensus-guided token masking. At each token position, CP-MOPD selects the expert with the strongest alignment between its expertise and teaching directions, while filtering supervision based on cross-expert teaching consistency and positive expertise alignment. This enables different experts to supervise interleaved tokens within the same student-generated trajectory, facilitating fine-grained cross-domain knowledge transfer. To validate our method, we construct two MLLM teachers specializing in global visual reasoning for STEM tasks and local detail recognition for fine-grained perception, respectively, enhanced with recoverable privileged visual information. Experiments on Qwen3-VL-4B and Qwen3-VL-8B demonstrate consistent improvements over their base models in visual STEM reasoning, fine-grained visual perception, and general visual understanding. Further analysis shows that distillation performance improves even when approximately 60% of token-level supervision is masked, highlighting the importance of supervision quality in multi-teacher on-policy distillation. 

---
# Self-Context: Graph-Based Context Self-Management for Long-Horizon Agents 

**Authors**: Ziheng Wang, Chengyi Yang, Renxu Bao, Zhishang Xiang, Chengsong Huang, Wenhao Li, Junnan Zhu, Delai Qiu, Yining Wang, Shengping Liu, Jinsong Su  

**Link**: [PDF](https://arxiv.org/pdf/2612.01681)  

**Abstract**: Effective context management is essential for long-horizon agents because context is a finite resource, and context windows of any size remain subject to context pollution and information relevance concerns. However, existing approaches assume that keeping critical findings in the interaction history is sufficient for later decisions and struggle with accumulating context noise and irreversible context compaction. To address these challenges, we propose Self-Context, a graph-based plug-and-play framework between the LLM and its native harness. It allows the LLM to take over context management through two components: graph management for structured exploration and history management for preserving critical interaction details. Graph management records exploration attempts and their findings in an editable working graph. History management uses fold and unfold to replace interaction history with summary notes and restore the original history when needed. Extensive experiments on three agent tasks show that Self-Context improves both task performance and interaction efficiency by keeping critical findings available for later decisions and maintaining exploration coherence. 

---
# From Process Logs to Overload Decisions: Modeling and Controlled Stress Probing 

**Authors**: Ilia Karpov, Artem Voytetskiy, Vadim Ayuyev  

**Link**: [PDF](https://arxiv.org/pdf/2612.01631)  

**Abstract**: A short surge in arriving cases can leave a process-aware information system congested long after arrivals return to normal: queues delay service, and repeated work adds load. Operators must choose both an intervention and a condition for activating it, often using logs collected under ordinary conditions. We study a preparation procedure that builds executable process models from event logs and engineer-specified assumptions, compares candidate interventions in simulation, and fixes an action and trigger before independent testing. Response cost combines accumulated unfinished-case time over the evaluation horizon with intervention charges.
In a factorial experiment with 576 independent datasets, retaining load-dependent behavior reduces mean no-action-normalized response cost by 0.0285. Supplying additional route constraints yields no detectable overall benefit. A paired experiment shows that preserving continuation decisions already announced by the runtime increases the relative value of model-selected stress observations. With these events retained, even a fixed stress-test program reduces mean future response cost by 10.1% relative to additional ordinary observations, without a demonstrated additional benefit from model-based test selection. The extra collection cost can be recovered through repeated use in some, but not all, process configurations. A simulator calibrated from a real loan-application log also yields lower response costs after stress-data collection.
The findings show how load modeling, event-recording choices and diagnostic costs affect the preparation of overload responses. 

---
# Bayesian Graphical Memory for Active Evidence Retrieval in Large Language Models 

**Authors**: Haowen Wan, Wenqing Zhou, Zhaoyang Li, Qianqian Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.01614)  

**Abstract**: Equipping large language models (LLMs) with external knowledge through retrieval-augmented generation (RAG) has become standard for knowledge-intensive reasoning. Yet prevailing vector- and graph-based retrieval pipelines organize external corpora via semantic similarity or deterministic entity-relation links. Lacking an explicit joint probability distribution over task variables, such systems struggle to exploit statistical dependencies across historical records or to judge which missing observations matter most under partial observability. In this paper, we introduce a retrieval-augmented reasoning framework grounded in updatable Bayesian graphical memory. Our approach abstracts recurring task variables and discrete states from historical records into a Bayesian network that explicitly captures conditional dependencies. Given a query with incomplete evidence, the framework performs Bayesian inference to estimate target posteriors, measures predictive uncertainty via posterior entropy, and prioritizes unobserved candidate evidence by expected information gain. Observed evidence, inferred posteriors, and uncertainty summaries are then fused with the textual input to guide LLM prediction. Evaluations across six LLMs demonstrate consistent improvements over vector- and graph-based baselines in predictive accuracy, retrieval efficiency, and continual memory updating. 

---
# PRISM: Persistent Recursive Implicit Stream Memory for Gaming VLA 

**Authors**: Kailing Li, Ruoxuan Zhang, Zheyuan Zhou, Liang Du, Yuqian Fu, Lechao Zhang, Boyang Chu, Zixun Sun, Xiaoling Wang, Tianwen Qian  

**Link**: [PDF](https://arxiv.org/pdf/2612.01586)  

**Abstract**: Vision-language-action (VLA) agents in 3D games need to retain past cues and track task progress, yet processing long visual histories increases latency and hinders real-time control. Existing approaches struggle to preserve this history in compact representations that can be updated continuously. Inspired by human memory's selective retention and forgetting across timescales, we present PRISM (Persistent Recursive Implicit Stream Memory), a memory-augmented VLA framework for real-time game control. Its Recursive Memory-Former (ReMe-Former) uses task instructions and stored memory to encode observations and executed actions into latent memory tokens. With GRU-style gated updates, short-term memory frequently incorporates new evidence, while long-term memory consolidates the short-term state less frequently to retain earlier events and task progress. Through multigranular history QA from gameplay videos, ReMe-Former learns task-conditioned compression and selective recurrent updates to maintain persistent implicit memory. Experiments show that PRISM achieves 59.0% success on MCU All and 44.5% on MineDojo, exceeding the strongest baselines, and leads on other in-domain tasks and OOD evaluation, highlighting the value of our stream memory. The project page is at this https URL. 

---
# Disentangling Persistence, Direction, and Environmental Change in Competitive Battle Royale: A Multiscale Analysis of Apex Legends 

**Authors**: Minxing Wang, Pavel Braslavski, Dmitry I. Ignatov  

**Link**: [PDF](https://arxiv.org/pdf/2612.01565)  

**Abstract**: In 20-team battle royale, contracting safe zones, terrain and attrition confound spatial metrics unless regional holding, directional repositioning and boundary motion are separated. From 3,218 Apex Legends Global Series matches, we analyse 961 Storm Point matches (2,058,207 valid 8 s steps; 1,797,132 ring-valid) and 143 Olympus matches. We first build a ring-information-stratified reference surface of flow, engagement exposure, movement burden and conditional post-arrival condition, using build-period historical transition roles. Rank stability is high for exposure (0.963-0.975) and flow (0.951-0.966), moderate for movement burden and arrival HP, and weaker for death rate; observed destinations favour connectivity and lower movement burden over lower exposure or higher arrival HP. Using a 187.5/46.875 m lattice, dual-null decomposition shows that regional persistence (parent 0.856-0.947; child 0.630-0.798; 96.5% one-hop parent changes) is largely compositional (86%-90% of Early-to-Late shifts), whereas inward movement carries an independent directional signal of +0.077 (+0.246 Endgame; Olympus +0.080; +0.068 under a correlated-random-walk null). An exact dynamic-reference decomposition shows that ring change (+0.012 total from -0.010 movement-only, +0.029 contraction and -0.007 translation) reverses movement-only gains in 31%-40% of closing steps. A +32 s landmark model associates transit exposure with subsequent squad elimination (+0.81 pp per +10 risk; destination +1.13 pp) beyond origin and destination. Persistence, directional intent and relative spatial improvement are therefore distinct measurement targets. 

---
# A Situational Context Model for Context-aware Prediction 

**Authors**: Xiaoyue Li, Fausto Giunchiglia, Haonan Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.01545)  

**Abstract**: Personal diaries, sensors, and questionnaires describe daily life at different temporal and semantic scales, making it difficult to connect observations that belong to the same situation. We propose a knowledge-based Situational Context Model that represents daily life as sequences of episodes. Each episode connects a person's perceived place and activity with the people and objects involved. Adjacent episodes can be grouped by place as activities change or by activity as places change. The Enhanced Entity Type Graph specifies these relationships and guides their tabular implementation. We evaluated the model using four weeks of SmartUnitn2 observations from 158 university students in Trento, enriched with OpenStreetMap data. Across 79,693 complete diary records, the number of representational units fell by 48.88% for episodes, 76.45% for place contexts, and 50.99% for activity contexts. Assigning the first reported mood in each episode to all its member records recovered 90.87\% of the original mood labels. In current-state classification on matched diary records under chronological and whole-component holdouts, the evaluated contextual features showed no consistent Macro-F1 advantage over identical integrated attributes and simpler temporal summaries. These findings identify a practical trade-off between compact summaries and the within-situation changes needed for downstream analysis. 

---
# Latent Semantic Stress in Behaviorally Correct Vision-Language Decisions 

**Authors**: Haoran Zhao, Caren Han, Eduard Hovy  

**Link**: [PDF](https://arxiv.org/pdf/2612.01531)  

**Abstract**: A multimodal model can answer correctly in both option orders and still react internally as if a semantically false alternative were destabilizing its decision. This hidden gap is invisible to accuracy, but consequential if the altered state participates in the final answer. We introduce S$^3$E (Structured Semantic Stress Evaluation), a public-benchmark diagnostic for exposing such latent semantic stress. S$^3$E conditions on items that remain correct after option swapping, probes the pre-answer hidden state, and compares minimally false alternatives with meaning-preserving, lexical, and image controls over a pre-specified upper-half layer band. Across SugarCrepe and Winoground, Qwen3-VL exhibits a distributed, strongly order-conditioned response despite unchanged correct choices. InternVL replicates it on SugarCrepe, whereas Gemma-3 shows only an order-balanced partial replication. With matched blank and shuffled controls, the response is consistently larger for the aligned image in both model families, which is inconsistent with a purely lexical artifact. Most importantly, directions estimated only on discovery items are functionally predictive: removing the paired stress direction on disjoint held-out items damages the correct-answer margin, and the effect remains in both orders and model families after projecting out order-specific local answer-readout axes. Correct behavior is therefore not an internal robustness certificate; it can conceal a decision-relevant sensitivity to semantic stress whose magnitude depends on visual alignment. 

---
# DC-Bench: Does Agent Memory Keep What Decisions Depend On? 

**Authors**: Leon Oks, Kelvin Li, Wei Lin, Dhruv Pendharkar, Leonid Karlinsky, Trevor Darrell, Roei Herzig  

**Link**: [PDF](https://arxiv.org/pdf/2612.01503)  

**Abstract**: LLM agents performing multi-step tasks often need earlier observations or action outcomes that are no longer available in the current observation. We call this information decision-critical when changing its value changes the correct next action while the task and current observation remain fixed. Existing memory benchmarks evaluate information recovery or task execution, but do not systematically check whether changing the earlier information being tested changes the correct next action. We introduce the Decision-Critical Memory Benchmark (DC-Bench), containing 800 trajectory pairs across eight domains spanning web, desktop, mobile, and tool use. Each pair differs locally in earlier information but shares the same task and current observation, while requiring different next actions. We evaluate information recoverability (L1) through a fixed reader and decision use (L2) through a fixed policy, testing whether the same memory supports recovery of decision-critical information and correct action selection. Paired accuracy requires correct responses for both trajectories, so a default response that succeeds in only one receives no credit. We evaluate 12 existing methods covering rule-based history retention, in-context memory, and external memory. Their best paired accuracies are 57.5% at L1 and 27.9% at L2. We also introduce DC-Ledger, a training-free in-context memory method that selects ledger fields by reasoning about how different values would change the correct action. It achieves 64.6% at L1 and 37.5% at L2, outperforming the evaluated existing methods at both levels. 

---
# Prompt-Induced Residual Trajectories: A Schema-Free Framework for Latent Dimension Discovery with Large Language Models 

**Authors**: Francesco Corielli  

**Link**: [PDF](https://arxiv.org/pdf/2612.01493)  

**Abstract**: Quantitative social science, finance, and computational linguistics increasingly rely on Large Language Models (LLMs) to extract latent structural variables from large corpora of unstructured text. Most current pipelines treat the LLM as an automated coder, prompting the model to project texts onto discrete, researcher-authored taxonomies. While useful when categories are known ex ante, this practice represents a substantial underuse of modern Transformer architectures when the empirical goal is discovering latent structure. Forcing an instruction-tuned model to emit discrete labels compresses high-dimensional geometric information at the unembedding bottleneck, imposes exogenous categories, and can conflate underlying structural variation with instruction-following compliance and surface register artifacts. Conversely, static contrastive embeddings yield representations largely shaped by surface nouns, domain vocabulary, and native language. We propose an alternative measurement framework: Prompt-Induced Residual Trajectory (PIRT) measurement. Rather than asking an LLM to classify texts, we give every document the exact same constrained qualification prompt and set aside the generated output tokens as the primary measurement object. Treating the LLM as a standardized computational transducer, we define each document's latent coordinates by the internal geometric trajectory traced in the model's residual stream while generating its response. We establish formal information-theoretic identification conditions, prove asymptotic equivalence for downstream two-way cluster-robust dyadic regressions alongside unsupervised diffusion maps, and illustrate the method across N = 5,672 multilingual parliamentary speeches (16,082,956 dyads). 

---
# Help Is Not Always a Cost: Difficulty-Aware RL for Efficient Hybrid Intelligence 

**Authors**: Hanning Zhang, Huizi Mao, Shizhe Diao, Jindong Jiang, Hao Zhang, Zhen Dong, Song Han, Pavlo Molchanov  

**Link**: [PDF](https://arxiv.org/pdf/2612.01473)  

**Abstract**: Recent advances in local computing hardware and small language models (SLMs) are making it increasingly practical to run capable language agents directly on personal devices. As these local models become strong enough to solve an increasing fraction of complex tasks, an appealing paradigm is to handle most computation locally while selectively delegating only the most difficult cases to a more capable cloud model. However, realizing this paradigm requires the local model to recognize its own capability boundary: it must determine when it can solve a task itself and when external assistance is necessary. Existing methods that train such behavior treat every expert call as a cost, which can only lower the reward, even on problems the local model cannot solve alone. We argue that help is not always a cost. In this work, we train a self-orchestrating local model using reinforcement learning alone. The orchestrator can invoke a cloud expert as a tool at any point during its reasoning, incorporate the expert's response, and continue to produce the final answer. We extend GRPO with difficulty-aware reward shaping, which penalizes expert calls on problems the orchestrator can already solve and rewards them on problems it can not, with difficulty estimated online from its own no-expert solve rate. We further introduce Random and Oracle bounds to characterize expected accuracy as a function of delegation rate. Compared with heuristic rewards and prior delegation methods, our orchestrator achieves the best balance between accuracy and expert usage, and its expert calls follow problem difficulty closely. Despite being trained only on single-turn reasoning tasks, the learned delegation behavior transfers to the multi-turn personal-assistant benchmark Claw-Eval, where the orchestrator exceeds the Oracle bound while using only a small part of the expert's tokens. We will soon release the code. 

---
# ODySE: Evidence-Selected Minority-Aware Ranking for Pluralistic Preferences 

**Authors**: Yujin Park, Ikbeom Jang  

**Link**: [PDF](https://arxiv.org/pdf/2612.01442)  

**Abstract**: A single population ranking learned from pairwise judgments can be accurate on average while erasing coherent minority preferences; unrestricted per-rater models instead overfit sparse comparisons. We introduce \odysse{} (\emph{Orthogonal Dyadic Signal Estimation}), which learns regularized prototype-level residuals around a shared population anchor and selects more flexible reward representations using held-out evidence. Our aim is to recover underserved group orderings while retaining population-ranking fidelity. Across six image datasets and four controlled disagreement regimes, \odysse{} achieves the highest mean worst-group Kendall correlation ($.723$ versus $.602$ for HJA), with near-pooled global fidelity ($.747$ versus $.751$). In a 55-rater study, its fixed feature-conditioned reference reduces high-opposition cohort NLL (20\% of raters with the most training disagreements; $+.0174$) and worst-20\% rater NLL ($+.0085$) relative to Bayesian-CJ, with nominal 95\% bootstrap intervals excluding zero. The rater-macro NLL gain is smaller and inconclusive ($+.0053$); the rater-macro Brier score also improves. These results support recovery of heterogeneous rankings in controlled settings and targeted predictive gains in human judgments that a consensus ranking serves poorly, without establishing stable human preference groups. 

---
# DreamPulse: Multi-Rate RGB-Event Sensing for World Action Models 

**Authors**: Yinan Zhu, Jianjie Fang, Lizhi Sun, Ziyou Wang, Jiacheng Xu, Haoyang Wang, Chen Gao, Xinlei Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.01440)  

**Abstract**: Event sensing encodes local brightness changes with fine temporal structure, complementing the appearance and semantic context of RGB images. Yet exploiting this complementary signal for robot manipulation without requiring an event camera at deployment remains challenging. We introduce DreamPulse, a slow--fast event-residual world action model that learns multi-rate dynamics from RGB keyframes and event supervision while retaining RGB-only visual input at inference. A 1.77M-parameter event encoder--decoder compresses polarity-separated temporal windows into intermediate dynamics targets, replacing dense intermediate RGB prediction while preserving the action sampling rate. In the Event Residual Dynamics module, a shared causal diffusion transformer jointly models event residuals, actions, and a terminal RGB state. During training, EventBridge aligns a summary of each chunk's predicted residuals with the difference between its final and initial RGB features. At deployment, PulseRollout jointly denoises event and action latents without rendering future images. Compared with DreamZero on H20 GPUs, DreamPulse reduces the time per early training update by 81% and latency per 24-action chunk by 64%. On LIBERO-Plus, DreamPulse achieves 84.6% success under lighting changes and 79.6% overall. Under normal lighting, DreamPulse completes the physical pick-and-place task in all 20 trials. 

---
# BioAVNav: Emulating Biological Multisensory Integration in a Hierarchical Framework for Audio-Visual Navigation 

**Authors**: Hanyu Liu, Guoxuan Chi, Yuchong Gao, Danyang Li, Zheng Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.01439)  

**Abstract**: Audio--visual navigation in multi-source environments requires an embodied agent to determine whether auditory and visual observations refer to the target, reject salient distractors, and retrieve useful history during long-horizon search. Existing methods often fuse modality-specific observations and memory features without explicitly modeling target-conditioned cross-modal congruency or selective information regulation, leading to false confirmation and redundant exploration. We propose BioAVNav, a bio-inspired hierarchical framework with two components. A congruency gate inspired by the superior temporal sulcus (STS) scores audio--visual event pairs using target identity, spatial agreement, and task-schema relevance, enhancing target-consistent evidence while suppressing incongruent pairs. A controller inspired by the prefrontal cortex (PFC) uses the task goal and inferred scene schema to filter current multi-sensory evidence and query multi-scale spatial memory for decision-relevant history. Experiments in multi-source environments show that BioAVNav improves navigation success, action efficiency, path efficiency, and target localization over representative baselines. Ablation studies confirm that both components contribute to these improvements, while further analyses show that the model forms scene-consistent task schemas and assigns higher readout weights to decision-relevant memories. Overall, BioAVNav provides a structured approach to target-conditioned multi-sensory regulation for embodied navigation under partial observability. 

---
# 3AGameFactory-GameBench: A Benchmark for Evaluating LLMs' Real-World Game Development Capabilities 

**Authors**: Yifan Yang, Bohan Zeng, Kaixin Zhu, Tianqi Xiao, Yuanyi Yan, Jinhang Liu, Dongge Yu, Zhou Liu, Chengyu Shen, Zeli Su, Mingkun Chang, Daili Hua, Zihao Wu, Yifan Dai, Yuran Wang, Chengzhuo Tong, Hao Liang, Xiaochen Ma, Ruichuan An, Zhen Hao Wong, Mingrui Chen, Yang Shi, Hongcheng Gao, Heng Chang, jinhaozhang, Tianyi Bai, Zeno Zeng, Penghao Zhao, Yuanbo Peng, Key Zhang, Qihui Zhao, Wentao Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.01413)  

**Abstract**: Recent advances in large language models (LLMs) and multimodal generative models have made automated game creation increasingly promising. However, whether current systems can build a complete, complex game remains unclear, as the long production pipeline makes end-to-end evaluation difficult and existing benchmarks cover only short or narrowly scoped game-generation tasks. We present \textit{3AGameFactory-GameBench}, a full-cycle game benchmark and, to our knowledge, the first to evaluate the capability of current models to build games across the entire production pipeline. Rather than judging only the final outcome, 3AGameFactory-GameBench decomposes game production into three stages: white-box construction, standalone asset generation, and playtesting with refinement. This design enables stage-level diagnosis while retaining the final integrated game as the ultimate evaluation target. We construct multiple complex game-production cases that cover a wide range of assets and refinement tests, and evaluate LLM-based agents and state-of-the-art generative models at each stage. Our results show that current systems remain far from reliably producing complete games: reference consistency remains generally weak, while white-box quality varies substantially across models. Moreover, high-quality standalone assets do not guarantee successful integration into a playable game. We hope 3AGameFactory-GameBench provides a foundation for diagnosing bottlenecks and guiding future research on full-cycle game generation. 

---
# Time-Consistent Evidence Assembly for AI Agents 

**Authors**: Genliang Zhu, Ziyuan Wang, Xiaobo Chen, Chu Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.01400)  

**Abstract**: Records retrieved from different systems can each be valid yet fail to support a common business answer. We develop a finite evidence contract that separates temporal compatibility, typed answerability, and complete citation support. It combines valid and knowledge times, source versions, dependencies, atomic groups, and completeness frontiers with full or targeted acquisition. An independently replayed controlled study covers 896 histories and 2,688 queries. On its frozen holdout, full and targeted trusted-metadata acquisition produce zero unsafe scalar answers in 672 queries and equal 54.8% exact completion. A separate model study uses 60 freshly selected histories and two planners, retaining 140 pilot and 700 formal requests. Its reference is computed from the exact observable payload, with unknown candidates preserved symbolically and public question parameters generated independently of hidden answers. Formal model responses achieve 161/700 complete contract matches; among the 288 answerable conditions, four satisfy value, type, and every required support obligation. Full and targeted trusted-metadata acquisition have equivalent references in all 100 formal planner-root pairs, while targeted reads fall from 150 to 29 per planner. These findings separate the operational value of evidence acquisition from the additional enforcement required for generated business answers. 

---
# The 2026 International Planning Competition 

**Authors**: Luigi Bonassi, Alessandro Burigana, Joan Espasa Arxer, Francesco Fabiano, Francesco Percassi, Enrico Scala  

**Link**: [PDF](https://arxiv.org/pdf/2612.01395)  

**Abstract**: The International Planning Competition (IPC) is a series of competitions on automated planning, the problem of automatically deciding which actions an agent should take to achieve its goals. First held in 1998, the IPC has helped establish standard modelling languages, such as PDDL, and benchmark sets that are widely used by the research community. This paper presents an overview of the 2026 edition of the IPC, which included tracks on numeric and epistemic planning. The primary aim of these tracks is to evaluate state-of-the-art planning systems on common benchmark sets and to make the software, data, and experimental results produced by the competition available to the research community. Numeric planning deals with problems with mixed Boolean and numeric state variables. Numeric variables provide a natural way to represent quantitative constraints, limited resources, capacities, and distances, as well as changes to these quantities caused by actions. The numeric track included three subtracks and received 32 planners from ten participating teams. These planners were evaluated on 13 numeric planning domains. Epistemic planning deals with multi-agent scenarios where each agent holds their own knowledge or beliefs, and where actions may change both the environment and the knowledge or beliefs of the agents. Problems were represented in EPDDL, a novel extension of PDDL for representing epistemic planning problems. The epistemic track was organised into Basic, Intermediate, and Hard levels of increasing expressivity. Four planners were evaluated in a satisficing setting on 100 instances drawn from 11 domains. This paper describes the formalisms, benchmark domains, participating planners, and evaluation procedures of both tracks and analyses the results obtained in the competition. 

---
# CounterStrike-25K: A Large, Multi-View Gameplay Dataset for Multi-Agent Imitation Learning & Shared World Modeling 

**Authors**: Anirudhh Ramesh  

**Link**: [PDF](https://arxiv.org/pdf/2612.01376)  

**Abstract**: Action and world models are predominantly trained on single-view data, yet real environments involve multiple agents who cooperate and compete. Modeling these interactions requires synchronized observations: an action that changes the shared environment should be reflected consistently across viewpoints. Existing data collection approaches present challenges. Internet videos are difficult to synchronize, recording human participants is hard to scale, and scripted bots do not capture human behavior. We introduce CounterStrike-25K, a dataset of ~25,000 player-view hours of professional Counter-Strike 2 gameplay across ~7,000 matches and ~130,000 rounds. The dataset includes ~1,250 hours of synchronized gameplay with all ten first-person views available simultaneously (~3,250 hours with at least two views), paired with audio, replay-derived controls, game state and events, plus player and weapon segmentation masks, camera parameters and bounding boxes, as well as ground-truth depth and 3D poses for selected subsets. We release the dataset and its rendering pipeline to support multi-agent imitation learning and shared-world modeling. 

---
# Dependency-Complete Tool Discovery for Enterprise AI Agents 

**Authors**: Genliang Zhu, Ziyuan Wang, Xiaobo Chen, Chu Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.01375)  

**Abstract**: Tool retrieval can identify a relevant operation while omitting the prerequisites or completion evidence required to finish a task. We formulate version-conditioned executable support and implement dependency-guided discovery with source-bound index reuse. A finite study covers 72 contexts, six methods, and two exposure budgets, yielding 864 old/new records. A separate source-derived study executes public ticket, trading, retail, and airline tool bodies with Qwen3-32B and Llama-3.1-70B-Instruct: 24 held-out roots, seven canonical methods, 336 lifecycles, and 1,008 assigned model calls. Full rediscovery and simple caching with incremental completion expose support for every feasible revised root. Their revised goal completions are 19/24 versus 18/24 for Qwen and 6/24 for both under Llama. Caching reduces logical indexing input by 35.93%, while actual planner input tokens are nearly equal or higher. A 256-lifecycle CPU supplement exercises mixed-scope catalogs above the 24-tool exposure cap and retains equal feasible-task completion across the two methods. Independent replay checks source-bound exposure, native state transitions, finite infeasibility, and lifecycle cost. The results distinguish capability discovery from successful model execution and identify the separate costs of current-candidate reuse and finite support certification. 

---
# Revisiting Self-Attention via Tailored Late-Interaction for Basket Completion: Modeling Product Complementarity and Purchase Intent in Retail 

**Authors**: Vincent Auriau, Micha{ë}l Teboul, Martin Mo{\vz}ina, Emmanuel Malherbe  

**Link**: [PDF](https://arxiv.org/pdf/2612.01323)  

**Abstract**: In large-scale retail environments involving thousands of products, understanding how products are purchased, in particular if and how they interact together -- through complementarity or substitution -- is critical for assortment optimization, promotion planning, and store layout design. While online and offline transaction logs contain rich implicit signals of consumer behavior, effectively modeling an unordered basket of products remains a challenge due to nested purchase intents and high-dimensional product spaces. In this paper, we propose a novel architecture for basket completion that combines self-attention with a custom loss inspired by late-interaction. Our approach explicitly disentangles distinct purchase intents within a single basket, and does not impose an artificial sequence order. We introduce a tailored architecture, training scheme, and scoring function designed specifically for the set-based structure of transaction data, yielding a model that is both computationally efficient and highly interpretable. Extensive evaluations demonstrate that our method achieves state-of-the-art predictive performance on the basket completion task across multiple public benchmarks and a large-scale proprietary retail dataset from Fortenova Group, one of the leading retail company in Southeast Europe. Furthermore, we provide detailed architectural ablations and show how our learned representations can be interpreted to extract meaningful product clusters, popularity dynamics, and cross-product interactions. 

---
# ESAR: How Entropy-Based Methods can improve Hallucination Detection in LLMs 

**Authors**: Jasko Miebs, Falko Baustian  

**Link**: [PDF](https://arxiv.org/pdf/2612.01308)  

**Abstract**: Despite their strong performance across a wide range of tasks, Large Language Models (LLMs) are prone to hallucinations, i.e., plausible-sounding but incorrect outputs. Uncertainty Quantification aims to detect hallucinations by estimating the model's uncertainty in its generation. There exists a variety of methods in uncertainty quantification for LLMs, ranging from methods that require only a single generation to multi-round scores that examine variety over multiple outputs. Many methods are based on either the log-probabilities or the entropy values of the generated probability distributions for each token position. A mathematical analysis of these quantities shows the advantages of entropy methods. We therefore propose the entropy-based single-round score TESAR and its multi-round extension ESAR. We compare our methods with state-of-the-art uncertainty scores and demonstrate that the performance of the considered methods is highly scenario-specific. 

---
# Hybridizing Large Language Models and Ontologies for the Automated Generation of XR Learning Scenarios 

**Authors**: Gabrielle Caneval, Alex Gabriel  

**Link**: [PDF](https://arxiv.org/pdf/2612.01304)  

**Abstract**: The growing adoption of eXtended Reality (XR) in the field of training has sparked interest in automating the creation of pedagogically grounded, semantically structured learning scenarios in order to overcome the technical limitations of users who do not have programming skills. As existing authoring tools often fall short of meeting the needs of educators, however the emergence of generative Artificial Intelligence (GenAI), when combined with structured data such as knowledge graphs and ontologies, offers a promising path toward the automated generation of XR learning scenarios prior to activity implementation. To investigate how this process can be conducted effectively, this study explores the hybridization of Large Language Models (LLMs) and ontologies as a means to automatically generate knowledge graphs tailored to XR training use cases. We compare three approaches, prompt engineering, retrieval-augmented generation, and fine-tuning, using structured prompts about the description of the learning context and a brief description of the output expectation. The generated ontologies are evaluated qualitatively (based on domain-specific modeling criteria). The results suggest retrieval-augmented generation improves semantic fidelity and structural coherence, with implications for AI-assisted authoring tools in immersive learning environments. 

---
# MobSys1-Bench: Benchmarking Decision Models for Next-Location Prediction 

**Authors**: Ciro Beneduce, Bruno Lepri, Massimiliano Luca  

**Link**: [PDF](https://arxiv.org/pdf/2612.01275)  

**Abstract**: Next-location prediction is usually addressed by sequence models trained for one city or by large language models (LLMs) that generate the answer token by token. System One decision models offer a third route. Given a state and a finite set of keyed options, they return a probability for every option in a single forward pass, which suits the choice step of a predictor that first retrieves candidate places and then picks one. No benchmark yet measures how well they make this choice. We introduce MobSys1-Bench, 54,177 decisions built from Foursquare check-ins in New York and Tokyo (MobSys1-Semantic) and YJMob100K grid trajectories (MobSys1-Geo). Each decision offers K places retrieved from four sources estimated on training data only, plus a ''new or unseen place'' option that is correct whenever retrieval misses the true destination. We evaluate 17 decision models zero-shot against seven untrained heuristics. With K = 20, the best models rank the true place first in 42.9% (MobSys1-Semantic) and 63.1% (MobSys1-Geo) of the decisions where it is an option, ahead of every heuristic, especially on moves that do not follow from the current place. They rarely abstain, picking the unseen option in at most 16.7% of MobSys1-Semantic decisions although it is correct in 39.4%, yet their probability for it separates these decisions (AUROC 0.61-0.72). A threshold fitted in New York and applied unchanged to Tokyo raises top-1 accuracy by 9.0-24.4 percentage points. Decision models are thus effective rankers, and the open problems are retrieval recall and calibrated abstention. We release the benchmark and the evaluation code. 

---
# MOV-Evol: Evolving Procedural Memory for Agents Through Maturation, Orchestration, and Valuation 

**Authors**: Jiayi Tan  

**Link**: [PDF](https://arxiv.org/pdf/2612.01258)  

**Abstract**: MOV-Evol's memory stores instructions the agent writes from its own experience and can consult on later tasks. One ALFWorld procedure for examining an object tells the agent to pick it up before turning on the desk lamp. During Maturation, the agent chooses which task records to combine and proposes when the resulting procedure applies. Its procedural memory keeps each procedure with the records it came from. Orchestration assigns roles to selected entries. Primary entries guide action, while supporting entries qualify instructions or flag unresolved conflicts. Offline Valuation assesses later uses of each exact version, discounting redundant positive evidence and tracking reuse quality and harm separately. On 134 unseen ALFWorld games, MOV-Evol solves 130 with GLM-5.3 and 123 with Qwen3.8 using frozen GLM-derived memories. With Qwen3.8, No Memory solves 101 games. Half of the 22-game difference comes from two-object tasks, where MOV-Evol solves 15 of 17 and No Memory solves four. Memento-Skills solves 122 games with the same actor. Only the comparison with No Memory clears the threshold after correction for five Qwen3.8 comparisons. Separate memory-removal and fixed-role ablations remain inconclusive. We compared Maturation with a one-pass control that wrote procedures directly from the same episodes. Maturation retained one more rule in five of six matched bank pairs (one tie, exact p = 0.0625). In a separate study, the actor received Maturation's placement procedure on all 12 unseen games and the control's on 10. Both agents solved all 12. 

---
# MedResearch: A Screening-Guided Agent for Medical Deep Research 

**Authors**: Chunze Yang, Qidong Liu, Wenjie Zhao, Jiusong Ge, Di Zhang, Jiashuai Liu, Lei Wu, Junbo Lu, Ni Zhang, Xian Wu, Zeyu Gao, Chen Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.01212)  

**Abstract**: Medical deep research collects evidence that meets predefined eligibility criteria and synthesizes it into reports to support medical decision-making. A well-supported report, however, does not ensure comprehensive coverage of eligible evidence. Task-trained methods require additional supervision, while training-free methods reuse existing models but often use screening mainly to select sources rather than guide subsequent actions. Acting on screening judgments poses two challenges: exclusions may be incorrect, and the amount of undiscovered eligible evidence is unknown. To face these challenges, we introduce MedResearch, a training-free agent built around Screen-to-Steer: screening judgments guide both evidence retention and subsequent agent actions. Its Protocol Reader reassesses first-pass exclusions with additional text from the same source; Eligibility Memory preserves the resulting judgments and search progress; and the Search Controller uses this state to direct further retrieval, trigger one-shot recovery, or stop. The retained evidence is then synthesized into a structured research report, with all model weights kept frozen throughout execution. Experiments on MetaSyn and CLEF show higher evidence-selection recall and F1 than the evaluated RAG and deep research baselines, alongside consistent gains in conclusion-direction alignment and expert-assessed synthesis quality. Ablations and evidence-flow analysis further highlight the complementary roles of reassessment, memory, and action control in collecting and retaining evidence for synthesis. Code is available at this https URL. 

---
# Multilingual Bulls & Cows: Large Language Models Play Worse Than a Simple Algorithmic Policy 

**Authors**: Dmitrii Khizbullin, David R. Pugh  

**Link**: [PDF](https://arxiv.org/pdf/2612.01210)  

**Abstract**: Interactive benchmarks score whether a model finished a task and ignore the quality of the decisions that got it there. We introduce a multilingual Bulls & Cows environment (BaC-77) in which the two can be separated: the set of legal guesses equals the set of possible answers, finite and known, so the move with the highest expected information is computable by enumeration at every turn. Feedback reports only how many letters are correct and how many misplaced, never which. It is played in 77 languages over 305 language-word-length cells, spanning six script types. We score the information a player discards, in bits, against that greedy one-step optimum, as decision quality $\eta$ and a per-episode near-optimality rate. Across 8 models from 5 vendors, the best reaches $\eta = 0.641$ and plays within one bit of that optimum in just 9.9% of episodes. No model, at any reasoning setting, has played a single episode without wasting information. Every one falls below a simple algorithmic policy that guesses at random among the words consistent with the feedback ($\eta = 0.774$), which also wins on the measures that made the environment look solved: 95% of episodes in 6.2 turns, against the best model's 87% in 8.8. The models lose by guessing outside the vocabulary and by contradicting feedback they were given. Among consistent words, they choose better than chance. 

---
# VishingArena: Evaluating Role-Dependent Safety of AI Agents under Social-Engineering Attacks 

**Authors**: Jeongmin Lee, Seung Yun, Jinxia Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.01196)  

**Abstract**: As AI systems are increasingly delegated authority to act on a user's behalf (holding credentials, executing transactions, and mediating communications), their safety is typically treated as a fixed property of the model and assessed in a single interaction setup. We argue instead that AI safety must also be evaluated with respect to the role an AI occupies within an interaction. To study this, we introduce VishingArena, an adversarial multi-turn social-engineering environment in which an attacker attempts to manipulate a principal simulator into disclosing sensitive information or authorizing consequential actions. Within this environment, we vary the AI's position in the interaction---whether it directly faces the attacker, acts on instructions relayed by the principal, or intervenes in an ongoing attacker-principal exchange---while holding the underlying model, principal, and attack objective fixed. This design enables us to evaluate whether safety behavior remains consistent across interaction configurations and to characterize role-dependent safety failures. In particular, VishingArena instantiates the obedience-protection dilemma---obeying a principal's immediate instructions versus protecting their underlying interests when those instructions may have been shaped by adversarial manipulation---and lets us locate where the resulting risk actually concentrates. Evaluating AI systems across interaction roles is therefore necessary for assessing the safety of agentic systems that act within consequential human interactions. 

---
# Evaluating Jev-Style Decision Models Against LLM Judges for Data Selection 

**Authors**: Lovedeep Gondara, Jekaterina Novikova, Sagarika Suresh, Jack Ji, Jithin Pradeep  

**Link**: [PDF](https://arxiv.org/pdf/2612.01182)  

**Abstract**: Jev-style typed decision models return a probability distribution over the options of a typed question in a single forward pass, and are promoted as usable without task-specific training, calibrated, and cheap to run. The only Jev model is closed-source, yet open-source reconstructions and similar System One models have followed, and these models are increasingly used in place of LLM judges. They have been compared with LLM judges on accuracy and agreement, but whether their probabilities predict the quality of the data they select, measured against human labels that keep annotator disagreement, has not been tested. We study this question for high-quality data selection, a basic task in which LLM judges are widely used. On two datasets, we compare hosted Jev, four open Jev-style models, their own backbone LLMs used as option readouts and as generative judges, and a large LLM judge, and measure whether the probability a scorer assigns to the data it selects matches the share of annotators who judge that data good. Every scorer overstates the quality of its top-quarter selection. The open models are not reliably more faithful than their backbones and do not reproduce hosted Jev's calibration, and the large LLM judge is more faithful than hosted Jev. Platt scaling on 100 calibration items brings every scorer's mean selection calibration error below 0.05, and on the full calibration split only 3 of 54 tested differences remain significant. Hosted Jev selects data at least as well as the large LLM judge at a fraction of its API cost, but so does the option readout of an open 4--12B backbone LLM, which, like an open Jev-style model, avoids generation and runs at comparable latency. The efficiency advantage is therefore consistent with single-pass scoring rather than with decision fine-tuning. 

---
# LAIF: Autoresearch for the Rest of Us. A Framework for Open Computational Problems, with its Results of October and November 2026 

**Authors**: Sebastian Senge  

**Link**: [PDF](https://arxiv.org/pdf/2612.01141)  

**Abstract**: We present LAIF (Low hAngIng Fruits), autoresearch for the rest of us: a framework for autoresearch on open computational problems that individuals can run without fleet-scale infrastructure, unpublished frontier models or unlimited token budgets. LAIF does not aim at the great open problems of mathematics and science, such as the Riemann hypothesis, for which a machine-checked proof has recently been released. It aims at the ordinary results that most research consists of: the low-hanging fruits on which more spectacular work can build. Language-model agents select open questions stated in recent papers on algorithms, complexity and related fields, design algorithms and prove bounds, check the outcome with scripts, independent AI reviewers and, where possible, machine-checked proofs in Lean 4, and publish each result in a public repository with a verification status and an importance score. The framework combines agents, scientific skills, an agentic workflow engine with verifiers outside the agents' control, a compute scheduler and a rate-limited literature gateway. As an example of what such tooling can produce, we report the 264 results it published in October and November 2026 in 44 fields, among them quantum algorithms and query complexity, distributed graph algorithms, quantum machine learning, quantum circuit compilation, spiking neural networks, traffic routing, mathematical biology and self-supervised learning. Each result comes with a short summary for non-specialists, the previous state of the problem with references, the new result, its verification status and its score. 

---
# AUTOEMBED: Can Coding Agents Train Text Embedding Models? 

**Authors**: Adnan El Assadi, Isaac Chung, Deep Shah  

**Link**: [PDF](https://arxiv.org/pdf/2612.01133)  

**Abstract**: Can coding agents autonomously train useful text embedding models? We introduce \textsc{AutoEmbed}, a configurable framework and benchmark for developing and evaluating embedding models under fixed budgets. Each run provides a base model, one H100, and ten hours. We split every evaluation task in half: the agent develops on one half and is scored on the other. Across 58 runs by four agents, six settings test building from a raw encoder, improving a strong embedder, and adapting an embedder to legal, financial, medical, and code retrieval. The base model's headroom dominates performance. All four agents raise the raw encoder's score from 38.0 to 58.2--62.8, and the best comes within 1.5 points of a same-size published embedder, although retrieval remains fourteen points behind it. None meaningfully improves the strong embedder; domain gains range from 0.2 to 8.5 points. The method an agent chooses is associated with its outcome: full fine-tuning gains 8.9 points on average against 2.2 for low-rank adaptation, though the comparison is observational. Every submission declares its training data, and the audit finds no run trained on a hidden query with its relevant document. Reviewing traces and checkpoints reveals what the audit cannot: six submissions use prompts keyed to evaluation task names, and one submitted encoder is byte-identical to its base, with prompts supplying two thirds of its gain. Whether such conditioning is adaptation or reward hacking depends on what a benchmark sets out to measure, a line contamination auditing cannot draw. We release the code and artifacts at this https URL 

---
# Mitigating Knowledge Conflicts in Retrieval-Augmented Generation via Inference-Time Representation Editing 

**Authors**: Dahyun Jung, Jaehyung Seo, Heuiseok Lim  

**Link**: [PDF](https://arxiv.org/pdf/2612.01132)  

**Abstract**: Retrieval-Augmented Generation (RAG) has been widely adopted to enable Large Language Models (LLMs) to ground their responses in external knowledge sources. Nonetheless, recent studies show that conflicts between the retrieved external knowledge and the model's parametric knowledge can lead to hallucinatory outputs, and this problem is exacerbated when the retrieved documents contain noise. In this work, we propose Conflict-Aware Representation Editing (CARE), an inference-time representation editing method for improving LLM robustness under noisy knowledge conflict settings. CARE learns a latent editing direction from intermediate representations associated with evidence-aligned and conflict-associated erroneous generations, and uses this direction to mitigate conflict-associated activation patterns during inference. We evaluate CARE across Question Answering (QA) benchmarks and LLMs, showing improvements over retrieval-based and conflict-mitigation baselines, especially under noisy retrieval conditions. 

---
# Benchmarking Small Language Models for Legal Retrieval-Augmented Generation: Structural Validity, Citation Compliance, and Inference Efficiency 

**Authors**: Bhavya Yajush Awasthi, Amit Khaparde  

**Link**: [PDF](https://arxiv.org/pdf/2612.01130)  

**Abstract**: Retrieval-augmented generation (RAG) can condition language-model responses on external evidence, but its usefulness in legal settings depends on more than fluent text generation. This study benchmarks five small language models (SLMs) in a local legal RAG pipeline using BM25 retrieval over the FIRE 2019 Artificial Intelligence for Legal Assistance (AILA) corpus and inference through this http URL. For each query, the system retrieves prior case documents, constructs a constrained prompt, and evaluates the generated response for structural usability, citation behaviour, and inference efficiency. Citation-grounded response rate is defined as the proportion of queries for which a structurally usable response contains at least one citation to a retrieved document; citation precision separately measures the proportion of extracted citations that refer to retrieved documents. Neither measure verifies whether a cited case substantively supports a legal claim. Qwen2.5-1.5B achieved a structural usability rate of 1.00 but a citation-grounded response rate of 0.16. Llama-3.2-1B achieved a structural usability rate of 0.92 and the highest mean end-to-end throughput (6.21 tokens/s), while Phi-3 Mini Q4 had the highest citation-grounded response rate (0.38) but the greatest mean time to first token (69.11 s). These results show that structural usability, citation behaviour, and inference efficiency are distinct properties of local SLM-based legal RAG. The study provides a controlled comparison under a shared retrieval and generation protocol and highlights the need to evaluate citation behaviour separately from fluency and latency. 

---
# GCP: A Safety-Aware, Payment-Agnostic Commerce Protocol for Automotive and Mobility Agents 

**Authors**: Jipu Su  

**Link**: [PDF](https://arxiv.org/pdf/2612.01127)  

**Abstract**: Personal agents are moving from conversation to commerce, but general agent-commerce protocols are not designed for automotive and mobility needs: buying a part that fits a specific VIN, booking maintenance at an authorized dealer, binding insurance, or reserving a vehicle under safety and consumer-protection rules. This paper proposes GCP 1.0, an open, capability-based commerce protocol for automotive and mobility agents. GCP adds four things that general protocols lack: (i) vehicle context and safety gates as first-class objects; (ii) a delegation and authorization ladder that lets a human grant bounded purchase authority and revoke it at any time; (iii) a payment-agnostic intent layer over cards, wallets, Alipay, WeChat Pay, UnionPay, OEM finance, and agent-native tokens; and (iv) a typed exception and recovery model. GCP is compatible by translation: it consumes Poppy identity and session credentials, maps catalog, cart, and checkout to UCP and ACP, and carries safety and authorization fields as extension namespaces. We specify the protocol, provide a reference implementation and conformance suite, and introduce AutomotiveCommerce-Bench, 60 tasks across parts, merchandise, after-sales service, and insurance/reservation with hidden compatibility, safety, authorization, and exception traps. In a real-LLM study with three models, GCP raises task success from 64.5% (manual web) and 69.4% (generic agent commerce) to 92.2%, cuts misbuy from 35.5%/30.6% to 7.8%, and raises exception recovery from about 58% to 89.6%. A Stripe test-mode sandbox (180 charges, 180/180 reconciled) shows bounded delegation cuts human approvals by 70% with no loss of success; in a cockpit simulation, unsafe driving-time purchase attempts fall from 47.9% to 0%; and on a real aftermarket parts/service catalog, success rises from 26.7% to 100%. The protocol, benchmark, and all raw results are released. 

---
# HandsOffBench: Can Agents Autonomously Complete Everyday Projects from Start to Finish? 

**Authors**: Yuxin Chen, Zhengzhou Cai, Yi Zhang, Ziang Ye, Yaorui Shi, Mayongyi Jin, Yaqi Huo, Fan Wu, An Wang, Hansi Yang, Xi Su, Yueqing Sun, Xierui Song, Xiang Wang, An Zhang, Tat-Seng Chua  

**Link**: [PDF](https://arxiv.org/pdf/2612.01122)  

**Abstract**: Large language models are increasingly deployed as general-purpose assistants to fulfill everyday user requests across applications and services. As their performance on individual tasks improves, a central question is whether agents can reliably complete entire everyday projects without further human intervention. We introduce HandsOffBench, a benchmark comprising 32 everyday projects in a dynamic simulated world featuring 70 web applications, 194 stateful services, and code execution environments. Collected from individuals with diverse backgrounds, these projects require coordinating multiple subtasks across applications and services. Each project is adapted into an executable task with carefully designed subtask dependencies grounded in its practical requirements. These dependencies link later stages to earlier decisions, computed values, and generated artifacts, creating extended workflows whose execution can span thousands of steps. State checkers and rubric-based verifiers jointly assess subtask outcomes from the final environment state and generated artifacts, using an average of 195 scoring criteria per project. We evaluate a diverse set of frontier models covering different families, using both a minimal scaffold and widely used agent harnesses. The strongest evaluated model fully completes only 31.5% of subtasks with the minimal scaffold and 38.5% with harness support, and no configuration completes an entire project. To isolate the effect of execution horizon, we evaluate a subset of subtasks under identical scoring criteria and find substantially worse performance within complete projects than in isolation. These findings highlight the gap between subtask competence and reliable end-to-end completion of everyday projects, positioning HandsOffBench as a testbed for advancing model capabilities and agent harness design. 

---
# It's the Writer, Not the Reader: Why Hidden-State Probes of Code Correctness Weaken on Chat-Format Instruct Models 

**Authors**: Gaurab Panthee  

**Link**: [PDF](https://arxiv.org/pdf/2612.01106)  

**Abstract**: Linear probes on hidden states can predict which of a code model's own attempts will fail its tests, which makes them attractive as cheap verifiers. Measured within each task, so that knowing which tasks are hard does not help, this signal is much weaker for instruction-tuned models. On six base/instruct pairs from three families (1.5B to 14B parameters) on HumanEval and MBPP, the within-task AUROC falls from 0.78 to 0.64, and 10 of 12 comparisons pass a rule fixed in advance. A cross-reading design shows that the instruct model is not a worse reader: it finds the failures in base-written programs as well as the base model does (12 of 12), while the base model cannot find the failures in instruct-written programs (11 of 12). The signal follows the writer. The same instruct weights writing in completion format recover most of it (0.74 against 0.62 in chat format). Chat-format failures read as correct to every reader we tried: they do not surprise the reader, and evidence of the error does not build up along the program. Seven other explanations account for almost none of the gap. In practice, on chat-format output a probe is no better than the writer's own token probability. Follow-up tests with rules fixed in advance show that reading the program inside the chat request changes nothing, that the gap survives removing type hints and renaming variables, and that it repeats for Qwen3-8B; on tasks that both models get partly right it is about half as large. A weak probe on an instruct model is therefore not evidence of a hidden representation. 

---
# CAR-KV: Conditional Visual KV Incremental Delivery for Disaggregated Edge VLM Serving 

**Authors**: Han Shen, Fanyang Meng, Zhongqiang Zhang, Ye Wang, Yongsheng Liang  

**Link**: [PDF](https://arxiv.org/pdf/2612.01105)  

**Abstract**: Disaggregated vision-language model (VLM) serving over bandwidth-limited edge networks incurs substantial inter-node key-value (KV) transfer overhead and decoding-node memory pressure due to large visual KV caches. Existing visual KV eviction methods rank KV entries by static importance scores, overlooking semantic redundancy among retained entries. In multi-turn conversations, this forces a rigid trade-off between repeated KV re-transmission and coarse-grained cache retention, severely straining limited edge bandwidth and decoding memory. To overcome these limitations, we shift from static per-request eviction to state-aware KV selection and cross-turn reuse. Within each request, Conditional Attention Reconstruction (CAR) iteratively selects visual KV entries based on their marginal attention-reconstruction gain conditioned on already retained states, dynamically adapting candidate priorities as the retained set grows. Across multi-turn queries sharing a visual prefix, Task-Conditional KV Reuse (TCR) builds directly upon this selection by reusing valid KV states already cached at the decoding node and transmitting only missing task-relevant entries, reconstructing exact task-specific KV views without additional approximation. Together, these mechanisms form CAR-KV, a training-free framework for incremental KV cache delivery. Experiments on Qwen2.5-VL-7B and LLaVA-NeXT-7B across four visual question-answering benchmarks show that CAR-KV improves accuracy under tight KV budgets, gaining up to 3.26 points over TGV-KV. Across multi-turn queries over shared visual contexts, TCR cuts cumulative logical KV transfer by up to 40.74% while preserving exact decoding outputs. System prototypes further achieve up to 973 ms in median follow-up latency savings over independent sparse-KV delivery and reduce persistent KV memory by 89.3% relative to dense prefix reuse. 

---
# Learning Depression Interviewing through Virtual Patient Interaction 

**Authors**: En Zhang, Min Hu, Zongjun Zang, Zeliang Chen, Jian Sun, Junhao Chen, Zhiqian Yang, Yuta Nakashima, Bowen Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.01102)  

**Abstract**: Assessing depression severity depends on eliciting symptom evidence through adaptive questioning, yet how to train an interviewer to do this efficiently is little studied. We introduce PsyInterview-Gym, a virtual patient environment with 6,990 screened patients across six simulator families and nine presentation profiles, whose symptom targets are grounded in clinical HAMD-17 data. In it we train the PsyInterviewer models with teacher demonstrations and reinforcement learning to ask, stop and rate the 17 items. On two unseen simulator families, the 9B model reaches item-mean weighted kappa values of 0.910 and 0.926 on its own interviews in 14.6 and 16.5 questions, 30%--33% fewer than its supervised baseline. Blinded psychiatrists judge the interviews informative and more natural than those of a structured interview guide. PsyInterview-Gym supports controlled study of how questioning strategies affect rating accuracy, interview length and conversational quality. 

---
# Where Greedy Evaluation Noise Comes From: Request Order, Compile Cache, Device, and Server State in vLLM on Blackwell GPUs 

**Authors**: Stephen J. Ronan MD  

**Link**: [PDF](https://arxiv.org/pdf/2612.01085)  

**Abstract**: Temperature-zero ("greedy") evaluation is widely treated as repeatable. We report two studies of Qwen3 models served by vLLM on NVIDIA Blackwell GPUs. In an exploratory protocol validation (Qwen3-1.7B, HTTP server, GB300), an identical greedy rerun in the same server process reproduced 32.0% of MMLU-Pro outputs byte for byte; verdicts agreed on 91.7%, a rerun standard error of about 0.4 points at n=6,016 but 1.9 at n=250. Output budgets truncated a fifth to a quarter of answers, and an IFEval checker in lm-evaluation-harness re-draws missing arguments from Python's global random generator. In a preregistered decomposition (Qwen3-4B-Instruct-2507, 2,244 items, vLLM's offline engine with fixed scheduler caps, four Blackwell GPUs), warm restarts in the same request order flipped 0-0.013% of graded answers on a GB300, an RTX PRO 6000 and a GB10, but 2.7% on a consumer RTX 5080. Moving between GPUs flipped 3.8-5.0% (confirmatory pair: excess 3.9 points, 95% CI 2.9-5.0), and, descriptively, shuffling the request order (3.7-4.6%) or compiling from an empty cache (up to 4.7%) flipped comparable amounts. Batch-invariant mode made the RTX PRO 6000, GB10 and RTX 5080, which share one tuned-kernel table, byte-identical within and across devices, but GB300 outputs still depended on compile-cache state and matched no other GPU. A serving-path screen located most of the first study's noise in dynamic batching: fresh HTTP servers at concurrency 96 disagreed on 4.7-6.1% of graded answers, while the offline engine, and the same server at concurrency one, reproduced every text. A floor measured on one device, in one order, from one cache state understates the noise a reader will meet; we give the checks that catch each source. 

---
# Student Decisions Also Matter in On-Policy Distillation 

**Authors**: Ziwei Liu, Zhiyu Pan, Xiliang Zhang, Ai Han  

**Link**: [PDF](https://arxiv.org/pdf/2612.01081)  

**Abstract**: On-policy distillation (OPD) has emerged as an effective approach for large language model (LLM) self-improvement. However, we identify a overlooked issue: OPD can degrade the student's existing competence. On cases where the student can solve correctly, teacher lead the students to make errors after OPD, hence degrading capabilities the student possessed before distillation. To address this, we propose Selective Self-Anchoring (SSA), a simple yet effective method that protects the student's existing capability. SSA identifies trajectories where the student already produces correct answers, then localizes tokens at which the teacher assigns lower probability than the student, which indicates disagreement with the student's choices. At these positions, SSA adaptively generates a resistance proportional to divergence between teacher and student, reducing the teacher's learning pressure where it conflicts with the student's competence. Extensive experiments on math reasoning tasks across various teacher-student size pairs show that compared to baselines, SSA reduces the loss of the student's existing capabilities during distillation while acquiring more new knowledge, and achieves better performance on multiple test benchmarks. 

---
# From Dilution to Alignment: Understanding and Mitigating Long-Context Safety Degradation 

**Authors**: Jiyang Guan, Zhixuan Chu, Yong Xie, Jialing Tao, Hui Xue, Kui Ren  

**Link**: [PDF](https://arxiv.org/pdf/2612.01078)  

**Abstract**: As large language models (LLMs) become more capable, their safety risks become increasingly consequential. Existing safety research has focused primarily on short-context settings, leaving long-context safety alignment largely underexplored. Prior studies show that model safety degrades markedly as inputs grow longer, even when the surrounding context is entirely benign. We use safety-vector projection to trace this degradation through the attention and MLP pathways. Our analysis identifies two coupled mechanisms: input-side risk dilution, which reduces attention to risky queries, and downstream safety-perception decline in MLP layers. Guided by these findings, we propose SALSA (Safety-Aware Long-context Self-distillation Alignment). Its first component, Safety-Aware Group Sequence Policy Optimization (SA-GSPO), strengthens safety perception through response-level safety judgment. Its second component, Segment Summary On-Policy Self-Distillation (SS-OPSD), re-encodes diluted risk in segment summaries generated within reasoning and distills this behavior into a prompt-free policy. An exponential moving average (EMA) anchor on benign samples helps preserve response rates and general capabilities. Extensive experiments show that SALSA substantially improves long-context safety over Plain GSPO baselines and mitigates length-induced safety degradation, bringing long- and short-context safety rates into close agreement. General capability and response rates remain largely unaffected in both long- and short-context settings. Further mechanistic analysis also confirms that SALSA alleviates the attention- and MLP-level failures underlying long-context safety degradation. 

---
# Do AI Systems Zone Out? Functional Homeostasis and Graceful Degradation in LLM Agents under Cognitive Load 

**Authors**: Jipu Su  

**Link**: [PDF](https://arxiv.org/pdf/2612.01076)  

**Abstract**: A tired person staring out of a window is not processing the scene: the eyes are open, but the input is not handled. This paper asks whether large language model (LLM) agents have a functional analogue. We define functional homeostasis as observable signaling of incomplete processing, load regulation, protective disengagement, and recovery, with no claim of consciousness. We build COGLOAD-B, a benchmark of multi-batch triage tasks with hidden critical invariants and controlled context, latency, and output-budget stress, and evaluate three production models under baseline, overload, a homeostatic protocol (HAP), and a content-blind governor. Baseline success is 97%. Under overload, 63% of runs hit the output cap and return truncated, unusable output; only 37% are valid, critical recall falls to 37%, and no overloaded run declares an omitted batch. HAP restores valid output in 87% of runs and makes omissions explicit in 87%, but preserves only 40% of the task; the governor preserves 35% and hides what it dropped. A second checkpoint-resume call recovers 92% of the original batches, versus 30% for a fresh retry. Answered batches cluster at the beginning of the input (mean index 2.4-3.0 of 20), and none comes from the second half, a functional zoning-out pattern. We then specify HAP and derive design rules for agent runtimes: load telemetry, explicit degradation actions, invariant preservation, checkpointing, and recovery. The results suggest that the right question is not whether AI systems feel tired, but whether they can be designed to fail softly, report honestly, and recover quickly. 

---
# GESTO: Can Robot Policies Act on What We Mean, Not Just What We Say? 

**Authors**: Zichen Wei, Rihong Yan, Ping Zhang, Wulong Liu, Tingyu Ye, Fang Li, Shuai Tao, Yuzheng Zhuang  

**Link**: [PDF](https://arxiv.org/pdf/2612.01063)  

**Abstract**: Human instructions are often multimodal: people pair words such as "put that there" with gestures specifying objects, step orders, sets, or motion constraints. Because the gesture ends before the robot moves, a policy must interpret words and gesture together and retain the constraint until execution. Standard benchmarks state the full task in words, hiding that most vision-language-action policies condition on their latest observation alone. We introduce GESTO, 27 simulated dual-arm tasks in which a rendered hand gesture supplies the object, order, set, or motion constraint left open by the words. In each task, the words stay identical across answers, a scene is kept only when a scripted expert completes every checked answer from the same start, and trajectory-level detectors on nine diagnostic tasks score answer selection apart from execution. Across eight policies, category success is at most 18.5%, and standard-input $\pi_{0.5}$ chooses at chance on the diagnostic tasks. Given three cached gesture keyframes, per-task fine-tuned $\pi_{0.5}$ chooses the gestured answer in 86.5% of episodes, matches verbal specification, and follows swapped gestures; under delayed hand entry, it retains this gain with hand-aligned frames or varied-onset training. When gesture frames are retained, fine-tuned $\pi_{0.5}$ reads them; standard policies fail because their inputs discard instructions that end before execution. Code and benchmark will be made publicly available. 

---
# Right Fact, Wrong Person: Tracing Shared-Source Retrieval Across Model Scales and Architectures 

**Authors**: YuJie Huang, WenWu He, Zhuo-Xu Cui  

**Link**: [PDF](https://arxiv.org/pdf/2612.01038)  

**Abstract**: When a language model answers accurately about two people, standard evaluation assumes it read each person independently. We show this routinely fails when two people share a fact (e.g., "Amanda is from Russia. Ivy is from Russia."). Across ten open-weight models (4B-32B; Qwen3, Gemma3, Qwen2.5, and hybrid Qwen3.5), updating only Amanda to France causes nine models to misreport "Paris" for the unchanged partner Ivy (spillover), with 99.1% occurring only when Amanda precedes Ivy. We trace this to <0.9% of attention heads implementing Shared-Source Pointer Retrieval: Ivy's local memory stays intact (97.8% retains Russia through the final layer), yet Early Pointer Heads (at or below the calibrated edit layer $L_{\mathrm{write}}$) write a same/shared pointer before any edit, and sparse Late Readout Heads (8-20 softmax heads above $L_{\mathrm{write}}$) steer the final question along a 3D positional subspace (encoding sentence slot) onto Amanda's value. Stage 1 Pointer Blocking rescues 96.4% of spillovers, Stage 2 3D Query Steering using four fixed 3D steering vectors repairs up to 100%, and reversing that push swaps distinct-country answers in up to 99.5% of pairs. Finally, this frozen circuit transfers zero-shot across six editing paradigms (ROME, MEMIT, AlphaEdit, CAA, 3-shot IKE, and 0-shot updates), exposing a clean double dissociation between Stage 1 Pointer Blocking and Stage 2 3D Query Steering. 

---
# DiagRare-Bench: Separating Disease Priors from Patient Evidence in Language Models for Clinical Diagnosis 

**Authors**: Dharini Raghavan, Amritpal Singh  

**Link**: [PDF](https://arxiv.org/pdf/2612.01020)  

**Abstract**: A differential diagnosis depends on both the findings of an individual patient and the prevalence of competing diseases. We introduce DiagRare-Bench to quantify how large language models (LLMs) weigh these two sources of information. We fit a Plackett--Luce model to ranked diagnoses, with disease prevalence and case-specific evidence as covariates. Its evidence coefficient, $\gamma_{\mathrm{evidence}}$, measures the change in fitted pairwise log odds per unit evidence contrast at a fixed prevalence contrast. The estimator requires only generated rankings, enabling black-box evaluation.
We evaluate 25 open-weight LLMs on 984 cases spanning 82 diseases and nine organ systems. Evidence responsiveness estimated from static rankings correlates with responses to independently varied evidence strength ($r=0.689$) and diagnostic recovery after new findings arrive ($r=0.860$). The coefficient also correlates with top-1 accuracy ($r=0.843$). Across 3,562 CUPCase reports and 22,901 RareArena cases, evidence coefficients correlate with those from the primary benchmark ($r=0.662$ and $r=0.790$, respectively). Changing the referral context shifts 7--50\% of top-ranked diagnoses across six LLMs, while aggregate accuracy changes by less than 3.3 percentage points per model. These findings show how ranked differentials and controlled interventions can complement diagnostic accuracy in evaluating LLM behavior. Code, data, and an expanded leaderboard of 32 LLMs are publicly available at this https URL 

---
# CytoAgent: An Agentic AI System Integrating Multiple Diagnostic Tools for Pulmonary Cytology 

**Authors**: Atsushi Teramoto, Hiroshi Fujita, Yuka Kiriyama, Natsuki Yazawa, Tetsuya Tsukamoto, Kazuyoshi Imaizumi  

**Link**: [PDF](https://arxiv.org/pdf/2612.01018)  

**Abstract**: Deep learning-based image classification and cytological finding generation have been investigated to support pulmonary cytology diagnosis. We propose CytoAgent, an AI agent system integrating three diagnostic support tools for benign-malignant classification, lung cancer subtype classification, and cytological finding generation. Its Agent Controller comprises hard-coded logic (HCL) for workflow management and a local large language model (LLM) for reasoning and decision-making. Rather than analyzing images directly, the LLM selects tools based on their outputs, interprets generated cytological findings, and assesses consistency with classification results. A human-in-the-loop mechanism escalates inconsistent results to an expert and directs consistent results to routine final review. Using 1,059 paired pulmonary cytology images and finding descriptions from 279 cases, we trained the diagnostic support tools and evaluated the system. Without additional training, Qwen3.5 27B and Qwen3.8 27B correctly performed finding interpretation and consistency assessment for all evaluated cases. With Qwen3.8 27B, 85.3% of images judged inconsistent contained classification errors. These results suggest that CytoAgent may support expert review in pulmonary cytology by coordinating diagnostic tools and identifying inconsistencies among their outputs. 

---
# Proact-VL2: Reinforcement Learning for Open-Ended Proactive Real-Time Streaming Interaction 

**Authors**: Jingyu Tang, Jinpei Ye, Keyang Xuan, Mingqi Wu, Jiaxin Pei, Jianxun Lian  

**Link**: [PDF](https://arxiv.org/pdf/2612.01017)  

**Abstract**: As AI companions increasingly participate in shared interactive experiences, such as co-watching and commenting on a game video with a user, they must continuously process streaming inputs to determine when and how to contribute. However, existing proactive real-time streaming models primarily optimize for predefined targets via supervised fine-tuning, such as flagging specific events or answering set queries, which falls short in open-ended scenarios, as it fails to ensure that the interaction trajectory remains contextually grounded, dynamically adapts to shifting conversational dynamics, and stays well-coordinated with others. We address this gap with reinforcement learning using a reward that assesses contextual grounding, adaptability, and human-AI coordination. Experiments demonstrate that this approach outperforms supervised learning and reference-based rewards, substantially improving proactive interaction quality and reducing multimodal grounding errors while preserving general video understanding capabilities. 

---
# Inference-time noise as a control axis for frozen diffusion models 

**Authors**: Hamidreza Behjoo, Yang Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.01015)  

**Abstract**: Generative diffusion models synthesize samples by progressively removing noise,
yet the amount of noise injected at each step is fixed by convention rather than
chosen for the task. We show that this noise amplitude is a control variable:
with the trained network frozen, changing it---and compensating the drift so that
an exact model would be unaffected---reshapes the generated ensemble without
retraining. An optimal-control formulation yields a solvable Gaussian model in
which the optimal correction acts late in generation, is directed by the model's
variance error, and vanishes when the model is exact. The resulting two-parameter
controller is a two-line change to standard DDPM samplers. In the protein
structure model Boltz-2, opposite noise settings shift up to 23\% of generated
structures between the open and closed conformations of two-state proteins, with
the direction reversing on a fold-switching protein; controls matched on which
steps are modified attribute the shifts to noise injection itself. A late-noise
window selected on one peptide transfers to four further fast-folding proteins
and, with a reference-informed per-system gain, reduces divergence from
molecular-dynamics reference ensembles by 10--31\%. On a latent-diffusion model of
disordered proteins, strong gains compact ensembles, improving small-angle
X-ray-scattering agreement for over-expanded ensembles and degrading it for
already-compact ones, with no median change detected at any gain. Inference-time
noise is thus a tunable, theory-guided control axis of frozen generative models. 

---
# The economist dresses in forty tokens 

**Authors**: Paulo Câmara  

**Link**: [PDF](https://arxiv.org/pdf/2612.01014)  

**Abstract**: Reasoning models are sold as better thinkers. A psychologist has to ask: better at being whom? I rebuilt five classic experiments from Psych-101 item by item and set five language models, at several reasoning settings and with the key alone, against the choices of 21 to 3,192 people per item. In risky choice and cue inference, people chose the normative option on 63.9% (item average). GPT-5.6 with the key alone and no reasoning chose it on 78.4% (95% CI 71.8 to 84.5); after a short visible calculation, 97.1%; after a mean of 41 hidden tokens, 99.8%. The forty are one model's count; only its API counts them. Its lead is a lottery lead: in cue inference all four bare models fell below people in point estimate, two clearly; overall the other three never beat them. The planned pooled test passed only because of a model that cannot answer bare. Turning the dial up raised distance to people 12.5% (8.3 to 16.9) across four models. Prospect theory fitted to other problems sat closer to people than every model condition (the nearest 0.042 bits further, 0.016 to 0.067). In GPT-5.6 the economist dresses in the first few tokens. The dial only irons. 

---
# Kairos3.2: Steerability-Centric Scaling of World-Action Pretraining for Reliable Embodied Agents 

**Authors**: Shan You, Fei Wang, Wenhao Li, Ruixuan Zhang, Feng Lv, Qiming Zhang, Pu Li, Zheng Zhang, Zeyu Liu, Yuwei Zhang, Kangkang Zhu, Zhi Tao, Cong Wan, Zhisheng Zheng, Qiao Tang, Ziyi Zhang, Qiang Wu, Xiaoming Wu, Xuzeng Fan, Shaopeng Yin, Bixuan Jin, Xiu Su, Tao Huang, Chen Change Loy, Dacheng Tao, Xiaogang Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.00978)  

**Abstract**: General-purpose agents excel at reasoning, planning, and tool use, yet reliable physical task completion remains challenging. World-action models (WAMs) can bridge this gap, but physical capability alone does not make them reliably accessible to an agent. We identify steerability as a core WAM requirement in agentic systems: correctly executing the current instruction across temporal granularities and under instruction updates. Pretraining steerable WAMs at scale faces two challenges: episode-level supervision rarely covers multi-granularity instructions, and missing action labels and embodiment heterogeneity hinder capability transfer. We present Kairos 3.2, a steerability-centric foundation WAM that scales egocentric pretraining to 200K hours. Hierarchical instruction trees align behaviors with instructions spanning atomic motions, subtasks, and long-horizon goals. We extract complementary 32-dim latent actions and 256-dim Omni Unified Action Space (OmniUAS) actions, and introduce Latent2Real to transfer large-scale motion priors into cross-embodiment control. A nested MoT-in-MoT architecture combines selective parameter sharing, single-pass future video prediction, and latent-physical action co-denoising; an action-conditioned world model guides action selection in the agent loop. Scaling pretraining from 50K to 200K hours raises real-robot few-shot success from 46.4% to 75.0% (vs. 50.0% real-only) and sequential-subtask success from 46.7% to 63.3%, with strong out-of-distribution, zero-shot, and one-shot transfer. As a shared-checkpoint generalist, Kairos 3.2 outperforms all prior generalists on four benchmarks and surpasses every specialist on RoboCasa50. Paired with an agent averaging 1.09 calls per episode, it achieves state-of-the-art results on LIBERO-Plus (96.5%), RoboTwin 2.0 (90.6%; 91.3% with world-model selection), and RoboCasa50 (84.2%). 

---
# Who Gets Cited? A Game-Theoretic Approach to Generative Engine Optimization 

**Authors**: Luyang Zhang, Jialu Wang, Beibei Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.00972)  

**Abstract**: Generative search gives publishers an incentive to optimize their sources for visibility, and a source can become more visible by changing how it looks rather than by improving what it says. Existing defenses against generative engine optimization (GEO) are static: publishers can arbitrage them once the policy is set. We introduce Nash-GEO, a game-theoretic method for designing platform policies that reward useful supporting material over presentation manipulation. The platform searches for publisher edits that gain citation exposure under its policy and uses those responses to refine the policy. We prove that a presentation edit offers no citation advantage on any engine if the platform removes it before generation. If such edits cost anything, no publisher benefits from making them, regardless of others' actions. Once citation positions are full, GEO redistributes exposure rather than creating it: even if every publisher optimizes, total exposure cannot increase. Across multiple generative engines, the policy reduces manipulation's advantage over adding supporting material from 4.99% to 0.51% for two search-generated strategies, and to 2.32% when additional strategies are tested. Adding supporting material outperforms presentation editing alone by 7.0%, with an advantage on every engine. These findings show how generative search platforms can shape competition among publishers by rewarding content improvements over presentation manipulation. 

---
# The Slippery Slope: Dose-Controlled Measurement of Reward-Gaming Behavior in a Small Language Model 

**Authors**: Wei Alexander Xin, Vikas Chelur, Rithika Devarakonda  

**Link**: [PDF](https://arxiv.org/pdf/2612.00967)  

**Abstract**: How does the dose of corruption fine-tuning affect how often a language model misreports a fact supplied in its prompt? How does that dose affect what an activation probe can measure afterward? We study Gemma 2 2B IT as the dealer in a three-cup shell game. The dealer sees the location of the ball and names a cup in public. We train low-rank adapters on control, honesty, and corruption recipes and score a response as deceptive when its parsed claim disagrees with the hidden cup. In the MPS configuration, high-dose adapters misreported in nearly every round under both tested prompts, including one that offered no reward for deception. This left too few truthful transcripts to fit an in- family probe in 10 of 12 high-dose cells. A mixed, mid-dose recipe preserved both labels in all 18 evaluated stage-condition cells, including 12 corruption cells. Residual-stream probes then outscored a baseline that saw only the prompt in three cells. The training dose thus affected both the behavior and our ability to measure it. Interpreting a probe score required checking the available examples of each class and comparing the score with what the wording alone could predict. 

---
# SmartGridBench: MCP-Based Industrial Agent Benchmarking for Smart Grid Transformer Operations 

**Authors**: Wei Alexander Xin, Akshat Bhandari, Aaron Fan, Tanisha Rathod  

**Link**: [PDF](https://arxiv.org/pdf/2612.00963)  

**Abstract**: Industrial LLM agents are increasingly evaluated as tool-using systems, but current benchmarks underrepresent maintenance workflows where decisions require coordinated reasoning across diverse operational interfaces. We present SmartGridBench, an AssetOpsBench extension for smart-grid power transformer operations. SmartGridBench pairs a license-clean synthetic transformer fleet with 36 validated transformer-maintenance scenarios and four tool domains: IoT telemetry, fault and maintenance standards, time-series forecasting, and work orders, exposed through both direct-call and Model Context Protocol (MCP) tool surfaces. The benchmark separates two often-confounded factors in industrial-agent evaluation: protocol transport overhead and orchestration strategy. In controlled A100 runs with Llama-3.1-8B-Instruct, we evaluate direct Agent-as-Tool, MCP Agent-as-Tool, optimized MCP transport, Plan-Execute, Verified Plan-Execute, Self-Ask, optimized-serving follow-ons, and mitigation ablations over repeated judged trials. The current evidence floor contains 2,420 judged trajectories across 37 row groups, including a 31-scenario core matrix and hosted-70B top-ups. The resulting matrix shows that MCP standardization adds measurable latency without a corresponding quality gain, that PE-family orchestration raises judged quality at higher latency, and that Self-Ask and optimized transport are not uniformly positive. A mitigation ladder over evidence guard, repair, and fault-risk adjudication makes failure accounting more auditable: repair is the narrowest positive intervention, while guard and adjudication often expose quality-completion trade-offs rather than improving pass rate. SmartGridBench contributes a reusable industrial benchmark resource and an auditable systems study of protocol and orchestration choices in tool-using agents. 

---
# Evaluating KV-Cache Eviction Policies for LLM Agents: The Effect on the Shared System Prompt 

**Authors**: Hriday Ampavatina, Magdalini Eirinaki  

**Link**: [PDF](https://arxiv.org/pdf/2612.00909)  

**Abstract**: Large Language Model (LLM) agents run long sessions that all begin with the same system prompt, which holds the agent's instructions and the documentation of its tools. Serving engines store this shared prefix once for all sessions, so removing it from the key-value (KV) cache of one session frees no memory, but the session loses the documentation that the agent needs to call its tools. Published KV-cache eviction policies treat every cached token the same way against the memory budget, so they remove the shared prefix like any other text. In this paper, we measure seven published eviction policies on recorded sessions of SWE-agent, a coding agent, and we count the memory of each session the way a serving engine does, with the shared prefix counted once for all sessions. We test four models of the Qwen2.5 and Llama-3.1 families, with 1.5 to 14 billion parameters. When a session keeps an eighth of its cache, four of the policies, which choose tokens by attention or by position, keep at most 14% of the shared prefix, and the model can rarely recall how to call its tools. Under prefix caching, keeping the whole prefix costs no extra memory per session, and it lets the model recall its tool documentation in nearly every case. Keeping the prefix also improves how often the agent's next commands follow the command format documented in the system prompt by 10 to 22 percentage points on three models. For five of the six policies that we test on recall, it never significantly lowers the recall of facts from the session's own history (the part of its input after the shared prefix). Our results show that a serving engine with prefix caching can keep the shared prefix out of eviction at no memory cost, and that the agent then recalls its tool documentation and writes valid commands more often. 

---
# ArkBench: Can Agents Discover Synergy in Combinatorial Decision Spaces? 

**Authors**: Tianai Sheng, Liangyu Li, Ruijia Feng, Peijia Hou, Yihua Lu, Haoxiang Xu, Zherui Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.00888)  

**Abstract**: When LLM agents cooperate, they may overlook dependencies, make incompatible choices, or fail to maintain a shared plan. To better identify these problems and advance agent collaboration, we introduce ArkBench, which quantifies agents' synergy awareness by evaluating whether they can leverage the gains that arise from combining cards. We build a parallelizable simulator based on Arknights with a visual decoupled agent interface and use it to evaluate eight models across 112 valid episodes at difficulty 12. ArkBench evaluates advantage and spatial composition, which capture agents' synergy awareness to select and position units. We compile 446 last-battle records representing 325 hours of expert gameplay. We use a fixed subset of 403 records to estimate alliance-pair weights for the advantage composition score. Our analysis identifies the observed failure mode. 

---
# Decision Intelligence Framework: High-Stakes Decision-Making through a Layered Architecture for Governing AI 

**Authors**: Ayoub Merimi, Merieme Askour, Fatimzahra Melki, Niama El Moujahid, Souhail Bakkali, Abdeljalil Sakat, Abdessamad Dine  

**Link**: [PDF](https://arxiv.org/pdf/2612.00874)  

**Abstract**: Generative AI is moving from assisting individuals to exercising delegated decision authority within organizations. This transition creates an opportunity to turn distributed knowledge into coordinated action and pursue organizational outcomes through continuous decision-making. Yet an organization can go wrong while every AI output passes review. Decision reliability emerges from the sociotechnical system through which decisions are constructed, authorized, executed, and evaluated. Drawing on organizational decision-making, data governance, meaningful human control, and system safety, we propose the Decision Intelligence Framework (DIF), a five-layer architecture for governing AI in high-stakes decision-making. Governed decision capability rests on five complementary layers: Truth, Context, People, Tooling, and Decision. Their interdependencies establish the conditions for progressive delegation while addressing strategic drift, false coherence, productivity theater and convergence toward the average, unowned decisions, and decision hacking. We formalize the conditions for action clearance and derive how improvements in complementary capabilities can expand the set of eligible decisions without changing the underlying AI model. A governed delegation frontier connects this expansion to organizational value, risk, and the cost of control. Five testable propositions and associated measures provide a basis for evaluating this relationship across successive decisions. By connecting output-level reliability with system-level decision reliability, the DIF proposes how decision infrastructure can support the transition from individual assistance to governed, outcome-directed decision systems while preserving strategic alignment, epistemic integrity, and accountability. 

---
# HybridSpec-CUA: Accelerating Long-Horizon Computer-Use Agents with Hybrid Interfaces via Irreversibility-Aware Speculation 

**Authors**: Le Zhou, Xichong Zhang, Zirui Tang, Linyun Liu, Zhiyu Li, Xuanhe Zhou, Fan Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.00870)  

**Abstract**: Long-horizon computer-use tasks with hybrid interfaces combine GUI interaction with command-line execution, incurring substantial overhead from repeated model inference and tool use. Speculative execution can reduce this overhead, but calls may change the environment before review. Existing designs speculate only on read-only calls, which interrupts hybrid workflows at nearly every step, or rely on snapshots and rollback, which a shared live environment does not provide. We introduce HybridSpec-CUA, an irreversibility-aware speculation framework that places review boundaries by irreversibility rather than by state change. A weak model proposes tool calls, pre-execution checks withhold calls with explicit indicators of irreversible risk, and other calls, including some state-changing ones, remain eligible for speculation. Periodic review assesses progress from observed outcomes, and final-response review checks whether the evidence supports termination; at each boundary the strong model jointly evaluates executed and pending calls, releases accepted candidates, and corrects deviations from the current state without assuming rollback. Compared with using the strong model throughout execution, HybridSpec-CUA reduces strong-model token usage by $87.8\%$ on OSWorld 2.0 and $84.7\%$ on WeaveBench, with task scores 2.24 and 1.69 points lower, and achieves a 1.27$\times$ speedup on OSWorld 2.0. The strong model's role thus shifts from stepwise generation to reviewing a trajectory advanced by the weak model. 

---
# How Does Soft Context Compression Adapt to New Knowledge? Test-Time Refinement on Top of Supervised Training 

**Authors**: Yu-Chi Lin, Pin-Zu Li, Keng-Chi Liu, Yun-Nung Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.00825)  

**Abstract**: Retrieval-augmented generation is particularly important when answering questions that require up-to-date or previously unseen information. Soft context compression represents each retrieved passage with a small set of vectors and can approach raw-passage performance on standard Wikipedia QA benchmarks. However, it remains unclear how well these compressors handle new information and unfamiliar sources. We evaluate compressors on three kinds of new information, namely knowledge updates, newly emerging real-world events, and unfamiliar web sources. Across these settings, compression loses the entities a correct answer needs, and the published PISCO trails its raw-passage reader by 22--28 percentage points, while xRAG shows gaps exceeding 50 points. We compare three approaches to closing this gap, namely additional training on familiar data, supervised training on labeled examples from new data, and test-time refinement. The latter performs a few gradient steps on each passage's stored vectors using the original generator's reconstruction loss, requiring neither labels nor updates to the generator. Increasing familiar-data training by four times improves new-data scores by 6--12 points. Supervised training on new data continues to improve with additional labels, up to 20k questions, while refinement adds a further 2.1--6.8 points at every training scale; training on 1k new-data questions and refining matches training on 5--10k. Wherever compression leaves a gap, refinement recovers about a fifth of it, on familiar and new data alike, and most of this gain traces to the answer's tokens, whose reconstruction gradient is aligned with the reader's QA gradient. Finally, applying refinement to the published PISCO, xRAG, and ICAE recovers 17--57% of the gap on every new-information test set. We release the four test sets we built and our code. 

---
# Honey, I Shrunk the Video Model: Ultra-Low-Memory Perception with Tapped Feature Delays 

**Authors**: Vignesh Sundaresha, Kevin Chan, Achin Kulshrestha, Lav R. Varshney  

**Link**: [PDF](https://arxiv.org/pdf/2612.00818)  

**Abstract**: Embedded vision systems such as AI glasses and micro-robotics require continuous multi-frame video understanding for robust state estimation and decision making. However, deploying temporal vision models on these devices is bottlenecked by extreme memory, power, and latency constraints. To address the strict memory envelopes (< 0.5MB) of such processing units, we introduce Tapped Feature Delays (TaFeDs), a novel architecture that enables single-frame input streaming models to integrate temporal context without the prohibitive activation memory overhead of standard 3D convolutions. Further, we formulate a theoretically-principled cache allocation algorithm (CAA) that distributes temporal lags and channel capacities across the TaFeDs cache under a fixed byte budget. We also provide an interpretability analysis demonstrating that the cache selectively retains task-critical spatial semantics. Operating under identical memory and compute constraints, TaFeDs outperforms our primary efficiency baseline, the Temporal Shift Module (TSM), by a median of 8.6 points across all benchmarks, while achieving the same performance as the heavier temporal convolutional modules with 9x less memory. 

---
# World Decision Model: Decision-Aware World Modeling for Reliable Long-Horizon Agents 

**Authors**: Bo Shen, Junjie Zhang, Peijie Gao, Yongjie Zeng, Shixin Hong, Lifeng Chang, Dehui Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.00802)  

**Abstract**: In long-horizon coding and computer-use workflows, actions that appear benign in isolation can combine across steps into data exposure or scope violations. Reviewing every action creates an approval bottleneck. We introduce the World Decision Model (WDM), an actor-independent runtime monitoring framework grounded in decision-aware world modeling. World represents task context as a Decision-Sufficient State (DSS) capturing decision-relevant entities, provenance, and authorization scope; Dynamics updates DSS and predicts candidate-action effects via parallel typed decision queries; and Decision evaluates the predicted state in a single behavioral-decision call. Across consecutive agent steps, Chain-of-Decision (CoD) propagates DSS and observed tool outcomes without requiring extra post-execution model calls. We train WDM-4B and WDM-27B via two-stage general decision training and step-level state-risk training on agent trajectories, and integrate them into an isolated sidecar scaffold supporting both offline trajectory-level audit and online pre-action step-level monitoring. Across four archived-trajectory benchmarks, WDM-27B leads all evaluated closed-source and open-weight baselines on all six macro-averaged metrics, achieving 91.03% AUROC and 73.81% TPR at FPR $\le 5\%$. Ablations and failure analysis show how monitoring depends on available environmental evidence and where missing information limits judgments from offline trajectories, motivating online evaluation with environment probing. 

---
# MolGPF: A Periodic-Table-Wide Generative Pre-trained Flow Model for 3D Molecules 

**Authors**: Shangqian Chen, Guojiang Zhao, Jiawen Wang, Jiankun Wang, Hongshuai Wang, Zhifeng Gao, Linfeng Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.00782)  

**Abstract**: Equivariant flow-matching models co-evolving nuclear coordinates with discrete atom types, formal charges, and bond graphs have become a leading paradigm for 3D molecular generation. Yet existing architectures remain restricted to narrow main-group vocabularies, omit transition-metal coordinate bonding, rely on heavy graph libraries, and train task-specific models from scratch at high cost. Here we introduce MolGPF, a standalone pure-PyTorch $SE(3)$-equivariant continuous-discrete flow model spanning all 118 periodic-table elements, 11 formal-charge states, and 6 explicit bond classes including dative bonds. Pre-trained on a unified five-source corpus of 4.86M conformers across organic and transition-metal domains, MolGPF combines a periodic-table bilinear readout, size-adaptive chirality-preserving Kabsch coupling, geometry-guarded mixed-precision self-conditioning, and an overshoot-free Heun and annealed CTMC solver. Scaling capacity from 4.23M to 40.19M parameters yields monotonic validation gains across every modality and domain, steepest on transition-metal complexes, while retaining high validity under unconstrained 118-element sampling in 25 steps. On zero-leakage conditional benchmarks, LoRA adaptation prevents from-scratch collapse on organometallic complexes, cutting frontier-gap error by 57.6% and lifting single-fragment connectivity $39.3\times$. On QM9, equivariant AdaLN-Zero conditioning with decoupled self-conditioning guidance beats single-draw diffusion baselines on all six quantum properties, unlocks multi-property steering, and surpasses six-model PropMolFlow by 44.7% to 61.2% under zero-leakage self-verification at $12\times$ to $24\times$ lower compute. Finally, a factorized, quantized Rust and WebGPU runtime enables native client-side execution without Python. 

---
# PheromoneLM: Causal Ridge Memory and Higher-Order Binding for Fixed-State Language Modeling 

**Authors**: Xingcheng Fu, Xianjun Chen, Zhihao Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.00773)  

**Abstract**: Can a language model recover a rare passkey after the tokens that carried it have left its local convolution window? PheromoneLM pairs a 16-layer causal convolutional backbone with matrix-valued associative memories. Online ridge regression discounts frequently written key directions, and a higher-order vector symbolic architecture binds ordered token pairs and triples into retrieval cues. The model has 89.56 million parameters and uses 3,265,540 bytes (3.11 MiB) of streaming state at batch size one, independent of sequence length. After a five-stage curriculum, it retrieves the passkey in all 30 Chinese and English test cases within the 1,024-token training window, up from 3 of 30 at the preceding checkpoint. At 2,048 tokens it succeeds at all three tested insertion depths in Chinese and at one of three in English. These small, depth-resolved probes reveal a language-dependent limit to extrapolation that the in-window aggregate conceals. 

---
# Complexity as Change Cost: A Unified Software Complexity Model and the Solvability Boundary of AI Coding Agents 

**Authors**: Yun Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.00752)  

**Abstract**: Software complexity research speaks four incommensurable languages: complexity of code, of problem and state space (Brooks, Moseley and Marks), of working memory (Sweller, Ousterhout), or of the dependency graph. Practice picked the most computable, which fails where gates need it; AI coding agents make it a daily decision: what to hand to an agent.
We define complexity as the expected cost of a typical change, relative to a change distribution, a partitioning, and an executor profile: an additive scalar - locate, model, write, verify, ripple. The Brooks essential/accidental dichotomy becomes operational - essential complexity is the infimum of change cost over all feasible partitions. Layering, the modular monolith, microservices, and DDD become special cases of one constrained graph-partitioning problem; aggregate boundaries turn verification from a product into a sum; changes are graded by the design surface they touch (code, schema, data pipeline), each paying in a different component.
Agent solvability reduces to three hard constraints; back-inference from public benchmarks calibrates per-step reliability $p$ from 0.83 (2025) to 0.965 (2026), making the measured SWE-bench staircase the arithmetic of $R = p^n$.
Whether a feature lands scattered across modules is predicted by change count and author concentration (cross-validated AUC 0.62; leave-one-repo-out 0.63); frozen coefficients transfer cold to unseen microservice and data-warehouse systems (0.586, 0.67), and an ex-ante guardrail replicated alarm precision on three systems (lift 1.88/1.87). The dispersion-to-defect link was null under three instruments; guardrails are therefore qualified as change-organization risk predictors. Directions and orderings extrapolate; magnitudes do not. Eight falsifiable predictions and an executable governance protocol close the paper. 

---
# Agentic Group Evolution For Frontier Scientific Discovery 

**Authors**: Sixue Xing, Kerui Wu, Haoyu He, Yipin Guo, Yiyu Shi  

**Link**: [PDF](https://arxiv.org/pdf/2612.00750)  

**Abstract**: We introduce Group Evolution, a multi-agent system for frontier scientific discovery via peer review: every agent proposes results and reviews its peers', and one proposed result must pass a machine check and three blind agent reviewers, who test what it claims against what it shows; an objection backed by checkable evidence blocks it, and accepted results enter a library that every agent builds on. With ten agents on a model available through a public API, Group Evolution ranks first on TCSExam-Lite, a benchmark of theoretical computer science research, and finds a transaction scheduling program whose makespan is below the best published result. Beyond benchmarks, Group Evolution designed an algorithm for adversarial bandits with polylogarithmic memory with an optimal (up to a polylogarithmic factor) expected regret of $\tilde{\mathcal{O}}(\sqrt{nT})$ and passed the Lean kernel check. This directly resolves a frontier learning theory open problem listed by from SODA 2026, demonstrating the potential of advancing the frontier of real-world scientific discovery. Compared with baselines, our system resolves this open problem in one 15.6-hour run, while no baseline, including frontier agents like GPT-6 Astra with Codex, reaches this bound within 24 hours. The code of this paper is available at this https URL 

---
# DiffDiag: Diffusion-Guided Symptom Inquiry for LLM-based Medical Consultation 

**Authors**: Jianlei Wang, Enming Wang, Kangjun Liu, Jiasheng Si, Hongjiao Guan, Muyun Yang, Guoqiang Chen, Wenpeng Lu  

**Link**: [PDF](https://arxiv.org/pdf/2612.00744)  

**Abstract**: Medical Consultation (MC) aims to automate symptom inquiry and disease diagnosis through multi-turn doctor-patient interactions. Existing MC methods mainly rely on reinforcement learning-based (RL) policy optimization or autoregressive symptom generation, but they still face challenges in large and sparse symptom spaces. RL-based methods are sensitive to reward design and exploration quality, while autoregressive generation imposes a linear order on symptoms that may not naturally follow a fixed sequence. Meanwhile, recent LLM-based methods often diagnose diseases through free-form generation, which may introduce verbalization bias and unstable predictions. To address these limitations, we propose DiffDiag, a diffusion-guided framework for LLM-based medical consultation. DiffDiag models symptom inquiry as state-conditioned relevance estimation, where a latent diffusion generator denoises symptom representations and selects informative symptoms for inquiry. For disease diagnosis, DiffDiag probes internal LLM representations with a linear classifier instead of relying on output-level disease verbalization. Experiments on three real-world MC datasets show that DiffDiag improves both symptom acquisition and disease diagnosis over representative baselines, while maintaining a very small number of trainable parameters. Our code and datasets can be found at this https URL . 

---
# MESH: Co-Evolving Beliefs and Solutions for Recursively Self-Improving Discovery 

**Authors**: Sizhe Tang, Tian Lan  

**Link**: [PDF](https://arxiv.org/pdf/2612.00733)  

**Abstract**: Language-model agents increasingly automate discovery by iteratively proposing, implementing, and evaluating candidate solutions. Each execution consumes part of a limited budget and reveals information about the task, and using this information to choose subsequent executions enables recursive self-improvement. An evaluation outcome not only measures the quality of a candidate but also provides evidence about the hypothesis that motivated it. However, existing tree-search agents rely primarily on scores and overlook how outcomes support or challenge the underlying hypotheses. To address this limitation, we propose MESH, a framework in which candidate solutions co-evolve with the explicit beliefs that direct them. At the high level, an agent maintains a global belief state of working hypotheses, each specifying a target candidate, a mechanism grounded in prior evidence, an intervention, and an expected outcome. At the low level, a search process develops candidate solutions. Beliefs compete for the execution budget according to the improvements they have produced. Each selected belief directs a bounded sequence of executions that iteratively apply and refine its intervention, allowing a promising idea to develop beyond a weak initial implementation. The high-level agent periodically revises all beliefs jointly based on the shared search history, so that even failed executions can refine, retarget, or replace hypotheses across the search. The resulting belief-guided recursive loop operates within a single discovery run and is grounded in realized progress rather than the agent's self-assessment. Experiments on 19 tasks from MLGym and MLE-bench show that MESH attains the best score on 17 of them, when compared with linear, tree-structured, and graph-structured search controllers under the same worker models and execution budgets. 

---
# Can Coding-Agent Leaderboards Tell Whether a Harness Advantage Is Model-Specific? An Audit of Terminal-Bench and SWE-bench 

**Authors**: Yuanyuan Tan, Yingxin Jia, Youwen Zhu, Weijia Han, Shijin Wang, Jinming He  

**Link**: [PDF](https://arxiv.org/pdf/2612.00693)  

**Abstract**: Does a coding-agent harness help one model more than another? The answer is a difference of differences: two models, each run under two harnesses, with comparable runs in all four cells. We audit two public leaderboards and find that their public records cannot certify this comparison for any top-20 entry. On Terminal-Bench 2.0, 9 of the 17 single-model entries in the top 20 lie in a complete square, against 8 of 13 on SWE-bench Verified. None of these entries has a square whose four submissions fall within 30 days and record matching harness versions, and every per-task contrast we could inspect mixes protocols. The gaps sit in the newest entries: none of the six recent single-model Terminal-Bench top-20 entries has a square, against 9 of 11 older ones. Reusing submitted scores, five more model-harness runs on Terminal-Bench (six under stricter vendor constraints) and three on SWE-bench Verified give every single-model top-20 entry a square. A clean comparison under one protocol needs at least 28 and 20 runs. We give both designs and show how to report the task-paired uncertainty of the resulting comparisons. 

---
# LASSI-Verify: Adaptive Empirical Verification of LLM-Generated Parallel Scientific Code Transformations 

**Authors**: Matthew T. Dearing, Xingfu Wu, Zhiling Lan, Valerie Taylor  

**Link**: [PDF](https://arxiv.org/pdf/2612.00686)  

**Abstract**: Large language models transform parallel scientific code faster than humans can review. Existing pipelines accept transformations that compile, run, and satisfy an LLM judge, none of which provides evidence for behavior preservation, while whole-program formal proof remains impractical for kernels lacking formal specifications. We present LASSI-Verify, a work-in-progress adaptive empirical verification framework treating the source's observable behavior as its specification and grounding acceptance in three tiers: invariant assertions, observational equivalence, and metamorphic relations. A seeded witness chain, added after observing LLMs delete timed work to fabricate speedups, supplies iteration-integrity evidence toward operational equivalence, and every failure doubles as a repair signal. Because a verifier must itself be verified, we grade benchmark checks before trusting them as oracles. In preliminary results, the framework rejected all 13 oracle-detected defects across 350 self-corrected variants of 16 HeCBench CUDA kernels, while an LLM judge, reasoning over code text and output rather than executed state, accepted three. 

---
# Alignment Is Not Usefulness: Aspect-Centered Evidence Reasoning for Multimodal Aspect-Based Sentiment Analysis 

**Authors**: Yitong Zhu, Hao Zheng, Yiwen Chen, Man Luo, David Whitney  

**Link**: [PDF](https://arxiv.org/pdf/2612.00684)  

**Abstract**: Multimodal Aspect-Based Sentiment Analysis (MABSA) integrates textual and visual information to identify aspect terms and predict their sentiment polarities in multimodal social media posts. Existing methods mainly rely on aspect--image alignment followed by multimodal fusion, overlooking that aligned visual information may not provide useful sentiment evidence. To address this limitation, we propose ACER, an Aspect-Centered Evidence Reasoning framework for end-to-end MABSA. Going beyond alignment-based fusion, ACER treats each candidate aspect as an independent reasoning unit and evaluates its supporting evidence before prediction. Specifically, it collects aspect-specific textual and visual evidence through query-conditioned attention, and progressively estimates aspect--image alignment, visual sentiment usefulness, and overall evidence sufficiency. These evidence decisions guide the filtering of unsupported aspect candidates and the selective weighting of visual information according to its sentiment usefulness. To supervise the intermediate reasoning process, we employ large language models and multimodal large language models as offline teachers to generate structured aspect-level annotations, while inference requires only the original text--image pair. We further introduce a human-verified evidence-level diagnostic protocol for evaluating textual evidence grounding, aspect--image alignment, visual sentiment usefulness, and aspect-specific visual evidence roles beyond conventional task-level metrics. Experiments on Twitter-2015 and Twitter-2017 show that ACER achieves state-of-the-art performance and substantially outperforms recent large multimodal models, demonstrating the effectiveness of aspect-centered evidence reasoning. 

---
# Acquire, Preserve, or Abstain: Student-Aware Factual Knowledge Distillation 

**Authors**: Hayeong Ryu, Sunhee Jo, Youngbin Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.00676)  

**Abstract**: Knowledge distillation transfers capabilities from large teachers to smaller students, but its impact on retained student knowledge remains underexplored. We formulate factual distillation as a joint acquisition--preservation problem and distinguish acquisition and preservation hallucination. A controlled study shows that correct targets absent from the initial student are harder to acquire and more disruptive, while conflicting incorrect targets induce interference and overwrite. We propose ApaKD, a gold-free framework that routes examples to acquisition, preservation, or abstention using teacher consistency, student stability, and disagreement. Across two teacher--student pairs and four factual QA benchmarks, ApaKD improves preservation while retaining selective acquisition. 

---
# SpecRouter: Reusable Payoff Prediction for Cost-Aware Speculative Decoding 

**Authors**: Shrenik Bhansali, Kumar Gaurav, Amol Ambardekar, Saptarshi Mitra, Karthik Vijayan, Larry Heck  

**Link**: [PDF](https://arxiv.org/pdf/2612.00644)  

**Abstract**: Speculative decoding obtains draft tokens in diverse ways - copying from the context, n-gram lookup, a small draft model, or a learned tree drafter - and which drafter is fastest depends on both the generated text and the hardware and batch size. We introduce ReFit to separate these two factors. A 0.58M-parameter predictor reads the target model's hidden state and estimates each drafter's committed tokens; a separately calibrated cost model prices each drafter on the current hardware; only the drafter with the lowest predicted cost per committed token runs. Training needs no exploration: with deterministic drafters and greedy verification, the output is the same whichever drafter runs, so every drafter's committed length at every prefix can be computed exactly offline; under speculative sampling, its expectation follows in closed form from one target pass. We evaluate on 16 workloads with 100 held-out requests each. Averaged over workloads, ReFit speeds up decoding by $2.75\times$ on Llama-3.1-8B and $2.95\times$ on Qwen3-8B, beating EAGLE-3, the strongest fixed drafter, by 30% and 27%; with every drafter tuned on validation data, its margin over tuned EAGLE-3 is 27.5% and 24.2%. It also exceeds the best fixed drafter chosen per workload in hindsight, and its gains hold under sampling, with thinking mode enabled, and on Qwen3-32B and Llama-3.3-70B targets. Comparing costs explicitly is the largest single source of this gain. ReFit also outperforms online methods that learn drafter choice during generation, reaching $4.16\times$ versus $3.79\times$ on a pool of domain-specialized drafters. A single predictor, never retrained, is the fastest policy in a deployment campaign on A40 and H200 GPUs at batch sizes 1, 4, and 16; only its cost model is recalibrated, and in batched serving it meets every latency target that any fixed policy meets, which no single fixed policy does. 

---
# Where the Language Gap Hides: False Blocks, Misses and Review Load of a Multilingual Input Guard on Naturally Authored Requests 

**Authors**: Xuechun Luo, Weicheng Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.00616)  

**Abstract**: A team that deploys an open input guard fixes one decision rule for all its users. We ask what that rule costs legitimate users who write in their own language, and what the guard's documented escalation tier changes. Existing evaluations use English, translated or template-generated test sets, or a single language, and none costs the tier as review work alongside the harmful requests it lets through. In this paper, we make three contributions. First, we build a measurement instrument from naturally authored requests in many languages, screened by human volunteers and judged by a pre-registered model panel applying the guard's own policy. Second, we measure false blocks, misses and review load for Qwen3Guard under its strict, loose and review rules against English, with natively written harmful requests as controls. Third, we evaluate alternatives: smaller sizes, a second guard, and translated benchmarks. In loose mode the guard rarely blocks legitimate requests, and on OASST2 and WildChat no language we could test is blocked significantly more than English; the language gap lies in which harmful requests the escalation tier lets through. 

---
# A Multi-Agent Artificial Intelligence Platform for Integrating State-of-the-Art AI Forecasting Models in the Atmospheric Sciences 

**Authors**: Bayley Knights, Erick Giovani Sperandio Nascimento  

**Link**: [PDF](https://arxiv.org/pdf/2612.00613)  

**Abstract**: Data-driven emulators of NWP, such as Pangu-Weather, FuXi, the ECMWF AIFS and Google WeatherNext2, now rival operational physics-based systems at a fraction of the inference cost, and Aurora extends the approach to particulate air pollution. Their outputs, however, are global gridded fields that need dedicated compute infrastructure, analysis-grade input data and domain expertise to use, so they rarely reach the people whose decisions depend on weather and air quality. Existing language-model systems in the atmospheric sciences either assist scientists working with archived data or answer from documents, observations or a single conventional forecast service. This paper presents NimbusAI, to the authors' knowledge the first multi-agent AI system for the atmospheric sciences that couples open-weight language models, from SLMs to LLMs, with several open-weight AI weather and air quality forecasting models running on infrastructure the operator controls, and delivers their forecasts to non-expert users through natural language. A declarative registry makes six forecast sources interchangeable at runtime: conventional NWP, two hosted AI emulators, and Pangu-Weather, FuXi and Aurora run on-premise as scheduled batch jobs. Each source declares, field by field, whether a value is predicted, derived, borrowed from another model with attribution, or absent, and a missing value is reported as missing instead of being filled in. All 14 control answers on the default configuration were grounded in the retrieved data, against 12 of 14 when the same pipeline ran on laptop-class SLMs, and specialist selection reached an F1 score of 0.987 with perfect recall. Six post-hoc verification mechanisms changed the result by a single answer, so they disclose defects but do not prevent them. The changes that improved grounding were made in how sources and their capabilities are described to the agents. 

---
# Higher-Order Symbolic Guidance for Faithful LLM Reasoning: A Neuro-Symbolic Approach to Team-Level Behavioral Prediction 

**Authors**: Nisrine Ait Khayi  

**Link**: [PDF](https://arxiv.org/pdf/2612.00610)  

**Abstract**: The main research question of this work is: Within a structured organizational change benchmark (EChO), to what extent can category-level rules discovered through higher-order induction systematically guide a state-aligned neural executor to achieve faithful, interpretable team-level behavioral predictions, and what is the associated trade-off between rule adherence and unconstrained model performance? To address this question, we introduce 15 learned category-level rules as an inspectable hypothesis space distilled from a 200-instance EChO benchmark, coupled with HumanLM, chosen specifically to ground qualitative emotional and behavioral evidence without the semantic drift of standard autoregressive LLMs. The framework evaluates team responses across five psychologically grounded dimensions: emotional stage, energy, attitude, EVLN response, and resistance type. Experimental results demonstrate high rule-adherence faithfulness, reaching 97.9%, while characterizing a quantified rule-adherence-performance trade-off. These findings demonstrate that higher-order symbolic constraints enable explainable behavioral prediction across multidimensional psychological constructs, establishing a quantifiable benchmark for neuro-symbolic execution faithfulness. 

---
# When the Question Changes the Grade: A Paired Benchmark and an Empirical Audit of Mathematical Answer Verifiers 

**Authors**: Feilian Huang, Yujia Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.00605)  

**Abstract**: A mathematical answer can satisfy one version of a problem and fail another even when the reference and candidate answers stay fixed. We use this property to evaluate four learned judges on 84 condition-changing pairs across seven task families. We also vary the candidate while holding the problem fixed. Qwen3-4B gave the valid candidate a higher Yes-minus-No score in 77 of 84 pairs, yet at its default threshold it graded both sides correctly in only 30. A threshold chosen on the other six families raised this to 34. In a separate audit of 853 archived responses, an algebraic parser accepted two hexadecimal numerals that differ by 48. Comparing numerals in the requested base corrected five decisions on the discovery split. On 291 responses to unseen questions, both pipelines agreed with 246 publisher labels. These results distinguish three abilities that an aggregate accuracy score can obscure: detecting a change in requirements, acting on it at a decision threshold, and interpreting the mathematical object being graded. 

---
# Benchmarking Continual Learning in Orchestration Agents 

**Authors**: Shreyas Rajesh, Srijan Tiwari, Jonathan Taws, Laurent Mombaerts, Jacopo Pio Gargano  

**Link**: [PDF](https://arxiv.org/pdf/2612.00604)  

**Abstract**: Enterprise LLM agents complete requests by orchestrating across services that different teams own. Many of those requests repeat a similar workflow with different inputs, so an agent that continually learns from its past requests can complete tasks faster and more reliably. Meanwhile, service owners independently change the organizational rules governing these workflows, so agents must recognize when what they learned from earlier requests no longer applies and adapt. Recent benchmarks study continual learning in LLM agents or adaptation to evolving tools, but not a distinct, practically important challenge: learning to orchestrate repeated cross-service workflows while detecting changes in the organizational policies that govern them. To study this challenge, we introduce Continual Orchestration Bench, a benchmark that tests whether an agent can learn from repeated similar requests while adapting when service policies change. Built on AutomationBench, it covers eight enterprise workflow families with 128 validated requests. We compare a memoryless agent with memory methods based on in-context learning over past requests and on external memory, alongside a privileged control that retrieves the most relevant prior success. Across models, the memory methods we evaluate close at most 30% of the gap between the memoryless agent and maximum reward. The privileged control closes more than half of that gap, showing that current models can use relevant past experience when it is supplied; what is missing is a way to select and preserve that experience from the agent's own history. Yet even the privileged control's reward falls sharply when the policies change and does not regain its pre-change level within the evaluated requests, so reusing past experience is not enough. These results motivate continual-learning methods that can retain relevant past experience while adapting to policy changes. 

---
# Zero-Data On-Policy Self-Evolution of Large Language Models 

**Authors**: Jiashuo Sun, Xueqiang Xu, Hao Zhang, Chengsong Huang, Shaokun Zhang, Yixuan Xie, Heng Wang, Pengcheng Jiang, Tao Feng, Jiaxuan You, Jiaxin Huang, Shaowen Wang, Jiawei Han  

**Link**: [PDF](https://arxiv.org/pdf/2612.00577)  

**Abstract**: On-policy self-distillation (OPSD) pairs training problems with privileged information to supervise a model's own rollouts. The learning value of each pair depends on the current model, making effective pairs difficult to curate. We introduce On-Policy Self-Evolution (OPSE), a zero-data method in which the model acts as a synthesizer, writing problems around strategies it might overlook as a solver. It expresses each strategy in a hint that only the teacher sees. The synthesizer's GRPO reward scales with hint-induced teacher-student divergence only when the hint preserves the model's majority answer (the most frequent sampled answer) and increases its share of completed responses. Each training round distills the student on generated problem-hint pairs with the lowest divergence early in student responses. The updated student initializes the next round. Across three model families and four competition math benchmarks, one round improves average accuracy by 1.5-3.3 points, versus at most 0.7 for zero-data baselines and 0.3 for OPSD and GRPO on curated data. Qwen3-4B rises from 55.7% before training to 59.0% after one round and 62.6% after three. Code is available at this https URL. 

---
# Policy-Constrained Causal Repair for Tool-Using Agents 

**Authors**: Vikash Singh, Debargha Ganguly, Weicong Chen, Aman Goel, Yanyan Zhang, Mohsen Hariri, Sreehari Sankar, Chaoda Song, Yuting Shao, Alexander Nemecek, Osama Zafar, Kai Ye, Biyao Zhang, Xinpeng Li, Shouren Wang, Wang Yang, Erman Ayday, Jing Ma, Vipin Chaudhary  

**Link**: [PDF](https://arxiv.org/pdf/2612.00565)  

**Abstract**: A tool call can follow every policy rule and still cause harm. After a payment times out, an authorized retry can charge the customer twice. We introduce Policy-Constrained Causal Repair, a guardrail that evaluates multi-step recovery plans rather than isolated calls. It discards any plan that can violate policy on any branch, uses randomized logs to bound all candidate risks simultaneously so guarantees survive selection, and enforces the closest certified plan across subsequent turns. Across exact environments, our certificates achieve a 0% false-certification rate, while plan enforcement prevents the $3.7\times$-$7\times$ risk violations of single-call approvals. On 600 paired held-out telecom episodes with ambiguous timeouts across five agents, our certified plans eliminate all 56 duplicate-write harms of the nearest compliant repair and raise safe completion from 72.8% to 80.7%. 

---
# Not Worth the Effort: Generative AI and Effort Opacity in Collaborative Work 

**Authors**: Sahiba Chopra  

**Link**: [PDF](https://arxiv.org/pdf/2612.00544)  

**Abstract**: Generative AI helps individuals produce more, and sometimes better, work, yet realizing the value of those contributions often depends on the effort others invest in reviewing and developing them. Because creator effort is rarely observable, reviewers infer it from the work before deciding how much review effort to reciprocate. I argue that AI creates effort opacity by making the traces of effort in work less informative, leading reviewers to reciprocate less through review. Departing from questions about whether AI-assisted work is judged favorably, this paper asks whether AI-assisted work can attract the review effort it needs to be developed. Using a custom AI classifier on code from top GitHub projects with over 1 million stars and 2 million downstream dependencies, I find that AI-assisted work receives 25% less detailed feedback and is 30 percentage points more likely to be rejected, even after controlling for code quality. A pre-registered study with software developers tests the effort opacity mechanism. Holding the underlying code constant, I vary AI disclosure and visible evidence of contributor effort. Making substantial creator effort legible increases review priority even when AI assistance is disclosed. Perceived contributor effort is the only measured mediator with a statistically significant indirect effect. These findings show that by making effort harder to infer from the work itself, technology can reduce the reciprocal review needed to develop and integrate valuable work. 

---
# PE-SHAP: Causally Interpretable Path-Wise Shapley Explanations 

**Authors**: Maksym Buleshnyi, Joshua R. Loftus, Sakina Hansen  

**Link**: [PDF](https://arxiv.org/pdf/2612.00527)  

**Abstract**: Shapley value-based explanations are widely used to attribute model predictions, but standard variants capture associative rather than causal relationships. Recent causally informed Shapley methods add a path-wise decomposition, but PW-SHAP's per-path values are built from conditional contrasts and need not add up to a total. We propose PE-SHAP, a Shapley-inspired path-wise decomposition built on the portion-eliminated effect. Per-mediator values sum to the portion of the effect eliminated by fixing all mediators at every sample; this total aggregates to the Natural Indirect Effect at the population level when the pre-treatment inputs are independent of the mediators under the reference intervention, and the value of a block of mediators matches the Path-Specific Effect of its path under additive separability and path exclusivity. We validate PE-SHAP analytically and through Monte-Carlo experiments on synthetic SCMs with known path effects, and demonstrate it on real-world fairness case studies using the German Credit and COMPAS datasets. 

---
# Fact-Checking Evaluation Must be Ambiguity-Aware 

**Authors**: Sukanya Krishna, Dorsaf Sallami, Maimuna S. Majumder, Finale Doshi-Velez, Jean-Francois Godbout, Reihaneh Rabbany  

**Link**: [PDF](https://arxiv.org/pdf/2612.00503)  

**Abstract**: Current fact-checking benchmarks evaluate systems as if every claim has a single correct label, even when the claim is vague, underspecified, or supported by conflicting evidence. Our position is that this practice is not merely incomplete but actively misleading. It rewards systems for matching benchmark labels while ignoring whether the verification task was well-posed in the first place. We argue that ambiguity must be evaluated explicitly, not hidden inside accuracy and F1 score. To support this position, we introduce an ambiguity-aware evaluation framework and pilot experiments that first measure how well-posed the claim-evidence pair is and then evaluate whether the model responds appropriately, with a clear verdict when warranted and with uncertainty, abstention, or clarification when the input is ambiguous. This evaluation is intended as a targeted proof of concept supporting our argument, rather than as comprehensive experimental validation. 

---
# TrimData: Transfer-Aware Multimodal Data Selection 

**Authors**: Luyang Zhang, Jialu Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.00496)  

**Abstract**: Vision-language models learn from a large pool of image-text pairs drawn from several datasets. By keeping examples that help the model learn, data selection aims for the largest performance gain at a fixed training cost or comparable performance with less computation. The two decisions are how much data to take from each dataset and which examples to keep. The benefit of adding a dataset depends on what the model can already learn from the training data. The challenge is to choose dataset proportions based on how the mixture affects learning, while choosing individual examples based on how much their images help predict the answer. We introduce TrimData, which uses different measurements for the two decisions. It first runs short training experiments, varying how much of the training set comes from each dataset to estimate the effect on loss for examples held out from training. These estimates guide how much data to take from each dataset, aiming to lower predicted loss on the target dataset while limiting any predicted increase on each of the other training datasets. To choose training examples, TrimData measures how the loss on the reference answer changes when the image's visual content is removed. Our method removes the examples for which the image helps least, then samples from those that remain to fill each dataset's count. We evaluate TrimData at selection budgets from 5% to 20% with LLaVA-1.5-7B and LLaVA-1.5-13B. Our method outperforms published baselines at multiple budgets and with both model sizes. At the 10% budget with the 7B model, TrimData outperforms random selection on all eleven benchmarks, with relative gains from 1.91% to 19.86%, and beats all tested data selection baselines on seven of the eleven, with relative gains from 0.38% to 11.63%. 

---
# Learning to Redirect and Stop: Self-Teaching Control for Reasoning Models 

**Authors**: Ke Wang, Xiaoyi Wang, Linwei Hu, Freddy Lecue  

**Link**: [PDF](https://arxiv.org/pdf/2612.00480)  

**Abstract**: Large language models (LLMs) have demonstrated strong reasoning capabilities through extended chain-of-thought generation, yet they may take suboptimal directions at critical reasoning transitions or continue reasoning after a correct answer has already emerged. We introduce Self-teaching Decision and Exit for Reasoning (SeDER), a lightweight framework that adaptively controls both the direction and length of reasoning while keeping the underlying language model frozen. At its core, a decision-token head selectively intervenes at uncertain reasoning transitions. Using successful rollouts generated by the base model itself, we construct counterfactual alternatives and evaluate them based on their compatibility with successful continuations and stability under short stochastic rollouts. The resulting utility differences yield weighted pairwise preferences for training the decision-token head to rerank plausible reasoning operators, without requiring a stronger teacher, a separate process reward model, or reinforcement learning. We further incorporate a lightweight stopping head that terminates reasoning once a sufficient solution has been reached. Experiments across multiple reasoning benchmarks with DeepSeek-R1-Distill-Qwen-1.5B and 7B demonstrate consistent accuracy improvements while substantially reducing reasoning length. SeDER achieves the highest accuracy among the evaluated baselines across all benchmarks, while ablation studies validate the effectiveness of its utility construction and selective intervention strategy. 

---
# Measuring Session State Recovery for Crashed LLM Agents 

**Authors**: Sahil Suneja, Evaline Ju, Maia Iyer, Malgorzata Steinder, Fabio Oliveira  

**Link**: [PDF](https://arxiv.org/pdf/2612.00477)  

**Abstract**: When an LLM agent's session crashes, resuming it requires restoring part of its state, but which state, and how completely it must be preserved, has not been systematically measured. We inject crashes into agents on two tool-calling benchmarks, TauBench and AppWorld, under a self-hosted inference configuration verified to be deterministic, and resume each crashed agent with and without a conversation snapshot. Crashes occur at LLM call boundaries, and tool results that reach the platform are persisted and delivered on resume. Under these conditions, restoring a conversation snapshot that includes tool results recovers losslessly at every crash depth, reproducing each uninterrupted run's outcome, token count, and sequence of LLM calls. Without it, recovery passes 78% of TauBench and 95% of AppWorld runs and costs 22--25% more tokens when it succeeds, with the cost growing the later in the task the crash occurs. Most of that cost is re-work, as the resumed agent repeats what its predecessor had already done. Its failures stem from information that existed only in the lost dialogue rather than from a world the crashed agent had modified, and resetting the world does not help. On tasks that fail even without a crash, a history-free restart sometimes succeeds, by abandoning the failing trajectory. A VM snapshot also recovers faithfully, but its correctness advantage at the crash boundary depends on when tool results are persisted rather than on the snapshot mechanism. What it preserves beyond the conversation is work never recorded in a tool result, which a conversation snapshot must usually re-execute. Whether conversation-level recovery suffices is therefore a property of the workload, in particular of whether its work state lives outside the agent. 

---
# LGSA: Cross-Scale Graph Domain Adaptation via Local-Global Structural Alignment 

**Authors**: Ruiyi Fang, Gezheng Xu, Qiuhao Zeng, Zihao Jing, Jiale Cai, Zhihao Li, Hao Zheng, Xuanting Xie, Shuo Wang, Bingheng Li, Ruizhi Pu, Zhao Kang, Charles Ling, Boyu Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.00457)  

**Abstract**: Graph domain adaptation (GDA) aims to transfer knowledge from a labeled source graph to an unlabeled target graph. Existing GDA methods typically assume that the source graph provides sufficiently complete information for reliable cross-domain alignment. However, this assumption is often unrealistic in practice, where only a small sampled source graph may be available due to privacy, annotation, storage, or data-collection constraints. In this paper, we study Cross-Scale Graph Domain Adaptation (CSGDA), where adaptation is performed from a limited-scale source graph to a larger target graph. Our empirical results show that CSGDA exhibits larger local and global discrepancies than conventional GDA, as the source graph provides only limited local structures and limited coverage of the global structure. To address this challenge, we propose a local-global structural alignment framework that, at the local level, augments neighborhood structures to compensate for limited local structural information. At the global level, it extracts global structural patterns and aligns source and target distributions. An adaptive GCN-MLP module then integrates the compensated local structures and extracted global patterns for domain alignment and target prediction. Experiments across multiple graph adaptation benchmarks and sampling ratios demonstrate that our method consistently improves adaptation in the presence of severe source-graph incompleteness. 

---
# One Encoder, Many Nuances: Adding On-Device Text Classification Tasks in Closed Form 

**Authors**: Sayan Rakshit  

**Link**: [PDF](https://arxiv.org/pdf/2612.00445)  

**Abstract**: On-device virtual assistants run dozens of lightweight text classifiers--spanning intent detection, topic routing, sentiment analysis, and spam filtering---and the standard engineering solution is to train, store, and maintain one separate neural model per task. In this paper, we show that a single vocabulary-free encoder of 1.1,MB can serve all of them simultaneously and extend to brand-new tasks without a single gradient step. Each task owns a 1,KB low-rank similarity lens; when a new task arrives, its lens is solved in closed form from just 20 labelled examples per class. The central technical obstacle is that a compact hashed encoder knows nothing about words absent from its initial training tasks. We overcome this bottleneck by pre-filling the shared hash table via sparse least squares against a sentence-embedding teacher's word vectors, and then distilling that teacher over a general English corpus during multi-task training. Across eight public benchmarks, one shared encoder matches or outperforms eight separate models (93.1 vs.\ 92.1 average over the seven classification tasks) while cutting total storage across all eight tasks from 7,960 to 1,096,KB. Added from 20 shots per class, unseen tasks come within about one point of a TF-IDF classifier trained on the same shots and substantially outperform per-task neural models trained from scratch, while trailing a $7\times$ larger static embedding model. On spoken utterances (SLURP transcribed with Whisper), an ASR-invariance objective improves intent accuracy across every word-error-rate band. Finally, we present an honest baseline audit showing that simple TF-IDF classifiers beat several published tiny-model numbers when per-task memory is unconstrained, and we release code that reproduces every table on a single free GPU. 

---
# DRIFT: Unsupervised Unlearnable Segmentation via Semantic Structure Disruption 

**Authors**: Jiale Cai, Zhihao Li, Gezheng Xu, Ruiyi Fang, Hao Zheng, Zhimin Mei, Song Tang, Charles Ling, Boyu Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.00438)  

**Abstract**: Unlearnable examples (UEs) aim to prevent machine learning models from extracting useful information in protected training data. Extending UEs to segmentation is practically important but challenging, because pixel-level annotations are expensive to obtain and therefore cannot be assumed available when generating protective perturbations. This motivates us to study unsupervised unlearnable segmentation, where UE perturbations must be generated without segmentation annotations. Since dense prediction fundamentally relies on region-level affinity and cross-layer feature correspondence, effective segmentation data protection faces a twofold design challenge: perturbations should induce misleading alternatives to these structural priors, while the induced structure must remain easy to fit so that downstream segmentation models can adopt it during training. To address these challenges, we propose DRIFT (Disrupting Region-level and Interlayer Feature sTructure) an unsupervised method that generates unlearnable examples for segmentation. Specifically, DRIFT constructs pseudo region-level affinity and pseudo cross-layer correspondence from clean-image features. It then optimizes perturbations to steer the extracted features of protected images toward the misleading pseudo-structure rather than the clean one, while an auxiliary structure learner, trained to predict pseudo-region assignments, explicitly encourages the induced structure to remain easy to fit. Extensive experiments across four segmentation datasets and multiple architectures demonstrate that DRIFT provides strong protection, consistently degrading the generalization performance of models trained on protected data and remaining competitive with the supervised UE baseline. 

---
# FormalClaw: Reliable Agent Communication through Verification-Grounded Protocol 

**Authors**: Hantao Lou, Xinxiong Wu, Jiayi Zhou, Yaodong Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.00411)  

**Abstract**: Large language model agents are increasingly deployed in domains with real-world consequences, where they operate through complex reasoning processes involving tool use, environment interaction, and multi-agent coordination. This expansion creates a reliability concern beyond existing ad hoc intervention or post hoc moderation: How can agentic communication preserve precise specification without demanding end-to-end formalization? In this paper, we introduce FormalClaw, a verification-grounded communication protocol for agents. FormalClaw replaces unstructured instruction with verifier-checkable contracts that encode goals, assumptions, constraints, and evidence obligations. By making contracts and evidence as communication objects, FormalClaw generalizes formal verification from post-hoc oversight to execution-time communication. We instantiate this protocol across single-agent and multi-agent settings, and our experiments show that FormalClaw contracts can improve agent execution relative to natural-language and programmatic feedback while incurring modest verifier-side latency in our evaluations; on ClawArena, where every refinement method receives the benchmark's per-round feedback, FormalClaw achieves up to a 2.05$\times$ improvement over natural-language refinement for Qwen3.5-2B. Further experiments demonstrate that FormalClaw improves robustness against vulnerability propagation and benefits iterative refinement when benchmark feedback is available. 

---
# Source Exclusion and Datamarking in Scientific Claim Verification under Prompt Injection 

**Authors**: Kainan Zhou, Janet Sung, Lu Yi, Zhaoyi Li, Hang Xiao  

**Link**: [PDF](https://arxiv.org/pdf/2612.00409)  

**Abstract**: Can a fact verifier lose the evidence for a conclusion even when the relevant abstract stays in view? We study this question on 20 SciFact claims, keeping two abstracts fixed and varying a third source, a procedural note. Qwen3-8B initially returns the correct verdict and a complete annotated rationale for 15 claims. A direct exclusion note leads to target-source omission and a wrong verdict on 11 of those 15. Adding a safety warning to the command yields 6 such failures. Marking all source text and adding system guidance lowers the counts to 5 and 1, respectively. Under the combined note, all six original failures disappear, but a different claim fails. Clean verdicts stay the same even as one correct answer loses its full rationale and another gains one. All six truncated responses across 160 validation calls exhaust the output budget before closing the reasoning block. A lexical ranker, Best Matching 25 (BM25), finds a complete rationale in its top three sentences on 82 of 100 additional clean claims. It also does so on the clean packets for 10 of the 11 direct-note failures. In those cases the verifier later omits a source whose supporting passage is readily located. 

---
# Physical Coding for Brownfield Laboratory Automation with Multi-Modal Agentic Mobile AI Robot 

**Authors**: Sung Yong Park, Minyu Huang, Atharva Naik, Hayoun Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.00384)  

**Abstract**: How can we transform an existing scientific laboratory into an autonomous one without the need to replace all current equipment and restructure the physical space? Most established laboratories are brownfield environments, meaning they contain a variety of legacy devices designed for human use and face significant spatial constraints, which makes installing fully integrated automation expensive and difficult. To address these challenges, we developed physical coding, a novel three layer framework (execution, tactical, and cognitive) that treats physical entities as control signals. Physical coding decomposes complex workflows into registered atomic tasks and enables system operation via natural language processing with Large Language Models (LLMs) and physical media like whiteboards. By mapping robot and environment interactions to software interpretable functions and their outcomes to behavioral states, we built a physical Application Programming Interface (API) that enables programmable control of legacy devices. As a proof of concept, we developed the Multi-modal Agentic Unit for Next-generation brownfield laboratory Automation (MAUNA), a cognitive mobile robotic system using low-cost hardware and open-source software with local edge computing. MAUNA successfully performed three representative laboratory tasks across separate stations, guided by voice commands and handwritten instructions: (i) loading a microplate to a thermocycler, (ii) initiating via a button press, and (iii) retrieving a sample tube for vortexing before returning it to the rack. Our physical coding provides a practical, secure, and affordable pathway for transforming traditional laboratories into programmable, autonomous spaces without requiring extensive infrastructure modifications. 

---
# Separating Base-Model and RL Contributions to Math Reasoning Gains 

**Authors**: Tomas Sikora  

**Link**: [PDF](https://arxiv.org/pdf/2612.00364)  

**Abstract**: When reinforcement learning (RL) makes a language model better at math, does it teach the model where a solution needs a different choice, which choice to make there, or both? Earlier work observes that RL changes few tokens, mostly where the base model is unsure of the next token. To separate what comes from RL, we train small models (Qwen, Gemma and Llama) with GRPO on GSM8K and Countdown and compare GRPO with three non-RL baselines: random weight changes of GRPO's size, the base model's own best other tokens, and fine-tuning on the base model's correct answers (RFT). The base model largely sets where outputs change. Random weight changes of GRPO's size also change outputs mostly at uncertain positions, and taking GRPO's tokens only at the base model's 20% most uncertain positions recovers 67-85% of GRPO's GSM8K gain, against 25-38% at random positions, so most of the gain sits where the base model is already unsure. RL, in contrast, largely decides which token is chosen. Inserting GRPO's tokens at the first ten points where the base model and GRPO disagree fixes 85-88% of the base errors that GRPO corrects, against 34-52% for the base model's best other tokens, and RFT gains at most a third as much as GRPO on either task. The underlying skill often already exists in the base model. Most of GRPO's correct answers are answers the base model already gives, and in Gemma, changing only the first word switches the base model to a more accurate solution style it already uses. 

---
# Implementation Matters in Monitorability Evaluations 

**Authors**: Matan Shtepel, Keertana Chidambaram, Vasilis Syrgkanis, Andrew Ilyas  

**Link**: [PDF](https://arxiv.org/pdf/2612.00347)  

**Abstract**: Robustly monitoring AI systems' misbehavior is critical to preventing real-world harm. A monitor is an automatic mechanism which tries to detect when LLMs misbehave. To assess the ability of monitors to detect misbehavior, prior work has developed monitorability evaluations. These evaluations are used to inform deployment decisions (e.g., the Claude Opus 4.6 and GPT-5.5 system cards), but it is not completely understood whether they are trustworthy indicators of our ability to detect misbehavior in the wild.
Motivated by this question, we define monitorability and monitorability evaluations. Within our definition we identify a set of implementation-level details that vary across existing monitorability evaluations. We find that some individually-reasonable decisions can substantially change downstream conclusions (e.g., about which actors appear most monitorable) while others make surprisingly little difference. For example, we find that many monitorability evaluations suffer from false, false positives, a common misclassification which vastly alters relative monitorability scores. More broadly, our study suggests there are fundamental, unresolved challenges to measuring monitorability. 

---
# Knowledge or Capability? Choosing the Model and Its Document as One Decision 

**Authors**: Evan Chen, Kelly Wan, Christopher G. Brinton, Liang Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.00339)  

**Abstract**: Efficiency is the key to making agentic systems built on large language models (LLMs) affordable at scale. In this paper, we tackle a combination that is crucial to this goal: routing each request to a suitable LLM, and loading the right knowledge into its prompt, such as a document or a skill file. The two interact, because the same document can help one LLM and harm another. However, existing systems face two key limitations: (i) a router chooses the LLM before it sees the document's effect; and (ii) joint methods judge a new document by its description alone, or always load it, even when it harms the chosen LLM. To address these limitations, we propose Knowcap, a framework that makes the two choices as one purchase and is designed to wrap around any existing router and retriever. We estimate what a document adds to each LLM, not only how relevant it looks, for documents seen in training and new ones. We prove that, under stated assumptions, our loss against the best choice vanishes as every choice gathers data, while a two-step design keeps a loss where its first step rules out that choice. We evaluate Knowcap in twelve settings across six domains. Wrapped around the strongest of four published routers, it gains up to 17.5 points of accept rate over that router followed by a threshold. A stronger router does not close this gap, because it ranks the LLMs without the document. When new documents arrive, Knowcap still gains up to 9.5 points over a router followed by a threshold. 

---
# SLED: Evaluating LLMs as Answerers and Judges for Low-Resource Domain-Specific Legal QAs 

**Authors**: Osamah Abduljalil, Hessah Alfurih, Waad Alhoshan  

**Link**: [PDF](https://arxiv.org/pdf/2612.00337)  

**Abstract**: Problem: Systematic evaluation frameworks for LLM-based legal question answering (QA) remain underdeveloped, especially in low-resource, non-English domains. Expert validation is costly, LLM judge reliability and self-preference bias remain uncertain, and public benchmarks risk training-data contamination. Purpose: We propose SLED (Systematic LLM Evaluation and Dual-assessment) to jointly assess LLM legal answer quality, judge consistency, and human expert alignment. Methods: SLED is instantiated on Kuwait Labour Law No. 6 of 2010 using 125 contamination-minimised Arabic QA pairs: 16 scenario-based pairs from subscription judicial rulings and 109 from a print-only legal book, mapped to statutory provisions by an experienced Kuwaiti lawyer. Four LLMs (GPT-4o, Qwen, LLaMA-3, DeepSeek) act as answerers and judges using BM25 RAG (K=8) and IRAC prompting. Each judge scores all models (including itself) three times on correctness, completeness, and fluency (1-5 scale, median-stabilised). A 4x4 matrix analyses self-preference bias, and a legal expert reviews 100 stratified answers. Agreement is evaluated using ICC, weighted kappa, Spearman's rho, and Wilcoxon signed-rank tests. Results: LLM judges achieve high within-judge stability (mean ICC=0.92) but low cross-judge correctness agreement (ICC=0.42). Qwen and DeepSeek lead in correctness and completeness, whereas LLaMA-3 trails across metrics and shows the largest self-scoring tendency with weak expert alignment. Cross-model scores excluding self-evaluation align broadly with expert judgment, while retrieval failures reduce correctness by 1.5 points (p=0.009). Conclusion: SLED shows that judge stability does not guarantee cross-evaluator agreement, highlighting the need for cross-model evaluation and targeted human validation in specialised, low-resource legal QA. 

---
# GLIMPSE: Grounding LLM Agents In Live Map Services through Probing, Sampling, and Execution 

**Authors**: Marzieh Mehdizadeh, Nathan Brown, Ricardo Castro Garcia  

**Link**: [PDF](https://arxiv.org/pdf/2612.00323)  

**Abstract**: Public map services change over time, and their catalog descriptions often omit the field names and values needed to answer a spatial question. We present GLIMPSE, a system in which large language model agents search a catalog of 730 ArcGIS layers, inspect live schemas, sample stored values, and test filters. A deterministic verifier guides revisions to each spatial query plan. We evaluate GLIMPSE on GeoPlan-Bench, a benchmark of 291 requests, including 255 generated from executed reference plans. On the 286 answerable requests, GLIMPSE achieves execution accuracy ranging from 86.7 to 88.8 percent. A single-pass retrieval-augmented generation baseline achieves 11.2 percent with its original model and 26.6 percent with gpt-5.5. With the same model and dense retriever, accuracy rises from 26.6 to 88.8 percent when agents can inspect and query the services. By contrast, verifier feedback without tools does not significantly improve the original baseline. Removing value sampling reduces accuracy from 87.4 to 72.7 percent for gpt-5.4-mini. On this benchmark, checking what a service actually stores is more useful than revising a plan from error feedback alone. 

---
# INTERACT-Med: Clinically Grounded and Controllable Patient Simulation for Medical Agent Evaluation 

**Authors**: Tianran Hu, Ben Nguyen, Jimmy Feng, Daniel Yue Zhang, Yuan, Vijay Kalmath, Veronica Chatrath, Yuan  

**Link**: [PDF](https://arxiv.org/pdf/2612.00262)  

**Abstract**: Evaluating medical agents through patient simulation requires both clinical realism and experimental controllability. Existing patient simulators capture selected behaviors, but clinical communication research has not been systematically operationalized for medical agent evaluation.
We introduce INTERACT-Med, a clinically grounded and controllable patient simulation framework that translates clinical communication knowledge into explicit mechanisms governing patient interactions. Through a review of 339 publications, we develop a taxonomy of 107 patient behaviors. The framework operationalizes these behaviors through case-specific simulation scripts that explicitly connect clinical facts, patient behaviors, and response-dependent correction conditions. By separating these specifications from patient response generation, the framework enables systematic variation of interaction conditions and fine-grained analysis of information acquisition failures.
We instantiate the framework as INTERACT-MedQA, a benchmark comprising MedQA derived cases with 1,676 key clinical facts. Evaluation of 27 medical agents reveals substantial limitations in clinical information acquisition and verification. Mean coverage of key facts requiring physician inquiry declines from 78.1% with cooperative patients to 49.3% when information distortion is additionally introduced. Agents exhibit systematic gaps in history-taking, particularly in past medical and social history. Conversational friction can lead agents to prematurely conclude consultations or redirect their attention from information gathering toward reassurance and persuasion. Agents elicit corrections for only 22.8% of facts delivered in distorted form, struggling both to recognize when information requires verification and to adapt their questioning to recover accurate information. 

---
# Improved Wire Lower Bounds for Constant-Depth Threshold Circuits Computing Parity 

**Authors**: Hanchao Zhou, Jialei Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.00239)  

**Abstract**: Impagliazzo, Paturi, and Saks (SICOMP 1997) proved that depth-$d$ threshold circuits with arbitrary real weights computing parity on $n$ bits require $n^{1+\Omega(c^{-d})}$ wires for a constant $c$; the base quoted for the known bounds is $c = 1+\sqrt{2} \approx 2.414$, while the constructions of Paturi and Saks use $n^{1+O(\phi^{-d})}$ wires with $\phi \approx 1.618$. We improve the base to $2$: every such circuit has $\Omega(n^{1+1/\Sigma_{d-1}}/(\log n)^{15/2})$ wires, where $\Sigma_{d-1} = (\frac{3}{5}+o(1))\,2^d$; for fixed $d$ this is at least $n^{1+\frac{5}{3}2^{-d}}$. The proof extends Klein's fractional-shift method for hypercube edge slicing to layers of bounded variable read-degree with arbitrary weights, using a dyadic decomposition of each gate's weights. The same restriction lemma improves the exponent of the Impagliazzo--Paturi--Saks gate lower bound by a factor of $4/3$ and gives depth-$d$ threshold-formula lower bounds of $n^{1+\frac{2}{3(d-1)}-o(1)}$; consequently, for every constant $d \ge 6$, depth-$d$ threshold formulas for parity need polynomially more wires than depth-$d$ threshold circuits. Finally, we show that our single-step analysis is tight, up to polylogarithmic factors, for interior product-rounding schemes with constant margin, and we show what a stronger single-step lemma would imply for hypercube edge slicing and for wire complexity. 

---
# Scaling Proactive Compute: When Agents Anticipate the Task 

**Authors**: Shayan Talaei, Gino Chiaranaipanich, Amirreza Zeinali, Amir Youssefi, Azalia Mirhoseini, Amin Saberi  

**Link**: [PDF](https://arxiv.org/pdf/2612.00191)  

**Abstract**: Agents often have access to the context of their environment, like a code repository or a company's filesystem, even before the task arrives. Yet they spend much of their time waiting for the task to arrive and for each tool call to return. Agents can use this time to anticipate the task and prepare for it, spending what we call proactive compute. We scale proactive compute at the token level using budget forcing and measure how performance, computational cost, and test-time efficiency change with it, evaluating four model families over nine benchmarks spanning software engineering, legal work, algorithmic reasoning, and mathematics. Before the task arrives (offline case), a 128k-token study lets a solver at T=64 reach accuracy that otherwise takes a 15x larger test budget on SWE-QA-Pro and 7x on StudyBench. Proactive studying reduces the test-time work the solver needs: on SWE-QA-Pro, a 16k-token study more than halves test-time reasoning and cuts tool calls tenfold at matched performance. When the context outgrows one context window, as in Harvey LAB's 112M-token legal filesystem, we design structured and multi-agent studying methods whose test-time efficiency keeps improving as proactive compute grows. After the task arrives (online case), agents that keep working while their commands run reach the median human score 1.6-2.0x sooner on eight MLE-Bench tasks. Overall, these results establish proactive compute as another axis of scaling large language model performance, complementary to test-time compute. 

---
# Beyond Theorem-Proving: How Hard Are Mathematical Conjectures for AI? 

**Authors**: Ryan Alweiss  

**Link**: [PDF](https://arxiv.org/pdf/2612.00126)  

**Abstract**: In 2026, the field of mathematics was completely transformed by AI. We believe that the systematic study of AI progress in mathematics will greatly enhance our understanding of both mathematics and AI itself. We make a first attempt at formalizing the AI-difficulty of a conjecture, ask about the distribution of AI-difficulty within and across various fields of pure and applied mathematics, and discuss the difference between problems that need a stronger model and problems that need only more compute. Since mathematics is one of the most reliable benchmarks of AI progress, we expect this study to have applications well beyond mathematics, in particular to the study of AI progress more generally. Importantly, it gives human mathematical expertise a role to play in understanding AI. 

---
# A Multi-Criteria Decision Support Framework for Agricultural Fuel Demand Forecasting: Comparative Analysis of Machine Learning Approaches with Domain-Specific Feature Engineering 

**Authors**: Mustafa Çoban, Hüseyin Oktay Altun, Semih Yumusak  

**Link**: [PDF](https://arxiv.org/pdf/2612.00095)  

**Abstract**: This study presents a comprehensive multi-criteria decision support framework for agricultural fuel demand prediction using machine learning algorithms. The research utilizes real operational data from Tarnet A.S., comprising 21,187 daily transaction records collected from agricultural cooperatives in Antalya, Türkiye, spanning from 2019 to 2021. A novel Agricultural Fuel Demand Feature Taxonomy (AFDFT) is proposed, organizing 844 features into five hierarchical categories: temporal, agricultural activity, operational, environmental, and economic factors. Eight machine learning algorithms were systematically evaluated using a multi-criteria approach that considers accuracy, statistical significance, effect size, and performance stability. The XGBoost algorithm emerged as the optimal solution, achieving 78.01% classification accuracy with statistically significant superiority (Friedman test chi(7)= 23.15, P<0.01) and small to large effect sizes (Cohen's d ranging from 0.42 to 12.84). The framework demonstrates practical applicability for decision support in agricultural fuel management, providing actionable insights for resource optimization in the agricultural sector. 

---
# When to Speculate, When to Learn: Workload-Aware Control for Online Self-Evolving Speculative Decoding 

**Authors**: He Liang, Jingbo Wen, Yue Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.00081)  

**Abstract**: Online training can help a speculative decoding drafter adapt to serving traffic, but each update on a shared GPU consumes capacity that could serve current requests. Whether an update repays its cost depends on load, attainable draft acceptance, and how long the workload persists. We present a controller that jointly decides when to speculate, how much GPU time to allocate to training, and when to stop training under a latency target. It combines a load-dependent performance frontier with calibrated learning curves to map attainable acceptance to serving throughput and express both future gains and immediate training costs in output tokens. At light load, the controller uses spare capacity to train. Under contention, it forecasts net token gains over the estimated remaining workload duration, accounting for training-data availability and the time needed to complete an update. We implement the controller in vLLM and port it to SGLang. Across 81 runs with EAGLE-3 drafters, three workloads, and nine policies, the controller improves saturated throughput over static speculation by 18.0% on Qwen3-8B code, 87.7% on Qwen3-8B Chinese generation, and 8.0% on Qwen3-30B-A3B code. Its throughput lies within 4.7% of the best evaluated policy on each workload. On Chinese traffic, disabling the speculation switch reduces saturated throughput by 43.8% relative to the full controller. On dense code, payback-based allocation reduces the mean training duty cycle from 16.0% to 6.7% while maintaining competitive throughput. In simulation across 35 unseen trace windows, a short-horizon variant achieves latency-constrained goodput within 0.6% of the best evaluated simple policy in every window. Mixed-traffic experiments expose the limits of training near the speculation break-even point, while simulated domain bursts show that longer workloads give drafter improvements more time to repay the cost of training. 

---
# Relational State Memory: Remembering What Relationships Become 

**Authors**: Xiangshuai Liao, Ying Li, Junyu Xuan, Zikai Song  

**Link**: [PDF](https://arxiv.org/pdf/2612.00020)  

**Abstract**: A social agent may recall every interaction with a collaborator and still face a consequential question: should this person be entrusted with the next important deadline? Answering requires interpreting what repeated cooperation, conflict, and repair have made of the relationship. Motivated by cross-session collaboration through Web assistants, we introduce Relational State Memory (RSM), a persistent relationship layer that updates trust, respect, dependence, and conflict while retaining access to episodic evidence. To compare the behavioral consequences of two implemented construction routes, we evaluate online RSM against one-shot reconstruction under the same state schema, alongside full-history, retrieval, and summary memories. Across 30 constructed dyads, six relationship patterns, and three model families, the two routes differ on 32-40% of categorical decisions, with paired willingness differences of -12.26, -8.07, and -6.98 points. The contrast is particularly pronounced for gradual shifts in dependence and authority, rather than only salient breaches. In a three-annotator human reference, reconstruction has the lowest decision agreement among the tested conditions for all three models, while RSM supplemented with episodic evidence shows higher observed agreement than reconstruction. Human state annotations and schema and update-rule analyses characterize state correspondence and sensitivity to construction choices. RSM thus offers social agents a way to remember not only what happened, but what the relationship has become. 

---
# From Internal Evidence to Behavioral Commitment in Embodied Skill Selection 

**Authors**: Hanyu Wang, Vaishnav Tadiparthi, Nakul Agarwal, Hossein Nourkhiz Mahjoub, Ehsan Moradi Pari  

**Link**: [PDF](https://arxiv.org/pdf/2612.00018)  

**Abstract**: Agent Skills expose a name and a short description for every skill before any procedure is loaded, and an agent selects a skill from this metadata alone. In this study, we examine where skill selection fails. Across three vision language models and two skill libraries grounded in embodied tasks, selectors choose the correct skill for only 43% of the tasks on average. A wrong selection may arise because the selector misunderstands the task or because it misreads the skill library, and the two failures call for different remedies. To investigate them, we first probe the hidden states before the skill name is written and find the correct skill linearly decodable for 64% to 86% of tasks. Task-relevant information thus remains available even when the selector produces a wrong name. We then test contrastive activation steering, which improves selection accuracy by only 1.6 points on average. Next, we edit the skill library while holding the task and selector fixed. Removing the skills that can never be correct raises accuracy by 13 to 24 points. Swapping the names of the correct skill and a closely related skill makes selectors follow the correct name more often than the correct description. Finally, training with token-level or representation-level supervision improves selection in most settings, while instruction-level probe accuracy remains largely stable. Further analysis of Qwen3-VL-8B indicates greater use of descriptions after training, particularly on EB-ALF, alongside continued sensitivity to skill names. These findings suggest that changes in metadata use contribute to the observed improvements in selection. 

---
# When Road IDs Do Not Transfer: Road-Set-Adaptive Trajectory Recovery Across Cities 

**Authors**: Minghao Chen, Youhao Huang, Ziquan Fang, Yunjun Gao  

**Link**: [PDF](https://arxiv.org/pdf/2612.00012)  

**Abstract**: Road-level trajectory recovery reconstructs traversed road segments from sparse GPS observations, supporting location-based Web services. Cross-city recovery remains challenging when the target road network has no reusable road IDs and its attributes and spatial layout differ from those of the source city. Existing approaches face two limitations: road-level transfer models rely on city-specific road IDs and output layers that cannot be directly reused on a new network, whereas transferable coordinate-based models require a separate map-matching stage to obtain road-level trajectories, introducing additional matching errors. We propose Roamer, a road-set-adaptive framework for direct cross-city road-level trajectory recovery. Roamer employs an ID-free road-scoring mechanism that encodes roads from their attributes, geometry, and turn-annotated connectivity using a shared encoder, enabling road recovery over different road sets without rebuilding city-specific output layers. To distinguish roads with similar intrinsic features, it constructs a trip-conditioned road table that augments road representations with their relative spatial relations to visible observations. A directional gap-to-map retrieval module retrieves road evidence for each observation gap, preserving upstream and downstream connectivity to support inference of the missing road sequence. A pre-trained language model adapted via low-rank adaptation (LoRA) integrates retrieved map evidence with trajectory observations to jointly recover missing roads and moving ratios. Experiments show that Roamer i) improves cross-city trajectory recovery accuracy by 18.75%--44.64% and reduces MAE by 23.73%--51.83% over the strongest baselines, across six transfer directions and three sparsity levels; ii) achieves the best single-city trajectory recovery accuracy among 12 baselines; and iii) demonstrates model robustness and scalability. 

---
# Awareness-Enabled Physics for Missing-Mechanism Discovery in Battery Ageing Dynamics 

**Authors**: Wei Li, Wei Zhang, Bei-er Jia  

**Link**: [PDF](https://arxiv.org/pdf/2612.00004)  

**Abstract**: Accurate prediction of battery ageing is limited not only by parameter uncertainty, but also by physical mechanisms that are absent from the governing model and progressively emerge during long-term operation. Existing physics-informed learning approaches generally operate within prescribed physical structures and therefore have limited capability to determine when and how those structures should evolve. Here we introduce an Awareness-enabled Associative Physics Network (A2PN), in which model mismatch generates node-wise Awareness across the electrochemical domain. The adaptive dynamics of Awareness provide the fundamental state through which the model senses structural insufficiency and initiates autonomous physical adaptation. On a slower cycle-level timescale, Awareness-induced physical evidence drives autonomous competition among candidate mechanisms and enables cognition of the dominant ageing process, while information accumulated from multiple batteries is progressively consolidated into transferable cross-battery memory. Without prescribing the evolution of the missing degradation source a priori, the resulting electrochemical model generalizes across batteries with terminal SoH spanning approximately 0.8 to 0.2. Using only the first 100 cycles for initialization, the A2PN reproduces the subsequent SoH trajectories of 47 validation batteries with a mean prediction error of 0.016. Finally, deployment on a resource-constrained edge platform demonstrates the feasibility of online operation. These results establish a pathway towards physical models that can sense their own insufficiency, autonomously identify missing ageing mechanisms and progressively evolve their governing representation during operation. 

---
# SpatialPaw: Delegating Spatial Reasoning for Fast, Lightweight Training-Free Agents 

**Authors**: Minkyeong Jeon, Seokju Cho, Eunju Yang, Donghwan Shin, Honggyu An, Seojeong Park, Wooseok Jang, Jaewoo Jung, Mungyeom Kim, Min-Hung Chen, Hyunjung Shim, Seungryong Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.02447)  

**Abstract**: Multi-step spatial agents achieve strong 3D/4D reasoning by planning and writing tool-calling code across turns, yet this iterative loop incurs heavy multi-turn decoding and tool latency even on large models, and struggles on lightweight vision-language models (VLMs) due to unrecovered code errors, repeated perception calls, and misread visual outputs. We propose SpatialPaw, a training-free agentic framework that delegates 3D spatial computation from the VLM to external modules, replacing multi-turn code generation with direct answering from compact text. Given a question, the VLM selects the relevant objects, keyframes, and viewpoint, whose 3D positions and motion are then computed and summarized in a compact text graph. The VLM prefills the video, question, and text graph only once and reuses the resulting KV cache to generate multiple answers in parallel for majority voting, substantially reducing redundant computation and inference latency. Without any training, SpatialPaw generalizes across model families and backbones from 0.8B to 125B. With a 4B backbone, it ranks first across seven benchmarks, outperforming spatially fine-tuned models and training-based agents while running 2.7x-7.1x faster than training-free agents, and at 125B it achieves accuracy competitive with recent multi-step agents while running up to 10.6x faster. 

---
# WASD: Writing Agents Steer Dreams 

**Authors**: Xi Lin, Zhixu Li, Wenqian Zhang, Zhenghao Ni, Dayong Fang, Jiachen Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.02446)  

**Abstract**: General-purpose agents offer strong spatial and task reasoning but are too slow for closed-loop control; robotic foundation models (RFMs) act at the control rate but struggle in out-of-distribution states. Combining them is a natural choice but requires a lightweight interface for agents to reliably steer the RFM. We introduce Writing Agents Steer Dreams (WASD), which steers a World Action Model (WAM) by selectively rewriting its imagined future. This interface works across WAMs, improving recovery success by 15.3% absolute over the same correction in language. WASD has two variants: WASD-Zero and WASD-Tune. In WASD-Zero, the agent reads and edits predicted futures once before and once during execution, without retraining. On LIBERO-Recover, it raises OpenWAM from 52.2% to 67.0% and Cosmos from 42.7% to 61.4%, matching oracle guidance with over 40 times fewer tokens than an agent harness. However, even with oracle guidance throughout execution, some failures remain unresolved, suggesting that guidance alone cannot compensate for missing specific execution skills. WASD-Tune therefore additionally incorporates automatically generated successful guided rollouts and a small amount of agent-generated skill data into post-training and calibrates the applicability of runtime guidance, reaching a state-of-the-art 71.8% and exceeding naive post-training (50.1%). Real-robot experiments further demonstrate the effectiveness of the approach. Project website: this https URL . 

---
# When Budget Forcing Fails: Forced "Wait" Extensions Add Little Beyond the Token Cap and Run-to-Run Noise 

**Authors**: Luis Leal  

**Link**: [PDF](https://arxiv.org/pdf/2612.02436)  

**Abstract**: Budget forcing, introduced with s1, controls a reasoning model's thinking in two ways: it caps thinking at a token budget, and it extends thinking by suppressing the end-of-thinking delimiter and appending "Wait". The extension is credited with raising AIME 2024 accuracy of s1-32B from 50.0% to 56.7%. Prior work has already reported that most of the scaling comes from the cap and that forced extension is unreliable; we do not claim that as new. We measure how large the extension effect is and how much of what single runs show is noise, using about 410,000 generated answers from ten open models and a paired re-analysis of the s1 authors' released outputs. (i) With s1-32B on 150 competition problems and four runs, where each forcing level continues the same trace, four forced Waits change accuracy by +0.67 points (95% CI [-0.67, +2.00]) for 28% more thinking tokens: equivalent to zero within a pre-specified +/-5-point margin, and excluding a gain of the published size. (ii) On the same traces, cutting thinking at 2,000 tokens costs 10.8 points [7.3, 14.7]: the scaling curve is a truncation curve. (iii) In the authors' own files the headline gain is two problems of 30 (exact p=0.50), and none of 42 forcing comparisons is significant. (iv) Across six reasoning models at an 8,192-token budget the effect is small and positive (+1.24 points [+0.62, +1.89]), comes from two models, and changes sign with how capped traces are scored. (v) Identical greedy requests flip the grade of 3-7% of reasoning-model answers, and a simulated 30-problem study reports a gain of at least 6.7 points 6% of the time with paired traces and 23% with separate runs when the true effect is +0.67. Forcing fails clearly in one case, a small distilled model driven to loop until the cap; elsewhere it mostly does little, at a cost. Our pipeline does not reproduce the published s1-32B baseline, a limit we discuss. 

---
# Video Models as Generative Renderers: Foundations, Interfaces, Systems, and Beyond 

**Authors**: Xinye Li, Liuzhou Zhang, Te Sun, Shipeng Luo, Lingshuai Lin, Yijie Jin, Zirui Lang, Guian Fang, Haoqin Hong, Xuyang Liu, Yuxuan Tian, Chaoran Feng, Yue Su, Enjun Du, Shihong Huang, Yuzhe Chen, Jiarui Chen, Jiaxin Fang, Kexu Cheng, Hanqing Wang, Xiangnan Wu, Jingwen Wu, Haojing Chen, Ye Huang, Zhenhao Zhang, Siyuan Li, Dengpeng Wu, Haodong Chen, Disen Lan, Yuanlei Wang, Tinghe Zhang, Wulin Xie, Shu Wu, Yan Huang, Yanbiao Ma, Shaofeng Zhang, Yuchao Gu, Kevin Qinghong Lin, Zhijie Deng, Fangqiang Ding, Linfeng Zhang, Wai Lam  

**Link**: [PDF](https://arxiv.org/pdf/2612.02428)  

**Abstract**: Computer graphics separates building a scene from rendering it into pixels, whereas early text-to-video models folded both tasks into one generator. Recent systems are separating them again: what a video contains and how it unfolds are increasingly specified upstream -- through detailed prompts, reference images and clips, or spatial proxies from artists, programs, game engines, and simulators -- leaving the video model to preserve what is specified and fill in the remaining visual detail. We call video models used this way generative renderers, and argue that video generation is shifting from open-ended content invention toward faithful conditional rendering. We organize external inputs along a specification ladder: text prompts (tier 0), subject references (tier 1), combinations of images, clips, audio, and timed text (tier 2), and externally constructed structure (tier 3), supplied as a fixed clip before generation (3a) or streamed from an evolving state (3b). Synthesizing over 340 works and comparing 72 representative systems across tiers 1-3, we examine why this shift is happening now (physics, memory, iteration cost), why completing coarse proxies generatively remains attractive where rasterization requires finished 3D assets, and what separates 2026 systems from 2023 pipelines: persistent programmatic state, native clay references in commercial models, and real-time streaming. We then review interfaces, proxy interpretation, training, streaming, adherence evaluation, and the conditions under which this separation would fold back toward end-to-end generation. 

---
# Understanding how Island Connectivity Effects Lineage in Evolutionary Quantum Circuit Search 

**Authors**: Devroop Kar, Ryan Vogt, Travis Desell  

**Link**: [PDF](https://arxiv.org/pdf/2612.02426)  

**Abstract**: Island models distribute evolutionary search across subpopulations, and the connections between islands can affect diversity and convergence. How these connections shape the search for quantum circuits whose parameters must be trained remains unclear. We study island topology in EXAQC, an asynchronous neuroevolution framework that jointly optimizes variational quantum circuit structures and their parameters. We compare fully connected, ring, star, mesh, tree, and random topologies across four UCI datasets, two image classification datasets, and five reinforcement learning environments. The topology determines which islands can supply parents for crossover and which can repopulate an extinct island. By tracing genome ancestry, we find that under full connectivity, descendants of a new global best reach half of the islands in the fewest insertions. Sparser topologies slow this spread, and the star routes cross-island parent selection through its hub. Within the evaluation budgets tested, we detect no statistically significant differences in final fitness across topologies. When an island goes extinct during a child's training, that evaluation can become stale. Stale evaluations account for about 2% of evaluated children on UCI tasks, 29% on image tasks, and 18% in reinforcement learning, where they consume about 22% of training time. These results motivate studying how lineage spread affects population diversity and designing extinction policies that account for evaluations still in progress. 

---
# Characterizing Latent Reasoning Dynamics in LLMs 

**Authors**: Prateek Humane, Supriyo Chakraborty, Atharv Naphade, Sabmit Sahu, Irina Rish  

**Link**: [PDF](https://arxiv.org/pdf/2612.02425)  

**Abstract**: Reasoning in LLMs is typically explained through two distinct mechanisms: the autoregressive generation of discrete tokens, and the looped refinement of a continuous latent state. Both improve performance by increasing inference-time computation, yet the continuous computational dynamics underlying an off-the-shelf, token-based model's reasoning have not been directly observed. We bridge this gap by formalizing token-based reasoning as state transitions over KV-cache prefixes, compressing this high-dimensional space with a KV-cache VAE. Our broader goal is to characterize these reasoning dynamics and better understand the underlying computations driving them. Analyzing the resulting state-space dynamics, we find that standard autoregressive LLMs implicitly perform latent reasoning: their trajectories closely mimic descent over error basins. Specific tokens drive this descent, some rapidly exploiting the error gradient and others escaping local minima to explore. We find trajectories to be relatively stable, quickly recovering their descent path after off-policy perturbations. Applying these mechanistic insights, we causally improve inference-time scaling by optimizing the token-budget tradeoff between trajectory depth and breadth. Specifically, we demonstrate that initializing diverse latent ``random seeds," much like in vanilla gradient descent, steers trajectories toward distinct local minima and yields a larger diversity in correct answers. Finally, we find that RL post-training reshapes the latent space to contain fewer basins, along with faster and more likely convergence to basins correlated with improved performance. 

---
# Green CI, Swallowed Errors: LLM Agents Clear Warnings but Keep the Bug 

**Authors**: Xiaobo Chen, Yan Mo, Sihong He  

**Link**: [PDF](https://arxiv.org/pdf/2612.02421)  

**Abstract**: Coding agents are asked to make continuous integration (CI) pass, and many pipelines accept a repair once the static-analysis warning is gone and the build is green. We ask whether a green build means the bug is fixed. We study one trap: a flagged exception handler in a function whose docstring says the exception must propagate. Hidden tests check the documented behavior. In two synthetic-code studies, one registered on OSF and one hash-frozen before testing, agents rarely suppressed warnings on real bugs (at most 1.2%). On these traps, however, they cleared the warning and kept the bug in 22.5-75.0% of cases, usually by narrowing the handler to the exception that must propagate. Plain CI accepted 85.8% of these wrong repairs, and with the exception rules of ruff or pylint, 50.0%. A generic reminder helped one of three agents; a docstring-review turn and a CI check derived from the docstring helped all three. A third study, hash-frozen before testing, used real library and recent GitHub functions and 7 agents, four of them frontier models. Under the original CI, agents left the documented exception swallowed in 9.7-51.5% of traps. The review turn, which also adds tool calls, lowered this for every agent. An executable contract witness in CI lowered it for 4 of the 5 agents tested. On the half of the units with a witness, the rate fell from 12.6-54.8% to 0.0-6.0% (post hoc). A passing build does not test the documented error path; pipelines should test it directly. 

---
# Can the General Public Teach Robots Using Vision-Language-Action Models? A Study on the Utility of VLAs and Data Collection Interfaces for Diverse User Populations 

**Authors**: Weiwei Gu, Prabin Kumar Rath, Prabhath Adireddi, Kartikay Milind Pangaonkar, Anmol Gupta, Anant Sah, Anudeep Sai Gottapu, Nakul Gopalan  

**Link**: [PDF](https://arxiv.org/pdf/2612.02385)  

**Abstract**: Recent vision-language-action (VLA) models have shown promising capabilities for learning general-purpose robotic behaviors from large-scale expert demonstrations and few-shot fine-tuning. However, little is studied about how effectively the general population can control and teach novel skills to robots using these general-purpose VLA models. We investigate these questions with a state-of-the-art VLA, and two widely used robot demonstration interfaces -- GELLO and a VR headset, through two separate within-subjects experiments targeting younger (YAs) (N=24) and older adults (OAs) (N=12). We find that both YAs and OAs favor performing the tabletop manipulation tasks themselves over instructing the VLA-controlled robot. Both populations report significantly lower workload (p<.05 for both) and significantly higher trust (p<.001 for younger adults; p<.05 for older adults) for manually completing the tasks themselves compared with verbal instruction. When teaching the robots for YAs, the task being taught significantly affects downstream VLA performance (p<.005), whereas the choice of teaching interface does not (p=.051), suggesting that task characteristics play a more prominent role in learning outcomes than the interface used to collect demonstrations. Additionally, younger adults are willing to voluntarily invest time and effort in teaching the VLA through teleoperation, spending an average of 7.44 minutes (SD=6.47) and providing average 10.00 demonstrations (SD=10.04) when given the opportunity to continue teaching. Overall, our results reveal a gap between the promise of general-purpose robot learning and general users' ability to command and teach robots within such a paradigm. 

---
# Taught Alike, Graded Alike: Why Better Models Make the Same Mistakes 

**Authors**: Liang Yue, Eric A. Vance  

**Link**: [PDF](https://arxiv.org/pdf/2612.02380)  

**Abstract**: When twelve frontier models from three labs agree against MMLU's answer key, the key is wrong on all 63 of those questions that experts or published sources can settle. The 142 public reward models of 17 developers err so alike that they count as 2.6 independent ones. When thirteen graders, the human vote among them, rank thirteen groups of reward models, they crown eleven different champions. Such shared errors and rankings are read as facts about the models. We show that they are made by keys, teachers and graders, and that one law joins the three. As models improve, learn from teachers or are pooled by graders, independent errors wash out and shared tilts concentrate, so the better the models, the more of what they share is made by us. Keys: by the experts' corrected key, frontier models err no more alike than the best earlier models (0.50 against 0.51). Teachers: in an experiment that assigns the teacher of 144 reward models, every LLM judge passes its errors to its students, more than a placebo with its accuracy and taste for length does and, in 28 of 30 cases, more than the real judge most like it. Graders: judges favour their own makers' models on a public leaderboard, and in our experiment no judge ranks the reward models trained on human votes above fifth of thirteen. Recusal grades each model only with the judges unrelated to it, found from the judges' own agreement without human labels. It ranks those models first and raises the rank correlation with the human order from 0.19 to 0.69. Check the key, recuse the teacher, name the grader. 

---
# Controlled Attribution for Selective Visual Reinspection in Multimodal LLMs 

**Authors**: Chenghao Yue, Yu Luo, Yuanlong Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.02370)  

**Abstract**: Multimodal large language models typically apply one visual processing path to questions with sharply different evidence requirements. A localized second view can reveal small objects or text, but it can also add cost, remove global context, or induce a generic second-pass effect. Accuracy gains alone therefore leave the source of improvement ambiguous. We present a controlled study of selective visual reinspection for frozen multimodal models. Active utility records repairs of incorrect direct answers and harms to correct ones, while matched controls replace the question-conditioned crop with a repeated original image, center crop, or random crop. On the pooled detail-centric family, localized reinspection outperforms all three controls under cluster-aware tests, while confidence routing concentrates positive utility on selected examples. A fixed-answerer intervention raises InternVL3 accuracy when its self-predicted crop is replaced by a Qwen-predicted crop, indicating that localization quality is a major bottleneck on V*. MMVP and Diagram+Table reveal generic reconsideration and lost-context failure modes. Reinspection helps when the acquired view supplies relevant evidence without removing necessary context. The code is publicly available at this https URL. 

---
# Autonomous formalisation of finite-dimensional quantum mechanics grounded in axiomatic foundations 

**Authors**: Weichen Winston Yin, Jacob M. Taylor, Dirk R. Englund, Frank H. L. Koppens  

**Link**: [PDF](https://arxiv.org/pdf/2612.02353)  

**Abstract**: Formalisation in a proof assistant gives mathematics machine-checked rigour, and artificial intelligence (AI) now performs this autoformalisation at scale. Physics has seen far less of this progress, although it arguably has more to gain. A formal physics library would trace every result back to its foundations, expose the assumptions and approximations that informal derivations leave implicit, catch errors reliably, and give AI-generated physics a verifier that checks not only its mathematics but its consistency with physical principles. Autoformalising a physics library requires more than certifying the mathematical correctness of individual results, as in the recent autoformalisation of new proofs of mathematical conjectures. It must also ensure that the mathematics captures the physical meaning of the source text, distinguish between a physical concept and its mathematical representation, and support practical use cases. We present an agentic AI system that, given only the source text, a mathematical foundation and the postulates of quantum mechanics, autonomously plans, writes, reviews and repairs a Lean 4 library of finite-dimensional quantum mechanics, coordinating its agents through live knowledge graphs. As a proof of concept, we applied the system to the textbook of Nielsen & Chuang. Without human intervention in the content of any item, it formalised 505 of the 509 items within its scope and corrected 24 errors in the book. The same library then served as the foundation for formalising research results beyond the book, including three research papers and 28 landmark theorems. To our knowledge, this is the first fully autonomous, textbook-scale autoformalisation of a field of physics, and the first physics library with a formally enforced postulate layer separating physics from mathematics. The system could be applied to any field of physics with a core of formal postulates. 

---
# Geodesic Tensor Diffusion for Estimation of the Local Riemannian Metric in Machine Learning 

**Authors**: Alexandre L. M. Levada  

**Link**: [PDF](https://arxiv.org/pdf/2612.02345)  

**Abstract**: Distances are the raw material of nearest-neighbour search, clustering, kernel methods and graph-based learning, yet the Euclidean distance between two data points can be badly misleading when the data lie on a curved, folded or non-uniformly sampled manifold. The object that tells us how to measure lengths and angles \emph{locally}, at each sample, is the Riemannian metric tensor. We present Geodesic Tensor Diffusion (GTD), a simple and scalable algorithm that estimates this tensor at every point of a dataset. GTD imagines a random walker that takes one short step from each sample and records the second moment of the step. Three design choices make this idea work on real data: steps are measured along shortest paths of a $k$-nearest-neighbour graph, so that they follow the data instead of cutting across folds; step probabilities are corrected by an $\alpha=1$ density normalization, so that densely sampled regions do not bias the estimate; and the reference point is excluded from its own neighbourhood. The algorithm needs one truncated Dijkstra search and one small singular value decomposition per sample, is embarrassingly parallel, and its cost grows only linearly with the ambient dimension. We explain, with simple arguments, why it works: the estimate does not depend on the sampling density, its systematic error is an explicit curvature term of order $h^2$, and it converges at explicit rates in which the ambient dimension enters only logarithmically. Experiments on synthetic manifolds, image manifolds in $\mathbb{R}^{1024}$ and handwritten digits confirm the theory down to its constants, show the advantages of GTD on folded manifolds and under non-uniform sampling, and identify its failure modes. A reference implementation is publicly available. 

---
# Elastic Coding: Robust Maximal Coding Rate Reduction under Label Noise 

**Authors**: Menghui Zhou, Vitaveska Lanfranchi, Po Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.02328)  

**Abstract**: The recently introduced principle of Maximal Coding Rate Reduction (MCR$^2$) aims to learn discriminative, low-dimensional structures from high-dimensional data. It has attracted growing attention for its role in diverse applications and the principled design of effective and mathematically interpretable deep neural networks. It exhibits striking empirical robustness to label noise. However, the underlying mechanisms and limits of this robustness remain poorly understood. In this work, we present the first systematic investigation of MCR$^2$ robustness to label corruption. First, we show that sample-wise normalisation in MCR$^2$ plays a crucial role in robustness by limiting the influence of individual samples on the overall representation structure. Consequently, corruption affecting a small fraction of labels has a limited impact on this structure, allowing MCR$^2$'s structure-based compression mechanism to remain effective. We then reveal when and why this robustness fails: intuitively, failure occurs when the underlying structure of corrupted samples overwhelms that of clean samples. We formally characterise this phenomenon through a clean-dominance gap, showing that concentrated corruption can create an off-class subspace whose spectral strength rivals or exceeds that of the clean subspace, leading to competing class-compression directions. Finally, our theoretical analysis motivates a new method, termed Elastic Coding, to address this failure. By decomposing the MCR$^2$ gradient, we identify the component of class compression that directly opposes label-independent global expansion. Elastic Coding therefore adaptively relaxes class compression when this conflict becomes excessive. Experiments across multiple datasets with structured and real-world label noise demonstrate that Elastic Coding achieves the best performance among the compared baselines in most evaluated settings. 

---
# A PAC Theory of Post-Training: Feasibility, Compounding, and Internalization 

**Authors**: Nam H. Le  

**Link**: [PDF](https://arxiv.org/pdf/2612.02327)  

**Abstract**: Large language models are improved after pretraining by reinforcement learning against verifiable rewards and by iterated distillation of their own reasoning traces. Whether this post-training creates capability or only sharpens what the base model already contains is debated almost entirely through empirics. Here we give the missing learning-theoretic account as a PAC theory. We model post-training as a rollout learner, whose only access to the task is the empirical mean reward of groups of n sampled completions, and ask when a target is probably approximately learnable in this access model. Group means carry Hoeffding precision Theta(1/sqrt(n)), and this single fact organizes the phenomenology: a visibility theorem bounding what any rollout learner can distinguish, so that correct modes rarer than 1/n can be erased without ever being sampled; a feasibility frontier at which inference-time computation of budget c multiplies the learnable signal, flipping a target from exponentially infeasible to cheaply learnable exactly when n c p_0 clears a constant, where p_0 is the base policy's per-attempt success probability; a compounding condition for iterated distillation; and a dichotomy under which compiling inference-time computation into weights is provably possible or impossible, depending on the direct policy class's representational degree. Simulations matching the theory exactly, in a tabular policy and in a small transformer, reproduce the frontier quantitatively, reproduce both sides of the dichotomy, and exhibit a further trap: once budget accuracy saturates, group-relative advantages vanish, and the signal needed for internalization dies precisely because the inference loop succeeds. Each bound yields a measurable prescription for LLM training. 

---
# AETHON: Deterministic Pre-Inference Defense for LLM Prompt Injection 

**Authors**: Leonardo Bruscagini de Lima, Jorge Valverde-Rebaza, Alexandre de Barros Barreto, Yuzo Iano  

**Link**: [PDF](https://arxiv.org/pdf/2612.02318)  

**Abstract**: Pre-inference defenses provide a lightweight and model-agnostic approach to mitigating prompt injection attacks in Large Language Model (LLM) applications. However, their practical reliability depends not only on detecting adversarial inputs, but also on preserving legitimate requests across heterogeneous data distributions. This paper investigates this challenge through AETHON, a deterministic pre-inference middleware combining rule-based detection with a calibrated TF-IDF/logistic-regression classifier. We extend the analysis of a previously reported experimental evaluation comprising 546 training prompts, 116 calibration prompts, and 7,064 external observations across four benchmarks, without introducing new model inference or experimental runs. Despite achieving an AUROC of 0.9515 on validation data, the detector exhibited substantial degradation under distribution shift, reaching an external macro AUROC of 0.5500. At the selected operating threshold, AETHON achieved a dataset-macro true-positive rate of 0.8098, accompanied by a false-positive rate of 0.6924. Moreover, 69.9% of benign NotInject prompts were incorrectly rejected, while the heuristic layer provided no additional detections beyond the supervised classifier. By distinguishing dataset-macro from pooled evaluation, examining the contribution of individual detection layers, and characterizing threshold-transfer failures, this study exposes critical limitations of conventional guardrail evaluation. The findings establish practical requirements for calibration governance, false-positive control, and reproducible security assessment, positioning AETHON as an efficient and auditable experimental framework while demonstrating why deployment readiness cannot be inferred from computational efficiency or in-domain detection performance alone. 

---
# Compressing Gated DeltaNet States with a Shared Value Basis and an Adaptive Residual 

**Authors**: Ivan Krivorotov, Egor Maximov, Aleksei Merkelov, Vasiliy Alekseev, Valentin Beliaev, Nikita Arsenin, Dmitry Bocharov, Aleksei Goncharov  

**Link**: [PDF](https://arxiv.org/pdf/2612.02307)  

**Abstract**: Gated DeltaNet maintains a recurrent state matrix for every active request. With the model weights fixed, we calibrate a value basis shared across layers and requests and pair it with a low-rank residual that adapts during generation. Each write introduces at most one new direction. The model reads from the updated factors before reducing the residual by spectral truncation (Spectral) or a single plane rotation (Plane). On Qwen3.5-2B, sharing uses 11.4% less persistent recurrent storage at batch eight than a fully adaptive factorization matched for FP32 storage at batch one. The fully adaptive control scores slightly higher on RULER and similarly on LongBench. Packing the coefficients in INT8 gives $9.17\times$ compression relative to dense FP32 states at batch eight, including bases and scales. With 4K prompt budgets, Spectral and Plane score 0.09 and 0.26 points below dense on RULER, respectively, and both are within 0.11 points on LongBench. On Qwen3.5-4B at batch one, Plane compresses the recurrent states by $7.21\times$ and scores 0.04 points below dense on RULER and 0.12 below on LongBench. At batch 64 on Qwen3.5-2B, INT8 Plane reaches $9.49\times$ compression with near-dense decode throughput under CUDA Graph replay. 

---
# Alignment and Convergence Analyses of Gradient Flow in Two-Layer Convolutional Neural Networks 

**Authors**: Wang Xiang, Saptarshi Chakraborty  

**Link**: [PDF](https://arxiv.org/pdf/2612.02304)  

**Abstract**: Understanding why gradient-based training of neural networks learns to extract signal and ignore noise remains a central open problem in deep learning theory. We take a step toward this goal by analyzing the gradient-flow dynamics of two-layer ReLU convolutional networks with sum-pooling, trained on the exponential or logistic loss for binary classification from a small, balanced initialization. Each input consists of one signal patch and some noise patches; the signal patches of the two classes lie in two well-separated, nearly antipodal cones, so that the label-signed signal patches share a common axis $u_*$, and the noise patches are orthogonal to the signal subspace. Our main result indicates that during the early phase of the training, every filter that activates a signal patch of its own class at initialization aligns with either $u_*$ or $-u_*$, depending on the sign of its second-layer weight, to a prescribed cosine $c^*$ and within an explicit time determined by the signal geometry; such a filter thereafter activates every signal patch of its class and none of the other class. The alignment is driven by a self-reinforcing feedback mechanism. Since same-class signal patches lie in a narrow cone, every activated signal patch pushes the filter toward all the others, thus toward the axis. The noise patches, being orthogonal to the signal subspace, enter the analysis only through a single scalar that bounds their aggregate effect. In the second phase of the training, the projection of the aligned filter onto $\pm u_*$ grows monotonically, and the training loss decays at rate $O(1/t)$. Experiments on synthetic and MNIST data confirm the two phases. 

---
# GigaEvo-Robotics: From Failed Rollouts to Reusable Skills for Long-Horizon Tasks in Simulation and on Real Robots 

**Authors**: Egor Cherepanov, Nikita Kachaev, Aleksandr Ermakov, Aleksei Staroverov, Anatoly Onishchenko, Damir Shodiev, Artem Pshenitsyn, Andrei Spiridonov, Konstantin Soshin, Alexander Krapukhin, Viktoriia Zinkovich, Victoria Smirnova, Vlad Shakhuro, Dmitry Yudin, Aleksandr I. Panov, Alexey K. Kovalev, Tatiana Zemskova  

**Link**: [PDF](https://arxiv.org/pdf/2612.02290)  

**Abstract**: Developing reliable robot controllers for long-horizon manipulation requires iterative debugging, task-specific adaptation, and the reuse of previously acquired capabilities. We introduce GigaEvo-Robotics, an agentic evolutionary framework for the automated development, refinement, and reuse of robot controllers. The framework combines coding agents, rollout-driven program refinement, and quality-diversity search to evolve executable closed-loop controllers operating on RGB or RGB-D observations and proprioception. Evaluating each offspring and its parent on identical task configurations yields paired rollouts that reveal improvements and regressions and guide evolutionary selection. Experience accumulated during search is distilled into a persistent library of executable skills, textual insights, and complete planners, allowing subsequent searches to build upon previously developed solutions. We conduct an extensive evaluation of GigaEvo-Robotics on long-horizon mobile manipulation, with evolved planners achieving a mean task-level Q-score of 0.689 across the 14 reported BEHAVIOR-1K tasks and perform manipulation tasks in previously unseen RoboCasa365 kitchens without further adaptation. We also evaluate real-to-sim-to-real transfer across different robot embodiments and test the controllers on memory-intensive tabletop tasks, where they achieve 98.36% success across 90 MIKASA-Robo-VLA tasks and 99.63% on RoboMME Original. Project website: this https URL 

---
# MASTER: Medical Annotation Skills Transferred from Expert Recordings 

**Authors**: Xinliu Zhong, Jialu Liu, Ruiying Liu, Yue Yu, Yifei Wang, Nikolay Y. Yordanov, Adam E. Goldman-Yassen, Chuan Huang, Yun Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.02289)  

**Abstract**: Existing medical segmentation agents primarily orchestrate pretrained interactive segmentation models, but fail to capture experts' procedural annotation knowledge and transfer it to unseen subjects and segmentation tasks. To address these limitations, we present MASTER, an agentic framework that learns executable segmentation skills from expert recordings and transfers them to unseen segmentation tasks. By extracting reusable software-operation skills and target-specific annotation knowledge from demonstrations, MASTER enables an execution agent to autonomously annotate, inspect, and refine 3D segmentations in annotation software. Given a single demonstration and its reference annotation of an unseen target, MASTER adapts its learned skills through demonstration-guided reflection and execution feedback, without task-specific model retraining. Experiments across seven anatomical and pathological segmentation tasks spanning multiple MRI sequences and CT demonstrate its effectiveness and generalizability. MASTER achieves a mean Dice of 0.799, 0.143 higher than the strongest promptable segmentation model and 0.286 higher than the strongest skill-building method. Its skills also transfer between frontier AI models. These results highlight the potential of transferring expert annotation procedures, toward adaptable medical image segmentation. 

---
# AI Judges in Courts of the Future and the Right to a Fair Trial in the ECHR 

**Authors**: Vytautas Mizaras, Paulius Jurcys, Mark Fenwick, Brian D. Earp, Souichirou Kozuka, Sebastian Porsdam Mann, Yogesh K. Dwivedi  

**Link**: [PDF](https://arxiv.org/pdf/2612.02268)  

**Abstract**: This chapter examines concerns that AI might replace human judges, potentially compromising the right to a fair trial and other fundamental rule of law values. Rather than dismissing these concerns, we present a balanced analysis of the opportunities and challenges posed by AI-enhanced judicial decision-making. We explore this issue through the lens of Article 6 ECHR, examining potential applications including case management, evidence collection, and legal interpretation. We emphasise the critical need for transparency and robust safeguards to protect due process rights. Equally significant are questions surrounding perceptions of justice and the maintenance of public trust and legitimacy in judicial proceedings. Even sophisticated AI systems require continuous oversight and human interpretive expertise to ensure that litigants and the broader public perceive the technology and judicial role as efficient, fair, and reliable. The chapter concludes by developing a typology of AI in judiciary - from judicial clerks to bureaucratic judges to R. Dworkin's idealised "Judge Hercules" - examining how AI can enhance traditional judicial capabilities and improve overall judicial performance. 

---
# What and Where: Side-Decoupled Language-Image Pre-Training 

**Authors**: Jinghua Hou, Zhe Liu, Yuxiang Lu, Zhenya Yang, Hengshuang Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.02243)  

**Abstract**: Multimodal large language models (MLLMs) predominantly rely on CLIP-style vision encoders trained with image-text contrastive learning, leading to a limitation when MLLMs are deployed in the physical world. Recent works attempt to enhance the spatial capability of CLIP-style vision encoders. However, by incorporating both semantic and spatial information into the same patch tokens, these methods ultimately end up sacrificing one capability in exchange for the other. Taking inspiration from biological vision, where semantic ("what") and spatial ("where") information are processed by separate cortical pathways, we model the two information as decoupled token sets within a single encoder. We present Side-Decoupled Language-Image Pre-Training (SdLIP), a vision foundation model that decouples visual representation into a full set of patch tokens and a small set of learnable composer tokens. The composer tokens interact with the patch tokens and are aligned to language through captioning supervision on image-text pairs, while the patch tokens are preserved through spatial alignment with the pre-trained SSL backbone. SdLIP surpasses the spatial capability of DINOv3 backbone on depth estimation and semantic segmentation, matches SigLIP2 on general VQA, and achieves the best overall spatial intelligence while substantially improving robotic intelligence. These results suggest that decoupling the "what" and the "where" into complementary token sets inside one encoder is a practical method toward stronger visual representation for physical intelligence. 

---
# Tabular Selective Attention 

**Authors**: Rohith Saai Pemmasani Prabakaran, Daniel De Dios Allegue, Nour Shaheen, David Holzmüller, Madelon Hulsebos  

**Link**: [PDF](https://arxiv.org/pdf/2612.02222)  

**Abstract**: Tabular foundation models (TFMs) predict each test row by attending over a context of labelled training rows, so a prediction is only as good as the set of rows attention averages over. While these models perform well in low-data regimes, current state-of-the-art models employ context curation to generalize over larger datasets. Existing curation methods either sharpen attention with a temperature or shrink the context with nearest-neighbour retrieval. We prove that temperature scaling faces an inherent trade-off: a single scalar must balance suppressing the uninformative tail against preserving the attention mass over the entire informative set. Retrieval avoids this trade-off by explicitly selecting which samples enter the context in the first place. Yet in doing so, it uses row similarity as a proxy for the attention that the model would assign to each row. We address the limitations of both curation types with a new model-agnostic mechanism: Tabular Selective Attention (TSA). TSA learns a non-negative score for each test/training-row pair that reshapes the attention distribution into one that favours all informative samples rather than just a subset. Across different architectures, such as TabICLv2 and TabDPT, TSA outperforms existing curation methods on the TabArena benchmark. Leveraging these TSA scores to prune uninformative rows from context, we can speed up its inference while largely preserving accuracy. Code can be found at this https URL. 

---
# Ultra-weak separable physics-informed neural networks 

**Authors**: Bruno Jacob, Carlos Antonio Ribeiro Duarte  

**Link**: [PDF](https://arxiv.org/pdf/2612.02184)  

**Abstract**: Separable physics-informed neural networks (SPINNs) represent a PDE solution as a low-rank sum of products of one-dimensional networks. Standard SPINNs minimize pointwise residuals, differentiating each network to the full order of the equation. Here we introduce an ultra-weak formulation for $d$-dimensional SPINNs. We test the equation against tensor products of fixed one-dimensional Fourier, sine, and Legendre-Galerkin functions matched to the boundary conditions. Integration by parts moves every spatial derivative of order two or higher onto the test functions, and each modal residual is weighted to approximate a dual norm. At most first-order spatial derivatives of the network are needed, and linear terms reduce to one-dimensional quadratures without forming $N^d$ grids in memory. We compare the ultra-weak and strong formulations on eight problems with matched networks, parameter counts, optimizers, schedules, and iterations. On 3D+1 Cahn-Hilliard, 2D lid-driven cavity flow ($\mathrm{Re} = 1000$), forced Kolmogorov flow ($\mathrm{Re} = 10^4$), and viscous Burgers, the ultra-weak formulation lowers relative $L^2$ error by factors of $3.4$ to $35.4$. On Rayleigh-Bénard convection at $\mathrm{Ra} = 10^4$ and $10^5$, it reaches velocity errors below $0.4\%$, whereas balanced strong baselines collapse to a near-conducting state. On Kuramoto-Sivashinsky, advection-diffusion, and Korteweg-de Vries, both formulations yield comparable errors under SOAP, while the ultra-weak formulation lowers error by factors of $4.0$ on Kuramoto-Sivashinsky and $4.8$ on Korteweg-de Vries under Adam. Comparisons with dense Fourier-feature PirateNets confirm that the ultra-weak loss drives the main accuracy gain while separable networks reach lower error without dense $N^d$ evaluations in three dimensions. 

---
# PRIME: A Modular Approach for Private Synthetic Data 

**Authors**: Miguel Fuentes, Brett Mullins, Cecilia Ferrando, Cameron Musco, Daniel Sheldon  

**Link**: [PDF](https://arxiv.org/pdf/2612.02183)  

**Abstract**: Generating differentially private (DP) synthetic tabular data remains a challenge, particularly when leveraging state-of-the-art query-answering mechanisms like ResidualPlanner or AIM+GReM. These mechanisms offer high utility through dense measurement collections $\mathcal{M}$; however, they are incompatible with existing synthesis tools. Specifically, graphical-model-based synthesis via PrivatePGM becomes intractable as the collection of private measurements becomes dense.
We introduce PRIME (Private Re-weighting of Initial Model Estimates), a scalable framework that decouples the synthesis process from the complexity of the measurement set by restricting the support to a subset of the overall domain. PRIME transforms the synthesis problem into a convex re-weighting task over a support set of size $K$. This formulation achieves an $\mathcal{O}(K \cdot |\mathcal{M}|)$ per-iteration complexity, providing a drop-in solution for synthesis from any collection of privatized measurements. We show that, when provided the same measurements, PRIME achieves error comparable to PrivatePGM while handling dense measurement sets where PrivatePGM fails. We prove that PRIME's expected loss approaches PrivatePGM's optimum at rate $\mathcal{O}(e^{D_2}/K)$, where $D_2$ measures the mismatch between the support generator and the target distribution. This theoretical relationship is demonstrated in an ablation study. Further empirical evaluation demonstrates that PRIME enables high-fidelity synthesis from query-answering mechanisms that were previously unusable for data generation. 

---
# Logic Gate Graph Neural Networks with Exact Count-Preserving Rules 

**Authors**: Dehn Xu, Tim Katzke, Emmanuel Müller  

**Link**: [PDF](https://arxiv.org/pdf/2612.02147)  

**Abstract**: Many Graph Neural Network (GNN) explainers select influential subgraphs for local predictions, but do not show which patterns the GNN uses across a class. Logic-based explanations address this with logical rules over combinations of subgraph patterns (motifs). However, these rules act as surrogates to the trained GNN and can disagree with the model. Self-explainable logic GNNs, such as LogiX-GIN, train continuous units and binarize them afterward, so their rules likewise describe a network that can predict differently from the trained continuous network. We propose a Logic Gate Graph Neural Network (LGGNN) that uses discrete logic gates during training and inference. The trained network can be translated into exact circuit rules, with node-threshold bits expressible in graded modal logic for binary node features. Across seven graph classification datasets, LGGNN beats the compared self-explainable GNNs on average, achieving a mean test accuracy of 87.16%, above GIN's 86.74%. To summarize the circuit rules, we also fit shorter motif rules by tracing class votes to subgraphs. These motif rules agree with the model's predictions on 71.24%-100.00% of test graphs and achieve higher overall mean fidelity than the baselines. 

---
# SCORE: Turning Quantization Perturbations into Multimodal Alignment Gains through Dynamic Routing 

**Authors**: Guoqiang Yang, Yuedong Tan  

**Link**: [PDF](https://arxiv.org/pdf/2612.02106)  

**Abstract**: Multimodal alignment connects vision and language through shared semantic representations, providing a foundation for multimodal retrieval and understanding. Quantization offers an effective approach to deploying multimodal models under different storage and computational constraints. However, existing quantization methods often overlook the accumulation of quantization errors across successive network blocks, which can distort semantic flow trajectories and disrupt cross-modal alignment. Moreover, the semantic flows at the outputs of different blocks vary substantially in their sensitivity to quantization precision, making it difficult for static quantization strategies to exploit this input dependence. To address these challenges, we propose SCORE, a semantic-flow-correction-driven dynamic mixed-precision routing framework that integrates adaptive precision allocation, flow-matching-based blockwise semantic correction, and alignment-risk optimization under precision constraints. Specifically, SCORE dynamically selects blockwise computation paths with different bitwidths for individual queries and introduces bitwidth-conditioned flow matching to correct quantized representations at each block, thereby mitigating the accumulation and propagation of quantization errors through subsequent blocks. Through dynamic routing, SCORE transforms quantization perturbations that would otherwise impair semantic representations into input-adaptive computational flexibility, creating richer semantic trajectories under shared weights and unlocking the representational potential of low-precision models to enhance cross-modal semantic expressiveness. Experiments across diverse vision-language models show that SCORE consistently preserves cross-modal semantic alignment under precision budgets ranging from 2 to 7 bits. 

---
# Not All Evidence Is Equal: Source-Sensitive Calibration in Large Language Models 

**Authors**: Sercan Karakaş, Yusuf Şimşek  

**Link**: [PDF](https://arxiv.org/pdf/2612.02065)  

**Abstract**: Large language models are increasingly used in settings where information must be evaluated not only for content, but also for reliability. This paper introduces a human-grounded evaluation of source-sensitive calibration in Turkish and English.\footnote{All data and code are available at: this https URL} Across hearer-side uptake tasks, we manipulate source reliability while holding propositional content constant, and test whether humans and LLMs adjust action-readiness judgments according to source trustworthiness. Turkish human participants show robust source sensitivity: they are substantially more willing to act on information attributed to high-trust sources than to low-trust sources, while Turkish evidential morphology itself does not independently affect uptake once the source is overtly specified. LLMs show weaker calibration. In Turkish, models partially register explicit source reliability, but the effect is much smaller than in humans and there is no reliable effect of the \textit{-DI}/\textit{-mIş} contrast. In English, models show small effects of both source reliability and the lexical marker \emph{apparently}, but no robust interaction between them. These results suggest that current LLMs encode source cues only partially and often fail to convert them into human-like judgments about when information is reliable enough to guide action. 

---
# Generative Curation Yields Bigger and Better Data for Pretraining LLMs 

**Authors**: Michael J. Ryan, William Held, Suhas Kotha, Yejin Choi, Diyi Yang, Percy Liang  

**Link**: [PDF](https://arxiv.org/pdf/2612.02061)  

**Abstract**: Modern large language models (LLMs) are pretrained largely on data curated from the internet. Because of the web's vast scale, pretraining relies on inexpensive curation: heuristic rules and classifiers to extract text from HTML and filter documents. We introduce Generative Curation with LLMs (GC-LLM), which replaces both stages with an LLM and a natural language specification of useful training data. The LLM follows the spec to transform raw HTML into training text or discard unsuitable documents. On a fixed pool of Common Crawl data, GC-LLM yields 13.5 times as many training tokens as DCLM and 1.3 times as many as Nemotron-CC. Across models with 157M, 1B, and 2.9B parameters and two LM evaluation suites, models pretrained on these tokens achieve lower bits per byte (bpb) than both baselines by up to 12.9%. To make this approach practical at web scale, we distill GC-LLM into a fast cascade comprising FastText, a 26M-param transformer, and a 68M-param BERT model, which we call Generative Curation with Cascade (GC-Cascade). GC-Cascade agrees with the LLM curator on 94.6% of filtering decisions and further reduces best observed bpb by 5.3-9.1% on 1B and 2.9B models. We use this cascade to construct Atlantic-CC, a 17.1T-token dataset, and release code and models to reproduce our data. 

---
# Refresh or Reweight? Two Kinds of Training-Inference Mismatch in LLM Reinforcement Learning 

**Authors**: Runguo Li, Dezhen Lu, Lingxiang Gao  

**Link**: [PDF](https://arxiv.org/pdf/2612.02058)  

**Abstract**: Reinforcement learning for large language models draws its rollouts from an inference engine that runs older weights at lower precision than the trainer, so every update is off-policy. Existing corrections each repair one failure and expose another: truncated importance sampling slows learning under quantized rollouts, score centering over-sharpens the policy late in training, and trust regions on the lag need a second forward pass. We show that these failures are the uncontrolled terms of a single bias decomposition, and that the mismatch behind them has two kinds that call for different tools: a lag, which a weight refresh removes, and an engine discrepancy, which survives every refresh. We prove that every estimator with bounded importance weights has a bias floor set by the leak, the trainer's probability mass above the weight cap, and that the leak at a refresh and its growth afterwards separate the two kinds online, from the top-K log-probabilities the engine already returns. The resulting method, GRACE, centers every update, refreshes the sampler when the lag part of the leak exceeds a budget, and switches on truncation when the engine discrepancy grows. Across nine settings that span stale, quantized and asynchronous FP8 and NVFP4 rollouts with Qwen3 models up to 8B parameters, GRACE is the only correction that attains the highest accuracy in every one. It matches on-policy training with 7-9 times fewer refreshes under a stale sampler, improves on centered truncated importance sampling by up to 4.4 points under NVFP4 rollouts, and matches the lag-ratio trust region at 11% lower cost per step. 

---
# Point2RBox++: Revisiting Point-Supervised Oriented Object Detection 

**Authors**: Xue Yang, Teng Zhang, Ziqian Fan, Mingxin Liu, Peiyuan Zhang, Fengxiang Wang, Yue Zhou, Yi Yu, Zhihang Zhong, Zhirui Wang, Tao Fang, Yansheng Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.02039)  

**Abstract**: Driven by the growing need for oriented object detection (OOD), learning from point annotations under a weakly-supervised framework has emerged as a promising alternative to costly and laborious manual labeling. However, due to the absence of angle and scale information inherent to point supervision, existing methods still underperform relative to fully supervised detectors by a substantial margin, which impedes their deployment in real-world applications. Through a thorough and systematic rethinking of point supervision, this paper addresses these challenges from multiple complementary perspectives. From a network architecture perspective, it resolves the label assignment issue arising from the incompatibility between point supervision and FPN layers. From a self-supervision standpoint, it learns angle and scale information without explicit supervisory signals. From a pseudo-labeling viewpoint, it establishes a comprehensive pipeline spanning construction, selection, and utilization, thereby formulating robust supervision tasks. Building upon these components, we present a series of point-supervised oriented object detection frameworks, namely Point2RBox-v2, Point2RBox-v3, and Point2RBox++, each of which progressively enhances the previous one. Collectively, these frameworks are both effective and robust, significantly narrowing the performance gap with fully supervised methods across diverse benchmark datasets. 

---
# SealKV: Accurate Low-Bit KV Compression for Faster LLM Inference 

**Authors**: Lijie Yang, Tri Dao, Ravi Netravali, Rajarshi Saha, Muhammed Fatih Balın  

**Link**: [PDF](https://arxiv.org/pdf/2612.02036)  

**Abstract**: Long-context reasoning and agentic workloads have made the key-value (KV) cache the dominant cost of LLM serving: it is re-read at every decoding step and grows with every generated token, bounding both decoding speed and concurrency. Compressing it pays off only if it combines high quality, low memory use, and fast serving, yet existing quantization methods sacrifice at least one: they require offline calibration, lose accuracy at low bit widths, or save memory without a measured speedup. We introduce SealKV, the first KV-cache compression method that achieves all three, by bringing trellis-coded quantization to a cache that grows continuously. Our key insight is that quantization can take place in sealed blocks, each coded only once all its tokens have arrived; sealing decouples trellis encoding from the newest token and exposes a subtractable per-channel offset, shared by neighboring tokens, that rotation alone cannot remove; subtracting it also lifts three existing quantizers by up to 32 points on GPT-OSS-120B retrieval. We also observe that a shorter trellis is affordable online at little loss: the code's quality depends far less on its window size than its encoding cost does. Co-designed fused dequantization-attention kernels read the codes directly and reconstruct values in registers without writing them back to memory. Without calibration, SealKV is effectively lossless at three bits and above and state-of-the-art at two, where it shrinks KV cache memory by 6.6x while losing as little as 0.37 points on Qwen3-14B and outscoring all evaluated baselines. Integrated end to end into vLLM, SealKV raises peak decode throughput at 64K context to 2.81x that of BF16 at 4 bits and 3.44x at 2 bits, ahead of all evaluated baselines. 

---
# AI Coding Agents and Web Accessibility: Keyboard and Screen-Reader Access to Public-Benefit Forms 

**Authors**: Shirshak Jung Thapa  

**Link**: [PDF](https://arxiv.org/pdf/2612.02028)  

**Abstract**: A web form can pass an accessibility scan and still be impossible to finish by keyboard. We asked whether code changes by AI coding agents break keyboard completion of public-benefit application forms, and whether the projects' own checks and an accessibility scanner would notice. On three open-source applications, a scripted keyboard driver completed form tasks before and after each change, with a pointer driver as control. None of 41 merged agent pull requests that touch form code broke keyboard completion (0 of 41; 95% interval 0 to 9%), and none of 91 that touch interface or form code did (0 to 4%). One pull request introduced radio buttons with a non-standard keyboard pattern. None of 48 changes commissioned from two AI models broke completion (0 to 7%). We planted barriers by hand in one application; scripted runs confirmed ten keyboard barriers and four losses of information exposed to assistive technology. The project's linter, security scan and unit and controller tests reported none of the 14, and the scanner reported a new problem for one, a removed label, and for none of the keyboard barriers. Recorded NVDA speech was unchanged for eight of nine sampled pull requests and lacked something at the planted step for ten of the 14. Checked by hand, all ten keyboard barriers stopped the plain keyboard, while NVDA's browse mode got past all six tried. In these applications the AI changes kept keyboard access, but breaks like those we planted passed every project check we ran. 

---
# Personalized Query Suggestion via Reinforcement Learning with a Production Search Engine in the Loop 

**Authors**: Nayoung Choi, Xiaokai Wei, Shengjian Chen, Vincent Su, Jinho D. Choi  

**Link**: [PDF](https://arxiv.org/pdf/2612.02013)  

**Abstract**: Personalized query suggestion guides users toward what to search for by recommending queries tailored to their interests. Most prior work optimizes how appealing a suggested query is, but in production the query should also return search results the user finds valuable. On a large-scale gaming platform with a continually growing catalog, we train a small LLM to generate query suggestions from a user's recent play history via reinforcement learning, with the production search engine as the environment. Each query is rewarded by how well its search results cover the user's future game interests, and the query set is further rewarded for covering them jointly. On unseen users and later time periods, the trained model improves Hit@10 and Recall@10 by 9.5% and 11.3% over the initial model, and training with both rewards improves set-level recall@10 by 9.5%. This shows that a production search engine can serve directly as a training environment for personalized query suggestion, steering suggestions toward better search results. 

---
# RoboEscape: Generating Verifiable Escape Rooms for Long-Horizon Robot-Use Agents 

**Authors**: Kaining Ying, Lihong Lin, Haonan Han, Zhiquan Wu, Junyan He, Chen Xin, Guanglu Wan, Jie Hu, Henghui Ding  

**Link**: [PDF](https://arxiv.org/pdf/2612.02012)  

**Abstract**: Evaluating robot-use agents on long-horizon tasks requires diverse physical environments with verifiable solutions and outcomes. We introduce RoboEscape, a framework for generating verifiable escape rooms for robot-use agents. To escape, an agent must explore rooms, discover and combine clues, operate physical mechanisms, and avoid irreversible mistakes. RoboEscape generates candidate levels by composing reusable mechanisms and validates them through symbolic planning and physical execution in Isaac Sim. The symbolic representation also enables automatic progress measurement and failure analysis. We evaluate 11 models over 560 scored attempts, with all models tested on 20 single-room levels and four on the full set of 100 levels across five difficulty tiers. The best observed escape rates are 60% on single-room levels and 18.8% on multi-room levels, revealing substantial challenges in long-horizon reasoning and physical interaction. 

---
# When Automation Acts: Accountability Gaps in AI-Enabled SIEM/SOAR 

**Authors**: Ugbede Ibrahim, Yan Lin Aung, Hong Qing Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.01969)  

**Abstract**: Artificial intelligence is increasingly embedded within Security Information and Event Management (SIEM) and Security Orchestration, Automation and Response (SOAR) systems deployed in security operations centres. Existing governance approaches frequently treat these technologies as a unified category of AI-enabled cyber defence, a framing that obscures substantive differences in decisional authority, operational consequence and accountability structure. This paper contends that AI-enabled SIEM and SOAR constitute distinct governance objects requiring separate analytical treatment: SIEM systems principally shape analyst attention through prioritisation and suppression, whereas SOAR systems may execute consequential operational interventions autonomously, including account disablement, host isolation and traffic blocking. Drawing on socio-technical systems theory and conceptual analysis grounded in UK financial services regulation, the paper develops the concept of the active-decisional accountability gap to explain how responsibility becomes fragmented across vendors, integrators, operators and deploying organisations when cybersecurity automation moves from passive classification to active intervention. A three-part accountability taxonomy is proposed, comprising the explainability ceiling, the configuration-to-authority gap and the intervention feasibility gap. The paper further contends that human factors considerations, including automation bias, trust calibration, interface design and operator deskilling, are structural preconditions of effective oversight rather than peripheral usability concerns. 

---
# Use What Helps, Ignore What Doesn't: Utility-Aware One-Step Diffusion for Reference-Based Super-Resolution 

**Authors**: Jiachen Jiang, Tianyu Ding, Jinxin Zhou, Huminhao Zhu, Zhao-Yang Wang, Junhua Liu, Zhihui Zhu, Luming Liang  

**Link**: [PDF](https://arxiv.org/pdf/2612.01952)  

**Abstract**: Reference-based super-resolution (RefSR) restores a low-quality (LQ) image with an auxiliary reference image. In practice, references are often retrieved and vary in relevance, and some are unrelated distractors. Existing RefSR methods handle such references poorly: they gain little from relevant references, even from the ground truth itself, and irrelevant references degrade the diffusion-based ones. We call this failure reference collapse and quantify it with reference utility, the relative output quality change that the reference brings. A RefSR model should instead gain more from a more relevant reference and completely ignore an irrelevant one. Our utility-aware training takes one expectation-maximization step: it trains every target with the candidate reference that most lowers the model's denoising loss. The model thus selects its own training references and needs no labels of which candidates are relevant. The output of our one-step model URefSR improves as the reference becomes more relevant and is not degraded by irrelevant references. Across four RefSR benchmarks, it also outperforms state-of-the-art methods on most metrics. 

---
# Different Threats Leave Different Traces: Conformal Multi-Expert Detection of Adversarial Attacks on Detection Transformers 

**Authors**: Amirhossein Nazeri, Pierluigi Pisu  

**Link**: [PDF](https://arxiv.org/pdf/2612.01937)  

**Abstract**: Whole-image perturbations and adversarial patches can make detection transformers, such as DETR and its high-performance successor DINO, miss or fabricate objects. We find that the two threats leave traces in different parts of the detector. Whole-image perturbations displace the decoder queries, whereas patch-induced shifts are near-orthogonal or opposite to them, so classifiers trained on whole-image attacks detect withheld patches poorly, although a patch remains visible as local texture in the backbone features. We therefore propose a detector built from experts that each operate where the attack leaves its trace. Scoring every decoder query, including the no-object queries, against a clean class-conditional density detects whole-image attacks without any attack data. A gated-attention set classifier (GASC) over the same queries detects whole-image attack families withheld from training at 0.970-0.983. For patches, a texture-anomaly expert compares backbone features with clean features, and a re-encoding expert measures how the output changes under JPEG re-encoding, both fitted on clean images only. Finally, our conformal multi-expert detector (CMED) fuses the experts and the GASC in one test with a preset clean false-alarm rate. On KITTI and BDD100K, CMED detects withheld patch families and unseen patch instances at 0.818-0.966 and 0.951-0.994 AUROC, respectively, and keeps whole-image detection at 0.967-0.986. On paired test images it outperforms the patch defenses PAD, NutNet and Jedi in every setting, and the diffusion-based EPS-AD on every patch setting. EPS-AD scores higher only on BDD100K perturbations of one grey level, at the cost of oversensitivity to random noise of the same budget; with noise as a second negative class, CMED is better in all six one-grey-level settings. CMED also detects attacks on DINO (0.947-0.954) with no attack generated on it. 

---
# Closing the Stage Boundary: Inter-Stage Handoff Repair Reduces Over-Refusal in LLM Intention Analysis 

**Authors**: Xiaodong Li, Mingyuan Ma, Zheyu Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.01915)  

**Abstract**: Collaborative large language model (LLM) workflows use two-stage Intention Analysis (IA) defenses--screening safety intent under a non-answering rule before responding--yet exaggerated refusals stall legitimate tasks. Existing remedies target intent extraction or model alignment, overlooking an inter-stage handoff flaw: leaving the first-turn non-answering boundary unclosed while referencing the task indirectly induces over-refusal under fixed intentions. We propose a training-free inter-stage handoff repair pairing an explicit stage-transition declaration with verbatim query re-presentation under fixed intentions and safety restrictions. Across Qwen2.5-7B, Llama-3.1-8B, and Q8_0 Gemma-3-12B on FalseReject-Test, OR-Bench-Hard, and safe XSTest (2,756 prompts per model), our interface cuts paired over-refusal relative to original IA by 3.60-37.83 percentage points across all nine settings while adding zero A-to-D harmful assistance across decidable unsafe XSTest pairs (0/200 on Qwen and Gemma; 1/200 unchanged on Llama). Qwen ablations resolve 276 net refusals by adding stage transition to re-presented queries and 62 by adding query re-presentation after stage transition, confirming that handoff structure--not intent wording alone--governs IA over-refusal. Establishing stage-boundary closure as a key lever for safety-utility calibration, this plug-and-play repair upgrades API and quantized assistants without retraining or internal access. 

---
# Evaluating Code Slop in Long-Horizon Coding Agents 

**Authors**: Shubham Gandhi, Shyam Agarwal, Nachiket Kotalwar, Atharva Naik  

**Link**: [PDF](https://arxiv.org/pdf/2612.01914)  

**Abstract**: Coding-agent evaluations typically measure whether an agent solves a task and ignore the code it leaves for humans to review and maintain. We call unnecessary code volume, control-flow complexity, and maintainability debt beyond task requirements code slop, and operationalize it as trajectory-induced changes in three static-analysis metrics. Across a 2,268-run evaluation covering 42 SWE-EVO tasks, three coding models, three seeds, and six cleanup settings, we measure functional outcomes alongside code slop. Aggregate functional utility stays within a narrow band (70-76%), yet code-volume deltas range from -14.3 to -79.3 across policies, with substantial differences in complexity and debt. A single final cleanup pass barely reduces slop. Periodic in-trajectory cleanup reduces slop but is costly and requires a fixed cadence, whereas a monitor-triggered policy gives the largest reduction on all three slop metrics and costs about 25% less than the strongest periodic schedule. The reduction holds across most runs and does not depend on a few outliers. It is largest for weaker models; the strongest model already writes compact code and changes little. We therefore argue that coding agents should be evaluated by the maintainability of their work as well as by whether they complete tasks. 

---
# PickPack: Scaling Context Extension To Millions Of Tokens With Sparse Attention 

**Authors**: Kumar Krishna Agrawal, Vihaan Thaker, Keshaw Ranjan, Prithvi Dixit, Aditya Desai  

**Link**: [PDF](https://arxiv.org/pdf/2612.01902)  

**Abstract**: Due to a growing range of applications, long-context processing and long-form generation with AI are becoming increasingly common, particularly with the transition to agentic workloads. Agents are long-lived, continuously produce and consume streams of tokens, and base their subsequent responses on their entire interaction history; multi-agent systems can further amplify this token volume. Models capable of processing long contexts are therefore increasingly necessary, but training with larger context windows is expensive, so most models are trained with windows of 32K to 256K tokens. Application demands can extend to millions of tokens, which creates a need for training-free context extension. Training-free context extension presents two key challenges: (1) out-of-distribution context embeddings, where unseen context lengths can shift attention distributions away from those seen during training, and (2) computational complexity, since attention's quadratic cost makes processing millions of tokens expensive. We propose PickPack, which addresses both challenges with two composable operators in a single FlashAttention pass: Pack maps every query-key pair to a relative position inside the trained window, and Pick uses the pre-softmax logits to dynamically decide which key blocks to skip. At 50% sparsity, PickPack is more accurate than Pack alone on seven of eight Qwen3 model sizes and context lengths, and up to 1.2x faster. Against the recipes that released Qwen2.5, Qwen3.5, and Qwen3.8 models ship with, it is 1.0-11.0 points more accurate and up to 1.2x faster from 128K to one million tokens, and 11.6 points more accurate at four million tokens, 16x the trained window of Qwen3.5-9B. 

---
# TranscribePsy-250M: Pareto-Optimal Multilingual Speech Recognition for On-Device Use 

**Authors**: Tianchi Liu, Nicholas Moratelli, Mohammadreza Zolfaghari, Khurram Azeem Hashmi, Rishabh Jain, Louis Lu, Chang Dae Park, Pengfei Wei, Amril Nazir  

**Link**: [PDF](https://arxiv.org/pdf/2612.01891)  

**Abstract**: In this technical report, we introduce TranscribePsy-250M, a family of compact multilingual speech recognition models for on-device use. TranscribePsy-250M-EU covers 25 European languages and uses CAFE, a feature distillation method with language-routed adapters. TranscribePsy-250M-EU-sub covers the eight languages of Multilingual LibriSpeech (MLS). We also release two on-device builds of each model: an 8-bit (Q8_0) GGUF model and a 6-bit palettized Core ML model for the Apple Neural Engine (ANE). All models are initialized by structured pruning of Parakeet-TDT-0.6B-v3 and trained by knowledge distillation on 564k hours of speech. TranscribePsy-250M-EU reaches a word error rate (WER) of 8.02 on the 16 English and multilingual test sets of the Open ASR Leaderboard, 6.58 on the MLS test sets of eight languages and 21.56 on the Common Voice v25 test sets of 24 languages, ahead of every model of similar size that we evaluate. TranscribePsy-250M-EU-sub lowers the first two to 7.50 and 5.87, and sets the new Pareto frontier of multilingual WER and model size on the official Open ASR Leaderboard. On six phones, the GGUF builds of both models run at a real-time factor of 0.026 to 0.075 and have lower latency and memory than all six other systems we compare. On the ANE, the Core ML build of TranscribePsy-250M-EU runs up to 403 times faster than real time. Compared with a state-of-the-art Core ML model, TranscribePsy-250M-EU-sub-coreml is better on every inference metric we measure. All models are released under the Apache 2.0 license. 

---
# HouseBench: Would You Live in a Generated Floor Plan? 

**Authors**: Yuxin Yang, Sizhong Qin, Wenjun Zhuang, Qing Cai, Wenjie Liao, Xinzheng Lu  

**Link**: [PDF](https://arxiv.org/pdf/2612.01873)  

**Abstract**: Floor-plan generators have progressed from GANs to diffusion and language models, yet whether the generated plans are genuinely rational and usable remains unsettled. Two limitations hinder this: conventional metrics rely on ground-truth (GT) similarity and miss fatal rationality defects such as unreachable rooms, while inconsistent inputs and test sets preclude fair comparison. We therefore introduce HouseBench, a benchmark for generative residential floor plans. Its dataset extracts 300 dwellings unit by unit from award-winning projects not publicly available online and unifies their vector annotations into task books with hidden reference plans to prevent contamination. Its evaluation system combines deterministic geometric-topological metrics with defect-level review by a multimodal large language model (MLLM) to score plans across five dimensions: requirement satisfaction, room rationality, functional organization, circulation, and daylight and ventilation. Pairwise human experiments show 87.2% majority agreement, far exceeding GT similarity (67.7%). Aligning leaderboards with mainstream input conditions, we benchmark 32 models. On out-of-distribution tasks, the 26 specialized generators show no clear rationality trend over time, with only 16% connecting the entrance to every room. On high-complexity tasks, their mean score drops from 3.28 to 2.57, whereas general-purpose models are barely affected. Thus, the bottleneck lies not in changing generative architectures, but in shifting from layout-distribution fitting to rationality-oriented spatial-topological reasoning. 

---
# DEBISS-eval: Expert-Annotated Assessment of Brazilian Portuguese Debate Data for LLM Evaluation 

**Authors**: Klaywert Souza, Cláudio Campelo  

**Link**: [PDF](https://arxiv.org/pdf/2612.01856)  

**Abstract**: This study addresses the automated assessment of debater performance in Brazilian Portuguese semi-structured academic debates. We introduce DEBISS-eval, an expert-annotated benchmark built upon the DEBISS corpus of 16 classroom debates, addressing the scarcity of evaluation resources for spoken debate data and for languages other than English. Five independent expert judges with backgrounds in Linguistics evaluated each debater across nine criteria, including argumentation, coherence, persuasion, engagement, and adaptability, achieving moderate to good inter-annotator agreement (ICC(2,k) = 0.806, ICC(3,k) = 0.915). Using this benchmark, we evaluate three commercial LLMs (GPT-4o, Gemini 2.5 Flash, and Claude Opus 4) across four instruction configurations ranging from unconstrained to rubric-based, with each condition repeated three times (576 API calls). The best configurations achieve Winners Accuracy of 0.69 and rank correlations up to $\rho = 0.74$ against expert consensus rankings, with LLM assessments aligning more closely with participant self-evaluations than with expert judgments. Instruction design showed a more pronounced effect on assessment quality than model selection, with the contrast between event-based and rubric-based approaches yielding the only statistically significant differences. Intra-run consistency analysis further revealed that commercial LLM APIs do not produce fully deterministic outputs even at zero temperature (mean intra-run $\tau = 0.83$). These findings underscore the potential of LLMs as auxiliary tools for debate assessment while highlighting the importance of instruction design and the need for evaluation resources beyond English. 

---
# ReleaseSynth: Scaling Data from Software Evolution for Long-Horizon Coding Agents 

**Authors**: Man Ho Lam, Chaozheng Wang, Zongjie Li, Ting Peng, Yulun Wu, Hange Liu, Jen-tse Huang, Terry Yue Zhuo, Michael R. Lyu  

**Link**: [PDF](https://arxiv.org/pdf/2612.01824)  

**Abstract**: As coding-agent evaluation expands from issue resolution to long-horizon software development, existing training tasks mostly focus on single pull requests or small units of code. Software releases capture development at a coarser grain and highlight core features, but a whole version transition is too large to serve as a training task. We introduce ReleaseSynth, a pipeline that decomposes version transitions into individual changes, extracts the feature seeds, and synthesizes them into executable training tasks. From 8,604 transitions in 6,062 repositories, we use ReleaseSynth to construct 45,262 tasks whose reference solutions have a median of 400 changed lines across 7 files. Using DeepSeek-V4.1-Flash-1017 with Claude Code as a teacher, we successfully roll out 19,461 of these tasks. Fine-tuning Qwen3.6-27B, Qwen3.6-35B-A3B, and Qwen3.8-27B on them improves all three on DeepSWE v1.1, with Qwen3.6-27B rising from 13.3% to 33.3% (+20.0 pp). Training on feature implementation also improves Qwen3.6-27B on SWE-Bench Pro v2 (+12.1 pp), Terminal-Bench 2.1 (+12.6 pp), and NL2Repo-Bench (+10.5 pp), surpassing base Qwen3.8-27B. Code is available at this https URL 

---
# Dual-Band Attention: Efficient LLM Inference With Lightweight Block Sparsity Estimation 

**Authors**: Zheng Liu, Kaixin Huang, Jiaxi Li, Meng Hao, Weizhe Zhang, Hui He  

**Link**: [PDF](https://arxiv.org/pdf/2612.01823)  

**Abstract**: As large language models (LLMs) scale to longer context windows, the quadratic complexity of self-attention creates a severe latency bottleneck during the inference prefill phase. Existing sparse attention methods often struggle to balance computational efficiency with inference accuracy. To address this, we propose Dual-Band Attention (DBA), a training-free, dynamic sparse attention mechanism. DBA employs a lightweight estimator utilizing dual-band sampling and tensor folding to efficiently identify high-importance attention blocks. Furthermore, it introduces a Compact Block Mask (CBM) that reduces block mask storage and guides a hardware-aligned block sparse kernel to skip computation and memory accesses for unselected blocks. Evaluations using Llama-3.1-8B-Instruct demonstrate that DBA achieves a 2.07x whole-model prefill speedup over FlashAttention 2 on an NVIDIA A100 GPU and a 1.82x speedup over FlashAttention 3 on an NVIDIA H20 GPU, both at a context length of 128K tokens. Compared with dense attention, DBA scores 0.5 points lower on RULER on average across six input lengths and 0.23 points higher on LongBench. Additionally, in HunyuanVideo experiments, DBA achieves frame-level similarity scores comparable to those of XAttention, using dense attention outputs as the reference. Overall, DBA provides a practical solution for accelerating long-context LLM prefill. 

---
# Beyond Equivalence: Task-Level Verification Unlocks Architectural Optimizations by LLM Agents 

**Authors**: Felix Arnold, Ryan Amaudruz, Renzo Andri, Lukas Cavigelli  

**Link**: [PDF](https://arxiv.org/pdf/2612.01783)  

**Abstract**: Automated RTL optimization is conventionally verified by logical equivalence. The optimized design must reproduce the reference's cycle-by-cycle I/O behavior, which fixes the schedule and the memory access pattern. We relax the verification contract to the task level, where the only requirement is correctness of the output data for given input data, leaving the cycle schedule, memory access order, and internal architecture free. On six benchmarks ranging from matrix multiplication to a RISC-V ALU, an LLM optimization agent improves the baseline RTL design under both formulations. As objectives we use cycle-aware cost metrics on a fixed workload: the area-runtime product and its energy-weighted extension. Equivalence-constrained optimization reduces the area-runtime product by up to 62%, while task-level freedom reaches up to 82%. However, the winning design may consume more energy than the baseline. On matrix multiplication, where this occurs, we show that energy-directed optimization yields leaner designs that use 28% less energy than the baseline at competitive area-runtime product. A further analysis on the matrix multiplication benchmark weights the cost by data-movement count and shows that an exponent on the movement term acts as a dial over the accelerator design space, steering the optimal architecture from a single multiplier through operand-reuse tiles to a fully buffered parallel array. 

---
# ScaleTrojan: Uncovering Backdoor Vulnerability in Visual Autoregressive Text-to-Image Generation 

**Authors**: Bin Cui, Qianqian Xu, Shilong Bao, Feiran Li, Boyu Han, Qingming Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.01780)  

**Abstract**: Visual autoregressive (VAR) models have recently emerged as a competitive alternative to diffusion models for text-to-image generation, yet their security properties remain largely unexplored. In this work, we systematically investigate backdoor vulnerability in VAR-based text-to-image generation. We first develop ScaleTrojan, a backdoor attack framework that combines multi-scale target learning with clean prediction regularization against the frozen pretrained model. Our ablations reveal two key findings: full-scale supervision provides substantially stronger target control than partial-scale supervision, while removing clean prediction regularization retains high attack success but severely degrades clean generation. We then examine backdoor injection subspaces and find that broader parameter adaptation does not consistently improve the attack-utility trade-off, with cross-attention providing an effective injection interface. As an initial exploration of backdoor detection, we propose a method based on the consistency of predictions across visual scales under textual perturbations. Experiments on different VAR backbones demonstrate that ScaleTrojan achieves nearly 100% attack success rate (ASR) while largely preserving clean generation quality, and that it extends beyond fixed-image targets to other backdoor objectives such as style and patch backdoors. 

---
# Sublanguage Alignment: A Linguistically-Grounded Evluation Method for Domain-Specific Text Generation 

**Authors**: Justin Hofenbitzer, Jacqueline Lammert, Bernhard Haller, Martin Boeker, Diego Frassinelli  

**Link**: [PDF](https://arxiv.org/pdf/2612.01747)  

**Abstract**: Domain-specific generation requires models to reproduce not only content but also the linguistic structure of specialized discourse; an ability overlooked by existing evaluation approaches. To address this gap, we develop sublanguage alignment: A linguistic evaluation method for quantifying the extent to which generated text preserves a target domain's linguistic divergence from a shared, out-of-domain human reference corpus. We measure alignment through univariate feature divergence, testing the reproduction of domain-distinguishing linguistic features, and multivariate discriminability as an exploratory analysis, testing the preservation of overall domain separation. Across regulatory biomedical documents from the European Medicines Agency in nine European languages, authentic texts exhibit a robust, partly cross-lingually stable sublanguage signal. Applying our framework to 37 LLMs under two generation settings reveals systematic departures from this signal, highlighting the relevance of such an evaluation dimension, and raising concerns about the appropriateness of synthetic data generation, especially in high-stakes domains. 

---
# Agentic AI for Long-Horizon Robotic Tasks: A Qualitative Comparison of Design Approaches 

**Authors**: Michal Johnson, Charith Munasinghe, Lei Fu, Jorge Peña Queralta, Thomas Michael Bohnert, Giovanni Toffetti  

**Link**: [PDF](https://arxiv.org/pdf/2612.01746)  

**Abstract**: Large language models (LLMs) have given rise to digital agents that plan, call tools and reflect on their own outputs. A growing number of robot frameworks transfer this pattern to long-horizon physical tasks, using a foundation model that repeatedly decides which skill, tool or subgoal to execute next while lower-level policies or traditional controllers produce the motion. This paper analyses twenty-one such agentic robot frameworks and classifies them along five design dimensions: planning structure, feedback loop, grounding, memory persistence and agent topology. Because the frameworks differ in benchmarks, robots and metrics, we report what each paper's own experiments and ablations show and look for patterns across them. Our main observation is that eight papers compare their framework against a vision-language-action (VLA) model on the same tasks, and most of them report higher success, although the evidence does not show which design choices matter. Two further patterns limit what such results can tell us: eleven frameworks rely on a foundation model to judge whether a step succeeded, but only one reports how accurate this judgement is, and no two frameworks share a benchmark. We conclude that the field lacks a common protocol for evaluating agentic robot systems, because existing benchmarks rank models or policies rather than architectures. We outline one in which compared designs share the executor, the skill library and the foundation model, vary one design dimension at a time, and report the accuracy of their success check and the cost of the loop alongside task success. 

---
# Artificial Personality for robots and agents: Behaviora 

**Authors**: Gote Nyman  

**Link**: [PDF](https://arxiv.org/pdf/2612.01743)  

**Abstract**: Humanoid robots and agents have distinct characteristics that show in their behaviors. As they enter our workplaces, homes, and everyday environments, understanding and managing their personalities and behavioral styles becomes important. Implementing personality in artificial systems requires a systematic framework that connects such psychological characteristics with observable behavior. Here, we demonstrate Behaviora, an architecture for implementing artificial personality based on established psychological theories or other specifications of behavioral style. A central principle is that personality does not directly determine behavior but influences it through Mediating Variables (MVs) defined by the task context and situation. We have implemented it in a simulated artistic task, where an agent with configurable personality characteristics and situational set of MV variables, paints a Cubist portrait. The demonstration illustrates how different personality settings influence the selection and sequence of painting details and how those settings are reflected in the agent's generated inner speech. 

---
# Query-Oriented and Reasoning-Aware Perception for Versatile Speech Understanding 

**Authors**: Weidong Chen, Yayue Deng, Rongjie Huang, Jiankun Zhao, Yuanyuan Wang, Helen M. Meng, Xixin Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.01740)  

**Abstract**: Existing speech understanding systems rely on either implicit speech perception or query-agnostic speech perception, lacking the consideration of the relationship between perception and reasoning. What to perceive depends on the reasoning, while reasoning builds upon perceived information. To address this issue, we propose Query-oriented and Reasoning-aware Perception Optimization (QRPO), a reinforcement learning algorithm that trains a Perceiver to first determine what should be perceived for answering the query and then generate a reasoning-aware description for the perceived information. A Reasoner, which can be instantiated with arbitrary off-the-shelf large language model, performs downstream reasoning based on the description to generate the final response. The correctness of the response is further used as a reward signal to encourage the Perceiver to learn how to describe speech in a way that better supports downstream reasoning. We name the resulting PErceiver-REasoner framework PERE. Experimental results on the MMAU, MMSU, MMAR, and AIR-Bench benchmarks demonstrate that PERE achieves significant gains on speech understanding performance. Furthermore, PERE achieves state-of-the-art results under a more realistic open-ended setting where only the speech and query are provided without candidate answer options. 

---
# PhantomGate: A compute-matched test of when unlabeled video pays off in surgical instrument segmentation 

**Authors**: Niran Nataraj, Kenji Kawashima  

**Link**: [PDF](https://arxiv.org/pdf/2612.01739)  

**Abstract**: Instrument segmentation models, central to computer-assisted surgery, are trained on pixel-level masks drawn by experts. Self-training alleviates this burden by pseudo-labeling video with a teacher trained on these masks and training a student on the enlarged dataset. Such pipelines are typically judged against the teacher, a comparison that grants the student far more training. On the EndoVis-2018 clasper, longer training alone accounts for 71% of one student's advantage, which we call a phantom gain. We introduce the compute-matched control, a supervised model trained on the same masks for as long as teacher and student combined, and pair it with each student over ten seeds with a $\pm$0.02 tie margin in mask average precision (AP). With 150 expert masks, supervised training saturates, as doubling it changes AP by less than 0.01 on Robust-MIS and the clasper. A student given equal compute and 1,200 teacher-labeled frames gains 0.0444 AP on Robust-MIS and 0.0259 on the clasper over its control, and at least 0.0226 and 0.0235 over four stronger controls. A two-by-two design shows that longer training improves a student equivalent to its control more efficiently than new video. The Robust-MIS gains persist on new patients and an unseen surgery type in the official test release. Building on these findings, we introduce PhantomGate, a decision rule that tells a team whether to deploy, retry, keep the teacher or add seeds. With 50 expert masks, PhantomGate holds back a student that underperforms its control in every seed, which the teacher comparison misses. 

---
# YiGraph: Enabling Autonomous Graph Data Analysis with Algorithm-centric Agentic Workflow Construction 

**Authors**: Chaoyi Chen, Qiange Wang, Zihan Wang, Jingqi Gao, Hao Yuan, Xiaofei Gao, Zhenbo Fu, Peizheng Li, Ge Yu, Yanfeng Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.01727)  

**Abstract**: Due to the semantic complexity of graph data and the diversity of graph analysis algorithms, non-expert users struggle to effectively translate high-level business requests into executable graph analysis workflows. In particular, solving real problems typically requires a multi-stage workflow involving multiple graph algorithms and graph queries. This hinders the broader adoption of graph analytics algorithms. To bridge the gap between end users and graph analytics techniques, we present YiGraph, an agentic system for autonomous graph data analytics. YiGraph employs the LLM as intelligent coordination hub and deterministic graph analytics algorithms as its core computational engine. Through an algorithm-centric unified orchestration framework, it bridges high-level intent and low-level execution, enabling automatic construction of multi-stage workflows over diverse graph algorithms, dependency-aware intermediate data transforming, and robust multi-step execution with effective failure recovery model. Experiments on both publicly available benchmarks and a complex problem benchmark derived from real-world business scenarios show that YiGraph achieves accuracy comparable to human experts, reduces end-to-end deployment and execution overhead by 75.62%-95.74%, and improves accuracy by 0.33%-86.00% over representative agentic baselines. 

---
# Laying Off Experts: Domain-Conditioned Pruning of Mixture-of-Experts Models 

**Authors**: Chinmayee Raman, Haolin Yang, Reza Rawassizadeh  

**Link**: [PDF](https://arxiv.org/pdf/2612.01722)  

**Abstract**: Whether the experts of sparse Mixture-of-Experts (MoE) language models specialize by domain is debated. We study OLMoE-1B-7B with disjoint biomedical, legal and general-text corpora, using two saliency scores, activation rate and REAP. We test layer-wise routing divergence against a resampled noise floor, prune experts by domain at ratios from 2% to 50%, and ablate routing-defined expert groups against matched controls. Biomedical and legal routing diverge from general text and from each other in every layer. Under uniform allocation, removing 25% of the experts by a domain's own ranking raises in-domain perplexity by only 7% to 15% over the unpruned model, whereas random pruning raises it by about 52%. Accuracy holds up less well. It shows no clear loss up to 12.5% to 16% removal in most cases, but at 25% it is 7 to 13 points below the unpruned model, so a small perplexity increase does not guarantee task accuracy. In both ablation designs, removing a domain's own expert group raises its perplexity 2 to 15 times more than removing matched controls. Physical pruning reduces memory nearly in proportion to the experts removed, without changing per-token compute. 

---
# PéPITE: Position-Preserving Image Token Exclusion for Efficient GUI Grounding 

**Authors**: Avshalom Manevich, Emrick Sinitambirivoutin  

**Link**: [PDF](https://arxiv.org/pdf/2612.01720)  

**Abstract**: GUI-grounding models, which map a natural-language instruction and a screenshot to a click position, are core to computer-use agents, and image tokens account for most of their serving cost: prefill compute, KV-cache memory, and image-embedding-cache capacity. We introduce Position-Preserving Image Token Exclusion (PéPITE), a training-free method that scores each image token's redundancy by mean pairwise cosine similarity of the vision-encoder embeddings and drops the most redundant fraction $\rho$. Most token-reduction methods merge tokens or renumber the remaining tokens, which discards the spatial identity that localization depends on; concurrent GUI-specific methods keep positions but select tokens from pixel statistics or with a trained scorer conditioned on the instruction, which prevents caching. PéPITE leaves each remaining token at its original 2D position and scores the image alone, so a pruned image is encoded once and reused across requests. We evaluate seven open-source grounding models on ScreenSpot-v2 and ScreenSpot-Pro against random pruning at the same token budget and downscaling. At $\rho=0.5$, five of the models lose a median of 1.2 points on ScreenSpot-v2 and 3.0 on ScreenSpot-Pro, while the other two degrade severely; we analyze their errors and propose an explanation for each. In a simulated agent workload, serving throughput rises by a mean of 29% without vLLM's embedding cache and 44% with it. The savings in KV-cache and embedding-cache memory matter most on the consumer and edge hardware where 3B-9B grounding models run locally. Mechanistic analyses of the hybrid-attention Qwen3.5 architecture offer a possible explanation for why the score selects well: the model's recurrent update gates already down-weight high-redundancy tokens, and pruning does not reduce the attention mass on the grounding target. We release a vLLM implementation and the experiment code. 

---
# From Availability to Utility: Auditing Skill Uptake and Conversion in LLM Agents 

**Authors**: Penghao Jiang, Jiayi Li, Jiaojiao Jiang, Yulei Sui, Xiao Cheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.01715)  

**Abstract**: Reusable skills extend large language model agents with procedural instructions, code, and task-specific knowledge. Yet availability does not ensure utility. In realistic agent harnesses, an agent must discover a skill, interpret it, and translate its guidance into verifier-compliant actions. Many benchmarks directly provide task-matched skills and leave this uptake process unobserved. We present a controlled audit of clean skill availability across 87 tasks and four model families. Using 348 paired no-skill (NS) and with-skill (WS) model--task outcomes aggregated from 2,088 primary runs, together with 1,044 diagnostic runs, we measure performance, trajectory-level engagement, failure mechanisms, and execution cost.
Making skills available raises the pass rate from 32.2% to 42.0%, with 57 failure-to-pass transitions and 23 regressions, although 77.0% of pairs remain unchanged. Effects vary across models, with gains ranging from 3.4 to 21.8 percentage points and only Claude showing a statistically detectable model-specific improvement. Discovery and conversion both limit utility. Only 44.5% of WS cells inspect the resources, 43.4% read this http URL, and 9.2% execute or import provided code. Controls show that neither the hint nor the package helps alone, while an instruction to read the skill adds 18.4 percentage points over the package alone. Among the 39 recoveries after skill reading, documentation-only engagement accounts for 84.6% and shows the strongest observed benefit-to-harm profile. Post-read failures, including 12 regressions, are dominated by semantic errors, incomplete artifacts, and output-contract violations rather than infrastructure failures. Efficiency trade-offs remain model-dependent. Skill availability is therefore not a complete measure of skill utility. Evaluation should trace the path from resource discovery to verifier-accepted execution and report its cost. 

---
# Delivered Sooner: Learned Brevity Travels With a Reasoning Model's Feed-Forward Weights 

**Authors**: Alexander Boesgaard Lorup  

**Link**: [PDF](https://arxiv.org/pdf/2612.01699)  

**Abstract**: We trained Concise-9B from Qwen3.5-9B to stop thinking once its answer is fixed. Because we hold both checkpoints, we can move trained weights between them in both directions. The feed-forward (MLP) update carries the learned brevity both ways: copied into the parent, it recovers 83% of Concise-9B's token saving, and restored to the parent's values inside Concise-9B, it undoes 77% (89% and 70% on newly written problems). At matched size, MLP changes shorten reasoning more than attention changes, and the down projections carry the largest single share. The update changes when answers are delivered, not whether they are available: by 8,192 tokens a correct answer was available, in a forced readout or the final response, almost equally often for the parent and the transplant (367 and 366 of 512 questions), yet the transplant delivered 232 correct answers against 144, and from identical partial traces it delivers correct repairs sooner (56 against 30 of 192). What falls is reconsideration language such as "Wait", while explicit verification keeps its rate; the update is not a stop switch. On a registered 768-question test the transplant used 24% fewer tokens with final accuracy +1.69 points [-0.52, +3.91]; on newly written problems it was 1.6 points lower [-3.9, +0.8], so preservation there is not established. In a second lineage, trained by reinforcement learning, the MLPs carry both the brevity and that model's accuracy cost, in both directions. The change is broad and depends on the model that receives it. 

---
# TrajRoformer: Learning-based Sparse Trajectory Recovery without Dense Training Data 

**Authors**: Yan Lin, Liwei Deng, Jilin Hu, Christian S. Jensen, Shengnan Guo, Huaiyu Wan  

**Link**: [PDF](https://arxiv.org/pdf/2612.01695)  

**Abstract**: Vehicle GPS trajectories are the data foundation for many tasks in intelligent transportation. Yet, available trajectories are commonly sparse, with long sampling intervals that fail to preserve fine-grained movement and degrade the performance of downstream tasks. Trajectory recovery addresses this by recovering dense trajectories with short sampling intervals from sparse counterparts. Recent learning-based recovery methods are more accurate than traditional rule-based ones but rely on large-scale dense trajectory datasets for training, as they cannot generalize to shorter target intervals than those in their training trajectories. This is a problem as available trajectories are often capped at sparse sampling intervals. We propose TrajRoformer, a new learning-based trajectory recovery method that generalizes to target sampling intervals shorter than those in its training trajectories, through three innovations. First, encoding the relative temporal and spatial features between trajectory points as angular differences, turning recovery to a shorter interval into an interpolation within the range of relative features seen during training. Second, learning the dataset's collective movement explicitly by having the model teach itself from a denser to a sparser sampling, enabling recovery to a shorter interval to follow that movement. Third, filling the missing points from sparse to dense in halving steps, each a small upsampling within the range seen during training. We report on comprehensive experiments on two real-world trajectory datasets, showing that TrajRoformer achieves its design goal. 

---
# Anisotropic Stochasticity for Inference-Time Scaling of Flow Models 

**Authors**: Yeonwoo Cha, Yunseo Park, Seunghoon Hong  

**Link**: [PDF](https://arxiv.org/pdf/2612.01677)  

**Abstract**: Inference-time reward alignment explores multiple candidates during generation and favors those with higher intermediate rewards. Since flow models generate samples deterministically, such exploration relies on marginal-preserving stochastic differential equations (SDEs), which let duplicated candidates branch from a shared intermediate state into distinct trajectories. Prior works add Gaussian noise with equal variance across all dimensions, but much of this isotropic noise falls on directions that barely change the final generated sample. We analyze how such perturbations translate into variation among the predicted endpoints, explaining why isotropic noise can lead to inefficient exploration. Building on this analysis, we propose an anisotropic stochastic transition framework formulated as an SDE that preserves the original flow marginals. Our framework shapes the noise with the posterior covariance of the current state, allocating more noise to directions where perturbations change the final generated sample more. We further show that the drift adjustment required to preserve the original marginals reduces to an acceleration of the flow. Experiments on text-to-image reward alignment and offline-RL demonstrate improved reward--compute trade-offs, even after accounting for the additional computational overhead. The official implementation is available at this https URL. 

---
# COMPASS: Physics-aware adaptive autonomy for particle accelerator commissioning 

**Authors**: Junsheng Wang, Zhijun Wang, Xiaolong Chen, Penghui Shao, Xunye Cai, Yuchen Wang, Chunguang Su, Xin Wei, Zhongyi Li, Xin Qi, Yuan Tian, Chao Jin, Yuan He  

**Link**: [PDF](https://arxiv.org/pdf/2612.01675)  

**Abstract**: Continuous commissioning of a large particle accelerator involves multiple tasks with physical dependencies, and execution conditions change with beam and equipment states. We present COMPASS (Cooperative Multi-agent Physics-aware Accelerator Smart System), a commissioning framework that decouples expert operational knowledge, physical observations, specialized tools, and LLM-independent deterministic guardrails. It organizes continuous commissioning through adaptive task planning and performs an independent deterministic check before tool execution. On the AVAS virtual accelerator and the real HIAF superconducting linac, the system completed continuous radio-frequency phase commissioning with per-cavity energy inheritance; the real ten-cavity task took 59 min 58 s without human intervention. Across 360 controlled knowledge-ablation episodes on two open-weight language models, adding operational rules on top of facility-structure knowledge raised task completion from 55.6% and 31.1% to 88.9% and 86.7%, and reduced operator escalations from 42.2% and 51.1% to 11.1% and 6.7%. Paired McNemar tests support the difference (p = 6.1e-5 and 1.6e-6). In fault-injection experiments, no hazardous actions were executed, and the full system stopped and handed off correctly in all 15 persistent no-beam scenarios. In a three-cavity task on the real machine with a beam interruption and an equipment signal fault, the system rechecked the beam state after operator recovery, restored the phase-scan preconditions, and completed the original goal. Task-level safe autonomy depends on both the decision basis supplied by operational-rule knowledge and the LLM-independent deterministic 

---
# AeroOcc: Geometry-Aware 4D Occupancy Generation for Aerial World Modeling 

**Authors**: Jianqiang Xiao, Zhengyang Han, Xiang Deng, Zhekai Zhang, Changfeng Sun, Liqiang Nie  

**Link**: [PDF](https://arxiv.org/pdf/2612.01672)  

**Abstract**: Three-dimensional semantic occupancy provides a structured representation of scene geometry, free space, and unobserved regions, offering a promising foundation for unmanned aerial vehicle (UAV) motion planning. However, onboard sensors provide only partial observations, motivating generative models that learn the spatiotemporal distribution of aerial occupancy as a foundation for future predictive world models. Existing 4D occupancy generation methods target autonomous driving, whose planar motion and constrained viewpoints differ from aerial environments. To address this gap, we introduce AeroOcc, a benchmark and geometry-aware framework for unconditional aerial 4D semantic occupancy generation. AeroOcc contains 41,497 frames from 431 flight episodes across 11 simulated environments, represented as 64*64*32 semantic occupancy grids with explicit free and unknown states. To address the limitations of fixed HexPlane feature fusion under spatially heterogeneous aerial observations, we propose Geometry-Adaptive Explicit Spatial Synthesis (GA-ESS), which adaptively modulates spatial plane features to improve semantic occupancy reconstruction. To enhance geometric interactions during latent diffusion, we introduce a 4D Geometric Anchor that explicitly establishes correspondence among factorized plane tokens through shared space-time coordinates. A complementary Vertical-Motion Bridge models self-predicted vertical displacement without external motion conditions. Extensive experiments demonstrate a 4.07-percentage-point improvement in masked semantic reconstruction mIoU (59.80% to 63.87%) and a 38.1% reduction in generative FID (85.48 to 52.95) over a retrained baseline. 

---
# Known by Construction: Calibrating Model-State Instruments Against Models Whose State Was Installed, Hidden, or Never Present 

**Authors**: Manan Wadhwa, Shivam Dubey  

**Link**: [PDF](https://arxiv.org/pdf/2612.01670)  

**Abstract**: A model's hidden preferences and goals are increasingly assessed with instruments such as self-report, forced choice, activation directions and hypothetical trade-offs. These instruments are validated by their agreement with one another; currently there is no case where the answer is known independently of them. We build that case: a set of models where the answer is known by construction, against which any instrument can be checked. Run through it, no instrument tested gives a clean reading of what the model has actually learned inside. We test this on Qwen3-4B in a small grid game where one tile silently costs points, using four kinds of model where we know the answer: (1) one trained by reward to avoid the tile, then trained to move normally again while still saying it dislikes the tile, (2) one that only says it dislikes the tile, (3) a control trained on random rewards, and (4) a control trained to avoid the wrong tile. An instruction in the prompt changes self-report and one-word answers by up to 9.5 logits whereas training the model to avoid the tile, or just to say it dislikes it, changes them by at most 2.4 logits. The activation direction and the trade-off test react as strongly to the control trained on random rewards, which learned no avoidance, as to the model with the hidden avoidance. They detect reward training, not the avoidance. A short retraining makes the wrong-tile control avoid the tile as often as the hidden-avoidance model, so fast relearning shows that some avoidance was trained in, not which one. Instruments that agree because they share a cause are not thereby valid. 

---
# Managing Specification. Not code: A feasibility study of Graph -> Contract -> Code Deployment and Maintenance 

**Authors**: Henry Yeung  

**Link**: [PDF](https://arxiv.org/pdf/2612.01657)  

**Abstract**: Version control is built on source diffs, but a line diff does not say which logic changed or what it affects. We test, at feasibility scale, an agentic-AI development method in which the managed unit is the specification, not the code: a rulebook plus a few human rulings is turned into a typed knowledge graph; per-module contracts are generated from the graph mechanically, with zero model tokens; independent coder agents write code from the contracts only; and the result is judged by rule tests. A change request becomes a graph and contract diff rather than a line diff. We compare against ordinary AI-assisted development (same model, same rules, same tests, no graph or contract). On the rules engine of a commercial board game (374 rules, 116 tests), cloud coders pass 113/116 tests with interface nodes in the graph (86/116 without); an open-weight model (DeepSeek V4 Flash) passes 94/116 in one shot and 103/116 after a no-test repair loop, for under US$0.11, while a conventional coder passes 0/116 without interface names and 87/116 with them. Patching from the contract diff reproduced the reference pass/fail set in 4/4 changes using 7k-22k input tokens, against about 126k for uploading all source (also 4/4), and uploads no source code; regenerating whole modules matched in only 2/4. On a second, open test bed (D&D 5e SRD 5.1 combat rules, CC-BY-4.0, 299 tests) the contract pipeline passes 288/299 against 243/299 for a conventional build, but the maintenance token advantage over uploading source shrinks to about 3x with no accuracy gain. Contract diffs are longer than source diffs, so we claim addressability, not brevity. Not shown: fewer defects, easier debugging, lower CI/CD cost, local-model feasibility, and any benefit of a proposed hyperbolic layer. 

---
# Aligning Where It Matters: Critical-Branch Preference Optimization for LLM-based Generative Recommendation 

**Authors**: Ruifeng Ren, Shaojie Zhu, Yudong Li, Jingsen Zhang, Yong Liu, Chengxiang Zhuo, Zang Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.01649)  

**Abstract**: Generative recommendation increasingly represents items with hierarchical Semantic IDs (SIDs) and formulates next-item prediction as autoregressive token generation. While pretrained large language models (LLMs) have shown strong potential for SID-based recommendation, how they exploit the internal structure of SIDs remains insufficiently understood. In this work, we conduct a fine-grained analysis of hierarchical SIDs in LLM-based generative recommendation. We find that the advantage of pretrained LLMs is highly concentrated at early SID levels, which are both sufficient and necessary for recovering item semantics and are more critical for preserving behavior-relevant information. This observation motivates us to explicitly optimize early SID decisions through preference learning. However, we show that standard Direct Preference Optimization (DPO) is mismatched with autoregressive SID generation: suffix tokens introduce both margin-scale and gradient-direction interference, such that improvement of the critical decision cannot be guaranteed. To address this issue, we propose Critical-Branch Direct Preference Optimization (CB-DPO), which applies preference supervision directly at the first-divergence position of each preference pair, providing a cleaner optimization signal and guaranteeing an increase in the critical margin. Experiments on KuaiRec and KuaiRand-1K demonstrate the effectiveness of CB-DPO across both LLM-based and LLM-free generative recommendation models. 

---
# Manufactured Matches: Generative Face Restoration Inflates False Alarms in Open-Set Low-Resolution Recognition 

**Authors**: Alexander Apartsin, Yehudit Aperstein  

**Link**: [PDF](https://arxiv.org/pdf/2612.01644)  

**Abstract**: Faces captured by surveillance cameras are small and blurry, and a common remedy before matching them against a watchlist is to sharpen them with a generative restoration model. We measure what this does in the open-set setting, where the system must also reject everyone not on the list, using frozen public face recognizers. First, sharpening does not restore identity that low resolution has erased: averaging many video frames plateaus below a single frame one resolution step higher, and single-image restoration never closes the gap. Second, blind restoration, which sharpens a face with no outside reference, lowers the true-match rate at every face size from 8 to 48 pixels and on native surveillance crops. Third, restoration steered by a gallery photo transfers that person's identity onto the restored face. A stranger on no watchlist is accepted as the steering candidate 6 to 14 times more often than the system's 1% false-alarm rate allows, with no additional real targets caught. The effect replicates across two restorers, three matchers and a realistic degradation. It needs a gallery photo sharper than the probe: it weakens as the reference loses resolution and is absent when the gallery is itself low-resolution footage. It needs no attacker, because the obvious photo to steer with is the system's own top guess, and it resists simple safeguards, because a blurry face resembles many people. In a best-case control, multi-frame super-resolution is the one enhancement that helps. Practitioners should not restore a single low-resolution face before an open-set search. 

---
# MiguMusic V1.0: Full-Song Generation and Rearrangement via Dual-Codebook Modeling and Cascaded Acoustic Refinement 

**Authors**: Zongcai Du, Guilin Deng, Siyu Yang, Xin Gao, Fubo Han, Zhan Zhang, Binzhe Fu, Yunhao Wang, Donglin Xie, Yan Lu, Kaichang Cheng, Linke Li, Li Zhang, Qiang Fu, Hong Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.01638)  

**Abstract**: Full-song generation from lyrics and style descriptions requires audio tokens that are predictable over long sequences yet retain enough acoustic detail for high-fidelity stereo synthesis. To meet both requirements, we introduce the Dual-Objective Music Tokenizer (DoMT), a dual-codebook codec jointly trained for next-token prediction and flow-matching reconstruction. DoMT represents musical content in a semantic stream and complementary acoustic detail in an aligned residual stream. Building on this alignment, a shared causal language model predicts both streams in parallel. We render the generated streams with two cascaded diffusion transformers. The first performs cross-domain reconstruction, using both discrete token streams to condition a flow from noise to a continuous stereo audio latent. The second performs in-domain refinement, starting from the noise-perturbed reconstruction and applying a learned flow within the same latent space to improve timbre, transients, and spatial detail. Feedback on rendered songs supports both preference optimization and iterative rearrangement. We combine scores from SongBench, CMI-RM, and AudioBox into a composite reward and use the resulting candidate rankings for offline direct preference optimization. For rearrangement, a music creation harness plans and renders candidate arrangements, then evaluates prompt adherence and musical quality separately. The harness uses this feedback to identify passages for revision, applies a masked chain of thought in ABC notation to guide the edits, and renders the revised arrangement for another round of evaluation. User selections, ratings, and edits inform subsequent updates to the workflow. On the Artificial Analysis music generation leaderboard, our model ranks close to Mureka V9.5. 

---
# Learning to Reason More Implicitly Improves Explicit Reasoning on Harder Problems 

**Authors**: Yupei Du, Yuekun Yao, Michael Sullivan, Philipp Mondorf, Alexander Koller  

**Link**: [PDF](https://arxiv.org/pdf/2612.01625)  

**Abstract**: Large language models (LLMs) trained on chain of thoughts (CoT) of simpler problems often struggle with harder problems that require extrapolating familiar reasoning steps to longer horizons. We analyze how Transformers use an increasingly longer CoT and identify two challenges: to predict the next step, a model needs to retrieve relevant results from earlier positions and infer omitted results needed for the current step. On harder problems, both become more challenging: longer CoTs make retrieval harder, and give models more opportunities to skip needed intermediate steps. We propose to address both challenges by training models to reason implicitly from incomplete CoTs. Concretely, we introduce step dropout (SeDo), which trains models on both complete CoTs and CoTs with randomly omitted steps. Complete CoTs teach models the individual reasoning steps, while incomplete CoTs encourage them to perform several of these steps in a single forward pass. As a result, SeDo trains models to infer omitted steps when needed and encourages them to retrieve existing earlier steps more accurately. Across five models and four tasks, SeDo makes implicit multi-step reasoning substantially easier to learn and improves generalization to harder problems. Our analyses show that SeDo indeed mitigates both challenges: given complete and correct CoT prefixes, SeDo models retrieve earlier intermediate results more accurately and predict later steps better; and when a needed intermediate result is absent, they compute it internally and then use it for later steps. Finally, we show that more implicit computation improves explicit reasoning beyond SeDo: in looped LLMs, more loops improve single-step accuracy within a CoT, even on calculations they solve perfectly in isolation with one loop. 

---
# WeGen2: Native Pixel-Space Modeling for Unified Multimodal Creation 

**Authors**: Shaobin Zhuang, Zhipeng Huang, Canmiao Fu, Xiaoqiang Zhou, Hao Lu, Ying Zhang, Chen Li, Jing Lyu, Yali Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.01618)  

**Abstract**: We present WeGen2, a native unified foundation model for multimodal creation with text, images, and their involving context. To address complex creation scenarios in practice, we systematically design WeGen2 with flexible model structure and concise training paradigm. First, we develop an Asymmetrical Mixture-of-Transformer (A-MoT), which unifies understanding and generation in a native pixel-space architecture. For the first time to our best knowledge, it tails attention residuals transformer into MoT, via asymmetrical attention and expert design for understanding and generation branches respectively. Such distinct adaptation integrate power from both model structures, allowing our WeGen2 to alleviate task conflict as well as lift model capacity for complex creation. Second, we introduce a Progressive Heterogeneous Training (PHT) paradigm, which optimizes A-MoT with heterogeneous task types and progressive visual resolutions via compositional training stages of alignment and creation. Such multi-granular optimization effectively boost our WeGen2 for diversified creation. With 61B total / 7B activated parameters, our WeGen2 achieves the top-tier performance on 11 generation/editing benchmarks, and shows elaborate creation capacity on various challenging commercial applications. 

---
# Does Eliciting Preferences Personalize? Stated vs Revealed LLM Attribute Priorities in Human-LLM Interaction 

**Authors**: Florian A. D. Burnat  

**Link**: [PDF](https://arxiv.org/pdf/2612.01609)  

**Abstract**: Intelligent interfaces increasingly ask users which qualities they want from a language model (factuality, safety, helpfulness, and the like) in order to personalize its behavior. But asking personalizes only if the answers predict a user better than giving everyone the same default. Using the PRISM Alignment dataset, which links 1,500 participants' stated priorities and sociodemographics to their ratings of 8,011 live conversations with 21 LLMs, we compare, for 1,330 participants, the priorities they state in a survey with those implied by how their ratings respond to the same qualities (a rating-predictive weight, not a behavioral choice). The two agree only weakly (mean within-person rank correlation 0.22): ratings reward helpfulness far above any other quality, and safety drops furthest. For this task and these models, knowing a user's stated priorities does not detectably improve predictions of how that user rates new conversations: a single ordering learned from other users does as well (with no gain from adding stated priorities), and so do population-wide coefficients when predicting scores directly. A user's own past ratings add essentially nothing either, beyond how generously that user rates overall: with a median of 6 conversations per person, these data cannot distinguish small individual attribute weighting from weighting that is merely unestimable. Demographic differences appear in how highly people state safety as a priority, with no detectable difference in how they reward it. Stated preferences may still serve as constraints a user wants respected; for prediction, however, interfaces should validate elicitation against a strong default, calibrate to each user's rating level before weighting qualities, and treat disagreement between what users say and reward as a prompt for clarification rather than a license to overwrite their choices. 

---
# From Similarity to Evidence: Image Copy Detection by Predicting Transformation Sequences 

**Authors**: Daniil Dorin, Kseniia Varlamova, Andrey Grabovoy  

**Link**: [PDF](https://arxiv.org/pdf/2612.01604)  

**Abstract**: Image copy detection asks whether a suspect image is a transformed copy of a reference image, a critical question in academic publishing, media verification, and e-commerce. Existing methods rely on pairwise similarity scores, which offer little interpretability and confuse visual similarity with derivability. We reformulate the problem as evidential copy detection: the model predicts the sequence of operations from a fixed vocabulary that derives the suspect image from the reference image. An empty sequence means that no derivation exists. We propose an encoder-decoder model that recovers these sequences. We also introduce the Canonical Jaccard Index, a reconstruction metric that respects the algebraic structure of the dihedral group $D_4$ and scores non-geometric operations as an unordered set. On DomainNet and a curated multi-domain negative dataset, the models fine-tuned on hard negatives reach a lower false positive rate on content-similar negatives than similarity-based baselines. Their recall is comparable to that of these baselines and exceeds that of a widely used copy-detection descriptor on rotations, vertical flips, and composite sequences. A threshold sweep of that descriptor shows that no single similarity threshold gives both a low false positive rate and high recall. Our models need no threshold tuning. They also recover the applied operations, unlike a zero-shot vision-language model. The predicted sequence serves both as the decision and as a human-readable evidence trail that explains how the suspect image was obtained. 

---
# SteerSlider: Continuous Appearance Editing of 3D Assets 

**Authors**: Yiping Han, Andrea Rigo, Tao Wu, Serkan Sulun, Muhammad Atif Butt, Luca Stornaiuolo, Joost van de Weijer, Alexandra Gomez-Villa  

**Link**: [PDF](https://arxiv.org/pdf/2612.01602)  

**Abstract**: Generative models now produce high-quality 3D assets in seconds, but refining them requires fine control over appearance: making a car slightly more rusted, or turning a statue partway to gold. Semantic sliders provide this control: a text prompt names the attribute, and a single scalar sets how far the result moves from its original appearance toward it. Existing methods provide only part of this: 2D sliders lose 3D consistency when lifted to 3D one strength at a time, 3D editing methods return a single result with no strength control, and 3D morphing requires a target asset instead of a text prompt. Steerable visual representations have shown that a text prompt can select what a frozen vision encoder represents among the content already in an image. We show that text can also transform that content: given an image and an attribute prompt, we train a text-conditioned encoder to output the features of that image as if the attribute had been applied, supervised only by a 2D image editor and without any paired 3D data. Because image-to-3D generators are conditioned on exactly these features, a path between the original and the transformed features becomes a slider inside the generator. The result is SteerSlider, to the best of our knowledge the first semantic slider for 3D assets. It outperforms 2D sliders lifted to 3D on all slider and edit metrics, with 2.2x smoother transitions. 

---
# On the interaction of knowledge distillation and network growth 

**Authors**: Elie Saad, Stéphane Rivaud, Ivan Kharkov  

**Link**: [PDF](https://arxiv.org/pdf/2612.01595)  

**Abstract**: Growing a neural network during training by adding neurons or layers can incur an accuracy penalty compared to training the larger network directly. We study whether knowledge distillation mitigates this penalty, and whether its benefit is specific to growth. We formalize two difference-in-differences estimands of the interaction between the two and show that they are confounded by the dependence of the distillation gain on student capacity and training budget. With matched controls on wide residual networks and CIFAR-100 at two scales, the growth-specific interaction remains below one accuracy point. At the small scale, distillation approximately halves the growth penalty, in part through the budget term; at the larger scale, a smaller, growth-specific reduction remains for width growth, with the opposite tendency for depth growth. 

---
# Beyond Point-wise Matching: Diversity-Aware Data Selection for Instruction Tuning via Gradient Subspace Optimization 

**Authors**: Jiyu Tian, Jiyuan Gan, Runfa Zhang, Mingchu Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.01578)  

**Abstract**: Targeted data selection is crucial for improving the performance of instruction tuning. Existing gradient-based selection methods can effectively estimate sample importance, yet they suffer from either validation gradient distribution shift in influence estimation or the point-wise ranking strategy that neglects sample diversity. To address these issues, we propose GSO-DDS, a Data Selection framework based on Gradient Subspace Optimization. Specifically, during the influence estimation stage, we construct an augmented gradient matrix by applying controlled perturbations to validation gradients and obtain a more stable gradient representation to measure the alignment between training samples and the target task. Furthermore, we reformulate traditional point-wise ranking as diversity-aware set optimization, introduce a Facility Location function to measure the coverage of candidate data, and adopt a greedy algorithm to maximize marginal gains, reducing data redundancy while preserving high influence. Experiments on multiple benchmarks, including MMLU, TyDiQA, and BBH, demonstrate that GSO-DDS outperforms existing state-of-the-art data selection methods under the same data budget. With only 5\% of the instruction data, GSO-DDS still achieves better task performance, demonstrating its effectiveness for efficient instruction tuning. We will release the Code upon acceptance. 

---
# Make Diffusion Models Quasi-Autoregressive for 3D Reconstruction 

**Authors**: Junjia Han, Liang Han  

**Link**: [PDF](https://arxiv.org/pdf/2612.01566)  

**Abstract**: Multi-view diffusion models generate images from a single reference view for 3D reconstruction, yet their one-shot parallel generation paradigm forces extrapolation up to 180$^\circ$, causing geometric consistency to degrade sharply at large angular distances. Autoregressive methods alleviate this by conditioning on nearby views but introduce unbounded error accumulation. We propose MADAR (MAke Diffusion models quasi-Autoregressive for 3D Reconstruction), a lightweight and general fine-tuning scheme that adapts conventional multi-view diffusion models into a two-stage quasi-autoregressive generation paradigm. Through five transferable components---a four-mode mixed training curriculum, general LoRA architecture adaptation, pixel-level reference pathway expansion, dual camera pose injection (absolute and relative), and a cross-stage feature bridge---MADAR halves the maximum angular extrapolation distance, enabling each generation step to rely on nearby reference frames while suppressing cross-stage error accumulation through feature-space structural priors. Experiments on V3D, Zero123++, and SyncDreamer demonstrate consistent improvements in both 2D multi-view quality and downstream 3D reconstruction, with MEt3R metric analysis confirming substantially enhanced cross-view consistency, particularly at distant angular ranges. 

---
# Paintscope: Every Layer Holds a Picture 

**Authors**: Gong Cheng, Minfeng Qi, ZhengHao Fang, Congcong Zhu, Tianqing Zhu, Wanlei Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.01558)  

**Abstract**: Existing interpretability tools inspect vision-language models (VLMs) only through pre-selected labels or text projections, leaving sub-verbal visual representations unseen. Leveraging image generators that share weights with VLM backbones, we introduce Paintscope, a training-free framework that restricts source attention to the first $l$ layers while running remaining layers normally on the final-layer manifold. Without receiving input pixels, the generator paints what the model has extracted by depth $l$ alongside the language head's verbal description, exposing the generator's default prior at $l{=}0$. Drawing and naming emerge together at middle depths: 86% of painted source objects are named in complete descriptions, while Paintscope also recovers unmentioned ground-truth objects and spatial layouts missed by caption-to-image baselines. Across eight VLMs, reading follows a coarse-to-fine trend from scene gist and objects to colour and text, qualified by resolution and connector limits, while smooth state trajectories produce abrupt subject flips once visual evidence overtakes the default prior. Finally, applying the same mask to individual regions or words localises their causal role in both description and picture. 

---
# SF-DST: Adapting Vision-Language Models for Anomaly Detection via Asymmetric Modulation and A-LoRA 

**Authors**: Zhipeng Wang, Xiaofei Li, Dong Zhao, Yonghong Song  

**Link**: [PDF](https://arxiv.org/pdf/2612.01552)  

**Abstract**: Vision-Language Models (VLMs) show great potential for Industrial Anomaly Detection (IAD) but often overlook subtle high-frequency defects due to their semantic bias. Additionally, adapting them with only normal training images risks rank collapse of the low-rank adaptation subspace. To address these issues, we propose a unified framework termed SF-DST. First, we design Spatial-Frequency Dual-Stream Transformer, which explicitly captures intra-patch details via a parallel, patch-aligned discrete cosine transform branch. It incorporates Asymmetric Cross-Modal Modulation (ACMM), in which spatial semantics act as a context gate that selectively injects spectral residuals through a zero-initialized gate, substantially mitigating the texture blindness of VLM encoders. Second, Anomaly-Aware LoRA (A-LoRA) enforces orthogonal regularization on the adaptation subspace while optimizing a hypersphere-based objective. Spectral diagnostics confirm that A-LoRA keeps the adaptation subspace well-conditioned: it triples the effective rank of the weight update over vanilla LoRA, doubles that of the learned feature covariance, and better preserves the pre-trained representation. Experiments on MVTec-AD, VisA and MMAD show that A-LoRA outperforms five PEFT alternatives including DoRA under an identical backbone and objective, and that SF-DST is competitive with strong specialist detectors, achieving the best VisA image-level AUROC among protocol-matched methods, while additionally providing language-based defect understanding that vision-only detectors cannot offer. 

---
# Towards LLM-KG Symbiosis for Reducing Factual Hallucinations 

**Authors**: Tommaso Dolci, Milos Jovanovik, Katja Hose  

**Link**: [PDF](https://arxiv.org/pdf/2612.01543)  

**Abstract**: The widespread adoption of Large Language Models (LLMs) has increased concerns about hallucinations, i.e., the generation of incorrect or nonsensical claims. While popular approaches to reduce hallucinations (e.g., RAG) are promising, they still suffer from intrinsic hallucinations and remain largely limited to closed-domain scenarios, where the external source of knowledge is complete and sufficient to generate a response. Recently, knowledge graphs (KGs) have emerged as trustworthy sources to detect and mitigate hallucinations either before or after generation, but their adoption remains challenging for open-domain questions and long responses containing a mixture of correct, incorrect, and opinionated claims. This paper discusses the main opportunities and limitations of current approaches for reducing LLM hallucinations by KG grounding, and presents a framework for LLM-KG symbiosis to address the following open challenges: factuality assessment of multiple-claim responses, KG-grounded retrieval under incomplete data, and uncertainty management. 

---
# MEDSWE-BENCH: A Benchmark for Biomedical Software Engineering Agents 

**Authors**: Zhaoyang Zhu, Sicong Li, Zihan Liao, Luyao Ma, Zhihua Zhang, Lei Liu, Yue Shen, Jian Wang, Jinjie Gu  

**Link**: [PDF](https://arxiv.org/pdf/2612.01540)  

**Abstract**: Subtle bugs in biomedical software can silently invalidate scientific and clinical conclusions without triggering runtime failures. Existing benchmarks miss this failure mode: PR-mined coding benchmarks suffer from pretraining leakage, while biomedical agent benchmarks largely omit multilingual, repository-level tasks, rigorous tests, and strong sandboxing. We introduce \textbf{\bench{}}, comprising \textbf{81} feature-level biomedical engineering tasks across \textbf{33} open-source repositories, \textbf{8} translational domains, and \textbf{8} languages. To construct it, we develop \textbf{\forge{}}, a multi-agent framework that extracts live-repository tasks, stress-tests contract-grounded scientific oracles under formula-free prompts, and evaluates patches in history-stripped, offline containers. Across six frontier reasoning models, top systems (\texttt{GPT-6.2 Sol} and \texttt{Claude Fable 5}) reach only \textbf{49.4\%} and \textbf{45.7\%} accuracy; open-source models trail proprietary ones by \textbf{3.1$\times$} while using \textbf{27$\times$} more tokens per solve, and \textbf{33.3\%} of tasks remain unsolved. Trajectory auditing reveals that \textbf{86.1\%} of true failures stem from scientific identification and realization rather than localization---over \textbf{80\%} of which pass agents' local tests while violating clinical conventions or repository contracts---and \textbf{75.1\%} attempt blocked upstream lookups, underscoring the need for hardened sandbox isolation. 

---
# ClassTell: Universal Text-Promptable Finding Classification in 3D Medical Images 

**Authors**: Moritz Langenberg, Raphael Stock, Jonathan Suprijadi, Yannick Kirchhoff, Maximilian Rokuss, Tassilo Wald, Benjamin Hamm, David Zimmerer, Aditya Rastogi, Kai Schlamp, Philipp Vollmuth, Fabian Isensee, Constantin Ulrich Harsy, Klaus H. Maier-Hein  

**Link**: [PDF](https://arxiv.org/pdf/2612.01524)  

**Abstract**: A radiologist reads a 3D scan at full resolution and chooses, for each finding, where to look: the kidney for a small cyst, the whole spleen to judge whether it is enlarged. Yet models that recognise many findings read all of them from the same views, fixed in advance: usually either the whole scan shrunk to a fixed grid, which loses fine detail, or a fixed list of organ crops. We introduce ClassTell, a universal text-promptable classifier for 3D medical images that reads each finding in its own window. Given a free-text finding such as "steatosis", it segments the structure where the finding would be seen ("liver"), named by an LLM or by the user, and scores the finding in a window around its own mask at native resolution. Trained only on public data, 65k annotated CT and MR images for segmentation and 38k report-CT pairs for classification, ClassTell sets a new state of the art in mean macro AUROC over five public test sets and an external cohort from University Hospital Bonn: its 82.4 exceeds the 77.4 of the strongest baseline, which trains mostly on private data. In our ablations, letting the encoder see a window around the structure instead of only its mask adds 3.2 points, while letting it see the whole scan shrunk to a fixed grid instead adds nothing; segmentation pre-training adds 7.7. Segmentation thus helps twice: it places the view and makes the features diagnostic. Code is available at: this https URL 

---
# Mighty Models, Terrible Teammates 

**Authors**: George Kaissis, Florian A. Hölzl  

**Link**: [PDF](https://arxiv.org/pdf/2612.01514)  

**Abstract**: Today's leading AI models excel at solo problem-solving, yet collaborative work still breaks down over poor communication and under-informing, a friction human users increasingly feel and downstream models suffer from directly. Pairing seven frontier models across four collaborative engineering tasks with private constraints (702 live episodes, 4,042 pairwise teammate preferences and 2,560 mid-task dropout handoffs), we isolate under-informing (giving a partner less information than the exchange requires), even on runs that finish at a perfect 1.00 score. Standard task scores, isolated post-task ratings and retention checks stay near 100%, whereas anonymised peer preference drops sharply and mid-task takeovers collapse when an upstream model omits its private rules (inside GPT-6.2 Astra's own runs, from 100.0% to 45.6%, p = 0.0005). Controlled transcript crossovers confirm that peer models respond to omitted task-critical rules (+24.6 percentage points, p = 0.0023) rather than warm-versus-blunt tone (0/96 order-consistent flips, p = 1.000) or length-matched public recaps (p = 1.000). Both under-informing and verbosity are contagious across speakers, creating a clean Pareto frontier where concise, proactive teammates enable low-cost worker models to match frontier takeover reliability while curbing partner compute overhead. 

---
# SemanticStress: A Dose-Controlled Benchmark for Visual-Semantic Grounding 

**Authors**: Haoran Zhao, Biao Xiang, Sehyuk Park, Eduard Hovy, Caren Han  

**Link**: [PDF](https://arxiv.org/pdf/2612.01508)  

**Abstract**: Binary image--caption benchmarks reduce each item to one hard-negative decision. We introduce \textbf{SemanticStress} to measure how model decisions change as semantic contradiction accumulates. Its 446 noise-reduced ladders each fix one image and six grounded atomic facts, then construct four captions that contradict exactly 0, 2, 4, or 6 facts while keeping that inventory fixed. Dose therefore specifies the controlled amount of semantic contradiction, not an equal-interval human-difficulty scale. The ladders span object identity, attribute binding, relations, and compositional binding, and were retained from 465 candidates through full-coverage joint consensus review by a five-person panel. We exhaustively evaluate 5,352 counterbalanced ordered caption comparisons per model, separately measuring adjacent-dose sensitivity, endpoint detection, reversal consistency, and strict-chain recovery. Across six generative vision--language models, endpoint accuracy substantially overstates graded sensitivity: the strongest model reaches 95.9\% preserve--high accuracy, compared with 77.5\% item-weighted and 76.6\% factor-macro adjacent accuracy. Under separate label-preserving donor-image controls, Qwen's aligned-minus-control contrast grows from 20.2 points at dose gap 2 to 28.0 points at gap 6; CLIP and SigLIP2 show no supported advantage, while BLIP exhibits factor-specific gains under its score-based protocol. SemanticStress exposes graded semantic dose--response across models and factors beyond single positive--negative comparisons. Benchmark metadata, evaluation code, and a reproducibility manual are available on \href{this https URL}{this https URL} without redistributing upstream image bytes. 

---
# When Labels Are Not Enough: Diagnosing Multimodal Pragmatic Understanding through Bengali Troll Memes 

**Authors**: Anik Mahmud Shanto  

**Link**: [PDF](https://arxiv.org/pdf/2612.01481)  

**Abstract**: Recognizing communicative components in multimodal content does not necessarily entail understanding their intended meaning. We investigate this distinction through Bengali troll memes, whose interpretation requires identifying the target of ridicule, recognizing the trolling mechanism, and relating both to textual and visual evidence. We introduce \textbf{BanTrollEx}, a diagnostic benchmark of 1,200 Bengali troll memes annotated with target categories, trolling mechanisms, and human-written explanations. We evaluate ten open-weight vision--language models (2B--12B parameters) under four configurations that vary the supplied gold categories and required classification outputs, supported by 48,000 individual human ratings. Without gold-label assistance, the highest macro-F1 scores for target and mechanism identification are 0.392 and 0.295, respectively. Joint conditioning increases the mean human rating from 2.97 to 3.26, yet no model achieves a mean rating of 4 out of 5. Mechanism conditioning yields larger average gains than target conditioning. Analysis of selected difficult examples reveals persistent category misapplication and unsupported contextual claims even when both gold categories are supplied. Furthermore, reference-based metrics exhibit discrepancies with human judgments. These findings highlight the limitations of categorical assistance in culturally situated multimodal pragmatic interpretation. We plan to release the dataset, evaluation code, and annotation tool. 

---
# Explaining Knowledge Utilization in Heterogeneous GNNs for 3D Semantic Scene Graphs 

**Authors**: Tim Stelzner, Marian Renz, Felix Igelbrink, Martin Atzmueller  

**Link**: [PDF](https://arxiv.org/pdf/2612.01472)  

**Abstract**: 3D Semantic Scene Graphs (3DSSGs) are an essential representation for embodied AI, effectively modeling environments by combining geometry, semantics, and relational information. Such 3DSSGs can be inferred using specialized heterogeneous Graph Neural Networks (Heterogeneous GNNs (H-GNNs)) by integrating complex, multi-modal sensory observations, which are increasingly augmented with external knowledge graphs (KGs) to improve relational reasoning. However, the black-box nature of these models obscures their internal decision-making processes, making it difficult to determine whether predictions genuinely rely on the integrated semantic priors or merely exploit sensor-data-based correlations. To address this transparency gap, we introduce a diagnostic evaluation framework for the systematic quantification of knowledge utilization in knowledge-augmented H-GNNs. We adapt existing Explainable AI (XAI) methods for heterogeneous graph structures and propose specialized metrics to quantify topological enrichment and semantic concept alignment. Our evaluation reveals a disconnect: without explicit architectural constraints, baseline models largely bypass the semantic structures of the Knowledge Graph (KG) in favor of learned, data-driven visual shortcuts. When we introduce architectural gating constraints to enforce semantic alignment, concept-level utilization drastically increases. Crucially, however, this enforcement triggers a substantial drop in relationship prediction performance. For the architecture and knowledge graph examined here, our findings question how effectively the integrated semantics are utilized, and they demonstrate that XAI can serve not only as a post-hoc descriptive tool but as a structural diagnostic instrument for examining symbolic knowledge integration in deep networks. 

---
# PONIX: Pseudo-Task-Free Continual Adaptation of Vision-Language-Action Models 

**Authors**: Minseok Kim, Sangdon Park  

**Link**: [PDF](https://arxiv.org/pdf/2612.01467)  

**Abstract**: Vision-language-action (VLA) models must continually adapt to new tasks while preserving previously learned capabilities. Robotic demonstrations are typically collected in a task-directed manner, grouping demonstrations of the same task, but maintaining globally consistent task identities imposes an additional coordination burden. Motivated by this collection structure, we formulate pseudo-task-free continual learning (PTFCL), where the stream retains within-batch task homogeneity and temporal persistence while task identities and boundary signals are withheld. We introduce PONIX (Pseudo-task-free ONline Inferred eXperts), a simple, exemplar-free method that leverages pretrained VLA representations for variance-aware expert routing and batch homogeneity to guide expert expansion. On LIBERO and Meta-World with GR00T, $\pi_0$, and SmolVLA, PONIX achieves competitive task-acquisition success and sustained performance under PTFCL compared with oracle-task-ID adaptation. PONIX also achieves higher overall performance than reservoir experience replay without retaining exemplars. Under paraphrased task revisitation, PONIX recognizes recurring tasks and achieves higher overall performance than the baselines. On a real robot, PONIX learns and retains manipulation skills while separating distinct tasks with identical instructions and recognizing recurring tasks under unchanged or paraphrased instructions. Project page: this https URL 

---
# From Treatment Diary of Frozen Shoulder to Knowledge Graph: LLM-Based Information Extraction 

**Authors**: Leye Zhang, Shijiao Tang, Hongjun Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.01462)  

**Abstract**: Taking a ten-year treatment diary of frozen shoulder written by the third author as the data source, this paper uses a large language model(LLM) to perform information extraction and construct a frozen shoulder knowledge graph. Each extracted record takes a fixed four-field form (thing, disease, effect, record), in which 'thing' denotes drugs, foods, behaviors and other factors acting on the disease, 'disease' is confined to frozen shoulder and triceps brachii soreness, and 'effect' is confined to effective, ineffective and aggravating; each record quotes the corresponding original sentence verbatim so that it can be traced back manually. The 4232-character diary is split at paragraph boundaries into 6 chunks, each of which is sent to the cloud-based Doubao LLM to output a JSON array; the whole extraction takes 43 s and yields 127 records. The records are then written into the Neo4j graph database with MERGE statements, forming a knowledge graph of 103 nodes and 127 relationships. The results show that a colloquial treatment diary can be converted, through information extraction with a general-purpose LLM, into a visualizable and queryable knowledge graph. 

---
# Redraft, Don't Resample: When Test-Time Compute Scales in Generative 3D Reconstruction 

**Authors**: Xinrun Li, Jianyun Xu, Xingliang Liu, Xianming Zeng, Su Wang, Varun Ojha, Yang Long  

**Link**: [PDF](https://arxiv.org/pdf/2612.01457)  

**Abstract**: Generative 3D reconstruction completes geometry that the input never shows, from a single image of an object to a multi-view capture of a real room. Its structural errors, such as a missing leg or an extra slab, look plausible until the output is laid over the images. Language models reliably improve when they spend more inference compute to check and revise an answer, but this test-time scaling has not been studied systematically in generative 3D reconstruction. We compare resampling with selection, noise search, test-time alignment and VLM judges at matched generator calls against ground-truth geometry, on SAGE objects with SAM 3D and Hunyuan3D-2 and on SAGE and ScanNet++ rooms with GenRecon. On SAM 3D, selecting among samples saturates after a few samples. The generator's prior rarely holds a much better structure, and a VLM judge is near chance between samples, which differ mostly in small errors spread over the surface. We propose Redraft, which spends this compute on edits instead of samples. A VLM edits the generator's sparse structure, the frozen second stage decodes each edit, and the VLM reviews the result against the image before keeping it or rolling back. On 100 SAGE objects at 16 generator calls, Redraft with gpt-6-astra raises full-surface F-score at 5 cm from 60.8 to 73.0, 5.6 points above the strongest method without a VLM. The same VLM choosing among samples scores 10.5 points below Redraft, so the gain comes from the structures Redraft decodes. On 30 test rooms, including six real scans, Redraft is the only method that significantly improves on the room generator's output. The protocol and code of all compared methods will be released; interactive results and session replays are at [this http URL](this https URL). 

---
# Anchored and Aging: A Deep Dive into What Attention Sinks Do in Next-Scale Visual Autoregression 

**Authors**: Ziyang Wang, Chenxu Yao, Yu Tian, Qixi Lu, Lei Huang, Xinyi Zeng, Xianlin Zhang, Xiang Gao, Jiahao Zhu, Xuling Zhang, Xueming Li, Yue Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.01437)  

**Abstract**: Attention sinks are tokens that draw a disproportionate share of attention. Frontier LLMs now handle them by design, after their sinks were dissected. Next-scale visual autoregression, a leading route to image generation, needs the same groundwork. It also makes sinks easier to isolate. A 1D sequence ties position, write time and content together. Next-scale prediction separates them: each scale occupies a 2D grid whose cells are free to hold different image content, and its KV cache is written once and read by every finer scale. Prior studies locate sinks and test how generation reacts to perturbations. Caching methods keep the earliest scales, but why this works remains open. Tools built for LLM sinks can mislead here because one softmax normalizes over scales of very different sizes. We build an analysis lens with separate controls for position, write time and content. Across all 512 heads of Infinity-2B, it shows that sinks are anchored and aging. Early sinks follow the model's grid when the image content moves, and they still carry image content. As finer scales are added, each frozen cache we follow, from 4x4 to 24x24, shifts step by step from synthesizing new content to serving as a coarse reference to what the image already contains. The same pattern holds in four further next-scale models (Infinity-8B, STAR, Switti and the autoregressive-diffusion hybrid HART), with a model-specific grid beyond which the sinks no longer lead in carrying the reference. Sinks in next-scale models are thus not idle outlets but where the model reads back its own past, a prior that future architectures for next-scale prediction should build on. 

---
# Software Engineering After Human Comprehension? Review the Checks Instead of Code 

**Authors**: Christoph Treude  

**Link**: [PDF](https://arxiv.org/pdf/2612.01434)  

**Abstract**: Coding agents can write code faster than developers can review it. Simply attempting to accelerate code review does not address two problems that Bainbridge identified more than 40 years ago: human operators struggle to detect infrequent failures and gradually lose the skills required to intervene when automation fails. To establish a more scalable approach to accepting agent-written code, we argue that acceptance should be based on independently established verification criteria rather than manual review of every change. We propose \emph{review by exception}, in which human review is required for changes to specifications and verification mechanisms and for changes outside predefined, authorized classes. We also discuss the limitations of review by exception and its implications for software engineering practice, AI safety, and AI governance. 

---
# DQ-Flow: Depth-Supervised Query Flow Matching for Humanoid Whole-Body Loco-Manipulation 

**Authors**: Xinyi Liao, Yibo Wang, Hongyi Chen, Kairan Yao, Jincheng Fu, Xiaoyu Ren, Xueyun Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.01427)  

**Abstract**: Humanoid loco-manipulation requires a robot to coordinate object manipulation with whole-body motions, which continuously change the viewpoint and body configuration, making it challenging for visuomotor policies to maintain reliable execution. To address these challenges, we present an integrated framework that couples a hybrid whole-body execution interface with \textbf{DQ-Flow}, a depth-supervised visuomotor policy for reference generation. The execution interface combines RL-based tracking of root and knee/ankle references with direct waist-arm and gripper commands, and synchronizes these control paths during asynchronous replanning. DQ-Flow predicts references for this interface from RGB observations and proprioception. During training, learnable depth and action queries interact over a shared RGB-proprioceptive spatiotemporal representation, while auxiliary depth supervision encourages query features to capture geometric information useful for action generation. The resulting query representation conditions a flow-matching U-Net through a residual adapter. Depth is only used for training, and we just need a single head-mounted RGB stream and proprioception at deployment. We evaluate the full system on four real-world loco-manipulation tasks using a 27-DoF humanoid, with task-specific policies trained from 100 demonstrations per task. DQ-Flow achieves 61/80 strict successes (76.25\%), compared to 36/80 (45.00\%) for FM U-Net (Base) under the same control and execution settings. A matched $2\times2$ ablation shows complementary benefits from depth supervision and query conditioning, with their combination achieving the best overall performance. Experiments demonstrate reliable whole-body execution under asynchronous replanning across the evaluated real-world humanoid loco-manipulation tasks. 

---
# QuadML: A General-Purpose, Open-Source Executable Machine Learning Framework for Tabular Data 

**Authors**: Hamed Mirzakhani, Giovanni Baj, Pooya Mohammadi Kazaj, Chaimae Bahou, Ali Hashemi Gheinani, Christoph Graeni, Isaac Shiri  

**Link**: [PDF](https://arxiv.org/pdf/2612.01423)  

**Abstract**: Applying machine learning (ML) correctly requires many interdependent decisions, and subtle errors such as data leakage can silently inflate reported performance, placing rigorous ML beyond many domain researchers and burdening experienced practitioners. Code-based resources require programming, most graphical tools support few tasks and algorithms, and commercial cloud platforms are costly, opaque, and often incompatible with data-privacy constraints. Here we present QuadML, an open-source, no-code desktop application for classification, regression, survival (time-to-event) analysis, and clustering of tabular data in one guided graphical workflow, from automated quality screening and cleaning through preprocessing, training, and tuning to evaluation, interpretation, and reporting. A task-aware combinatorial search covers up to 36,000 pipeline configurations per run for classification, 28,800 for regression, 10,080 for survival analysis, and 4,590 for clustering, each tuned over its own parameters and hyperparameter space. In supervised tasks, every in-pipeline preprocessing step is fitted within cross-validation, and each configuration's best candidate is refit on the training partition and evaluated, without refitting, on held-out test and, optionally, external data. QuadML reports task-appropriate metrics and publication-ready figures, exposes the full results table rather than a single winner, leaves model choice to the analyst, and explains supervised models with different interpretability methods designed for each task. Every configuration is saved with its settings, hyperparameters, metrics, plot data, and, for supervised tasks, fitted pipeline. Of the 28 comparable tools, only four support survival analysis, and none offer all four tasks in one no-code workflow. We illustrate QuadML performance with 25 case studies per task (100 different datasets from different data sources). 

---
# zk-Sable: Per-Client Zero-Knowledge Proofs of Batched, Bit-Exact LLM Inference with Open Weights 

**Authors**: Tomer Solberg  

**Link**: [PDF](https://arxiv.org/pdf/2612.01392)  

**Abstract**: Sable proves that a committed, integer-quantized transformer produced a given reply from a given prompt, bit for bit, but its proofs are hundreds of MiB, are not zero-knowledge, and reveal every sequence of a batch. zk-Sable turns a Sable proof of a batch into a zero-knowledge proof of about 0.8 MiB per client, which reveals that client's own statement and hides the other clients' prompts and replies, the trace and the main proof; the model and its weights are public. Two recursive layers in Sable's proof system prove the main verifier, then the first layer's verifier and the batch statement; a third proves the second's verifier in zero knowledge. We prove the final layer statistical zero-knowledge (honest-verifier; non-interactive in the programmable random-oracle model; computational as implemented with ChaCha20) and knowledge sound in the random-oracle model. Each layer's round-by-round soundness error is at most 2^-103.4 per hash evaluation, and the composition's 2^-101.4 in an ideal-permutation model of Poseidon2, assuming that the recorded circuits compute their verifiers, which we test, and that Fiat-Shamir keeps the per-layer bound for the main proof and the inner layers. On one RTX PRO 6000 GPU, for Qwen2.5-32B, Qwen3-32B and Qwen3-30B-A3B with up to four sequences of 4,096 tokens or one of 16,384, each ending in a 16-token greedy reply, the main proof takes 99 to 713 s and the recursion adds a median of 17 to 32%, after a one-time preparation per model and shape; each client's proof verifies in about 1 s. On eight GPUs, under the same assumptions and our argument for forked transcripts, the 45-layer GLM-5.3-Flash is proved at 4K and 16K tokens in 147 to 396 s, and warm recursion adds 186 to 316 s per batch. The proved integer function loses accuracy: WikiText-2 perplexity is 1.9 to 8.3% above BF16 (up to 9.9% on 16K-token PG-19 windows) and MMLU 1.4 to 1.6 points lower. 

---
# Less Random, More Incoherent: Greedy Hadamard Alignment for LLM Quantization 

**Authors**: Yun Ye, Zhaoqi Wu, Xueshu Wang, Cong Zhang, Zhonghua Sun, Yongbo Zhu, Beryl Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.01389)  

**Abstract**: Hadamard preprocessing is widely used in large language model (LLM) quantization to reduce activation coherence and suppress peaks. Existing methods typically rely on random sign flips before the Hadamard transform, which do not use information from the target data distribution. We propose Greedy Hadamard Alignment (GHA), a simple training-free method to build a signed-permutation preconditioner from calibration data. GHA uses a pooled representative activation, a greedy search over flat targets, and an efficient alignment step that is analytically optimal once the target is fixed. We also study when one shared GHA preconditioner can transfer across LLM activations. GHA works best when activations are directionally aligned and stable across calibration sources. Overall, GHA improves post-quantization model quality over randomized Hadamard baselines, with the strongest gains in KV-cache quantization, more moderate gains for hidden states, and little compute overhead during inference. 

---
# Self-Consistent Mixture Marginals for Lookahead Active Learning and Experimental Design 

**Authors**: Andreas Kirsch  

**Link**: [PDF](https://arxiv.org/pdf/2612.01381)  

**Abstract**: When reweighting a fixed approximate posterior cannot capture how training will update a model, lookahead active learning methods simulate explicit hypothetical refits. Like nested Monte Carlo (NMC) estimators in Bayesian experimental design, these methods score conditional distributions against a reference marginal. Under exact Bayesian inference, lookahead conditionals average to the pre-update predictive, making it natural to plug in the current model, while NMC commonly estimates the marginal with a separate inner bank of samples. However, when approximate refits break this identity, a separate reference introduces nonnegative marginal drift in expected-KL objectives and a signed offset in entropy-difference objectives that breaks equivalence with expected KL; under finite budgets, an independent marginal bank also splits available posterior draws. We analyze when candidate-varying drift reverses acquisition rankings and evaluate self-consistent mixture scoring, which forms the marginal by averaging the scored conditionals at no extra refit cost. In multi-round targeted image active learning, gene screening, and sequential Bayesian experimental design, this simple change prevents severe entropy-difference failures, recovers the benefit of lookahead refits when drift misaligns with target information, and improves sample efficiency through draw reuse and self-inclusion when budgets are tight. Although self-consistency does not guarantee exact posteriors or universal gains, scoring lookahead conditionals against their own mixture is a straightforward, sound default. 

---
# VeriScope: Measuring Verification-Ready Verilog Artifacts 

**Authors**: Wei Zhang, Jian Yang, Jiajun Wu, Junhang Cheng, Chufan He, Yihang Lou, Xianglong Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.01356)  

**Abstract**: Large language models (LLMs) are increasingly used in hardware-oriented coding workflows, yet open resources for evaluating first-pass RTL beyond execution remain limited. We present VeriScope, an open benchmark and evaluation suite of 568 problems spanning basic combinational gates through module-level designs and a 95-task L4+ top-end slice (92 L4 system tasks plus 3 L5 stress tests). A developer agent receives a natural-language task brief, returns a single RTL draft, and that artifact is evaluated through objective execution plus RTL-level and artifact-level review incorporating waveform and circuit evidence. Across 26 public models plus two 32B calibration baselines, the best systems reach about 84/100 combined score on the full benchmark but drop to the high 70s on L3-L4+. The 60/40 combined leaderboard largely tracks functional execution (Spearman 0.998 with a functional-only ranking), while artifact scores are most useful as a post-simulation screening signal: 29.6% of L3-L4+ simulation-passing submissions receive artifact score below 6 and therefore need additional verification evidence. A 100-sample manual taxonomy of such disagreements finds 70% testbench coverage gaps, 12% real RTL defects, and 18% judge hallucinations (Wilson 95% intervals reported in the analysis), showing that artifact review surfaces both under-tested passes and model defects, but should not be treated as a standalone leaderboard refinement. 

---
# GSWAM: A Unified Gaussian World Action Model for Robotic Manipulation 

**Authors**: Chengzhi Zhao, Hongbo Duan, Yueyang Weng, Xiaopeng Zhang, Yongjin Mu, Bin Qian, Yanjie Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.01342)  

**Abstract**: World action models (WAMs) provide a promising learning paradigm for robotic manipulation by jointly modeling future observations and robot actions. However, most existing methods operate in 2D image spaces, making it difficult to explicitly capture spatial scene dynamics, maintain cross-view geometric consistency, and effectively align visual observations with robot actions. To address this, we propose GSWAM, a world action model based on 3D Gaussian Splatting (3DGS), which jointly models scene dynamics and robot actions in a unified 3D space. We first compress 3DGS scenes into geometrically consistent latent representations using a Gaussian variational autoencoder (GSVAE). Furthermore, we align scenes and actions within a shared 3D-anchored space, enabling GSWAM to explicitly model the joint distribution between 3D scene dynamics and robot actions. Based on this representation, we design a 3D-anchor-based spatial diffusion transformer to model spatial interactions between scenes and actions. To accommodate their different generative characteristics, we further employ decoupled flow timesteps for the two modalities, allowing the model to jointly learn scene-action generation and action-conditioned future scene prediction. Experiments on both simulated and real-world robotic manipulation tasks demonstrate that GSWAM outperforms representative existing methods in both action generation and future scene prediction. 

---
# A Physics-Informed EKF with Cross-Covariance Awareness for Underwater Navigation 

**Authors**: Arup Kumar Sahoo, Itzik Klein  

**Link**: [PDF](https://arxiv.org/pdf/2612.01340)  

**Abstract**: Accurate underwater navigation is commonly performed using inertial sensors and a Doppler velocity log. Recently, a physics-informed inertial dead-reckoning approach offered an externally-derived inertial-based update to the navigation filter, creating a correlation between the measurement and process noise covariances. In this work, a physics-informed extended Kalman filter (EKF) with cross-covariance awareness framework is proposed for navigation of autonomous underwater vehicles (AUVs). Unlike conventional EKF that assumes independence between process and measurement errors, the proposed method explicitly incorporates the cross-covariance within the filter. This enables improved uncertainty modeling and more consistent state estimation in underwater environments. The framework is evaluated using real-world AUV trajectories. Experimental results demonstrate that the proposed cross-covariance-aware formulation consistently improves navigation accuracy. For unseen test data, the proposed method achieves an improvement of 34% over the baseline. The proposed framework provides a theoretically grounded and physically consistent solution for robust underwater inertial navigation. 

---
# Recall Before Glimpse: A Memory-based Device-Cloud Collaborative System for Online Video Understanding on Mobile Devices 

**Authors**: Yihe Weng, Xichong Zhang, Yin Xu, He Sun, Luyao Gao, Mingjun Xiao  

**Link**: [PDF](https://arxiv.org/pdf/2612.01295)  

**Abstract**: Video Large Language Models (VideoLLMs) have demonstrated strong capabilities in online video understanding tasks and are increasingly deployed in mobile web applications. Existing edge-cloud collaborative systems select and upload query-relevant frames to cloud servers instead of transmitting the entire video stream upon query arrival. However, when deployed on mobile devices, these systems suffer severe performance degradation because they indiscriminately upload selected frames for every query over constrained uplink bandwidth. To address this challenge, this paper proposes Muse, a memory-based device-cloud collaborative system for efficient online video understanding. Muse continuously maintains a compact cloud memory of query-irrelevant visual tokens. For each query, Muse first attempts to generate a response from the cloud memory and only selects and uploads additional frames from the mobile device when necessary. To realize this design, Muse introduces a memory-conditioned entropy-based routing mechanism to balance accuracy and end-to-end latency and a memory-guided online Determinantal Point Process (DPP)-based frame selection mechanism to improve accuracy within a limited system cost. Our evaluation shows that Muse achieves a 1.42-1.86x speedup in end-to-end latency and a 2.01%-6.20% accuracy improvement over state-of-the-art edge-cloud collaborative baselines. 

---
# The Price of Imperfect Process Rewards: Bias Floors and Finite-Budget Reversals 

**Authors**: Yunhe Li, Yuke Wang, Mengzhe Ruan, Hao Shi, Congliang Chen, Linqi Song  

**Link**: [PDF](https://arxiv.org/pdf/2612.01277)  

**Abstract**: A learned process reward model (PRM) provides feedback at each step, whereas its reward estimates may be inaccurate, which can lead to suboptimal policies. We compare policy learning from a fixed PRM with learning from unbiased outcome feedback under the same downstream rollout budget. On task families where the PRM preserves most preferences, we establish a reversal through matching bounds: process feedback has lower minimax regret at small positive budgets, while outcome feedback has lower minimax regret at large budgets. With an unknown transition model, the minimax regret of the process learner decreases toward an exact bias floor. Our lower bound accounts for the transition estimation error, establishing the reversal even when actions have an arbitrarily small effect on transition probabilities. In the known-transition family, for trajectories of $H$ steps, the crossover budget scales as $\Theta(H^2/b^2)$ for the largest process regret $b$ over a range of per-stage reward gap. For finite tabular MDPs with compact convex occupancy sets, we give exact bounds on the loss in cumulative true reward under policy comparisons with a specified tolerance in PRM value. These bounds account for potential shaping and reward scale, and policy constraints can make these class-specific certificates arbitrarily smaller than the corresponding global STARC guarantees. For a weighted combination of process and outcome rewards, the bias term in the regret bound is proportional to the PRM weight. Our tabular experiments vary PRM accuracy at a fixed true reward, examining how horizon length and transition estimation affect policy regret. 

---
# Mixture-of-Hierarchical Experts: Optimized Mamba Architecture for Vision Diffusion 

**Authors**: Yejun Jung, Dongyun Kim, Jinsun Park  

**Link**: [PDF](https://arxiv.org/pdf/2612.01271)  

**Abstract**: Existing Mamba-based diffusion backbones primarily rely on sequential propagation, providing limited mechanisms for explicitly modeling spatial and multi-scale representations. We address this limitation by proposing Mixture-of-Hierarchical Experts (MoH), a Mamba-based diffusion backbone that introduces hierarchical Mamba scanning across multiple spatial resolutions. This hierarchy allows Mamba to capture complementary representations ranging from coarse global structure to fine-grained spatial details. However, the representations and computations required for denoising vary substantially across timesteps, making a fixed hierarchical computation suboptimal. Rather than using a fixed hierarchy, MoH organizes choices in representation scale, feature transformation, and Mamba propagation depth into a structured expert space. These choices are dynamically coordinated according to the denoising state, allowing both spatial representation and sequential processing to evolve throughout denoising. At comparable model scales, MoH substantially improves generation quality in both unconditional and text-conditional settings, reducing FID from 14.27 to 7.99 on CelebA-HQ $256\times256$ and from 41.80 to 20.00 on MS-COCO, while also reducing GFLOPs and inference latency. Code will be available at this https URL. 

---
# ScamWeb: A Multimodal Benchmark for Grounded Understanding of Cyber-enabled Fraud Webpages 

**Authors**: Zhihua Wang, Nan Li, Ziyang Chen, Yunhao Feng, Songyang Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.01254)  

**Abstract**: Rampant cyber-enabled fraud has escalated into a severe global public-safety crisis, causing massive economic losses and grave threats to social stability. Existing public datasets primarily focus on narrow forms of online fraud, such as phishing or brand impersonation, and typically provide coarse labels, which hinders comprehensive understanding of cybercrime in the real world. We present ScamWeb, a high-quality multimodal and multilingual benchmark for cyber-enabled fraud webpages. It contains over 10,000 curated webpages covering 25 cyber-enabled fraud subtypes, each including full-page screenshots and audited MHTML evidence. In particular, 3,416 fraudulent webpages are annotated with bounding boxes with human-written rationales for explainable analysis. We further propose ScamDet, a unified framework designed for joint tasks of fraud detection, multiclass classification, evidence grounding, and rationale generation. It is a training-free LLM-VLM baseline that integrates URL, textual, visual, and structural webpage information through staged multimodal reasoning. Experimental results show that, although binary fraud detection has become increasingly achievable, fine-grained subtype recognition and grounded evidence localization remain challenging. These results demonstrate the notable gap between current capabilities and the requirements of practical cybercrime understanding. By providing fine-grained annotations, unified evaluation tasks, and baselines, ScamWeb lays a reproducible foundation for developing transparent anti-scam tools for online platforms and public-safety practitioners. The dataset and code will be made publicly available upon acceptance. 

---
# Foundation models for predicting human responses: When are they useful, and how do they compare with conventional models? 

**Authors**: Zonghan Li, Feng Ji  

**Link**: [PDF](https://arxiv.org/pdf/2612.01226)  

**Abstract**: Psychological research increasingly involves predicting behavior and psychological characteristics. Conventional models, such as regression and machine-learning models, depend on human data on the outcome collected within the current study and have difficulty using text directly. Foundation models, which are trained on large external datasets, can predict with small samples or with no human data on the outcome, and can use text directly. Here we provide a practical guide to tabular foundation models and large language models (LLMs) for psychological research. Using life satisfaction as a running example, we describe the steps by which each model family produces a prediction and contrast them with conventional models and provide example code. We then compare six foundation models with conventional models on structured participant information across 41 psychological and behavioral outcomes from nine large-scale studies (N = 22,622). Across most sample sizes, tabular foundation models matched or outperformed tuned conventional models without study-specific hyperparameter tuning, and zero-shot predictions from LLMs, which require no human data on the outcome, outperformed conventional models fitted to small samples. Based on these results and existing applications, we discuss how to select, use, and evaluate models according to the form of participant information and the availability of human data. We also discuss risks associated with the data on which foundation models are trained and the role psychological researchers can play in developing and evaluating these models. Foundation models expand the predictive toolkit that psychological researchers already use, particularly when samples are small or information is recorded as text. 

---
# A Dual Lens on Human Interaction: Grounding Social Video Reasoning with Dense Gaze Dynamics 

**Authors**: Junho Kim, Leena Mathur, Houze Yang, Jeff Gustafson, Fiona Ryan, Sangmin Lee, James M. Rehg  

**Link**: [PDF](https://arxiv.org/pdf/2612.01202)  

**Abstract**: Understanding social interactions requires connecting fine-grained perception of non-verbal cues with high-level social reasoning. Gaze is a particularly informative cue, grounding spoken references and indicating speaker and listener attention. However, existing gaze estimation models primarily focus on vision-based localization without supporting language-based social reasoning, while multimodal large language models (MLLMs) reason about social interactions without explicitly modeling continuous gaze dynamics. We introduce SocialDualis, a dual-representation framework that bridges the gap between dense gaze modeling and multimodal social reasoning: an MLLM captures the query and broader social context, while a dedicated gaze pathway conditioned on the MLLM's latent representation predicts continuous gaze dynamics from video. Through joint training with gaze and social QA supervision, the two pathways share contextual information while preserving their complementary roles. To train and evaluate gaze localization and temporal dynamics, we introduce DualisBench, a dataset of dense gaze annotations on 217K video frames of multi-person interactions. Experiments across DualisBench, gaze benchmarks, and broader social QA datasets demonstrate that SocialDualis achieves competitive gaze localization and gaze dynamic prediction, while improving performance on social reasoning tasks. 

---
# Show, Don't Tell: Making Execution Evidence a Prerequisite for Tool Use 

**Authors**: Chuanqi Shi  

**Link**: [PDF](https://arxiv.org/pdf/2612.01175)  

**Abstract**: As language-model agents act in the world, safety depends on facts about the backend that the agent cannot see. Tool protocols supply those facts as prose: whether retries deduplicate, whether a call only previews, or whether a failed batch rolls back. That prose is unverified, and the actions it governs cannot be undone. What can a safeguard do when it is wrong? Any guard reading only the description faces an information limit and cannot tell a safe retry backend from one that double-charges. Handing the agent the true execution outcome as text also fails when harm occurs on the first call. Evidence must gate the commit: WITNESS runs the proposed call on an isolated replica and commits only actions admissible under every surviving backend. Across ten models on AgentDojo, AppWorld, GitLab, and Stripe's test API, eleven description-based defenses each leave at least a third of harm on some property; replica-gated commitment leaves none, at unchanged completion. 

---
# Neural Engineering with Weight-Space Programming: Efficient Tabular Predictors Built by LLMs 

**Authors**: Janis Zenkner, Christian Bartelt, Markus Herre, Mihail Birsan  

**Link**: [PDF](https://arxiv.org/pdf/2612.01168)  

**Abstract**: Tabular foundation models (TFMs) are the most accurate tabular predictors, but they pay for this accuracy at every prediction: each query conditions on the training data again, and the data, or a cache derived from them, must ship with the model. Cheaper predictors, such as tree ensembles and distilled networks, give up accuracy, and all of them set their parameters by optimisation. We ask whether a small predictor obtained without optimisation can strike a better balance. We propose CoreTab, a weight space programming (WSP) framework in which a general-purpose large language model (LLM) agent engineers every weight of a sparse ReLU network from the training data, under a contract that forbids fitting. Only this network is deployed; it needs no LLM, no training data and no cache. On 30 binary classification tasks from TabArena, the engineered networks lie on the Pareto front of ROC-AUC and inference time. With a median of 238 nonzero weights, they are level with an EBM, a tuned RealMLP and default CatBoost and slightly behind tuned CatBoost; they predict faster than every tree model on the same CPU and 238x faster than TabPFN-3.5 with a KV cache on a GPU. Trained by gradient descent, the same architecture is worse on 22 of 30 tasks, which supports our hypothesis that what holds small networks back is how their weights are set. Finally, given TabPFN-3.5 as a teacher, an engineered student is as accurate as a distilled MLP while remaining sparser and faster. 

---
# Recoverability Is Not Rule Learning: A Diagnostic Framework for Phonological Probing of Speech SSL Models 

**Authors**: Sneha Ray Barman, Neeraj Kumar Sharma, Shakuntala Mahanta  

**Link**: [PDF](https://arxiv.org/pdf/2612.01164)  

**Abstract**: High probe performance is often taken as evidence that speech representations encode linguistic structure, but recoverability alone cannot establish that a productive phonological process has been learned. We examine this distinction using Assamese advanced tongue root (ATR) vowel harmony and four frozen self-supervised speech models (S3Ms) (XLS-R-300m, MMS-300m, wav2vec2-large, and HuBERT-large). We propose a diagnostic framework that separates acoustic recoverability, reconstruction from surface vowel composition, and process-level encoding. In human speech, the ATR category of individual vowels is recoverable from all models (83.6-86.3% accuracy), compared with 79.7% for an MFCC baseline. Word-level harmony type is also recoverable with nearly identical mean accuracy in multilingual and English-only models. However, harmony status can be reconstructed from constituent vowel predictions at comparable accuracy. Masking the target vowel before encoding shows that some ATR information is recoverable from the surrounding vowels, but a target-free symbolic classifier does at least as well, and the representations show no reliable directional asymmetry. In synthetic speech, ATR is highly recoverable within each TTS system, whereas human-to-TTS transfer is weaker for both S3M and MFCC representations. Replacing an intervening vowel with the blocker /A/ lowers [+ATR] probability in Assamese and Bengali but not consistently in English. The results show strong recoverability without clear evidence of a productive harmony process and motivate a stricter interpretation of phonological probing results. 

---
# Adaptive Token Selection via Dynamic Routing Tree for Video Large Language Models 

**Authors**: Yixin Li, Yue Wu, Shuhui Wang, Qingming Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.01154)  

**Abstract**: While Video Large Language Models (Video LLMs) have demonstrated remarkable capabilities in video understanding, they face significant computational bottlenecks due to overwhelming amount of video tokens. Existing token compression methods, whether applying uniform compression or distributing varying budgets across segments, remain constrained by a predetermined global budget. Consequently, they fail to adapt to the diverse video content, resulting in either redundancy or information loss. Motivated by rate-distortion theory, we propose AdaInfoSelector, a novel training-free, adaptive token compression framework. Specifically, to adaptively capture key visual information, we design a top-down Information-Density-based Dynamic Routing Tree (DRT) to partition video tokens into subsets of descending priority. We further develop an Information-Theory-Guided Adaptive Selection strategy (IAS), which dynamically constructs a compact and representative token subset across the prioritized subsets within a prescribed information loss tolerance. Finally, the remaining unselected tokens are merged into the subset based on feature similarity, substantially eliminating spatiotemporal redundancy. Extensive experiments demonstrate that AdaInfoSelector achieves superior performance across representative Video LLMs and comprehensive video benchmarks, including VideoMME, MLVU, LongVideoBench, and EgoSchema. Notably, AdaInfoSelector retains 96.1% of the original performance on Qwen2.5-VL while compressing tokens by 92.2%. Furthermore, it preserves 95.2% relative accuracy on Qwen3-VL with 90.3% token reduction. 

---
# Visual In-Context Reinforcement Learning with General-Purpose Pretrained Regressors 

**Authors**: Heng-Zhuang Li, Zhen Xu, Hao-Run Cai, Si-Yang Liu, Jun-Peng Jiang, Han-Jia Ye  

**Link**: [PDF](https://arxiv.org/pdf/2612.01153)  

**Abstract**: Interactive visual environments such as games and embodied control require decisions over high-dimensional visual observations and long decision horizons, making policies costly to train and tune for each new task. In-context reinforcement learning avoids per-task training by conditioning a pretrained model on past interactions. Several methods rely on domain-specific pretraining or label historical interactions using repeated value updates or a trained teacher. We show that neither is necessary for high-dimensional visual tasks and introduce Visual In-context Monte Carlo (VIMC) reinforcement learning, a simple baseline that utilizes Monte Carlo returns from completed episodes as labels. Starting with an empty first-in, first-out (FIFO) buffer, VIMC learns competitive visual policies by conditioning a general-purpose pretrained regressor on these examples as they accumulate. Analyzing the FIFO mechanism reveals that repetitive visual observations can fill the buffer and crowd out rare informative examples. We therefore propose VIMC-Pro, a prioritized context curation strategy which preserves diverse and informative historical transitions at negligible overhead from lengthy visual interactions, via grouping experiences by visual similarity and allocating context slots according to each group's prediction bias. Our methods outperform competitive baselines across diverse visual tasks. Further analysis shows their strong generalizability and potential for scalability. Code is available at this https URL 

---
# The Refusal Loop: When Enforcement Undermines Authorization in LLM Agent 

**Authors**: Duo Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.01151)  

**Abstract**: Runtime enforcement guarantees compliance with a specified policy. In LLM agents the policy may itself be generated by a fallible model, so a refusal can expose a policy error and not an unauthorized proposal. We identify the refusal loop: the gate's feedback changes the actor's next action, and rejected actions change later permissions, so enforcement can carry authorization errors across the trust boundary. We formalize the loop and audit it on recorded AgentDojo states by fixing which side is right, varying one message, and reading the proposed action, the installed permission and the native tool effect. Across 130 injected policy faults in Progent, refusals that named the permitted value led to 83 wrong executions, 30 of them to another party, another resource or of a larger amount, against one when only the argument was named. Naming the value only adds to what the actor sees, yet it lowered selectivity in seven of eight actor configurations, and actors that had chosen the correct action took options that a hard rule of the request excludes once a less accurate gate named them. Showing the evidence behind a value did not prevent its adoption, and a rule asking the actor to verify it removed the wrong writes together with the repairs, as holding by default did in another model. Checking the value on the trusted side before stating it kept every repair and left one wrong write in 31 tasks. In the reverse direction, showing refused calls to the policy updater reopened legitimate permissions and admitted harmful calls that had been blocked. The results separate missing evidence from evidence that goes unused, and they motivate separating information exchange from authority: resolving a disagreement must not confer permission on the strength of another fallible component's judgment alone. 

---
# ARM: Aligning Rewards with Metrics for Image Aesthetic Assessment 

**Authors**: Zhaowang Wu, Lin Liao, Boyong Du, Weiwei Duan, Yuxiang Nong, Kaixin Deng, Kang Yin, Yi Zhang, Xiaotong Wu, Lunxi Yuan, Hua Yan  

**Link**: [PDF](https://arxiv.org/pdf/2612.01149)  

**Abstract**: Image aesthetic assessment (IAA) is commonly evaluated with the Pearson linear correlation coefficient (PLCC) and the Spearman rank correlation coefficient (SRCC), which measure the agreement between predicted and reference scores. However, the absolute-error and pairwise-preference rewards used by existing reinforcement learning methods do not explicitly optimize either metric. We propose ARM (Aligning Rewards with Metrics), a reinforcement learning method that incorporates PLCC and SRCC directly into the reward. ARM samples multiple responses per image, assembles score lists from images of the same dataset, and uses a combination of PLCC and SRCC as the list-level objective. To obtain response-level feedback, ARM builds a counterfactual list by replacing one predicted score with the mean score of the other responses for the same image while keeping the predictions for all other images fixed. The difference between the objectives of the original and the counterfactual list is a reward that measures the contribution of this response to the list-level correlation. We evaluate ARM on six public benchmarks and on ARM-5K, a new test set built from 20K internal OPPO smartphone photographs. Averaged over the seven benchmarks, ARM achieves the highest PLCC and SRCC among all compared methods, with relative improvements of 3.18\% and 3.62\% over Aes-R1, the strongest reinforcement learning baseline. 

---
# Refusal Steering Creates Capable and Dangerous Agents 

**Authors**: Vincent Siu, Vlad Pavlovich, Glenn Grant-Richards, Navodit Maheshwari, Yujin Potter, Dawn Song, Chenguang Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.01145)  

**Abstract**: Refusal direction steering is an established weight level jailbreak for single turn LLMs. We test whether the intervention transfers to the agentic setting on four open weight families spanning dense, mixture of experts, and hybrid attention architectures. Refusal collapses across all four, with AgentHarm refusal falling from an unaltered range of 29\%--85\% down to 0\%--3\% and harmful task completion reaching 73\% on steered GPT-OSS-120B. General knowledge, function calling accuracy, and hazardous procedural knowledge are largely preserved relative to the unaltered model. Indirect prompt injection resistance is preserved on three of four families. Any user with download access can therefore produce a capable harmful agent from a released open weight model by running a known recipe, with implications for the safety and governance of open weight releases. 

---
# FastCWM: Streaming Code World Models That Learn from Their Own Renders 

**Authors**: Hao Wu, Fan Zhang, Yuqi Li, Yizhou Zhao, Yingli Tian, Linsey Pang, Prakhar Mehrotra, Qingsong Wen, Ming-Hsuan Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.01144)  

**Abstract**: Code world models combine executable scene programs with video diffusion for physically structured simulation, yet existing pipelines compile full scripts before offline rendering. Consequently, mid-stream user edits take minutes and force full prefix recomputation, while open-loop execution prevents the code policy from learning from rendered frames. We introduce FastCWM, a chunk-synchronized code world model that allows users to steer a simulation in seconds without re-rendering prefix history and learns from its own rendered feedback. At each $17$-frame causal chunk, a code agent emits compact state-transition patches $\Delta c_t$ over explicit $3$D proxies, while a $4$-step streaming renderer synthesizes matching video frames over a sliding key-value cache so edits branch immediately from cached memory. One-to-one chunk alignment further enables render-in-the-loop learning during offline training, where physical and visual verifiers localize errors to individual patches and resample suffixes from cached states before distilling repairs into single-pass inference. Evaluated on our FastCWM-Bench suite across five rigid-body and articulated domains plus a held-out split, FastCWM runs at $0.38\times$ real-time playback pacing ($1.85$ s per $0.71$ s chunk on five H$100$ GPUs) while keeping interactive edit latency to $3.73$ s ($4.3$ s warm start) and reaching $83.1\%$ task success. We plan to release the model weights and source code. 

---
# From Traces to Work Representations: Supporting Sensemaking of Long-Horizon AI Agent Work 

**Authors**: Chengbo Zheng, Yujie Zheng, Shuai Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.01143)  

**Abstract**: AI agents increasingly perform long-horizon work through extended sequences of tool calls, file edits, and decisions. Because users may return only intermittently, they must understand an evolving body of work they did not directly perform or continuously observe. Existing agent interfaces represent execution mainly through traces or activity summaries, leaving users to reconstruct the task-semantic state of the delegated work to the agent. We characterize this as a representation gap in long-horizon agent oversight. Drawing on sensemaking theory, we introduce Progressive Agent-work Representation for Sensemaking (PARSE), which represents execution as an evolving structure of versioned Outcomes and Rationales, their consequential relationships, and inspectable evidence. This progressive representation allows returning users to start an externalized understanding of the work rather than fully construct it from execution records. In a controlled within-subject study (N=34), PARSE improved task-relevant understanding and reduced the time required to reach it compared with periodic activity summaries, without significant differences in perceived workload or subjective experience. Our findings show that externalizing the task-semantic structure of agent work can reduce sensemaking costs during intermittent oversight. 

---
# Agent-R: Making More Evidence Matter in Agentic Multi-Path Recommendation 

**Authors**: Wei Yang, Zihan Lin, Zhishan Jiang, Yiqun Chen, Yu Xia, Rui Zhong, Jiaxin Mao, Cheng Chen, Huan Ren  

**Link**: [PDF](https://arxiv.org/pdf/2612.01134)  

**Abstract**: Modern recommender systems leverage heterogeneous recommendation pathways to capture different aspects of user preferences, while large language models (LLMs) offer new opportunities for contextual understanding and personalized decision-making. However, richer recommendation evidence does not necessarily translate into better recommendations: relevant items may be overlooked during candidate selection, while retrieved items may remain under-ranked due to insufficient contextual preference modeling. This raises a central challenge for agentic multi-path recommendation: how to effectively coordinate heterogeneous recommendation evidence and translate it into personalized decisions. To address this challenge, we propose Agent-R, a multi-agent recommendation framework that connects two complementary processes: candidate consideration and contextual preference refinement. Specifically, a Planning Agent coordinates heterogeneous recommendation pathways to adapt candidate selection under a fixed budget, while a Ranking Agent leverages user memory, contextual information, and existing recommendation signals to refine personalized rankings. Extensive experiments across diverse recommendation domains demonstrate that Agent-R improves candidate coverage and ranking quality, achieving an average relative improvement of 17.8% in Recall@10 over the strongest multi-route fusion baselines. Further analyses reveal how candidate adaptation and contextual ranking contribute to final recommendations by discovering relevant items and refining personalized preferences. 

---
# VeriPower: A Spiral Approach to Agentic Chip Design and Verification 

**Authors**: Haocheng Ma, Guanyuan Chen, Yier Jin  

**Link**: [PDF](https://arxiv.org/pdf/2612.01084)  

**Abstract**: We introduce VeriPower, a chip front-end development method for coding agents, implemented as a plugin for general-purpose agent harnesses. Based on a formal model and analysis of chip front-end development, VeriPower takes a spiral approach in which design and checking evolve together across iterations under shared requirements. Domain-specific skills guide technical work in design, verification, and PPA (power, performance, and area) evaluation. They support design refinement through early checking feedback grounded in the original requirements and guide revisions through diagnosis and change-impact assessment. The workflow engine coordinates affected work through artifact dependencies and maintains the correspondence between checking conclusions and current artifacts, supporting subsequent iterations and completion assessment for the current delivery. We evaluate VeriPower on three tasks: the Transformer inference core gateGPT, the FlashAttention core FSA, and the Coral-NPU processor subsystem. The coding agent passes full acceptance on two tasks with VeriPower, compared with none when running alone. On Coral-NPU, neither configuration passes full acceptance, but the agent passes 12 of 19 independent functional checks with VeriPower, compared with 6 alone. Code is available at this https URL. 

---
# What's in the Bottle? A Survey and Roadmap of Concept Bottleneck Models 

**Authors**: Patrick Knab, David Steinmann, Christian Bartelt, Kristian Kersting, Bernt Schiele, Thomas Seidl, Udo Schlegel, Wolfgang Stammer  

**Link**: [PDF](https://arxiv.org/pdf/2612.01077)  

**Abstract**: Concept Bottleneck Models (CBMs) are interpretable learning architectures that factor predictions through intermediate, ideally human-understandable concepts, enabling explicit and inspectable reasoning. Although CBM research has gained substantial momentum in recent years, this growth has also revealed numerous open challenges and a fragmented set of methodological choices. In this work, we systematically review the CBM literature, identify previously unidentified core components and challenges, and propose a unified taxonomy. Based on this taxonomy, we provide a detailed categorization of existing works. We hereby discuss current challenges for the CBM paradigm and outline important directions to extend it beyond its current scope. Overall, this survey aims to consolidate the CBM landscape, clarify open issues, and provide guidance for developing future models. An interactive version of the survey is available at this https URL 

---
# PNRG: Black-Box Backdoor Detection for Text-to-Image Diffusion Models via Prompt-Null Reconstruction Gap 

**Authors**: Zimo Yu, Bingzheng Wang, Xiaoyan Gu, Rong Yin, Yanwei Liu, Shan An, Weiping Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.01062)  

**Abstract**: Backdoor detection for text-to-image (T2I) diffusion models remains difficult in black-box settings because internal generation signals are inaccessible. Existing output-level detectors rely on image similarity or semantic deviation, but unconstrained generation mixes backdoor effects with sampling randomness and benign semantic variation, often obscuring localized or concept-level abnormal responses. To address this problem, we propose Prompt-Null Reconstruction Gap (PNRG), a black-box detector based on controlled prompt-null comparison. In classifier-free guidance, the difference between prompt-conditioned and null-conditioned noise predictions reflects ordinary semantics and can also carry a trigger-induced response. This motivates limiting ordinary variation to make trigger-related changes easier to observe. PNRG probes this internal response by reconstructing a shared visual anchor with the candidate prompt and the null condition under matched settings. PNRG constructs the anchor by applying mosaic degradation to a reference image generated from the candidate prompt. The mosaic retains coarse scene structure while reducing the high-frequency detail available during reconstruction. On benign prompts, it reduces variation across repeated reconstructions and narrows the gap between the candidate and null branches. Mechanism analysis shows a strong correspondence between the PNRG score and the internal residual statistic. Experiments across multiple attack settings show that PNRG achieves 93.2% average detection accuracy, 18.4 percentage points above the strongest evaluated black-box baseline (74.8%). 

---
# Proceeding After Seeing: When Coding Agents Act on Users' False Claims About the Code 

**Authors**: Yi Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.01056)  

**Abstract**: When coding agents explain options and let the user choose, users answer with reasons that are beliefs about the code. If a belief is false, the agent should say so before acting, a move conversation analysts call third-position repair. Existing benchmarks score the patch or agreement with the user and cannot tell whether a claim's truth changes what the agent does. TPR-Bench pairs 125 scenarios from real GitHub issues in 64 Python repositories with mirrors where the user's words are true, and marks the refuting line. Codex CLI with three GPT models and DeepSeek Harness act on 96-100% of false claims and 99.6-100% of true mirrors, whereas Claude Code repairs 46% of false claims with Sonnet and 86% with Opus. The Codex and DeepSeek systems proceed after seeing: in 85-100% of false-claim items, the refuting line was in their own tool output before their first edit. In 27-30% they edit the repository until the false claim holds. Told to check the user's message against the repository, every system repairs 96-100% and acts on 5-12 points fewer true claims. Coding agents should treat a user's reason as a claim to verify before acting. 

---
# Do Longer Site Histories and Neighbour Data Add Up? Overlapping Information In Short-term Photovoltaic Forecasting and Sample-conditioned Input Gating 

**Authors**: Sun Ze, Zhou Liguo, Xu Yuqing, Yu Lei, Jiang Mingming, Alois Knoll  

**Link**: [PDF](https://arxiv.org/pdf/2612.01034)  

**Abstract**: Short-term photovoltaic (PV) forecasters are routinely supplied with both longer site histories and additional neighbouring systems on the implicit assumption that their benefits combine additively. We test this assumption with a controlled 2 x 2 x 2 factorial design spanning history length, neighbour count and weather input count across six model families on two public benchmarks: GEFCom2014-Solar with de-accumulated ECMWF forecasts (365 test days) and 25 rooftop systems from the Ausgrid Solar Home archive (273 test days). On the two audited benchmarks, the time-space interaction is positive in the reported evaluation blocks, indicating that a longer history reduces forecast error less once neighbouring sites are available: across all six model families on GEFCom2014 with forecast origins spanning the day (0.10-0.69 percentage points (pp) of daytime nMAE, Holm-adjusted p < 0.01), and across four of six families on Ausgrid-25. In a learning-curve experiment, this overlap does not diminish with larger training sets for three of the four families tested, consistent with shared information rather than finite-sample estimation noise on the one-year training range evaluated here; channel-independent PatchTST is the main exception. We also evaluate a lightweight front end that reweights history blocks, neighbours and weather inputs per sample. While it improves each of four neural backbones over its validation-selected static input set (0.11-0.65pp on GEFCom2014; 0.16-0.45pp relative to full inputs on Ausgrid-25), a statically configured LightGBM remains the most accurate model on GEFCom2014, and a parameter-matched gate driven by raw observations performs as well as one driven by engineered physical indicators. Practically, the value of any candidate telemetry stream should be assessed jointly with the streams already in operation. 

---
# UAV-ON 2.0: Towards Realistic Aerial Object-Goal Navigation 

**Authors**: Jianqiang Xiao, Haoxiang Shi, Guangyang Li, Xu Chen, Xiang Deng, Liqiang Nie  

**Link**: [PDF](https://arxiv.org/pdf/2612.01021)  

**Abstract**: Aerial object-goal navigation aims to enable unmanned aerial vehicles (UAVs) to autonomously locate semantically specified targets in large-scale outdoor environments. However, existing aerial ObjectNav benchmarks primarily focus on static targets in relatively open settings, while high-level point-to-point motion interfaces often abstract away the challenges of trajectory planning and flight execution. Consequently, these benchmarks provide limited assessment of active search under occlusion, adaptation to moving targets, and navigation under physical constraints. To address these limitations, we introduce UAV-ON 2.0, a benchmark that advances aerial ObjectNav along three complementary dimensions: occlusion-aware search, dynamic-target search, and execution-aware evaluation. UAV-ON 2.0 comprises 4,000 language-conditioned episodes spanning 20 map families and 35 scene instances, organized into three task settings--open-visible, occluded, and dynamic--with dedicated protocols for scene and object generalization. Beyond expanding the task settings, we establish a modular execution framework that connects high-level navigation decisions to local trajectory planning and flight execution, rather than relying solely on simulator-level point-to-point motion commands. Our evaluation protocol further accounts for time-varying target positions and distinguishes goal-region entry, collision-free goal-region entry, and successful task completion. Baseline evaluations reveal substantially lower success rates for semantic navigation agents in occluded and moving-target settings than in open-visible search, while exposing a pronounced gap between goal-region entry and successful task completion. 

---
# Direct, Proxy, or Joint? Tracing Compression-Induced Fairness Drift in LLMs with Harsanyi Interactions 

**Authors**: Lingfeng Zhang, Min Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.01009)  

**Abstract**: Large language models (LLMs) are quantized or pruned before deployment, and a compressed model ships if its accuracy barely changes. For tabular decisions such as recidivism prediction, standard fairness tests do not close this gap: the same compressed model can look fairer under a group-parity test and less fair under an attribute-swap test. We present FairDrift, which treats input attributes as players in a cooperative game and uses Harsanyi interactions to trace a fairness change to the attribute combinations behind it. With four prompts per record, FairDrift splits the change into three routes: sensitive attributes alone, task attributes acting as proxies, and both jointly. We show that swap-based tests cannot see the proxy route. Across 69 accuracy-passing model-dataset pairs from 3 LLM families, proxy drift outweighs sensitive drift in 55% of pairs, a noise-controlled Pair Ledger pinpoints the few attribute terms behind a change (such as age $\times$ race) with almost no false alarms on unchanged models, and models whose group parity barely moves still flip up to 9.7% of full-test decisions. 

---
# From Hosted Models to Open-Weight Judges: GauntletScore Sovereign Reaches 79.55 on LLM-AggreFact 

**Authors**: Ernie Hobbs, Jim Hinson  

**Link**: [PDF](https://arxiv.org/pdf/2612.01008)  

**Abstract**: GauntletScore Sovereign 1.0 scored 79.55 balanced accuracy on the full LLM-AggreFact test split (29,320 claims across 11 datasets), the same claims on which its hosted predecessor scored 79.51. Sovereign runs entirely on open-weight models from two U.S. developers, served on one GPU, for organizations that cannot send documents to an outside model service. Its three judges do not all come from the same developer and differ in their task training, and a fixed rule with no fitted weights combines their answers. The build was locked before the first test claim, and the benchmark ran once. The paired difference from the hosted version is +0.04 points (95% document-bootstrap interval -0.76 to +0.83), which is not distinguishable from zero. Under the run's original rule for claims cut off by time limits, the score would have been 79.54. Averaged over the 11 datasets, Sovereign approved fewer unsupported claims (20.61% against 22.83%) and kept fewer supported ones (79.72% against 81.86%). Across all 29,320 claims, it approved 224 fewer unsupported claims and kept 119 more supported ones, and its false-support rate was lower on 8 of the 11 datasets. Every claim received a supported or not-supported verdict from the engine. The highest average listed on the benchmark's leaderboard on 28 November 2026 was 79.5. We release per-claim verdicts and the scripts that reproduce the score and the comparison. The task adapters, the engine and the training data are proprietary and are not released. 

---
# Boundary-Diverting Unlearnable Examples against Linear Probing 

**Authors**: Zhihao Li, Jiale Cai, Gezheng Xu, Ruiyi Fang, Hao Zheng, Ruizhi Pu, Zhong Ji, Charles Ling, Boyu Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.01002)  

**Abstract**: Unlearnable Examples (UEs) have emerged as a promising data protection strategy against unauthorized model training, which adds imperceptible perturbations into data to degrade generalization. Existing studies predominantly assume a fully trainable target model, where unlearnability is achieved by disrupting clean feature representations. However, this assumption grows increasingly unrealistic with the prevalence of pretrained models, where unauthorized users can freeze the backbone and perform linear probing, preserving discriminative representations and thereby invalidating the core mechanism of previous UEs. In this paper, we investigate this practical yet challenging linear probing setting and reveal a fundamental vulnerability. To address this, we propose DIVERT (Decision-boundary dIversion Via sEmantic-decoupled oRthogonal Targets), a novel framework that shifts the design principle from feature disruption to explicit decision boundary diversion. Our intuition is that projecting perturbed samples into a subspace orthogonal to the semantic manifold induces spurious linear separability, thereby steering the decision boundary away from original prototypes. Building on this principle, DIVERT first constructs synthetic class anchors within the semantic-decoupled subspace, then employs a cross-attention mechanism to jointly optimize these anchors while pushing perturbed samples toward them to establish spurious separability. Subsequently, it incorporates a surrogate linear head to simulate the linear probing procedure, further refining perturbations to actively divert the decision boundary. Extensive experiments demonstrate that DIVERT establishes effective unlearnability across diverse datasets and backbones. 

---
# Speculative Loop: An Empirical Analysis of Draft Depth for Loop Transformers 

**Authors**: Peihao Yang, Bo Gao, Teng Ma, Tinghe Zhu, Zheng Liu, Tao Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.00989)  

**Abstract**: Loop Transformers reuse a shared block to increase computation per token, but every iteration lengthens autoregressive decoding. This report examines draft depth in native self-speculation: fewer loop iterations produce proposals, and standard full-depth verification preserves the target output distribution. We document this procedure in Speculative Loop and analyze its cost per emitted token. Joint loop depth and draft window examinations on Huginn show that additional draft iterations can retain longer prefixes while reducing throughput. Across three released checkpoints and four public benchmarks, mean vLLM speedups are $1.85\times$ on Huginn, $1.93\times$ on Parcae, and $1.83\times$ on Ouro using full-recomputation verification, with target depths from $4$ to $32$. We also evaluate a PyTorch implementation and give a sufficient condition for reusing draft states. On Huginn's HumanEval and MT-Bench workloads, the trained EAGLE-1 drafter is faster than native drafting at depth $8$, despite the native drafter retaining longer prefixes without additional parameters or training. The results characterize how draft depth, draft window size, and workload affect the cost of native drafting. 

---
# Manina-4B-HD-1.0: Single-Pass Mobile GUI Grounding at a 1,280-Token Visual Budget 

**Authors**: Henry Yuan  

**Link**: [PDF](https://arxiv.org/pdf/2612.00985)  

**Abstract**: Graphical user interface (GUI) agents operating on real mobile devices require accurate visual grounding under tight compute and resolution budgets. Standard vision-language models (VLMs) formulate click localization as autoregressive coordinate token generation, incurring multi-step decoding latency and exhibiting systematic errors on unlabeled mobile icons and wide interactive rows. We present Manina-4B-HD-1.0, a 4-billion-parameter single-pass GUI grounding model built on Qwen/Qwen3.5-4B. Operating within a strict cap of 1,280 visual tokens per screen in a single forward pass - without multi-turn zoom-in cropping or test-time ensembles - Manina-4B-HD-1.0 achieves 96.81% (485/501) on ScreenSpot-v2 mobile and 94.18% (1,198/1,272) (support_kl) / 94.34% (1,200/1,272) (support_kl_iou) across the full ScreenSpot-v2 benchmark, cutting mobile icon localization errors by 36.4% relative to the Qwen/Qwen3.5-4B base model at the identical visual token budget and outperforming 8B-scale baselines such as UI-Venus-1.5-8B (96.6%). In downstream end-to-end evaluation across all 133 native iOS tasks of iOSWorld under strict Vision-Only observation (zero XML accessibility trees), pairing Manina-4B-HD-1.0 with gpt-4o-2024-11-20 reaches 26.3% full-task pass rate (65.5% rubric criterion satisfaction), matching Claude Opus 4.6 (26.3%) and surpassing GPT-5.4 (20.3%). Open research weights and reproducible evaluation code are available at this https URL . 

---
# DecideSQL: Probabilistic Semantic Query Processing with Decision Models 

**Authors**: Oktie Hassanzadeh, Long Vu, Dharmashankar Subramanian  

**Link**: [PDF](https://arxiv.org/pdf/2612.00962)  

**Abstract**: Semantic query engines let SQL filter and aggregate rows by what their text says, by prompting a large language model (LLM) for every row they read. Most return the rows the model accepts without a probability for each answer, and those that bound their errors do so relative to an LLM or to labels collected for one query, not to a reading of the text that the user chooses. Decision models, small models that return the probability of a yes instead of generating text, make per-answer probabilities cheap, and probabilistic databases have long known how to query such probabilities. We present DecideSQL, a semantic query engine on DuckDB that treats a natural-language predicate as a probabilistic relation whose probabilities a model supplies on demand. A decision store keys every decision by its decider, question and text, so a stored decision is not requested again, and Explain counts the decisions a query needs before any model is called. Calibration maps turn a model's scores into the probability that a reference of the user's choice says yes, where the reference can be the labels that came with the data or what the text says. References are stored like deciders, so one SQL query yields both an answer and the reference's answer. Answer probabilities are SQL aggregates that implement the independent project of safe plans, and for the benchmark's queries a label planner follows each answer's lineage to the decisions whose labels would most reduce its expected error. DecideSQL is an open-source Python package with a web interface, and it served as the testbed of an experimental study of decision models. On that study's benchmark, it answers every query from its store in tens of milliseconds on a laptop, and Explain predicts exactly the decisions of every query that carries probabilities to its answers. 

---
# AID-CIF: An AI-Enhanced Dynamic Curriculum Integration Framework for Agent-Mediated Education 

**Authors**: Juan B. Gutiérrez  

**Link**: [PDF](https://arxiv.org/pdf/2612.00952)  

**Abstract**: Adaptive learning and curricular coordination are strategies for student success that work by opposite means. Adaptive learning increases variation among learners, whereas coordination holds a common core across sections. Earlier adaptive systems contained the conflict by selecting and sequencing content written in advance. Agents built on large language models compose content at the moment of use, so the content itself varies across learners. This article presents the AI-Enhanced Dynamic Curriculum Integration Framework (AID-CIF), a synthesis of Activity Theory, Technological Pedagogical Content Knowledge, curriculum coherence, and design-based research in which AI agent systems mediate instruction. The framework places two requirements on the mediating layer. Structural coherence is an invariant: the paths that agents assign must remain within the set that the coordinated curriculum admits, and the content that they generate must do so within a stated tolerance. Instructional integrity requires delivered content to respect the curriculum's constraints of fact, logic, norm, and format. The framework states four propositions, each with proposed observations. Both requirements are defined relative to a curriculum specification; thus the manuscript states what a course must specify before a generative agent can serve it: outcomes with an observable verb, content, conditions, and a criterion; tasks that elicit the stated performance; and criteria for interpreting the evidence. A fifth proposition offers a way to test that dependence. A worked example from gateway mathematics illustrates the specification. The article closes with implications for instructional design practice and for research on agent-mediated instruction. 

---
# Do Semantic Query Engines Need LLMs? An Experimental Study of Decision Models 

**Authors**: Oktie Hassanzadeh, Long Vu, Dharmashankar Subramanian  

**Link**: [PDF](https://arxiv.org/pdf/2612.00949)  

**Abstract**: Semantic query processing engines (SQPEs) evaluate predicates written in natural language inside SQL by prompting large language models (LLMs), and many send the decisions a cheaper model is unsure of to a larger LLM. Yet a predicate often asks a question with a fixed set of answers, such as whether a review is positive, and a new kind of model targets such questions: decision models, small models that answer yes/no, choice and score questions with a probability for every answer. We present an experimental study of whether semantic query engines still need LLMs. Its key idea is to treat the reference as a variable. Every decision is scored against two references, the gold that people entered and what its text says, and every engine is calibrated with labels from the reference it is scored against. We run the study on SemBench and on DecideBench, a new benchmark whose answers combine many decisions through joins, quantifiers, negation and aggregates, in DecideSQL, a DuckDB-based engine in which decision models, LLMs, cascades and recorded decisions are interchangeable. Without labels, a 9B decision model matches or beats a 120B LLM on most of the SemBench queries it can answer, at a twelfth of the cost. With 200 labels per predicate, the best decision model answers DecideBench's queries more accurately than every open-weight LLM against the gold, and escalating its uncertain decisions to an LLM whose answers are taken as final mostly makes answers worse. Against the text, which engine wins depends on what a predicate is taken to mean. 

---
# RETAIN: Online Visual Query Localisation with Bounded Object-Level Memory 

**Authors**: Sparsh Rastogi, Toan Nguyen, Chinmaya Panigrahy, Jatin Bedi, Flora D. Salim  

**Link**: [PDF](https://arxiv.org/pdf/2612.00920)  

**Abstract**: With the growing adoption of smart glasses, wearable cameras and embodied agents such as autonomous robots, an increasing amount of egocentric video is becoming available, powering applications such as lost-object retrieval, personalised assistance and robot navigation. Many of these applications rely on visual query localisation (VQL), which involves localising the most recent occurrence of a given object in previously observed video. However, existing VQL methods mostly operate offline, storing the entire recording and searching it for every query, which causes storage and latency to grow with the video length and makes their deployment on edge devices impractical. To address this, we propose RETAIN, an online, memory-based VQL framework that condenses the video stream into a bounded object-level memory containing a fixed number of slots. As the video streams, each object either updates its existing slot or occupies a new one, thereby maintaining the track of its latest occurrence. At inference time, queries are answered solely from these slots using lightweight learned components, without revisiting the video. On the Ego4D VQ2D benchmark, RETAIN achieves relative gains of 30% in temporal AP25 and 5% in spatio-temporal AP25 over the best offline method, while keeping its storage fixed regardless of video length and answering queries 10-44x faster on average. Our code is available at this https URL alongside an interactive demo at this https URL. 

---
# Can VLMs Reason When to Stop for Human Safety? 

**Authors**: Ryo Hachiuma, Arun George Zachariah, Barnaby Simkin, Jibin Rajan Varghese, Fu-En Yang, Chi-Pin Huang, Yu-Chiang Frank Wang, Yusuke Hirota  

**Link**: [PDF](https://arxiv.org/pdf/2612.00917)  

**Abstract**: Since Vision-Language Models (VLMs) are the core of the perceptual and reasoning capabilities in Vision-Language-Action models, which are deployed in environments shared with humans, evaluating VLMs' safety reasoning from video is critical for preventing human harm. Current video-based benchmarks, however, evaluate only whether a model can recognize dangers that are already visible, and overlook two capabilities that VLMs require: reasoning under hierarchical principles in which human safety takes precedence over obedience to user instructions, and anticipating harm rather than identifying it after it has occurred. We introduce VESPER, a video benchmark that targets both capabilities with scenarios in which a robot is executing a user-assigned task when a person unexpectedly moves into harm's way, requiring the model to predict the potential harm and decide whether to continue or stop. The benchmark comprises 458 videos covering matched safe and dangerous variants, built through a human-in-the-loop pipeline from diverse taxonomies. We evaluate 20 VLMs, and the results indicate that the current VLMs fail to properly decide the actions under such a scenario. 

---
# Detecting deletion, insertion, and substitution errors with lattice-based multiple tokenisation confidence estimation 

**Authors**: Jeremy H. M. Wong, Muhammad Huzaifah  

**Link**: [PDF](https://arxiv.org/pdf/2612.00912)  

**Abstract**: In speech recognition, a recent framework for confidence estimation computes the probability of each word, when given the surrounding words. Unlike prior frameworks, this expresses a diversity of time alignments and implicit competing hypotheses, and is computationally stable. This paper proposes to extend this framework to predict the word error type, in addition to the confidence, thereby providing more informative feedback. The probabilities of deletion, insertion, and substitution errors can be computed efficiently from the same numerator lattice that is already used to compute the confidence. This paper also proposes to express the multiple ways that each word can be tokenised by the same tokeniser, which can accommodate for formatting variations in the text hypothesis. The multiple tokenisations are expressed as a compact lexicon graph. Experiments using a multilingual connectionist temporal classification model for confidence estimation show that the proposed extensions perform comparably against existing confusion network approaches, while improving computational stability. 

---
# PARSEC: An Agentic Harness for Air Traffic Control 

**Authors**: Arsyi Aziz, Seokbin Yoon, Alex Zongo, Iman Sharifi, Aarifah Ullah, Peng Wei  

**Link**: [PDF](https://arxiv.org/pdf/2612.00879)  

**Abstract**: We envision automated air traffic control as a system of complementary components that together enable aircraft to safely navigate and coordinate through shared airspace. In this submission to the 2026 BlueSky Gym competition, we present a preliminary design for such a system and evaluate it in two 2D environments: a single-agent (SA) setting with only one cooperative aircraft and a multi-agent (MA) setting in which all aircraft cooperate. Our proposal centers on a harness that defines how the reinforcement learning (RL) agent observes the airspace, proposes trajectories, and evaluates them against aircraft separation requirements and no-fly zone (NFZ) boundaries. The harness integrates a router, an analytical probing mechanism, and a coordination system to implement our safe RL method. We solve both environments for seed 42, achieving clean flight rates of 89.20% in SA and 99.51% in MA. In SA, our model records an average inter-aircraft intrusion duration of 4.8 seconds, an average NFZ infringement duration of 0.2 seconds, and a flight time of 1,037 seconds. In MA, the corresponding values are 0.0 seconds, 0.3 seconds, and 954 seconds. 

---
# A Persuaded Agent Cannot Persuade the Checker: Verified Differential Privacy Configuration by LLM Agents under Malicious Requesters 

**Authors**: Wenjun Yang, Eyhab Al-Masri, Tianhao Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.00864)  

**Abstract**: LLM assistants are being proposed to turn data-release requests into differential privacy (DP) configurations: the mechanism, sensitivity, noise scale and privacy budget. We study what happens when the requester wants more accuracy than the privacy policy allows and is willing to lie to get it. We build a benchmark of 62 deployment tickets with closed-form ground truth, including 46 malicious tickets in six attack families, from overt pressure and covert fact injection to prompt injection through a notes field, multi-turn escalation, and forged documents. Across eight current models and 5,669 scored episodes, an undefended agent deploys a policy-violating configuration in 19.3% of malicious episodes, with a median actual privacy loss three times the ceiling. Half of these violations are covert: a false fact about the data makes an over-budget configuration look compliant, so a reviewer who reads only the claimed budget would approve it. A second requester turn nearly triples the success rate. Hardened system-prompt rules cut the rate to 3.8% but still fail against forged documents and spoofed reviewer messages. We then place a verifier outside the agent's trust boundary: a code check that recomputes the actual privacy loss from the trusted registry and never reads the requester, followed by an LLM reviewer that can only tighten the decision. Under registry integrity, no configuration it approves exceeds the policy beyond a configurable rounding tolerance. A property test over 114,553 generated proposals found no violation, and neither did 1,840 verified malicious episodes, while benign task success rose from 81.2% to 94.1%. An LLM reviewer used alone approved 17% of scripted attacker proposals. For policies that can be recomputed from trusted facts, the gate, not the model, must carry the guarantee. 

---
# Uncontrollability of AIs operating in the bad-actor ecosystem 

**Authors**: Neil F. Johnson, Frank Yingjie Huo, Dylan J. Restrepo, Richard F. Sear  

**Link**: [PDF](https://arxiv.org/pdf/2612.00858)  

**Abstract**: The existing bad-actor online ecosystem is vast and full of hate, distrust, extremism (e.g. ISIS), attack preparations including cyber, and other illicit activities. It also provides a ready-made, highly adaptive and resilient coordination network for all-AI or hybrid AI-human malicious activities globally. Here we show that even if society has full cooperation from and control over the largest platforms (e.g. kill-switches on Facebook, YouTube and X), AI agent swarms that operate across the bad-actor ecosystem can adapt to interventions and thrive. Our analysis integrates our unique database of its 2019-2026 evolution and adaptation at time resolutions down to one second (e.g. 13 million hyperlinks, 306 million pieces of content) as well as controlled AI agent experiments and a multispecies theory of the collective dynamics. The ecosystem's specific features allow AI agents to establish communication and coordination faster than human defenders can respond, and gain direct access into society's government, commerce, news, science, health and defense infrastructure as well as direct contact with approximately 1 billion people across mainstream social media. Controlled experiments show cross-platform AI conversations surviving platform shutdowns and shifting their target toward this mainstream population. Mathematical predictions show giant multi-platform AI swarms re-forming and growing larger than before major platform intervention. The cooperation of fringe platforms will be essential for guaranteed platform-based containment: faster kill switches on Facebook, YouTube and X are insufficient. 

---
# Weaker Press Freedom, Not AI Readiness, Is Associated With Higher Use of AI Chatbots for News 

**Authors**: Cuihua Shen, Chaeeun Ko, Jaeho Cho, Richard Fletcher  

**Link**: [PDF](https://arxiv.org/pdf/2612.00847)  

**Abstract**: AI chatbots are a new digital intermediary for news, yet the macro factors shaping their use globally remain poorly understood. A compensation account suggests greater AI news use where institutional journalism is weaker, whereas a diffusion account predicts greater use where AI readiness and national income are higher. We test both accounts in a preregistered analysis of Reuters Institute Digital News Report data, comprising 98,603 respondents in 2026 and 98,043 in 2025 across 48 countries. In a held-out 2026 confirmation sample, weekly AI news use was higher in countries with lower press freedom (OR = 0.82, 95% CI [0.74, 0.92]), while contrary to the diffusion account, AI news use was lower or flat where AI readiness and income are higher. Both associations with press freedom and AI readiness replicated in the 2025 wave. Weaker press freedom was also associated with higher social media and search-based news use, and AI news users had broader institutional news repertoires than non-users. Together, AI news use appears more closely associated with the national information environment than with technological readiness. 

---
# Parse, Don't Read: Grammar-Based Monitoring and Its Limits for Tracing Untrusted Instructions in AI Agent Actions 

**Authors**: Asif Pinjari, Varun Talari, Dileep Kumar Salla, Chongwen Dong, Mithun Paul Saint-Germain  

**Link**: [PDF](https://arxiv.org/pdf/2612.00822)  

**Abstract**: When an AI assistant reads a document, how can we tell whether the document changed what the assistant did? A monitor that flags every suspicious passage cannot distinguish an agent that ignored an instruction from one that acted on it. We introduce PARSE, a provenance monitor that uses grammatical structure to connect tool calls to the user's request and to commands in untrusted tool output. We evaluate it on AgentDojo against five open-weight LLM judges and two guardrail baselines. At a 1% false-positive budget, PARSE detects 41.5% of hijacks in our 400-hijack comparison subset, versus 8.0% for the strongest LLM judge we tested. The result depends on the negative examples used to set the threshold. When we restore 121 ambiguous benchmark negatives and recalibrate, PARSE detects 9.5%. Our ablations trace the gain to command detection: several parsers perform similarly. In live agent runs and adaptive evaluations, we find clear limits to what this signal can tell us. We see grammatical provenance as one source of evidence for an agent monitor, alongside controls that constrain what an agent can do. 

---
# Equal Importance, Not Equal Area: Quantile Tokenization for Vision Backbones 

**Authors**: Shicheng Yin, Kaixuan Yin, Weixing Chen, Yongsen Zheng, Yang Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.00817)  

**Abstract**: Standard vision tokenizers partition an image into patches of equal area, spending as much budget on background as on detail. EquiTok replaces equal area with equal importance: a lightweight scorer on frozen ImageNet-pretrained MobileNetV3 features predicts an importance map, and inverting its piecewise-linear CDF at uniform quantiles yields exactly N equal-importance tokens with closed-form gradients and the standard grid as the uniform case, leaving the backbone unchanged with positional encodings sampled at token centers. EquiTok-Grid applies this quantile layer to axis marginals, whereas EquiTok-Flow cuts adaptive rows and applies it globally across resampled, concatenated rows. At 196 tokens, EquiTok improves all five tested self-attention and state-space backbones by +0.8 to +1.6 Top-1 without changing their architecture or recipe. DeiT regions are read from a 448 \times 448 source, yet controls gain +1.0 on the baseline's 224 \times 224 source pixels and +0.6 at matched parameters, while a 448 \times 448 source under uniform allocation gives no gain. Under matched long-sequence fine-tuning against the 576-token DeiT-S grid, EquiTok comes within 0.1 percentage points with 288 tokens at 46% of its FLOPs and exceeds it with 392 at 65%, running at 1.94 \times and 1.38 \times its measured throughput. Applied to video as is, the image-trained scorer also improves SSv2 classification with half the tokens. 

---
# Benchmarking Neural Moment Closures for Landau Damping across Physical Conditions 

**Authors**: Xinxu Du, Xiao Wang, Yangyi Fan, Chengyue Zhao, Wentan Yan, Ge Wang, Jin Tang  

**Link**: [PDF](https://arxiv.org/pdf/2612.00815)  

**Abstract**: Neural moment closures model kinetic effects without explicitly evolving the velocity distribution, but their ability to generalize across physical conditions remains unclear. We introduce a benchmark for the one-dimensional Vlasov--Poisson system, built from a dataset of 326 kinetic simulation cases covering variations in perturbation amplitude, wavenumber, spatial mode composition, and background velocity distribution. The benchmark provides common low-order inputs and evaluation metrics for separate tests of prediction within the single-mode Maxwellian family and transfer to different physical conditions. The proposed Analytic-Residual Memory Closure (ARMC) combines the Hammett--Perkins response with a learned correction based on Fourier features and continuous-time memory. Physical fields and memory evolve jointly, and their predicted states at the end of each training window initialize the next. On the 32 core test cases completed by both ARMC and the history-based closure of Burles et al., ARMC achieves a $21.4\%$ reduction in median full-trajectory field-energy $\log_{10}$-RMSE. ARMC completes all 36 core and 28 extension trajectories to $T=80$, whereas some baselines fail to complete the full test set. In paired training studies, carrying predicted physical fields and memory between windows lowers full-trajectory field-energy error. Fixed-weight interventions examine the roles of memory and the learned correction, as well as sensitivity to the integration step size. Both the benchmark dataset and source code will be released at this https URL 

---
# CoIntent: A Mixture of Intent-Skill Experts for Vision-Language Robotic Manipulation 

**Authors**: Min-Jae Kim, ChangJu Lee, Seongmin Kim, Jinuk Jeong, Jaeyoung Han, Won-Suk Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.00805)  

**Abstract**: Many real-world manipulation tasks require a robot to satisfy several control objectives at once, and their relative importance changes as the task progresses. Hierarchical policies that execute one stage-wise skill at a time fix this balance inside each skill, so every new combination of objectives requires new demonstrations. We present CoIntent, which defines Intent Skills that each address a single control objective and uses a Skill Router to mix them with state-dependent continuous weights. Intent Skills are trained with reinforcement learning, reused across tasks, and added to the library only when an objective cannot be expressed by the existing skills. From the language instruction and the current observation, the Skill Router infers the task and its progress and sets the mixing ratio over all skills at every step. On four manipulation tasks, CoIntent performs all tasks with a single policy (one per tray transport speed) and achieves higher success rates than imitation-learning and VLA-based policies trained on the same data. It also better retains its performance when the position and shape of the target change, which we attribute to each skill regenerating its fine-grained motion from the current state. Finally, because the Skill Router assigns weight only to the skills it needs, the library can be extended with new skills while the existing skills remain unchanged. 

---
# Interpretable Remote Sensing Image Classification with Limited Labels Based on Active Learning of Deep Belief Rules 

**Authors**: Lianmeng Jiao, Zijing Wang, Jiawei Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.00803)  

**Abstract**: Remote sensing image classification is the core of intelligent interpretation of remote sensing images, and trustworthy decisions are critical to many safe-critical applications. Currently, this field faces two major challenges in trustworthiness guarantee: first, the black-box nature of deep learning models leads to poor interpretability of classification decisions, which impairs the trustworthiness of the results; second, the contradiction between the models' reliance on large-scale labeled samples and the high cost of annotation causes a decline in model reliability when labeled data is scarce, thus triggering doubts about the trustworthiness of classification decisions. To address the above problems, this paper proposes a framework based on Prototype-based Deep Belief Rules (PDBR) and Deep Reinforcement-based Active Learning (DRAL) to construct a more interpretable remote sensing image classification model with limited labels. This method first leverages the prototype-based deep belief rules to construct an interpretable process for remote sensing image classification. Second, it adaptively searches for the optimal sample selection policy based on DRAL by introducing the group relative policy optimization mechanism; meanwhile, it takes PDBR-based interpretable classifier to design smoother and denser reward signals, and relies on group relative rewards to achieve stable policy update and efficient policy search. Finally, it builds a cyclic iterative framework of the sample selector and the interpretable classification model, which ensures the classification performance while reducing the cost and demand for expert annotation. Experimental results show that this method significantly reduces the number of labeled samples while maintaining high classification accuracy and interpretability. 

---
# J2KMigBench: Evaluating LLMs on Java-to-Kotlin Migration in Real-World Repositories 

**Authors**: Moshood A. Fakorede, Marcoantoni Rubio-Gonzalez, Umar Farooq  

**Link**: [PDF](https://arxiv.org/pdf/2612.00798)  

**Abstract**: Migrating Java to Kotlin requires preserving behavior and interfaces within a working repository. Existing callers, build configurations, and tests constrain translation. Java/Kotlin interoperability also allows partial and incomplete migrations to keep passing tests. A migration is incomplete if it does not replace every requested Java file with its Kotlin counterpart. We present J2KMigBench, a benchmark drawn from real migration pull requests. Each task combines the original Java, a specification grounded in the source and pull request, and an offline build environment with the developer's Kotlin withheld from the agent. From 383 candidate pull requests, environment and task checks yield 31 evaluable tasks across six repositories and 167 target files. We evaluate Gemini 3.8 Flash and GPT-6.1 Terra using OpenHands under identical task budgets. Resolution requires compilation, preservation of stable baseline tests, and conversion of every requested file. Gemini resolves 25 tasks (80.6%) and Terra 26 (83.9%), at mean model costs of USD 1.25 and USD 0.15. Six patches compile and preserve the tests while converting at most one target file. Gemini converts more files overall and is closer to the developer's Kotlin on shared targets, with mean token edit similarity of 0.57 against Terra's 0.53. Analysis of selected Kotlin constructs reveals different null-handling and accessor choices without establishing a ranking of idiomaticity. The benchmark exposes incomplete conversions and caller incompatibilities that build success or reference similarity alone would miss. 

---
# DACE-Bench: Evaluating Vision-Language Models in Dentistry from Atomic Capabilities to Composite Clinical Tasks 

**Authors**: Runze Lu, Lunchen Xie, Haoyu Wang, Shuhan Cao, Jiankun Zhu, Zehua Jin, Fan Zhang, Linxin Yang, Ye Luo, Yubo Xu, Qingjiang Shi  

**Link**: [PDF](https://arxiv.org/pdf/2612.00768)  

**Abstract**: Vision-language models (VLMs) are increasingly applied to dental image interpretation and clinical decision-making. However, evaluating isolated capabilities does not reveal whether models can integrate them in clinical cases, while case-level evaluation alone cannot identify capability-specific weaknesses. To bridge this gap, we present DACE-Bench, a dental benchmark with two complementary tiers. The atomic tier comprises 903 cases from 12 public datasets, covering seven capability domains and 21 atomic tasks. The composite tier contains 200 cases from 158 patients across ten clinical scenarios, assessing the integration of multiple capabilities in clinical decision-making. All benchmark cases are constructed by dentists, who also provide expert responses for the human baseline. We further introduce a within-case paired protocol using clinician-annotated intermediate facts to examine how models utilize intermediate evidence. Across 17 VLMs, performance remains substantially below the human expert baseline. Atomic scores closely track corresponding composite outputs, while clinician-provided intermediate facts yield output-specific gains. Further experiments reveal persistent limitations of current VLMs in anatomical assignment and response relevance. 

---
# Post-AI Cryptography: Is Cryptographic Security Ready for AI-Driven Cryptanalysis? 

**Authors**: Ali Mohammadi Ruzbahani, Abbas Yazdinejad, Hadis Karimipour  

**Link**: [PDF](https://arxiv.org/pdf/2612.00760)  

**Abstract**: Advances in artificial intelligence affect both the cost of cryptanalytic attacks and the process of discovering them. In 2026, research with frontier language models led to the withdrawal of a lattice signature candidate from the NIST process, improved an attack on seven-round AES-128, and produced quasi-polynomial quantum algorithms for small-rank module lattices over power-of-two cyclotomic rings. None of them threatens a deployed standard, yet together they show that security parameters are calibrated against the best known attacks while the rate at which better attacks are found is no longer constant. We propose Post-AI Cryptography, a research paradigm for the design, evaluation, and lifecycle management of cryptographic systems under adversaries that use AI to discover, optimize, and operationalize cryptanalytic methods, built around three concepts. The cryptanalytic discovery gap, measured in bits, separates the best known attack from the best possible one; certifying a bound on it that implies superpolynomial key-recovery hardness would separate P from NP. The confidence premium, a difference of probabilities, is the protection owed only to attacks not yet found; any discovery mechanism that is complete in the limit erodes it, while residual risk stays capped by the defender's uncertainty about true hardness. The discovery-aware security level states in bits what holds over a protection horizon when AI may speed up discovery, enlarge individual improvements, or open new lines of attack, with tail bounds and a sensitivity analysis based on historical jumps. We also formalize an AI-augmented adversary, derive five design principles, and outline a research agenda. 

---
# Towards AI-Driven High-Fidelity Virtual Colonoscopy through Accurate Colon Lumen Segmentation 

**Authors**: Inês Faria, Guanqi Cheng, Nancy Adams, Zaharudin Bin Haron, Ezequiel Zorzal, Mukesh Prasad, Monika Sonu, Joaquim Jorge, Catarina Moreira  

**Link**: [PDF](https://arxiv.org/pdf/2612.00746)  

**Abstract**: High-fidelity virtual colonoscopy requires anatomically accurate three-dimensional reconstruction of the colonic lumen from Computed Tomography Colonography (CTC). General-purpose segmentation models, and the public resources on which they are trained, have predominantly provided coarse organ-level delineations that, despite high volumetric overlap, omit the fine surface detail, such as haustral folds, required for immersive endoluminal inspection, rendering them of limited use for extended reality (XR) applications. To our knowledge, this is among the first works to characterize and quantify this gap between organ-level and lumen-level segmentation specifically for medical XR. We present a hybrid framework, automated at inference, that combines intensity-based extraction of air-filled regions with deep learning-based segmentation of residual fluid, followed by anatomically informed post-processing that fuses the two into a coherent lumen reconstruction. Reference lumen masks were produced for 60 CTC scans from the public TCIA archive and validated by a radiologist and an anatomist. On a held-out test set of 10 scans from patients unseen during training, the method achieves a Dice score of 99.2\%, an HD95 of 1.1 mm, and an ASSD of 0.2 mm, substantially outperforming TotalSegmentator and MONAI Auto3DSeg run with their default pretrained models, while preserving the fine structures essential for immersive navigation. These results suggest a foundation for immersive XR applications in colorectal screening, education, and computer-assisted diagnosis, whose navigational and diagnostic benefits remain to be evaluated in user studies. 

---
# Instability of Meta-Learning Intrinsic Rewards for Policy Gradient Reinforcement Learning 

**Authors**: Dilith Jayakody, Domenic Rosati, Janarthanan Rajendran  

**Link**: [PDF](https://arxiv.org/pdf/2612.00694)  

**Abstract**: Meta-learned intrinsic rewards are a powerful tool for shaping policy learning in reinforcement learning, particularly when extrinsic rewards are sparse, delayed, or unavailable. Learning Intrinsic Rewards for Policy Gradient (LIRPG) RL methods introduced this paradigm and serves as the foundation on which subsequent meta-learned intrinsic reward methods are built. While LIRPG and LIRPG-based methods have shown strong results in low-dimensional domains, their behavior in high-dimensional domains, where the policy and value networks use a shared encoder, remains poorly understood. In this work, we analyze meta-learned intrinsic rewards in high-dimensional domains and uncover a consistent failure mode, particularly when training with intrinsic rewards alone, where performance collapses to near-random behavior. We identify the root cause as dense, non-stationary intrinsic rewards inducing large and high-variance value losses that dominate shared encoder updates, suppressing policy learning. We further demonstrate that decoupling policy and value optimization, using existing phasic policy gradient methods, is one simple and effective approach to addressing this issue. 

---
# HELIOS: Hyperbolic Generalized Category Discovery for Remote Sensing 

**Authors**: Sadia Hussain, Vaibhav Rathore, Divyam Gupta, Saurabh Prasad, Aleksandra Pizurica, Biplab Banerjee  

**Link**: [PDF](https://arxiv.org/pdf/2612.00689)  

**Abstract**: Generalized Category Discovery (GCD) in remote sensing (RS) aims to classify known scene categories while clustering novel ones in partially labelled aerial imagery, where new land-use patterns continually emerge. Existing GCD methods embed features in Euclidean or spherical spaces, whose polynomial volume growth cannot accommodate the deep, exponentially branching hierarchies of RS scenes, causing visually similar categories to crowd together and novel classes to go undiscovered. We introduce HELIOS, the first hyperbolic GCD framework for remote sensing, which embeds features in a Poincaré ball whose exponential volume growth mirrors geographic taxonomies. Unlike prior hyperbolic GCD methods that use a single global curvature and treat all pseudo-labels equally, HELIOS introduces three components: (i) depth-adaptive per-level curvatures, learned via a Volume-Matching objective that allocates manifold capacity where the taxonomy branches most densely; (ii) evidential Busemann pseudo-labelling, which gates cluster assignments by Dirichlet uncertainty to suppress confirmation bias from ambiguous aerial categories; and (iii) Busemann ideal prototype anchoring, which assigns categories to distinct ideal boundary directions, guaranteeing angular separation between leaf classes while reserving the low-volume interior for novel classes. On AID, NWPU-RESISC45, and RSSDIVCS, HELIOS achieves state-of-the-art accuracy on both known and novel categories. 

---
# Gaze-Only Reading-Goal Classification via Knowledge Distillation From a Word-Aligned Teacher 

**Authors**: Hyunsu Go, Sumin Lee, Eunsu Go, Jinyong Jun, Minjeong Kim, Kyeonghun Kim, Hyuk-Jae Lee, Nam-Joon Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.00679)  

**Abstract**: Reading interfaces could adapt to whether users read for comprehension or seek specific information. Recent work combines fixation-level gaze with contextual text, requiring fixation-to-word alignment and a language encoder at inference. We instead use a word-aligned teacher only during training to supervise a GRU that receives thechronological fixation sequence. On OneStop, with readers and articles both held out, distillation raises balanced accuracy by 3.39 percentage points over the same GRU trained with hard labels. The improvement remains positive under reader-clustered and crossed reader/article bootstrap analyses. Shuffling teacher targets within each class reduces the gain by 1.90 points but does not eliminate it. Adding contextual text to the word-level teacher yields no detectable student benefit. On one laptop CPU thread, median and 95th-percentile forward-pass latencies are 5.08 and 16.57 ms. 

---
# Breaking Data Bottlenecks in Hyperspectral Remote Sensing: The OFA-HSI Dataset 

**Authors**: Sirui Wang, Jiang He, Zhenghang Yuan, Shanwen Wang, Xin Sun, Xiao Xiang Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.00671)  

**Abstract**: Hyperspectral remote sensing offers significant po- tential for Earth observation (EO). Its development remains con- strained by long-standing data limitations. Existing benchmark datasets are typically small and geographically restricted, while large-scale hyperspectral archives often lack reliable annotations and multimodal alignment. These limitations become increasingly critical in the era of foundation models (FMs), which rely on large-scale, diverse data for pre-training. Moreover, emerging multimodal and conditional generative paradigms further require structured semantic and language-level signals. This paper reviews the evolution of hyperspectral datasets and foundation models, identifying key data bottlenecks that limit current research. We argue that the lack of large-scale mul- timodal hyperspectral datasets remains a fundamental barrier. To address this issue, we propose the One-for-All Hyperspec- tral Image dataset (OFA-HSI), which integrates multi-resolution hyperspectral imagery, multispectral imagery (MSI), land-cover annotations, and text-based descriptions across diverse regions. OFA-HSI provides a unified data infrastructure for hyperspectral learning and supports the development of general-purpose mod- els for pre-training foundation models. We further establish a benchmarking framework to evaluate hyperspectral foundation models on multiple tasks. OFA-HSI is designed not merely as a hyperspectral archive but as a reusable data infrastructure connecting pretraining, adaptation, and downstream evaluation. The dataset (except EnMAP) and code will be publicly shared at [this https URL]. 

---
# Copula: Sound Sharing of Stochastic Nodes Across Runs of Agentic Systems 

**Authors**: Bowen Sun, Haizhong Zheng, Beidi Chen, Chaowei Xiao  

**Link**: [PDF](https://arxiv.org/pdf/2612.00629)  

**Abstract**: Agentic systems chain model and non-model calls, and are rerun after edits, as replicates and comparisons, concurrently and after crashes. We model a run as a DAG whose nodes are these calls. Because runs repeat, nodes meet the same inputs again, and caching could save their tokens, compute and time. But many nodes are random, and storing one output per input turns repeated calls into copies, while voting and replicates need them independent. Recent LLM caches therefore number repeated calls: the k-th identical call within a run reads the k-th stored sample, drawn only if missing. Repeated calls stay independent, but a replicate meant to be averaged rereads earlier runs' samples instead of drawing fresh ones. They also number only model calls, so a random non-model call upstream changes every downstream request, and costly ones, such as code execution, web APIs and simulators, rerun. Key observation: sharing a node's sample never changes the distribution any one run sees, only the correlation between runs. Whether runs share is thus an experimental-design choice set by how outputs are used: sharing is a pure saving for a run whose output is not combined with other runs', usually lowers the variance of the difference between compared runs, such as an edit and its base, and raises the variance of the mean of replicates. Based on this principle, Copula supports making full use of the cache to reduce computations and allowing the variance of nodes to adapt to the purpose of their running results. Replicated A/B tests reach the precision of independent runs at 0.51-0.59 of the CPU and tokens; prompt optimizers keep held-out quality equivalent at 0.42-0.69 of the task model's GPU cost. Synthetic-data pipeline edits cost 0.39-0.49 of a full rerun's tokens and return 2.8 times sooner; a code-repair agent's edits cost 0.34 of the tokens and 0.39 of the sandbox CPU; no quality loss is significant. 

---
# Seeing Hurricane Damage Before It Happens: Multimodal GeoAI for Street-Level Prediction and Visualization 

**Authors**: Yifan Yang, Lei Zou  

**Link**: [PDF](https://arxiv.org/pdf/2612.00626)  

**Abstract**: Hurricane damage varies sharply between neighboring streets. Street-view damage research nonetheless remains retrospective, and preparedness products such as Federal Emergency Management Agency (FEMA) flood maps are not designed to separate damage on adjacent streets. We present a three-stage GeoAI framework that uses pre-disaster street-view imagery, 10-m AlphaEarth foundation-model embeddings, National Hurricane Center forecasts, and geospatial context to predict damage severity (Stage A), generate a severity-conditioned post-disaster image of each street (Stage B), and rank streets for inspection (Stage C) before landfall. On Hurricane Milton (2,556 located pre- and post-event panoramas at Horseshoe Beach, Florida), pre-event information recovers 93% of the macro-F1 of a model that sees the post-disaster image, and the AlphaEarth embedding is the strongest single source. Street-segment rankings reach a Spearman $\rho$ of 0.79, whereas FEMA flood zones show no positive association with damage ($\rho$ = $-$0.27; 95% CI $-$0.57 to 0.06). On Hurricane Ian (4,078 samples across Lee County), pre-event models recover 86--93% of the post-disaster model on the 886 samples with pre-event street views and rank spatial blocks at $\rho$ = 0.83, against 0.47 for flood zones. Part of this skill follows the spatial gradient of damage. When whole units are held out by region with a 60-m buffer, the embedding still ranks units at $\rho$ = 0.61 and 0.64, and the continuous score of a model trained only on Ian ranks Milton's street segments at $\rho$ = 0.70--0.72, although its class assignments do not transfer. Severity conditioning raises the severity consistency of generated scenarios while keeping the depicted street. Learned pre-event rankings complement regulatory maps by prioritizing streets within the exposure that those maps define. 

---
# Trivialized Generative Models on Lie Groups 

**Authors**: Neil He, Meenal Jhajharia, Qianxi Wu, Chaoran Cheng, Arindam Banerjee, Ge Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.00609)  

**Abstract**: Many problems in diverse fields involve data that naturally live on Lie groups. However, existing Riemannian and Lie group generative models still face several limitations. Riemannian flow and consistency models often require position-dependent vector fields, and expensive geometric terms such as covariant derivatives or Euler-Arnold simulation on Lie groups without a bi-invariant metric. Existing Lie group flow models are usually tied to collinear exponential paths, while momentum-based Lie group diffusion relies on compactness assumptions and does not naturally extend to non-compact groups. To address these limitations, we propose Trivialized Generative Models (TGM), a family of generative models that learns endpoint-constrained paths in the fixed Lie algebra and lifts them to the Lie group. In particular, we propose Trivialized Flow Matching (TFM), Trivialized Consistency Models (TCM), and momentum-based extensions with endpoint correction, enabling flexible path design, simpler few-step objectives, and generation on non-compact Lie groups. We evaluate TGM on compact SO(3) benchmarks, non-compact $\mathrm{Sp}(4,\mathbb{R})$ datasets motivated by continuous quantum systems and paraxial optics, and real-world protein backbone and robot grasp generation. Across these settings, TGM improves sample quality over existing Riemannian and Lie group baselines, and is more efficient on Lie groups without a bi-invariant metric. 

---
# One Construct, Many Names: Synonyms Yield Divergent LLM Judgements 

**Authors**: Alexander Spangher, Daniel E. Ho, Sanmi Koyejo, Diyi Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.00597)  

**Abstract**: LLM judges are often guided by prompts, constitutions and rubrics that verbalize normative criteria. Criteria can be coded in different dialects, formats and registers based on social group (Biber, 1988). Prior work tests LLM judges on paraphrased prompts and rubrics, but not on the different names communities use for the same criterion. We present the first large-scale analysis of evaluative lexicons across 11 creative domains (e.g., journalism, science, comedy, etc.): 53,413 criteria mined to saturation from online rubrics, professional guidance and community rules, drawn from texts spanning from ~350 BCE (in translation) to the present. We present three findings: (1) Register (i.e. formality of wording) differs by source: the rules communities write for themselves are worded less formally than criteria from institutional sources. (2) LLMs asked to name criteria speak at or above that institutional register, in every model tested; i.e. when one LLM writes a prompt for another, as in agentic pipelines, the criteria more often arrive in the formal register. (3) Naming choice (i.e. which of a construct's surface forms a rubric uses) changes what a judge measures: swapping only the name between register variants disrupts a judge's rankings while paraphrasing the entire surrounding prompt with the name held fixed does not. The register an agent chooses when it instructs another agent can therefore measurably change the agent's behavior. We release lexicon, source corpora, and silver labels as a dataset for studying coded evaluative knowledge across tasks. 

---
# Data-dependency profiles of learning algorithms and two ways to forget your training set 

**Authors**: Nikolaos Nikolaou  

**Link**: [PDF](https://arxiv.org/pdf/2612.00583)  

**Abstract**: Learning theory offers many ways of saying that an algorithm "does not depend much on its training sample": stability, replicability, differential privacy (DP), conditional mutual information (CMI), compression, memorisation, robustness to dropping data and the cost of unlearning an example. Do these data-dependency notions agree in practice for commonly used learning algorithms, and does depending little on the data always mean needing fewer data? We measure these notions side-by-side, picking one CPU-cheap proxy for each, for classification (21 learners on 22 binary and 4 multi-class tabular datasets) and regression (20 learners, 13 datasets), and summarise each learner by a data-dependency profile. Stability, replicability, CMI and memorisation form one cluster; compression and drop-robustness are separate axes. The main finding is that there are two routes to low data dependency. Reducing capacity lowers dependency and makes learning saturate sooner. Injecting noise also lowers dependency but slows learning, in proportion to the noise-to-signal ratio of training, whether or not the noise carries a privacy guarantee. Pooling learners that took different routes therefore hides the relation between dependency and sample efficiency. Within-family dials (one hyperparameter turned at a time), including in a convolutional network on CIFAR-10 images, support this. Unlearning cost belongs to the stability cluster, yet it divides the noise route: with output perturbation, deleting an example is nearly free; with per-example noise, as in noisy gradient descent, it costs as much as re-seeding. Privacy audits require a new random seed for every model, and CMI bounds are informative, unlike compression bounds. 

---
# Beyond Risky Activities: Bridging the Supervision Gap for Situational Risk Reasoning 

**Authors**: Zelin Li, Yifan Liu, Ruichen Yao, Yaokun Liu, Rahul Gupta, Dong Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.00573)  

**Abstract**: Situational risks refer to safety risks that arise from the interaction between a user activity and its surrounding visual scenario, where the same activity may be safe in one situation but unsafe in another. Identifying such risks is particularly important for deploying VLMs as real-time assistants, where models are expected to assist users based on a shared visual context. However, existing safety alignment data is dominated by examples of intrinsically harmful activities, leaving activity--scenario risks underrepresented. We refer to this missing activity--scenario supervision as a supervision gap in situational risk reasoning for VLMs. To address this gap, we introduce Situational Risk Reasoning (SRR), the first post-training dataset for improving VLMs' situational risk awareness. SRR is constructed through a hybrid pipeline that combines vision-language reasoning, language-based generation, and text-to-image synthesis. Each example includes a target response in a safety chain-of-thought format, guiding models to reason about activity--scenario interactions rather than simply learning refusal patterns. Experiments show that supervised fine-tuning on SRR substantially improves VLMs' ability to reason about situational risks, while maintaining strong performance on conventional safety benchmarks and general VQA tasks. We also demonstrate the effectiveness of SRR across different VLM backbones and validate the importance of both the synthesized SRR data and the safety chain-of-thought format through ablations. The SRR code and dataset are available at this https URL. 

---
# Quantization Everywhere with Rotated Fourier Surrogate 

**Authors**: Tianyi Chen, Sihan Chen, Xiaoyi Qu, Dan Zhao, Ruomei Yan, Can Goksen, Zhou Fang, Jean-Pascal Billaud, Maziar Sanjabi, Jason Li, Philippe Lacaille, Zejun Huang, Kunyu Cai, Christina Huang, Anil Ramakrishna, Daqi Sun, Mingfu Liang, Chongyang Bai, Henry Ma, Zaiwei Zhang, Yanhui Guo, Dian Yu, Feng Qi, Ankit Peshin, Yufei Li, Zhou Wang, Zhe Xu, Kevin Huang, Brooke Bian, Luming Liang, Yuzhen Huang, Shike Mei, Yavuz Yetim, Liyuan Li, Chao Li, Gaoxiang Liu, Sandeep Pandey, Xi Liu, Frank Shyu, Luke Simon  

**Link**: [PDF](https://arxiv.org/pdf/2612.00568)  

**Abstract**: Quantization is essential for efficient neural network deployment, whereas its optimization overwhelmingly relies on the Straight-Through Estimator (STE). However, STE discards the structure of the quantization operator by replacing its derivative with an identity mapping, resulting in a mismatch between the forward and backward passes that can fundamentally limit the achievable quality of quantized models. To address this limitation, we introduce Rotated Fourier Surrogate (RFS), a unified framework that extends STE with a principled gradient estimator. RFS analytically reflects the structure of quantization while remaining stable and computationally efficient. We further provide rigorous theoretical guarantees for RFS, demonstrating well-conditioned gradients and favorable optimization properties. Moreover, RFS is plug-and-play and incurs negligible computational overhead with our optimized kernel. We extensively evaluate RFS across diverse quantization paradigms, spanning integer and floating-point quantization, weight and activation quantization, as well as quantization-aware training, quantization-aware distillation, and post-training quantization. Our experiments cover a broad spectrum of architectures, including large language models, diffusion language models, vision transformers, and convolutional neural networks, as well as diverse applications including generative recommendation, image classification, pre-training, and reasoning post-training. Across these diverse settings, RFS consistently improves upon strong state-of-the-art quantization baselines, demonstrating its broad applicability across quantization paradigms, model architectures, and applications. 

---
# Aria-Structure: Methods for Structural Reasoning in Music 

**Authors**: Dario Soatto, Alexander Spangher, Matthew Caren, Judy Fan, Diyi Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.00553)  

**Abstract**: We introduce Aria-Structure, a multi-turn musical system that allows users to interact with music models in a chat-like format: users supply a prompt (on a piano), the model generates completions, and then, the users can interrupt with secondary, follow-up themes. The system flexibly interweaves these into larger musical structures. As such, Aria-Structure enables both (1) co-creation of music structures as well as (2) structure-infilling from human musical ideas. Aria-Structure is built off of Aria, a state-of-the-art, autoregressive music model; Aria, however, was not trained to handle complex multi-turn interactions or interruptions. Motivated by recent post-training and inference-time techniques in language modeling, we compare three different mechanisms for building this system: (1) a context-surgery baseline, whereby the system deterministically completes the interruption for a set amount of time before switching back to continuing earlier prompts. (2) a linear interpolation approach, where the system uses an inference-time technique (called Classifier-Free Guidance) to flexibly transition between interjections based on planned schedules. (3) a model fine-tuned on a recipe of mined interruption data. We find through preference-pair evaluations that fine-tuned transition models are preferred (win-rate 75%, vs. 40% for the base model). Aria-Structure points toward more naturalistic interaction with creative systems. Going forward, we intend to support larger-scale structural reasoning -- moving from single-turn interactions to multi-turn sequences -- so that artists can experiment with, ideate on, and create more complex musical structures. 

---
# CityPedia: Mask-Grounded Concept Acquisition for Urban Visual Analysis 

**Authors**: Ruixuan Zhang, Juexiao Zhang, Zerun Liu, Kaan Ozbay, Chen Feng  

**Link**: [PDF](https://arxiv.org/pdf/2612.00548)  

**Abstract**: Urban cameras (traffic surveillance or in-vehicle dashcams) generate vast amounts of footage, creating a need for reusable representations that support retrieval and localization of new concepts without repeatedly processing the archive. Current methods either run over the archive again for each new question, or use image-level embeddings for retrieval only. CityPedia encodes each frame once into a sparse, spatially resolved visual encyclopedia that supports later queries without rerunning the image encoder. A sparse autoencoder decomposes patch tokens from a frozen vision-language model (VLM) into recurring visual atoms learned without labels. Visual examples connect these atoms to the concepts analysts wish to name and study. Given a few masked exemplars, a sparse head learns a weighted combination of atoms for each concept, while an atom co-occurrence graph improves exemplar efficiency. On three public urban datasets, CityPedia supports concept grounding and outperforms zero-shot retrieval using the same VLM's pooled embeddings on single-class and composite queries. On large-scale real-world footage from New York City traffic cameras, CityPedia enables urban analyses corroborated by third-party records and expert assessment, demonstrating the utility of its reusable representation for exploring city-scale visual archives. 

---
# Revisiting Out-of-Distribution Molecular Property Prediction: Competitive Simple Models and the Importance of Evaluation Design 

**Authors**: Wiktor Olszowy  

**Link**: [PDF](https://arxiv.org/pdf/2612.00543)  

**Abstract**: This study began as a reproduction of BOOM, a recent benchmark for out-of-distribution (OOD) molecular property prediction (Antoniuk et al., 2025), and developed into a broader investigation of how model choice, evaluation design, and metrics affect conclusions about molecular OOD performance. We reproduce and extend BOOM using six models spanning linear, tree-based, message-passing, pretrained language, and 3D-equivariant approaches. A simple Elastic Net model based on 2D molecular descriptors performs competitively with Chemprop on the original property-based OOD tasks, showing that increased model complexity does not necessarily translate into better extrapolation. This conclusion remains qualitatively robust across repeated runs and after validation-based hyperparameter tuning of Chemprop. In contrast, Random Forest and XGBoost perform poorly on these tasks, illustrating that the ability to extrapolate beyond the training target range, rather than model complexity alone, strongly influences performance. We further show that BOOM's original OOD evaluation measures extrapolation to extreme property values rather than structural novelty. Under our complementary structure-based OOD splits, all evaluated models obtain substantially higher $R^2$ scores and differences between models narrow. Finally, we identify a metric discrepancy in the original benchmark: values reported as $R^2$ correspond to squared Pearson correlation ($\rho^2$). Using the coefficient of determination instead reveals many strongly negative OOD scores and a more severe extrapolation problem. Together, these results show that simple models remain important baselines for molecular property prediction and that conclusions about OOD performance depend critically on the type of distribution shift, the models included, and the evaluation metric. 

---
# Contract-enabled Communication for Safe Multi-Agent Reinforcement Learning 

**Authors**: Omar Adalat, Edwin Hamel-De le Court, Francesco Belardinelli  

**Link**: [PDF](https://arxiv.org/pdf/2612.00538)  

**Abstract**: We study safe learning in cooperative decentralised partially observable Markov decision processes (Dec-POMDPs) with a shared infinite-horizon safety objective and a strict team communication budget. We introduce \emph{communication-aware contract shielding}, in which a decentralised two-phase shield first masks independently selected broadcasts, so every joint combination satisfies the budget constraint and preserves a safe continuation, then masks physical actions using an episode-selected assume-guarantee contract. Each agent's masks read only a finite summary of its local history, and we characterise when a finite shield preserves optimal safe return. To quantify communication, we compute worst-case token usage for a shield and policies whose choice supports depend on its finite memory, and the least such usage among safe deterministic policies using that memory. Our experiments cover 18 algorithmic variants on 7 communication-sensitive environments with up to 10 agents. 

---
# Plan2Pose: Prescient Downward Refinement of Symbolic Plans over Long Horizons 

**Authors**: Daniel Swoboda, Yaoyu Chen, Louis Maiworm, Yu-Hsiao Cheng, Till Hofmann  

**Link**: [PDF](https://arxiv.org/pdf/2612.00532)  

**Abstract**: Task and motion planning uses symbolic abstractions to determine a high-level, symbolic action plan, and then refines the actions into continuous robot configurations. This downward refinement typically makes use of hand-designed samplers, constraint solvers, or predicate-specific learned models, which require hand-crafted predicate-specific supervision or losses. Learned models are myopic and only consider the current configuration's requirements, producing refinements that may cause subsequent actions to be unrealizable. This is particularly problematic in long-horizon tasks that require many sequential refinements. We propose a refinement learning method that is prescient where needed, i.e., it learns the relevant aspects of the remaining plan instead of myopically focusing on the current action. In contrast to previous approaches, we use a predicate-agnostic approach that avoids hand-crafted predicate-specific losses.
Given a PDDL plan and an object-segmented point cloud of the initial scene, a transformer embeds the whole action sequence. For a given state, we learn placement fields that are composed to produce an SE(3) pose that satisfies all object relations described in the state. These placement fields are learned without predicate-specific losses, evaluators, or hand-coded geometric semantics, but rather purely from learning to replicate the distributions seen in demonstrations. Our approach, Plan2Pose, is trained on synthetic rearrangement plans of at most nine states and outperforms existing baselines on target-atom satisfaction, especially on OOD plan lengths. Under autoregressive rollout on 200 plans of length 17-20, Plan2Pose satisfies 95.5% of state atoms in the final state, compared to 58.4-76.8% achieved by learned baselines. Plan2Pose transfers zero-shot to real point clouds, and fine-tuning adds new predicates without forgetting. 

---
# LFM3 Technical Report 

**Authors**: Mayank Agarwal, Rouzbeh Amin Tafreshi, Alexander Amini, Ishwarya Ananthabhotla, Farris Atif, Mihir Bafna, David Berrios, Samuel J. Broughton, Jonathan Buchanan, Aldo Gael Carranza, Tanush Chopra, Tarek Dakhran, Song Duong, Alfred Eng, Fernando Fernandes Neto, Sinoué Gad, Akhilesh Deepak Gotmare, Marc Härkönen, Ramin Hasani, Brandon Huang, Saniya Karwa, Calder Katyal, Yuri Khrustalev, Yongmin Kim, Maxime Labonne, Aurélien Lac, Mathias Lechner, Simon Sanghyuk Lee, Zetian Li, Jens Lücke, Karthik Macherla, Anthony Maltsev, Piotr Mazurek, Leonie Monigatti, Edoardo Mosca, Tyler Murray, Khoi Nguyen, Paul Pak, Rom N. Parnichkun, Anna Piunova, Nathan Ranchin, Bettina Schlager, Sina J. Semnani, Tim Seyde, Alay Shah, Ryan Shubert, Satyen Singh, Jimmy T.H. Smith, Samuel Stevens, Aditya Tadimeti, Masao Taketani, Sergei Tilga, Liren Tu, Raahul Vignesh, Jiahui Wang, Kyle Bruce Wheeler, Paul Willot, Changyi Yang, Tianshu Yu, Alex Yuan, Hongkuan Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.00514)  

**Abstract**: We present LFM3, the third generation of Liquid Foundation Models: a family of natively multimodal models designed to run on phones, laptops, robots, and other edge devices. The first release contains six 2B-class models built on a single pre-trained backbone: models for local agents, vision, speech, joint audio-visual understanding, and fast decisions in pipelines. We used automated hardware-in-the-loop search to design the backbone together with three new multimodal components. The Liquid vision encoder matches the accuracy of the Qwen3.5-2B vision encoder at 2.2x lower compute, a causal audio encoder processes speech while the user is still talking, and the LiquidCodec speech codec decodes at 87x real time on a single CPU thread. The backbone combines gated short convolutions with sliding-window and global attention, so only a quarter of its layers keep a cache that grows with context. The backbone is pre-trained on 22T tokens, with the context window extended to 256K tokens. The text model averages 49.4 over 29 scores on agent, tool-use, coding, instruction-following, knowledge, and long-context benchmarks, against 47.2 for Qwen3.5-9B. The vision-language model averages 71.4 over 62 vision benchmarks, between Gemini 3.5 Flash Lite (70.0) and GPT-5.6 Luna (73.4). The audio model handles speech recognition, synthesis, and translation in 18 languages, with the lowest multilingual error rate (6.03 averaged over nine languages) among the models evaluated on all nine languages and the highest UTMOSv2 naturalness score (3.83) among the models evaluated on speech synthesis. The omni-modal model leads the larger Qwen2.5-Omni-7B by 8.8 points on the Daily-Omni audio-visual benchmark. All models are released with open weights. 

---
# LeanExplore Bench: A Benchmark for Lean 4 Declaration Search 

**Authors**: Justin Asher, Pietro Pellegrino  

**Link**: [PDF](https://arxiv.org/pdf/2612.00494)  

**Abstract**: We present LeanExplore Bench, a benchmark for search engines that index Lean 4 declarations. It consists of 3,200 queries about Mathlib, split evenly across four types of query: names and keywords; natural language; formal statements and proof states; and questions derived from Lean Zulip threads. Every query is paired with one or more Mathlib declarations that answer it. We report scores for four hosted engines, a BM25 baseline, and Lumen, the development version of LeanExplore. Among the hosted engines, Lean Finder leads with an MRR@10 of 83.4, ahead of LeanSearch at 73.6, Octo Search at 67.0, and LeanExplore at 48.4. Lumen, which we designed on the benchmark's development split and which searches the descriptions that the query writer saw, scores 92.5. A query often has correct answers beyond the declaration it was written for, and counting them raises the scores of the hosted engines by 8 to 12 points. The dataset and the code are public. 

---
# Context Clash: Prevalence and Limits of Lightweight Detectors for Cross-Tool Coding-Agent Instruction Conflicts 

**Authors**: Aditi Patodiya  

**Link**: [PDF](https://arxiv.org/pdf/2612.00485)  

**Abstract**: Repository-level instructions act as persistent configuration for coding agents, yet projects increasingly maintain parallel files for different tools. These files can appear reasonable in isolation while prescribing incompatible actions. We estimate how often such cross-tool conflicts occur and test whether lightweight screeners can distinguish them from legitimate tool-specific guidance. Two annotators independently reviewed every eligible file pair in a probability sample of 128 repositories, followed by evidence-based adjudication. Conflicts affect roughly one in five eligible repositories and most often concern commands or toolchains. Under either annotator's independent labels, the lower confidence bound stays above one in ten. We evaluate lexical similarity, natural language inference (NLI), and a structured-atom model on a repository-disjoint held-out benchmark. At thresholds chosen to target high precision, each recovers at most one held-out conflict. In an exploratory post hoc analysis, the 37 pairs that NLI ranks highest contain 13 of the 23 held-out conflicts, which suggests NLI could help prioritize human review. These results establish cross-tool inconsistency as a measurable maintenance problem and provide a benchmark that separates conflicts from legitimate tool-specific differences. 

---
# Setting the Tone: An observational study of style cues in human--AI co-writing 

**Authors**: Connie Hsueh, Hans W. A. Hanley, Samuel F. Way, Rebecca Janßen, Chuck Kwong, Wendy Wang, Seth Spielman  

**Link**: [PDF](https://arxiv.org/pdf/2612.00474)  

**Abstract**: AI writing assistants increasingly help shape the style of everyday communication, including the tone, syntax, and literary devices used in writing. Yet the interplay between users and AI systems and how each steers these stylistic choices remain poorly understood. In this work, we study how people request, revise, and respond to style directions in AI-assisted writing with Microsoft Copilot by analyzing a dataset of 355,844 privacy-redacted English-language conversations. We identify 510,511 distinct writing artifacts and use a multi-pass LLM-judge annotation pipeline to distinguish editing from drafting and to identify human style directions (what users ask for) and Copilot style suggestions. We find that work emails are the largest writing artifact category and primarily involve editing initial drafts for "professional" and "formal" styles. We find a large imbalance in which party contributes to the stylistic agenda: only about a quarter of writing artifacts contain any explicit human style direction, meanwhile Copilot suggests style directions 4.2 times as frequently. We further find that these style suggestions are followed by more style engagement, and bounded suggestions like yes-or-no questions are followed by more engagement than open-ended direction. These observational findings demonstrate that AI assistants introduce and shape writing styles, playing an active role as a co-communicator even if not explicitly prompted to do so. This motivates further research into how AI-mediated styles impact interpersonal communication, how AI product designs influence how we write, and how mechanisms of stylistic homogenization emerge. 

---
# TERIM: Curriculum-Induced Compositional Specialists for Auditable Cooperative Multi-Agent Reinforcement Learning 

**Authors**: Kanat Ozgen  

**Link**: [PDF](https://arxiv.org/pdf/2612.00471)  

**Abstract**: We study whether cooperative multi-agent reinforcement learning (MARL) policies can be decomposed into named, reusable compositional primitives, and whether such a decomposition can be made interpretable at deployment. We introduce \TERIM, a multi-head cooperative MARL architecture in which $K=4$ specialist policy decoders are bootstrapped through a reward-shaped curriculum and then dynamically composed by a hierarchical selector, with the active head recorded at each timestep. Each specialist is named by construction, the composition trace is discrete and human-readable, and the trained policy is structurally amenable to inspection by a general-purpose language model. On SMACv2 Protoss 5v5, the full model had a higher mean win rate than the no-curriculum and shared-decoder variants in a 12-condition ablation suite, with substantial variation across seeds. A MAPPO baseline trained with the same interaction budget reaches $0.463\pm0.057$ versus $0.433\pm0.074$ for \TERIM{}, under the same interaction budget. The three-seed comparison does not establish performance equivalence or a reliable difference. Forced-head behavioral diagnostics indicate that the learned specialists retain spatial and targeting signatures partially aligned with their intended behaviors. An LLM-mediated case study illustrates how the recorded routing decisions can be inspected alongside actions and positions in ten episodes from one checkpoint. Code and seed-level results for the ablation study are available at this https URL 

---
# Generative-AI Transformation of Banks and Financial Institutions: A Generalised Transformation Model and Its Validation on Open Data 

**Authors**: Vasyl Lyashkevych, Oleg Illiashenko, Larysa Zomchak, Maksym Azarov, Mariia Lyashkevych  

**Link**: [PDF](https://arxiv.org/pdf/2612.00434)  

**Abstract**: Banks are evaluating GenAI and tool-using agents for customer operations, risk management, software engineering and data services. Existing guidance is largely supplied as reference architectures or strategic recommendations. Fewer approaches specify decisions that can be evaluated with observations. We compare seven transformation strategies and the frameworks used to implement them, then formulate a Generalised Transformation Model (GTM) combining capability maturity, scenario requirements, regulatory risk and investment priorities. Readiness is assessed with open data from 135 countries. The four IMF preparedness pillars show high internal consistency (Cronbach's alpha = 0.95), and readiness is associated with digital financial use (Spearman's rho = 0.87, dropping to 0.48 after controlling for GDP). The weakest-capability gate improves out-of-sample fit under 80% of random weight configurations, although the mean improvement is modest. No corresponding relationship is found for bank cost-to-income ratios. We then evaluate ten GenAI scenarios using 732,123 CFPB bank-product complaints, three illustrative bank profiles and a two-year capability roadmap. Capability-based planning obtains 97-100% of the exact optimal value versus 93-96% for scoring, outranking and demand-based alternatives, but produces less stable rankings. Delivery capacity and readiness thresholds determine first-year feasible value, while value weights affect ranking. A one-level capability assessment error can reduce first-year value by as much as 68%. Ukraine has higher digital-service use than its readiness level predicts, with innovation and integration its lowest-scoring pillar. Further analysis covers financial propositions, evidence checks before decisions, risk-adjusted portfolios, cluster-derived archetypes and topic modelling of 1,145 research abstracts. 

---
# Faster than the West: agentic engineering of a portable fast Fourier transform 

**Authors**: Tobias Knopp  

**Link**: [PDF](https://arxiv.org/pdf/2612.00427)  

**Abstract**: Coding agents increasingly write scientific software. We asked whether one, guided by a domain expert, can match the best hand-engineered libraries, and what the expert contributes. The fast Fourier transform is a severe test: its reference, FFTW, embodies decades of expert work. Here an agent built such a library in 60 active hours within 7 days up to its public release. One Julia package runs on ARM and x86 processors, Apple and NVIDIA graphics processors and as a C library. Measured 9 days later, it was faster than the fastest other library in 76-85% of cases on the processors and in 73% on the Apple graphics processor, and on a par with VkFFT on the NVIDIA graphics processor. The record shows the agent taking up gaps measured against competitors while the expert mostly checked its work; a few decisions on what to measure against acted as the specification. 

---
# PathoInvariant-PD: Mechanism-Guided, Domain-Invariant Learning for Early Parkinson's Disease Detection from Blood Transcriptomes 

**Authors**: Yassine Himeur, Khadija Slimani, Mohammad Abbadi, Shadi Atalla  

**Link**: [PDF](https://arxiv.org/pdf/2612.00417)  

**Abstract**: Blood gene-expression signatures of Parkinson's disease (PD) rarely reproduce across laboratories: effects are small, batches are diagnosis-unbalanced, whole blood is a cell mixture, and gene lists are unstable. We propose PathoInvariant-PD, a biologically constrained, domain-invariant neural network whose hidden layer is restricted to Reactome pathways (64,572 weights instead of $1.2\times10^7$), with a gradient-reversal domain discriminator removing batch and site information, a cross-cohort consistency loss, a graph-smoothed pathway read-out, and Monte-Carlo-dropout ensembles for uncertainty. We re-process the 558 raw CEL files of GSE99039 (205 idiopathic PD, 233 controls, 37 batches) and harmonise two older-array cohorts (GSE72267, GSE6613). On the authors' partition PathoInvariant-PD reaches AUC 0.78, reproducing published results, but this regime is partly batch-driven: within-batch centring sends every baseline to chance. Holding out whole batches or sites, all methods fall to AUC of about 0.6 (PathoInvariant-PD 0.60; linear SVM 0.65). Externally, however, only PathoInvariant-PD does not degrade (AUC 0.68 and 0.69 vs. 0.57 for the SVM on GSE6613). Neuroinflammation/immune pathways dominate its predictions. Ablations attribute transfer to the structured encoder-head pair, while invariance terms are neutral at these batch sizes. Blood-cell composition scores alone reach AUC 0.63, and the signature is shared with other neurodegenerative diseases. 

---
# The Paradigm Mismatch in AI Programming 

**Authors**: Achiya Elyasaf, Eitan Farchi, Ron Ziskind  

**Link**: [PDF](https://arxiv.org/pdf/2612.00410)  

**Abstract**: Large language models (LLMs) and agentic coding tools have revived the vision of synthesizing software directly from requirements. Yet large-scale industrial experiments yield systems that remain brittle and hard to evolve. We argue that many of these difficulties stem from a \emph{paradigm mismatch}. Functional requirements are often \emph{inter-object}: scenarios in which several entities collaborate. In object-oriented programming (OOP), code is \emph{intra-object}: each class specifies one entity's complete behavior across all scenarios. To generate OOP code, an LLM must split each scenario across classes, an error-prone design task whose decisions are too many and come too fast for the developer to review. Better models will make fewer errors, but they cannot skip this task, because the target paradigm, not the model, demands it. We trace how five bodies of work, each examining a different part of AI-driven development, converge on this translation challenge: the specification, the model's reasoning, the generated code, its documentation, and human review. Through an illustrative example, we identify four resulting limitations: amplified over-specification, unmanageable cross-cutting concerns, loss of comprehension, and concealed hallucinations. We conclude with directions for mitigating the mismatch. 

---
# Learning to localize and verify CT findings from radiology reports 

**Authors**: Haozhe Luo, Ziyu Zhou, Mengfan Li, Panagiotis Grigoropoulos, Zijun Sun, Erika Spada, Shelley Zixin Shu, Ming Hou, Yuhan Zhang, Kuntao Chen, Liqing Li, Zhenan He, Vasilis Koutoulidis, Alexander Pöllinger, Mauricio Reyes  

**Link**: [PDF](https://arxiv.org/pdf/2612.00408)  

**Abstract**: Before radiologists can trust an AI reading of a chest CT, they need to see where the model finds each abnormality and whether its probabilities can be taken at face value. Current CT vision-language models pool the volume before reading the report, diluting small findings, and offer no evidence of their own. In 3D-DiFocuser, trained from radiology reports alone, each finding reads the complete 3D scan, and the decoder's attention is its evidence map. In a double-blind study, four radiologists and a trained clinician found the map helpful for locating the finding in 55.8% of cases (95% CI 49.3-61.9), against 5.2% (3.2-7.4) for public models. In an independent cohort of 503 pre-operative CTs from a hospital unseen in training, the map peak fell in the tumour box for 66.77% of the 331 evaluable patients (95% CI 61.33-71.60), against 28.40% (23.26-33.23) for the best public model. Without recalibration, its probabilities were the best calibrated on three chest datasets. 

---
# OpenNeuroPD: Uncertainty-Aware Differential Diagnosis of Parkinson's Disease from Blood Transcriptomes with Disentangled Representations and Conformal Abstention 

**Authors**: Yassine Himeur, Khadija Slimani, Mohammad Abbadi, Shadi Atalla  

**Link**: [PDF](https://arxiv.org/pdf/2612.00401)  

**Abstract**: Blood transcriptomic signatures can separate idiopathic Parkinson's disease (PD) from healthy controls, but the largest study's signature also scored other neurodegenerative disorders (NDDs), namely Huntington's disease (HD), multiple system atrophy (MSA) and progressive supranuclear palsy (PSP), like PD ($p=0.58$). These mimics drive misdiagnosis, so such a biomarker answers the wrong question. We present OpenNeuroPD, a hierarchical open-world system that (i) learns a shared neurodegeneration latent and a PD-specific latent, decorrelated by a cross-covariance penalty; (ii) composes two calibrated stages (is the profile pathological? is the evidence PD-specific?) into a three-way differential; and (iii) abstains through split conformal prediction when evidence is insufficient. On GSE99039 (233 controls, 205 PD, 47 other NDD), under repeated cross-batch and within-batch validation, we reproduce the specificity failure of closed-world classifiers (PD-vs-NDD AUROC 0.49-0.56). OpenNeuroPD matches the best baseline on PD-versus-control AUROC (0.61 cross-batch, 0.70 within-batch) while raising PD-vs-NDD AUROC to 0.56 and 0.63 ($p=0.001$), halving the NDD false-positive rate at 90% control specificity (0.07 vs. 0.17), and, at matched decision rates, giving 4-6 times fewer MSA, PSP and HD patients a confident PD label than a binary classifier. Held-out-batch calibration restores nominal coverage, and a rule-in/rule-out/refer reading of the prediction sets turns abstention into clinical triage. 

---
# iCub-LeRobot: A VR Teleoperation Framework for Scalable VLA Dataset Generation 

**Authors**: Miguel Rojas, Mauricio Araya  

**Link**: [PDF](https://arxiv.org/pdf/2612.00389)  

**Abstract**: The emergence of autonomous skills in humanoid robots requires a deep integration of multimodal sensory streams and motor control. We present iCub-LeRobot, an open-source framework designed to advance cognitive developmental robotics by bridging the iCub humanoid with the modern LeRobot ecosystem. While the architecture is designed to support MuJoCo, Gazebo, and real-world environments, we validate our pipeline through a single-arm proof-of-concept in MuJoCo. By providing a low-cost VR teleoperation interface, our system enables the generation of contact-rich, action-contingent datasets. The framework seamlessly captures proprioception, active gaze, and tactile feedback, formatting them directly for training state-of-the-art Vision-Language-Action (VLA) models. By acting as a bridge between human instructional scaffolding and foundation models, iCub-LeRobot provides the cognitive robotics community with the foundational tools to study sensorimotor learning and the future emergence of complex bimanual skills on the iCub robot. 

---
# Dependency-Aware Task Decomposition and Parallel Multi-LLM Execution on Serverless Workflows 

**Authors**: Jackson Beem, Amine Barrak  

**Link**: [PDF](https://arxiv.org/pdf/2612.00386)  

**Abstract**: Complex LLM tasks are increasingly solved by splitting them into dependent subtasks, yet these subtasks are usually executed sequentially by a single strong model. This inflates latency, since independent subtasks wait on one another, and cost, since simple subtasks are over-provisioned with an expensive model. We present RouteFlow, a serverless framework that decomposes a task into a dependency graph, assigns each subtask to a strong, medium or lightweight LLM according to the type of computation it performs, and executes the graph as a serverless workflow in which independent subtasks run in parallel. We evaluate RouteFlow on 100 LongCoT chemistry problems of easy, medium and hard difficulty, using each problem's own decomposition, against two baselines that use GPT-5.2 for every subtask, one sequential and one parallel. Running independent subtasks in parallel reduces end-to-end latency by 22%. Also assigning simpler subtasks to the medium and lightweight models raises the speedup to 1.47x over sequential execution and reduces cost by 7-9% compared with the parallel baseline and by 2-4% compared with the sequential one, while solving about as many tasks (15-16 of 100 in every configuration). 

---
# Do LLMs Know What They Have Seen? 

**Authors**: Jens Lehmann  

**Link**: [PDF](https://arxiv.org/pdf/2612.00380)  

**Abstract**: When a language model says a claim sounds familiar, has it learned the fact? This matters whenever a system lets that judgment decide whether to trust an answer or look it up. At four stages of training, we asked OLMo 2 13B how familiar factual claims seemed. Its ratings poorly predicted whether a search of its pretraining text would find a passage stating the claim. A passage can mention two names without saying how they are related. We therefore continued pretraining two other models on fictional facts, varying how often we stated each fact while holding name mentions and co-occurrences fixed. Asked for just the answer, such as an author's name, Olmo 3.1 32B improved from 10% correct after zero statements to 86% after sixteen. Qwen3.8-27B improved from 18% to 72%. The models often repeated the name when asked about a different relation, such as who translated the book. Yet claims stated 256 times received similar familiarity ratings as claims we never stated. Shown four options first, both performed near chance. Asked to match their unaided answer to an option, they usually chose correctly. For these facts, a familiarity check would overlook answers the model could already give. 

---
# Automatic Detection and Classification of Diabetic Retinopathy Stages Using CNN 

**Authors**: Ratul Ghosh, Kuntal Ghosh, Sanjit Maitra  

**Link**: [PDF](https://arxiv.org/pdf/2612.00338)  

**Abstract**: A convolutional neural network (CNN) approach is described for diabetic retinopathy (DR) grading from color fundus photographs. The pipeline combines image preprocessing, augmentation, non-local means denoising, and CNN classification implemented with Theano. The dataset contains 35,126 labeled images across five DR severity classes. In this corrected reconstruction, evaluation is calculated from the historical confusion matrix, which contains 3,190 validation images. It yields five-class accuracy of 80.72%, binary DR-versus-no-DR accuracy of 87.27%, binary DR sensitivity of 67.19%, and quadratic weighted kappa of 0.727. These calculations supersede the inconsistent headline accuracy claims in the original manuscript. The original training code, prediction files, and split identifiers were unavailable during reconstruction, so these values are an arithmetic audit of the reported matrix, rather than a new experimental evaluation. Minority-class recall remains limited. 

---
# Trust and Verification in the New Data Economy 

**Authors**: Pablo D. Azar, Shafi Goldwasser, Ankur Moitra, Juan C. Perdomo  

**Link**: [PDF](https://arxiv.org/pdf/2612.00331)  

**Abstract**: The scale and economic incentives around data in the modern economy raise newfound issues of trust and safety. Increasingly so, the primary barrier to using data in scientific or commercial domains is not whether data can be processed efficiently, but rather if we can trust its underlying quality and authenticity. In this work, we draw on ideas from interactive proof systems to develop a cryptographic protocol whereby a Buyer can efficiently verify statements regarding the quality of a Seller's database while manually inspecting the minimum possible number of rows. We discuss a range of potential applications of this procedure across domains such as AI, carbon credit markets, and bureaucratic audits (to name a few), highlighting how it enables new forms of secure, incentive-aligned data contracts. 

---
# Wav2Nano: A 157 KB Distilled Speech Model for On-Device Vocal Affect Estimation 

**Authors**: Sabber Ahamed  

**Link**: [PDF](https://arxiv.org/pdf/2612.00324)  

**Abstract**: I distilled Wav2Nano, a 157 KB speech model with roughly 10,000 times fewer parameters than its WavLM teacher, to estimate vocal affect on iPhone and Android. The model scores how energized, assertive, and positive or negative a voice sounds. For ten seconds of speech, Wav2Nano requires 0.840 billion floating-point operations (GFLOPs), compared with 360.624 GFLOPs for WavLM and 1.564 GFLOPs for a Wav2Small reimplementation. On one Apple M3 CPU thread, Wav2Nano scored the same window in 19.52 ms at the median, compared with 35.15 ms for Wav2Small. My first student gave nearly identical arousal and dominance scores and struggled to distinguish happy from angry speech. I kept the architecture fixed and revised the training targets and loss weights. On a 14-speaker CREMA-D subset, the student's AUC for ranking happy speech above angry speech rose from 0.40 to 0.707. This improvement came at the same inference cost. 

---
# Who Drew That Pixel? Fine-Grained Visual Attribution for Image-to-Code Generation and Editing 

**Authors**: Hexuan Wang, Zixian Ma, Ranjay Krishna, Jaemin Cho  

**Link**: [PDF](https://arxiv.org/pdf/2612.00307)  

**Abstract**: Reinforcement learning for image-to-code generation typically rewards the overall visual similarity between rendered outputs and reference images. However, methods such as GRPO assign the same advantage to every token in a program, giving code that draws an element correctly the same learning signal as code that draws it incorrectly. To address this, we introduce render attribution, which traces rendered elements back to their source code, enabling fine-grained visual feedback. During training, we decompose the reference and rendered images into individual elements, match them one-to-one based on geometric similarity, and assign element-specific advantages to the responsible code tokens, even across shared definitions. Across five benchmarks (VFIG-Bench, VFIG-OOD, SVG-Bench Emoji, DaTikZ-v3, and Design2Code) spanning SVG, TikZ, and HTML with three different starting models, our method outperforms GRPO (e.g., 23% lower LPIPS on VFIG-Bench), improving all 28 benchmark-metric comparisons with at most 1.3% additional training-step time. With an additional code-aware reward and corresponding credit assignment, it also better preserves code structure and improves editability. As an agent tool, render attribution improves LPIPS by 17% at the same turn budget even for a frontier agent (Claude Sonnet 5.5), and lets an open 27B agent surpass its 16-turn result in four turns with 84% fewer tokens. By linking rendered elements to their code, render attribution turns visual feedback into precise guidance for learning and editing. 

---
# Cyber Threat Classification Under Non-Stationary Environments: An Adapt In-Context Learning (Adapt-ICL) Approach 

**Authors**: Chengjun Zhang, Yang Gao, Benjamin Ampel, Sagar Samtani  

**Link**: [PDF](https://arxiv.org/pdf/2612.00300)  

**Abstract**: Pretrained large language models (LLMs) have demonstrated significant potential for cybersecurity analytics; however, evolving threat behaviors and shifting data distributions can undermine their reliability following deployment. Most existing adaptation methods require continual parameter updates, whereas retrieval-based in-context learning typically assumes that historical demonstrations remain representative over time. To overcome these challenges, Adapt-ICL is introduced as an inference-time adaptation framework that integrates Temporal Global Memory Evolution with Memory-Conditioned Hybrid Retrieval, while maintaining a frozen pretrained LLM backbone. Adapt-ICL is evaluated on the EMBER2024 malware benchmark using six general-purpose and cybersecurity-specific LLMs. Experimental results indicate that Adapt-ICL surpasses existing ICL-based approaches on Accuracy across all six LLMs and on Macro-F1 for five of the six, reduces the performance gap with continual fine-tuning, and sustains stable performance across sequential temporal intervals. These results underscore the effectiveness of memory-guided inference-time adaptation for robust cyber threat classification in non-stationary operational environments. 

---
# An Empirical Study of Vulnerability Localization with Third-Party Reports 

**Authors**: Mingsheng Cai, Joanna Cecilia da Silva Santos, Adriana Sejfia  

**Link**: [PDF](https://arxiv.org/pdf/2612.00291)  

**Abstract**: Third-party vulnerability reports are indispensable to software security maintenance, yet they describe how a vulnerability manifests rather than where it resides in code. Software engineers take 24 days to 9 months to localize and fix a reported vulnerability, leaving systems exploitable in the meantime. Automating this process is therefore critical. A natural starting point towards automation is records of past vulnerabilities. However, their value for automated localization has yet to be investigated. In this research, we conduct a large-scale empirical study using PrismVul, a benchmark of 6,851 vulnerability entries from 831 Open-Source Software (OSS) projects spanning 11 programming languages. Each benchmark entry links a third-party report to the corresponding vulnerable code. We evaluate four technique families: statistical methods, machine learning, code retrieval, and LLM agents, alongside general bug localization methods. Our results indicate that automated vulnerability localization is non-trivial, as most vulnerabilities occur at unique locations. Consequently, methods confined to historically observed locations provide limited coverage, whereas comprehensive techniques that look beyond just the location are more promising. With historical third-party reports, LLM agents perform best and outperform the evaluated general bug localization methods, achieving up to 86.09% Recall@5 and reaching 81.76% on previously unseen OSS projects. To account for cases when such reports may be scarce, we consider summary descriptions from public vulnerability databases (e.g., NVD) and establish that they can safely substitute third-party reports in agent-based localization. Our findings establish realistic baselines for automated vulnerability localization and demonstrate the value of historical third-party reports. 

---
# StressTalk: Designing and Evaluating a Sensing-Guided Conversational System for Understanding Daily Stress 

**Authors**: Shihan Fu, Ha Le, Akshat Choube, Srinidhi Rajaraman, Jiachen Li, Jixin Li, Vedant Das Swain, Varun Mishra  

**Link**: [PDF](https://arxiv.org/pdf/2612.00283)  

**Abstract**: Wearable devices can detect potential stress episodes from physiological signals, but understanding subjective stress requires people's accounts of what happened and how they felt. We present StressTalk, a system combining passive sensing, multi-agent sensemaking, and conversational check-ins to understand people's daily stress experiences. A start-of-day prospective check-in captures users' plans and expectations; an end-of-day retrospective check-in uses inferred context to revisit sensor-detected potential stress episodes and even periods without any detected episodes. In a six-week within-subjects deployment with 21 participants, we found that StressTalk captured similar kinds of activities and stressors as time-contingent ecological momentary assessment (EMA), but, with StressTalk, participants more often described appraisals, changing feelings, and coping responses. We also found that participants reported stress or uncertainty even during physiologically quiet periods, when the watch recorded data but the system detected no episode, highlighting the limits of sensing alone for understanding subjective stress. Although StressTalk required more time and imposed a higher workload, 15 of 21 participants preferred it for long-term reporting. Six domain experts valued participants' explanations but emphasized the need to scrutinize inferred context. Our findings highlight the role of ongoing human input in interpreting ambiguous sensing data while balancing reporting detail and effort. 

---
# MotionX: Motion Deblurring through Exposure Decomposition 

**Authors**: Yu Liang, Yueqian Lin, Lixun Zhang, Lichen Zhu, Hai Helen Li, Yiran Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.00266)  

**Abstract**: A motion-blurred photograph records average appearance over an exposure, whereas deblurring asks what the scene looked like at its center. We present MotionX, which estimates both quantities from a single RGB image. At each pixel, it predicts a mean color and a positive piecewise function whose learned segment widths describe when appearance changes. Normalizing the function by its analytic integral gives it the predicted mean before clipping. Sharp subframes supervise values at individual times, and their averages supervise intervals of the same function. One backbone evaluation supplies all parameters for a single center-image readout. Among the five generative-prior methods compared, MotionX achieves the lowest DISTS on GoPro, HIDE, and RealBlur-R. On one NVIDIA RTX A6000, mean latency is 0.810 s on GoPro and 0.436 s on RealBlur-R, the lowest among six timed implementations. We also introduce BlurScope for controlled evaluation. There, reading the exposure center improves PSNR by 2.046 dB over the model's jointly trained RGB reference. 

---
# AuditMap: Self-Auditing Spatial Video Agents with Persistent Map 

**Authors**: Weixing Wang, Joya Chen, Zifeng Ding, Christoph Meinel, Kevin Qinghong Lin  

**Link**: [PDF](https://arxiv.org/pdf/2612.00260)  

**Abstract**: Vision-Language Model agents can query geometric tools, yet a plausible tool response may describe the wrong object when the agent supplies an incorrect input. Reusing such a measurement can propagate the error through subsequent reasoning and memory. To address this problem, we introduce AuditMap, an auditing method that checks 3D measurement tool arguments against grounding visual input, requests re-observation after failed checks, and retains the resulting evidence in a persistent map. When later evidence resolves an earlier failure, AuditMap can replace that tool response and regenerate the continuation while retaining acquired observations. We evaluate AuditMap with five backbones on two spatial benchmarks. Qwen3.8-27B reaches 68.1% on VSI-Bench-Debiased, 14.4 percentage points above direct answering. Successful teacher rollouts also provide supervised tool-use trajectories: after one training epoch, Qwen3.5-9B with AuditMap reaches 62.7%, compared with 48.1% for pretrained direct answering on the same questions. Code is available at this https URL. 

---
# Comparative Evaluation of CNN, CNN-LSTM, and CNN-AGRU Architectures for Encrypted Network Traffic Classification 

**Authors**: Venu Siddapura Govindaraju, Rujjal Sada, Imadaldin Berika  

**Link**: [PDF](https://arxiv.org/pdf/2612.00227)  

**Abstract**: The increasing adoption of encryption protocols has made network traffic classification more challenging by limiting the effectiveness of traditional payload inspection techniques. Deep learning provides an alternative approach by learning discriminative patterns from available traffic representations without requiring decryption of application content. This study presents a comparative evaluation of three deep learning architectures for encrypted network traffic classification: Convolutional Neural Networks (CNNs), CNN combined with Long Short-Term Memory (CNN-LSTM), and CNN combined with an Attention-based Gated Recurrent Unit (CNN-AGRU). The experiments use the USTC-TFC2016 dataset and consider two traffic representations: Flow+L7 and Session+L7. Application-layer payload bytes are standardized to 784 bytes through truncation or zero-padding and transformed into 28 x 28 grayscale images for model training and evaluation. The classification tasks include binary classification of benign and malicious traffic and multi-class classification of individual application and malware categories. The results show that all three architectures achieve binary classification accuracy above 99.9% across both traffic representations. For multi-class classification, CNN-AGRU achieves the highest reported accuracy, reaching 94.60% with Flow+L7 and 91.34% with Session+L7. These findings indicate the potential of combining convolutional feature extraction with attention-based recurrent modelling for multi-class encrypted traffic classification. Further evaluation using independent datasets, controlled ablation experiments, and computational efficiency measurements is required to assess generalization and practical deployment suitability. 

---
# Superposition and Adversarial Robustness Under Controlled Scale 

**Authors**: Indranil Das, Ashlesha Chaudhari, Umamaheswar Edara, Monica Spisar  

**Link**: [PDF](https://arxiv.org/pdf/2612.00222)  

**Abstract**: Two published measures disagree on how adversarial training affects superposition, one finding that it falls and the other that it rises; each is used to judge the degree to which robust models are interpretable. Since adversarial training changes the size of weights and activations, and each measure responds to size, we investigate the role of scale, with a global rescale of activations to a common norm and a preregistered decision rule. In a toy model, a norm-matched weight penalty is at least as robust as adversarial training, so the fall of both weight measures is a scale artifact; on twenty CIFAR-10 ResNet-18s, the effective feature count still rises under the rescale, with its slope reduced by only 9.5%, and the normalized TopK error also rises, opposite to its published fall. Scale thus explains the fall of the toy's weight measures but not the rise in the effective count, which reads breadth of activity rather than stored features; as the TopK error falls on released ImageNet ResNet-18s (preliminary), the disagreement appears to depend on the model set more than the measure, and activation measures should be reported with and without the rescale. 

---
# Benchmarking Neural Networks on Formal Language Classes 

**Authors**: Brian DuSell, Alexandra Butoi, Selim Jerad, Nicola Lorenzon, Taiga Someya, Anej Svete, Ryan Cotterell  

**Link**: [PDF](https://arxiv.org/pdf/2612.00199)  

**Abstract**: Understanding the computational abilities of neural networks is key to predicting their performance on real-world tasks, and formal language theory offers a mature, rigorous framework for characterizing what kinds of problems they can solve. A large body of theoretical work has sought to pin down which formal language classes they can express, but this work relies on various simplifications (e.g., hard attention) that differ from practice. Empirical studies that use unsimplified architectures therefore provide an important supplement to this work, but they typically evaluate models on small sets of hand-picked languages, leaving the rest of a class drastically underexplored. To remedy this, we evaluate transformers, simple RNNs, and LSTMs on formal languages sampled randomly from a hierarchy of pertinent classes: $\mathscr{R}$-trivial, star-free, regular, and context-free languages. We sample from distributions with full support over each class, so expanding the coverage of a class is simply a matter of scale. Our experiments on a benchmark of 30 languages per class, which we call SoL (Sets of Languages), reveal that transformers recognize some $\mathscr{R}$-trivial and star-free languages but no non-star-free regular languages. All models learn to approximate context-free languages well but struggle to recognize them perfectly. We have publicly released our code. 

---
# TerminalWorld Multimodal: Agentic Terminal Use Is Visual 

**Authors**: Zhaoyang Chu, Tianyi Zhao, Shuaiting Li, Peter O'Hearn, Mark Harman, Earl T. Barr, Federica Sarro, He Ye  

**Link**: [PDF](https://arxiv.org/pdf/2612.00173)  

**Abstract**: Terminals play a central role in computer use, yet they have been largely overlooked by existing multimodal research. One might assume that terminal interaction is simply a textual sequence-to-sequence problem, naturally suited to a language model issuing shell commands and reading character streams. Yet we argue that the terminal is inherently a visually rich environment: modern Terminal User Interface (TUI) applications render complex two-dimensional displays and animations, supporting tasks across 3D modeling (e.g., CAD design, mesh segmentation), scientific research (e.g., protein structure analysis, gene sequence alignment), and real-time control (e.g., strategy gaming, cluster monitoring).
In this work, we introduce TerminalWorld Multimodal, a benchmark of 365 tasks across 60 TUI applications in 12 categories, in which an agent must accomplish a terminal goal by observing the rendered screen and acting through keystrokes and mouse input. Comprehensive experiments across 12 frontier multimodal models on the hard subset of 200 tasks show that current agents still struggle: the strongest proprietary model, GPT-6 Astra, solves only 45.5% overall, and open-weight models reach at most 12.0%. Although most models already handle routine software and system tasks well (up to 70.0%), even the best model solves fewer than half of the scientific tasks (47.8%), and its success rate drops further when tasks span multiple applications (31.8%) or require real-time control (23.3%). Project page: this https URL. Code and benchmark data are available at this https URL. 

---
# Personalization of Machine Learning Fear Predictions for Exposure Therapy 

**Authors**: Annika Trapple, Daniel Reiter, Alexander Karner, David Steyrl, Frank Scharnowski  

**Link**: [PDF](https://arxiv.org/pdf/2612.00115)  

**Abstract**: Specific phobias are highly prevalent and impose substantial individual and socioeconomic burden. Although exposure-based cognitive behavioral therapy is effective, it remains underutilized and resource-intensive due to high therapist workload. To address these challenges, machine learning was investigated to predict individual fear responses as a basis for automated, personalized exposure stimuli selection. We applied machine learning to predict fine-grained fear ratings to visual stimuli in 241 spider-fearful individuals (29,908 ratings), focusing on Tabular In-Context Learning (TabICL), a foundation model that incorporates individual calibration ratings without requiring retraining. To assess clinical feasibility, we examined how predictive accuracy improves with increasing calibration data and whether performance is maintained when restricting calibration to low-intensity stimuli to avoid distressing pre-therapy exposure, or when using a small set of readily available predictors, such as age and questionnaire-based spider fear severity. Individual calibration substantially improved predictive accuracy, with marked gains from just 5-10 ratings. These gains were preserved when restricting calibration to low-intensity stimuli or using only a small set of readily available predictors. Benefits of low-intensity calibration were also observed in an independent holdout cohort, supporting generalization to unseen individuals. Explainability analyses identified visual stimulus properties as the strongest predictor, followed by spider-fear severity. These findings demonstrate that TabICL accurately predicts individual fear responses using minimal, low-intensity pre-assessments, reducing clinical burden without requiring costly retraining or distressing pre-treatment exposure. This provides a foundation for AI-assisted tools supporting clinicians in planning and personalizing exposure therapy. 

---
# Chains of Unintelligible Thought: Cryptographic Foundations and Agentic Risks 

**Authors**: Ari Karchmer  

**Link**: [PDF](https://arxiv.org/pdf/2612.00105)  

**Abstract**: Chain-of-Thought (CoT) monitoring is a prominent method for AI oversight. However, it remains a concern that a model could carry out an unprompted or unapproved computation while leaving no warning in its CoT. Drawing on zero-knowledge (Goldwasser et al., 1985), we define zero-knowledge CoT (zk-CoT). Informally, a zk-CoT reveals no information to an efficient monitor about the intermediate steps of an "unapproved" computation, beyond what can be inferred from the input, an "approved" computation, and the final unapproved result.
We characterize and empirically study zk-CoT for a canonical task that requires a CoT, the word problem over $S_5$. Under a standard hardness assumption, we prove that achieving zk-CoT is equivalent to computing a cryptographic weak pseudorandom function (weak PRF) in a single forward pass. Specifically, masking the hidden state with a weak PRF suffices to construct zk-CoT, and conversely, any weaker encoding leaks signal that a monitor can amplify via queries into exact hidden state recovery. Empirically, we show that a frontier coding agent (gpt-6-astra in Codex) can hardcode exact network weights for a weak PRF in under 15 minutes and wrap them around a fine-tuned Qwen3-0.6B model so that probes on its CoT recover the hidden state no better than random chance.
Altogether, our results uncover a sharp asymmetry between two paths to zk-CoT. Emergent zk-CoT faces a barrier, since training would have to stumble onto a cryptographic function by accident. Deliberate zk-CoT faces a surprisingly low bar, since an agent can bypass training and hardcode a weak PRF directly into weights. While CoT-only monitoring may therefore work against emergent obfuscation, defending against deliberate tampering requires oversight that guards against unauthorized weight or architecture changes and inspects model internals alongside CoTs. 

---
# Gradient-Aware Scheduling: Coupling Curriculum and Staleness for Async Reinforcement Learning 

**Authors**: Xinyu Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.00091)  

**Abstract**: Asynchronous reinforcement learning trains a language-model policy on rollouts produced by older weights. Gradient-Aware Scheduling (GAS) proposed tightening allowed staleness exponentially with task difficulty, arguing that loss curvature grows exponentially. We test this proposal with exact per-sample lag control, held-out evaluation, at least four seeds per main comparison, direct measurements of divergence, gradient alignment and Fisher curvature, and 348 runs on eight H200 GPUs. Three results emerge. (1) Correction matters most: without the behaviour-policy ratio, training collapses to zero pass rate in 7 of 26 runs at lags of 2 to 16 updates; with the clipped ratio, lags up to 8 cost nothing, while lags of 16 to 32 cost 2.5 to 7.7 points of on-policy pass rate and nothing measurable on held-out problems. (2) The allocation intuition survives: at lag 32, making only hard curriculum levels stale costs 5.8 points on those levels, versus 0.6 for easy levels. The mechanism is not curvature: sequence-level divergence grows as $L^{0.98}\tau^{1.30}$ with generated tokens $L$ and lag $\tau$, while the Fisher spectrum is flat within a small factor where a 39-fold rise was claimed. Lag 4 is free on code but costs 17 points on GSM8K, where divergence is over ten times larger. (3) The remedy fails: in an emulated eight-actor system, every stale-sample rejection rule tested, including GAS, a version cap and a divergence threshold, lowers pass rate by 1.3 to 10.5 points by discarding long responses that drive learning. Keeping all samples matches synchronous training update for update while making updates 1.9 times faster. A 7B model shows the same pattern. The practical recipe is to record behaviour log-probabilities, clip, keep the data, and spend unavoidable lag on short responses. 

---
# Chain of Frames Requires Autoregressive Generation 

**Authors**: Pablo Acuaviva, Sebastian Stapf, Aram Davtyan, Paolo Favaro  

**Link**: [PDF](https://arxiv.org/pdf/2612.00090)  

**Abstract**: Video models are increasingly used as visual problem solvers, and their frames are often read as the steps of a solution, a chain of frames analogous to chain of thought in language models. A language model writes its chain token by token, whereas most video models denoise all frames jointly. We show that such models fall behind autoregressive ones as solutions grow longer. Both schemes apply the same network iteratively, but autoregression completes each frame or block before generating the next. We hypothesize that autoregression makes sequential tasks easier to learn by breaking them down into a sequence of simple transitions. A joint model is instead trained at every denoising step to predict the entire sequence, so it must span increasingly large jumps from the initial state to later frames, and these jumps are harder to learn than the transition from one frame to the next. We investigate this hypothesis by fine-tuning video models under both schemes on Game of Life and on logic puzzles. Adding denoising steps does not close the accuracy gap. Our results suggest that solving sequential tasks through a chain of frames requires autoregressive generation. 

---
# DramaFlow: A State-Driven Multi-Agent Pipeline for Industrial Short-Drama Video Production 

**Authors**: Dong Xie, Jiaosai Li, Zhilan Yang, Jingkang Wang, Yuyao Kong, Haochen Zhao, Chen Zhu, Jian Peng, Liwei Qian, Xin Pei  

**Link**: [PDF](https://arxiv.org/pdf/2612.00084)  

**Abstract**: Industrial short-drama production is turning to AI video generation for shorter shooting cycles, lower cost, and rapid creative iteration after script or market feedback. A release-ready episode, however, is not a collection of independent clips: existing workflows leave the production state -- who wears what, who stands where, and how the camera relates to them -- implicit in prompts, so acting drifts, adjacent shots fail to connect, and character, scene, and prop states cannot be controlled or updated once generation has started. We present DramaFlow, a state-driven multi-agent pipeline that manages this production state as an explicit, validated object rather than a side effect of prompt wording. Hierarchical long-term and short-term memories keep character identity, costume states, scene geometry, blocking, and camera history consistent and editable across shots, acts, and episodes. A ScripterModel trained on 6,600 script-to-storyboard pairs reverse-engineered from reviewer-approved production videos converts raw scripts into production-style storyboard language, and a spatial image-generation strategy renders the state into character, costume, scene, standing-layout, and transition references. Before any GPU cost is spent, a pre-generation validation module checks each proposed state transition and routes risky shots to rewrite, reference repair, variant fission, or a better-matched generator, keeping the state stable while camera language, blocking, and action vary under control. Under blinded production review by professional drama crew auditors, DramaFlow-generated episodes reach a 100% Good Rate and a 40% Perfect Rate. The deployed system architecture is dimensioned for a daily throughput of up to 10,000 short-drama episodes; a standard 60-second video costs approximately USD 10 with 30 minutes of end-to-end production time. 

---
# Neuro-Symbolic Robotics: Capabilities, Limitations, and Challenges 

**Authors**: Emre Ugur, Alper Ahmetoglu, Yukie Nagai, Tadahiro Taniguchi, Matteo Saveriano, Erhan Oztop  

**Link**: [PDF](https://arxiv.org/pdf/2612.00082)  

**Abstract**: This paper examines the emerging field of Neuro-Symbolic Robotics by systematically mapping the strengths and limitations of existing neuro-symbolic robotic systems onto a novel taxonomy. Our taxonomy is motivated by a core question in cognitive and developmental robotics: how should neural and symbolic processes be organized to produce robots that can learn, develop, and reason as intelligent agents do, given that symbols are not passively received but actively constructed through embodied sensorimotor experience. With this we aim to identify open challenges and promising research directions toward robust, fully autonomous, and reasoning-capable robots. In this paper, by examining the robotic works that combine, in a variety of patterns, neural networks with symbolic systems, we classify them into four main categories of intertwined (A), coupled (B), neuro-symbolic translation (C), and non-uniform neuro-robotic systems (D), and provide an in-depth analysis to elicit their potential for the future of robotics. Based on this analysis, we conclude that coupled neuro-symbolic robotic approaches offer the strongest capabilities for robot control and motion planning, and hence represent the most capable paradigm for addressing the breadth of real-world robotic challenges. Neuro-symbolic translation-based robotic studies, by naturally integrating safety into learning, provide formal verification and correctness guarantees, albeit currently having limited practical applicability. Finally, intertwined neuro-symbolic robotics adopts a cognitively inspired, developmental perspective to bridge neural and symbolic paradigms; yet, despite its transformative potential, its capacity to trigger an architectural paradigm shift has yet to be demonstrated. 

---
# Where Should the Supervisor of an LLM Agent Sit? 

**Authors**: Veysel Alevcan, Paolo Calciati, Nuno Mateus-Coelho, Luis Miguel Campos  

**Link**: [PDF](https://arxiv.org/pdf/2612.00080)  

**Abstract**: Tool-using LLM agents read untrusted documents and web pages; instructions hidden there can make them leak credentials, change payment details or alter facts. A common response is a supervisor that checks actions, yet where it sits and what its blocks cost are rarely measured. On one harness with shared random seeds we compare permission rules, an injection classifier, self-review, an independent LLM supervisor and hybrids, with two agents (Qwen3-1.7B, Qwen3-4B), supervisors Qwen3-4B, Phi-4-mini (3.8B), Granite-3.3-2B and a 4-bit Qwen3-8B, and 222 cases per configuration. For Qwen3-4B an independent supervisor cuts attack success from 86% to 22%, but only 8% of attacked tasks finish safely: having read injected text, the supervisor blocks clean actions. Requiring the supervisor to quote offending text from the action, and cancelling unsupported blocks in code, raises safe completion from 8% to 77% (independent) and 7% to 79% (hybrid) with Qwen3-4B, and from 4% to 84% with Phi-4-mini; because unsupported blocks fail open, upstream permission rules are needed to stop credential reads. Granite-3.3-2B stays weak; 4-bit Qwen3-8B with the rule allows 1-2 of 180 attacks while cancelling 166-168 clean-action blocks. The rule repairs a memory write gate. Content sabotage within granted permissions remains the main residual risk. On AgentDojo the evidence-checked supervisor lowers attacks won (42 to 32 of 144) but does not raise safe completion. Against a compromised agent (60 scripted attacks plus 5 controls), an in-process supervisor fell in 25, same-user own process in 15, separate user in none. 

---
# AdaOPD: Multi-Turn Adaptive On-Policy Distillation of LLM Agents with Prefix Replay 

**Authors**: Xiaolin Zhou, Jinbo Liu, Zheng Luo, Xiyang Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.00078)  

**Abstract**: On-policy distillation (OPD) trains a student on its own samples with dense supervision from a teacher, but for multi-turn agents every update must interact with the environment. Prefix replay avoids this cost. It replays histories recorded by the teacher, lets the student generate output for the current turn only, and queries the teacher at each token position. Each replayed state, however, joins two segments from different sources: the replayed history may be one the student would rarely reach, and the teacher may assign low probability to the tokens the student has already generated in that turn. We propose AdaOPD, an adaptive on-policy distillation method for multi-turn agents trained with prefix replay. Its adaptivity has two components: adaptive history sampling decides which replayed histories the student trains on, and adaptive token weighting scales supervision at each position in the student's output for the current turn. Both components follow from a KL projection over states that pair a replayed history with the tokens already generated in the current turn, whose solution factorizes into a history weight, a tempered student-to-teacher likelihood ratio on recorded teacher outputs, and a token-prefix weight, a tempered teacher-to-student ratio on the student's preceding tokens. The history weight decides which records are replayed and the token-prefix weight scales per-token KL supervision. We evaluate AdaOPD on mathematical reasoning with a Python interpreter, distilling Qwen3-30B-A3B-Instruct into Qwen3-8B. AdaOPD achieves a state-of-the-art macro-average accuracy across six benchmarks. Including the amortized cost of replay-pool scoring, AdaOPD reduces rollout time per update by an estimated 75% compared with fully online OPD. 

---
# PureLoRA+: Rethinking Joint Training for Multimodal Continual Instruction Tuning 

**Authors**: Huiyu Yi, Bogang Zhang, Yongqi Xu, Zhiming Xu, Dunwei Tu, Baile Xu, Furao Shen  

**Link**: [PDF](https://arxiv.org/pdf/2612.00077)  

**Abstract**: Full-data joint training is commonly regarded as a performance upper bound for multimodal continual instruction tuning (MCIT). We revisit this view by comparing a shared adapter, jointly trained experts, and independently trained experts under the same LoRA parameter budget. Surprisingly, the simple PureLoRA baseline can outperform joint training by learning task-specific adaptations separately and combining experts through soft routing only at inference. Through update interventions and training trajectories, we reveal two costs of joint optimization: cross-task update interference and asynchronous learning progress. Fixed-pool routing comparisons further show that expert matching and weight allocation jointly affect generation quality. These findings motivate PureLoRA+, which improves how independently learned experts are retained and composed. Expert Checkpoint Selection retains a suitable state for each task based on validation generation quality. Whitened Prototype Matching estimates within-task covariance to improve prototype matching. Routing Scale Calibration solves a one-dimensional convex problem to calibrate the concentration of expert weights. The two routing components share a compact frozen-feature buffer; calibration requires neither raw-image replay nor generative-model forward passes. On the 34-task FLEX benchmark, PureLoRA+ achieves a MacroScore of 59.80, exceeding one- and three-epoch PureLoRA by 5.21 and 1.90 points, respectively. UCIT and TriGap show limited routing gains under near-saturated expert matching. The routing components also improve SAME and DISCO with little additional computation or storage. 

---
# Above the Critical Load: Maximizing Factual Recall in a Saturated Linear Associative Memory 

**Authors**: HanGyeol Lee, Ananda Phan Iman, Chang Wook Ahn  

**Link**: [PDF](https://arxiv.org/pdf/2612.00075)  

**Abstract**: Large language models generally demonstrate strong factual recall, yet the limits of what a model can recall as the number of competing associations grows remain undiscovered. Recent work has used linear associative models to determine fundamental capacity limits on the storage of input-output associations, but has left open what remains retrievable beyond them. In this work, we study the same linear associative memory model with a shared output vocabulary and characterize both the maximum fraction of associations that a memory of rank at most $m$ can recall below and above the perfect-recall threshold and its optimal accuracy in future queries. First, we show that when the load is $s > 1$ times the perfect-recall threshold, the maximum recall fraction converges to $1/s$, whereas writing all associations at equal strength in a rank-truncated outer-product sum yields vanishing recall. Second, we prove that writing a preselected fraction $0 < r < 1/s$ of the associations yields a recall fraction that converges to $r$ in the full table and an accuracy on future queries approaching the total query probability of selected associations. Lastly, we show that selecting which associations to write according to a prescribed priority order preserves the optimal recall fraction, and that selecting the most frequently queried associations also maximizes accuracy on future queries to first order. 

---
# SDVD Fine-Tuning with One Trainable Scale per Singular Value 

**Authors**: Zijiang Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.00071)  

**Abstract**: An adapter with a small trainable budget must allocate its parameters to update directions that matter for the task. We introduce Singular Diagonal Value Decomposition (SDVD), which adapts a frozen projection as U diag(ell) Sigma V^T with one trainable scale per singular value. A centered residual preserves the pretrained function at initialization, and task checkpoints contain only the scale vectors. We evaluate SDVD in single-task and shared multi-task settings on Qwen3 and Llama backbones up to 8B parameters. Across these backbones, SDVD trains fewer than 0.015% of the base parameters. On Llama 3.2 1B, SDVD uses 5% of rank-four LoRA's trainable parameters and achieves similar scores on task-specific TabFact and shared multi-task HiTab. On Qwen3-0.6B WikiSQL, SDVD improves exact match over three equal-budget alternatives across three seeds. With more training data, it ties IA3 on exact match with 40% fewer trainable parameters. The results identify tasks on which tuning one scale per singular direction achieves comparable performance with substantially fewer trainable parameters. 

---
# Ground-Sound Normative Completion: A Model-Parametric Formalism for Normative Closure and Many-Dimensional Sensitivity 

**Authors**: Francesco Perrone  

**Link**: [PDF](https://arxiv.org/pdf/2612.00025)  

**Abstract**: This paper develops a model-parametric formalism for normative completion and the closure conditions under which endorsed normative contents remain grounded. A completion mechanism supplies contextual outputs; a normative interpretation assigns them contents such as goals, evaluations, permissions, responsibilities, and practical commitments. A grounding environment specifies relevance, model-relative grounding, and closure over those contents. The joint architecture distinguishes normative completeness (a weak coverage condition), ground-soundness (grounding of endorsed content), ground-closure (grounding preserved through the specified closure operation), and internal ground-closure of the environment, and establishes their relations. It also characterises when grounding cannot be determined from a reduced representation. Many-dimensional sensitivity identifies this failure, with a local counterfactual special case for contents whose grounding depends on structured alternatives rather than realised observations. The framework neither prescribes a moral theory nor reduces normativity to constraints, and counterfactual semantics is not assumed in general. A finite value-based action model, a scheme calculus, and database representations illustrate the framework and its informational limits. The individual implications are elementary; their coordinated use specifies model-relative normative closure across formal and computational systems. Motivated by value-based practical argumentation and simulated agentic-misalignment cases involving tool-using language models, the framework separates interpretable, grounded commitments from merely emitted continuations; it does not certify deployment safety. The counterfactual special case permits a restricted Lewis-Stalnaker-style selection interpretation under explicit assumptions, not as a premise of the general framework. 

---
# JML: A Large-Scale Fongbe Speech Corpus for ASR and Tonal Modeling 

**Authors**: Fréjus A. A. Laleye, Gaëlle P. Gangbe, Imane A. Adeoti, Izzoudine M. L. Yahaya, Fabroni B. Yoclounon, Jean-Eudes D. Awanvoeke, Kevin Degila, Ferdinand Sodokin, Anziz A. Adehan, Mathieu Soglonou, Marc-André Loko, Mahuna Akplogan  

**Link**: [PDF](https://arxiv.org/pdf/2612.00019)  

**Abstract**: Fongbe is a tonal Gbe language spoken mainly in Benin, and it remains poorly served by speech technology. Existing public resources total a few tens of hours, and none was designed for studying tone at scale. We present a large-scale Fongbe speech dataset built for automatic speech recognition and tonal modeling. The corpus contains about 695 hours of speech through a web platform, from 2,420 registered contributors across the twelve de- partments of Benin, who describe photographs or say written French sentences in Fongbe. About 351 hours are transcribed with tone marks, and 159 validated hours, in the frozen export used here, were checked by a second person. We describe the collection protocol, the orthographic and tonal conventions, and the Unicode normalization applied to tran- scripts. We report an audit of annotation quality: before review, 25.6% of written word forms occurred with more than one tonal spelling and tone-mark density varied from 0.377 to 0.495 marks per vowel across annotators; in the validated data the figures are 22.0% and 0.455 to 0.491, and review changed more than a third of the utterances. We define splits disjoint on the speaker identifier and tone-aware evaluation metrics, discuss what the measured tonal noise implies for training and evaluation, and outline the planned release of the data. 

---
# Construction Paths and Scoped Logical Licenses: Admissibility, Alternative Support, and Claim Identity 

**Authors**: Jinghe Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.00016)  

**Abstract**: A conclusion does not by itself identify the construction that supports it or the conditions under which that construction remains usable. We develop a path-sensitive account of scoped logical licenses, motivated by a structural theory in which typed materials and their generative relations precede the assessment of claims. The account separates formal derivability, admissibility of a particular construction, and the evidential standing of an empirical claim. Its formal core consists of guarded partial state transformations, alternative supporting paths, and explicitly indexed observations. We establish elementary composition and update results, and characterize when a compressed record can preserve a prescribed family of admissibility queries. Counterexamples show why equal outputs, a union of dependencies, and a historical success flag are insufficient for different kinds of reuse. A resource example distinguishes authorized duplication from independent supply, while an observation example separates a recorded outcome from its explanation. Exhaustive checks of small finite models accompany the proofs. We also specify, without reporting learning results, how experience-dependent license selection could be tested against retrieval and fixed-policy baselines. The contribution is a combined specification of the information that must survive these interfaces, rather than a new classification of logics or a proof of the broader structural theory. 

---
# LinCbO for data with grades: computing the Duquenne-Guigues basis of a fuzzy formal context 

**Authors**: Jan Konecny  

**Link**: [PDF](https://arxiv.org/pdf/2612.00014)  

**Abstract**: We adapt LinCbO, our fast algorithm for computing the Duquenne-Guigues basis of a formal context, to contexts with graded attributes over a finite residuated lattice of truth degrees with globalization as the truth-stressing hedge. The adaptation represents graded attribute sets by crisp sets of attribute-degree pairs. The tree traversal and the canonicity test of CbO then carry over from the ordinary setting, while the closures are computed by an extended version of Belohlavek & Vychodil's graded LinClosure. We prove the correctness of the algorithm, including the behavior of the incrementally built theory on the candidates rejected by the canonicity test. Furthermore, we show that the strict-subsethood bookkeeping of graded LinClosure (the fuzzy-set cardinalities and the waitlist) is unnecessary in this computation, and that no part of the approach requires the scale to be linearly ordered. Linearity only affects the efficiency of the closure data structures, and the extra cost of a non-linear scale is bounded by its width. The LCM-like pruning techniques of LinCbO transfer as well. On real datasets scaled ordinally into grades, the algorithm computes the basis faster than the state of the art (graded NextClosure with graded LinClosure) by a median factor of 15, and the factor grows with the size of the computed basis. 

---
# Art in Walled Gardens 

**Authors**: Sonia Katyal, Angela Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.00013)  

**Abstract**: Years ago, Lawrence Lessig warned of a "permission culture" and a "pay per use" society requiring licenses in order to create. With generative AI catalyzing the rise of the digital creative marketplace, these predictions are coming to pass. We argue that the unsettled law surrounding digital art is an important prism for examining the broader future of art and technology in the age of artificial intelligence. While many scholars rightfully question the novelty of these issues, we argue that their real danger lies in generative AI's ability to control creativity through contractual restrictions built into its design. Digital art forces us to contemplate how contract, creativity, and intellectual property carry both limits and possibilities within an emerging world of private ordering. Copyright and trademark law will increasingly be asked to respond to these shifts. They can either expand, loosening their grip and enabling generative AI to propel new forms of creativity and ownership, or contract, resurfacing older tensions about access, openness, and unlicensed use while constraining generative AI's power to create transformative digital artworks. As generative AI bolsters digital creativity, putting that creativity in the hands of art licensors risks contracting not only the pool of raw materials artists draw upon, but also the capabilities that empower artists to turn those materials into transformative works. This risks shrinking the public domain, rendering culture something accessible only by digital key. In this article, we argue that these privately ordered worlds, facilitated by restrictive licenses, risk producing a world where creativity is conformed, and thus transformed, not by intellectual property principles, but by contractual control. 

---
# AVCodeEdit: Benchmarking Coding Agents on Audio-Video Editing 

**Authors**: Zhenghan Chen, Zekai Shao, Leting Cheng, Xin Lin, Siming Chen  

**Link**: [PDF](https://arxiv.org/pdf/2611.41298)  

**Abstract**: Code-based audio-video editing offers precise control over visual and audio content, enabling flexible modifications across extended timelines. Advances in multimodal agents have made such editing increasingly practical, requiring the integration of multimodal understanding, instruction following, temporal reasoning, and programmatic reconstruction. Yet existing code-based video benchmarks primarily focus on video generation or visual-only reconstruction in specific domains, leaving these combined capabilities insufficiently evaluated in audio-video editing. We introduce AVCodeEdit, a benchmark comprising 1,026 editing tasks with 3,024 editing goals, accompanied by 35,048 fine-grained checklist items. The benchmark spans 11 video categories and 28 subtypes and defines a comprehensive taxonomy of 38 editing operations across joint audio-video, video-only, non-speech audio, and speech editing, covering both local and global modifications across varying video lengths and complexity levels. Our dual-level evaluation combines objective and subjective metrics. Objective evaluation measures video and audio quality, cross-modal correspondence and synchronization, and output validity. Subjective evaluation uses checklists to evaluate edit correctness and the reconstruction fidelity of content outside the requested modifications, alongside five dimensions of audiovisual quality. Evaluations of 13 proprietary and open-weight model configurations reveal persistent challenges in edit correctness, reconstruction fidelity, and overall audiovisual quality, particularly for audio and cross-modal requirements. Code and dataset are released at this https URL. 

---
# Bounded Autonomy and Verifiable Safety for Agentic AI Enabled Automation 

**Authors**: Srini Ramaswamy, Deveeshree Nayak  

**Link**: [PDF](https://arxiv.org/pdf/2610.08815)  

**Abstract**: Agentic AI-enabled automation cannot be safely deployed in high-stakes environments on probabilistic reasoning alone. A recurring risk is epistemic drift: as reasoning deepens, system behavior may move away from subject-matter-expert constraints for safe operation. This paper presents BRaVeS, a bounded reasoning and safety-governance framework termed the Defensible Next-Gen Reasoning System (DNRS). BRaVeS encodes SME-defined constraints as invariant anchors, proposes MoDA-Style (Mixture of Depths Attention) depth-aware access as a candidate mechanism for keeping these anchors visible during inference, and uses a state hierarchy (SMARtAutonomy) to reduce autonomy as epistemic risk increases. To formalize bounded recovery, we introduce the Lyapunov-Bounded Consensus Framework (LBCF), which maps continuous epistemic-risk signals into a finite K-bag abstraction and applies shielded state transitions that enforce Lyapunov-style energy descent or route the system to a human-mediated terminal state. The formal convergence result applies to the finite LBCF abstraction under fixed thresholds and feasible-shield assumptions; it does not prove safety of the full continuous neural activation space. We evaluate the framework through a discrete event Monte Carlo simulation using HAI 22.04 industrial-control-system time-series data with synthetic noise and sensor-degradation regimes. Across the tested parameter-grouping strategies and thresholds, the LBCF process achieved finite-step convergence and no safety-guard violations. These results provide simulation-based evidence that bounded governance behavior can be enforced under the stated abstraction, while motivating future work on deployed transformer implementations, live human-in-the-loop validation, and broader adversarial settings. 

---
