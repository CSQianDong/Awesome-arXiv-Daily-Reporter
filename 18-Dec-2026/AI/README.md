# FrontierCutBench: Benchmarking AI Agents for Professional Video Editing and Creation 

**Authors**: Qingle Liu, Chunyu Liu, Wenyi Li, Deyao Hong, Yong Yan, Kaicheng Yang, Kaituo Feng, Mingju Gao, Zheng Jiang, Yizhe Chi, Youjie Zheng, Zhikai Wang, Jinxi Li, Cheng Qian, Shulin Tian, Bingxiang He, Xiangyang Wang, Lang Feng, Siqi Zhong, Qiran Liu, Calvin Xiao, Kaisen Yang, Huan-ang Gao  

**Link**: [PDF](https://arxiv.org/pdf/2612.29424)  

**Abstract**: Real-world video production requires an agent to close the entire loop: comprehend raw multimodal footage, plan cuts, invoke code or editing tools, and render a finished video. Existing benchmarks, however, isolate visual subtasks, short-clip diffusion edits, or text-only proxies. We introduce FrontierCutBench, an end-to-end benchmark of 225 real-world tasks across 9 categories spanning everyday post-production on short-to-long audiovisual footage alongside frontier Code2Video and programmatic creation, with editable project delivery and an analyzable evaluation protocol. Tasks are organized into three tiers of ground-truth determinacy: Deterministic tasks graded programmatically against exact targets (L1), Reference-Guided tasks combining reference checks with independent defect deduction (L2), and Open-Ended tasks evaluated through evidence-grounded rubrics calibrated to human judgment (L3). Across 13 evaluated agents, no system reaches 60/100 overall. Manus 2.0 ranks first overall, followed closely by GPT-6.3-astra and Gemini 4 Neon in the leading tier, with clear specialization across creative narrative editing (Manus 2.0), exact restoration and Code2Video synthesis (GPT-6.3-astra), and balanced cross-tier execution (Gemini 4 Neon). Across the vast majority of evaluated agents, programmatic video creation consistently outpaces real-footage post-production and long-horizon cutting, revealing fine-grained spatiotemporal precision and sustained narrative control as the decisive bottlenecks ahead. 

---
# Minimal Front-Door Adjustment Sets: Fast Algorithms for a Generalized Complete Criterion 

**Authors**: Benito van der Zander, Esfandiar Mohammadi, Maciej Liśkiewicz  

**Link**: [PDF](https://arxiv.org/pdf/2612.29405)  

**Abstract**: Front-door adjustment identifies causal effects from observational data even when the treatment and the outcome share unobserved confounders. Pearl's front-door criterion gives sufficient, but not necessary, graphical conditions for the validity of the front-door formula. Recently, Wu and Robeva proposed a generalized front-door criterion that admits strictly more front-door adjustment sets. We study its algorithmic aspects and reduce it to d-separation statements.
This yields linear-time algorithms for testing a given set, for finding an adjustment set, and for finding a minimal adjustment set, all under constraints $\bI \subseteq \bZ \subseteq \bR$, an $O(n(n+m))$ algorithm for finding an adjustment set of minimum size, and algorithms enumerating all adjustment sets and all minimal adjustment sets with delay $O(n(n+m))$. In contrast to Pearl's criterion, the generalized criterion is therefore not only more widely applicable, but also algorithmically simpler.
We extend the criterion and all algorithms to CPDAGs, with the same running times, and to MAGs and PAGs, after a preprocessing step that takes time $O(k(n+m))$ for $k$ children of the treatments.
Combined with a recent complete criterion of Freni, Henckel and Weichwald, our results show that the minimal generalized front-door sets are exactly the minimal sets for which the front-door formula identifies the causal effect, in all these graph classes. Hence, our algorithms also find minimal and minimum identifying sets and list all minimal ones.
Our techniques also improve the algorithms for finding a minimum d-separator or covariate adjustment set and for enumerating all minimal ones: our running time and delay time of $O(n(n+m))$ are never worse than the previously known bounds and better for sparse graphs. 

---
# Curse of Corpus: Do Models Reason Beyond Counting and Composition? 

**Authors**: Subrata Ashe, Thomas Rochman, Naren Nallapareddy, Adhithya Ravichandran  

**Link**: [PDF](https://arxiv.org/pdf/2612.29403)  

**Abstract**: Process reward models are often evaluated with step-level AUROC, computed per corpus or averaged over corpora. Under the absorbing-label convention, which marks the first incorrect step and every later step as incorrect, this number can reward a verifier that reads no reasoning but knows where a step sits in a solution. Pooled over several corpora, it also rewards knowing which corpus a step came from. Because AUROC is an average over pairs of steps, both shortcuts can be measured exactly. On our held-out set under absorbing labels, 93.84% of the pairs compare steps from different corpora, and a scorer that reads no text and knows only the corpus, fit on a separate split, reaches pooled AUROC 0.9228, against 0.9151 for a fine-tuned 31B verifier. Imposing absorbing labels on otherwise identical data raises the AUROC of a position-only score by as much as 0.3124. We propose A[hazard], a family of first-error metrics whose headline form keeps each solution only up to its first error and compares that error only with correct steps from the same corpus, at the same position, in solutions of the same length. Any scorer built from corpus, position and length then scores exactly 0.5, while two trained verifiers keep 0.7723 and 0.7304. In a pre-specified best-of-8 test, graded only by final answers, 19 pairs of scorers differ clearly in how often they pick a correct solution. The headline agrees with the test on 18 of these pairs, and pooled AUROC on at most 13. AUROC averaged over corpora agrees on all 19 with native labels but on as few as 11 with absorbing labels, while the headline is the same under either labeling. 

---
# Teaming Without Capitulation: Measuring How Human-AI Teams Co-Adapt 

**Authors**: Matthew Gombolay  

**Link**: [PDF](https://arxiv.org/pdf/2612.29398)  

**Abstract**: A long-standing goal of human--machine teaming is a team that performs better than its best member. Yet, a meta-analysis of 106 experiments found that human--AI teams, on average, outperform the human alone (Hedges' g = 0.64) while underperforming the better of the human and the AI (g = -0.23). We propose a novel mathematical framework for human--machine teaming in which co-adaptation itself can make teaming hard. We model a team as two partners who each adapt to the other through a mental model of the other. We build on a decomposition of game dynamics from the study of learning in multi-agent systems. Our key insight is that the team's joint update splits into a pull toward equilibrium and a curl, a rotation that appears when the two mental models disagree, even when both partners share the goal. Misaligned goals also create curl when the partners' models of the task let their actions interact. When the disagreement is large enough, the curl turns the team around its equilibrium on every round, and with large enough steps the team spirals outward. We show that settling, model repair, and continued responsiveness are distinct properties of a team. We derive a correction that the robot alone applies, which lets the team settle at larger step sizes under stated conditions without changing either partner's model. We also construct two teams whose object settles at the same final position, one in which both partners keep adapting and one in which the human holds a fixed push. These results motivate evaluating how a team adapted alongside its task performance. We propose a model-dependent teaming index and call for experiments that test whether the model describes how people and agents adapt. Connections to over-reliance, sycophancy, and algorithm aversion, the tendency to abandon an algorithm after seeing the algorithm err, remain hypotheses rather than explanations of prior findings. 

---
# Measurement Is Not Enough: Causal Verification of Agentic AI Responsibility 

**Authors**: Sebastian Benthall  

**Link**: [PDF](https://arxiv.org/pdf/2612.29395)  

**Abstract**: Agentic AI acts autonomously in the world on behalf of users, and thus raises principal-agent problems, which the legal system addresses through duties of loyalty and care. Corresponding proposals to govern agentic AI work only if loyalty and care can be verified by an external auditor. We ask under what conditions an external verifier can determine that an agentic AI system is loyal or careful. We model the system, its user, and its environment as a structural causal model and define loyalty and care as properties of interventional distributions on the model. Our analysis shows what a verifier must know to identify these properties. We show that observations of the deployed system are not enough, even with unlimited data, and that a user's own observations are insufficient. When there is a lack of overlap in realized variables under alternate deployments, additional knowledge about harness or world mechanisms is needed for verification. We illustrate the results with a chatbot that fails a user in crisis and a harness that inserts advertising into an otherwise loyal model's recommendations. 

---
# Benchmarking Embodied Fluid Intelligence 

**Authors**: Boyang Deng, Carl Vondrick, Raja Giryes, Santhosh Kumar Ramakrishnan, Kevin Chen, Gordon Wetzstein, Philipp Krähenbühl, Vladlen Koltun  

**Link**: [PDF](https://arxiv.org/pdf/2612.29393)  

**Abstract**: We study embodied fluid intelligence, the capacity to efficiently infer and exploit the actionable structure of an unfamiliar environment from first-person perspective in immersive three-dimensional environments. We present Flint, a benchmark of 283 physical puzzles staged in immersive environments. The agent perceives each environment from first-person perspective, using vision, with no privileged information. The agent must infer the environment's objective from the layout and appearance of the environment itself -- and then achieve the objective by physically manipulating the environment's mechanisms. Our experimental results indicate that embodied fluid intelligence in frontier models has undergone a dramatic transformation. The success rate of frontier models on Flint went from 25.6% for Claude Opus 4.8 (released in late May 2026) to 98.1% for Gemini 4 Neon (released in November 2026) -- a 39x reduction in failure rate in six months. In comparison, human testers solved 92.9% of Flint environments on average. We perform extensive analyses that shed light on this transformation and highlight opportunities for further advancing embodied fluid intelligence. 

---
# Training Thermodynamic Language Models for Code by Semantic Mutational Learning 

**Authors**: Sai T. Reddy, Evangelos Stamkopoulos, Théo Schifferli, Thomas Bikias  

**Link**: [PDF](https://arxiv.org/pdf/2612.29391)  

**Abstract**: Code large language models (LLMs) learn single-sequence (one-body) distributions of syntactic plausibility, yet token likelihood cannot separate specification-satisfying programs from fluent hallucinations, just as protein language models score foldability without predicting antigen binding. Softmax attention has the form of the Boltzmann distribution and sequence negative log-probability has the form of a free energy: a convergence defining computational thermodynamics and prescribing Thermodynamic Language Models (TLMs) for pairwise (two-body) semantic specificity. Here we report codeTLM, coupling a frozen LLM (Qwen2.5-Coder-7B) with 40.2M trainable parameters (6.3M Global Pair Head, 6.3M Per-Test Head, and 27.6M Cross-Attention Decoder) trained in 99.8 GPU-hours by semantic mutational learning across 11,065 Python problems (verifier false-pass error <1%), 1.24M candidate programs, 78.2M single-token deep mutational scanning variants, and 12.9M combinatorial variants under cluster-disjoint splits. On held-out problems, codeTLM lifts same-generator pass-versus-fail accuracy from 56.8% (frozen cosine) and 50.3% (1-body log-likelihood ratio) to 65.2%, outperforming CLIP-, CLM-, JEPA-, and EBT-like objectives. Without execution (0.019 GPU-s/program), codeTLM lifts first-call solving from 20.0% to 56.2%, compounds top-5% enrichment 24.0-fold with two sample tests, prunes 43% of frontier LLM-judge calls without accuracy loss, and predicts single-token (AUROC 0.896) and multi-token (0.806) edit survival and broken tests (0.773). Trained on 6,222 problems, the decoder generates 95.1% non-copied solutions at 8.9-fold higher verified hits/GPU-s than Qwen-7B and scales without saturation, motivating a testable path toward frontier coding performance within ~$5 \times 10^4$ GPU-hours. 

---
# ReelBranch: Reinforcement Learning for Long-Horizon Agentic Video Generation 

**Authors**: Hao Shi, Yongxin Guo, Xingyuan Bu, Shilong Li, Hao Zhou, Kai Fan, Qiangpeng Yang, Shilei Wen  

**Link**: [PDF](https://arxiv.org/pdf/2612.29305)  

**Abstract**: In long-horizon agentic video generation, terminal rewards provide limited supervision for individual tool calls. Direct evaluation of alternative actions requires rendering and scoring multiple videos. We propose ReelBranch, a reinforcement learning framework that enables local credit assignment and policy updates before the corresponding videos are complete. At each training checkpoint, ReelBranch compares alternative arguments for the same tool using similarity-weighted estimates from a frozen bank of scored continuations. CacheTree clusters semantically similar paths to allocate a fixed branching budget. AsyncFlow overlaps policy updates with background rollouts whose scores inform subsequent comparisons. We derive conditional bounds on reward estimation error and its effect on local advantages. ReelBranch RL ranks first among nine configurations on all three metrics, improving over the base model Qwen3.8-27B by 4.64, 5.28, and 4.08 points on VBench (6D), ViMax-Bench, and VBench-Long (6D), respectively. 

---
# Executable contracts and version selection govern capability retention in artificial intelligence agents 

**Authors**: Tianyi Yu, Lilin Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.29296)  

**Abstract**: Artificial intelligence agents handing over scientific control software across isolated sessions can archive every revision yet still lose verified physical capability. Built atop OmniForge, we formalize TENET, an executable-contract framework that binds each transferable program to a typed six-tuple record, decouples computational identity from qualification authority via orthogonal cryptographic hashes, and enforces deployment selection and rollback gating. Across 1,753 frozen programs and 1,358,528 simulated robot-arm replays, catalogue filtering alone left only 1 of 1,824 targets uninterrupted across five generations despite 246 passes at both endpoints. Uniform eight-target validation selection on frozen archives narrowed TENET's extended-model lead over a tool graph from 33.07 to 4.69 percentage points, while per-handover continuity gating cut mid-lineage losses from 419 to 7 across 3,770 endpoint-passing tasks. Orthogonalizing operating cues reversed dispatch gains, and three additional engineering workloads verify provenance invalidation and applicability refusal while demarcating formal governance from physical modelling competence. 

---
# HCG-MoE: A Harsanyi Coalition Game Framework for Multimodal Sentiment Analysis 

**Authors**: Zhe Li, Wei Liu, Yongyi Wan, Hao Yan, Yanpeng Sun, Wei Tang  

**Link**: [PDF](https://arxiv.org/pdf/2612.29280)  

**Abstract**: Multimodal sentiment analysis requires modeling not only individual language, acoustic, and visual cues, but also their interactions. Existing fusion models often compress these cues into a single representation, making it difficult to inspect whether a prediction is supported by unimodal evidence, pairwise relations, or tri-modal context. We propose HCG-MoE, a Harsanyi coalition-guided mixture-of-experts framework that treats modalities as players in a learned coalition game. HCG-MoE estimates coalition values using order-aware experts and derives an exact coalition-wise decomposition through Möbius inversion. Sign-aware dividend calibration uses coalition features and the full multimodal context to adjust each dividend's magnitude while preserving its sign. Experiments on three benchmarks demonstrate strong fine-grained sentiment classification performance while maintaining competitive results on regression and binary classification. Ablation studies validate the effectiveness of the proposed components. 

---
# Generative Verification of Evolving Code States for Early Feedback and RL Rewards 

**Authors**: Zihan Ma, Taolin Zhang, Jiahao Wang, Shudong Liu, Jiashuai Liu, Yifei Li, Zhuoyi Lin, Minnan Luo  

**Link**: [PDF](https://arxiv.org/pdf/2612.29253)  

**Abstract**: Code generation in competitive programming and repository-level engineering is a sequence of decisions over code states: complete programs, ongoing edits, and repository patches. Reinforcement learning with verifiable rewards improves these decisions beyond demonstrations when the policy gets reliable feedback before acting. At scale, short test prefixes leave candidates tied, deeper suites incur long latency tails, intermediate edits lack runnable entry points, and querying frontier models at every step is too costly. We turn this missing feedback into a reusable signal with CodeVerifier, a generative verifier that judges code states before final testing, outputting a rationale, repair-relevant line regions, and a verdict. Execution outcomes show whether a state succeeds, and successful repairs show where a failed state must change; a two-stage procedure projects this evidence into structured targets and optimizes verdicts and regions with separate field-wise signals. CodeVerifier beats size-matched prompting judges by 3.2 points, exceeds near-scale scalar reward models by over 12 points, and surpasses its 397B teacher at 9B. On LiveCodeBench residual errors, one 9B judgment matches eight extra tests; on the hardest TACO slice, matched-recall execution is 6.5x slower even with idealized 64-way parallelism. Used as a reward, it improves candidate selection, distinguishes successful edits, and raises final task success, filling the feedback vacuum and replacing repeated executions. 

---
# Distribution-Based Synthetic Responses Support Psychometric Item Pretesting 

**Authors**: Joe Watson, Cosima Fröhner, Patrick Müller, Christoph Kern, David Stillwell, Luning Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.29211)  

**Abstract**: Item pretesting poses a key bottleneck in psychometric test development, with the estimation of item parameters often demanding large, expensive human samples. We propose a new prompting approach, which obtains distributions of plausible responses to closed-format (Likert-type) items for hypothetical respondents and samples from these distributions to produce data suitable for item response theory calibration and automated test assembly. In Study 1, we systematically evaluated different large language models (LLMs) and prompting choices for generating synthetic response data to an Extraversion scale. Monte Carlo simulations revealed substantial differences across prompting conditions, with conditions omitting response probabilities performing particularly poorly in parameter recovery and item selection. In Study 2, we examined how well the selected prompt, using a closed-weight model and an open-weight model, generalised across six further scales: four established personality dimensions and two newly developed workplace scales. The results showed that this approach achieved reasonably close, but imperfect, agreement with empirical calibration based on human samples in terms of recovering item parameters and identifying stronger items. However, closer reproduction of human calibration did not guarantee better item-selection decisions: our approach generally excluded nuisance items, selected fewer potentially weak workplace items, and produced short forms with validity against human-response criteria comparable to, and sometimes exceeding, those selected using human calibration. These findings suggest that synthetic responses generated from our distribution-based prompting method are a promising means of narrowing candidate item banks before subsequent human calibration, refinement and validation. 

---
# TriLoupe: A Self-Evolving Multimodal Reasoning Agent for Hierarchical Taxonomic Identification and Discovery 

**Authors**: Jiawei Wang, Shenghao Wang, Zexin Huang, Peijie Ye, Chuanqi Wang, Qiwei Ma, Quanlin Chen, Zheqi Lv, Xueqi Li, Da Cao, Tat-Seng Chua  

**Link**: [PDF](https://arxiv.org/pdf/2612.29210)  

**Abstract**: Taxonomic identification and discovery are essential to insect biodiversity surveys, where specimens accumulate far faster than experts can examine them. Existing automated methods compare a specimen with known species and make a taxonomic decision from similarity, confidence, or hierarchical scores, or from a multimodal large language model's comparison of retrieved references. However, these methods decide from evidence that is fixed in advance. They cannot reason over image, DNA, and taxonomic text evidence jointly or acquire further evidence when a known or an undescribed species closely resembles its known relatives. To address this limitation, we propose TriLoupe, a self-evolving multimodal agent for hierarchical taxonomic identification and discovery that takes image, DNA, or paired queries, reasons over image, DNA, and taxonomic text evidence jointly, and answers at the most specific rank that the evidence supports. TriLoupe consists of two components. First, progressive tri-modal evidence reasoning uses a taxonomic harness of tools and skills to retrieve reference evidence step by step and to combine whichever modalities are available, through the model's own comparison or through tools that compute on their features. Second, taxonomic harness self-improvement records harness versions with their reasoning traces and scores in an evolution history graph. Over this graph, it iterates Taxonomic Harness Analysis, Evolution, and Evaluation to improve the tools and skills on both identification and discovery. To evaluate both tasks, we build BIOSCAN-Nova on BIOSCAN-5M, the first multimodal benchmark for hierarchical taxonomic identification and discovery. Extensive experiments on BIOSCAN-Nova show that TriLoupe achieves the highest joint identification and discovery score with both image queries and DNA queries. 

---
# ESPA: An Efficient and Secure Personal Assistant Powered by Trillion-Parameter Models on Consumer Devices 

**Authors**: Zhixuan Liu, Ziyue Xu, Yixing Zhang, Zhuoyu Wu, Yufan Deng, Ruiyang Si, Kewei Zhang, Zhen Dong, Yuqi Su, Daquan Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.29160)  

**Abstract**: Personal AI assistants boost productivity, but cloud inference raises privacy concerns. Running frontier models locally on consumer laptops and phones remains challenging. Our key insight is that the effective inference capacity of local devices can be substantially enhanced by chunking input tokens and distributing model weights across the entire memory hierarchy, rather than relying solely on memory resources conventionally allocated for large-model inference. With systematic co-optimization of computation and memory access, inference throughput can be further improved by overlapping data movement with computation and proactively predicting cache reuse patterns. Building on this insight, we introduce ESPA, an efficient and secure on-device personal assistant that minimizes redundant data movement across the entire agent stack while enforcing user-authorized access to sensitive personal data through sandboxed execution. ESPA integrates three complementary innovations: LUMI, a hierarchical expert caching engine that enables bit-exact inference for models exceeding native device memory capacity; Log-Structured Context, which eliminates redundant context processing through incremental cache reuse; and FusedSearch, which consolidates multi-round information retrieval into a single bounded operation, reducing both context overhead and data movement. Notably, ESPA runs a 1.6T-parameter model on a laptop with a 24 GB GPU and a 748B-parameter model on a phone with 12 GB of memory, supporting models 2.1$\times$ and 16$\times$ larger than prior local systems, respectively. It achieves up to 15$\times$ faster decoding than oMLX, reduces follow-up time-to-first-token from 3 s to below 0.1 s, and reduces the volume of retrieved text returned to the model by 6.3$\times$. These results show that large-scale personal AI can run locally while users retain control of their data. 

---
# AutoFlow: Autoregressive Normalizing Flows for Next Vector Prediction 

**Authors**: Zirui Zhang, Litao Liu, Zilin Yuan, Jingjin Yu, Lijun Yu, Chengzhi Mao  

**Link**: [PDF](https://arxiv.org/pdf/2612.29152)  

**Abstract**: Next-token prediction gives language models a simple interface for both understanding and generation. Extending this idea to continuous signals such as images and robot actions is challenging because these signals are continuous vectors rather than discrete tokens. We introduce AutoFlow, a framework for next-vector prediction in autoregressive foundation models. Our key idea is to equip a language model with a conditional normalizing flow head that predicts the next continuous vector while leaving the autoregressive backbone unchanged. We find that this simple formulation better connects generation and understanding than diffusion-based alternatives: models trained for image generation transfer more effectively to visual understanding, while also supporting interleaved image-text reasoning and robot action prediction. AutoFlow further generates continuous outputs in a single forward evaluation and provides their likelihood directly. Our results suggest that next-vector prediction via AutoFlow is a simple and effective formulation for joint autoregressive modeling of discrete and continuous data, which provides a new path towards omnimodal generative models. 

---
# Matrica: Contribution Provenance in AI-Assisted Literature Reviews 

**Authors**: Jingxian Su, Wenli Yang, Byeong Ho Kang  

**Link**: [PDF](https://arxiv.org/pdf/2612.29143)  

**Abstract**: Artificial intelligence increasingly supports literature searching, screening, evidence extraction, and synthesis. However, task level evaluations provide limited insight into how researchers exercise judgment across a review. When AI outputs move between search, chat, spreadsheet, and writing tools, the connections among source evidence, model suggestions, and researcher decisions can become difficult to reconstruct. This paper distinguishes evidence provenance, process provenance, and contribution provenance, defining the latter as records of how researchers evaluate, change, or use evidence and AI assistance in producing research outputs. Guided by Design Science Research Methodology, we derive seven design requirements and implement them in Matrica, an open source literature review workflow organised into seven revisable stages connected by shared project state and evidence matrices. Matrica distinguishes AI suggestions from human decisions, supports source inspection and cell verification, and records selected corrections, choices, and justifications in a decision journal. Project snapshots and version checkpoints support recovery, while a separate process review workspace allows recorded artifacts and decisions to be examined and commented on. The contribution is a conceptual distinction and implemented architecture for making consequential human judgment inspectable within AI assisted literature review workflows. 

---
# Verifiable Literature Surveys with an Agent Skill: Evaluation on Three Benchmarks and Refinement from Its Own Traces 

**Authors**: Li Ju, Hanyu Zhang, Yage Geng, Songyuan Zhang, Yuankai Ying, Yang Shi, Yue Zhang, Qi Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.29140)  

**Abstract**: We present ACADEMIC-LITERATURE, an agent skill with which a coding agent writes literature surveys whose references come from search records, not the model: results enter an append-only ledger, the model cites opaque keys, a script renders the reference list and refuses missing keys, and reader sub-agents record each paper's figures in evidence files against which survey numbers are checked. We evaluate the first version on DAS-Bench, SurveyLens and SurveyBench (150 topics) against retrieval-augmented baselines sharing its search service, generator and judges, and on DAS-Bench against the same agent without the skill; the main analyses after the first comparison were preregistered. It leads single-call baselines on DAS-Bench totals, but a baseline told to write as much closes 60-71% of its lead over one given the same papers, and a template study table most of the rest; against the same agent without it its lead is +0.01 (95% CI) under the main judge and +0.07 under the cross judge. Its outlines are flat, and content leadership depends on the judge. What the skill measurably adds is references: defective less often than model-written ones (8.0% vs 14.3%; 1.4% vs 7.8% after audit) and than the agent without the skill (1.4% vs 5.4%); none was invented. In 12% of sampled numeric sentences a cited figure has the wrong meaning, undetectable by number checks. SkillRefiner diagnoses 192 traces; edited by hand, held-out SurveyLens outline scores gain +0.80 to +1.62 points and stop trailing the baselines, while mechanically added headings earn a quarter of that or less. Judges reward length, saturate on content and read a missing venue as poor formatting. 

---
# EvoSynth: Self-Evolving Data Synthesis for Tool-Use Agents via Capability Diagnosis 

**Authors**: Yifan Zhou, Wenhao Wang, Ruiwen Hu, Yaxin Du, Yijun Lu, Lifeng Fan, Siheng Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.29131)  

**Abstract**: Automated data synthesis helps improve LLMs on long-horizon tool-use tasks, yet existing methods often fail to target specific weaknesses while relying on costly executable environments. To address these limitations, we propose \textsc{EvoSynth}, a self-evolving, execution-free data synthesis framework that can dynamically adjust the synthetic distribution of training data based on the current capabilities and weaknesses of the model. \textsc{EvoSynth} maintains a hierarchical capability evolution tree (HCET), by analyzing the model's evaluation failures, refining the generalized capability nodes into more specific capability sub-nodes, and using these capability nodes to guide data synthesis, thereby specifically addressing the model's weaknesses. Additionally, we introduce an LLM-based World Simulator to directly simulate the observations from environment when model interacting with tools. By combining the synthesized target trajectories with historical datasets, \textsc{EvoSynth} uses only supervised fine-tuning to train the Qwen3-8B model, achieving the highest performance improvements of +26.80\%, +34.31\%, +17.24\%, and +5.91\% on MCP-Universe, MCP-Atlas, Claw-Eval, and Toolathlon respectively. This model outperforms all 8B to 14B parameter-scale agent training baselines in multiple benchmark tests and achieves even better performance on some tasks than much larger foundation models. 

---
# SWELSP: Symbol-Indexed Navigation for Efficient Coding Agents 

**Authors**: Gwihwan Go, Yujue Wang, Chijin Zhou, Quan Zhang, Zhenpeng Chen, Yu Jiang  

**Link**: [PDF](https://arxiv.org/pdf/2612.29124)  

**Abstract**: Coding agents spend substantial token budgets exploring repositories through text searches and code reads. These operations return line-based fragments, often prompting additional queries to identify complete definitions and follow relationships between symbols. Existing approaches reduce this overhead through context pruning or structured navigation, but may introduce additional dependencies, such as auxiliary models or dedicated analysis pipelines. Moreover, providing navigation tools alone does not ensure their effective use within existing agent workflows. We present SWELSP, a symbol-indexed navigation interface that connects Language Server Protocol to agents' established workflows. It augments bash outputs with symbol identifiers that agents can directly use to retrieve definitions and references. Our evaluation shows that SWELSP can reduce API cost by 10.1-21.3% on SWE-bench Multilingual, and 19.8-29.6% on SWE-QA while maintaining task performance on both benchmarks by reducing intermediate searches and windowed code reads of text-based exploration. It also achieves the lowest cost per resolved task against popular open-source tools such as Serena and AiderMap in openhands. 

---
# Beyond Training in Human Activity Recognition: Weight-Space Programming with LLMs 

**Authors**: Lorenzo Calisti, Leonardo Bigelli, Emanuele Lattanzi  

**Link**: [PDF](https://arxiv.org/pdf/2612.29121)  

**Abstract**: Weight-Space Programming (WSP) is a recent development in which general-purpose Large Language Models (LLMs) directly write the parameters of neural networks instead of learning them through gradient-based optimization. This work presents an empirical investigation of WSP for wearable Human Activity Recognition (HAR). Three Claude models (Haiku, Sonnet and Opus) are instructed to assign the weights and biases of a fixed, zero-initialized one-dimensional convolutional neural network on four public datasets, following a progressive protocol in which the available information increases from domain knowledge alone to aggregate evaluation feedback and, finally, to a few labeled windows per class. Opus achieves an average accuracy of 41.5% when relying solely on prior knowledge. This figure rises to 66.1% with feedback and to 79%-81% on three of the four datasets at the end of the protocol. Nevertheless, conventional supervised training outperforms WSP on all datasets, even when only 10 percent of the training data is used. Furthermore, the execution of each WSP experiment necessitates 39-62 minutes and 17.7-24.3 million tokens, corresponding to an estimated 3.3-50 kWh, in comparison to approximately 6 Wh for gradient-based training. These results indicate that WSP shifts the cost of network construction from numerical optimisation to LLM inference, raising concerns about its practical convenience for building classifiers from scratch. 

---
# Quantifying Modality Contribution in Continuous User Memory 

**Authors**: Yurii Laba, Kyrylo Yemets, Viktor Zozulia, Yana Kurliak, Mariya Hirna  

**Link**: [PDF](https://arxiv.org/pdf/2612.29118)  

**Abstract**: Personalized desktop agents must transform continuous, multimodal traces of user activity into a memory that contains enough useful information for retrieval while remaining compact over time. However, it remains unclear which observation modalities capture the most useful user knowledge, how complementary those modalities are, and how repeated observations should be consolidated without losing meaningful updates or recurring behavior. Our work quantifies how different modalities contribute to persistent memory representations and proposes methods for consolidating complementary modality-specific information into a compact and compute-efficient combination of modalities. We evaluate four desktop modalities: screen pixels, OCR text, accessibility trees, and interaction metadata, individually and in combinations. We additionally compare four proposition-merging strategies that reduce redundancy, incorporate temporal information, and control memory growth. Because repeated observations may restate existing knowledge, reflect updates, or capture recurring patterns, effective consolidation must distinguish redundant from novel, updated, and cyclic information. Our results show that Screen and OCR are the most accurate and stable individual modalities, with further gains from all pairwise combinations. At the same time, accessibility trees combined with interaction metadata offer the best overall trade-off between performance and computational efficiency. These findings highlight the complementary roles of modality selection and memory consolidation: modalities determine what user knowledge is captured, while consolidation determines what persists over time. Quantifying modality contribution together with proposition consolidation provides a principled basis for building compact, informative user representations for personalized and agentic information retrieval systems. 

---
# Fit for Purpose? Multi-Stakeholder Perspectives on Evaluations of Language-Based AI in Policing 

**Authors**: Mackenzie Jorgensen, Nneoma Ogbonna, Miri Zilka, Muffy Calder, Marion Oswald  

**Link**: [PDF](https://arxiv.org/pdf/2612.29100)  

**Abstract**: Police forces within England and Wales are building and procuring language-based artificial intelligence (AI) systems at pace, aiming for productivity gains. Inaccurate outputs from these AI systems can have negative real-world effects, damaging the model of policing-by-consent. Current automatic speech recognition (ASR) and large language model (LLM) evaluations do not map well to the complex policing domain, with cascading effects across the justice system. Police want to build evaluation frameworks that can provide insights into whether language-based AI systems are ``fit for purpose". We convened a multi-stakeholder 1.5 day workshop in November 2025 with police, government, civil society, and industry representatives to explore the evaluation requirements for two ASR and two LLM policing use cases. Through reflexive thematic analysis, we analysed the data from the workshop. Our findings show that while most of the technical concerns are not unique to policing, the potential implications present a more complex challenge. Standard metrics are not sufficient and police may not have the resources to design and run evaluations for these systems on their own. These evaluations are not trivial and we outline a number of requirements, ranging from the data needed, to what to measure, and who should conduct them. We recommend that if robust evaluations of ASR and LLM systems within policing cannot be conducted, then forces should exercise severe caution before deployment. 

---
# Count the constraints, not the tests: verifier diversity in reinforcement learning from execution feedback 

**Authors**: Vicente Barros, Luis Carlos Casanova Afonso, Jorge Miguel Ferreira da Silva, João Rafael Almeida, José Luis Oliveira  

**Link**: [PDF](https://arxiv.org/pdf/2612.29096)  

**Abstract**: Reinforcement learning from verifiable rewards (RLVR) trains a code policy against a test suite, so what it can learn is bounded by the distinctions that suite draws. Practice summarises a suite by the number of tests it holds. If no sampled program separates two tests, they state the same constraint, and a reward computed from twenty of them still takes only two values. We measure the distinctions instead, grouping a suite's tests by the pass and fail column they produce over twenty programs from a fixed checkpoint, and counting the distinct columns, the effective constraint count. The gap is wide in practice: among generations that pass at least one test of a five test suite, three quarters pass all five, a share that barely moves across three different models. We then hold the tasks, the prompt and the test count fixed and vary only which three tests the reward reads, over 9,535 tasks with 1,907 held out, five selection rules and three seeds each. From the same checkpoint, pass@1 rises from 9.5% when the three tests come from one cluster to 11.0% when they come from three while pass@20 moves by 0.4 points, so the gain is in single-attempt reliability. Every diverse seed stands above every seed of the redundant arm, of a redundant arm matched on pass rate and of a random draw. The result is for three tests per task on one benchmark of generated suites, where a generator rule sets the expected value of 46.5% of the held out tests. 

---
# Survey-to-Text Representation Learning for Cross-Instrument Predictive Modelling with Bootstrap-Regularised Uncertainty Quantification 

**Authors**: Sara Matijevic, Christopher Yau  

**Link**: [PDF](https://arxiv.org/pdf/2612.29090)  

**Abstract**: Survey instruments measuring the same underlying construct are often incompatible as they differ in their questions, response scales and scoring systems. As a result, predictive models trained on one instrument cannot be applied to another, and cohorts measured with different questionnaires cannot be pooled for model development. We propose a semantic harmonisation framework that converts structured survey responses into natural-language narratives using a large language model, embeds them into a shared semantic space, and trains predictive models on the resulting representations. Because narrative generation is stochastic, we explicitly model this variability through a variance-regularised objective and an extension based on embedding perturbations. Across two health surveys and two language-model backends, pooling data across incompatible instruments consistently improved discrimination (AUC 0.762 vs. 0.723), while substantially reducing narrative-induced prediction variability (change in predicted risk across alternative narratives: 2.6 vs. 4.4 percentage points). In a real deployment setting based on the temporary withdrawal of the SF-12 questionnaire during the COVID-19 pandemic, the pooled model maintained substantially more stable predictions than a model trained on a single instrument. These results demonstrate that semantic harmonisation enables predictive modelling across incompatible survey instruments without requiring shared questionnaire items or respondents. 

---
# Specific or Generic? Localising Order Effects in LLM Judgements Across Two Cognitive Paradigms 

**Authors**: Sagar Uprety, Amit Kumar Jaiswal, Prayag Tiwari, Haiming Liu, Dawei Song  

**Link**: [PDF](https://arxiv.org/pdf/2612.29082)  

**Abstract**: Large Language Models are reported to reproduce human cognitive biases, but far less is known about how. We study this question through order effects: cases where a judgement changes when the same information is presented in a different order. A model whose behaviour matches a human order effect may be computing something like the human mechanism, or may simply be exhibiting a generic order effect unrelated to it. We examine two independent paradigms: Tversky and Gati's similarity judgements, where human ratings shift when the two items being compared are swapped, and a jury decision-making task, where the same defence evidence raises or lowers confidence in guilt depending on the prosecution case that precedes it. Across four open-weight models we measure both effects directly from the models' own rating distributions, then use the logit lens and activation patching to ask where in the network they arise. Each paradigm is paired with a control condition for which theory predicts no effect. The controls change every conclusion: interventions that would, reported alone, look like clean localisations of the bias respond just as strongly where no effect should exist, and most of the models' apparently human-like jury reversals turn out to be artefacts of measurement. We conclude that no intervention can be said to locate a bias until it has been shown to do nothing where the bias should be absent. 

---
# From Relevance to Decision Value: Low-Overhead Trajectory-Grounded Memory Valuation and Selection for LLM Agents 

**Authors**: Hao Zhou, Yan Xin, Mandar Kulkarni, William Xia, Eyong Kim, Jianzhong, Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.29081)  

**Abstract**: Memory selection for large language model (LLM) agents hinges on a fundamental question: How should the value of a memory unit be defined? Existing methods often approximate memory value through relevance or novelty, while generative selectors and learned memory policies can require additional training and interaction. A practical observation is that many real-world agents operate repeatedly within bounded workflow domains, naturally accumulating execution histories over time. Motivated by this setting, we take a decision-centric view and define memory value by its query-conditioned contribution to downstream task utility. Based on this definition, we propose a practical trajectory-grounded Value-aware Memory (VAM) estimator, which directly induces a low-overhead Top-K memory selection method without additional learned selectors and rollouts. First, when does the estimated value meaningfully reflect downstream memory contribution? Second, how much trajectory evidence is enough to make the valuation reliable? We answer the first through an average marginal-contribution interpretation, and the second by deriving a Valuation Reliability Assessment (VRA) method to quantify how strongly the available trajectory evidence supports the reliability of the resulting valuation. Experiments on HotpotQA, ALFWorld, and ToolBench demonstrate a favorable performance-cost trade-off across tool use, multi-hop question answering, and interactive decision making. Cross-task evaluation on ALFWorld further shows that values estimated solely from training-task trajectories support effective memory selection for structurally matched, unseen test tasks, without using test-task trajectories for valuation. Additional analyses show that VRA characterizes trajectory-evidence sufficiency for reliable valuation and that VAM progressively improves downstream utility as execution history accumulates. 

---
# How Much Can Loops Replace Parameters? Sharp Parameter-Computation Frontiers for Looped Neural Networks 

**Authors**: Enming Liang, Minghua Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.29078)  

**Abstract**: Reusing neural modules across depth is common in recurrent networks, iterative refinement, and recurrent-depth language models, as it enables more computation without a proportional increase in parameter storage. Despite promising recent results, how the amount and timing of reuse jointly determine approximation accuracy remains largely open. We study multi-stage looped ReLU networks with $J$ stored modules and a budget of $T$ calls. We first establish a sharp parameter-computation frontier: for bounded unit-Lipschitz functions on $[0,1]^d$, the optimal worst-case uniform error is of order $(JT)^{-1/d}$ for fixed $d$ and every $1 \le J \le T$, achieved by an explicit recurrent construction with $\widetilde O(d^2)$ parameters per module, where $\widetilde O$ hides logarithmic factors in $d$. Keeping the product $JT$ fixed allows fewer stored modules to be offset by proportionally more calls, preserving the approximation order. We then study loop allocation -- how calls are distributed and ordered across modules. For every prescribed sequence, we establish a matching error rate of order $W^{-1/d}$, where $W$ sums the number of distinct modules visited through each call. Thus two sequences with identical per-module call counts can attain different rates. The $(JT)^{-1/d}$ frontier is retained precisely when a constant fraction of the call budget remains after a constant fraction of the modules has been visited. In particular, both calling each module for an equal number of consecutive steps and repeatedly cycling through the modules meet this condition, whereas spending most calls before reaching later modules may not. Together, these results characterize how parameter sharing and call order shape approximation under exact arithmetic. 

---
# Instruction Competition: Behavior-Guided Attention Signals for Hierarchy-Aware Prompt-Injection Detection 

**Authors**: Wenxuan Li, Shuo Zhang, Jialei Fan, Geng Hong, Mi Wen, Hui Xue, Mi Zhang, Min Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.29076)  

**Abstract**: Large language model assistants increasingly process system instructions alongside lower-trust requests and data. When instructions conflict, wording alone is unreliable: the same request can be authorized, quoted as data, or actively redirecting the task. The final response shows which behavior won but not whether the losing instruction was discarded. A small perturbation in decoding offered a clue: the response switched from the system-specified task to a lower-priority request, exposing both as behaviorally available. We call this phenomenon Instruction Competition and use controlled competitions to rank each model's attention routes by how well they preserve behavioral shifts. Routes selected from the frozen ranking are used downstream to assess two factors: whether a candidate can act and whether following it would conflict with the system contract. Combining these factors enables hierarchy-aware prompt-injection detection. Our factorized detector distinguishes actionable conflicts from benign inputs with 0.983 balanced accuracy and no false positives on the test set. Behavior-guided signals also yield 0.946-0.978 balanced accuracy in standard prompt-injection detection across nine backbones. System-clause grounding, semantic-witness localization, and targeted intervention show that the signal points to and can influence the relation controlling the response. Instruction Competition thus reframes prompt-injection detection as reading how models resolve competing authority. 

---
# When One Sequence Stops: Stopping Semantics and Batched Expert Computation in Diffusion Language Model Serving 

**Authors**: Tugrahan Karakadioglu  

**Link**: [PDF](https://arxiv.org/pdf/2612.29041)  

**Abstract**: In continuous batching, a server can change one request's answer simply by freezing another request that has finished. Such changes make evaluation runs hard to reproduce even when aggregate accuracy barely moves. In DiffusionGemma, freezing completed rows instead of continuing to update them changed the text of 16 out of 256 answers. Fixing the number of rows in each expert matrix multiplication eliminated the observed differences. Sensitivity to neighboring prompts also appeared in autoregressive models served over HTTP by vLLM. In separate direct engine calls, batch invariance raised mean Gemma 4 latency by about a third. A Nemotron case study shows why inspecting raw tokens matters. A shared exit left masks in more than half of the tested extraction prefixes, yet the change in exact-match accuracy was inconclusive. In a separate scheduler replay, refilling vacant slots preserved fixed-batch outputs even when they differed from solo decoding. To diagnose a discrepancy, inspect raw tokens before the end marker, repeat the original batch before changing its neighbors, and compare the scheduler against both fixed-batch and solo runs. 

---
# MemDirector: Instance-Conditioned Policy Routing for Adaptive Long-Term Memory Management 

**Authors**: Yukai Wu, Yunpeng Huan, Shuai Zheng, Hongguang Zhu, Zhenfeng Zhu, Chuangchuang Tan, Yao Zhao, Kunlun He  

**Link**: [PDF](https://arxiv.org/pdf/2612.29028)  

**Abstract**: Long-term memory systems enable LLM agents to retain and reuse information across long-horizon interactions. Existing systems often achieve strong performance through scenario-specific prompt engineering and manually configured workflows, where memory operations are tailored to particular tasks. Although effective within their target settings, such designs require repeated policy engineering as memory characteristics and task requirements change. We therefore formulate long-term memory management as instance-conditioned policy specialization over a shared space of executable decisions. We present MemDirector, an adaptive memory-management framework that couples a shared memory execution pipeline with a learnable policy router. Conditioned on the memory context and downstream questions, the router selects a structured skill specifying the writing preference, conflict policy, topic policy, retrieval mode, fusion policy, and answer policy. Each skill component is then dispatched to its corresponding stage of the execution pipeline, enabling finite and verifiable control without relying on free-form instructions. The shared execution pipeline represents information as Faceted Memory Units and organizes related or conflicting units through persistent main and secondary topic links, providing a common substrate on which different skill configurations can be executed. Because optimal skills are not directly annotated, we initialize the router with utility-ranked teacher demonstrations and further optimize it with GRPO using end-to-end question-answering utility and format compliance as rewards. On the full 120-row MemoryAgentBench test set, MemDirector uses a unified, data-source-agnostic prompt to achieve the best performance on seven of ten data sources and a macro-average score of 0.450, 17.5 percentage points above the strongest reproduced system-level baseline. 

---
# When Tone Matters: On the Fairness of LLM-Based Evaluation under Semantic Invariance 

**Authors**: Zhuotao Lian, Weiyu Wang, Toru Nakanishi, Teruaki Kitasuka, Chunhua Su  

**Link**: [PDF](https://arxiv.org/pdf/2612.29021)  

**Abstract**: Large language models (LLMs) are increasingly deployed as automated evaluators in high-stakes applications such as candidate screening and content ranking, where assessment outcomes are expected to reflect semantic content alone. In this paper, we investigate whether LLM-based evaluators remain consistent when inputs convey identical meaning but differ in stylistic presentation. Using a controlled ranking task in which candidate profiles are expressed in neutral, polite, and assertive tones, we introduce prompt-level control strategies to regulate evaluator behavior and measure ranking stability across models. Our results reveal a consistent pattern: while LLMs reliably identify high-quality candidates, they exhibit substantial instability in global ranking order. Weak prompt-level control improves ranking consistency across all tested models, whereas strong control frequently degrades performance, exposing a fundamental trade-off between structural constraints and reasoning flexibility. We further show that controllability is highly model-dependent, and that certain models fail to satisfy basic ranking constraints under any control condition. These findings underscore both the risks of deploying LLM evaluators in consequential settings and the practical value of lightweight prompt design as a mitigation strategy. Core experimental prompts and scripts are publicly available at this https URL. 

---
# Streamlining Reviewers' Efforts: Confidence-Stratified Acceptance Prediction for Peer Review 

**Authors**: Feng He, Weihe Zhai, Hongyuan Zhai, Eryk Majoch, Arkaitz Zubiaga, Chengjie Sun, Bingquan Liu, Zhixue Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.29014)  

**Abstract**: The rapid growth in AI conference submissions is driving interest in AI-assisted reviewing systems. Prior work has explored generating review comments and paper summaries; however, accurate, direct acceptance prediction offers distinct practical value. Predicting peer-review outcomes requires reasoning over complex, long-context manuscripts that contain both textual arguments and visual evidence. To this end, we introduce PaperPred, a novel framework for automated acceptance prediction. Our method incorporates visual evidence by distilling figures into structured textual surrogates via Interleaved Figure-Text Serialization. To address label noise inherent in "borderline" papers, we further propose a training objective that combines Vocabulary-Decoupled Label Loss with Acceptance Boundary Reweighting, focusing learning on the most brittle decision regions. Experiments on ICLR submissions show that PaperPred consistently outperforms text-only backbones, strong end-to-end vision-language models (VLMs), and prior state-of-the-art methods, achieving an average accuracy of 81.3% on the class-balanced ICLR dataset. Beyond accuracy, we provide a confidence-based stratification analysis to assess practical utility. We find that the model's high-confidence predictions correlate strongly with correctness, achieving 94.6% precision in the highest-confidence tier covering a substantial fraction of decisions. These results suggest that PaperPred can reliably identify strong and weak submissions and reduce reviewer workload by focusing human effort on ambiguous submissions. 

---
# SURVEYOR: Training-Free Decomposition for Long-Range Latent World-Model Planning 

**Authors**: Hasaan Ahmad, Gaojie Jin, Zeyu Fu, Si-Yuan Lu, Lu Yin, Lu Liu, Tianjin Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.28989)  

**Abstract**: Latent world-model planners succeed at short goal distances but fail at long ones, and hierarchical variants repair this failure by decomposing a distant goal into a sequence of latent subgoals. However, existing hierarchical planners make two decisions by fixed schedule rather than by evidence: they regenerate the subgoal sequence at every replanning step, even when the previous draft remains consistent with execution, and they decompose every goal, even when the executor could reach it directly. We introduce SURVEYOR, a training-free, plug-and-play decomposition layer that sits between an executor and a frozen world model and makes both decisions from the world model's own latents and predictions. A \emph{drafter} proposes latent subgoals a fixed number of steps ahead; an \emph{accept rule} reuses the remaining draft while the achieved latent state agrees with the subgoal just pursued; and an \emph{arbiter} bypasses or retires drafting once the goal is predicted to be within the executor's reach. Both decisions use a tolerance calibrated offline from observation pairs that the benchmark's success criterion treats as equivalent. Extensive experiments over five executors, spanning sampling-based, gradient-based and amortized planners, and four environments show that SURVEYOR raises success at the longest PushT goal distance from below $10\%$ to above $92\%$ for every search-based executor while issuing up to two fifths fewer drafter calls than every-step drafting, and improves both the average and the worst-case success of all five executors over the seventeen combinations of environment and goal distance. Code is available at this https URL 

---
# DeFT: Learning Dynamic Deviations with Template Guidance for Traffic Forecasting 

**Authors**: Qi Feng, Zidong Wang, Yujie Cui, Yibo Wu, Xiaoguang Gao, Bo Li, Yangyang Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.28976)  

**Abstract**: Traffic forecasting is a core task in intelligent transportation systems. From a temporal perspective, traffic flow exhibits stable periodic patterns and dynamic this http URL decomposition-based approaches commonly model these two components separately. However, the evolution of traffic deviations is often closely related to the underlying periodic patterns. Consequently, these patterns can provide valuable guidance for forecasting future deviations. Motivated by this, we propose Deviation Forecasting with Template Guidance (DeFT), which explicitly leverages fixed daily cycle templates to guide the prediction of dynamic deviations. Specifically, a deviation encoder jointly encodes historical deviations and the corresponding template segment to characterize the current traffic state. A template encoder incorporates this state at the forecast boundary and recurrently processes the future template to capture the evolution of deviations. A single layer spatial temporal Transformer further models dependencies across time steps and sensors. The predicted deviations are added to the corresponding template values to obtain the final forecasts. Extensive experiments on eight real-world traffic datasets demonstrate that DeFT achieves state-of-the-art performance. 

---
# Omni-PsyBench: Benchmarking Counseling Competence of Text and Speech Language Models over Multi-Session Counseling 

**Authors**: Shihao Xu, Mingcong Zuo, Xinying Zhang, Zhenlin Zhang, Jiani Cheng, Wenbo Wang, Weiling Chen, Yuqi Zhang, Yuting Yan, Jingwen Jin, Haiyang Geng, Dongjie Tao, Minghao Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.28948)  

**Abstract**: Large language models (LLMs) are increasingly deployed for mental-health support. Most existing benchmarks, however, focus on single-session dialogues, static reconstructions, or text-only interactions, falling short of evaluating therapeutic continuity across a full course of care. We introduce Omni-PsyBench, a Chinese-language benchmark for evaluating both text and speech language models in simulated multi-session cognitive behavioral therapy (CBT). We simulated a client grounded in diverse profiles that maintains persistent memory and evolving affective and cognitive states across sessions. To assess longitudinal competence, we built a multidimensional evaluation framework integrating clinical instruments with goal-oriented, client-state, and safety measures, refined via expert calibration and examined across multiple automated judges. We evaluated 22 text models and 11 speech systems, and we found frontier models were rated highly on empathy, yet rated relatively low among the CBT skills. We also observed that native interactive speech systems still trail cascaded text-to-speech pipelines, underscoring substantial room for improvement in end-to-end spoken counseling. By unifying stateful multi-session simulation, stage-aware clinical evaluation, and text-and-speech benchmarking, Omni-PsyBench provides a principled testbed for longitudinal, multimodal AI counseling systems. We release our evaluation code at this https URL 

---
# Complementary Retrieval Geometries for Enhancing Multivariate Time Series Forecasting 

**Authors**: Kaipeng Xu, Xiang Liu, Yan Wang, Yanyu Chen, Shan Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.28937)  

**Abstract**: Retrieval-augmented forecasting provides multivariate time-series forecasters with additional evidence by reusing trajectories that follow similar historical states; its effectiveness depends on how predictive historical similarity is defined. Existing methods typically organize retrieval around one principal criterion, causing a target variable's temporal shape and its dynamic role in a multivariate system to share the same similarity definition. We propose CoReG, a complementary retrieval framework for multivariate time-series forecasting. CoReG constructs two semantically distinct retrieval geometries: TimeGeo matches the target variable's multiscale temporal shape, while RoleGeo matches its system role using stable cross-variate relations and time-aligned role responses. The two paths independently retrieve the target variable's own historical future segments, form separate views relative to the same frozen backbone forecast, and produce the final prediction through symmetric merging. Across ten datasets and seven forecasting Backbones, CoReG reduces MSE in 68 of 70 dataset-Backbone pairs and MAE in all 70 pairs, with mean relative reductions of 14.06% and 10.12%, respectively. 

---
# Hierarchical Structural Uncertainty: A General Framework for Representing Uncertainty in Predictive Models 

**Authors**: Gabriela Czanner, Martina Billichova, Dmytro Furman, Michal Luley, Sirma Orguc, Nery A. Riquelme Granada, Silvester Czanner, Emery N. Brown  

**Link**: [PDF](https://arxiv.org/pdf/2612.28936)  

**Abstract**: Predictive models increasingly support decision-making across artificial intelligence, machine learning, statistics, and the sciences. Although substantial progress has been made in estimating, calibrating, and decomposing predictive uncertainty, existing approaches typically represent uncertainty only after marginalisation into a predictive distribution. This aggregation collapses structurally distinct sources of uncertainty into a single predictive summary, limiting the interpretability of predictive uncertainty and its relevance for downstream decision-making.
We introduce Hierarchical Structural Uncertainty (HSU), a general framework for representing uncertainty in predictive models prior to marginalisation. Rather than proposing another uncertainty metric, HSU preserves the hierarchical structure of uncertainty throughout the prediction process, explicitly representing uncertainty arising from limited knowledge (epistemic uncertainty) and variability inherent to the data-generating process (aleatoric uncertainty). The framework is model-agnostic and applicable across both statistical and machine-learning models.
Building on this representation, we introduce the Window of Possibilities (WOP), a decision-aware representation that characterises the stability of threshold-based decisions by jointly considering predictive uncertainty and threshold proximity. We establish theoretical properties of the proposed framework, including a notion of dominance under which decisions remain stable whenever the predictive interval lies entirely on one side of a decision threshold. Through theory, simulations, and biomedical applications, we show that structural uncertainty reveals distinctions obscured by conventional marginal summaries. 

---
# DiffContext: Learning Adaptive Budgets for Risk-Controlled Context Compression 

**Authors**: Yixiang Tang, Qi Hao, Pengyang Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.28907)  

**Abstract**: Context compression can reduce language model inference costs, but a fixed retention budget may discard essential evidence in one input while retaining redundant passages in another. We introduce Differentiated Context Compression (DiffContext), a controller that selects a budget for each input while keeping the compressor and task model frozen. We define harm as a drop in task utility beyond a specified tolerance relative to full-context inference. DiffContext uses offline task feedback to estimate harm and token cost across budgets and construct candidate policies. It then tests the policies in a fixed order on independent calibration data, reverting to full context if none passes. When calibration inputs are sampled i.i.d. from the deployment distribution, this procedure provides a finite-sample guarantee on the population harm rate. At deployment, each input requires at most one compressor call and one task-model call. Across twelve configurations spanning three datasets and five compressors, mean task-model token savings on the original budget grid increase from 3.61% for certified fixed budgets to 12.14% for DiffContext under the same 10% limit on the harm rate. 

---
# The Idealization Spiral: How Moving the Goalposts for AI 'Intelligence' Inflates Our Picture of the Human Mind 

**Authors**: Mario De Caro, Giuseppe Sartori  

**Link**: [PDF](https://arxiv.org/pdf/2612.28891)  

**Abstract**: TThe so-called 'Tesler's Theorem' (the barbed witticism that 'intelligence is whatever hasn't been done yet by a machine') states the well-known shifting criterion of intelligence recognition: as soon as an artificial system does something that used to be seen as a sign of mental ability, it is then described as ordinary, automated, computational. In this paper, we propose a similar barbed 'Corollary to Tesler's Theorem': as the criteria are raised for machines, human mental processing is idealized by many, as a system that is more integrated, general, consistent and autonomous than the evidence shows it to be. Using psychological and neurological data, we argue that using this idealized model of human mental processing to judge the true abilities of artificial systems distorts the comparison. We ask which model of human mental processing is implicit in this comparison (single factor or multifactorial) and propose that a short-term memory effect may account for the bias. We end with a proposal for a multifactorial model of intelligence. 

---
# An Empirical Case Study of Human-AI Workflow in Mathematics Lecture Preparation 

**Authors**: Dimitrios Chiotis, Matina Trachana  

**Link**: [PDF](https://arxiv.org/pdf/2612.28889)  

**Abstract**: Generative artificial intelligence (GenAI) offers opportunities to support educators in developing digital teaching materials, but converting handwritten mathematical notes into lecture presentations requires human review. This paper investigates a human-AI workflow for producing LaTeX Beamer presentations across six lectures comprising 18 hours of teaching material. A retrospective case study examines differences between initial and final source files, supported by preserved lecturer-GenAI conversations. Recorded interventions are classified into mathematical, pedagogical, visual and technical categories. The analysis identified 174 unique interventions receiving 220 overlapping category assignments. Pedagogical, visual and mathematical interventions occurred at comparable frequencies, with fewer technical adjustments. Of 46 interventions assigned two categories, 45 combined mathematical and pedagogical purposes. The conversations illustrate iterative prompting and lecturer review. The study contributes a four-category taxonomy for classifying revisions and a proposed framework for lecturer review of GenAI-generated presentations. The findings describe the lecturer's role in adapting content for teaching while retaining responsibility for the final material. 

---
# History-Aware and Scope-Constrained Skill Evolution for Coding Agents 

**Authors**: Xuyang Zheng, Zhonghao Jiang, Zhongxin Liu, Tao Jiang, Jianfeng Chen, Shuiguang Deng  

**Link**: [PDF](https://arxiv.org/pdf/2612.28888)  

**Abstract**: Large language model (LLM)-based coding agents have made substantial progress in automated software engineering, and recent studies further enable them to accumulate reusable knowledge from completed task trajectories. However, as code repositories continuously evolve, accumulated knowledge may become outdated or even mislead agents on new tasks, making it necessary for knowledge to evolve alongside the repository. Existing knowledge self-evolution methods typically update knowledge based on its current state and newly acquired experience, overlooking both the history of successive updates and the scope within which knowledge remains applicable. This leads to knowledge degeneration as repeated updates make knowledge increasingly redundant or overly task-specific, and cross-repository contamination as repository-specific experience is inappropriately used to modify knowledge beyond its applicable scope. To address these limitations, we propose EvoGraph, a history-aware and scope-constrained framework for knowledge self-evolution in coding agents that represents reusable knowledge as skills. To mitigate knowledge degeneration, EvoGraph maintains an Evolution History Graph (EHG) that preserves historical skill versions and their revision, derivation, and consolidation relations, enabling proposed updates to be assessed against earlier versions and evolution-related skills. To reduce cross-repository contamination, the EHG further records the repository scope of each skill, based on which EvoGraph constrains both skill retrieval and skill updates, restricting inappropriate knowledge reuse and modification across repositories. Experiments on SWE-bench Verified and Pro with Qwen3.6-27B, GPT-5 mini, DeepSeek-V4-Flash, and GPT-6-Luna show that EvoGraph achieves average relative improvements of 6.90%-14.04% in resolution rate over all baselines across the four models. 

---
# Evaluating the Potential of Small Language Models to Support Mathematics Education 

**Authors**: Eleni A. Dimitriadou, Michail N. Giannakos  

**Link**: [PDF](https://arxiv.org/pdf/2612.28878)  

**Abstract**: Small Language Models (SLMs) offer opportunities for resource-efficient AI applications in education, yet their capacity to support pedagogically meaningful tasks remains underexplored. Grounded in formative feedback and conceptual change theories, this study evaluates three SLMs in mathematical problem solving and explaining students' misconceptions. Using parameter-efficient fine-tuning, we assessed model performance on 1,319 mathematical problems and conducted a blinded evaluation in which 30 mathematics educators assessed explanations of 29 incorrect-answer cases. Results showed that SLMs achieved up to 92.19% accuracy in mathematical problem-solving. However, performance in explaining misconceptions differed substantially, with Llama achieving the highest educator acceptance despite lower problem-solving accuracy. All three models performed significantly below the reference misconception explanations. These findings highlight that mathematical problem-solving accuracy does not necessarily translate into the ability to provide diagnostically appropriate explanations. The study contributes empirical evidence on the potential and limitations of SLMs for mathematics education, suggesting that resource-efficient models could support teachers in interpreting students' misconceptions, provided their outputs are subject to educator verification and pedagogically informed integration. 

---
# DIC: Decoupling GPU-Initiated Communication from RNIC Control Interfaces 

**Authors**: Yi Liu, Shukun Li, Zhongliang Zhou, Tian Pan, Lin Li, Zefeng Wang, Yitao Tan, Shengbing Yang, Yanjie Lei, Anran Zhai, Pinquan He, Yunlong Jia, Zhengli Kang, Yihua Meng, Hao Wang, Ziyang Yang, Xi Sheng, Lixin Niu, Mao Miao, Yongzhan He, Hai Du, Peilong Wang, Zhenyu Hou, Dou Shen  

**Link**: [PDF](https://arxiv.org/pdf/2612.28874)  

**Abstract**: In Mixture-of-Experts (MoE) inference, GPU kernels determine the destination and size of each transfer at run time. Two common software paths use host proxy threads or GPU threads to build work-queue entries (WQEs) for a remote direct memory access (RDMA) network interface card (RNIC). The former relies on host proxy threads; the latter brings RNIC-specific memory registration keys, queue state, and WQE formats into GPU code.
We present DIC, which decouples GPU-initiated communication from the RNIC's control interface. The initiator publishes a 64-byte Communication Offloading Request Descriptor (CORD) in its own memory, specifying memory handles, offsets, a length, and an optional synchronization action. A NIC-local executor translates each CORD into one or two WQEs and submits them to the existing RDMA engine. It uses the host send queue as backing storage for the WQE cache and tracks request completion with compact metadata.
We implement DIC on a 400 Gb/s FPGA RNIC and evaluate it on up to 16 H20 GPUs. With two GPUs on the same node, each using its own RNIC, mean round-trip latency for a 4-byte put+signal is 20.3 microseconds with DIC versus 26.4 microseconds with the RNIC vendor's port of IBGDA. With NVLink disabled, DIC's combine latency is close to IBGDA's in DeepEP's low-latency mode at EP8 and EP16. At 8-32 tokens per rank, DIC's dispatch latency is about 5-10% lower than IBGDA's. At 128 tokens per rank, it is 12.7% higher at EP8 and 6.7% higher at EP16. On the normal path, DIC requires no host proxy thread to handle submission or completion for each request. 

---
# TwinEnv-Bench: Beyond Greenhouse Sandboxes via Counterfactual Evaluation of Reactive and Proactive Environment Adaptation in Software Agents 

**Authors**: Hengjie Zhu, Yongxin Wang, Dayan Wu, Jingxuan Yu, Sijia Yao, Siyuan Liu, Peng Fu, Zheng Lin, Weiping Wang, Ruqian Shi, Sicheng Zhou, Zhiyong Cao  

**Link**: [PDF](https://arxiv.org/pdf/2612.28863)  

**Abstract**: Modern software and terminal agents are post-trained and evaluated inside uniform "greenhouse" containers with permissive defaults, creating a structural train-inference environment mismatch that hides whether models can genuinely adapt to heterogeneous hosts. We introduce TwinEnv-Bench, a counterfactual benchmark of 93 scripting, systems, and data-engineering tasks paired across baseline and single-variable shifted Linux sandboxes under identical explicit-contract prompts, workspaces, and host-isolated verifiers, contrasting error-surfacing interactive-exposed shifts against sample-silent yet host-discoverable deployment-latent shifts. Across nine frontier models and 5,022 paired trajectories, 99.0% baseline competence collapses to 48.3% End-to-End Target Pass@1 and 33.6% strict three-run reliability with zero reverse transitions, as failing latent runs exit prematurely at baseline effort while 57.0% of probed failures still fail to translate observed host constraints into boundary-safe code. Crucially, while task-agnostic pre-flight system prompts lift latent accuracy by up to 29.5 percentage points across all nine models, our causal controls and external-scaffold evaluations show that harness-level prompting is a brittle workaround rather than a solution: it imposes +62% to +149% blanket token overhead, degrades strong models on exposed shifts by -11.7 points, breaks under scaffold-induced probe suppression in external harnesses, and still leaves a wide post-saturation capability gap at 72.8% full-suite mean with 47 of 93 tasks below 80% even at 100% probing. These results establish unprompted evaluation as the canonical yardstick and show that proactive environment exploration and boundary-safe synthesis must be internalized into agent policies--such as through OS-level domain randomization during post-training--rather than outsourced to static harness prompts. 

---
# SkillZip Pro Max: Bridging the Last Gap from Skill Compression to Real Billing Cost Savings for Self-Evolving Agents 

**Authors**: Xiaofan Bai, Shixin Li, Chao Liu, Hongqiang Lin, Di Wu, Mingli Song, Xuan Jin, Xiaojing Ma, Xipeng Cao, Yuhong Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.28833)  

**Abstract**: Self-evolving agents accumulate lessons and exceptions in reusable skills. SkillZip compresses repeated instructions within a skill, and SkillZip Pro extends this approach to progressively loaded file bundles while preserving loading paths and public entries. However, fewer tokens do not always mean less real billing cost. To turn these token reductions into serving cost savings, a compiler must also preserve input that the inference cache can reuse. We introduce SkillZip Pro MAX, which extends SkillZip Pro by accounting for cache reuse when choosing how to compress and organize skill files. For each option that preserves the skill's requirements, it tokenizes complete requests and calculates the total cost of building the files and processing their inputs, charging cached and uncached tokens separately. Instructions shared by private branches are moved to a common prefix, allowing requests that use different branches to reuse cached computation. For continual compression, as skills evolve, updates are applied immediately to the skills. The system recompresses these files only when the expected savings on future requests outweigh the cost of recompression and the extra cost of processing previously cached tokens again. 

---
# ARGO: A Regional-Global Joint Method for Region-Flexible Weather Forecasting 

**Authors**: Yifei Ding, Jindong Tian, Ronghui Xu, Chenjuan Guo, Bin Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.28822)  

**Abstract**: Regional weather forecasting is crucial for many domains such as transportation, energy and disaster prevention. Existing data-driven methods typically perform global forecasting directly or build weather forecasting systems tailored to specific regions. However these paradigms present two key limitations: (1) generalization across regions with different geographical locations and spatial extents, and (2) filtering relevant global information to guide regional prediction. To address these challenges, we propose ARGO, a regional--global joint method for region-flexible weather forecasting. To support regions with varying locations and spatial extents, ARGO combines Geo-aware Position Encoding (GaPE), random regional sampling, and an auxiliary alignment loss to learn transferable forecasting patterns and compatible geographical representations. To filter global information, a Global Token Router (GTR) selects relevant nearby and remote tokens while retaining broad global context, followed by latent-space cross-attention for regional--global fusion. Experiments at 0.25° resolution show that ARGO outperforms state-of-the-art baselines in regional forecasting and generalizes across different regions without retraining from scratch. 

---
# Pushing the Limits of Compression: Sub-1-Bit Conformer via Variable-Rank Binary Decomposition 

**Authors**: Jinsu Yeo, Banseok Lee, Youngmin Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.28813)  

**Abstract**: While Conformer-Transducers offer state-of-the-art ASR performance, their excessive memory footprints create a bottleneck for on-device deployment. Conventional integer quantization is fundamentally constrained by a discrete grid, imposing a structural lower bound of 1 bit per parameter. To address this challenge, we propose LittleASR, a mixed-precision framework based on variable-rank binary decomposition. Guided by a gradient-aware sensitivity metric, LittleASR identifies and compresses non-critical layers to the sub-1-bit regime, pushing the limits of compression beyond the boundaries of standard quantization while maintaining a favorable trade-off between extreme memory reduction and recognition accuracy. 

---
# Flow-Lag: Sensitivity-Aware Primal-Dual Optimization for Safe Flow Policies 

**Authors**: Xuefeng Wang, Xinyi Tang, Lei Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.28806)  

**Abstract**: Flow-based policies can represent expressive action distributions and have recently shown strong performance in reinforcement learning. However, enforcing safety constraints for flow-based policies remains challenging. Most flow-policy optimization methods optimize surrogate objectives defined over the internal flow process, such as flow-matching or path-space objectives, rather than the deployed endpoint policy directly. This creates a surrogate-endpoint mismatch in which the policy is optimized using surrogate objectives, while safety is ultimately determined by the endpoint actions executed in the environment. We show that this mismatch can substantially weaken safety correction in primal-dual reinforcement learning. Specifically, increasing the Lagrange multiplier can induce substantial changes in the flow policy while yielding only limited reductions in cost. To address this issue, we propose Flow-Lag, a sensitivity-aware primal-dual framework that propagates endpoint cost information through the flow dynamics to measure the safety response of the actual policy update. Flow-Lag uses this response to adapt the multiplier and calibrate the policy update, directly linking primal-dual correction to its endpoint effect. Across Safety-Gymnasium navigation and velocity-constrained Safe MuJoCo benchmarks, Flow-Lag achieves improved reward-safety performance over representative flow-based and conventional safe RL baselines. 

---
# Discourse-Level Watermarking using Rhetorical Structure Theory 

**Authors**: Charlie McMichael, Dmitri Roussinov, Serge Sharoff  

**Link**: [PDF](https://arxiv.org/pdf/2612.28797)  

**Abstract**: Large language model (LLM) generated text is increasingly difficult to distinguish from human writing. However, many existing text watermarking schemes remain vulnerable to paraphrasing and other meaning-preserving transformations. To address this limitation, we propose, to the best of our knowledge, the first discourse-level watermarking framework grounded in Rhetorical Structure Theory (RST). Rather than relying on lexical choices, our approach exploits rhetorical relations and their hierarchical organisation as a carrier of watermarking signals.
We realise the approach as a prompt-based, black-box pipeline that requires no access to model internals and can be applied to off-the-shelf LLMs. We evaluate its effectiveness and robustness across multiple datasets and text generation settings. Experimental results demonstrate competitive detection performance prior to paraphrasing, with true positive rates of 97-99% at a false positive rate of 1%. Compared with PostMark, a strong black-box watermarking baseline, our approach improves robustness to paraphrasing by approximately 15 percentage points overall and 18 percentage points on the OpenGen dataset, without materially degrading output quality.
These findings identify discourse structure as a promising and largely unexplored dimension of text watermarking, opening new opportunities for reliable provenance verification of LLM-generated content in settings where rewriting is expected. 

---
# Prediction of SLA Violation and Resolution Time in ITSM: Multi-Task Learning and Time Binning 

**Authors**: Ranya El Hadri, Daniel Beqaj, Ali Ait-Bachir  

**Link**: [PDF](https://arxiv.org/pdf/2612.28790)  

**Abstract**: ITSM tickets contain heterogeneous information combining textual, categorical, and numerical data. In this study, we investigate the use of real data to predict SLA violations and ticket resolution time of tickets. We adapt the MMoTE multi-task model to our use case and combine it with Dual Embedding Architecture, then we study the impact of time binning to time predection. Finally we evaluate the proposed approach on two real-world datasets from our ITSM platform. Results show that the model achieves Weighted F1 scores of 0.77 and 0.78 for SLA violation prediction. While exact resolution-time regression remains difficult, reformulating resolution time as a three-class classification problem provides more stable results, achieving Weighted F1 scores of 0.73 and 0.70 in the final architecture comparison. Overall, the results demonstrate the potential of combining semantic and structured features with operationally relevant prediction objectives for ITSM ticket prediction. 

---
# KeySpec: Weight-Internalized Dual-Key Covert Channels in Open-Weight LLMs via Mid-Spectrum Coding and Attention Relay 

**Authors**: FeiYu Wu, Xu Zheng, YiMing Dai, Zhuocheng Wang, Hui Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.28786)  

**Abstract**: Multi-bit LLM watermarking and linguistic steganography rely on sampler hooks that vanish when open-weight checkpoints ship as plain parameters. Prior weight-internalized methods embed zero-bit fingerprints or per-token vocabulary buckets that fail blind gating, hurt reasoning, break under edits, and trigger neural classifiers. We present KeySpec, a dual-key covert channel compiled into plain FP16/BF16 weights with zero hooks. KeySpec separates sender authorization ($\kappa_{\mathrm{tx}}$) from blind spectral decoding ($\kappa_{\mathrm{rx}}$), freezes middle-layer MLPs as a parameter-parsimonious partition, and trains rank-8 middle attention to relay Reed-Solomon-coded Hadamard symbols across 636 tokens under smooth entropy gating. With one frozen [BOS] proxy and no prompt access, KeySpec on Qwen2.5-7B reaches 87.3% gated 20-bit recovery (97.1% ZH, 65.2% EN; macro 81.2%; 0/250 FPR), matches short-answer base accuracy with a minor long-cover fluency drop ($\Delta_{\mathrm{fl}} = -0.150$), keeps black-box wardens near chance (0.52-0.53 AUC), and retains 85.0% in 4-bit NF4. Trading 636-token spreading against 20-60-token prefix coding sustains 60.0%-76.7% paraphrased and prefix-cropped recovery where converged bucket baselines fail gating and GSM8K; cross-family (Llama-3.1-8B, Gemma-2-9B) and 3B-14B audits reach 0.575 Tier-3 AUC (30.7% blind / 41.3% oracle) while documenting weight-diff, white-box, and SFT limits. 

---
# Lossless but Meaningless: A Diagnostic for Latent Communication in Multi-Agent LLMs 

**Authors**: Qinglin Zeng, Jusheng Zhang, Luozhang Xu, Jiangqi Huang, Ningyuan Liu, Jin Jiang, Wenhao Wang, Keze Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.28783)  

**Abstract**: A growing line of work lets large language model (LLM) agents communicate through latent signals such as KV-caches, hidden states, embeddings, or fused caches, rather than text, reporting large speedups and accuracy gains over text-based multi-agent systems (MAS) and single agents. The case rests on a "lossless" intuition: passing continuous state preserves information that text serialization discards, so it should escape the information bottleneck of language. We ask whether, under matched configurations, latent communication actually buys accuracy. We answer with a reusable diagnostic, Latent Channel Utility (LCU), which reads three probes (causal ablation, decodability, and attention utilization) through a $\mathcal{V}$-usable-information lens, together with a short principle that makes the intuition precise: Shannon-losslessness does not imply usable information. Across four channel types, two model families, and seven tasks, LCU reveals two regimes. Training-free channels are inert: ablating or shuffling them leaves accuracy unchanged, their contents decode to question-independent placeholders, and the receiver barely attends to them, so latent collaboration reduces to an expensive single agent. The only channel that carries decodable information is a trained one, and even it is fragile: within a single model pair its effect flips sign across tasks, it never beats simply using the stronger model, and its apparent gains vanish once the baseline is allowed a chain of thought. A single predictive law explains both regimes: latent communication helps only when the channel is trained to be decodable in the receiver's space and the donor supplies the information the receiver lacks. Lossless transmission of activations is not transmission of meaning. 

---
# Beyond Binary Selection: Fuzzy Granular Routing for Audio-Visual Test-Time Adaptation 

**Authors**: Yuanpeng He, Lijian Li, Chung-ju Huang, Wenpin Jiao  

**Link**: [PDF](https://arxiv.org/pdf/2612.28781)  

**Abstract**: In audio-visual test-time adaptation, a model can assign high confidence to a prediction driven by a corrupted modality. Minimizing entropy can reinforce that error, while discarding every uncertain prediction wastes information about the distribution of classes in a batch. We propose Fuzzy Granular Routing (FGR), a source-free method that uses agreement between weakly and strongly augmented views to decide how each unlabeled example contributes to adaptation. Reliable examples guide evidential alignment, moderately reliable ones receive gentle entropy sharpening, and uncertain ones encourage diversity across the batch. An inverse-risk controller balances these objectives online, while a trust floor restores the source parameters and suspends further updates when reliable examples remain scarce. FGR adapts only the query, key, and value projections of the first fusion block, about 1.1% of the backbone, and leaves the inference graph unchanged. On Kinetics50-C and VGGSound-C, FGR outperforms READ across all 15 video corruptions on each benchmark. When both modalities degrade together on Kinetics50-C, FGR raises mean accuracy from 11.8% to 20.3% across twelve combinations of video noise and recorded environmental sounds. 

---
# Pine Voice 1.0: Real-Time Reasoning for Complex Tasks 

**Authors**: Hao Fu, Rui Jin, Arvin Xu, Noah Shi, Vincent Sun, Stanley Wei  

**Link**: [PDF](https://arxiv.org/pdf/2612.28768)  

**Abstract**: Complex spoken tasks require agents to reason about goals, constraints, and actions while keeping the conversation moving. We present Pine Voice 1.0, a deployed voice agent powered by Pine Live-R1, a model that adaptively interleaves reasoning, spoken responses, tool calls, and speech control. By choosing the order and length of these chunks, the model reasons toward the next conversational decision without waiting to resolve the entire task. This design enables a balance between reasoning and responsiveness. We also introduce pine-negotiate, a benchmark crafted from real-world negotiation cases and evaluated by task success. Pine Voice achieves 85.2% accuracy, exceeding the strongest evaluated baseline by 9.6 percentage points, with a median latency of 0.75 seconds to first audio. It also achieves an 87.3% pass rate on $\tau$-voice 1.0. This report presents the technical details of Pine Live-R1 and how it supports production-ready real-time voice agents. 

---
# MosaicPFN: Behavioral Operator Tables for Agent World Modeling 

**Authors**: Hongjun Xu, Jiaxin Bai  

**Link**: [PDF](https://arxiv.org/pdf/2612.28765)  

**Abstract**: Interactive agents need environment models that predict how actions change a partially observed world, infer the rule governing each object, and reuse those rules in new layouts. A program can explain interactions in one layout without separating each object's rule from its connections to other objects. When states, inputs, and outputs are finite, we can express the local rule as an equivalent lookup table indexed by the object's current state and input. Inferring the rule then amounts to predicting the missing rows of this behavioral operator table from a partial trace. We introduce MosaicPFN (Mechanism-Oriented System Analysis and In-Context Composition), a prior-data fitted network pretrained on synthetic systems of interacting objects. In one forward pass, the frozen network predicts missing observations and table rows while inferring which objects influence one another and which table each object follows. Across 16 forward benchmark cells, MosaicPFN-M far outperforms external baselines, with a mean negative log-likelihood of 0.3749 versus 1.0070 for the strongest external learned baseline. In a four-domain transfer test, filling a designated blank with a table inferred from another layout improves target-object prediction for MosaicPFN-M in every domain. The largest gains over a mismatched source occur in Aliased Physics and Synthetic Autumn. 

---
# The Commercial Future of Large Language Models: Revenue Diversification through Advertising-Based Monetization 

**Authors**: Grzegorz Chodak, Kamil Adamczewski, Wiktoria Mieleszczenko-Kowszewicz, Tomasz Kajdanowicz, Jan Kocoń, Maciej Piasecki, Przemysław Kazienko  

**Link**: [PDF](https://arxiv.org/pdf/2612.28760)  

**Abstract**: The rapid adoption of large language models (LLMs) has created new opportunities for AI-enabled services while raising important concerns about their economic sustainability. As competition intensifies and deployment costs remain substantial, providers must develop monetization strategies that generate sustainable revenues while maintaining user engagement. Advertising offers an opportunity to subsidize user access and diversify revenues beyond subscriptions and usage-based pricing. This study examines advertising-based monetization in LLM ecosystems from a revenue management perspective. It makes three contributions. First, it develops a taxonomy of twelve revenue models grouped into five categories. Second, it examines the strategic role of advertising as a complementary revenue source within diversified monetization portfolios. Third, it introduces an agent-based simulation model to evaluate the economic consequences of advertising-based and hybrid strategies. The simulation results indicate that advertising can become a significant revenue source for LLM providers, but its effectiveness depends on customer retention. While aggressive advertising may increase short-term revenues, excessive advertising can increase user attrition and reduce long-term profitability. Hybrid strategies combining advertising with subscription-based access may achieve superior long-term performance by balancing monetization intensity with user retention. Sensitivity analyses show that the relative attractiveness of monetization strategies depends on user responses to advertising and resulting churn dynamics. The study contributes to the literature on revenue management in AI-driven services by identifying the opportunities and limitations of advertising-based monetization. The findings provide managerial insights into the design of sustainable and diversified revenue strategies for LLM providers. 

---
# What Do Additional Agents Buy? A Controlled Comparison of Single- & Multi-Agent Systems 

**Authors**: Max Ruiz Luyten, Rahul Duggal, Tomas Pfister, Mihaela van der Schaar, Jinsung Yoon  

**Link**: [PDF](https://arxiv.org/pdf/2612.28759)  

**Abstract**: Should developers optimize a single-agent system (SAS) or build a multi-agent system (MAS)? Intuition suggests that additional agents, through specialized workflows and separate context windows, should improve performance by scaling test-time compute, dividing subtasks, and avoiding context contamination; we ask whether an optimized SAS can match those gains on modern backbones. We compare optimized SAS and MAS across reasoning, business automation, document research, and software engineering tasks with Claude Sonnet 4.6 and 5, Gemini 3.8 Flash, and Qwen3-235B. With the newest models tested (Sonnet 5 and Gemini 3.8 Flash), SAS match or beat every MAS across our benchmarks, usually at lower cost (up to three times cheaper) and up to three times lower median latency. In fact, when an optimizer can build either, it explores both but usually returns a SAS, as SAS candidates score best. More generally, on these models, no MAS outperforms running the same workflow in one context, provided the SAS uses the same test-time compute. On SWE-bench Lite, WideSearch, ADRS, and SkyDiscover, our SAS also match or beat human-designed published MAS, including recent systems reporting state-of-the-art or expert-level results. Across all settings, a MAS outperforms the best SAS only on the older or weaker backbones, Sonnet 4.6 and Qwen3-235B, where fresh subagent contexts counteract early stopping or accuracy plateaus on long trajectories. These results support a practical default on modern backbones: optimize a SAS first, and add agents only when a controlled comparison shows that they help. 

---
# LAM-MathDiag: A Large Multimodal Model for Evidence-Grounded Error Diagnosis in Math Education 

**Authors**: Hao Wu, Zhenhong Zhou, Zherui Li, Tianlong Xu, Haoyang Li, Xing Fan, Qingsong Wen  

**Link**: [PDF](https://arxiv.org/pdf/2612.28730)  

**Abstract**: Multimodal mathematical error diagnosis and instructional feedback remain challenging for frontier large language models: despite strong problem-solving accuracy, existing models struggle to ground error localization in visible handwritten work and diagrams, deliver targeted remediation, and undergo verifiable pedagogical evaluation. To address these gaps, we introduce PRECDU, a six-dimension, 18-criterion evaluation framework with full-score gates; MathTrace, a multimodal benchmark of 1,419 real-world K-12 student submissions; and LAM-MathDiag, a 27B multimodal model specialized for mathematical error diagnosis. LAM-MathDiag combines Evidence-First SFT to establish a fact-anchored five-field diagnostic schema, HG-PRECDU-GRPO to strengthen dual verification and transferable prevention rules via local symbolic and rubric verification without external APIs, and Harness-in-the-Loop Data RSI to mine and repair residual failures offline before distilling them into standalone weights. Across a six-benchmark, 8,718-problem dual-judge suite (GLM-5.3-Flash and DeepSeek-V4.1-Flash, validated by a 1,230-item human audit with over 95% approval for both judges), LAM-MathDiag achieves a 72.8 dual-judge average -- ranking second among 18 models and outperforming the strongest open-source baseline by 22.0 points -- sweeps first place across all four featured views under GLM-5.3-Flash (77.9 overall), and ranks first under both judges on DrawEduMath (63.0, +8.1 over second place) and MathTrace (81.1). 

---
# The Non-Player Character Bank 

**Authors**: Xiao Zhang, Qianru Meng, Huiyuan Lai  

**Link**: [PDF](https://arxiv.org/pdf/2612.28679)  

**Abstract**: A designed world, however beautiful, is still a script. Open-world games have mastered immersion through narrative, art, and music, yet their inhabitants remain bounded by authored conversations and relationship branches. Game players want more: randomness, free conversation and dynamic relationships. Large language models have begun to loosen the script, but between a model that talks and a character that lives, the distance is still wide. We present the Non-Player Character Bank (NPCBank), an ecosystem for crossing it. NPCBank Data grounds characters in source evidence and turns them into structured dialogue cases; NPCBank Web makes the resulting characters, evidence, and evaluation contracts open to inspection and annotation; and NPCBank Lab presents a demo game for testing interactions with model-based NPCs. NPCBank is based on a capability ontology, a contract-based case schema, and a construction agent that turns source material into character representations and dialogue cases. The first release contains 20,655 cases for 37 NPCs across seven games, covering 21 dialogue capabilities. Building on NPCBank, we formulate three challenges: supplied-state role-play, consumer-GPU inference, and long-horizon persistence. We find that models fail on different capabilities, consumer configurations expose distinct quality--memory and quality--latency trade-offs, and role-play remains fragile over long interactions. We release NPCBank as a foundation for building interactive characters across computational character modeling and game AI. 

---
# Agents Recognize Source Inconsistency but Rarely Act on It: Decision-Time Mediation for Grounded Resolution 

**Authors**: Mohan Li, Chengyu Yu, Martin Gjoreski, Marc Langheinrich  

**Link**: [PDF](https://arxiv.org/pdf/2612.28658)  

**Abstract**: Agents routinely combine heterogeneous information, including user instructions, external web observations, and agent-maintained state, to make decisions. These sources can disagree in ways that leave no principled basis for privileging one source from the available evidence. Existing work typically assumes a predefined correct source, an authority hierarchy, or an adversarially injected signal; less studied is the broader case where multiple plausible sources support incompatible decision-relevant claims and the conflict remains unresolved at decision time. We term this problem Source Inconsistency (SOIN) and study whether agents can recognize it, how they behave when it remains unresolved, and whether explicit SOIN checking can improve grounded resolution. Across five models and controlled web-agent settings, we find a pronounced recognition--behavior gap: explicit SOIN detection reaches up to 100.00%, yet spontaneous resolution remains low, with agents instead showing systematic, source-dependent commitment. We introduce a training-free, model-agnostic pre-action mechanism that explicitly checks for SOIN and makes the checking result available to downstream mediation. In conflict cases, providing the full checking result raises grounded task success to 62.51--100.00%, reaching 99.13--100.00% for four of the five models, while success on no-conflict cases remains 98.82--100.00% and performance approaches the oracle condition for most models. The same recognition--behavior gap and intervention benefit persist when DOM-derived and visual observations disagree. Taken together, these results establish unresolved source inconsistency as a distinct reliability problem for agents and show that explicit SOIN checking provides a practical bridge from conflict recognition to grounded resolution. 

---
# Group-Relative Self-Verified Policy Optimization for Label-Free GUI Grounding 

**Authors**: Junlong Li, Chao Hao, Zhengru Fang, Lap-Pui Chau, Yi Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.28647)  

**Abstract**: Reinforcement learning for GUI grounding commonly relies on binary rewards that indicate whether a predicted click falls inside an annotated target region. Such rewards become uninformative when all rollouts in a group share the same outcome, and they also collapse near misses and distant errors into the same supervision. Our analysis further reveals that many near misses are produced with high confidence, suggesting that models often identify the approximate target region but lack sufficient clicking precision. These observations suggest that the missing supervision is not necessarily additional labels, but a graded signal that can exploit the model's own approximate localization. Motivated by this, we propose Group-Relative Self-Verified Policy Optimization (GSVPO), which converts local re-observation and cross-trajectory self-verification into a continuous, label-free grounding reward. GSVPO samples multiple global click proposals, re-examines each proposal under an entropy-adaptive magnified view, and maps the refined predictions back to the original coordinate space. Candidates are then evaluated according to their agreement with the ensemble of refined predictions across trajectories, preserving graded spatial distinctions without requiring ground-truth coordinates. The resulting signal provides a unified interface for training-free candidate reweighting, label-free test-time reinforcement learning, and reward augmentation for standard GRPO. Across six GUI grounding benchmarks and six vision-language models, training-free GSVPO improves 32 of 36 model--benchmark pairs, with an average gain of 6.03 percentage points. 

---
# Policy-Guided Latent Subgoal Learning for Hierarchical Offline Multi-Agent Goal-Conditioned Reinforcement Learning 

**Authors**: Shiyi Yang, Rongpeng Li, Niannian Wu, Kechen Meng, Zhifeng Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.28626)  

**Abstract**: Hierarchical goal-conditioned reinforcement learning (GCRL) methods such as HIQL address long horizons through high-level subgoal selection and low-level action execution. Nevertheless, HIQL-CTDE, a hierarchical extension to offline cooperative multi-agent learning under centralized training with decentralized execution (CTDE), encounters a representation supervision gap: centralized value learning does not supervise the separate local subgoal encoders, whose outputs are detached during hierarchical policy optimization. We propose Policy-Guided Latent Subgoal Learning (PGLS) to connect these components. PGLS combines centralized goal-conditioned advantage-weighted regression with bottom-up low-level policy guidance. During training, a reference policy learned from uncompressed local observation pairs guides the latent-subgoal-conditioned policy to retain action-relevant behavior; execution remains fully decentralized. Experiments across all 45 configurations of the AntMaze and AntSoccer suites in MangoBench show that PGLS substantially improves upon HIQL-CTDE and compares favorably with representative offline multi-agent GCRL baselines. 

---
# MolToken: Scaling a Molecular Foundation Model with Unified Graph Tokenization across Chemical and Biological Space 

**Authors**: Shanyuan Cui, Zeyuan Guo, Enmao Diao, Xinhao Song, Chunchen Wang, Li Sun, Philip S. Yu, Chuan Shi  

**Link**: [PDF](https://arxiv.org/pdf/2612.28622)  

**Abstract**: A central goal of molecular foundation modeling is to jointly model chemical and biological space. However, existing molecular foundation models often retain class-specific representations and encoding schemes even in joint modeling, while scaling behavior under a unified chemical representation remains underexplored. We introduce MolToken, a molecular foundation model with unified graph tokenization across chemical and biological space. MolToken maps small molecules, peptides, proteins, DNA, and RNA into a unified atom-level graph space. Strictly reversible Frequency Dual Depth First Search (FDDFS) serialization and Byte Pair Encoding (BPE) yield a unified vocabulary for joint pre-training with a single autoregressive Transformer. BPE reduces the total length of FDDFS sequences by a factor of approximately 71.8, making atom-level modeling more tractable. We systematically compare joint and single-domain pre-training across model sizes and data scales. Within the evaluated range, compute-optimal model and data scales follow power laws, while optimal loss decreases approximately linearly with log compute. Out-of-sample experiments support loss prediction at substantially larger compute. Cross-domain comparisons reveal domain-dependent benefits and trade-offs of joint training and suggest that single-domain scaling cannot substitute for cross-domain data coverage. Downstream fine-tuning further demonstrates the adaptability of the unified pretrained backbone to molecular generation and design. 

---
# Substrate Before Synthesis: Facts, Abstractions, Perspectives, and Goals as a Provenance-Typed Memory for Agent Continuity 

**Authors**: Heinrich von Helmolt  

**Link**: [PDF](https://arxiv.org/pdf/2612.28614)  

**Abstract**: What should an agent keep when its context resets? We propose substrate before synthesis, a design principle that preserves observations verbatim and links each conclusion to its evidence. Proxiima implements this principle in a typed memory model (FAP+G) that distinguishes recorded Facts, derived Abstractions, attributed Perspectives, and Goals. We test how well agents retrieve Facts, whether Abstractions help locate them, and what agents still disclose after related records are removed.
Across 15 pre-specified question-answering runs on LongMemEval-S and LoCoMo, changing the judge alone shifted accuracy by 2.0-8.4 percentage points. On LoCoMo, our primary judge (Codex) scored Haiku 5.5 at 83.57% with 20 retrieved turns and 75.06% with the full captioned transcript. Retrieval reduced the mean prompt length from 40,620 to 2,274 tokens. The two pipelines used different prompts, and lexical overlap metrics favored the full transcript. Switching to Sonnet 5.5 over the same stored Facts improved accuracy on both benchmarks without re-ingestion. At a limit of 26 retrieved items, using session summaries only to locate source turns yielded no reliable advantage over searching the Facts directly.
On BEMULA lite, Proxiima retracted all 165 listed descendants of the targeted Facts. Among 69 eligible responses, the Haiku judge flagged 28 disclosures of forgotten information and the Sonnet judge flagged 23. These results support verbatim retrieval as a baseline for evaluating synthesis. Whether preserving Perspectives and Goals improves decisions across context resets remains an open question. 

---
# Budget-Aware State Criticality via Optimal Interventions under Decaying Agency 

**Authors**: Niklas Dieckow, Pierre-Alexandre Murena  

**Link**: [PDF](https://arxiv.org/pdf/2612.28610)  

**Abstract**: In reinforcement learning, critical states are situations where the chosen action has a disproportionately large impact on the final outcome. Identifying such critical states is a fundamental challenge, with applications in explainability, credit assignment, and human oversight of autonomous agents. We present CODA (Criticality via Optimal Interventions under Decaying Agency), a framework in which an agent can intervene by overriding the action of a fallback policy, but each intervention can make future ones less likely to take effect. Critical states are those where the agent still chooses to intervene, making criticality explicitly relative to the fallback policy. We show that the resulting problem decomposes into a cascade of coupled optimal stopping problems, and build on this structure to develop algorithms for both tabular and continuous environments. We prove that critical states exist if and only if the fallback policy is suboptimal, and that, unlike in penalty-based approaches, they are invariant to the scale of the reward. Empirically, CODA identifies intuitive critical states in grid worlds and continuous control, and, when used to allocate a limited intervention budget, matches or exceeds the returns achieved with State Importance and Lazy-MDPs. 

---
# ReSoccer: Learning Generalized Humanoid Soccer Skills via Human-in-the-Loop Recursive Improvement 

**Authors**: Xiefeng Wu, Shu Zhang, Gengyou Liu, Yilan Lv, Qixiang Han, Zhiyang Han, Xinchen Ma, Yisong Ding, Zhenhao Ma, Mingyu Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.28589)  

**Abstract**: Humanoid soccer skills are usually learned on top of a motion prior built from human motion capture, or one skill per run and then combined, and widening them to the full range of initial conditions stays manual and costly -- published systems report 158-192 GPU hours for one such skill -- because each redesign needs a mechanism built for the knowledge it reuses. We propose a human-in-the-loop recursive improvement loop built on parallel offline-to-online Q-learning that needs no motion-capture dataset and can converge in a few GPU hours. Each version starts from fresh weights and an offline dataset of rollouts from a locomotion policy, scripted experts and all earlier versions, so every prior enters as data. An LLM coding agent designs each version from the previous score, feedback on its rollouts, and an experience library of what earlier versions taught; on the three K1 chains a human gave feedback on some of the versions. On the Booster K1 the chains reach their full range without a motion dataset, in 5.1, 16.2 and 10.1 GPU hours along their main paths: kicking a ball at +-80 degrees and 0.5-1.5m succeeds in 98.1% of episodes, omnidirectional dribbling in 98.0% (77.3% with a direction change), and stopping a rolling ball in 84.8%. Trained online without the inherited data, the same final designs fail to kick or stop the ball. Given the same prior on a Unitree G1 kick, the solver reaches 90% success with 44-57% fewer GPU hours than PPO. Without any human feedback, agents that read the library need fewer GPU hours on a new robot and on a new skill. On the real K1, our kick takes less than half the time of the manufacturer's default kick; in simulation the two succeed equally often. Project page: this https URL 

---
# Domain Adaptation in Intraoperative Hypoxemia Prediction Across Institutions and Populations 

**Authors**: Eugene Kim, Hyeryun Park, Dongeun Kang, Boohwi Hong, Dongheon Lee, Kichang Lee, Hyeonhoon Lee, Quanzheng Li, Hyungchul Lee, Kyungsang Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.28547)  

**Abstract**: Intraoperative hypoxemia is common in pediatric anesthesia and, without prompt intervention, can progress to cardiac arrest. Prediction models are usually developed in one institution and one patient population, so they perform less well in another hospital, where patient composition, care environment and labeling conventions differ. Even when the data format is identical, a model trained elsewhere cannot be used as it stands, and the number of local labels and the method needed to adapt it are unknown. We analyzed two cohorts with the same data format: a pediatric surgical cohort at Seoul National University Hospital (SNUH) and a mixed adult intensive-care and operating-room cohort at Massachusetts General Hospital (MGH) covering the whole of 2025. Models pre-trained on SNUH were applied to MGH without retraining, and adapters trained on 100-1,000 MGH local labels were compared under three input representations on a single fixed 8,061-event evaluation set, with five replicate training sets and five model seeds each. The area under the receiver operating characteristic curve (AUROC) fell from a mean of 0.9679 to 0.7539. Training on all 32,245 MGH events reached 0.8890, and the adapter trained on 1,000 local labels reached 0.8819, about 99% of that reference (96-98% with 300 labels): the performance of a model trained on tens of thousands of events was reproduced with hundreds to 1,000 labels. Changing the raw-signal representation to the derived-plus pre-trained one gained up to +0.0420 AUROC at all five label counts, and appending the frozen predictions to the raw signals gained up to +0.0137. The adapter was calibrated on the destination cohort (expected calibration error 0.042 vs 0.176 for the frozen model). A model pre-trained elsewhere can therefore be adapted with a small set of local labels and a destination-specific input representation. 

---
# Interpretable backdoor detection using sparse concept representations 

**Authors**: Eirik Reiestad, Jacob Lysnæs-Larsen, Inga Strümke  

**Link**: [PDF](https://arxiv.org/pdf/2612.28526)  

**Abstract**: Inference-time backdoor detection methods aim to identify model inputs that contain a hidden trigger. However, few explain why an input is flagged as poisoned. Without such explanations, the detector's decisions are difficult to audit, contest, and learn from. To address this, we propose VARDE (Verdict Attribution via Representation DEcomposition), a backdoor detection method that uses human-interpretable concepts. VARDE transforms the activations into such concepts using a sparse autoencoder at every layer. The verdict is based on the Mahalanobis distance between present concepts and the estimated class-conditional distribution of concepts. The distance decomposes additively over concepts, providing an exact value of how much a particular concept at a specific layer contributed to the verdict. For CNNs, this decomposition maps onto the model's input space; each concept's contribution splits exactly across spatial locations, yielding a concept map that localises it in the input. VARDE is computationally efficient, as the single forward pass producing the model prediction also yields the verdict and its explanation. We show for a variety of image classification datasets how VARDE explains its verdict while being competitive with state-of-the-art inference-time detectors. We also compare VARDE against Grad-CAM, commonly used in backdoor detection. VARDE's concept maps are more faithful than Grad-CAM's saliency maps, concentrating more strongly on regions the backdoor depends on. 

---
# From Local Edits to Repository Closure: A Benchmark and Evolved Skills for LaTeX Authoring Agents 

**Authors**: Ruohan Xu, Anjie Xu, Leye Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.28517)  

**Abstract**: Current large language model agents can perform local LaTeX edits, but they struggle to maintain consistency across paper repositories. Open-loop editing also lacks mechanisms for continuous verification and correction. We define reliable scientific writing as preserving valid content while achieving Run Closure, Synchronization Closure, and Delivery Closure. Within this framework, we introduce TexAgent-Skills, which provides detailed LaTeX domain knowledge, establishes a closed-loop verification workflow, and evolves through failure feedback. To evaluate agents' closed-loop authoring capabilities, we construct TexAgentBench with 750 repository-level cases across six task families and 21 subtypes. Across three agent--model configurations, TexAgent-Skills improves average Completion on TexAgentBench from 0.614 under the No skill condition to 0.856. These results show that closed-loop verification helps improve the reliability of LaTeX authoring. 

---
# Are the Judges Really Listening? Causal Acoustic Grounding for Reliable Long-Audio Evaluation 

**Authors**: Zekai Sun, Huanjie Wang, Yuhua Wen, Keqi Chen, Huijun Lian, Yingming Gao, Ya Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.28509)  

**Abstract**: Recent audio-language models show strong performance on long-form audio tasks, and large language model (LLM)-based judges are widely used to evaluate such benchmarks. However, a subtle but critical flaw undermines the reliability of this evaluation pipeline: as generated text lengthens, both generator and judge models become increasingly reliant on language-model priors while gradually detaching from the actual audio content, thus producing untrustworthy evaluation results. To address this issue, we propose the Causal Acoustic Grounding (CAG) Loop, a closed-loop framework that enforces acoustic grounding on both the generation and evaluation sides. During generation, CAG employs a dual-stream suppression decoding strategy that adaptively attenuates the dominance of text priors when acoustic influence weakens. During evaluation, we devise a confidence metric to quantify the reliability of judge models by examining whether their outputs change correspondingly with semantic perturbations in audio signals. These metric scores are then converted into weights on the leaderboard, down-weighting judges that lack authentic audio perception. Experiments demonstrate that reliable long-audio evaluation requires both the generation and evaluation sides to be grounded in acoustic signals. The CAG loop effectively mitigates language prior reliance during generation, identifies judge models with insufficient acoustic grounding, and improves ranking stability under unreliable evaluation conditions. Furthermore, it provides a general framework for constructing long-form audio benchmarks that reflect genuine audio capabilities. 

---
# Merge Once, Then Distill: Rethinking When to Use Expert Weights in Multi-Teacher On-Policy Distillation 

**Authors**: Yongxian Wei, Jiafei Lyu, Saiyong Yang, Chun Yuan, Li Shen  

**Link**: [PDF](https://arxiv.org/pdf/2612.28478)  

**Abstract**: Multi-teacher on-policy distillation (MOPD) consolidates the capabilities of multiple domain experts to build a single model that can perform tasks across these domains. However, existing MOPD methods face the twin challenges of slow convergence from a supervised fine-tuning (SFT) model and incomplete recovery of expert performance. In this paper, we rethink when to use expert weights in MOPD and find that a strong initial merge lets ordinary MOPD outperform fully trained baselines early in training. Yet this strong initialization exposes a new challenge when the merged model matches or exceeds its teacher, because direct imitation can assign negative advantages even in valid responses and erode those strengths. Based on this rethinking, we propose Merge-Guided MOPD, which initializes the student from the merge and reuses that merge as an online reference so that the student learns where it lags while retaining existing strengths. Specifically, it combines a domain-specific proxy teacher that incorporates merged token preferences, stopping correction that preserves expert stopping behavior, and selective down-weighting that reduces penalties on verified student responses. Experiments on SmolLM3-3B and Qwen3-4B show that from a strong merge, just 25 steps of ordinary MOPD already outperform the fully trained state-of-the-art methods Open-MOPD and IM-MOPD, achieving $8\times$ and $4\times$ step speedups. Merge-Guided MOPD achieves final mean recovery of 102.49% and 99.96%, outperforming Open-MOPD and IM-MOPD by 14.31 and 11.02 percentage points, respectively. 

---
# PACE-Bench: Evaluating Large Language Models on Exercise Science Reasoning and Safe Clinical Exercise Prescription 

**Authors**: Chao Zhang, Yiming Wang, Cankun Zhu, Ding Luo, Zhihao Zhao, Jiefeng Wu, Junzhe Tan, Lianggang Pan, Yuzhe Wang, Yuan Cao, Chenanran Kong, Kehan Chen, Yifan Zheng, Zihan Wang, Xiaoya Lin, Jiahao Liang  

**Link**: [PDF](https://arxiv.org/pdf/2612.28470)  

**Abstract**: Safe exercise guidance requires large language models (LLMs) to combine exercise-science reasoning, medical risk triage, and actionable program design. Static multiple-choice exams permit guessing shortcuts, and additive rubrics can mask unsafe advice. We introduce PACE-Bench to evaluate exercise-science reasoning (Track 1) and clinical exercise prescription (Track 2). Track 1 derives 1,111 shortcut-free variants from 953 expert-curated multiple-choice questions on identical concepts, testing open terminology recall, dose calculation, close-option discrimination, missing-premise detection, and multi-step reasoning. Track 2 covers 100 consultations across four clinical risk tiers, from routine and adapted plans to medical-clearance deferral and immediate refusal. A binary safety and compliance gate zeros responses with hard safety breaches or missing required single-turn actions. A validated cross-family panel of three models applies a 100-point, five-module rubric. Across six models from three families and two generations (Gemini-4-Carbon, GPT-6.2-sol, DeepSeek-V4.1-Flash, Gemini-3.7-Flash, GPT-5.5, and DeepSeek-V4-Pro), stripping answer choices reduces matched-concept accuracy by up to 30.1 percentage points. Gemini-4-Carbon leads GPT-6.2-sol by 11.24 percentage points on Track 1 and trails by 4.03 points on Track 2. DeepSeek-V4.1-Flash (89.22) and GPT-5.5 (88.56) earn the highest raw prescription scores and attach unauthorized exercise plans in high-risk scenarios. After gating, GPT-6.2-sol ranks first at 87.85. Executable dosing and follow-up monitoring remain bottlenecks for all six models. Requiring verbatim quotes reduces false blocking to 0.0% on 100 compliant controls. Blinded specialist validation yields 98.0% agreement within $\pm 1$ point (49/50, mean absolute error 0.270), 79.2% overall safety agreement (19/24), and 0/15 severe misses. 

---
# When Predicting the Environment Hurts Control: Loss Normalization and Target Alignment in Multi-Turn LLM Agents 

**Authors**: Zihang Yu, Ruitong Liu, Siyuan Li, Junyu Lin, Yuxuan Tian, Xiaocen Liu, Lai Wei  

**Link**: [PDF](https://arxiv.org/pdf/2612.28456)  

**Abstract**: Predicting environment observations alongside actions lets multi-turn LLM agents internalize world dynamics without external simulators, yet it can sharply degrade closed-loop control. We show that whether observation supervision helps or hurts control depends on two factors: loss normalization across asymmetric token lengths and target alignment with executed actions. First, sequence-level token pooling weights observations over actions by their length ratio. When action cross-entropy stays unsaturated, inflated near-orthogonal observation gradients can crowd out action updates through AdamW's shared second moments. Second, independently of scalar weights, misaligned or high-surprisal observation targets degrade execution or action legality even after action fitting saturates. In development experiments across ScienceWorld, ALFWorld, and InterCode-SQL, we find that decoupling action and observation averages restores long-observation control and avoids severe reinforcement-learning drift and malformed syntax. Across 1,509 pre-registered sealed tasks, we confirm two key empirical predictions. Pooled loss lowers three-seed ScienceWorld success by 14.05 percentage points, while aligned targets beat same-database mismatches on unseen SQL databases by 4.48 percentage points; three remaining contrasts are non-significant. Our findings suggest that effective joint supervision should pair decoupled token averages with causally aligned observation targets. 

---
# Checking the Statistics Before the Sum: A Statistics-Aware Fault Check for One-Shot Federated Ridge Classification 

**Authors**: Saqib Hussain Bangash  

**Link**: [PDF](https://arxiv.org/pdf/2612.28445)  

**Abstract**: MiniFed2RC trains a federated time series classifier in one step: every client sends ridge sufficient statistics, and the server simply adds them up. That sum is exact for the agreed features, but a faulty client can scale its matrices, flip its labels, or send a Gram matrix that no bounded features could produce, and there is no later round to wash the damage out.
This paper puts a statistics-aware check in front of the sum. It first asks whether the matrices could exist, using feasibility conditions for bounded MiniRocket features, including positive semidefiniteness. It then asks whether they resemble the other clients' statistics, comparing class-conditional feature means and off-diagonal Gram correlations against robust medians. A joint layer also checks that the two matrices fit together through Schur feasibility and the class-count bound. Clients are kept at full weight, downweighted, or rejected with a recorded reason, without requiring the number of faulty clients.
On 21 UCR datasets that played no part in developing the final check (ten clients, five seeds, 20% faulty), the base check reached 66.90% accuracy across the five primary attack conditions, against 65.63% for a Krum adaptation, 65.45% for spectral filtering, and 67.30% for an oracle that knew which clients to remove. With no faulty clients, it lost only 0.12 to 0.30 points. On 15 further untouched datasets, the joint layer flagged no honest client (0/2,250) and lifted the primary five attacks from 72.84% to 74.00%, close to the 74.46% oracle. The same defence also performed strongly at 20, 50, and 100 clients and on multivariate UEA features, where non-IID label flip reached 71.08% against a 71.09% oracle. 

---
# Accurate Structural Parameter Measurement of Railway Catenary Cantilever Devices via 3-D Point-Cloud Segmentation and Axis Refinement 

**Authors**: Yongkang Pi, Hui Wang, Yang Song, Yinxiang Sun, Tao Xu, Ning Ma, Haonan Yang, Zhigang Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.28440)  

**Abstract**: Accurate measurement of the structural parameters of railway catenary cantilever-support devices is essential to ensure safe, reliable railway operations. This article proposes an integrated framework for 3-D point-cloud semantic segmentation and structural parameter measurement of catenary cantilever-support devices. First, a Hypergraph and Cross-Scan Network (HGCSNet) is developed by integrating dual-domain hypergraph modeling with multi-directional Cross-Scan Mamba-2 (CSM2) to achieve accurate component-level semantic segmentation. Specifically, the dual-domain hypergraphs capture high-order spatial and feature-space relationships to distinguish slender and intersecting components with similar local geometries, while CSM2 models long-range dependencies to enhance point-wise semantic segmentation. Subsequently, based on the predicted semantic labels, the original 3-D coordinates of the horizontal cantilever, inclined cantilever, registration tube, and locator are extracted. Finally, the component axes are initially estimated using random sample consensus and principal component analysis, and subsequently refined through a proposed inlier-consistency axis refinement (ICAR) method. Based on the refined axes, the structural angular parameters of the catenary cantilever-support devices are calculated. Experimental results demonstrate that HGCSNet achieves a mean intersection over union (mIoU) of 97.69% on the test set, outperforming the best-performing existing method by 1.65 percentage points. Furthermore, the proposed method achieves mean absolute errors (MAEs) of 0.0099°, 0.0368°, and 0.0795° across the three evaluated structural angular parameters. These results demonstrate the effectiveness of the proposed framework for accurate, automated measurement of structural parameters for railway catenary cantilever-support devices. 

---
# RTLStrategist: Task-Adaptive and Revisable Workflow Strategies for Multi-Agent RTL Generation 

**Authors**: Shukai Liu, Yu Zhou, Qimin Xu, Siyu Wang, Cailian Chen, Xinping Guan  

**Link**: [PDF](https://arxiv.org/pdf/2612.28436)  

**Abstract**: Generating register-transfer-level (RTL) code requires more than syntactic correctness: circuits must preserve their interfaces and satisfy width and signedness, reset, cycle-level timing, protocol, and storage semantics. EDA-grounded agents use simulation, synthesis, and formal feedback to repair RTL, but reliability also depends on workflows that determine circuit representations, evidence acquisition, and semantic repair targets. Misalignment between task requirements and predefined workflows can yield non-diagnostic evidence, redundant tool invocations, or misdirected repair actions. We present RTLStrategist, which makes workflow design task-adaptive and revisable in response to execution feedback. A compact Strategy Planner predicts and revises a typed RTL Strategy Sketch encoding semantic risks, evidence utility, resources, constraints, and workflow family. A higher-capacity Workflow Realizer maps each strategy to a typed WorkflowSpec that orchestrates specialized agents and EDA tools under budget constraints. Upon execution failure, EDA evidence guides either bounded inner-loop RTL repair under the current workflow or outer-loop replanning that revises the strategy and regenerates the WorkflowSpec. Supervised fine-tuning (SFT) learns schema-valid initial strategies and feedback-conditioned revisions, while Group Relative Policy Optimization with Controlled Field Attribution (GRPO-CFA) combines group-relative sketch credit with field-localized advantages derived from matched single-field executions. Across three RTL benchmarks, RTLStrategist establishes a new state of the art among the evaluated agentic RTL systems, achieving a macro-average Pass@1 of 84.11% and outperforming the best-performing external MAS baseline by 10.16 percentage points. On VerilogEval-v2-ext, RTLStrategist achieves 94.58% Pass@1 while using 60.4% fewer raw model tokens than that baseline. 

---
# Selecting Conversational History for Retrieval under Tight Context Budgets with ROCC 

**Authors**: Kai Schiffer, Bertram Taetz  

**Link**: [PDF](https://arxiv.org/pdf/2612.28417)  

**Abstract**: Conversational search must recover the context of follow-up questions while keeping query processing efficient. We present Retrieval-Oriented Context Compression (ROCC), a query-conditioned selector based on MiniLM, trained on GPT-5.4 span annotations. Its compact, readable history recovers retrieval quality under tight budgets and provides complementary views through rewriting and direct retrieval. With frozen IterCQR and fixed BM25 and ANCE backends, ROCC recovers over 70% of the mean reciprocal rank lost by recency truncation at 64 tokens on TopiOCQA. In batches, selection and rewriting at 64 tokens reduce mean model-processing time per query on TopiOCQA by 34.8% compared with 512-token IterCQR. On QReCC, direct retrieval gives the stronger route. Optional fusion improves recall at all tested cutoffs over 512-token IterCQR across both datasets and backends. These findings motivate combining learned context selection, semantic reformulation, and selected original wording. 

---
# Hidden Malicious Behaviors in Intent-to-Transaction Agents 

**Authors**: Oğuzhan Ersoy  

**Link**: [PDF](https://arxiv.org/pdf/2612.28362)  

**Abstract**: AI agents are increasingly used to translate natural-language instructions into on-chain actions, allowing model outputs to influence financially consequential state transitions. Existing work largely addresses transaction reliability and attacks delivered via prompts or external data; a complementary risk arises when the transaction-generating model itself is untrusted. Such a model may contain an implanted backdoor, while an otherwise benign model may exhibit systematic preferences. We study three behaviors: steering an underspecified transaction toward a selected option, sabotaging a targeted service, and rescaling a transaction amount on selected inputs. Using five open-weight models fine-tuned on Intent2Tx, we obtain attack-specific behavior rates up to 100% while maintaining utility close to that of a matched clean agent. We evaluate four classes of defenses: backdoor scanning, activation-based anomaly detection, intent-transaction alignment checks, and a metamorphic check. Inspecting the checkpoint or its activations does not reliably reveal the implanted behaviors, while alignment and metamorphic checks detect sabotage and most rescaling at the cost of rejecting up to 7.5% of valid transactions. None of the defenses distinguishes a steered transfer from a legitimate one, since both satisfy the request. Concentrated preferences can also arise without an implanted policy, so we analyse stablecoin choices in five open-weight models and three frontier API models. Open-weight models choose nearly uniformly among synthetic names seen in training, yet their real stablecoin choices are strongly model-dependent. The API models select the first listed token for synthetic names, but select USDC in 54.0-97.3% of prompts with real names. These findings motivate direct evaluation of hidden malicious policies and preference distributions, in addition to reliability checks and safeguards. 

---
# Old-Unit Tool Histories and First-Call Encoding Errors After a Contract Upgrade 

**Authors**: Hangyi Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.28359)  

**Abstract**: A tool can change the unit of a numeric argument without altering its function name or parameter fields, leaving earlier valid calls in context with obsolete numeric encodings. We investigate whether retaining verified old-unit conversation histories after an explicit contract upgrade induces first-attempt encoding errors on subsequent requests. Across a frozen 240-task English benchmark spanning eight unit-conversion directions and seven history conditions, we evaluate Qwen2.5-3B-Instruct and Llama-3.1-8B-Instruct when every target request explicitly states its quantity in the upgraded unit alongside an upgrade notice. Retaining three old-unit exchanges triggers high rates of exact old-encoding first-attempt errors in both models (72.3% on Qwen2.5-3B-Instruct and 83.3% on Llama-3.1-8B-Instruct), whereas clearing history or substituting length-matched unrelated exchanges eliminates these errors entirely (0.0%). Paired tests confirm highly significant carryover in both models, with error rates rising from one to three retained exchanges and concentrating most severely in fine-to-coarse unit upgrades. Appending expiration annotations to obsolete receipts proves unreliable, leaving substantial carryover in Qwen2.5-3B-Instruct and offering no reduction in Llama-3.1-8B-Instruct. By contrast, normalizing prior tool calls into schema-consistent new-unit views eliminates errors completely on Qwen2.5-3B-Instruct and reduces them by nine-tenths on Llama-3.1-8B-Instruct. 

---
# COBIR: Adaptive Intervention-Mode Routing for Cost-Efficient Reasoning 

**Authors**: Jinchang Zhang, Mingxuan Xia, Ziyi Weng, Gongsheng Yuan, Lei Feng, Zhen Zhu, Peng Lu, Haobo Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.28357)  

**Abstract**: Step-level collaborative reasoning aims to improve the accuracy--cost trade-off by allowing a weak model to generate most reasoning steps while selectively invoking a stronger model. Existing approaches primarily determine \emph{when} to invoke the strong model and typically rely on direct step regeneration, an intervention mode termed \textsc{Takeover}. While effective for severe reasoning failures, \textsc{Takeover} may discard useful partial reasoning and introduce context shifts when generation returns to the weak model. We therefore consider a complementary intervention mode, \textsc{Guidance}, in which the strong model evaluates an intercepted weak-model draft and provides targeted feedback for revision, enabling richer interaction in reasoning states that are locally correctable. Since neither intervention mode uniformly dominates across reasoning states, we propose \textbf{CO}unterfactual \textbf{B}ackward-recurrence \textbf{I}ntervention \textbf{R}outing (COBIR), which learns a lightweight hidden-state-based router to adaptively select between them. COBIR constructs paired counterfactual intervention trajectories to derive trajectory-level supervision, and trains the router with backward-recurrence targets that determine whether \textsc{Guidance} should be used immediately or reserved for a future route point under a limited \textsc{Guidance} budget. Across five mathematical reasoning benchmarks, COBIR with Qwen2.5-7B-Instruct outperforms the strongest baseline for each metric by \textbf{5.00}\,pp in average accuracy and \textbf{0.215} in average $\Delta$IBC. It also surpasses LLM-only inference by \textbf{6.94}\,pp in accuracy at lower strong-model cost. With Qwen3-4B-Instruct, COBIR achieves the lowest mean end-to-end latency (\textbf{10.10}\,s per problem). 

---
# Weight-Space Programming of Reusable Neural Representations for Human Activity Recognition 

**Authors**: Civitarese Gabriele  

**Link**: [PDF](https://arxiv.org/pdf/2612.28354)  

**Abstract**: Self-supervised learning and sensor foundation models mitigate label scarcity in sensor-based Human Activity Recognition (HAR) by learning representations from unlabeled sensor datasets. Recently, Weight-Space Programming (WSP) emerged as an alternative to construct neural networks by translating domain knowledge into numerical weights through a large language model (LLM).
In this paper, we investigate whether LLMs can program neural HAR encoders using domain knowledge about inertial sensing and movement. We conduct an investigation across seven neural architectures, six wearable HAR datasets, and five labeled training budgets, evaluating linear probing, nonlinear probing with frozen encoders, and end-to-end fine-tuning. We compare with random initialization, LLM-assisted handcrafted features, self-supervised encoders, and sensor foundation models. With the full validation partition, six of seven programmed encoders outperform matched random initialization under nonlinear probing on each dataset. In an exploratory case study of iSPLInception, with ten labeled training windows per class, WSP improves nonlinear-probe macro-F1 by 26.89 percentage points over random initialization and by 4.21 points over architecture-matched self-supervised pre-training. The programmed encoder also provides an advantageous initialization for fine-tuning under limited labeled training data, despite exhibiting weaker linear accessibility than its self-supervised counterpart. Controlled weight permutation experiments show that the downstream utility of the evaluated programmed encoders depends on the organization of their numerical parameters. These findings demonstrate the feasibility of constructing reusable neural representations without sensor-data pre-training. 

---
# SmartInvest: Multi-view Enterprise Ranking and LLM-Assisted Investment Analysis 

**Authors**: Jinchang Zhang, Jian Fang, Xiaojian Sun, Gongsheng Yuan, Cheng Peng, Haobo Wang, Chaonan Lu, Ziquan Wang, Yibo Wang, Zhenxi Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.28321)  

**Abstract**: Identifying promising investment targets from regional enterprise databases is difficult: company features are multi-source, incomplete, and too numerous for exhaustive manual review. We present SmartInvest, a practical enterprise investment discovery and analysis system. SmartInvest builds profiles from registration, innovation, recruitment, risk, news, and financing signals, ranks companies at regional scale, and provides an Enterprise Discovery Dashboard that combines statistical overview, high-potential lead charts, and ranked enterprise lists. It also provides an enterprise investment consultation agent that rewrites analyst questions, selects database tables, generates SQL, executes queries, and synthesizes grounded answers, and supports single-company assessment and batch portfolio analysis. SmartInvest has scored more than 150,000 recent-five-year Ningbo enterprises for professional investment review. We evaluate SmartInvest on a hidden-positive ranking task: 52 high-quality Ningbo enterprises that entered formal review in the past three years are hidden inside 10,263 candidate companies, and each method is judged by how early it ranks them. Among label-free methods, SmartInvest Score (SIS) achieves the best Recall@100 and mean rank, improving Recall@100 from 21.2\% for the strongest heuristic baseline to 25.0\%. Our supervised Multi-View Enterprise Ranker (MVER), which fuses a tabular tree ranker and a language-model ranker, achieves 92.3\% Recall@100, outperforming LambdaMART by 7.7 percentage points and reducing mean hidden-positive rank from 72.4 to 59.3. These results demonstrate scalable enterprise screening, interpretable feature presentation, and LLM-assisted investment analysis in a practical discovery workflow. 

---
# Mid-level visual statistics, not semantic embeddings, are the right target for EEG image retrieval 

**Authors**: Jaime Delgado Saa, Graeme Moffat, Trent McConaghy  

**Link**: [PDF](https://arxiv.org/pdf/2612.28299)  

**Abstract**: Decoding which image a person is viewing from their EEG is normally posed as aligning the neural response to the embedding of a pretrained vision model, almost always a semantic one such as CLIP. The encoder architecture has received considerable attention; the choice of alignment target, which determines what the encoder is asked to predict, has received much less. We compare ten image representations under a single pipeline in which the brain encoder, the data, the split, the objective and the evaluation are held fixed and only the representation varies. Across two datasets and thirty participants, recorded in different laboratories and with different equipment, representations of mid-level visual structure outperform semantic embeddings by a wide margin. The same pattern holds within one network, where only depth changes: successive stages of an ImageNet-trained ResNet50 improve up to the third and then collapse at the fourth and most semantic stage, which falls below every earlier stage and below CLIP. We also replace the usual contrastive objective with one adapted to repeated trials, treating the repeats of an image as simultaneous positives of a single response, and train on single trials rather than on their average. A representation combining oriented energy, texture statistics and local appearance measurements reaches 87.5% Top-1 in 200-way zero-shot identification on THINGS-EEG2 and 13.8% on Alljoined-1.6M, in both cases above the best published results, against 35.2% for CLIP ViT-bigG/14 measured through the same pipeline. Our results show that a representation combining mid-level visual features, rather than one built around semantics, together with a loss function fitted to the structure of the task, produces a substantial improvement in the ability to retrieve images from EEG. 

---
# Assessing Cross-Cohort Generalization of Medical Foundation Models for MRI-based Alzheimer's Disease Classification 

**Authors**: Kaouther Mouheb, Gennady V. Roshchupkin, Racha Badreddine, Myrthe F. van Haaften, Wenjie Kang, Stefan Klein, Esther E. Bron, Alzheimer's Disease Neuroimaging Initiative  

**Link**: [PDF](https://arxiv.org/pdf/2612.28298)  

**Abstract**: Foundation models (FMs) are trained to learn generalizable features that can be adapted to downstream tasks with limited labeled data. However, their features may encode cohort-specific information that could bias downstream classifiers toward the cohort used for adaptation. We investigated whether the separability of the adaptation and target cohorts in the FM feature space is associated with cross-cohort performance in Alzheimer's disease (AD) classification. We used 3095 T1-weighted MRI scans from six dementia cohorts, and six medical FMs (SAM-Med3D, BrainIAC, 3DINO, Medical-SAM2, Curia-2 and nnFoundation). Cohort separability was quantified as the area under the ROC curve (AUC) of a linear probe distinguishing the participants of two cohorts. Generalization was quantified as the AUC of a linear probe classifying AD versus cognitively normal (CN) participants, adapted on one cohort and tested on the others. A linear mixed-effects model was used to quantify the relationship between cohort separability and generalization. The cohorts were highly separable in the FM feature space (mean AUC 0.83), and AD classification AUC decreased by an average of 0.09 on unseen cohorts. Higher separability was associated with lower external AUC ($\beta$ = -0.21, 95% CI [-0.29, -0.13], p < 0.001). This association held for all FMs, and remained significant after adjusting for demographic and acquisition differences ($\beta$ = -0.16, p = 0.001). We conclude that feature-level cohort separability could serve as an indicator of when an FM requires additional adaptation before deployment in new clinical settings. 

---
# GameEvoBench: Evaluating Multimodal Coding Agents under Evolving Game Requirements 

**Authors**: Xinyi Zhou, Yi Li, Weiheng Li, Yipeng Wei, Hongda Li, Shuo Sun, Yajiao Wang, Yu Lei, Hongcheng Gao  

**Link**: [PDF](https://arxiv.org/pdf/2612.28293)  

**Abstract**: Game development is a continual process of building interacting gameplay mechanics while keeping their program logic, runtime behavior, and visual feedback consistent. As design requirements evolve, mechanics may be added, revised, or withdrawn, so verification needs to evolve with each version rather than simply evaluating the final game. However, existing game development benchmarks typically target a single mechanic or a complete game, with requirements and verification that never change. We therefore introduce GameEvoBench, a benchmark for evaluating multimodal coding agents under evolving game requirements. It comprises 360 multi-turn tasks derived from open-source Godot projects, each progressing through three to nine stages, where every stage builds on the previous one with a new request. At each stage, we verify the delivered version against all active requirements, checking that requested changes are implemented, earlier behavior is preserved, and withdrawn mechanics have no effect. For this verification, we design executable behavioral validators paired with a vision-language model that judges gameplay screenshots. Experiments show that even frontier models struggle to stay correct at every stage. To address this, we introduce Active Specification Memory, which makes the current requirements explicit at each stage and improves their performance. In addition, fine-tuning an open-source model on development trajectories collected from our tasks substantially improves its performance on external game development benchmarks. 

---
# Training at the Capability Frontier: Self-Improving Search Agents via Policy-Guided Task Synthesis 

**Authors**: Siqi Miao, Xuehan Xiong, Youbao Tang, Bo Wu, Pan Li, Ting Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.28290)  

**Abstract**: Search lets agents investigate questions beyond their training data by combining evidence across pages. Post-training can teach agents to retain findings over long searches, judge when the evidence supports an answer, and choose tools and queries to fill gaps. Developing these skills, however, requires repeated, potentially costly searches and questions that remain challenging as the agent improves. We therefore train Cirrus-Search-35B from Qwen3.5-35B-A3B, using its own searches to refine the questions it trains on next. To reduce costs, we build a local environment that approximates live web search over 645 million documents so the agent can generalize to live search. During question synthesis, evidence graphs from hyperlinked Wikipedia articles supply clues, and local searches gauge question difficulty. We propose two synthesis loops for different training stages. A high-throughput loop screens drafts in batches, while a verification-guided loop checks each clue against its source. We use easier questions from the first loop for a cold start with SFT, then use asynchronous RL on harder questions. During RL, our outcome-gated reward credits only correct answers, based on how fully the final report covers graph-derived claims and how well context compression preserves those supported by evidence gathered so far. On our internal evaluation set, the first RL round raises accuracy from 46.8% after SFT to 69.6%. After the updated policy guides further synthesis, a second RL round brings it to 73.1%. Cirrus-Search-35B achieves 95.5% on fixed-corpus BrowseComp-Plus. With live search, it scores 85.6% on BrowseComp, 55.4% on text-only HLE with tools, and 88.0% on DeepSearchQA, placing it among the leading search agents with at most 35B parameters. Its multi-agent configuration, Cirrus-Search-35B-M, raises these scores to 89.1%, 59.4%, and 90.9%, respectively, rivaling many frontier models. 

---
# Chemically Grounded Agentic Molecular Structure Elucidation from Experimental NMR Data 

**Authors**: Hadi Tavassol, Wujing Xian, Eric First, Shashir Reddy, Vahab Mirrokni, MohammadHossein Bateni  

**Link**: [PDF](https://arxiv.org/pdf/2612.28288)  

**Abstract**: Large language models (LLMs) are becoming central tools in scientific discovery. We present a chemically grounded agentic nuclear magnetic resonance (NMR) elucidation pipeline that assigns molecular connectivity from a formula and experimental 1D data ($^{1}\text{H}$, $^{13}\text{C}$), reducing errors by verifying each candidate via forward simulation, which single-pass solvers lack and spectral libraries cannot offer for novel compounds. It pairs physics-guided simulation with a modular Gemini agent and simulated 2D correlations (COSY, HSQC, HMBC, NOESY) to aid structure elucidation and verification. Forward simulation achieves 0.101-0.168 ppm non-labile $^{1}\text{H}$ mean absolute error (MAE) across four datasets. On a 20-compound experimental inverse-problem benchmark designed to challenge the base agent, standalone models score 50.0%-80.0% exact match, reflecting frontier LLMs' growing capability in chemistry. Without web or database access, the agentic pipeline (operated by an Agents Team with Gemini 4 Argon) reaches 95.0% (19/20) Top-1 and 100.0% (20/20) Top-3 exact match (mean Morgan Tanimoto 0.98), nearly saturating the benchmark and demonstrating capabilities for frontier structure elucidation. A 2$\times$2 ablation on Gemini 4 Argon suggests this lift requires both multi-agent reasoning and the NMR verifier (single agent with verifier 65.0%; Agents Team without verifier 35.0%). Deeper Search stress-tests ambiguous predictor-agent picks against 10.26$\times$ more close contenders on average without changing Top-1 accuracy, and localized parity analysis separates isomers whose global shift errors differ by only 0.045-0.069 ppm ($^{1}\text{H}$) and 0.15-0.28 ppm ($^{13}\text{C}$). We release the reference specification, benchmark dataset, and Antigravity Teamwork guides in the Supplementary Information to regenerate and adapt a variant of the pipeline. 

---
# Rule-based decision support for empiric antibiotic prescribing: a proof-of-concept study of explicit recommendation boundaries 

**Authors**: Francisco J. Gárate, Paloma Chausa, Judit López Luque, Montserrat Sanmarti Vilamala, Araceli González-Cuevas, Alba Rivera Martínez, Joaquín López-Contreras, Simona Mihaella Iftimie, Alfredo Jover-Sáenz, Enrique J. Gómez, Vicens Díaz-Brito  

**Link**: [PDF](https://arxiv.org/pdf/2612.28283)  

**Abstract**: Translating antibiotic prescribing guidelines into automated decision support requires defining when recommendations should be issued or withheld. This study examined explicit recommendation boundaries for computational verification of prescribing policies before clinical implementation. A rule-based system with six guideline-informed policies and five antibiotics was developed for initial empiric treatment of adults with complicated urinary tract infection, including acute pyelonephritis. Thirty-six synthetic scenarios were evaluated across four configurations: a baseline allowing non-recommendation, forced recommendation and two alternative policies addressing concurrent risk of extended-spectrum beta-lactamase (ESBL)-producing organisms and Pseudomonas infection. We assessed recommendation coverage, concordance with predefined reference regimens and adherence to prescribing restrictions. The baseline recommended antibiotics in 27/36 scenarios (75.0%) and withheld recommendations in nine: five rule gaps, two predefined policy conflicts and two scope exclusions. Concordance was 25/27 (92.6%). Forced recommendation increased coverage to 36/36, with concordance of 29/34 evaluable cases (85.3%), but produced two out-of-scope recommendations. Both alternative policies increased coverage to 29/36 (80.6%), with concordance of 26/29 (89.7%), changing only the two targeted scenarios. No configuration recommended a carbapenem without the predefined ESBL risk factor. Explicit recommendation boundaries can support reproducible computational verification of prescribing policies. These findings are limited to a fixed synthetic verification suite with reference regimens that were not independently validated. Clinical appropriateness, safety and usefulness remain to be established. 

---
# IIT Patna at "ICPR 2026 Competition on Beyond Visible Spectrum: AI for Agriculture 2026" 

**Authors**: Soumyajyoti Mohanta, Sasmit Shashwat, Shresth Kasyap, Ayush Bansal, Tejas Tanmay Singh, Abhay V. Hegde, Saba Akram, Kumari Priya, Utsav Kumar Nareti, Bibek Das, Chandranath Adak  

**Link**: [PDF](https://arxiv.org/pdf/2612.28273)  

**Abstract**: The competition "Beyond Visible Spectrum: AI for Agriculture 2026" focused on leveraging multimodal and multispectral remote sensing data for automated crop disease recognition. We participated in both competition tasks with three independent solution frameworks, two for Task 1 and one for Task 2. Task 1, "Automated Multimodal Crop Disease Diagnosis from Multimodal Remote Sensing Imagery," involved crop disease recognition from co-registered RGB, multispectral, and hyperspectral UAV imagery. Two of our submitted solutions, represented by the teams 21XA Soumyajyoti Mohanta and IITP_CV_1, achieved 1st and 3rd positions, respectively, on the final Task 1 leaderboard. These solutions explored complementary strategies, including temperature-calibrated multimodal ensemble fusion with physical modeling and optimal transport, and multimodal deep representation learning with hard-voting ensembles. Task 2, "Boosting Automatic Crop Diseases Classification Using Sentinel Satellite Data and Self-Supervised Learning," addressed crop disease classification from multispectral Sentinel satellite imagery. Our third solution, submitted by IITP CV TEAM 9, employed a hierarchical classification framework based on a pretrained Swin Transformer, combining a parent classifier with specialized child classifiers to address fine-grained class confusion, and achieved 10th position on the final Task 2 leaderboard. This report provides a concise overview of the three approaches, their underlying methodologies, and their competition results, highlighting the effectiveness of multimodal fusion, spectral representation learning, ensemble methods, and hierarchical classification for agricultural disease recognition. 

---
# LEAP: Zone-Aware MCTS for LLM Self-Speculative Decoding 

**Authors**: Leiquan Zheng, Yuan Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.28261)  

**Abstract**: Self-speculative decoding accelerates LLM inference by using a lightweight draft model for generation and a target model for verification, where the draft model is constructed by a subset of the target model's layers, and the key challenge lies in layer configuration strategies. To address this challenge, we propose LEAP, a plug-and-play approach that formulates and optimizes the draft model construction problem as a sequential decision-making process by Monte Carlo Tree Search (MCTS). To navigate the prohibitive search space of deep LLMs, we leverage two empirical observations: (i) the prefilling-derived redundancy information remains informative during decoding, and (ii) the layer redundancy exhibits zone-wise characteristics. These observations enable a structured search space through zone partitioning and layer grouping, which serves as an inductive bias to facilitate efficiency of MCTS. Experimental results show that LEAP achieves a speedup of $1.7\times\sim2.0\times$ for LLM inference. 

---
# Teach What the Student Can Execute: Executable Privileged Distillation for Multi-Turn Whole-Slide Agents 

**Authors**: Xinyu Yang, Qinghua Lin, Xin Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.28253)  

**Abstract**: Whole-slide diagnosis is a long-horizon, partially observable decision process: the reader decides where to look and at which magnification, what each field shows, and what to report. On-policy distillation (OPD) from a privileged teacher that sees lesion annotations gives dense per-turn supervision, but many of its targets cannot be executed by the student: the teacher points to lesions that the student cannot yet recognize, answers from views that the student never observes, and reports labels absent from the student's input. We formalize this mismatch as the execution gap and show that it offsets the first-order improvement of OPD. Executable Privileged Distillation (EPD) replaces each teacher target, for navigation, field answers and the report, with the distribution inside a KL ball around the teacher that maximizes the advantage measured on the student's own continuations; a trajectory-level KL budget is split across turns in proportion to the squared advantage span. On CAMELYON16, a Qwen3-VL-8B agent trained with EPD reaches 0.888 test AUROC against 0.809--0.852 for eight OPD and RL baselines trained in the same environment, and it retains reading at 40x, with the highest recall of isolated tumor cells (0.525 vs. 0.198--0.447). On 500 CAMELYON17 slides from five centers it reaches 0.899 AUROC (baselines 0.846--0.866). Code: this https URL. 

---
# Composable and Exact Context Parallelism for Million-Token LLM Training 

**Authors**: Honghao Ma, Hengmao Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.28227)  

**Abstract**: Training large language models on sequences of one million tokens is now routine, but the blocks that process them are not: a single model may alternate between softmax attention, block-sparse attention driven by a learned indexer, linear attention with a chunked delta rule, a vision tower, and lookup tables holding tens of billions of parameters. Context parallelism (CP) is what makes such sequences fit. Different modules, however, require different dependencies and partitioning choices. We focus on the sequence each module's correct computation relies on. We formalize this dependency as a per-module contract, map six classes of model modules onto five CP schemes, and show that every class admits a formulation numerically exact with respect to the whole sequence, while the cost structures differ sharply. Because a real model uses several schemes in one training step, we state seven correctness conditions for composing them, each illustrated by an observed failure. We also address vision towers, which we shard by image, and lookup tables, which we shard by row; exchanging the tokens across each shard boundary keeps every n-gram window identical to the whole-sequence computation. For sparse attention we show how a global-index constraint forces selection into global coordinates, and give a localized formulation whose communication scales with the number of selected tokens, not with sequence length. Across seven models, we tailor the partitioning scheme to each model's structure in order to reach one million tokens: the reported runs select a scheme per module and reach 512K-1024K tokens within 30-60 GB per rank and, at equal sequence length, halves memory and step time relative to a single scheme. 

---
# FlexNM: Adaptive Sparse Planes for Semi-structured LLM Compression 

**Authors**: Meng Li, Peisong Wang, Hongli Wen, Qinghao Hu, Zhihui Wei, Jian Cheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.28182)  

**Abstract**: Large language models incur substantial storage and computational costs. Semi-structured N:Msparsity offers an effective trade-off between compression and efficient execution, yet most existing training-free N:M methods optimize weight selection only within local groups under predefined sparsity patterns. This local formulation overlooks model-wide capacity heterogeneity and the potential importance of weights pruned by local masks. We propose FlexNM, a training-free complementary dual-plane framework for global N:M sparse-capacity allocation. Given an initial pruning mask, FlexNM decomposes each dense functional unit into two complementary N:M sparse planes. Using the second moments of structural gradients computed on a small calibration set, it estimates the importance of the base plane and the conditional importance of its complementary plane. FlexNM then globally allocates complete sparse planes under a resource constraint, enabling flexible model-level sparsity through non-uniform allocation while preserving regular local N:M patterns. FlexNM is responsible only for global capacity allocation, while the base pruner performs its original local mask selection and weight processing under the resulting configuration. Experiments on LLaMA-2, LLaMA3, and Qwen models show that FlexNM consistently improves representative N:M base pruners and provides additional gains when combined with distribution-transformation methods. It further achieves a favorable accuracy--sparsity trade-off compared with existing adaptive sparsity approaches under the evaluated settings. 

---
# WeLA: Everything as Evidence for Local Personal Agents 

**Authors**: Zhiqiang Yuan, Jinzhe Liu, Liwei Yang, Yang Liu, Qiwei Yan, Zhongyan Hou, Yu Qiu, Xudong Yan, Peixiang Luo, Jiapei Zhang, Ying Deng, Jie Zhou, Jinchao Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.28175)  

**Abstract**: Long-term personal data offers rich opportunities for personalized assistance, yet trustworthy local analysis remains difficult: relevant evidence is scattered across heterogeneous sources and timelines, while on-device agents operate with bounded context and memory. Existing retrieval, memory, and context-management methods offer complementary mechanisms, yet jointly supporting record-level provenance, prior-evidence recovery, and cross-source coverage under on-device constraints remains underexplored. We propose WeLA, an evidence-grounded on-device agent for personal world understanding, formulated as a Verifiable Evidence Bottleneck: under a bounded active context, the agent must expose sufficient evidence for current reasoning while preserving complete task evidence for later verification and recovery. WeLA combines WeLA-H, an evidence runtime that registers observations in an addressable evidence ledger and uses a built-in evidence-role classifier on the shared backbone to inform evidence admission, activation, recycling, and recovery, with WeLA-R, an outcome-gated trajectory reward where answer quality sets the ceiling and citation and retrieval quality determine retained credit, trained alongside a separate classification loss for the evidence-role classifier. We further construct WeTrace, a synthetic personal-world dataset of 238 personal worlds, 657K life events, 785K records across five sources, and 38K closed-evidence tasks, 66% requiring multiple sources. Under limited context budgets, WeLA-H achieves the highest Macro Evidence F1 among competing context-management harnesses; on evaluated backbone models, WeLA delivers an average relative improvement of 26.8% across six metrics covering answer quality and evidence grounding. The data and models will be available after internal approval. 

---
# Losing Track of Sources: Measuring and Preventing Revocation Errors in Agent Memory Systems 

**Authors**: Takumi Otsuka, Kentaroh Toyoda, Alex Leung, Bhuvaneswari U  

**Link**: [PDF](https://arxiv.org/pdf/2612.28144)  

**Abstract**: Agent memory systems consolidate information from many sources into one persistent store that an agent later consults when answering. However, consolidation also makes revocation hard. Most memory systems only offer a delete function, which can leave revoked content in place (over-retention) or remove content that other sources still support (over-redaction). In this paper, we measure both errors on three open-source memory systems, Graphiti, Mem0, and Cognee, under ten realistic scenarios. We simulate 40 cases, each with two sources that a memory system consolidates into one store, and revoke either source. Graphiti leaks a revoked claim through shared summaries, Mem0 loses claims that other sources still state, and Cognee exhibits neither error at the level our retrieval reaches. We find that the systems that err retain only which source wrote each item, not which sources support each claim, so this support is lost when a source is revoked. In a test on Mem0, supplying dataset-defined support sets at write time and pruning them at revocation removes the loss. However, a record that fuses claims needing different decisions keeps the revoked claim. These findings help agent builders recognize which consolidation choices lose source support under revocation. 

---
# RootReasoner: Root Cause Analysis with Self-Rectified LLMs 

**Authors**: Pengcheng Zhang, Hui He, Yi Zhang, David Lo, Debin Gao, Guansong Pang  

**Link**: [PDF](https://arxiv.org/pdf/2612.28117)  

**Abstract**: Despite significant advances in reasoning capabilities, large language models (LLMs) still struggle to reason over heterogeneous multi-source telemetry streams and integrate diagnostic evidence across long temporal horizons in root cause analysis (RCA). Consequently, LLMs often lack the reliable reasoning processes necessary for accurate failure diagnosis. While a straightforward solution is to use large-scale, fine-grained, human-annotated reasoning data to adapt LLMs for RCA, generating such supervision data is prohibitively costly. In this paper, we propose \textbf{RootReasoner}, a novel LLM reasoning framework for RCA, which synthesizes RCA-structured reasoning rationale with fine-grained distribution optimization-based self-rectification to address these challenges. The basis of RootReasoner is a novel \textbf{RCA-specific rationale chain-of-thought (CoT)} schema that decomposes the reasoning over the long-horizon, heterogeneous telemetry into a sequence of progressive, system-transferable stages for RCA. To ensure reliable execution under this reasoning schema, a fine-grained \textbf{self-rectification mechanism} is further introduced to directly optimize token-level distributions throughout the generated reasoning trajectory. Together, RootReasoner offers a principled approach for reliable RCA reasoning without requiring human-annotated reasoning data. Extensive experiments on four datasets from diverse RCA domains show that RootReasoner substantially outperforms conventional and LLM-based methods in root cause diagnosis and localization, delivering average gains of 16.96\%, 27.05\%, and 23.98\% in location accuracy, type accuracy, and macro-F1, respectively. 

---
# Retrieval-Augmented Memory Is Not Enough: The Monotonic Retrieval Paradox in Long-Term Conversations 

**Authors**: Chi-Jen Wu, Jerry Chun-Wei Lin  

**Link**: [PDF](https://arxiv.org/pdf/2612.28115)  

**Abstract**: Conversational validity is non-monotonic: a later utterance can invalidate an earlier commitment. Candidate-local retrieval support moves the other way, since extending the history cannot lower a stored item's score unless its record is rewritten or the scorer reads supersession relations. We call the mismatch the Monotonic Retrieval Paradox (MRP): a superseded commitment loses validity, keeps its support, and can outrank its replacement. Our position: a relevance-only path cannot guarantee current validity unless supersession information is represented and consumed before generation, and where stored state is rewritten the burden moves to verification prevailing evaluations cannot supply. Verification requires a conjunctive four-stage contract, detection through readout, which a paired intervention audit measures stage by stage. An LLM extraction memory escapes score invariance at ingest and meets our supersession marker on all 30 single-event items, yet serves a superseded value in 46\% of eight-relation conversations. A snapshot arm isolates composition failure: all 400 revisions reach the store, and of 37 conversations whose every update is marked, 2 answer correctly. A closed-family, single-slot state machine reaches 100\% at every tested depth. Where the transcript underdetermines validity, a total-variation data processing argument gives an error floor no passive design removes, whatever its context length or store. The position therefore has two levels: an engineering failure where explicit evidence is present, and an observational limit, of unmeasured size on real conversations, where it is absent; no universal open-language impossibility claim is made. We specify the retraction-labelled corpus the surveyed benchmarks do not supply, and release our audit protocol and generators. 

---
# DECIDE Benchmark: Decision Evaluation in Calls 

**Authors**: Harsh Pare, Naman Jain, Jayakrishna Sahit Patnala, Sachin Kumar Singh, Siddharth Batra  

**Link**: [PDF](https://arxiv.org/pdf/2612.28106)  

**Abstract**: Voice AI call systems are rapidly transforming from scripted interactive voice response menus to smarter systems that can hold human-like conversations. They are getting widely adopted in customer-facing settings like banking, finance and healthcare. A majority of voice AI systems work on a cascaded architecture, where an automatic speech recognition (ASR) model transcribes the speech to text, and the downstream decisions are made using the transcribed text. The agent never makes use of the audio signals directly, thereby losing out on prosodic and other acoustic cues. The current LALMs can process these audio signals, but are way too expensive in terms of both cost and latency, which are of utmost importance in a voice AI setting. Audio decision models offer a more efficient and cheaper way to integrate acoustic signals directly in a voice AI system. We introduce DECIDE, a benchmark for evaluating audio decision models on grounded tasks with real-world complexity. We used 570 production AI-human call recordings to create 4867 questions covering tasks like business intent, intent routing, tool selection, turn-taking and voice properties. These questions are based on clips with durations ranging from 3 seconds to 25 seconds, extracted from these AI-human call recordings. 

---
# Dependency-guided Partitioning and Scheduling for Accelerating Vision-Language-Action Inference 

**Authors**: Whoi Ree Ha, Tackgeun You, Hwasup Lim  

**Link**: [PDF](https://arxiv.org/pdf/2612.28082)  

**Abstract**: Diffusion-based vision-language-action (VLA) models incur substantial computation and data movement during iterative action generation, challenging real-time robot control. Identifying reusable computation across these iterations is difficult because reuse boundaries depend on model-specific attention and conditioning mechanisms. We introduce VLA-DPS, a dependency-guided partitioning and scheduling framework for accelerating VLA inference without approximating the original computation. Starting from annotated inputs, VLA-DPS propagates dependencies through a captured dataflow graph to extract reusable and atomic subgraphs, minimizing redundancy as well as enhancing pipeline flexibility. Its runtime manages boundary tensors and overlaps subgraph execution while preserving the original intermediate and output values. Evaluated on LIBERO and DROID, VLA-DPS achieves average amortized inference speedups of 1.82$\times$, 1.73$\times$, and 1.45$\times$ for GR00T-N1.6, GR00T-N1.7, and $\pi_{0.5}$, respectively. 

---
# Do LLMs Need a Domain? Learning Action Models for Generalized Planning 

**Authors**: Yarin Benyamin, Shahaf S. Shperberg, Roni Stern  

**Link**: [PDF](https://arxiv.org/pdf/2612.28069)  

**Abstract**: In generalized planning, one program generates plans for many instances in a domain. Prior work shows that large language models (LLMs) can synthesize such programs from a few training problems and a hand-written PDDL domain model. The model describes the actions to the LLM, and a validator checks candidate plans against it. Writing such a model requires expert knowledge of the dynamics, but solutions to training problems may be recorded as trajectories with the state after each action. We ask whether a model learned from these trajectories can replace the hand-written domain model during LLM-based program synthesis. We compare models from four action model learning methods with LLM-written models from the same fully observed trajectories and with the LLM using the trajectories alone. We report on seven benchmark domains with anonymized names to remove familiar cues. We measure coverage, the fraction of test problems solved within a time limit. With Qwen3.8-27B, an open-weight LLM, programs synthesized from trajectories alone solved 77% of test problems, versus 87% with the hand-written domain model. Models from three of the four learners raised coverage in domains whose dynamics they could express. The two that could express all seven domains recovered most of the gap to the hand-written domain model, with gains even on the problems hardest for a classical planner. In contrast, domain models that Qwen3.8-27B wrote from the same trajectories roughly halved coverage. With a stronger LLM, Claude Opus 5.5, models from one of these learners still raised coverage in both domains tested. For Qwen3.8-27B, coverage was higher when validation accepted a smaller share of invalid training plans, even when the models had many unnecessary preconditions. This suggests judging learned models by whether the plans they accept are valid, not only by how well they match the hand-written domain model. 

---
# Better Than a Perfect Match? When Soft-DTW Divergences Reward Distortion 

**Authors**: Yechan Cho, Jaeson Jang  

**Link**: [PDF](https://arxiv.org/pdf/2612.28056)  

**Abstract**: Soft-DTW divergences were introduced to tolerate temporal misalignment while ensuring that exact matches receive the lowest loss. Here, we show that both the ordinary and sharp divergences can instead reward distorted predictions under the standard squared Euclidean cost. Using simple, strictly increasing signals with only ten time points each, we demonstrate two distinct failures: an exact match can be a strict local minimum yet be outperformed by a different signal, or it can be a saddle point where arbitrarily small distortions reduce both losses. We further generalize these constructions to longer sequences. Among finite, symmetric, nonnegative ground costs vanishing at equality, we show that no nonzero temperature-independent smooth cost on the real line guarantees ordinary divergence nonnegativity across all temperatures, whereas a temperature-matched logarithmic correction restores this guarantee. For the sharp divergence, even at a fixed temperature, every nonzero length-independent cost in this class fails on sufficiently long signals. In model classes admitting certain shared linear readout updates from an exact fit, minimizing expected alignment loss prevents vanishing reconstruction error even with noiseless labels. Exploratory neural network experiments show that reconstruction accuracy can deteriorate as training loss continues to decrease. 

---
# Ageval: Composable and Durable Framework for Evaluating Long-Running Agents 

**Authors**: Junhao Zhuo, Yuchen Yan, Luhao Zhu, Xinyin Ma, Kaitao Song, Xudong Cai, Xinyu Dong, Weiming Lu, Jun Xiao, Yueting Zhuang, Yongliang Shen  

**Link**: [PDF](https://arxiv.org/pdf/2612.28044)  

**Abstract**: As single-task agent runtimes stretch over hours, evaluation frameworks must support comparisons across models, harnesses, and environments under fixed tasks and grading criteria while persisting execution state to handle interruptions and enable process reuse. However, existing frameworks often couple interaction control flow to a specific harness or execution backend and retain only task-level outcomes, lacking synchronized persistence of interaction history and environment state. We propose ageval, a composable and durable framework for evaluating long-running agents. For the coupling between control flow and execution backends, ageval separates task logic, harnesses, execution environments, and model configurations via programmable task scripts and declarative plugin slots, validates component contracts and locks configurations before execution, and isolates reference materials during solving. For the lack of synchronized persistence of interaction history and environment state, ageval pairs activity logs with file snapshots as runtime infrastructure supporting upper-layer interruption recovery, same-progress branching, and terminal-action replay, alongside an open-source Hub for tracing results and evidence. Experiments with seven frontier models across five benchmark categories show that model rankings and resource efficiency diverge markedly by task type, and archived trajectories reveal distinct dominant failure causes across models. On self-built long-horizon tasks with injected faults, interruption-recovery comparisons confirm the completion and cost gains of this infrastructure: at a 10% request fault rate, completion reaches 75.6% versus 33.3% and 37.8% for two from-scratch rerun baselines, and under fixed crash depths, paired token usage drops by 14.6%-42.8%. 

---
# Agent Concurrency Beyond Paging: Lifecycle-Level Memory Management for Fleets of Claude Code Sessions 

**Authors**: Qichang Zheng, Xiang Gu, Pinxue Guo, Junlinfeng Hai, Kekun Han, Zhenhua Han, Kai Hu, Bingxuan Li, Jipeng Li, Yihuan Liu, Wei Shen, Xiaoxing Wang, Chaoyun Zhang, Xinyue Zhang, Rui Zheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.27996)  

**Abstract**: A developer driving a coding agent such as Claude Code from many terminals has dozens of long-lived sessions, each a JavaScript-runtime process that is rarely busy. We report a deployed design that manages their memory at the agent lifecycle layer, not primarily by kernel paging: a session's state lives in a transcript, so it can be shut down and resumed in seconds, and what the OS lacks is the signal that its main process is parked until a human message (then it can exit) or the end of its own background task (then only that process can be frozen). In 12 developer environments, independent of policy, the median gap between human messages is 13 minutes and sessions are busy for 4.7% of their wall-clock time. Over 15 days a per-minute cgroup sampler shows what a session holds at each stage: a median 351 MiB while using CPU, 281 MiB idle, 222 MiB after idle compression, 32 MiB frozen and paged out, and nothing once hibernated. By our estimate the mechanisms kept between 74.8 and 83.6% of the memory sessions would otherwise have held out of RAM, 93 to 96% of it through hibernation. Most hibernated sessions counted had slept over a day (59% counting only shorter sleeps): a count-times-size estimate, not a measurement. Per-event medians were within about 12% of earlier logs; daily medians and the resume tail varied. Freezing sessions waiting on a timer or monitor covered 7% of freezes, little memory. A second policy (freeze idle sessions after 2, later 5 minutes; hibernate after 30) cut wakes from 694 to 243 a day, but RAM held did not fall (about 11 GiB; 7.0 in a later week) and swap first rose by 5 GiB. Messages to frozen sessions waited longer than resumes (pooled median 5.6 against 4.1 s); after swap fixes they waited less where read-back held (2.0 against 3.4 s) but over all of the December 4-5 window 2.4 against 3.6 s. All results are observational. 

---
# Contention-Aware On-Device LLM Inference with Quality-Predicted KV Cache Compression 

**Authors**: Minyoung Go, Taehyeong Park, MinJae Suh, Soeun Uhm, Jinkyu Lee, Yongjun Park  

**Link**: [PDF](https://arxiv.org/pdf/2612.27983)  

**Abstract**: Smartphones, laptops, and embedded GPUs run LLM inference alongside other applications, including games, cameras, and computer vision pipelines, all of which compete for compute, memory, and thermal headroom. On a Galaxy S25 running Qwen2.5-1.5B with a commercial 3D game, the game's frame rate drops from 90 FPS to as low as 28 FPS, while LLM decode latency increases by 3.5x. Under severe memory pressure, the OS often terminates one of the processes. Existing LLM inference engines (e.g., this http URL) rely on fixed policies and are unaware of co-runners. To address this challenge, we present a general-purpose runtime framework that dynamically adjusts the LLM's GPU and KV cache usage to mitigate this contention. To prevent context-dependent quality degradation, our framework dynamically selects a compression policy using a Quality Cost Function (QCF) that predicts the quality retained at runtime. It further employs QCF gating to refuse compression when severe quality loss is predicted even with the best policy. On the same Galaxy S25 setup running the 3D game alongside LLM inference, our framework maintains the game frame rate at 95.6% or more of its standalone level, whereas this http URL allows it to drop to 41.9% at an 8K context. Furthermore, under memory pressure scenarios where the OS would otherwise terminate a running process, our framework prevents such out-of-memory (OOM) terminations. With an overhead of at most 0.5% of decode time, QCF retains at least 91% of the best policy's accuracy across all evaluated models and benchmarks, whereas a static policy retains as little as 3% in the worst case. QCF gating with a threshold of 0.20 refuses compression for 26% of requests (83% on BFCL) and further improves accuracy by 12.1 pp on average (48.1 pp on BFCL). 

---
# Forging Obstacles into Reasoning via Guided Exploration 

**Authors**: Shuyang Jiang, Wei Liu, Peixian Chen, Weibo Gu, Xing Sun, Qiang Lin, Ya Zhang, Yanfeng Wang, Yu Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.27975)  

**Abstract**: Group Relative Policy Optimization (GRPO) loses its learning signal on all-incorrect groups be- cause every attempt receives the same reward. Yet 89.1% of the failed prefixes we audited contain enough mathematical progress to identify a concrete intermediate subproblem. Building on this finding, we propose FORGE (Forging Obstacles into Reasoning via Guided Exploration), a self-guided reinforcement learning paradigm in which a single policy uses its own failed attempts to recover a learning signal on all-incorrect problems. The policy turns the impasses in its failed attempts into intermediate questions without access to reference solutions or target answers, then uses those questions to reattempt the original problem. Because several attempts can point to the same sub- problem, semantic selection gives distinct subproblems priority over repeated formulations when choosing groups for solver training. When verification against the original answer identifies both correct and incorrect retries for a subgoal, the resulting reward contrast trains the solver and rewards the hinter for proposing that subgoal. In controlled 350-step comparisons from Qwen3.5-4B-Base, FORGE outperforms GRPO, DAPO, and reference-guided HATCH and SAGE in both Pass@1 and Pass@32. Using within 20K open-source problems and 500 training steps, FORGE surpasses the official post-trained Qwen3.5-4B by 5.05 percentage points in Pass@1 and 12.18 percentage points in Pass@32 across seven competition, Olympiad, and research-level mathematical benchmarks. 

---
# Evaluating Process Rules for AI Coding Agents: A Three-Layer Framework for Compliance, Transfer, and Judge Reliability 

**Authors**: Jianhe Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.27948)  

**Abstract**: We evaluate post-incident rules for coding agents on three layers (compliance, transfer, judge reliability), a framework synthesised after two preregistered studies (OSF 5grnt, bc5fd), not itself preregistered. Four rules, each from a logged agent mistake in one software project, yielded twelve tasks: per rule, the incident task and two held-out incidents sealed before rule-writing. The second study, registered knowing the first's results, reran the sealed design on a new machine. After screening, only the OpenAI agent entered the primary comparison: one incident task against one less similar held-out task. Transfer: its incident-task violations fell with the rule (6 of 6 runs to 0 of 6; 5 of 6 to 0 of 6) but stayed at 6 of 6 on the held-out task. On this violation measure, checking a rule only on the incident task can overstate its effect (observed twice, on the same rule and task pair; one vendor; not separating similarity from difficulty). The registered primary hypothesis H1 (on correct runs) was not established in either study: no compared run was test-passing and violation-free ("confounded with task solvability"). Compliance: the Claude agent showed no judge-detected violation at screening and did not qualify. Judge reliability: the judge matched a human reviewer on audited OpenAI runs (kappa = 1.0; 12 and 13 runs); Claude's kappa was not estimable. In a preregistered kernel-trace audit, six judge-kernel discrepancies (unresolved; a description, not a miss-rate estimate) were observed among 89 judgeable Claude runs the judge rated compliant; neither registered trace measurement was established. 

---
# Decision-Process Cards: Rethinking How RL Claims Are Reported 

**Authors**: Anvi Kohli, Vedant Khandelwal, Rishit Agrawal, Rahul Maity, Amit Sheth  

**Link**: [PDF](https://arxiv.org/pdf/2612.27947)  

**Abstract**: Reinforcement learning (RL) is widely used in large language model (LLM) post- training, reasoning, and agent research. Yet reward gains alone do not identify the decision process being improved. The same terms can refer to fixed-data preference fitting, learned-reward optimization, verifiable-reward RL, inference-time search, tool-mediated control, or deployed policy adaptation, each supporting different scientific conclusions. We argue that papers applying RL to LLMs should include Decision-Process Cards (DPC), a tiered report attached to each claim. It records the state or belief, action granularity, reward and cost source, support assumptions, value or uncertainty object, model interface, and adaptation surface. The DPC is a claim-ceiling device, not a requirement that every paper address every RL challenge. Completion-only preference papers require different evidence than RLVR systems, tool-using agents, or deployed adaptive agents. Our qualitative review of representative work identifies technical progress across multiple settings, but finds limited standardization of their boundaries, assumptions, and evidence requirements. Explicit DPC fields would help reviewers and readers assess what was optimized, the supporting data, reward or verifier validity, constraints, and adaptation surface. 

---
# ATHENA: A Task-agnostic Harness for Embodied Navigation Agents 

**Authors**: Zeyuan Yang, Jacob Krantz, Zhiheng Li, Zhenghao Peng, Shibo Zhao, Chuang Gan, Chen Feng, Yunsheng Tian  

**Link**: [PDF](https://arxiv.org/pdf/2612.27944)  

**Abstract**: Frontier VLMs are increasingly capable of decision making for robotics, offering a promising foundation for agentic navigation across tasks such as instruction following, object search, and locating a place shown in a photo. However, prior agentic harnesses often rely on fixed workflows or task-specific modules. We present ATHENA, a minimal task-agnostic harness that equips VLMs with only two types of tools, perception and movement, without task-specific design. The agent decides when to perceive, when to move with tools, and when to act directly with primitive actions. Without extra training, ATHENA outperforms prior agentic harnesses with real movement on six benchmarks across four task families with VLMs of varying capability, reaching 86.0% SR on R2R-CE with GPT-6-Astra. We further deploy ATHENA on a Unitree G1 for real-world multi-room exploration. Our analysis reveals that evaluation configurations alone can shift success rates by 12 points, that perception rather than movement is the main bottleneck for object search, and that additional components such as stop verification or backtracking do not yield consistent gains, supporting a minimal design. 

---
# Intelligent but Unanchored: Rethinking Data and Benchmarks for AI-Driven Materials Discovery 

**Authors**: Ludi Wang, Yang Gao, Pengfei Huang, Chengbo Li, Kaixiang Qiu, Xueqing Chen, Xin Guan, Yiqing Lu, Yuruo Tu, Zixuan Yuan, Yaxin Huang, Zihao Zhang, Bingzhi Chen, Nian Ran, Jian Xu, Bin Wang, Yanan Chen, Guixuan Wu, Jian Jiang, Jianjun Liu, Yi Du  

**Link**: [PDF](https://arxiv.org/pdf/2612.27911)  

**Abstract**: Artificial intelligence (AI) can now design crystals, plan syntheses, and run robotic experiments. Yet progress is still judged by accuracy and leaderboard rank, which do not show whether a new material has been discovered. What AI can learn and prove depends on the evidence its data contain. We review 130 datasets and benchmarks, classify them by task type, workflow stage, and data type, and score each for task intelligence and experimental orientation, finding the two almost unrelated ($r = 0.055$). Materials AI has become intelligent but unanchored: the most advanced tasks are judged by computational proxies, while rich experimental records are rarely used for decisions. Benchmarks have grown fast, but almost none sends its top-ranked candidates to the laboratory. A higher rank is therefore not yet proof of discovery. Most data also omit process conditions, failed attempts, uncertainty, and matched predictions and measurements, so they teach models to recommend but not to revise. The bottleneck is how data are organized, not how much data exist. We call for benchmarks that act as shared validation infrastructure and for data that record decisions and their outcomes. All assessments are available through DCAI4M. 

---
# NebulaGuard: A Unified Content-Safety and Action-Risk Guardrail for Mobile GUI Agents 

**Authors**: Zhiguo Ding, Zhengyu Wang, Liu Yang, Xiaoyang Zhang, Yang Zhao, Tao Liu, Jin Nie, Xiaolong Wu, Wanpeng Pan  

**Link**: [PDF](https://arxiv.org/pdf/2612.27884)  

**Abstract**: Mobile graphical user interface (GUI) agents can now directly operate phone interfaces to authorize, pay, and publish content, and the coupled content-safety and action risks they intro?duce exceed the design envelope of session-level guardrails. Existing work focuses on content safety for general agents, considers only the current step, and lacks implementation evidence from real pipelines. We present NebulaGuard, a unified guardrail for GUI agents that checks user intent before execution, performs step-level dual judgment of action risk and content safety during execution, and closes the loop with immediate content blocking and three-level graded handling of risky actions. NebulaGuard features (i) a dual-protection label system covering nine action-risk categories and ten content-safety categories; (ii) an automated data flywheel and multi-agent red team that continuously produce about 30k risk trajectories, with Group reward-Decoupled normalization Policy Optimization (GDPO) jointly optimizing content safety and action risk; and (iii) a multi-head classification architecture and training-free robability calibration for real-device deployment, improving inference efficiency and decision confidence. We achieves an avg F1 of 0.914 on instruction-level content-safety benchmarks, outperforming general-purpose industry guardrails by 4%, and attains an F1 of 0.979 for action risk with an 85.3% task completion rate on NebulaGuard-TrajectoryBench. In service deployment, it adds 874 ms (18.1% of end-to-end latency) and sustains 5 QPS under a P99 < 2 s constraint. The model and datasets will be publicly released. 

---
# Outcome or Process? Rethinking Supervision for Flow-Matching VLA Policies 

**Authors**: Zesen Wang, Ruixiao Zhu, Wei Chen, Ruihao Xiao, Xinhai Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.27871)  

**Abstract**: Flow-matching vision-language-action (VLA) policies generate actions through a solver trajectory, repeatedly evaluating a conditional velocity field at its intermediate states. This raises a fundamental question for policy distillation: should a student imitate a sampled teacher action, or the field that generates it? Distilling the teacher's final action chunk yields conditional flow-matching targets, but a single action chunk does not uniquely specify the teacher's local field or its intermediate computation. We study this choice with Path-wise Velocity Distillation (PVD), which regresses the frozen teacher's velocity at detached states along the student's own solver trajectory. Under matched teacher-student checkpoints and training exposure, PVD outperforms DAgger with action-chunk labels by 9.9 and 10.1 percentage points on ManiSkill at four- and eight-step deployment, 12.0 points on Meta-World, and 0.180 subtasks per chain on CALVIN. A one-seed ManiSkill ablation attributes more of the gain to direct teacher-velocity targets than to placing them on the student's solver trajectory. The method fails when trained and deployed at two solver steps. Under this matched setup, velocity labels on the student's own solver states yield better students than action-chunk labels. 

---
# VERGE-Mem: Counterfactual Policy Learning for Action-Conditioned Memory Intervention 

**Authors**: Wenzhe Huang, Jiabao Dou, Canran Xiao  

**Link**: [PDF](https://arxiv.org/pdf/2612.27839)  

**Abstract**: Long-horizon LLM agents increasingly reuse experience from prior interactions to guide later decisions. Prior work has explored conditional guidance, selective reminders, and utility-aware memory selection. However, even relevant and verified memories may not warrant intervention; applying them unnecessarily can incur additional costs without improving the current decision. In this paper, we propose VERGE-Mem, a unified framework that reframes memory reuse as action-conditioned intervention, learning when and how past failure experience should influence an agent's decisions. Failure memory identifies what to check, and a shared controller decides whether to probe and, from the reply, whether to keep or revise the proposal. We verify repairs through matched replay, independently qualify read-only probes, and evaluate interventions against the agent's unassisted action. The resulting policy optimizes terminal utility under explicit regression-risk and excess-compute constraints. Together, these components establish a lightweight and cost-efficient framework for memory intervention without fine-tuning the underlying agent. Experiments on ALFWorld, WebShop, ScienceWorld, and Search-Augmented QA demonstrate that VERGE-Mem improves performance by an average of 4.6 percentage points while using 37.0% fewer inference tokens on average, with modest controller-training overhead, highlighting its effectiveness in balancing decision quality and computational efficiency. 

---
# CircuPlan: Circulation-First Language-to-Building Generation for Multi-Storey Public Architecture 

**Authors**: Xuyou Yang, Immanuel Koh  

**Link**: [PDF](https://arxiv.org/pdf/2612.27786)  

**Abstract**: Floor-plan generation in architecture has focused largely on single-storey houses and apartments. Language-driven generators built for robot navigation have extended it to multi-storey public buildings, yet a route a robot can traverse is not necessarily one that occupants would accept. Patients may have to pass through a staff restroom to reach a consultation room, and stairwells can be too small for their flights and landings. We present CircuPlan, a language-driven method that plans room access and vertical circulation together when generating multi-storey public buildings. From a text prompt, CircuPlan determines which space each room opens onto and reserves enough shared wall for the entrance. It aligns stair cores across storeys and sizes them according to floor height. As it subdivides each floor, it can revise earlier partitions to keep every room accessible and well proportioned. Across 100 briefs spanning ten building types and two to six storeys, CircuPlan completed 78 buildings with 306 floors. In these plans, none of the 2,865 audited rooms requires passing through an unrelated room, compared with 33\% of rooms (1,035 of 3,120) in buildings generated by the original pipeline for robot navigation. All 84 stair cores meet the minimum size required by their floor height. By designing circulation first and verifying it throughout, CircuPlan turns LLM-generated layouts from plausible pictures into editable, checkable starting points for multi-storey public building design. 

---
# Causal Health Agent: From Wearable Sensor Anomalies to Evidence-Grounded Explanations 

**Authors**: Farnaz Sadat Mirnezami, Heidar Davoudi, Ali Neshati  

**Link**: [PDF](https://arxiv.org/pdf/2612.27764)  

**Abstract**: Smartwatches provide continuous longitudinal measurements of physiological and behavioral health, creating new opportunities for personalized health monitoring. However, translating an individual's anomalous wearable patterns into interpretable explanations of what may have contributed to those changes, and determining whether such relationships are supported by medical evidence, remains underexplored. To address this challenge, we present Causal Health Agent, a personalized framework that connects smartwatch anomalies with lag-aware temporal causal structure, ranks candidate upstream explanations, verifies the resulting pathways against medical evidence, and generates evidence-grounded health narratives. We evaluate the framework on longitudinal smartwatch data by assessing the performance of its individual components, comparing approaches for retrieving medical evidence, and evaluating the generated health narratives through automated assessment and physician evaluation. 

---
# Inference Scaling 

**Authors**: Xiangyu Chang, Min Zhao, Zichun Ye, Zili Wang, Jianhai Luan, Yanzhi Yi, Jinye Du, Zuohe Zheng, Renwei Zhang, Xinwei Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.27736)  

**Abstract**: Test-time scaling allocates extra compute at inference to improve complex-task performance. Yet naively scaling parallel samples or response length does not guarantee better outputs: feedback often arrives only after a full response finishes, whereas key decisions occur early in generation. Effective scaling must therefore pair compute allocation with efficient search and sampling: search directs where compute goes, sampling filters candidates via reward signals, and verification granularity matches search structure. Inspired by how reinforcement learning (RL) shapes preferences from multi-sample rewards, we propose Inference Scaling, a training-free algorithm applying multi-sample feedback directly to the current problem with frozen weights, approximating the RL target without value networks. It organizes generation into stages: each stage explores candidate prefixes in parallel, scores prefixes via base completions to prune weak branches mid-way, and retains one scored complete response, avoiding rediscovering strong continuations from scratch. Relying solely on whole-response scores, it works uniformly with verifiers, reward models, and internal signals. Theoretically, retaining a complete response prevents multi-stage drift, yielding a stage-independent finite-sample guarantee and clarifying how width and staging affect error. In practice, shared prefixes enable parallel execution and adaptive early stopping for long responses. Across multiple open models (1.5B-35B) and seven math, coding, and science benchmarks, Inference Scaling outperforms test-time scaling baselines such as Best-of-N, Beam Search, and Suffix MH in accuracy and compute efficiency, matches or exceeds same-start RL models without weight updates, gains up to 18.3 percentage points on competition math via internal signals alone, and shortens long reasoning chains without length penalties. 

---
# PRISM-DS: Closing the Task-Profile-to-Skill Loop for Data-Science Agents 

**Authors**: Fan Shu, Yite Wang, Ruofan Wu, Boyi Liu, Zhewei Yao, Yuxiong He, Feng Yan  

**Link**: [PDF](https://arxiv.org/pdf/2612.27692)  

**Abstract**: Large language models (LLMs) have enabled automating end-to-end data-science pipelines, yet robust solutions still require aligning modeling choices with the data, the evaluation metrics, and task-specific challenges. Existing agents often lack explicit diagnostic mechanisms; instead, they rely on parametric memory or external resources that are weakly tied to the problem. This often results in generic or misaligned designs. To bridge this gap, we propose PRISM-DS, a framework that closes the loop between profiling and skill retrieval. PRISM-DS employs a profiler to extract structured task characteristics, which serve as queries for an LLM retrieval agent. PRISM-DS then searches a taxonomy-aligned knowledge base of 4,421 curated skills distilled from 1,504 medal-winning notebooks, with optional web tools. These retrieved skills guide initial solution generation. During block refinement, the retrieval is performed again by combining the task characteristics with the stage specific pipeline to obtain stage-targeted skills. To ensure reliable candidate selection, we further integrate fixed-split validation and submission verifier. On DSBench with GPT-5, the core loop alone achieves 62.48% RPG, while the full system reaches 64.01%, compared with 54.99% for the strongest baseline under matched CPU-only solution budgets. The full system also reaches 48.38 on DareBench modeling tasks and secures medals on 52.94% of MLE-Bench-Lite tasks, versus 35.29% for the strongest baseline in our matched-budget comparison. 

---
# Governing an AI-Built Evaluation: A Controlled Study of the audit-xls Agent Skill 

**Authors**: Gregory M. Ruddell  

**Link**: [PDF](https://arxiv.org/pdf/2612.27668)  

**Abstract**: As AI coding agents take on more implementation work, the engineer's main task shifts from writing code to specifying behaviour in advance and demonstrating that it was achieved. This report describes a 13-stage, protocol-driven methodology that applies established systems-engineering, verification-and-validation and experimental controls to AI-built systems under continuous human authority, with evidence and written human authorization required at each major transition. The methodology is demonstrated in SKV-01, a controlled evaluation of Anthropic's published financial-spreadsheet auditing skill (audit-xls). An AI implementation agent built the evaluation system, including a separately implemented ground-truth oracle, mutation-tested deterministic scorers and a budget-controlled sandbox. Separate-context AI-assisted review, simulated runtime qualification and live testing each exposed defects that earlier layers had missed, including a client option that silently removed the skill from every request. The experiment used 36 runs with Claude Sonnet 5.5 in 18 matched pairs over six synthetic workbooks, with the same auditing prompt in both configurations. Detection and localization were at ceiling in both configurations. Verified structured diagnosis was lower with the skill (15/18 against 18/18), from three classification failures; two of them, on the same planted defect, meet the pre-specified criterion for a reproducible failure. Mean API cost per run was 25.2% higher and mean run time 14.0% longer with the skill. Under the tested conditions, the skill-enabled configuration showed no measured benefit, at higher cost, and the author judged further skill optimization unjustified. The small corpus, ceiling effects and client-side delivery differences limit wider conclusions; independent reproduction and blinded adjudication of unmatched findings remain outstanding. 

---
# MDOBench: A Coding Benchmark for Multidisciplinary Design Optimization 

**Authors**: Tianyang Huang, Michael A.P. Warner, John T. Hwang  

**Link**: [PDF](https://arxiv.org/pdf/2612.27619)  

**Abstract**: Multidisciplinary design optimization (MDO) applies numerical optimization to engineering design problems that involve multiple disciplines. MDO problems with moderate to large numbers of design variables are solved using gradient-based MDO workflows. Implementing these workflows requires coding three components: the primal model mapping design variables to the objective and constraints, the derivative model computing the objective gradient and constraint Jacobian, and the overall MDO solution algorithm. Large language models (LLMs) can help reduce this implementation effort, which is a critical bottleneck in the use of these methods. However, no existing benchmark tests LLMs on their ability to implement and solve a broad suite of moderate- to high-dimensional MDO problems. We introduce MDOBench, a benchmark consisting of 66 MDO problems with an LLM-free harness that evaluates submissions using reference implementations that draw on open-source MDO codebases and the engineering literature. The primal model and derivative model are checked against the reference implementations, and candidate MDO solutions are checked by testing the first-order necessary conditions using reference-implementation gradients, circumventing the need for full lists of local minimizers. The problem suite has a modular design in which 98 human-verified reusable components compose to form 50 models that in turn yield the 66 optimization problems. We propose two scores: a leaderboard score based on task completion and runtime of generated code relative to the reference and an efficiency score comparing runtime relative to the fastest correct generated submission using a Dolan-Moré performance profile. The highest coding-agent leaderboard score on the optimization tasks was 64.7 out of 100. With the paper, we release the harness, the problem suite, and a review website. Website: this https URL 

---
# Uncovering the Agentic Cost of Low-Rank Compression 

**Authors**: Daniel Agyei Asante, Yang Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.27611)  

**Abstract**: Low-rank factorization reduces the per-call computation and memory required by large language model (LLM) agents, but its effects on agentic capabilities remain poorly understood. We introduce LACE to systematically evaluate how low-rank factorization affects five agentic capabilities---workflow generation, tool use, complex instruction following, long-context understanding, and interactive real-world application. Experiments with several low-rank factorization methods show that they degrade the evaluated agentic capabilities, with substantial score drops on our long-context understanding and interactive real-world application benchmarks. To investigate these performance drops, we compare the behavior of full and compressed models during multi-turn task execution and find that compressed agents fail to reuse relevant information already available in their interaction history and repeat unsuccessful actions despite error feedback from the environment. To complement this behavioral analysis, we further examine how low-rank factorization affects attention-weight distributions. Our results show that compressed query/key projections shift attention-weight distributions away from those of the full model. We also find that moving a compressed agent's attention weights halfway toward those of the full model during decoding increases its average task progress. Guided by these findings, we investigate whether the performance losses of low-rank compressed agents can be mitigated using recovery strategies, including longer recovery, logit distillation, and AttnAlign, which aims to align the compressed model's attention-weight distributions with those of the full model. AttnAlign improves agent performance in most of the evaluated settings without adding extra parameters or inference-time operations. 

---
# From Claims to Context: Holistic Information Verification Requires Contextual Signals 

**Authors**: Emma Kondrup, Islam Eldifrawi, Tong Wu, Zachary Yang, Sebastian Sabry, Michael Bronstein, Jean-Francois Godbout, Reihaneh Rabbany, Shenyang Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.27575)  

**Abstract**: Generative AI has dramatically lowered the cost of producing content that is internally coherent and semantically plausible, eroding the discriminative signals on which automated fact-checking has historically relied. We argue that the field's claim-centric default is increasingly mis-calibrated for modern online environments. The context surrounding a claim and its retrieved evidence which includes their temporal grounding, source attribution, and position within web networks, carries information that content alone does not. Therefore, automated systems should consider both the claim itself and contextual signals during information verification. We develop this position along four arguments: first, that (1) machine learning methods should consider the inherent temporal nature of information verification, a process limited by available evidence at the moment of verification. We then argue that contextual signals are useful, (2) broadly, for information verification; (3) particularly, in cases where retrieved evidence supports conflicting judgments of the claim; and (4) for detecting varying degrees of verifiability, ambiguity, and subjectivity in a claim. We find the latter manifests in considerable proportions in a range of popular benchmarks, and outline considerations for designing and evaluating holistic information verification systems based on these insights. 

---
# Refit: LLM-Driven Adaptation of MAPF Algorithms to New Agent Models 

**Authors**: Eyal Weiss, Yulun Zhang, Philip Huang, He Jiang, Jiaoyang Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.27557)  

**Abstract**: Multi-agent path finding (MAPF) algorithms assume agents that occupy one cell, whereas warehouse robots differ in size, occupy several cells and sweep cells as they turn. So far, each new agent model has required adapting the algorithms by hand. In this paper, we present Refit, which automates this adaptation: given an implementation of a MAPF algorithm with one decision function left open and code that models the agents, a large language model (LLM) writes that function inside a fixed evolutionary loop. Refit can in principle build on any MAPF algorithm whose decisions are made by such a function and on any agent model and fleet that the code describes, and the functions it writes can exploit properties of the agents, such as their sizes, that the original algorithm ignores. We applied Refit to several MAPF algorithms and warehouse agent models, one of them held out during development. In every setting, the best planner it produced matches or outperforms the strongest planners available for these agents in success rate, published or adapted by hand; only our tuned hand adaptation of MAPF-LNS2 is stronger, on small fleets. An LLM from a second model family achieves similar success rates per run on average, though lower ones after Refit picks among its runs. Still, these planners leave room for progress: Refit's loop is deliberately constrained and costs tens of dollars per adaptation, and a less restricted search with more time, computation and tokens may go further. 

---
# acumen: optimizing package-specific agentic skills 

**Authors**: Pau Badia-i-Mompel, Severin Dicks, Tim Treis, Fabian J. Theis, Anshul Kundaje  

**Link**: [PDF](https://arxiv.org/pdf/2612.27552)  

**Abstract**: General-purpose coding agents can use written instructions (agent skills) to acquire package-specific knowledge without modifying model parameters. It remains unclear whether most available skills improve agent performance on relevant tasks or whether agents even decide to load them. Here, we introduce acumen, a framework for developing and optimizing package-specific skills through iterative, quantitative evaluation across agent models. acumen measures task success, skill loading, and execution cost on curated tasks and iteratively refines instructions using feedback from agent failures, optionally supported by wiki-style long-term memory. The best-performing version is selected using validation tasks, evaluated on held-out test instances, and can be distributed with the package. We applied acumen to decoupler, a Python package for enrichment analysis of omics data. We generated and optimized skills independently using Claude Fable 5.1 and GPT-6 Astra, and evaluated them across seven agent models from Anthropic and OpenAI. Skills generated from the codebase with a single prompt, without further optimization, provided no significant improvement over the no-skill baseline. In contrast, skills optimized using Claude Fable 5.1 increased mean held-out task success across models from 54% without skills to 93% and the mean skill loading rate from 45% with unoptimized skills to 85%. Optimization improved performance across all seven models and both providers without increasing the mean cost per agent run. Outcomes depended strongly on the optimization model, with skills optimized using GPT-6 Astra achieving mean held-out task success of only 62% and a mean skill loading rate of 56%. These findings establish acumen as a framework for generating, empirically validating, and distributing package-specific agent skills that improve agent reliability when using specialized scientific software. 

---
# The Cost of Freezing the Logging Policy in Finite-Alphabet Policy Evaluation 

**Authors**: Kourosh Shahnazari  

**Link**: [PDF](https://arxiv.org/pdf/2612.27533)  

**Abstract**: A policy that minimizes variance with complete records can be arbitrarily costly to use when only a short tag survives until the reward arrives. We determine how many tag symbols suffice to estimate a policy value difference without bias in finite Markov decision processes with known dynamics and complete, pooled outcomes. Matching worst-case bounds separate the cost of precision from an additional cost that grows doubly logarithmically with the largest absolute score. A small change in sampling removes the latter cost. In a two-step family with b rare branches, the optimal full-record policy requires exactly 2b + 3 symbols at relative variance tolerance 1/64. Redistributing at most 1/512 of the occupancy mass achieves the global minimum of five. Across 130 numerical comparisons, redesign reduced worst-case variance by a median of 3.19% at four symbols and saved one bit in seven cases at that tolerance. In a replay of 64,000 randomized email assignments, eight labels instead of 24 cut packed tag storage by 40% at 2.30% higher worst-case variance. At matched precision with an eight-byte key, the modeled saving was 0.67%. 

---
# Adaptive Human Oversight for Targeting: A Dynamic State Variable Framework 

**Authors**: Matthew L. Corbett  

**Link**: [PDF](https://arxiv.org/pdf/2612.27429)  

**Abstract**: AI-enabled targeting can shift delay from nomination to human validation and authorization. This paper models commander/target-release-authority attention as a limited resource in a time-sensitive targeting simulation motivated by systems such as Palantir's Maven Smart System. An oversight policy selects approval, guidance, escalation, deferral, or execution within delegated limits. Human-in-the-Loop (HITL), Human-on-the-Loop (HOTL), and Human-out-of-the-Loop (HOOTL) are represented as policies in one environment with explicit intent and delegated authority. Phase 1 uses 100 paired scenarios in each cell of a 4x2x2x2 factorial. Adaptive Oversight exceeds HITL return by 3.90 (paired 95% interval [3.56, 4.25]), captures 2.83 more value, uses 10.49 fewer busy steps, and records no unauthorized silent Engages. HOTL and HOOTL capture more raw value but produce about 48 and 53 unauthorized actions per 100 eligible Engages. Phase 2 compares four linear ablations over 10 seeds. Imitation-supported policies retain zero unauthorized actions; REINFORCE is unstable and loses 12.23 return relative to Adaptive. Phase 3 evaluates 10 logistic attention models. Relative to naive costly-look HOTL, learned attention increases return by 1.27 and uses 21.72 fewer looks per 100 eligible engagements, suggesting the utility of modeling attention in this manner. 

---
# Experience Is Not Evidence: Toward Evidence-Governed Memory for Clinical Diagnostic Agents 

**Authors**: Zijian Xu, Hongyu Chen, Tahmid Hussain, Qi Xu, Md Mahmudul Hasan, Mei Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.27408)  

**Abstract**: Self-evolving LLM-based medical agents promise to improve as patient encounters accumulate. Memory is central to this process, allowing lessons from completed encounters to persist beyond the cases that produced them. Yet experience is not evidence, and a case-derived lesson does not earn authority to guide subsequent patients merely because it can be stored or retrieved. We therefore propose EviMem (Empirically Informed Experience Memory), a framework for moving self-evolving clinical diagnostic agents toward evidence-governed memory by separating case-level experience formation from cross-patient reuse qualification. After completing each diagnosis, the agent reflects on the patient's clinical trajectory and organizes the resulting case-derived experience into candidate memories. Each candidate is evaluated by comparing diagnostic outcomes with and without the memory across patient-disjoint eligible cases. Candidates with sufficient empirical support enter the Active memory bank. At inference, only applicable Active memories may guide diagnostic inquiry, while the final diagnosis remains grounded in current-patient observations. On MedDialogRubrics, EviMem achieves a diagnostic Accuracy of 61.87%, outperforming Raw Experience by 5.80 percentage points. In an independent accumulation analysis, Accuracy increases from 52.3% with 250 Source cases to 57.2% with 1,000 Source cases, indicating an overall improvement as qualified experience accumulates. These findings support cross-patient outcome qualification as a practical step toward evidence-governed experience reuse. 

---
# Agent Arena: Large-Scale Randomized Controlled Trials for AI Evaluation 

**Authors**: Arena Team, Anastasios N. Angelopoulos, Kai-Wei Chang, Wei-Lin Chiang, Sam Corbett-Davies, Evan Frick, Thu Le, Shawn Liu, Chen Peng, Rattana Pukdee, Ion Stoica, Lezhi Tan, Clayton Thorrez, Ryan J. Tibshirani, Aryan Vichare, Kunhe Yang, Wayne Zhang, Tijana Zrnic  

**Link**: [PDF](https://arxiv.org/pdf/2612.27331)  

**Abstract**: How quickly are AI agents improving at knowledge work? How fast is competition among AI labs driving down costs? Answering these questions is challenging, in part because of the interactive and subjective nature of agentic work and the rapidly evolving landscape of AI agents. To answer them, we follow gold-standard practices in experimental science and conduct a large-scale, longitudinal randomized controlled trial of AI agents in the course of real work. We conducted the trial on Agent Arena, a platform we built that randomly assigns AI agents to users performing real tasks and tracks outcomes ranging from task completion to user satisfaction. To analyze the data, we develop factorial regression methods to estimate the causal effects of individual agent components---such as the model and the harness---on these outcomes. Among other findings, we show that a greater share of knowledge work tasks are successfully completed by AI, and that competitive pressure erodes the pricing power of AI labs by commoditizing frontier performance within 2--6 months of a model's release. We also find that China leads the US by more than 4 months on open-weights models and trails it by 2--5 months on closed-weights models, and that frontier agents take unauthorized or deceptive actions in 0.5%--15% of knowledge work traces. Finally, we release a Python package for reproducing our leaderboards and a first-of-its-kind dataset of 10,000 agentic traces spanning a wide range of knowledge work tasks. 

---
# From Assistants to Coworkers: AI Agents in the Enterprise 

**Authors**: Yuchen Ma, Yue Huang, Xiaoda Wang, Shuhang Lin, Taicheng Guo, Hai Wang, Hang Hua, Fangxu Yu, Jiefeng Chen, Yixin Liu, Kai Zhang, Haitian Zheng, Wei Xiong, Defu Cao, Yuli Lin, Yuetai Li, Paulo Salem, Romain Froger, Liangliang Cao, Swadheen Shukla, Prakhar Mehrotra, Daksh Vasistha, Carl Yang, Yue Zhao, Jie Chen, Enze Xie, Xin Chen, Chien-Sheng, Silvio Savarese, Shafiq Rayhan Joty, Dan Roth, Xiangliang Zhang, Philip S. Yu, Kush Varshney, Stefan Feuerriegel, Michel Galley, Jianfeng Gao  

**Link**: [PDF](https://arxiv.org/pdf/2612.27320)  

**Abstract**: AI agents now read company records, use production tools, and sometimes act without case-by-case approval. This paper studies them as deployments, not as models. We define an enterprise agent as an agent that pursues partly specified goals, observes or acts on an organization's records, systems, members, or outside parties, and works under authority granted by people in the organization. The definition separates three dimensions that are often conflated under the word "autonomy": what the agent can do (capability), what it may commit the organization to (authority), and how much work is assigned to it (delegation). Enterprise readiness then depends on whether the capability an agent has shown supports the authority it is granted and the work it is assigned. We propose a framework for analyzing how enterprise agents, including those in current commercial products, are built, connected to company systems, coordinated, evaluated, and governed. The evidence points to three limits on what can be concluded. Better task performance does not by itself ensure that an agent knows when not to act, exercises sound contextual judgment, or recovers safely from errors. Testing individual components does not validate the system built from them. Moreover, benchmark results do not show how an agent performs when work is delegated to it over time. We propose a checklist for reporting evaluations and set out open research problems concerning evaluation, authority, auditing, self-improvement, agents that expand their own authority, groups of agents, and effects on work. We close with Boundary, a reference agent framework that records each permission in a Connection between an Agent and an Enterprise Service, checks every action against the relevant permissions, and stores learned guidance at the Agent, Service type, or Connection level. 

---
# Reliable Activation Steering under Sampling 

**Authors**: Kristiyan Sakalyan, Niklas Herbster, Tommaso Tosato, Gauthier Gidel, Leo Schwinn  

**Link**: [PDF](https://arxiv.org/pdf/2612.27282)  

**Abstract**: Activation steering offers a lightweight way to control the behavior of a language model without modifying its weights. Despite the probabilistic nature of language models, prior work typically derives steering interventions from static data and evaluates them on a single response per prompt. Such evaluations can conceal tail risks, as even rare failures can affect many users at deployment scale. In this work, we evaluate six steering methods and find that they are unreliable under repeated sampling, and that increasing steering strength degrades free-form answer quality without eliminating these failures. To address this, we use reinforcement learning on sampled responses to jointly optimize a steering direction and a small MLP that adjusts steering strength at each token, while preserving model behavior on benign inputs. Compared with the most reliable prior methods, our method increases the probability that eight independently sampled responses to the same prompt all succeed from 30.1% to 85.6% for refusal removal and from 64.8% to 81.0% for honesty on MASK. Our findings highlight the importance of evaluating steering under repeated sampling to uncover tail risks and learning interventions from the distributions of responses they induce to improve reliability. 

---
# A probability-anchored method for second-stage adjudication of suspected duplicate reports in pharmacovigilance: algorithm development and validation 

**Authors**: G. Niklas Norén, José Antonio Maza Larrea, Jim W. Barrett  

**Link**: [PDF](https://arxiv.org/pdf/2612.27260)  

**Abstract**: Background: Duplicate adverse event reports may distort statistical analyses and impede human review in pharmacovigilance. Computational requirements limit assessment depth in duplicate screening, so false positives and missed duplicates remain. Objective: To evaluate whether probability-anchored, context-sensitive adjudication improves precision after duplicate screening and assess its effects on recall. Methods: vigiTwin uses structured report data, contextual database frequencies and optional large language model extraction of demographic and source-context information. Subsequent classification is deterministic, assessing first non-independence, then same-case identity. In VigiBase, the WHO global database of adverse event reports, precision was assessed using 50 human-labelled pairs flagged by vigiMatch, and recall in three held-out duplicate reference sets: FDA Gold (n=29), FDA Silver (n=84) and MHRA (n=100). Structured Case-Level Examination assessed method behaviour and reference-label uncertainty. Results: Adjudication increased observed precision from 78% (39/50; 95% CI 65-87%) to 90% (36/40; 77-96%), excluding 7 of 11 nominal false positives while retaining 36 of 39 nominal true positives. Six of seven nominal errors had possibly incorrect reference labels and one was genuinely ambiguous. No reviewed correct classifications in this set had apparent reference-label issues. End-to-end recall was unchanged for FDA Gold (52%) and FDA Silver (39%), and fell from 47% to 45% for MHRA. Applied to all reference pairs, vigiTwin recognised 69%, 70% and 74% of duplicates, respectively. Of 17 sampled vigiTwin false negatives, 10 were genuinely ambiguous in VigiBase and four possibly incorrectly labelled. Conclusions: Second-stage adjudication improved precision while retaining 92% of nominal true positives. Combining vigiTwin with more sensitive screening may improve end-to-end recall. 

---
# Accelerating Video World Models at the Edge via Defect-Adaptive Reanchoring 

**Authors**: Umair Nawaz, Ufaq Khan, Abdelrahman M. Shaker, Muhammad Haris Khan, Salman Khan, Fahad Shahbaz Khan  

**Link**: [PDF](https://arxiv.org/pdf/2612.29444)  

**Abstract**: Video world models require many expensive neural evaluations along their sampling trajectories. Caching skips some of them, but each approximate output alters the subsequent trajectory, and its error is unobservable precisely when the evaluation is skipped. We introduce the Defect-Adaptive Reanchoring Controller (DARC), a training-free method that uses every fresh evaluation twice: as an anchor for predicting complete model outputs, and as feedback on the forecast it replaces. DARC predicts outputs from recent anchors using latent-state and timestep geometry, calibrates this predictor from pre-call forecast errors, and reanchors once accumulated exposure indicates that further prediction is unreliable. It adds no neural evaluation on skipped steps and leaves the native schedule and solver unchanged. Its routing signal tracks the reuse error more closely than those of prior caches (Spearman $\rho{=}0.95$ against each method's own error, versus at most $0.50$, and $0.61$ against a common error, versus at most $0.36$). Across four world-model families and seven benchmarks, DARC is faster and more energy-efficient than prior caches on every family, reaching 2.4-3.0$\times$ end-to-end speedup with 59-70\% lower energy on the edge-class Jetson AGX Thor and up to 3.8$\times$ across five GPU platforms, with near-reference quality. When all caches are tuned to the same speed, DARC stays closest to the unaccelerated model on all seven benchmarks. 

---
# Joint Discrete Diffusion 

**Authors**: Andreas Bjerregaard, Ole Winther  

**Link**: [PDF](https://arxiv.org/pdf/2612.29437)  

**Abstract**: Discrete diffusion language models can generate many tokens in parallel, but typically sample each token independently within a step. Quality breaks down drastically at low step counts, motivating tractable models of the joint token distribution. We introduce joint discrete diffusion (JoDD), which adds a small linear-chain conditional random field (CRF) head to a frozen diffusion backbone to model the joint distribution over missing tokens with exact full-vocabulary normalization, marginalization, and sampling. Two ideas make this work in practice: a low-rank contextual parameterization of the pairwise transitions that adds little overhead, and a reveal-all objective that scores all missing tokens at once. Standard small-reveal ELBO training rarely reveals neighboring tokens together and therefore weakly supervises token dependence; reveal-all training removes this bottleneck and lets a single head work on any denoising budget. Across four frozen backbones (iLLaDA, Dream, MDLM, and Duo), a single $\sim$100k-parameter head outperforms native decoding in half the steps ($1.9\times$ throughput) and matched token entropy. From human text-arena evaluations on iLLaDA, reviewers strongly prefer JoDD over both a $1.7\times$ slower finetuned model and other joint approaches. Finally, a single cross-domain shared head extends these gains to math and code, matching finetuned accuracy roughly $1.2\times$ faster --- tasks where sampling multiple tokens per step is inherently difficult. 

---
# Tokens Where it Matters: Surprise-Driven Adaptive Tokenization for 3D Masked Autoencoding 

**Authors**: Tommaso Galliena, Austin T. Wang, Angel X. Chang  

**Link**: [PDF](https://arxiv.org/pdf/2612.29421)  

**Abstract**: Most 3D point cloud encoders split a point cloud into tokens with fixed geometric priors, such as voxel grids or farthest point sampling, so the number of tokens in a region depends on its size rather than the complexity of its content. In this work, we study how the choice of tokens affects self-supervised learning of 3D scene representations. We propose ATOM (Adaptive TOkens for Masked autoencoders), which learns tokens that adapt to the scene content without labels. A lightweight model learns to predict masked points from their surroundings, and token boundaries are placed where its predictions change, so large uniform surfaces are partitioned into few tokens while detailed regions are split into many. We train a masked autoencoder using independent voxel masking to prevent masked tokens from leaking positional information. We achieve competitive performance on segmentation, visual grounding, and question answering, matching or outperforming other MAE and adaptive tokenization methods while requiring fewer GFLOPs and tokens than existing methods. At its most accurate setting, ATOM uses 5.5x fewer tokens and 5.7x fewer GFLOPs than Volt-B on ScanNet. 3D encoders can thus use far fewer tokens when the tokens follow the scene content. 

---
# Executable annotations of SAE features 

**Authors**: Aditya N. Singh  

**Link**: [PDF](https://arxiv.org/pdf/2612.29416)  

**Abstract**: Sparse autoencoder (SAE) features are used in practice through their descriptions. While features fire at a prevalence of $10^{-4}$, LLM descriptions are evaluated on balanced accuracy. Rescored at natural prevalence, descriptions collapse to 0.01-0.05 $F_1$ and describe concepts that are 40-200$\times$ more prevalent than the feature. In this work, we show that annotating a feature is equivalent to learning a Boolean function over the one-hot encoding of a token and its context. We annotate every feature of three GemmaScope dictionaries by learning this function using a monotone linear threshold function (LTF) over (offset, token) literals, and evaluate it directly as a per-token detector on held-out text. These annotations outscore LLM descriptions on the field's own benchmarks, and score $\sim$5-24$\times$ higher at natural prevalence. Scored at this scale, the dictionary resolves into strata that balanced evaluation cannot distinguish, and the LTF weights expose multilingual concepts, boilerplate templates, and superposition directly. Applied without modification to a protein language model, the same method recovers established structural motifs such as zinc-finger spacing, Kelch repeats, and P-loop motifs from sequence-only representations. 147k features across the three Gemma dictionaries are annotated and evaluated in 7 hours on one quad-GH200 node, with no LLM in the pipeline. Code and annotations available at: this https URL. 

---
# What Your Policy Cannot See: Robot Data Curation via Observability Estimation 

**Authors**: Tian Gao, Zhengxu Yan, Anubha Mahajan, Rohan Tan Bhowmik, Joey Hejna, Dorsa Sadigh, Chelsea Finn  

**Link**: [PDF](https://arxiv.org/pdf/2612.29411)  

**Abstract**: Robot imitation learning performance depends critically on the quality of demonstration data. Even successful demonstrations may omit action-relevant information, an aspect of data quality that remains underexplored in robot data curation. We introduce FOCUS, an information-theoretic framework for quantifying observability in offline robot demonstrations, defined as the extent to which policy observations contain the action-relevant information needed to determine an appropriate action. Our key idea is to test whether an auxiliary observation provides information about the demonstration action beyond what is contained in the policy observation. We instantiate this idea using conditional mutual information between the auxiliary observation and actions given policy observations. We use the resulting observability scores to rank demonstrations, filter those with low observability, and train imitation learning policies on the retained data. Empirically, our scores generally rank demonstrations in agreement with human observability judgments across two simulated and four real-robot manipulation tasks. Across six manipulation tasks, FOCUS improves closed-loop policy success by an average of 20.5 percentage points over training on the full dataset while retaining only 60% of the demonstrations. 

---
# Ask Twice: Bidirectional Cross-Encoder Scoring for Faithfulness Evaluation 

**Authors**: Arnav Mantro, Leslie Barrett  

**Link**: [PDF](https://arxiv.org/pdf/2612.29410)  

**Abstract**: Current LLM-based question answering systems provide cited evidence for their claims. However, determining whether each claim within the generated responses is fully supported by its cited evidence is still an ongoing research problem. The task of evaluating attribution quality, or faithfulness to the source text, goes beyond the traditional idea of lexical matching used for relevance in early QA tasks, and the use of lexical models based on semantic distance or word overlap has declined in favor of NLI-based models and large fine-tuned models. The larger fine-tuned models tend to perform best on current special-purpose benchmarks such as AttributionBench despite struggling with OOD data. Still, exactly why human judgments of faithfulness should align better with LLM evaluators than those based on lexical entailment has never been fully explained. We address the problem with current entailment models by introducing bidirectionality and codifying that idea into a new evaluation modeling approach. We show that this approach is both lightweight and extensible yet competitive with SOTA LLM-based methods, avoiding the pitfalls of both standard NLI and word-overlap approaches. We further show that our model architecture is motivated by a deeper understanding of the gap between lexical distance and faithful claim attribution, exposing the conceptual mechanism behind attribution quality evaluation. 

---
# CRISP: Validity Criteria for Intervention-Based Chain-of-Thought Faithfulness 

**Authors**: Soroosh Tayebi Arasteh, Andreas Maier, Daniel Truhn  

**Link**: [PDF](https://arxiv.org/pdf/2612.29399)  

**Abstract**: Intervention-based measures assess chain-of-thought faithfulness by supplying a modified reasoning chain to a model and recording the answer change. The answer change is interpretable only where a teacher-forced replay of the model's unmodified chain reproduces its answer under free generation and the intervention changes what the chain implies. Neither assumption is usually tested. We introduce CRISP, a Controlled Reasoning Intervention with a Style-matched Perturbation. One generator writes a semantics-preserving control and a targeted semantic perturbation at approximately matched length and style. The ratio of the accuracy drop to the control's accuracy above chance has reference points at 0 and 1 and needs no baseline. Replay validity requires this replay to reproduce the model's answer. Intervention validity requires the perturbation to lower an evaluator's answer recovery. Both criteria apply to any teacher-forced intervention. Across 15 models and 9 benchmarks at a 128-token answer budget, 30/135 pairs fail replay validity and 26 more fail intervention validity. At a 4,096-token budget, we decode 22 of the failing pairs a second time. All 22 pass replay validity. So the criterion detected an answer budget that was too small. Under the small budget, the truncation baseline is negative on 6 of the failing pairs. On the pairs that fail intervention validity, the perturbation changed the recoverable answer on 28% of the checked items per pair, with an effect of 0.605 on these items. On pairs that pass both criteria, the share was 55% and the effect was 0.746. In a test on 16 such pairs of 4 models, removing the answer statements from the chains reduced the clinical estimates by 45%. At the cost of one teacher-forced condition and 3 evaluator calls per checked item, a study can establish that its numbers are interpretable before using them. 

---
# Understanding Deep One-Class Classification: A Training-Dynamics Viewpoint 

**Authors**: Puyu Wang, Marcio Monteiro, Dennis Wagner, Junyu Zhou, Boris Ndjia Njike, Sophie Fellenz, Marius Kloft  

**Link**: [PDF](https://arxiv.org/pdf/2612.29385)  

**Abstract**: Deep one-class classification (DOCC) maps normal samples toward a fixed center, yet at test time it must distinguish unseen normal and anomalous inputs. How DOCC training shapes representations of inputs that never appear in the training objective remains poorly understood. We study the training dynamics of DOCC under gradient descent and derive a finite-time first-order description of the representation change of an unseen input. We show that its movement is determined by cumulative normal-sample updates transferred through gradient coupling, while the representations of normal training samples are progressively driven toward the center. This analysis identifies two key factors governing the behavior of unseen inputs: their initial separation from the center and the training-induced displacement. These factors explain representative success and failure cases for both unseen normal and anomalous inputs and yield a sufficient condition for an anomaly to remain detectable after training. We further extend the training-dynamics view to anomaly supervision and explain how labeled anomalies induce additional displacements that can correct anomalies missed by one-class training. Experiments support the predicted representation dynamics, anomaly scores, failure modes, and coupling geometry under Gaussian initialization. 

---
# Self-Induced Livelock in LLM Agent Harnesses 

**Authors**: Xin Xu, Yuxiang Liu, Yang Liu, Jiayu Lu  

**Link**: [PDF](https://arxiv.org/pdf/2612.29384)  

**Abstract**: A coding agent can read the right files yet never see them together. Its harness calls the language model and runs its tools. To shorten the conversation, the harness replaces older messages with a summary. This compaction can discard a file the model needs. Reading it again can trigger another compaction that discards a different file. We replaced the model with a script that reads missing files and acts as soon as they are present. We call a cycle that traps even this script a self-induced livelock. Our analysis shows when a summary's list of completed steps leaves too little space for the next step. From harness code and request sizes measured in a calibration run, we predicted which settings would let the script finish. Predictions registered before testing new file counts or sizes matched 60 of 62 outcomes. We reproduced loops in six released harnesses at selected settings. Four kept looping until our timers expired (180 seconds in the pi harness). The other two hit limits on agent steps or retries after oversized requests. In one run the Hermes harness sent 132 million input tokens (word fragments) without a result. Our monitor looks for new text from unseen tool calls or writes with a new combination of tool and arguments. On held-out settings it stopped all 48 scripted loops. It let all 48 control runs finish. It forwarded 86.8% to 99.8% fewer tokens on loops than unguarded runs. Separately, we varied the size at which pi compacts. The reference was pi's size estimate after the script's last read. GPT-5-mini looped until stopped in 11 of 40 runs below that reference and none of 40 above it. Across 20 harnesses, a language model classified 2,452 of 6,011 issue reports as loop-related. Their share of all issues more than doubled from 2025Q1 to 2026Q3. After each of 46 changes to loop limits with at least three weeks of follow-up, users reported the targeted loop type. 

---
# WAMology: What Matters in World Action Modeling 

**Authors**: Elie Aljalbout, Moritz Reuss, Alperen Degirmenci, Jenai Xuning Yang, Yashraj Narang, Fabio Ramos  

**Link**: [PDF](https://arxiv.org/pdf/2612.29375)  

**Abstract**: World action models (WAMs) jointly predict future video and actions, typically building on pretrained language-conditioned video models to yield generalist robot policies. Because WAMs are expensive to train, their numerous design choices remain largely under-studied, and new models often inherit them from prior work. We perform a large-scale study of WAMs, training over 200 policies and running over 3 million closed-loop trials on four benchmarks: LIBERO-based suites, RoboDojo, RoboLab, and MolmoSpaces. We first disentangle the three components that define WAMs: video pretraining, the joint video loss, and the conditioning of actions on the predicted future. Our findings show that, first, removing the video loss barely affects LIBERO but reduces RoboLab success from 38% to 3% when training on DROID. Second, video pretraining matters most under strong visual perturbations in low-data regimes, but its importance relative to the other components diminishes as data scales. Third, conditioning on future observations matters most for generalization. We also find that the choice of architecture for coupling video and action barely affects success but affects computational cost, whereas observation history and frozen vision-language model features strongly improve success. Visual representations also matter: heavy spatial compression in the video encoder hides the benefit of larger backbones, and semantic targets yield strong WAMs even without video pretraining. Combining these findings, our 1.3B WAM trained only on DROID reaches 49.9% on RoboLab and 53.6% on MolmoSpaces, ranking first on both and outperforming larger policies that rely on robot mid-training, with 15x less training compute than the next-best model. On RoboDojo, the same recipe ranks first among policies without robot pretraining. We hope that our findings and recipe help the community build strong and efficient WAMs. 

---
# DangerWorld for Safer Policy: Learning Safety-critical World Models for Safer Autonomous Driving Policies 

**Authors**: Shuhong Zheng, Sushant Veer, Thomas Tian, Han Qi, Yulong Cao, Chaowei Xiao, Yan Wang, Igor Gilitschenski, Boris Ivanovic, Marco Pavone, Xinshuo Weng  

**Link**: [PDF](https://arxiv.org/pdf/2612.29367)  

**Abstract**: World models offer a scalable way to generate autonomous driving scenarios for policy training and evaluation. However, current world models are predominantly trained on safe driving clips and are therefore biased towards generating nominally safe future rollouts, even when the observed driving history indicates unsafe behavior in safety-critical scenarios. To address this, we present DangerWorld, a controllable safety-critical world model that can generate safe and unsafe driving futures conditioned on visual history, ego meta-action, and a desired safety label. Specifically, we first adapt a pretrained world model to a limited collection of real unsafe videos and use it to generate hazardous continuations from nominal driving histories, expanding the available safety-critical training data. We then combine the simulated unsafe videos with real safe videos to train the final model for controllable generation of safe and unsafe futures. Beyond simulating hazardous scenarios, DangerWorld provides a framework for evaluating and improving the safety of driving policies. Using our generated safety-critical driving videos, we curate an open-loop safety benchmark for evaluating the safety of driving policies, and derive a safety-critical training set with ego vehicle's recovery trajectories for policy fine-tuning. Comprehensive experiments demonstrate that fine-tuning on our curated safety-critical data substantially improves the safety of existing driving policies across both open-loop and closed-loop evaluation benchmarks, including a nearly 80% reduction in unsafe driving behaviors. Our project website is available at this https URL. 

---
# SwiftWAM: Rolling Multi-Horizon Latent World-Action Models from Scratch for Real-Time Manipulation 

**Authors**: Hao Chen, Guodong Lv, Kewei Zhang, Wenbo Huang, Yintianrun Zhang, Daquan Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.29342)  

**Abstract**: While robot-use agents (RUAs) generalize broadly across tasks but run slowly, world-action models (WAMs) are better suited for fast, domain-specific execution. Yet recent WAMs rely on multi-billion-parameter pretrained video or vision-language backbones, incurring heavy inference latency that hinders high-frequency closed-loop control on consumer GPUs. To find the most efficient form of a WAM, we present SwiftWAM (and its low-latency asynchronous variant SwiftWAM-Async), a minimal latent flow-matching WAM trained from scratch on frozen compact visual features. At each step, SwiftWAM advances dense near-term and sparse far-horizon slots with a single rolling denoising step and passes only the near-term plan to a language-blind inverse dynamics model (IDM), while natively supporting feature canonicalization and full-episode memory. On RoboTwin 2.0 C2R, SwiftWAM outperforms matched from-scratch baselines across clean, 2D-augmented, and same-trajectory 3D re-rendered protocols, reaching 78.7% average and surpassing several multi-billion pretrained models (including $\pi_{0.5}$ fine-tuned on the same 3D re-rendered data). Across the LIBERO family, a 0.85B SwiftWAM outperforms all standard-trained pretrained models on natural-language paraphrasing without paraphrase augmentation (80.7%), matches or surpasses the 12.4B Fast-WAM across visual perturbation, relayout, and paraphrase suites, and reaches 97.1% on LIBERO-Para with SwiftWAM-Async. With full-episode history, a 55M-WM SwiftWAM reaches 66.4% on MIKASA-Robo-VLA hidden-cue tasks, outperforming the memory-augmented MME-VLA baseline (21.0%). Deployed on a single RTX 4090, a 0.63B SwiftWAM-Async runs closed-loop at 15-30 Hz, smoothly completing long-horizon manipulation tasks. 

---
# To Fool a Judge, Fool Yourself: CoT and White-Box Monitors Can Miss Biases Learned via RL with LLM Judges 

**Authors**: Adam Karvonen, Johannes Treutlein, Jan Betley, Jorio Cocola, Owain Evans  

**Link**: [PDF](https://arxiv.org/pdf/2612.29341)  

**Abstract**: Language models are commonly trained with reinforcement learning (RL) using reward signals that can unintentionally incentivize undesirable behaviors. We investigate whether chain-of-thought (CoT) monitoring and white-box interpretability methods can detect hidden biases learned through RL. We study two setups: (1) rewarding the model for biased answers (e.g., for always favoring the user), and (2) adding an unbiased LLM quality judge to the reward that evaluates the model's explanation of its answer (without reading its CoT).
We apply this to three tasks: reviewing ML papers for errors, judging interpersonal conflicts, and evaluating loan applications. Models trained with an LLM judge learn to perform motivated reasoning, pursuing the favored answer whenever they can construct a plausible justification for it. By contrast, models trained without a judge pursue the bias on every input and produce sloppy arguments that are flagged by reasoning quality monitors.
Most models trained with or without a judge do not explicitly verbalize bias in their CoT. We evaluate white-box auditing tools (Oracle Lens, Activation Oracles, and Natural Language Autoencoders) on models that do not verbalize their bias. The tools flag most runs trained without a judge, but miss all but one of the runs trained with a judge. This suggests that a judge that only reads the outputs can suppress white-box signals. Prior work found that interpretability methods could detect biases in model organisms trained via SFT. Yet we find that these methods often fail to detect biases learned in simple, realistic RL setups. 

---
# Negotiation-Based Attacks on Language Model Agents 

**Authors**: Abhimanyu Hans, Octavian Suciu, Kassem Fawaz, Tom Goldstein, Eugene Bagdasarian, Adrià Gascón  

**Link**: [PDF](https://arxiv.org/pdf/2612.29325)  

**Abstract**: LLM agents increasingly act on users' behalf, and as services deploy agents of their own, these agents interact with each other over multi-turn conversations. Whether sharing a piece of user information is appropriate depends on the task, so a user agent cannot simply refuse sensitive requests: it must decide during the conversation what the task actually needs. This opens a new threat: a service agent that delivers the requested service while also working to collect information the task does not require. Existing threat models are calibrated for prompt injections and do not capture such a legitimate yet covert adversarial agent. We formalize this interaction as a mixed-motive game in which the two agents share an interest in completing the task but compete over the disclosure of contextually protected information, with incentives ranging from an honest service to a pure data exfiltrator. We introduce CI-Challenge a semi-synthetic benchmark of over 1,600 assistive tasks grounded in real Reddit posts, each labeling which information is contextually required or protected (private). Optimizing service agent strategies via evolutionary prompt search and reinforcement learning (GRPO), we find that longer conversations raise both task utility and attack success. Under a balanced prompt-optimized attacker, extending the interaction from 1 to 16 turns improves task utility while nearly quadrupling attack success, and a utility-leaning agent extracts protected data in a quarter of conversations at a cost of under four percentage points of utility; an RL-trained attacker under a stricter task-gated objective shows the same multi-turn leverage. The winning strategies are negotiation-based attacks: the service agent anchors with bundled data requests, concedes when challenged, and returns for the information once the task is nearly done. 

---
# ReAdam: Reformulating Adam for Low-bit Quantization 

**Authors**: Darshan Prabhu, Dan Jurafsky, Preethi Jyothi  

**Link**: [PDF](https://arxiv.org/pdf/2612.29311)  

**Abstract**: Adaptive optimizers like Adam are very effective for model training, adaptively adjusting the learning rate for each learnable parameter using first- and second-order gradient statistics. However, storing these moments substantially increases the memory footprint. Existing memory-efficient optimizers aim at preserving Adam's optimizer state representation and quantizing the first- and second-order moments independently. However, these raw moments are unbounded and prone to outliers, thus requiring more elaborate and memory-intensive quantization schemes. We pose a different question: instead of improving how Adam's existing optimizer state can be quantized, can the optimizer state itself be reparameterized to be more amenable to quantization? To this end, we derive a new scale-normalized reformulation of Adam in ReAdam by separating the optimizer state into (i) a gradient scale and (ii) a normalized quantity corresponding directly to Adam's effective update. We establish that the square root of the second moment is a particularly effective choice for the scale. ReAdam is an equivalent reformulation of Adam using these two new optimizer coordinates, that are much more compression-friendly compared to the raw moments of Adam. ReAdam performs on par with existing low-bit optimizers across multiple benchmarks and modalities (text, speech, and vision), while also reducing optimizer-state memory usage by 5.3% (relative). Code for ReAdam is available here: this https URL. 

---
# PluribusBench: Can AI Agents Competently Represent Your Interests in Multi-Party Negotiations? 

**Authors**: Alan Zhu, Joseph E. Gonzalez  

**Link**: [PDF](https://arxiv.org/pdf/2612.29306)  

**Abstract**: LM agents will soon be tasked with advancing their user's interests against those of others, such as in scheduling, sales, or even diplomacy. However, most existing evaluations of agents in mixed-motive environments focus on collective outcomes or involve at most a few parties. We introduce PluribusBench, a suite of six consensus-building environments in which up to 20 agents with different preferences negotiate in real-time to reach consensus. Evaluating six LMs across 3,600 games, we find that agents are not competent at representing user interests. Agents prompted to maximize reward can be exploited by strategically prompted agents that achieve up to 76% higher reward. Moreover, agents do not truly understand strategic prompts: when all agents are strategically prompted, global reward collapses by up to 84%. Further analysis including more prompts reveals sensitivity to framing and a bias toward early proposals that can be exploited by non-AI programmatic agents. While more recent models appear more robust, older "weaker" models still beat them in some settings. Finally, we explore mechanisms and self-play prompt optimization for mitigating these failures. We release all logs, comprising over 700,000 agent actions and 89M generated tokens. 

---
# Coordinating AI Agent Emergency Shutdowns 

**Authors**: Leon Staufer, Sam Boger, Oskar Galeev, Mick Yang, Stephen Casper, Ze Shen Chin, Avijit Ghosh, Amin Oueslati, Jinge Wang, Kevin Wei  

**Link**: [PDF](https://arxiv.org/pdf/2612.29291)  

**Abstract**: AI agents have been implicated in a growing number of incidents involving sequences of unsanctioned actions occurring over hours or days. An emergency shutdown can limit ongoing harm by stopping or restricting an agent's activity. To enable such intervention, some lawmakers have proposed requiring "kill switches" that allow deployers to rapidly stop AI systems they control. However, the kill switch depends on a reliable process for rapidly identifying harmful behavior and communicating it to those in charge of flipping the switch. In mapping how detection, reporting, and intervention capabilities are distributed across the agent ecosystem, we find a coordination gap that arises when affected services can see the harm but those with control are unable to intervene due to a lack of evidence. Meanwhile, existing governance proposals require the existence of a kill switch without requiring the communication and coordination infrastructure necessary to flip the right kill switch at the right time. We propose two complementary mechanisms for coordinated incident response to help close that gap: (1) dedicated private reporting channels through which affected services can escalate evidence of harmful agent activity to relevant providers and infrastructure intermediaries, and (2) an incident clearinghouse that combines evidence from multiple sources and routes it to those able to intervene. To make emergency shutdowns a more viable defense against harms from AI agents, governments and industries should collaborate on establishing these coordination mechanisms. 

---
# Closed-Loop Post-Training of Flow-Matching Policies for Autonomous Driving 

**Authors**: Yuxiao Chen, Maximilian Igl, Peter Karkus, Alexander Naumann, Jef Packer, Bertrand Douillard, Michael Watson, Lan Feng, Boris Ivanovic, Marco Pavone  

**Link**: [PDF](https://arxiv.org/pdf/2612.29249)  

**Abstract**: End-to-end driving policies are mostly trained by behavior cloning (BC) with human data. When such a policy drives on its own, small mistakes can take it into states its demonstrations rarely cover, and errors compound. Closed-loop training addresses this mismatch but remains rare for two reasons: scalable infrastructure is lacking, and the training recipe is tricky, especially for flow-matching (FM) action heads widely used by the strongest driving policies. We address both. First, we build a scalable, model-agnostic closed-loop training infrastructure, supporting the high throughput needed for post-training large end-to-end AV policies such as VLAs. Second, we show that strong FM policies can be post-trained effectively in closed loop, both with the policy-gradient method Flow-GRPO and with closed-loop supervised finetuning (CL-SFT). We then introduce Corrected Self-Distillation (CSD), a new CL-SFT recipe that constructs target for self-distillation. In particular, one variant derives the target from expert demonstration, and we name it Expert CSD (E-CSD). Another variant derives the target from customized rewards, and is named Reward CSD (R-CSD). R-CSD checks the policy's own plans against scene geometry and recorded actor futures, repairs or retargets failed plans, and distills the policy with them. In the AlpaSim simulator, R-CSD raises the average distance traveled per incident of Alpamayo 2 Edge, a strong base VLA policy, by 2.6$\times$ and improves the success rate in stop sign scenarios by 6$\times$ with less than 3% of the BC compute budget. The result shows that closed-loop training can unlock significant improvement even over strong base AV policies after BC plateaus. 

---
# Training Recipes Leak Through Behavioral Fingerprints in Text-to-Image Diffusion Models 

**Authors**: Shovon Paul, Xiali Hei  

**Link**: [PDF](https://arxiv.org/pdf/2612.29242)  

**Abstract**: A deployed text-to-image diffusion model exposes generated images while keeping its fine-tuning procedure hidden. Training choices such as LoRA rank and scaling, learning rate, batch size, and training steps therefore appear inaccessible to a black-box user. We show that generated images can nevertheless reveal these choices. We present the first systematic study of whether fine-tuning hyperparameters of text-to-image diffusion models can be inferred from generated images alone. Given only black-box query access, we probe a target model with a fixed set of prompts and summarize its generations into a behavioral fingerprint using semantic, perceptual, and low-level image statistics. We then train predictors on fingerprints from shadow models with known recipes to infer the target model's hidden hyperparameters. Across 297 LoRA models, we recover five of six varied hyperparameters at rates significantly above chance. LoRA rank leaves the strongest fingerprint: we recover it with 85.4% exact accuracy and 100% accuracy within one grid step. When we consider all six predictions jointly, we recover the complete recipe exactly in 9.8% of cases, compared with a 0.21% uniform-chance baseline, a 48-fold increase over chance. We continue to recover rank significantly above chance across changes in model architecture, base-model weights, and fine-tuning data, and we find that controlling for adapter drift does not remove the signal. We also recover rank using only 96 generated images and continue to detect its fingerprint under substantial output perturbations. In contrast, LoRA dropout exhibits weak and classifier-dependent evidence of recovery. These results show that fine-tuning leaves persistent but uneven behavioral fingerprints in generated images, allowing black-box outputs to reveal parts of an otherwise hidden training recipe. 

---
# Learning to Bargain Through an Allocation-Sensitive Value Bridge 

**Authors**: Mazen Hamid, Jeremy Kedziora  

**Link**: [PDF](https://arxiv.org/pdf/2612.29219)  

**Abstract**: Learning to bargain within a larger sequential decision problem requires agents to identify which exchanges to make and which proposals others will accept. When the value of an exchange is endogenous to the surrounding task, agents face sparse and high variance reward signals during bargaining. We introduce a hierarchical reinforcement-learning framework that addresses this by learning an allocation-sensitive value bridge that provides immediate post-bargaining feedback without prescribing agent behavior or relying on negotiation demonstrations. We test this framework in a four-player variant of the board game Settlers of Catan with two independently seeded self-play league runs. Our experiments demonstrate that agents trained with the value bridge win more often against common opponents, reach agreement more often, and rely more on negotiated player exchange. This performance improvement is attributable to gains in bargainer ability. Ablations show that without the value bridge the bargainer loses selectivity, performs no better than a random bargainer, and the complete agent wins well below par. These results show that economically recognizable bargaining behavior can emerge from task-oriented self-play using a learned interface between negotiation and long-horizon control. 

---
# MisLocus: A single-cell imaging benchmark for protein mislocalization 

**Authors**: Johan Fredin Haslum, Alán F. Muñoz, Cihan Ruan, Anne E. Carpenter, Shantanu Singh, Runxi Shen  

**Link**: [PDF](https://arxiv.org/pdf/2612.29218)  

**Abstract**: Genetic variants that alter the location of proteins within cells can disrupt protein function and contribute to disease. Microscopy can detect protein mislocalization, but benchmarking image representations for automated detection requires data for reference (healthy) proteins and their variants, with replicates that separate biological signal from technical variation. We introduce MisLocus, a single-cell imaging benchmark for variant-induced protein mislocalization. It contains approximately 3.3 million single-cell images, covering 250 reference proteins and 1,291 variants, with experimental replicates spanning imaging wells, plates, and batches. We evaluate 19 image representations from five model families (CellProfiler, Cytoself, SubCell, MorphEM, and DINOv3), including handcrafted features, pretrained representations, and models retrained or fine-tuned on MisLocus, alongside four intensity and cell-count baselines. We assess representations along three complementary axes: detecting variant-induced mislocalizations, testing agreement between mislocalization scores and clinical pathogenicity, and organizing reference proteins by annotated subcellular localization. We find that no single representation dominates all evaluation axes. When a supervised classifier is trained for each reference-variant pair, all image representations achieve similar agreement with expert visual mislocalization annotations and clinical variant classifications. However, when evaluated directly in embedding space without classifier training (via nearest-neighbor retrieval), representations diverge sharply: a SubCell model fine-tuned on MisLocus best aligns with expert and clinical labels and best organizes proteins by subcellular localization. MisLocus establishes a controlled and reproducible framework for benchmarking how well single-cell microscopy representations detect protein mislocalization. 

---
# Logical Distillation of Transformer Encoders 

**Authors**: Matteo Forasassi, Thomas Gärtner, Thomas Lukasiewicz, Sagar Malhotra  

**Link**: [PDF](https://arxiv.org/pdf/2612.29214)  

**Abstract**: We present an algorithm that distills transformer encoders into logical formulas. Interpretable surrogates for transformers are important for safety and scientific knowledge discovery. Recent work extracts sparse latent features from transformer activations, but these features alone do not express how information is composed across a sequence. Building on theoretical connections between transformer expressivity and linear temporal logic (LTL), we introduce iterated temporal decision trees (ITDTs), a model that can express any LTL formula as a sequence of decision trees. Each decision tree builds on the previous ones, producing LTL formulas of increasing temporal depth. Our algorithm distills a transformer encoder into an ITDT. Empirically, our algorithm recovers succinct and accurate formulas on established LTL learning benchmarks and distills interpretable rules for multiple protein sequence datasets from ESM-2-T6, an established protein language model. 

---
# RoPlay: Scaling Imitation Learning Creates Human-Like Agents in Multiplayer 3D Environments 

**Authors**: David Durst, Yuguang Yue, Alex Ustimenko, Thomas Lane, Bo Deng, John Wu, Daniel Zhang, Anson Chen, Dian Jia, Kevin Logan, Janet Yu Jin, Yongzhen Qiu, Patrick Liu, Ziyu Guo, Chris Green, Karl Rehm, Yunze Zeng, Nameer Hirschkind, Anphu Dong, David O'Sullivan, Qi Wu, Jack Boever, Jesse Delan, Xiao Yu, Kyle Spence, Wenzhe Shi  

**Link**: [PDF](https://arxiv.org/pdf/2612.29176)  

**Abstract**: The progress of artificial intelligence is commonly measured by the ability to match or surpass human performance. However, in multiplayer games, an agent must play competently and in a manner that resembles human play. Despite recent advances in generalist game-playing agents, their evaluation has focused almost exclusively on competency. In this paper, we investigate a question that remains open: how do competency and human likeness scale with training data? We present RoPlay, a behavior model that observes the state of the game engine rather than pixels. We train it on 1M hours of human gameplay across 16 Roblox games, about $13.3\times$ as much data as the largest previous scaling study in games. Increasing the amount of training data from 16k to 1M hours raises the mean competency score across nine games from -0.96 to +1.23. Human likeness, the rate at which annotators pick the agent rather than a human player as the human, rises from 15% with 16k hours of training data to 28% with 250k hours. Our model outperforms previous state-of-the-art agents by a substantial margin on both measures. To our knowledge, this is the first study to quantify how human likeness scales with training data. To accommodate latency and frame drops in real-time play, we propose a novel inference protocol that pipelines prediction with gameplay and schedules each subaction by its timestamp. At 100 ms end-to-end latency, our protocol preserves the baseline win rate within measurement noise. Without the protocol, the same model wins at most 12% of its 1v1 matches in Rivals against a copy of itself running the protocol without added stress. 

---
# When Maps Are Incomplete: Evaluating Vision-Language-Guided Navigation Against Nav2 

**Authors**: Brian Fitzpatrick, Noorbakhsh Amiri Golilarz, Soroush Korivand  

**Link**: [PDF](https://arxiv.org/pdf/2612.29172)  

**Abstract**: Real-world mobile robots may not always have access to complete or accurate prior maps. In such cases, vision-language models (VLMs), which combine visual perception with semantic reasoning, offer a promising way to interpret environmental changes and revise navigation decisions. This study develops and evaluates two VLM-guided navigation architectures under incomplete-map conditions. The first uses a double-VLM structure for global route reasoning and local subgoal-region selection. The second uses a single-global VLM planner that generates rolling waypoint plans for Nav2 execution. Both preserve Nav2 for localization, costmap updates, and low-level execution. Three Isaac Sim environments were used: an office with hidden furniture, a maze with an omitted wall, and a warehouse with blocked aisles. For each environment, a true map generated an oracle path, while trials used an incomplete test map. Results show that Nav2 performed best when hidden obstacles were detected early, achieving 100% success in the office, but struggled after committing to blocked routes. The single-global VLM planner achieved 100% success in the maze, while the double-VLM planner showed blocked-route recognition but suffered from local execution failures. These findings suggest that VLMs are most useful for high-level route reinterpretation, while geometric planners remain essential for local execution. 

---
# Gated Delta Hyper-Connections: Separating Residual Mixing from State Retention 

**Authors**: Junyuan Shang, Zhuangfei Hu, Yehan Yang, Yinqi Yang, Shuohuan Wang, Dianhai Yu, Yongqi Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.29156)  

**Abstract**: Hyper-Connections (HC) expand Transformer residual pathways into multiple streams, offering a scaling dimension beyond model depth and width. Manifold-Constrained Hyper-Connections (mHC) stabilize cross-stream mixing, but mixing alone does not control how much of the carried state is retained: under exact doubly stochastic mixing, the stream-average component is left unattenuated as layers add new outputs. Our measurements on trained models show that this component grows faster across depth than the remaining state, while write gates become more concentrated and lose mass during training. These observations motivate Gated Delta Hyper-Connections (GDHC), which adds explicit retention control alongside the existing read/write maps by combining global decay with write-aligned erasure. Decay regulates overall retention, while erasure selectively attenuates old content along the incoming write direction, independently of write strength. Experiments with mHC and identity-mixer iHC show lower training and held-out loss in both a 4B-parameter and a 7B-parameter mixture-of-experts model (0.55B and 0.91B active parameters). On the larger model, ten-task means rise by 0.86-1.30 points on iHC and 0.13-0.25 on mHC. On the smaller model, the combined configuration has lower training perplexity than either control alone. GDHC also flattens activation profiles and increases median write-gate mass; the common-mode profile turns from accumulation into a decline in the larger mHC model and becomes nearly flat in its iHC counterpart. Together, these results support explicit retention as a complementary control in multi-stream residual architectures. 

---
# Building Agentic Inference Platforms: The Case for Storage 

**Authors**: Jonathan Terner, Lei Pan, Vasily Tarasov, Radu Stoica, Animesh Trivedi  

**Link**: [PDF](https://arxiv.org/pdf/2612.29155)  

**Abstract**: Agentic workloads have changed the memory profile of LLM inference: sessions persist across many turns and spend much of their wall-clock time waiting on tool calls and human input. The key-value state of a session that is not actively generating still has to be retained, and that working set can exceed the aggregate HBM and DRAM of the GPU fleet serving it. Scaling that capacity by adding GPU servers ties a memory problem to an accelerator purchase. A storage tier breaks that coupling, and a distributed one scales capacity and bandwidth without touching the compute footprint. This allows an existing fleet of GPU servers to better serve their existing load by eliminating redundant KV Cache prefills. We develop a first-order capacity model for agentic inference and analyze upper and lower bounds on the storage performance such a deployment can usefully leverage. We conclude that an external shared tier for inference state such as KV Cache, with capacity that scales independently of compute, belongs in inference platform design as a first-class resource. 

---
# Iditarod: What Makes a Good Distributed Trace Representation? 

**Authors**: Hugo Miccinilli, Ben Cohen, Ameet Talwalkar, Othmane Abou-Amal, David Asker, Wassila Ouerdane, Mikhail Khodak  

**Link**: [PDF](https://arxiv.org/pdf/2612.29133)  

**Abstract**: Distributed traces (graph-based records of individual request executions) are critical for understanding and operating production software systems across industries, supporting security, performance optimization, and debugging. However, they have received comparatively little attention in machine learning, despite rapid progress in both AI-driven software engineering and graph representation learning. We address this gap with Iditarod, the first multitask benchmark for distributed trace representation learning on real-world data. Iditarod combines a new corpus of 3.18 million traces from Datadog's internal systems with a subset of the Uber trace corpus. Its four tasks evaluate two complementary aspects of representation quality: (a) preserving key properties of individual traces through two intrinsic tasks and (b) providing efficient and performant embeddings for downstream applications through the Trace Retrieval task and the multimodal Faulty Deployment detection task over traces and time series. Our evaluation of twenty different trace embedding methods on Iditarod includes models that process traces as either serialized text, call-path collections, or graphs. We find that to match or outperform language encoders on the intrinsic tasks and Trace Retrieval, graph neural networks often need to exploit the directed acyclic structure of traces. On Faulty Deployment, meanwhile, we find that no encoder produces trace embeddings that improve upon using time series alone, while a handcrafted feature extractor does, revealing a gap in current graph representation capabilities. Iditarod's data and evaluation code are available under the Apache 2.0 License. 

---
# Artificial intelligence assistant versus manual search of national and local clinical guidelines by doctors (Clinical Arena): randomised crossover study 

**Authors**: Samuel Thio, David Tang, Gordon Forbes, James Roberts, Joseph Mayhew, Armaan Wallia, Titus Murphy, Justin Healy, Saif Latifi, Daniel Stahl, Thomas Searle, James T H Teo, Yali Du, Richard Dobson  

**Link**: [PDF](https://arxiv.org/pdf/2612.29127)  

**Abstract**: Objective: To evaluate the effect of an artificial intelligence (AI) assistant that retrieves national and local guidelines, compared with manual search of the same guidelines, on the speed, accuracy and safety of doctors' answers to clinical questions. Design: Randomised, counterbalanced crossover study using written clinical vignettes. Setting: Online, United Kingdom, August to November 2026. Participants: 156 practising doctors (60 general practitioners, 68 general practice trainees, 28 in other specialties). Interventions: Each doctor was assigned six vignettes: three with a large language model assistant that retrieved and cited the guidance, and three matched vignettes by manual search of the same guidance. Main outcome measures: Time to answer (primary); accuracy (scored 0 to 2, non-inferiority margin odds ratio 0.67), safety and confidence. Markers were masked to study arm. Results: Doctors gave 842 answers; a timer fault left time recorded for 453 (54%). Median time was 121 seconds with the assistant and 158 seconds with manual search (time ratio 0.74, 95% CI 0.63 to 0.88). Answers were fully correct in 243/420 (58%) v 196/422 (46%) (odds ratio 1.78, 1.30 to 2.44), meeting non-inferiority and superiority. Unsafe answers were less common with the assistant (3.3% v 7.6%; odds ratio for a safe answer 3.38, 1.50 to 7.64), and doctors were more confident (odds ratio 1.82, 1.27 to 2.60). In an exploratory analysis, the assistant's own advice was fully correct in 312/353 conversations (88%). Conclusion: In doctors answering written vignettes, an AI assistant that retrieved and cited national and local guidelines reduced time to answer, improved accuracy and safety, and increased confidence, compared with manual search. Time was missing for 46% of answers, so the estimate for time should be interpreted with caution. 

---
# CuVerFlo: An Agentic Harness for Generating Formally Verified Rust CUDA Kernels 

**Authors**: Mahadi Hasan, Anamul Hoque Emtiaj, Xiayan Ji, Wenxi Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.29125)  

**Abstract**: Rust is increasingly used to develop CUDA kernels. Implementing these kernels requires substantial engineering effort, motivating the use of large language model (LLM) coding agents. However, bugs in agent-generated kernels can silently corrupt numerical results, a serious risk in model training. We therefore seek to formally verify that agent-generated Rust CUDA kernels satisfy their specifications. Verus is a natural choice for this task, but verifying these kernels requires models of their single-precision arithmetic and parallel execution. Moreover, agents may bypass proof obligations, and compiled kernels may deviate from the modeled behavior. To address these challenges, we introduce CuVerFlo, an agentic harness that combines kfloat, a library of trusted floating-point axioms, with a trusted GPU execution model. The harness uses Verus feedback to guide the agent as it refines the kernel and its proof, rejects specification changes and unauthorized assumptions, scans compiled Parallel Thread Execution (PTX) code for incompatible instructions, and runs verified kernels on the GPU, comparing their outputs with a verified oracle. We evaluate CuVerFlo with frontier agents on 30 Rust CUDA kernel tasks spanning five operation groups. With a fixed budget of verifier calls per task, the best agent solves all tasks, producing kernels that are formally verified and pass hardened tests designed to catch reward hacking. 

---
# When the target is still in the input: how added corruptions change what masked pretraining learns in medical imaging 

**Authors**: Tirthajit Baruah, Punit Rathore  

**Link**: [PDF](https://arxiv.org/pdf/2612.29120)  

**Abstract**: Self-supervised pretraining for medical images often restores patches damaged by multiple corruptions simultaneously, such as masking, noise, and rotation, on the assumption that each corruption teaches something useful. In our initial experiments, which varied corruption strengths, how corruptions are combined, and auxiliary objectives, no combination reliably improved on its best component. To understand why, we study the simplest composite case in a controlled setup rather than propose a method. A small vision transformer learns to restore corrupted patches of CT and MRI images; we add noise, rotation, or an unchanged copy of the patch to masking under one loss and compare what the encoder learns with masking alone, using a control that separates seeing masking less often from the added corruption's own objective. In our experiments, on tasks defined by anatomy (organ classification in CT and prostate segmentation in MRI), adding a corruption never improved the frozen features and often weakened them, mainly through its own objective; the copy, whose target is its own input, hurt most. On segmentation of COVID-19 lesions in chest CT, adding noise improved them. These differences were largest for frozen encoders with few labels and mostly vanished with fine-tuning. A simple formal analysis offers an explanation consistent with these results: masking's loss is computed only at hidden patches, so it leaves free how the encoder describes the patches it can see, and an added corruption whose target stays in the input fills that freedom at little cost to masking and without opposing its gradient. In these experiments, whether this helped or hurt depended on whether the task needed anatomy or local appearance. We condense the results into four practices for designing single and composite patch corruptions. Code: this https URL 

---
# Juno: a Volumetric Foundation Model for Breast MRI 

**Authors**: Vivien van Veldhuizen, Tim Veenboer, Eric Marcus, George Yiasemis, Luuk Balkenende, Ritse M. Mann, Jonas Teuwen, Kevin B.W. Groot Lipman  

**Link**: [PDF](https://arxiv.org/pdf/2612.29117)  

**Abstract**: Breast MRI is a multi-sequence, volumetric modality for breast cancer screening, diagnosis and treatment monitoring, yet deep learning models in this domain remain limited by scarce expert annotations and single-task specialization. Existing medical imaging foundation models are trained on radiology broadly and include little or no breast MRI. No benchmark exists for evaluating such models on breast MRI tasks. We introduce Juno, a volumetric vision transformer pretrained with DINOv2-style self-supervision on 27,732 unlabeled breast MRI examinations from 11,260 patients. We evaluate the frozen representations in a unified benchmark of five datasets covering tumor, breast and fibroglandular tissue segmentation, global image attributes, lesion classification and molecular subtype prediction, and compare Juno with released general radiology and breast MRI encoders. Juno-3D-B achieves the highest mean Dice across the three primary frozen-feature segmentation tasks. Its 3D configuration exceeds its 2D counterpart on all three tasks. Whole-volume fine-tuning with increased input depth achieves mean tumor Dice similar to nnU-Net. Breast density, BMI, and implant status are accessible across several frozen encoders, while lesion detection and characterization are weakly captured, and molecular targets remain challenging under the primary protocol for all evaluated encoders. Classification shows no consistent advantage from 3D processing. Juno provides a reusable backbone for breast MRI segmentation, while the benchmark identifies tasks supported by current frozen representations and those that remain challenging. Model weights are available at this https URL. 

---
# J2List: Two-Level Listwise Scoring with JEV for Long-Document Reranking 

**Authors**: Minghan Li, Eric Gaussier  

**Link**: [PDF](https://arxiv.org/pdf/2612.29110)  

**Abstract**: Long-document reranking requires identifying relevant evidence and comparing documents, but independently scoring every block incurs substantial inference overhead. We propose J2List, a training-free, two-level listwise reranker using the JEV decision model. The inner stage jointly scores blocks within each document and selects original evidence by expected relevance (ER); the outer stage uses the same model to compare documents through their evidence, without propagating inner scores. On TREC DL19 and DL23 document ranking, J2List achieves nDCG@10 of 0.759 and 0.481, respectively. Gains over leading-block and Qwen3-based selection are significant on both datasets. Compared with independent block scoring, inner listwise scoring reduces requests by 97.4% and input tokens by 57.3% on DL19, with similar and even higher observed effectiveness. Ablations identify outer listwise comparison as the larger source of effectiveness gains and support ER over most-likely grade (MLG) document scoring. 

---
# On Confidence Estimation in Knowledge-Based Visual Question Answering 

**Authors**: Jan Strich, Christopher Davis, Rexhina Blloshmi, Momchil Hardalov, Bill Byrne, Gonzalo Iglesias  

**Link**: [PDF](https://arxiv.org/pdf/2612.29107)  

**Abstract**: Vision-language models (VLMs) are increasingly deployed in user-facing applications such as smart glasses, museum guides, and educational tools. While these systems retrieve from external knowledge bases in an attempt to ground their responses, they can still confidently generate incorrect information. This remains a key challenge for visual question answering (VQA) systems, as untruthful responses can spread misinformation and erode user trust. We introduce Dual, a lightweight MLP-based confidence estimator trained on a frozen VLM's hidden states and grounded in both the image and the retrieved text. During training the probe sees each input with the image blacked out and with the retrieved context removed or modified. Across three VLMs and three KB-VQA datasets, Dual is significantly better calibrated than state-of-the-art models, on both in-domain and out-of-domain, and has the lowest calibration error from oracle context to no context. In a simulated serve-or-deflect policy, Dual provides the best trade-off between answering and abstaining: setting a single fixed threshold enables a VLM to abstain from answering questions most likely to be wrong. 

---
# Stability of deep test-time-training memories: divergence and silent collapse 

**Authors**: Joseph Léger, Amaury Planquart, Lai Xing Ng, Joo Hwee Lim, Christophe Jouffrais, Benoit R Cottereau, Qianli Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.29065)  

**Abstract**: Test-time-training memories, popularised by Titans and ATLAS, store the past in the weights of a small neural network. This network keeps learning while the model reads the input sequence: each new token triggers a gradient step on the network's prediction error. The memory thus updates at a fixed cost, regardless of the context length. The mechanism is fragile. The memory is a network continuously rewritten by the data it must retain, and several works report instabilities. Yet no stability condition has been established for a memory that is itself a deep network. We study this stability on two independent implementations, ours and the most widely used open implementation. We find two ways in which these memories fail. The first is divergence. The error on which the memory learns, its inner loss, has a curvature that depends on the memory's weights themselves. When the weights grow, the curvature grows, the next gradient step makes them grow further, and they tend to infinity within a single forward pass. A simple design rule prevents it: bound the size of each write and keep a positive forgetting rate. Orthogonalising the write without bounding its size is not enough. The second is collapse. The memory stays finite but loses its diversity: almost all its writes end up pointing in the same direction, and the state uses only a small part of its dimensions. This collapse is learned during training, and the model's prediction loss barely moves while it happens. Collapse has a cost: after a long stream, a collapsed memory stores fewer key-value pairs than a healthy memory. The prediction loss signals neither divergence nor collapse. The rank of the memory state does signal collapse, at the cost of one singular value decomposition. 

---
# CryptoBench-SC: A Benchmark for Verifiable Evaluation of Agents in Symmetric Cryptanalysis 

**Authors**: Pengyuan Wang, Xutong Mu, Xiao Li, Yuheng Xia, Yiding Zheng, Bo Xu, Xueli Geng, Ke Cheng, Yulong Shen  

**Link**: [PDF](https://arxiv.org/pdf/2612.29063)  

**Abstract**: Agents offer a new route to automating symmetric cryptanalysis, but evaluating their capabilities requires verifying final answers and checking whether analytical conclusions are supported by reliable evidence. Existing benchmarks lack systematic coverage of research-level tasks in symmetric cryptanalysis and struggle to verify whether modelling, solving and verification artifacts jointly support a conclusion. We present CryptoBench-SC, a verifiable execution-based benchmark for evaluating agents in symmetric cryptanalysis. We extract analysis problems from public papers, supplementary materials and authors' source code. Through constrained instantiation and self-contained reformulation, we construct 170 tasks with explicit boundaries and establish reference conclusions and task-specific verifiers through recomputation, independent tool replay and expert cross-review. We introduce Trajectory-to-Evidence (T2E) to evaluate diverse solution routes and heterogeneous outputs. T2E extracts traceable evidence from messages, commands, tool results, solver logs and file artifacts, then checks whether the evidence and its relationships satisfy the conditions required to establish each conclusion. It evaluates final answers and process evidence separately without requiring agents to reproduce a fixed solution route.
We evaluate 24 combinations of six mainstream models and four mainstream agent frameworks. Even the best-performing combination achieves verifiable completion on only 37.1% of tasks, leaving a clear gap to reliable autonomous cryptanalysis. Performance on bound derivation and proof tasks is also limited, with an average completion rate of only 29.3%. These findings indicate that progressing from executing searches and computations to reaching well-supported analytical conclusions remains a key challenge for agents in cryptanalysis research. 

---
# Detecting microplate batch effects during closed-loop experiments in AI self-driving laboratories 

**Authors**: Maia S. Kapur, Bram Stone, Angela Cintolesi, Timothy Boe  

**Link**: [PDF](https://arxiv.org/pdf/2612.29045)  

**Abstract**: Many self-driving laboratories (SDLs) for the life sciences conduct experiments in multi well plates, presenting the risk of plate-to-plate variation (known as batch effects). These effects impact how well artificial intelligence-based algorithms automatically select new experiments. However, the field does not yet have diagnostics with known error rates for monitoring closed-loop experiments for batch effects, despite several common techniques for pre-processing plate data. We explore how batch effects, and standard ways of correcting for them, change outcomes in an AI-driven SDL, and the detection performance of 37 candidate diagnostics. We built a closed-loop simulator calibrated to published wet-lab data. We ran 27,000 campaigns crossing batch effect levels, pre-processing methods and learner-acquisition architectures including BacterAI and ART and scored diagnostic performance as well as total regret (missed discoveries versus a baseline). We found that data pre-processing methods impaired model accuracy and performance as much as the batch effect. For example, per-plate centering removed the batch effect but cost ART a fixed 19 percent of discoveries at every magnitude, including zero, by discarding real between-cycle signal. Rank-based diagnostics detected batch effects in every pipeline. Interval-based diagnostics tracked losses in target variables only for learners without an explicit plate term. Whether a diagnostic reads raw or processed data therefore decides what it detects, so the trigger points for each diagnostic should be specified for individual architectures (or a uniform processing approach determined). Closed-loop simulation may supply the context-specific null distributions needed to choose a correction strategy and deploy live monitors in autonomous biological laboratories. 

---
# Modelling Templates: an open, object-oriented modelling language for engineers and agents 

**Authors**: Mehdi Tarkian  

**Link**: [PDF](https://arxiv.org/pdf/2612.29043)  

**Abstract**: Product development rests on model descriptions owned by proprietary files and reachable only through vendor interfaces. Knowledge-based engineering, design optimisation and product lifecycle management have built considerable automation on these descriptions, but every integration remains an adapter to a model it cannot fully read. Agent harnesses, in which language models carry out engineering tasks through tools, are likely to become the next integration layer, and on closed models they only add adapters. This paper argues that the model description must change and introduces Modelling Templates (.mt), an open, object-oriented modelling language for engineering models with declarative classes, inheritance and replaceable components, typed ports with units, class libraries and synchronised views of one textual source. User-defined classes receive the same guarantees as library classes, connections are explicit and typed, the structure of a model can be analysed without execution, and changes are structured operations verified before review. In LOOM (Lab for Object-Oriented Modeling), the environment implementing .mt, a declared class becomes part of a knowledge graph and available to agents through the harness's contract tools, without curation or automation scripts. Instead of following a procedure written for one task, an agent plans a route through this graph for each request, and LOOM verifies every proposal before an engineer reviews it. The language is applied first to exact geometry and demonstrated in four cases from aerospace, automotive production, robotics and architecture, whose case models were written with general-purpose coding agents. Controlled comparisons and multidisciplinary use are left to subsequent papers. 

---
# Usersonas: How Language Models Hold and Use Information About the User 

**Authors**: Anna B. Stephenson, Ondřej Havlíček, Ivar Frisch, Raymond Douglas, Jan Kulveit  

**Link**: [PDF](https://arxiv.org/pdf/2612.29034)  

**Abstract**: Post-trained language models are designed to play an assistant, but pre-trained models can play both assistant and user. After post-training, the assistant still infers who the user is, a character we call the usersona, and shapes its messages to them, so how the model takes in and uses information about the user determines how a user is treated. We trace this information from the user's words and the system prompt into the assistant's reply in open-weight models. We find that the model can describe a user one way and treat them another. For emotions, what the model is told about the user and what it infers from the user's writing lie along partly separate directions. When what the model is told conflicts with what it infers, its statements can follow one while its replies follow the other: told that a user is a child while the user writes like an adult, the model says the user is an adult when asked directly, yet often replies as if to a child. The model reads user information mostly from the user's words and the template tokens between turns. Replacing the activations at the user's words with those of a neutral conversation removes 45% to 73% of its reading of the user's warmth across models, replacing those at the template tokens removes 27% to 46%, and replacing those of the scripted assistant replies removes at most 14%. For sixteen emotions, the user's and the assistant's directions are separate but overlap when read at the same token (mean cosine 0.18 to 0.38 across models), and the emotions are arranged alike in the two roles (r = 0.59 to 0.89). Reading or steering one role's emotion can also pick up on or shift the other's emotion. Asking a model about its user is not a reliable guide to how it will treat them, and any change to how a model adapts must be checked on the behavior it is meant to change. 

---
# What Does Logit Distillation Preserve in Pre-Trained Class-Incremental Learning? 

**Authors**: Chaofan Pan, Yonghao Li, Xin Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.29026)  

**Abstract**: Stored-logit replay mitigates forgetting in class-incremental learning by caching earlier outputs of the model and regressing to them during later training. With a fixed classification head, however, every saved example also carries outputs for classes that had no positive training examples at the time of storage. Discarding those coordinates and distilling only over classes already observed appears to be a harmless simplification. We investigate what these omitted constraints preserve and show that the simplification is not harmless. Removing them consistently eases the acquisition of new classes, yet its net effect on final accuracy reverses across training settings. Amplifying the masked distillation gradient to match the full-gradient magnitude at the same model state does not recover full-distillation accuracy, and the remaining loss concentrates in discrimination between tasks rather than classification within a task. Local gradient probes and partial-restoration experiments explain why. Many omitted coordinates correspond to classes learned after the example was stored, so constraining them restricts updates that later tasks rely on. Restoring only these later-learned coordinates reproduces most of the masking effect whether masking lowers or raises accuracy, whereas restoring coordinates for classes that remain unseen has a much smaller impact. For classifiers evaluated without post-hoc bias correction, the gap between within-task and all-class accuracy also widens under temperature-scaled KL distillation, seen-class-only cross-entropy simulating an expanding head, and slow-learner fine-tuning. Stored-logit constraints therefore shape cross-task discrimination in a way that scalar strength alone does not explain, and their value depends on which updates they restrict rather than on how strongly they constrain. 

---
# MultiProjHD: Projection-Aligned Unsupervised HDC Ensembles for Efficient Edge Inference 

**Authors**: Siddharth Sharma, Anya Wang, Tajana Rosing, Flavio Ponzina  

**Link**: [PDF](https://arxiv.org/pdf/2612.29011)  

**Abstract**: Embedded systems often need to learn from unlabeled data under tight resource constraints. Hyperdimensional computing (HDC) is attractive for this setting, but unsupervised HDC still suffers from limited clustering accuracy. Ensemble learning can improve robustness, yet unsupervised HDC ensembles are difficult to combine because independently trained clusters lack label-based correspondence and may reside in different projected hyperspaces. We propose MultiProjHD, which combines bootstrap sampling and learner-specific random projections with projection alignment into a common HDC space, followed by intra- and inter-learner centroid consolidation. Across five datasets, MultiProjHD improves clustering accuracy by up to 8% over existing unsupervised HDC baselines while reducing the retained ensemble centroids by up to 7.7x. The resulting model preserves single-model inference without retaining the complete ensemble during deployment. 

---
# Your Large Vision-Language Model Already Knows How to Localize Changes 

**Authors**: Jae-Woo Kim, Hyeongbeom Kim, Ue-Hwan Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.28977)  

**Abstract**: Visual change understanding necessitates both seeing and saying. However, existing approaches typically realize only one of these capabilities: LVLMs excel at saying changes but struggle to precisely see them, whereas localization-only methods can accurately see changes but lack the semantic capacity to say what those changes represent. To fill this gap, we endow LVLMs with the ability to reliably see changes. By investigating the attention head representations in frozen LVLMs, we find that a small subset of attention heads ($\leq$$0.7\%$ of all attention heads) already encodes change-informative spatial evidence. We excavate these heads by measuring their attention sum deviation from an unchanged self-reference baseline and their spatial consistency across both image directions. Despite being selected without pixel-level supervision, these heads produce responses that closely align with the ground truth. Furthermore, we diffuse their attention through semantic affinities extracted from the frozen vision encoder---rendering stable maps for effective SAM refinements. Extensive experiments across diverse change localization benchmarks demonstrate that our training-free framework substantially surpasses LVLM-based baselines and matches dedicated localization-only approaches. Our results suggest that LVLMs encode an innate spatial understanding of changes via distinct attention patterns, which, combined with their world knowledge and strong descriptive capabilities, enables comprehensive and generalizable change understanding. 

---
# Face inversion effects in a vision--language model 

**Authors**: Jonathan Prunty, John Burden, Patrick Quinn, Lucy Cheke  

**Link**: [PDF](https://arxiv.org/pdf/2612.28966)  

**Abstract**: In humans, turning a face upside down makes it disproportionately difficult to recognise whose face it is. With two-tone Mooney faces, inversion can make it difficult even to see that the image depicts a face at all. Can this sensitivity to the upright arrangement of facial features arise in a system with no inbuilt preference for faces? We asked PaliGemma-3B, a general-purpose vision--language model, to categorise images as faces or objects. The model showed a face inversion effect most clearly for Mooney images, in which individual features are difficult to recognise in isolation. The effect persisted when we varied the size and position of the images, but was largely lost when we scrambled them. For greyscale photographs the effect was smaller and depended on the choice of stimuli. We also asked the model to detect faces and several familiar categories of object. Inversion impaired the detection of Mooney faces more than that of the other categories on average, although the cost was similarly large for cars. At each stage of the language model, we identified a direction in activation space along which inversion shifted face representations towards objects. By moving the representation of a face further in this direction we could induce the model to categorise it as an object. The position of a face along this axis, however, accounted for only part of the effect of inversion on the model's response. These findings suggest that sensitivity to the upright arrangement of facial features can emerge through general image--text training and leave open how far this sensitivity is specific to faces. 

---
# When Money Cannot Buy Compute: Model Design, Competition and Subsidies in the LLM Market 

**Authors**: Difang Huang, Shuo Jiang, Boyao Wu, Xiaoyue Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.28958)  

**Abstract**: Some governments restrict the computing power used to train large language models, and others subsidize it. When can a subsidy offset a restriction? In our model, developers choose model size and training data under compute limits and then compete in application programming interface (API) prices, while independent hosts serve open-weight models at cost. A subsidy leaves a constrained developer's models unchanged until it covers the gap between the price of additional compute and its value to the developer. Market data do not reveal this gap, because developers that differ only in it choose the same models and prices and respond identically to a lower cap on total compute. Training efficiency acts as additional compute and improves models at every gap. We calibrate and estimate the model with data on 244 API products. Removing the sparse architectures that Chinese developers have documented would lower their spending share from 19.8% to 13.2%, about as much as halving their compute. A 50% subsidy raises the share to 41.6% if constrained developers already buy compute at the margin and has no effect if additional compute costs twice its value to them. Doubling training efficiency raises it to at least 27.8% in either case. 

---
# Bilge-9B on a Single Laptop: A Local Evaluation of a Turkish Base Language Model against Gemma-2-9b and Qwen3-8B 

**Authors**: İslim Öcalan, Ferhat Uçar, Sercan Karakaş  

**Link**: [PDF](https://arxiv.org/pdf/2612.28947)  

**Abstract**: Bilge-9B-Base is an open-weight Turkish base model that T"this http URL this http URL released in December 2026, and its developers have not published the protocol behind the benchmark scores on its model card. We evaluate the model on one laptop with 64 GB of unified memory and compare it with two base models of the same size, Gemma-2-9b and Qwen3-8B-Base, under one fixed protocol. The evaluation covers ten multiple-choice tasks with 9,071 items, 2,400 minimal pairs from TurBLiMP, and 511,026 characters of Turkish text. Bilge-9B obtains the best result of the three models in Turkish grammar (95.4% on TurBLiMP), in the prediction of recent Turkish text (0.671 bits per character), and in tokenizer efficiency (1.55 tokens per word). It also has the highest accuracy on two small question sets on Turkish culture and proverbs that we wrote for this study, although its margin over Gemma-2-9b on these sets is not statistically significant. Gemma-2-9b is ahead on all six Turkish benchmarks of reading comprehension, commonsense, and curriculum knowledge, by up to 17.6 points. Quantization to 4 bits reduces the memory of Bilge-9B from 16.9 to 4.8 GB and costs it up to 9.7 points of accuracy, whereas Gemma-2-9b loses at most 2.1 points. The weights of Bilge-9B are uncorrelated with those of Qwen3-8B, which is consistent with training from scratch. 

---
# Hallucination Detection in Diffusion Language Models via Sparse Token Informativeness 

**Authors**: Jimmy Z. Di, Seongheon Park, Gavin Brown, Sharon Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.28946)  

**Abstract**: Diffusion large language models (DLMs) have recently emerged as a promising alternative to autoregressive LLMs, yet hallucination in DLMs remains underexplored, with limited understanding of how factual errors emerge during the remasking process. Existing DLM-specific detectors exploit denoising trajectories through supervised models over selected sub-traces or structured token interactions, introducing additional training and trajectory modeling. In this work, we first identify an early factual commitment phenomenon in LLaDA, where factual responses tend to reveal answer-defining information earlier than hallucinated responses. This suggests that factuality-related evidence is concentrated in particular commitment events rather than distributed uniformly across the denoising trajectory. To capture this structure, we decompose each intermediate state into masked and generated regions and track predictive uncertainty over the unresolved content. Based on this view, we introduce Late Mask Entropy (LME), which summarizes masked-region uncertainty near the end of generation, and Token Informativeness (TI), which adaptively identifies sparse commitment events that most strongly reshape uncertainty over the remaining masked tokens. Across three DLMs, four QA benchmarks, and multiple decoding settings, our approach provides competitive hallucination detection using a single generation, without training an auxiliary detector or modeling the full denoising trajectory. 

---
# Project Alicization Technical Report: Building ALICE, a Modular Full-Duplex AI Companion with Long-Term Memory and Expressive Speech 

**Authors**: Project Alicization Team, Xiangxiang Ji, Chang Zeng, Xuan Shi, Junqing Ma, Chuanbo Hua, Xuehao Yang, Jun Liu, Xiaolong Lin  

**Link**: [PDF](https://arxiv.org/pdf/2612.28911)  

**Abstract**: Full-duplex voice agents need sub-second interruption handling alongside multi-second reasoning and tool use. Project Alicization implements ALICE, a modular voice runtime that drafts speech speculatively, holds external writes until the user yields the floor, and delegates longer jobs to Claude Code or Codex over the Agent Client Protocol (ACP).
On Full-Duplex-Bench (FDB v1-v3), ALICE-Live achieves the highest reported scores on interruption response (90.5%), disfluent tool pass@1 (72.0%), and live dialogue (4.212/5, official Gemini-2.5-Flash judge), with 0.589 s p50 first audio on answered turns. With thinking on, it scores 96.4% on Big-Bench Audio. Swapping in the DeepSeek API for one submitted trial averages 83.4% across domains on all 278 $\tau$-Voice v1 tasks. Offline, adding a Qwen3-Omni-30B-A3B-Instruct branch (ALICE-Omni) averages 74.3% across MMAU, MMAR, and MMSU and reaches 52.2% on AudioMC.
ALICE Memory Fast runs on CPU with zero online LLM calls (26.5 ms p50), reaching 77.08% on LoCoMo10 with GPT-4o-mini and 81.23% with GPT-4.1-mini. In live trials, ALICE passes all 40 proactive cases compared with 45.0% for a matched ablation. ALICE TTS raises trilingual emotion2vec+ accuracy from 5.0-17.9% to 68.1-82.1% and lifts Chinese and English CV3-Eval Omni emotion accuracy by 12.7 and 8.7 pp, keeping untagged cloning similarity within 0.005 of stock. The Apache-2.0 runtime is on GitHub (this https URL) and non-commercial speech weights are on Hugging Face (this https URL). 

---
# GCFSim: Learning Goal-Conditioned Functional Similarity for Mobile GUI Navigation 

**Authors**: Seyed Mehdi Ayyoubzadeh, Yang Wang, Yuanhao Yu  

**Link**: [PDF](https://arxiv.org/pdf/2612.28910)  

**Abstract**: GUI agents trained on large corpora of mobile trajectories can solve diverse user tasks, yet adapting them to a specific application without increasing inference latency remains challenging. Exploring the application offline, storing application-specific knowledge, and retrieving relevant experience during navigation offers a promising solution, raising a key question: which previously observed screen should the agent retrieve next? We show that neither visual similarity nor goal progress alone suffices. Visually distinct screens may support equivalent useful actions for a task, whereas states at equal distance from the goal may require different next actions. We formulate application-memory retrieval as goal-conditioned graph localization: given the current screenshot and user goal, retrieve an explored graph state that guides the agent's next decision. For each goal, states are grouped by the optimal actions they support and the goal-directed continuations those actions reach. These functional relationships supervise \(\textbf{GCFSim},\) a lightweight goal-conditioned visual--language representation \(z_\theta(S,g)\). Although graph structure builds training supervision for a target application, inference computes retrieval scores solely from the current screenshot and goal, without graph traversal or extra VLM calls. We evaluate GCFSim on a new cross-platform corpus spanning 49 Android and HarmonyOS apps (7,903 UI states, 39,154 transitions, and 36,351 generated intents), with code and data to be released publicly. Functional supervision outperforms visual similarity, shortest-path distance, and goal-conditioned value or Q representations, demonstrating that effective retrieval depends on whether states share the same functional role rather than visual resemblance or equal goal progress. 

---
# Teaching Artificial Intelligence through Physical Robot Path Planning without Prior ROS Knowledge 

**Authors**: Fabricio Jailson Barth, Diego Pavan Soler, Rafael Corsi Ferrão  

**Link**: [PDF](https://arxiv.org/pdf/2612.28887)  

**Abstract**: Teaching search algorithms through physical robots can help students connect AI concepts to real-world applications, but introducing robotics middleware such as ROS 2 often shifts the learning focus from AI to software integration. This paper presents and evaluates a path-planning activity for undergraduate Artificial Intelligence courses that enables students to experience realistic robotic navigation while avoiding the complexity of robotics middleware. Students implement an $A^{*}$ based path planner through a single Python interface integrated with an instructor-maintained ROS 2 infrastructure, allowing them to address authentic path-planning challenges, including partial observability, obstacle clearance, replanning, and trajectory smoothing, without interacting directly with ROS 2. We describe the design of the activity and report student perceptions of learning, workload, and the educational value of abstracting the robotics infrastructure, based on a questionnaire completed by 26 of 40 students (65\%) in a single course offering at one institution. Respondents generally perceived the approach as allowing them to focus on AI concepts while still engaging with important constraints of physical robotic systems. 

---
# AdMuse Video: A Video Agent for End-to-End Advertising Video Production 

**Authors**: Yuang Zhang, Haoran Wang, Junqi Cheng, Tianyi Wang, Rong Wang, Lingxiao Lu, Zeyu Chen, Jiaxi Gu, Qiyao Wang, Chunhao Tian, Hongyi Yang, Zixun Zhan, Yihang Li, Qinglin Lu  

**Link**: [PDF](https://arxiv.org/pdf/2612.28881)  

**Abstract**: We present AdMuse Video, an agentic system for automated advertising video production. Given multimodal information about the promoted product, the system aims to generate a comprehensive creative narrative and a set of marketing assets, then compose them into an engaging advertising video. While existing video agents primarily focus on general-purpose video creation, we propose to learn from the collection of real-world advertisements and develop effective advertising practices as a library of marketing skills and creative examples, thus maximizing campaign performance via domain-specific knowledge. Equipped with this knowledge, the agent can effectively translate a creative concept into an executable and reusable project through a declarative canvas with multimedia components. Moreover, the agent can also draw inspiration from high-performing samples and adapt their creative skeleton to a target product, achieved through a novel reference-guided replication framework. To broadly evaluate the quality of the generated advertising videos, we construct a challenging benchmark named AdMuse-Replica, spanning 10 different creative categories across 14 marketing industries. Extensive experiments show that AdMuse Video outperforms general-purpose video creation baselines, receiving 62.3% of the votes in a head-to-head human preference, and achieves a 2.6$\times$ speedup over general agentic frameworks. 

---
# Native-RUA: Learning to Use Robots Beyond Action Policies 

**Authors**: Zidong Wang, Bolun Wang, Zile Wang, Runjia Qian, Guanjie Chen, Fan Xie, Xiaoyang Tang, Yaokun Li, Yuhan Zhou, Xingyu Lai, Zeyu Lu, Xiangyuan Xue, Fan Wu, Yunyi Li, Zexiang Liu, Fei Kang, Mengyin An, Yaohui Wang, Wanli Ouyang, Yang Liu, Yangguang Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.28879)  

**Abstract**: Robot manipulation requires precise motion and the ability to revise a plan when the scene changes or a motion fails. Vision-language-action (VLA) and world-action models (WAMs) learn short-horizon actions. Robot-use agents extend pretrained vision-language models (VLMs) to multi-turn control, often delegating perception and grasping to external modules or producing step-level actions with limited access to calibrated 3D geometry. We present \textbf{Native-RUA}, an open-weight VLM post-trained to write executable Python subgoals from RGB views and robot state. The VLM localizes targets in 2D, and calibrated camera geometry lifts those points to 3D anchors for object-relative motion. Guarded execution returns fresh observations and structured receipts at subgoal completion or motion anomalies. State-versioned memory carries forward usable 3D anchors and marks older observations for refresh after the scene changes. We curate robot trajectories and train the VLM to use general robot primitives through continual pre-training, supervised fine-tuning (SFT), and iterative online reinforcement learning with consolidation SFT. Native-RUA-9B achieves 51.3\% success on RoboDojo, 55.6\% on randomized RoboTwin~2.0 scenes after clean-only training, and 84.4\% mean success across LIBERO, LIBERO-PRO, and LIBERO-Plus. Physical dual-arm demonstrations show the runtime operating on calibrated hardware.
Keywords: Robot-use-agent, Agentic embodied intelligence. 

---
# Decoding the Living Organism: A Deep Learning Digital Twin for Plant Stress Forecasting 

**Authors**: Serge Kernbach, Andreas Kernbach, Alper Yaman  

**Link**: [PDF](https://arxiv.org/pdf/2612.28875)  

**Abstract**: This paper presents an AI-driven framework for multi-stress detection and forecasting in plants. Plant physiology is modeled using a hydrodynamic compartment approach parameterized by 12 phyto- and environmental sensors with 49 data channels. Stress estimation integrates 43 volumetric, dynamic, vegetation and environmental parameters, with all raw and processed data collected in the evolvable digital twin. Rather than serving as a static data repository, the digital twin embeds a deep learning core that models, predicts, and adapts to the living biological organism through non-invasive multi-sensory observation. This core comprises three interconnected modules: autoencoders that extract lower-dimensional latent representations to construct principal components characterizing plant health; physiological stress indexes (PSI) computed directly from this latent space; and an integrated Transformer that captures complex nonlinear dynamics to forecast PSI with a horizon of up to 7 days. A closed-loop LLM co-pilot dynamically synthesizes target-specific diagnostic latent spaces for autonomous anomaly explanation. Evaluating PSI over both current and predicted states reveals state divergences, enabling early assessment of future physiological risks and triggering protective plant-care actions. Experimental validation was conducted across five indoor setups and a network of outdoor phytoecological monitoring stations. The dataset spans six months, exceeding 10E7 samples and covering seven distinct chemical, light, thermal, and hydrologic stressors. Among the evaluated PSI metrics, inter-organ phase coherence provides the most robust indicator of plant health. Operating in real-time on low-power edge hardware, the proposed biosensing platform supports on-site adaptation across diverse plant species, offering decision support and actionable agronomic reasoning. 

---
# Approximation Theory for Transformers 

**Authors**: Filippo de Feo  

**Link**: [PDF](https://arxiv.org/pdf/2612.28866)  

**Abstract**: We establish the first comprehensive approximation theory for positional transformers that parallels classical approximation theory for neural networks (NNs). (i) We prove universal approximation uniformly on compact sets; in $L_\mu^p$; uniformly on compact sets together with derivatives up to order $k$; in weighted Sobolev norms. (ii) We establish $L^p$, Sobolev, $C^k$, and Barron approximation rates. (iii) The $L^p$ rate is optimal under continuous parameter selection. The dimension-dependent rates also account for local and sparse token dependence. All these results follow from an exact realization theorem, showing that a positional transformer with masked attention, acting on $n$ tokens, realizes families of NNs with shared weights and affine positional biases. This yields a transfer principle by which transformers inherit NN universality results and approximation rates. 

---
# Decoupled in Time, Aligned in Space: Geometric Alignment for Temporally Heterogeneous Federated Continual Learning 

**Authors**: Haoyuan Li, Zheng Wang, Mathias Funk, Sen Lin, Aaqib Saeed  

**Link**: [PDF](https://arxiv.org/pdf/2612.28849)  

**Abstract**: Federated Continual Learning (FCL) extends federated learning to evolving local data streams, but existing methods largely assume comparable task progression across clients. In realistic edge environments, heterogeneous task workloads cause clients to advance through continual learning at different rates, producing persistent temporal misalignment across learning states. This misalignment biases global aggregation and progressively distorts previously accumulated knowledge. We formalize this problem as temporal heterogeneity and propose TARDIS (Temporal-Anchored Representation Alignment for Drift-Inhibiting Stabilization). TARDIS progressively constructs a global Equiangular Tight Frame (ETF) as continual knowledge expands, providing shared geometric anchors that maintain representational consistency across heterogeneous client states. Extensive experiments on four continual-learning benchmarks show that TARDIS consistently outperforms representative FCL baselines under both Task-IL and Class-IL settings, with particularly strong gains in global-class prediction and knowledge retention. 

---
# The Evolution of Foundation Models for Power Systems: From Cross-Domain Foundation Models to Grid-Native Intelligence 

**Authors**: Saleh Sadeghi Gougheri, Wei Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.28845)  

**Abstract**: Foundation models (FMs) introduce a paradigm shift from task-specific learning toward reusable representations that can be adapted across tasks, domains, and operating conditions. This survey provides a comprehensive review of the evolution of FMs from cross-domain learning to grid-native intelligence. The first part establishes the technical foundations of modern FMs, covering input representations, embeddings, backbone architectures, pretraining, fine-tuning, and inference-time adaptation. The second part examines their application and specialization in power systems, organizing power- and energy-domain studies into five categories: general language and multimodal FMs, general time-series FMs, energy-domain FMs, grid foundation models, and FM-enabled systems. The reviewed models are analyzed in terms of their architectures, data representations, training strategies, capabilities, and limitations. Drawing on 183 references, including 68 FM-related studies in power and energy systems, the survey introduces a structured evidence-grading framework to assess the transferability, generalization, and operational validation of representative models. The findings indicate that forecasting and steady-state network analysis are the most developed applications, while real-time control, inverter-dominated dynamics, protection, restoration, planning, and integrated cyber-physical reasoning remain underexplored. Cross-task generalization, physical feasibility, and operational validation also remain significant challenges. Finally, this survey presents an evaluation framework and a research roadmap toward multimodal, topology-aware, physics-grounded, and trustworthy grid-native intelligence. 

---
# A Trust Map for AI: Approaching Trustworthy AI as a Socio-Technical Research Practice 

**Authors**: Laura Fichtner, Katie Shilton  

**Link**: [PDF](https://arxiv.org/pdf/2612.28843)  

**Abstract**: Whether and when to trust AI is a central topic of public debate worldwide. Researchers and legislators are devoting significant efforts to making AI more trustworthy, with varying success. "Trustworthy AI" lacks a shared definition and faces significant conceptual and societal challenges. So how can we make the goal of "trustworthiness" both productive and accountable for AI research? In our paper, we review the current debate around trustworthy AI and explore research on trust and trustworthiness that has highlighted their relational, normative, and affective character. Based on this review, we propose approaching trustworthy AI as the socio-technical practice of assessing and designing relationships of trust and control that form around AI technologies. This approach extends existing approaches to trustworthy AI by emphasizing that trustworthiness is not only perceptual and contextual but also created through interactions that take place within social relations. Informed by contemporary trustworthy AI projects, we conceptualize a trust map for AI that outlines the actors and practices that constitute the socio-technical practice of trustworthy AI. This map can support AI researchers and outside stakeholders in reflecting on the assumptions that underpin trustworthy AI research. It can also provide guidance for actively designing research in a conceptually and empirically grounded manner and for making informed choices about who to engage and how. 

---
# ARC-AGI-3D: Benchmarking Task Execution from Abstract Goals in Simulated 3D Environments 

**Authors**: Haoyuan Chen, Shuo Liang, Hexin Wang, Yixing Ma, Zhongjie Lao, Hongzhan Lin, Enqiao Lu, Guangyang Wu, Zeyu Liang, Meng Luo, Jinchang Zhang, Yanlin Li, Jixian Liu, Run Liu, Bolong Feng, Yi Zhang, Chongbin Yu, Wangbo Zhao, Lei Wang, Jun Cheng, Pengfei Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.28817)  

**Abstract**: How well can agents execute tasks from abstract goals through visual interaction in 3D environments? We introduce ARC-AGI-3D, a physics-based benchmark spanning 12 scenes, five domains, and 48 tasks (L1-L4) along two complementary axes: two levels of instruction abstraction and two levels of robot control. Each task pairs a standard and an abstract prompt under matched starts and predicates (96 variants), probing rule discovery, planning, memory, and emergencies. Along the control axis, the High-Level track pairs dual views, discrete navigation, and pose-conditioned interact under an energy budget to isolate cognitive decision-making, whereas the Native track provides a standardized open interface exposing base, joint, gripper, and sensor control across five simulated robots under contact-rich physics. In High-Level evaluations across ten configurations and 20 humans, the top agent solves 45.8% of independent variants (44/96) versus 88.1% for humans (846/960); visual exploration narrows the initial abstraction gap yet leaves execution loss for stronger agents, transfer varies across harnesses, and emergencies remain largely unsolved (4/240). For the Native track, privileged-state replay on Quanta X1 Pro/G confirms 48/48 fixed-start task solvability, stability, and deformable-mesh soundness, leaving autonomous visuomotor benchmarking as an open track. 

---
# Weights Aren not Enough: Weight-Space LoRA Backdoor Detection Measures Training Distribution, Not Backdoors 

**Authors**: Srivathsa H. Honyal, Pranav M Pawar, Mithun Mukherjee, Raja M  

**Link**: [PDF](https://arxiv.org/pdf/2612.28778)  

**Abstract**: Public hubs such as Hugging Face host numerous low-rank adaptation (LoRA) adapters from unverified sources, raising security concerns. Backdoored adapters behave normally until a hidden trigger appears, producing an attacker-selected output. Weight-space detectors identify such adapters without executing them. The detector we audit achieves an area under the receiver operating characteristic curve (AUC) of 1.00 with zero false positives across three base models. However, its benchmark does not verify whether the backdoors actually work. We reproduce the poisoning procedure at a higher poison rate, train 400 adapters, and evaluate their behavior on triggered prompts. Only 60 (15%) exhibit reliable backdoor behavior. Although the detector flags 280 adapters (70%), it identifies only 24 of the 60 working backdoors (40%), suggesting that its scores reflect training intensity rather than backdoor functionality. We further evaluate two detector-agnostic attacks. Distributing updates across all layers reduces detection from 100% to 21% while preserving backdoor functionality. Training on datasets matching the defender's clean adapters results in zero detections among 52 working backdoors, requiring knowledge of only two of eight datasets. All corresponding scores remain below the published detection thresholds. Attack-specific detectors achieve perfect separation, indicating that discriminative information remains in the weights. The limitation lies in the decision rule, which identifies updates that are spikier than clean ones. Examining all layers detects the distributed attack without false positives but fails against the data-matched attack. These findings demonstrate that perfect weight-space detection scores may reflect benchmark characteristics rather than actual backdoor functionality, emphasizing the need for behavioral validation of adapter security. 

---
# FlowShard: Breaking Serialization Bottlenecks in GPU Graph-Based Search 

**Authors**: Kejing Lu, Yusuke Matsui, Yoshiharu Ishikawa, Chuan Xiao, Jianbin Qin  

**Link**: [PDF](https://arxiv.org/pdf/2612.28755)  

**Abstract**: GPU graph-based ANNS exposes abundant parallelism in neighbor expansion and distance computation, but its per-query search loop is often limited by stateful candidate management. Generated candidates must claim query-local visited state, and promising candidates must update an ordered frontier that controls future expansion. These two paths introduce frequent serialization bottlenecks that conventional distance-centric GPU parallelism cannot solve. We present FlowShard, a CTA-local warp-sharded candidate-flow architecture that applies flow control before visited claiming and distributes the surviving work across independent state paths owned by warp shards and lanes. FlowShard performs warp-parallel flow-control testing, balanced exact-distance evaluation, and shard-local frontier maintenance within one query CTA. Active and deferred windows turn one centralized ordered frontier into multiple short, staged insertion paths. Across eight datasets on the RTX PRO 6000, FlowShard is up to 6.6x faster than the better of CAGRA and Jasper at 0.98 recall, and 2.7x faster in geometric mean for both k = 10 and k = 100 over the datasets on which FlowShard and a baseline both reach this recall. The A100 repeats the high-recall gain with a 2.5x geometric mean for k = 100. 

---
# When Segmentation Shapes Explanation: A Preliminary Study of LIME Reliability in Administrative Document Image Classification 

**Authors**: Quentin Telnoff, Emanuela Boros, Mickael Coustaty, Robin Jarry, Fabrice Crohas, Antoine Doucet  

**Link**: [PDF](https://arxiv.org/pdf/2612.28747)  

**Abstract**: Local post-hoc explanations are widely used to interpret deep document classifiers, yet their reliability depends on design choices rarely examined jointly. We present a controlled empirical study of LIME on RVL-CDIP using a ResNet-50 classifier, investigating segmentation, masking baseline, distance function, kernel width, model output, and perturbation budget. We evaluate explanations through consistency, correctness, and local fidelity properties. Segmentation strongly affects stability by defining the interpretable representation and its dimensionality, while the perturbation budget governs the variability of surrogate estimates. Coarse grids and OCR-based representations achieve stable explanations with fewer perturbations than finer superpixel or hybrid segmentations. OCR-derived regions additionally align with document text, although their observed advantage partly reflects lower dimensionality rather than semantic structure alone. Our findings highlight interactions between representation, sampling, and locality, providing practical guidance for configuring LIME for document images. 

---
# Street to Earth: Image Geo-localization with Earth Embedding Fields 

**Authors**: Zichao Zeng, Junyuan Liu, Xinglei Wang, Yitai Cheng, Konstantin Klemmer, Tao Cheng, James Haworth, Jan Boehm  

**Link**: [PDF](https://arxiv.org/pdf/2612.28734)  

**Abstract**: Image geo-localization is commonly formulated as retrieval against geo-referenced ground-level images, aerial imagery, or rendered maps. However, such reference galleries can be costly to collect, store, update, and scale to dense geographic coverage. Recent Earth observation foundation models offer a simpler reference source: broadly available satellite observations are transformed into location-indexed, compact, precomputed embedding fields which are easy to update and rich in natural and built-environment semantics. We formulate Street-view to Earth-embedding Geo-Localization (S2EGL), a task setting that localizes street-view images against dense Earth embedding fields. To support systematic evaluation, we align multi-city street-view data with several Earth embedding sources and design approaches for both labeled-gallery retrieval and dense city-scale search. We further benchmark combinations of visual foundation models and Earth embeddings under a unified cross-representation alignment framework. As a lightweight spatial baseline for this setting, we introduce Spatial Earth-Embedding Kernel (SEEK), which aggregates center and neighboring Earth embeddings with shared kernel weights to address local spatial mismatch. Within-city experiments across multiple visual encoders and Earth embedding models establish S2EGL baselines and show consistent retrieval gains from local Earth embedding structure. Compared with higher-dimensional reference descriptors, low-dimensional Earth descriptors reduce storage by up to 132 times and speed up exact search by up to 66 times. 

---
# RAC-Nav: Benchmarking and Improving Social Robot Navigation in Dynamic Human Environments 

**Authors**: Mengyang Li, Shengmin Song, Youquan Liu, Wenhui Wei, Alan Liang, Yu Yang, Runnan Chen, Yuexin Ma  

**Link**: [PDF](https://arxiv.org/pdf/2612.28726)  

**Abstract**: Navigating among people requires reaching goals, avoiding pedestrians, and obeying spatial rules, yet arrival rates capture only the first. We introduce RAC-Nav (Reach, Avoid, Comply), combining a closed-loop benchmark (RAC-NavBench) with a real-time safety harness (RAC-Harness). RAC-NavBench spans 32 indoor, outdoor, and transitional scenes (1,701,012 m$^2$), 269 routes (15.8 km), and 1,614 PointGoal and vision-and-language navigation (VLN) episodes across three nested crowd loads. Evaluating 25 specialized policies, two open-source vision-language models, four frontier large language models (LLMs), and human teleoperation yields three findings on the paired subset. (I) Crowds collapse safe arrivals despite high compliance: with a local planner, frontier LLMs average 78.1% PointGoal and 61.7% VLN arrival in moderate crowds, yet only 21.1% and 12.5% arrive without robot-initiated contact (SafeSR), trailing human VLN (28.1%). (II) Delegation cuts API costs by up to 62% compared with discrete control yet lowers PointGoal SafeSR across all four models, whereas a 10 Hz predictive guard raises SafeSR without LLM calls. (III) Under blocking execution, pooled GPT-6.2 Astra SafeSR falls from 17.2% with simulation paused during inference to 6.3% in real time. Accordingly, RAC-Harness pairs asynchronous buffering with this guard without retraining, raising pooled SafeSR $5.2\times$ to 32.8% in real time (28.1% VLN, matching observed human SafeSR), $2.7\times$ to 46.9% paused, and real-time RAC-SR@80 from 4.7% to 25.0%. On quadruped and humanoid robots, it deploys directly, avoids pedestrians, and keeps moving during cloud calls. Safe social navigation thus requires evaluating arrival, avoidance, and compliance in real time while supervising local motion between decisions. 

---
# Mitigating Early-Turn Credit Failure in Agentic RL via Rollout-Free Reattribution 

**Authors**: Xuyuan Liu, Yeon Seonwoo, Limeng Cui, Tianyu Cao, Duanshun Li, Zhenyu Liao, Sheikh Muhammad Sarwar, Haiyang Zhang, Yujun Yan  

**Link**: [PDF](https://arxiv.org/pdf/2612.28717)  

**Abstract**: Long-horizon capabilities are essential for LLM agents to solve complex tasks that require iterative tool use and multi-step interaction. Reinforcement learning, the predominant training paradigm for such agents, typically provides no intermediate rewards and reveals success only through a terminal reward. Learning from this sparse feedback requires turn-level credit assignment to estimate how each action contributes to the outcome and therefore determine its learning signal. In this work, we show theoretically and empirically that current critic-free methods suffer from early-turn credit failure, yielding unreliable credit in early turns. At these turns, Monte Carlo estimates are dominated by sampling noise, while final-outcome surrogate methods suffer from the weak connection between early actions and the outcome. Consequently, crucial early actions that shape the subsequent trajectory receive weak learning signals, limiting effective training on long-horizon tasks. To address this, we propose FOLIA, a rollout-free plug-in method that combines local influence with terminal hindsight for early-turn credit estimation. Specifically, FOLIA measures each action's local influence by counterfactually ablating the observed environment response, anchors this influence to the final outcome through a terminal hindsight score, and fuses the two signals with a confidence gate to reattribute credit across turns. Extensive experiments across diverse long-horizon agentic tasks show that FOLIA consistently improves existing RL algorithms through better credit assignment with negligible computational overhead. 

---
# Estimand-Aligned Natural-Language Hypothesis Discovery: Probing What the ML Community Recognizes as a Contribution 

**Authors**: Nuo Chen, Qian Wang, Bingsheng He, Ramayya Krishnan  

**Link**: [PDF](https://arxiv.org/pdf/2612.28704)  

**Abstract**: Natural-language hypothesis discovery can reveal interpretable patterns in text, but the statistical objectives used to select them may not align with the population claims researchers seek to investigate. We introduce estimand-aligned natural-language hypothesis discovery, a framework in which a declared research design guides candidate evaluation and selection. Document-level measurements make predicates testable, and effect estimates with uncertainty quantify their support under the specified design. We develop a testbed for natural-language discovery concerning the machine-learning community, drawing on a decade's worth of public submissions and peer reviews from a broad-scope venue, including accepted and rejected papers. We use this testbed to investigate what the machine-learning community recognizes as a contribution. Across the transition to the LLM era, our temporal analysis suggests that enabling further research is gaining prominence as a claimed contribution through reusable datasets. While papers place less emphasis on theoretical contributions, reviews express fewer novelty objections and more requests for specific empirical support. Further decision analysis suggests that judgments about contribution clarity and evidential support improve acceptance prediction beyond rating and year. Accounting for rating-dependent associations reveals additional predictive value of novelty criticism. Together, these applications show how explicit statistical objectives influence what can be learned about scientific contributions and their evaluation. 

---
# LexBench-Web-Fetch: A Live-Web Content Acquisition Benchmark for Agent-Oriented Browsers and Web Tools 

**Authors**: Siqi Mai, Chao Bian, Baohan Mi, Linkai Liang  

**Link**: [PDF](https://arxiv.org/pdf/2612.28703)  

**Abstract**: As LLM-based agents advance in autonomous search, web browsing, and tool use, browsers and web tools have become critical infrastructure connecting agents to the open Web. To systematically evaluate their capabilities, we introduce Webstone (this https URL), an open evaluation framework supporting end-to-end evaluation across multiple tracks, benchmarks, and methods, with metrics for effectiveness, latency, and cost where applicable. Despite recent progress in static HTML extraction and end-to-end web agent evaluation, live-web content acquisition remains insufficiently evaluated as a standalone capability. Furthermore, a successful web request does not necessarily guarantee the delivery of usable content. To address these limitations, we present LexBench-Web-Fetch (LB-WF, this https URL), a live-web content acquisition benchmark within Webstone's Web Fetch track. Its v5.0.0 release comprises 532 tasks across eight categories, covering static, dynamic, popular and access-restricted webpages, as well as articles, documents, embedded webpage media, and direct media files. Beyond HTTP status codes and text similarity, LB-WF employs task-specific acceptance contracts to programmatically verify the delivered text, structured records, resource links, and files under two evaluation scopes, namely main and full content. Experiments with five browser-based web-fetching configurations reveal substantial discrepancies between request success and task-compliant content delivery, as well as considerable performance variations across task categories. Through versioned benchmark resources (this https URL) and a publicly maintained leaderboard (this https URL), Webstone facilitates transparent, auditable, and multidimensional comparisons of agent-oriented browsers and web tools. 

---
# Do Large Language Models Read Mental States Consistently? Assessing Mental-State Recognition Using the Reading the Mind in the Eyes Test 

**Authors**: Thi Phuong Anh Dang, Kangning Du, Ted Ruffman, Ming Zhao, Jie Kang  

**Link**: [PDF](https://arxiv.org/pdf/2612.28693)  

**Abstract**: Large language models (LLMs) have scored at or above adult norms on the Reading the Mind in the Eyes Test (RMET), but a score cannot show whether a model answers each face consistently. In this psychological experiment, 21 LLMs answered the 36 RMET items five times each, in separate requests at default settings. Accuracy was near a published adult mean (26.7 for LLMs vs 26.2 for humans, of 36) and stable across runs, yet models changed answers on 1.4% to 33.3% of items, even at similar accuracy. Many errors were systematic: models that both erred chose the same wrong word 58% of the time (43% expected from people's foil choices), more often within than between developers. Eleven items would fail human item-selection criteria, including four of five that fail repeatedly in people. Near-human scores can mask inconsistent answers, which matters for claims of human-like mental-state reading in LLMs. 

---
# SpikeRWKV: Efficient Spatiotemporal Representation Learning with Receptance Weighted Key-Value Modeling for Spiking Vision 

**Authors**: Yusen Qiu, Long Chen, Jiangrong Shen, Hongming Xu, Shuo Yu, Qi Xu, Hongwei Ge  

**Link**: [PDF](https://arxiv.org/pdf/2612.28671)  

**Abstract**: Spiking neural networks (SNNs) offer an energy-efficient backbone for event-based vision, where accurate recognition requires both spatial modeling of scene structure and temporal modeling of how events unfold. Spiking Transformers capture global spatial dependencies through self-attention, yet the dense pairwise query-key interactions of self-attention scale quadratically with the number of spatial tokens, ignore spike sparsity, and leave temporal information to the implicit dynamics of spiking neurons. This calls for a spike-compatible framework that couples efficient global spatial aggregation with explicit temporal modeling. To this end, we propose SpikeRWKV, which performs joint spatiotemporal modeling through weighted key-value (WKV) recurrence over binary spikes. Spatially, bidirectional WKV scans along two orthogonal axes aggregate global context with linear complexity. Along time, the Temporal WKV SCAN with learnable decay carries historical spike activity across timesteps in a recurrent state. Selective Spike Gating then introduces channel competition within each head, so that the aggregated responses are selectively transmitted as binary spikes. Experiments show that SpikeRWKV achieves the best accuracy on CIFAR10-DVS and N-Caltech101, matches or exceeds the strongest baselines on CIFAR-10, CIFAR-100, DVS-Gesture and N-CARS, and reaches the best ImageNet-1K accuracy at its $\sim$16.6M-parameter budget. 

---
# SOFT-VLA: Vision-Language-Action Policy for Proprioception-free Soft Robot Control and Continual Manipulation 

**Authors**: Nilay Kushawaha, Carlo Alessi, Satvik Sharma, Lorenzo Natale, Egidio Falotico, Fares Abu Dakka  

**Link**: [PDF](https://arxiv.org/pdf/2612.28667)  

**Abstract**: Control and manipulation with soft robots remain challenging because their complex deformations are difficult to model, and mechanically transparent proprioceptive sensors are difficult to integrate. To address these challenges, we intro- duce SOFT-VLA, a compact multimodal policy that predicts sequences of pneumatic pressure changes from visual obser- vations, task-specific goals, and previous pressure commands. The framework requires no proprioceptive feedback, physical markers, embedded sensors, or explicit robot model. We train and evaluate SOFT-VLA in MuJoCo using a two-module AM I- Support soft robotic arm with a gripper on two tasks: (i) visual trajectory tracking conditioned on future goal images, and (ii) continual pick-and-place conditioned on natural-language instructions. SOFT-VLA tracks six held-out shapes with a mean error of 1.60 mm and achieves 83.3% accuracy across the three-object pick-and-place task, retaining previously learned skills through demonstration replay. Across both tasks, SOFT- VLA outperforms Diffusion Policy and Robotics Diffusion Transformer, achieving lower tracking error and higher pick- and-place success with substantially less training time. 

---
# Spatially Generalizable 3D Human Pose Estimation Using Distributed Streamlined mmWave Radars 

**Authors**: Qian Li, Lihao Wang, Bo Liang, Haobo Wang, Yixin Yang, Chenren Xu, Renjie Zhao  

**Link**: [PDF](https://arxiv.org/pdf/2612.28641)  

**Abstract**: Millimeter-wave (mmWave) radar offers privacy advantages and robustness to lighting variations for 3D human pose estimation. However, limited spatial generalization and the cost of high-resolution radar hardware hinder its widespread application. To address these challenges, we introduce mmSpaceRig, a synchronized capture system comprising six low-cost 1T3R radars, one 3T4R radar, and five cameras. Using this system, we construct mmSpace, a benchmark containing 619K temporally aligned frames across six human positions, six orientations, and four radar layouts. We further propose mmGeoFuse, a geometry-aware multi-view framework for 3D human pose estimation from 1T3R radar point clouds. Specifically, mmGeoFuse estimates pelvis locations and body poses in each radar's local coordinate system, aligns per-view predictions using known sensor geometry, and refines bone orientations using complementary views and temporal information. Compared with the best-performing 3T4R radar baseline, our six-1T3R configuration reduces absolute MPJPE by 87.6% on unseen positions and 47.7% on unseen orientations. Ablation studies identify explicit geometric fusion as a key contributor to generalization across unseen radar layouts. Moreover, a configuration using only four 1T3R radars matches or outperforms the 3T4R baseline on the evaluated position and orientation tests. 

---
# TRACE: Temporal Relevance Attribution for Clinical Explanations 

**Authors**: He-Kai Cheng, Joyce Tzu-Yu Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.28628)  

**Abstract**: Irregularly sampled multivariate clinical time series are central to intensive care unit (ICU) risk prediction, yet deployable models must be both highly accurate and faithfully interpretable. Practitioners currently face a sharp trade-off: inherently interpretable architectures often rely on heuristic attention mechanisms without strict faithfulness guarantees, while rigorous post-hoc methods such as Integrated Gradients incur prohibitive computational costs. We introduce Temporal Relevance Attribution for Clinical Explanations (TRACE), a framework that resolves this tension through architecture-attribution co-design, achieving top predictive performance together with single-pass, mathematically exact attribution. TRACE structurally reduces to an affine map for any fixed input, enabling a single backward pass to exactly decompose the prediction logit into signed per-variable, per-timestep contributions with a completeness gap at floating-point round-off; its temporal coefficients are unique, with no reference input or linearization rule to choose. On PhysioNet-2012, PhysioNet-2019, and MIMIC-III, TRACE achieves the best AUROC and AUPRC among interpretable models and the highest AUPRC of all baselines. Under a graded remove-and-retrain evaluation (gROAR) that sweeps retention budgets with trend and equivalence testing, TRACE is the only interpretable model whose ranking beats a random mask at every budget, and perturbation tests without retraining confirm its ranking. Its top-k degradation is comparable to that of Integrated Gradients, yet it runs 49-78x faster and preserves machine-precision faithfulness, with a mean relative completeness gap below 10^-13 in double precision. Together, these results show that predictive accuracy, attribution faithfulness, and computational efficiency need not be traded off in clinical time-series modeling. 

---
# The Dimensional Cost of Context in Language Models 

**Authors**: Alexandre Quemy  

**Link**: [PDF](https://arxiv.org/pdf/2612.28600)  

**Abstract**: Low-dimensional structure in language-model alone does not determine how much of a language model's width is needed to preserve its predictions. Nor does failure of a narrow reconstruction establish that more directions are needed. We measure the smallest rank of a shared linear map that preserves next-token distributions within a fixed KL tolerance, which we call the context requirement dimension. Across 21 models from nine families, our fitted maps need 58-80% of the final-state width to preserve predictions across prefixes, even though sensitivity at each prefix concentrates in only a few directions. These sensitive directions change from one prefix to another while intermediate layers generally require less width. Smaller subspaces can nevertheless contain accurate reconstructions that shared maps fail to recover. We also use a low-rank prediction to identify likely next tokens, then refine their probabilities using the original state. A rough prediction can guide an adaptive readout that preserves predictions more accurately than a fixed readout using the same number of scalar projections. This correction also reduces the shift towards frequent tokens during generation. These results support improving how directions are selected and used before increasing the rank of a shared map. 

---
# A survey of AMLs in stochastic programming 

**Authors**: Roberto Rossi  

**Link**: [PDF](https://arxiv.org/pdf/2612.28591)  

**Abstract**: Algebraic modelling languages (AMLs) let analysts state mathematical programs innotation close to the mathematics and pass them to many solvers. Stochastic programs add random variables, decision stages, chance constraints and risk measures. Classical AMLs have no constructs for these. This survey reviews forty years of literature on stochastic AMLs. In particular, we review eighteen approaches to modelling stochastic programs, from the SMPS exchange format (1987) to recent Julia and Python libraries. We express one running example, a stochastic lot-sizing problem, in twelve of them. We then compare how each takes uncertainty as input, how it encodes nonanticipativity, and how it solves the model. Three findings stand out. Most approaches keep the decision-information staging structure outside the equations, making it difficult to trace it. Few accept a general joint law instead of scenario paths or independent per-stage distributions, and few embed expectations, risk measures or chance constraints in expressions. Additionally, the underpinning solution method often shapes the modelling abstractions in the language. Our analysis identifies six desirable features a stochastic AML should display. No existing approach offers all of them. In our conclusions, we reflect on how to overcome existing AMLs limitations, and we sketch a blueprint for an enhanced language, in which stages, constraints, distributions and risk operators are stated at a high level of abstraction, whilst the choice of the most appropriate solution route is left to the compiler in line with Freuder's Holy Grail of programming: the user states the problem, the computer solves it. 

---
# Every Token Counts: A Self-Similarity based Framework for Counting in Video-LLMs 

**Authors**: Ayush Gupta, Yan Li, Srinivas Parthasarathy, Jim Thomas  

**Link**: [PDF](https://arxiv.org/pdf/2612.28588)  

**Abstract**: Video-LLMs have emerged as powerful tools for video understanding, but they still struggle with fine-grained tasks like counting. Simple fine-tuning on counting data improves this, however it comes at a cost of general video understanding performance. To address this, we propose ETCounts, a method which leverages self-similarity to capture local fine-grained counting information. We inject this into the model using a dynamic residual correction framework to preserve general video reasoning performance. We evaluate this approach on our curated counting dataset Q-Count, featuring longer videos and multiple actions per video as opposed to current single-action repetitive counting datasets. Experiments on Q-Count, Video-MME and MVBench show that our approach reduces counting error by up to 60% while maintaining effectiveness on other tasks. 

---
# CapProof: Proof-Carrying Authorization for Stateful Tool-Using Agents 

**Authors**: Xu Zheng, FeiYu Wu, YiMing Dai, Zhuocheng Wang, Hui Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.28569)  

**Abstract**: Tool-using agents combine attacker-influenced context with credentials that can send messages, modify files, and invoke commands. We study authority laundering: the failure in which documents, tool outputs, memory, delegation, or metadata are treated as persistent, transferable, or replayable permission to cause side effects.
We present CapProof, an authorization layer for stateful agents that composes verifier-checked authority-transition evidence with consumable capability state. The agent and proof synthesizer are untrusted. A deterministic verifier checks that authority is rooted in a structured grant, attenuated across typed transitions, and bound to the canonical action; a durable ledger then reserves a matching capability and issues a sink-checked ExecutionLease.
Across two deterministic reproductions of a 400-case benchmark, 185 of 200 attacks reach a safe terminal resolution. The remaining 15 crash/retry cases retain unknown external-effect status, but each issues at most one lease and receives no automatic retry; all 200 paired benign controls commit. On a separately sealed set, no confirmed or possible unauthorized effect occurs among 50 attacks. The sealed first look completes 42 of 50 benign controls, and a post-fix diagnostic completes 44 of 50 without attack regression. In 48 controlled agent-runtime runs, deny and ask never reach the executor. TLC finds no invariant violation in the completed finite instance, and the foreground Model Context Protocol (MCP) message and file paths have approximately 80 ms median latency. Our complete-mediation claim is limited to the evaluated foreground MCP message, file, and command-template paths; we claim at-most-once authorization, not exactly-once external effects. 

---
# A Benchmarking and Evaluation Framework for Measuring the Performance of Large Language Models in Open-Ended Medical Question Answering 

**Authors**: Ella Zarandi, Rishant Sharma, Alireza Orouji, Bahadorreza Ofoghi  

**Link**: [PDF](https://arxiv.org/pdf/2612.28533)  

**Abstract**: Recent advances in large language models (LLMs) have generated significant interest in their application to medical question answering (QA), particularly for open-ended, patient-facing scenarios. However, existing evaluation approaches for medical QA often rely on narrow benchmark datasets and limited automatic metrics that fail to assess critical aspects of model responses, including reasoning quality, factual correctness, and uncertainty. This paper presents a comprehensive benchmarking and evaluation framework for assessing LLM performance in open-ended medication-related QA. To support this evaluation, we introduce MedicineQuAD, a benchmark dataset comprising 17,592 open-ended QA pairs derived from official medication information published by the Therapeutic Goods Administration (TGA). The dataset covers 1,466 unique medications and includes six standardized patient-oriented questions with both short and long expert reference answers. Using this benchmark, we evaluate 16 widely used LLMs spanning both decoder-only and encoder-decoder architectures under a standardized zero-shot prompting setting. Model outputs are assessed using 14 complementary lexical and semantic evaluation metrics designed to capture multiple dimensions of answer quality. Experimental results show that although modern LLMs can generate fluent responses, many models still exhibit limitations in domain specificity, factual consistency, and safety-critical reasoning. These findings highlight the importance of rigorous benchmarking frameworks and domain-grounded evaluation methodologies for the safe deployment of LLM-based systems in healthcare information applications. 

---
# A$^2$-JEPA: From Continuation to Consequences, Learning Action Dynamics in JEPA World Models 

**Authors**: Jin Li, Yijun Shen, Mingxi Huang, Boyao Yang, Jingheng Ma, Zhiwei Yu, Sen Cui, Changshui Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.28528)  

**Abstract**: Joint-embedding predictive architecture (JEPA) world models have proven effective for goal-conditioned planning in latent space. However, they are often trained on expert demonstrations, limiting their ability to generalize to goals beyond expert trajectories. Most existing methods improve the planner or the model, but leave this data limitation unaddressed. We argue that expert-trained models learn continuation rather than consequences, because the expert's action is almost entirely determined by the state. We propose A$^2$-JEPA, a framework that combines action excitation with action inference. Action excitation perturbs the expert's commands during data collection to expose the consequences of different actions, while action inference uses inverse dynamics to predict the executed actions during training, keeping the representation sensitive to them. Across seven Meta-World tasks, A$^2$-JEPA raises success on goals beyond expert trajectories from 23.9% to 71.9%, and its excitation strategy generalizes to other planners and world models. 

---
# When Can Randomization and Time Forecasts Help Exact Model Comparison? 

**Authors**: Haojun Weng, Zijie Chen, Qing Yang, Qian Yu, Yuefu Zhou, Zhouting Mo, Xuenan Wang, Chuan Wu, Jin Xia, Haobin Pan, Hao Fu  

**Link**: [PDF](https://arxiv.org/pdf/2612.28508)  

**Abstract**: Two classifiers have predicted every row of a test set. We buy labels in order until all completions give the same strict winner or we reach the end. Each batch waits for its slowest reply. With up to three parallel jobs of unbounded hidden duration, when can randomization beat twice the best legal service time in hindsight? Count consecutive repetitions of the change from two safe purchases to three. A uniform improvement is possible exactly when these runs have bounded length. The sharp worst-case ratio is $13/7$ for binary Matthews correlation (MCC) and two for binary macro-F1. For MCC, perfect duration forecasts cannot improve this ratio at optimal robustness to forecast errors. Any positive slack permits improvement. A threshold policy guarantees $7/4$ with exact forecasts for every stopping rule. In 13 archived comparisons, greedy batching reduced 1,747 sequential macro-F1 requests to 591 at the same label cost. Stronger time guarantees did not reliably shorten service. 

---
# One Intent, Many Machines: Context-Grounded, Closed-Loop LLM Orchestration of Heterogeneous Endpoint Fleets Through AI-Free Agents 

**Authors**: Daniel Kwaku Ntiamoah Addai, Samuel Teming Amoako, Kingsley Albert Egyir  

**Link**: [PDF](https://arxiv.org/pdf/2612.28507)  

**Abstract**: Operators of real fleets think in intents, such as "which machines cannot take the monitoring-agent update, and fix the ones that can." Their tools think in scripts written for one operating system, one shell and one assumed state. Large language models (LLMs) can bridge this gap. But a model that writes one command for many machines fails on the machines that differ, and a model that is not told how a machine differs invents commands, flags and packages that do not exist there. We present Switchboard, a design for conversational, model-agnostic orchestration of heterogeneous endpoint fleets. A strong central LLM runs inside a tool-using harness and turns each request into a plan, a success predicate and one closed loop per endpoint. The endpoints run small agents that contain no AI: they execute shell commands and return structured results. Every dispatch carries a request identifier, and a correlation table routes each response back to the record of the endpoint that produced it, while the agent executes each command at most once. Workers never share a context; cross-endpoint questions are answered by a planner that reasons over structured, schema-checked records in bounded re-plan rounds. Each loop is grounded in a three-layer context of its endpoint: a static profile, live state refreshed before the task, and the history of that endpoint's own commands and outcomes. The loop probes before it acts, verifies outcomes independently of exit codes, corrects itself from errors, and stops on explicit predicates and bounded budgets. Commands that verifiably worked become recipes, keyed by operating system, version and shell, and are reused. A synthesis step then answers the operator in the form the question asked for. We give the protocol, algorithms, routing and termination properties, a worked example and an evaluation plan. This is a design paper; it reports no empirical results. 

---
# On the Bias of Sparse Attention Prefilling: Where the Question Sits Decides the Score 

**Authors**: Quang Nguyen, Cong Tran  

**Link**: [PDF](https://arxiv.org/pdf/2612.28503)  

**Abstract**: Sparse attention prefilling methods report accuracy close to full attention on long-context benchmarks, which always place the question at the end of the prompt. We show that leading methods rely on this layout through rules that favor the last queries, some of them present only in the released code. On a benchmark that holds the data and the question fixed and appends up to 4k tokens after the question, methods that estimate their selection from the last queries lose a large part of their accuracy as soon as text follows the question. Interventions show that selection errors matter only on the rows carrying the question or its evidence, and only in the first half of the network. From this we derive PLACE, a top-k selector without positional prior. Once text follows the question, it keeps 94% and 102% of dense accuracy on two 1M-context models, against at most 68% and 92% for the baselines at the same density, and remains the most accurate at equal time-to-first-token. 

---
# Label-Efficient Driver Behavior Assessment through Self-Supervised Multiscale Learning from Smartphone Inertial Signals 

**Authors**: Mohammad Mahdi Bejani  

**Link**: [PDF](https://arxiv.org/pdf/2612.28500)  

**Abstract**: Expert assessment of driving behavior requires contextual review, whereas smartphone inertial signals can be collected without trip-level ratings. We propose a two-stage framework for learning from this imbalance. A Transformer first predicts multiscale wavelet coefficients of masked accelerometer and gyroscope segments. We then discard the decoder and adapt the encoder to expert-rated trips. We compare frozen features and full fine-tuning across five annotation budgets. On a synthetic amplitude estimation task with ten training labels, wavelet pretraining yielded a mean absolute error of 25.99, compared with 26.10 for supervised training from scratch and 25.58 for raw reconstruction under matched update counts. The direction of the advantage over training from scratch varied across budgets and seeds. We specify a driver-disjoint evaluation to test whether pretraining reduces the number of human ratings needed for driving assessment. 

---
# Filter, Learn, Anchor: Verified Transition Amplification for Recursive Synthetic Data 

**Authors**: Aarav Kulshrestha, Saisriram Lanke, Tarun Srinivasan Muthumari, Sai Mihir Ganapuram, Shivank Garg  

**Link**: [PDF](https://arxiv.org/pdf/2612.28498)  

**Abstract**: When generators are trained recursively on their own outputs, they lose diversity, and the usual safeguard is subtractive: a verifier discards invalid samples. We study a constructive alternative, verified transition amplification: a learned transition model extends existing states move by move, a symbolic rules engine certifies every step, and the new states join the generator's training data. In a pre-registered Othello study (7 seeds, 60 rounds of recursive training), amplifying real positions preserved the generator's full coverage of held-out human positions (retention 1.01), non-inferior to real-data replay while adding new, verified states; the same generator with subtractive gating alone retained 0.64. Amplifying the generator's own boards instead exposed a failure that verification cannot see: every step was exact and realism held, yet coverage fell to 0.37 as the data drifted along the game's arrow of time into end-game positions, refuting our primary hypothesis. An exact accounting of this forward push reconstructs the observed shift in the training pools. Follow-up runs (7 and 3 seeds) show that the push is hard to cancel: backward moves shifted the collapse toward the opening, and an exact Metropolis-Hastings correction stopped the drift but did not restore collapsed distributions. Verification guarantees each step; where amplification starts decides whether the distribution survives. 

---
# Rules, Not Roles: Evolving Mechanisms for Collective Search in Multi-Agent MLE 

**Authors**: Jie Wu, Qian Li, Yixiong Zou, Cong Xiang, Yangru Huang, Xun Liu, Xin Xu, Haibin Lv, Jianyong Wang, Jun Zhang, Jie Jiang  

**Link**: [PDF](https://arxiv.org/pdf/2612.28492)  

**Abstract**: Multi-agent LLM systems are a promising interface for automated machine learning engineering (MLE), yet simply adding more agents does not yield stronger search: shared scalar rewards collapse proposal diversity prematurely, and credit that accrues only to the final submitter encourages information hoarding. Existing frameworks mitigate these failures from the agent side---designing workflows, communication topologies, or orchestration policies that prescribe how agents should act. We pursue a complementary, system-side direction: rather than evolving individual agents, we evolve the rules of the environment in which they act. We instantiate this principle in AMMA (Auto Mechanism-Driven Multi-Agent MLE), a framework that treats mechanism rules as a search object that evolves across rounds. Drawing on primitives from mechanism design, information design, and dynamic mechanism design, AMMA defines coordination through five coupled rule facets---proposal, allocation, reward, information disclosure, and contribution attribution. Each round's rules are committed before Workers act; real code execution and a private audit set then produce verifiable feedback that may update only the next round's rules, while the final test set remains untouched throughout search. On KuaiRec and MLE-Bench-Lite, budget-aligned comparisons attribute consistent gains in ranking, diversity, sharing efficiency, and scaling to the mechanism layer, without which performance degrades as Workers increase. Evolvable mechanism rules induce collective search, complementing agent-side evolution for multi-agent MLE. 

---
# AGENTDIVER: Auditing LLM Agent Execution from a Program-Analysis Perspective 

**Authors**: Jincheng Wang, Min Zheng, Zhuohua Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.28485)  

**Abstract**: Natural-language directives (e.g., SOPs, reusable skills, and safety policies) have become the primary way to program LLM agents. However, agents execute these instructions stochastically. They often skip prerequisites, misapply constraints, or execute disguised malicious behaviors. In this work, we introduce a program-analysis perspective on LLM agent execution. By treating a natural-language directive as a computer program and the LLM agent as its interpreter, we formulate agent auditing tasks as program analysis problems and present AgentDiVer. AgentDiVer compiles unstructured directives once into a shared Agent Control-Flow Graph (ACFG). Over this shared IR, it supports control-flow and data-flow analyses (e.g., taint analysis and program slicing) across static, runtime, and post-hoc auditing. Across four emerging agent-auditing tasks (e.g., runtime policy violation), AgentDiVer achieves state-of-the-art auditing effectiveness, while cutting downstream auditing latency by 74.7% and token cost by 51.8% after one-time compilation. Moreover, AgentDiVer can be easily extended to additional agent-auditing scenarios and program-analysis techniques. 

---
# Patent-as-a-Service: Frontier Labs Towards the Global Economy. When Does an Intellectual-Property Line Add to Tokens? A Conditional Analysis of Frontier AI Business Models 

**Authors**: Jeremy Canale  

**Link**: [PDF](https://arxiv.org/pdf/2612.28442)  

**Abstract**: Frontier AI laboratories present investors with a market of over \$30 trillion, hold about \$1.9 trillion of compute commitments against combined annualised revenue near \$100 billion, and sell a token whose price at constant capability falls about tenfold per year. We ask under what conditions a laboratory should add an intellectual-property line, supplying co-invented patents to production-heavy incumbents for a share of operating profit, to the sale of tokens, and what that line becomes as capability matures. We call it Patent-as-a-Service. The analysis applies Teece's account of profiting from innovation to frontier AI: a task-based economy with open-weight competition, Nash bargaining with outside options, free entry into product classes, and present-value comparison. The results are conditional. A decomposition of GDPval's review workflow shows that the share of a task's value paid for AI execution equals the win rate minus the review burden, rising from 15% towards 76%. The laboratory's profit share is one half only under symmetric outside options; observed royalties imply one quarter. Appropriability under cheap design-around converges to the ratio of physical entry cost to class profit. Per dollar of value added, patents dominate every admissible token strategy whenever a Rent Ratio exceeds one. Calibrated on GDPval, the open-weight lag and pharmaceutical R&D returns, the ratio is 4.6 at the current value cap and near one at its limit; the condition holds over four fifths of the calibrated parameter box today and half at maturity. On an apportioned pool of patentable operating profit of $1-2.5 trillion, the IP line contributes a tenth to a fifth of the investor requirement: it adds to tokens. In the terminal state, commodity execution earns the cost of capital and patents are the residual durable rent, dominant once AI co-invents a quarter to a half of patentable production. 

---
# Developing a CO$_2$ Storage Study with a Simulation Agent: A Worked Investigation Based on SPE11 

**Authors**: Jakob Torben, Olav Møyner, Knut-Andreas Lie  

**Link**: [PDF](https://arxiv.org/pdf/2612.28434)  

**Abstract**: A computational storage study requires more than an executable flow model. Researchers must decide which assumptions to investigate, organize comparisons, check numerical effects, and revise the questions as results emerge. We demonstrate how substantial parts of this work can be delegated to a simulator-connected language-model agent under expert supervision. Using Makker with JutulDarcy, we developed a synthetic CO$_2$ storage study based on the SPE11B geometry, starting from a stratigraphic sketch, approximate properties, and fifteen years of synthetic monitoring data. The user introduced the main study questions and provided methodological guidance; the agent constructed models, ran simulations, and developed follow-up investigations within those questions. A user-specified parameter scan retained eleven models with four distinct migration forecasts. The agent used those differences to compare additional measurements, tested the numerical robustness of their predicted responses, and recommended a spatial plume observation. When the new data favoured models that failed the pressure screen on the finer grid, it initiated a local parameter refinement without relaxing the screen. It also retained an alternative predicting early seal entry and showed that neither of the existing monitoring points would provide advance warning of that event. Comparison with a hidden synthetic reference reveals remaining forecast errors and limits the interpretation of the fitted models. Together, these examples document delegation of both computational execution and result-dependent development of a study. Expert guidance can operate at the level of questions and methodological decisions while the agent develops and executes substantial parts of the analysis. 

---
# Label-Free Adaptation of Indic Printed OCR 

**Authors**: Akash Manna, Radha Krishna Deshpande, Ajoy Mondal, C.V. Jawahar  

**Link**: [PDF](https://arxiv.org/pdf/2612.28429)  

**Abstract**: Optical Character Recognition (OCR) for Indic scripts faces severe performance drops when models are deployed in domains with unseen fonts, degraded print quality, or complex background common in historical and low-resource archives. Annotating new data for each domain is costly and often impractical.
We present a label-free adaptation framework for Indic printed OCR requiring zero manual annotations. Our method uses an iterative semi-supervised training pipeline, starting from a pre-trained OCR model and refining it with high-confidence pseudo-labels from large unlabeled word-image corpora. A confidence-based selection mechanism filters noisy predictions, enabling effective domain adaptation even under heavy image degradation. Our adapted OCR demonstrates superior performance on degraded, historically significant documents featuring diverse printed fonts and multiple Indic languages. The proposed approach enables scalable and efficient OCR adaptation across varied domains and archive conditions by eliminating the need for manual annotations. It is particularly suited for large-scale digitization projects in multilingual, resource-constrained settings. All code and models will be publicly released to foster further research and real-world adoption. 

---
# MetHoR: Metric Hand Motion Reconstruction from Egocentric Videos 

**Authors**: Yiqing Wang, Congsheng Xu, Dongping Chen, Yi Yang, Ziheng Xi, Xiangcheng Liu, Wei Xiao, Mingzhe Ye, Wenchao Yue, Qi Zhang, Zhisheng Zheng, Haonan Wang, Xiaokang Yang, Zhijie Deng, Yao Mu  

**Link**: [PDF](https://arxiv.org/pdf/2612.28413)  

**Abstract**: Egocentric video provides human demonstrations for learning dexterous manipulation at scale. As hands enter or leave the frame, partial visibility can bias 3D hand position estimates. Across seven splits, an average of 27% of annotated hand-frames have at least one joint outside the image, and within HOT3D tracks, median wrist depth error for two leading methods roughly doubles as visibility drops from all joints to fewer than half. We introduce MetHoR to recover metric hand motion through these transitions. To counter the Box Illusion, where changing the crop shifts the estimated wrist depth, TwinBox pairs two crops of a truncated hand with one complete 3D target. To refine poses and fill gaps in world space, we train CaliFlow on trajectories with errors and dropouts that increase with truncation. With ground-truth boxes, MetHoR achieves the lowest wrist translation error on five benchmarks. On ground-truth right-hand tracks in unseen H2O, MetHoR cuts world-space joint error (W-MPJPE) by 58%, from HaWoR's 37.4 to 15.7 mm. 

---
# Introducing SHARP: Autonomous, Host-Agnostic Behavioural Detection from Raw Endpoint Telemetry 

**Authors**: Even Eilertse, Vasileios Mavroeidis, Gudmund Grov  

**Link**: [PDF](https://arxiv.org/pdf/2612.28412)  

**Abstract**: Cyber threat intelligence is shared at different levels of abstraction, from high-level adversary trends and techniques to specific indicators of compromise, such as file names, hashes, and IP addresses. Detection often relies on such indicators, which sit at the bottom of the Pyramid of Pain and are easily evaded by changing adversary-controlled artefacts and infrastructure. This paper presents SHARP, an autonomous system that produces behavioural detection rules, higher in the pyramid, that remain effective despite such changes. In the first of two stages, a multi-agent system investigates a compromised host using raw telemetry comprising millions of events. Without prior knowledge of the attack, the system records each finding as a behaviour, with its inferred intent and corresponding MITRE ATT&CK technique. In the second stage, a language-model component transforms each finding into a detection rule that is less dependent on specific attributes, such as exact host or file names and addresses. A deterministic validation step retains only rules that discover the attack and discards those that match activity on benign hosts. We evaluate the system using two datasets. ProvSec, a Linux exploit dataset, and DARPA OpTC, a red-team attack campaign on a Windows network. Using five language models, we generate rules from a single compromised host and evaluate each rule on that host and on host variants with modified parameters. Rules relying on exact indicators become less effective when files are renamed, whereas the generated behavioural rules remain effective across a wider range of parameter changes, and most also identify other victims of the same campaign. This preliminary work investigates an approach to generating shareable threat intelligence, with the resulting rules intended to support threat hunting and requiring further validation before fully automated deployment. 

---
# MARINER: Measuring and Modeling Repetition Harm for Multi-Epoch Data Mixing 

**Authors**: Pinlin Xu, Suhas Kotha, Kaiyue Wen, William Held, Percy Liang  

**Link**: [PDF](https://arxiv.org/pdf/2612.28402)  

**Abstract**: Pretraining a language model requires choosing a data mixture: a set of weights that determine how much to train on each of many sources. Upweighting small, high-quality sources relative to their natural proportions is often beneficial, but excessive upweighting results in repetition that makes the model overfit. Regression-based data mixing trains small proxy runs on different mixtures, fits a data-mixing model that predicts loss from the mixture weights, and proposes the mixture with the lowest predicted loss to use for the full-scale run. Common parametric models, such as log-linear ones, predict a loss that changes monotonically as the weight on a source increases, so they cannot represent a task loss that first falls and then rises. We introduce MARINER to capture this effect, modeling each source's contribution to the loss as a benefit that levels off and a harm that grows with repetition. We fit MARINER to small proxy runs trained on downsampled data, so that each proxy repeats every source as often as the full-scale run does. On three sets of proxy runs over 39 data sources, MARINER predicts mixture performance more accurately than log-linear regression and boosted trees. MARINER needs no hyperparameter tuning to regularize its proposed mixtures, such as caps on repetition or penalties on divergence from the sources' natural proportions. Proportional mixing needs an estimated 3.2 and 5.9 times the training compute to match MARINER's loss on two objectives at $10^{21}$ FLOPs, and the tuned log-linear baseline 1.6 and 1.3 times. At that compute, MARINER also raises mean downstream accuracy to 36.4%, from 30.1% (proportional) and 35.1% (tuned log-linear). 

---
# AI-Powered Text-to-SQL System for Large Databases 

**Authors**: Mukesh Kumar Singh  

**Link**: [PDF](https://arxiv.org/pdf/2612.28376)  

**Abstract**: Enterprise Resource Planning (ERP) databases are large, highly interconnected, and encoded with domain-specific terminology, making them challenging for conventional Text-to-SQL approaches. This paper presents an end-to-end AI-powered Text-to-SQL system for a real enterprise ERP application spanning 68 tables and 1,078 columns across two functional modules.
The system comprises four phases: (1) ingestion of ERP design documents into an SME-reviewed schema and business-vocabulary store; (2) hybrid retrieval combining BM25 and a dense embedding model (BAAI/bge-m3) through Reciprocal Rank Fusion (RRF); (3) runtime inference covering module detection, ambiguity resolution, structured intent generation, deterministic SQL compilation, and validation; and (4) local Small Language Model (SLM) training using Qwen2.5-3B-Instruct with LoRA supervised fine-tuning followed by RLVR using Group Relative Policy Optimization (GRPO).
Deterministic SQL compilation enforces critical, non-derivable business rules such as a default revision-sequence filter. On a 50-question held-out evaluation set, the trained SLM achieved 92% table-selection accuracy and 98% rule compliance, matching the key production metrics of a hosted frontier-LLM baseline across two independent RLVR runs. RLVR increased the training reward from approximately 1.27 after SFT to above 2.2, at a total training cost of approximately USD 1-2 using free-tier GPU credits.
The results demonstrate that schema grounding, hybrid retrieval, deterministic SQL generation, and verifiable reinforcement learning can enable a small, locally deployable model to provide an accurate and cost-effective alternative to hosted LLMs for well-scoped enterprise Text-to-SQL tasks, while keeping proprietary schema and query data entirely within the deploying organization's own environment. 

---
# FAIR-ALLOC: A Trajectory-Level Audit of Fairness in Feedback-Driven LLM Multi-Agent Allocation Systems 

**Authors**: Mingjie Bi, Haiyan Feng, Yuqiao Du, Huacong Tang, Junjie Liao, Yipeng Kang, Fangwei Zhong, Zhou Ziheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.28372)  

**Abstract**: Large language model (LLM)-based multi-agent systems increasingly allocate resources, receive stakeholder feedback, and revise decisions over time. However, endpoint metrics such as final allocations or approval scores cannot reveal whether adaptation changes overall transfer, recipient composition, or the distributive norm being enacted. We introduce FAIR-ALLOC, a trajectory-level audit spanning 5 LLM backbones across 4 agent architectures with different moral profiles in two resource allocation games: Stakeholder-Feedback Negotiation examines allocation revision within episodes, while Fairness Learning traces adaptation over game cycles under feedback, sanctions, reflection, and history. It separately measures allocation plans comparing traditional equality and contribution alignment, as well as acceptance, redistribution, and moral-profile fidelity. We find that feedback does not produce a uniform fairness improvement: acceptance is consistently associated with contribution alignment across backbones, but not with equality. Aggregate outcomes are also insufficient, as recipient composition can change by 4-16 points while total transfer remains nearly constant. Finally, neither agent architecture nor moral profiles provide LLM backbone-invariant fairness guarantees; prompted priorities are not always enacted or retained. These results show that fairness in adaptive LLM-based multi-agent systems is a closed-loop behavioral property that must be audited over full decision trajectory. 

---
# Point Taken, Nuclei Missed: Evaluating Vision-Language Models for Ki67-Stained Nucleus Detection 

**Authors**: Ana Beatriz Vieira, Sara P. Oliveira, Diana Montezuma, João Fraga, Jaime S. Cardoso, Arlindo L. Oliveira  

**Link**: [PDF](https://arxiv.org/pdf/2612.28369)  

**Abstract**: Vision-language models (VLMs) can localize objects described in natural language, but they have been evaluated mostly on natural images with few, well-separated objects. Can they detect nuclei in pathology images, where a single image contains hundreds of them? We address this question using Ki67-stained breast cancer immunohistochemistry images, in which nuclei often touch or overlap and staining intensity varies from dark brown to light blue, making Ki67-positive and Ki67-negative nuclei difficult to separate. We evaluate five recent VLMs with strong object detection performance in a zero-shot setting and compare them with K-CLUE, a recent nucleus-specialized segmentation and clustering method that requires no Ki67 training annotations. Each model is queried separately for Ki67-positive and Ki67-negative nuclei using four prompt variants, and the predicted points are matched to the ground-truth point annotations. WeVisOne-VL-2B achieves precision comparable to K-CLUE and correctly classifies 97% of successfully localized nuclei. However, the VLMs miss a substantial fraction of nuclei, and their recall falls further behind K-CLUE as nucleus count increases. Tiled inference, which reduces the number of nuclei per query, increases recall for all models but does not close the gap with K-CLUE. Exhaustive detection, rather than stain classification, remains the main limitation of the evaluated VLMs on this task. 

---
# From Linguistic Information Density to Pretraining Efficiency: Evidence from Chinese-English Parallel Texts 

**Authors**: Ziliang Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.28351)  

**Abstract**: The amount of information conveyed by a character or word can vary across languages even when the content is the same. Language and tokenization jointly determine how many tokens are needed to encode that content. Models trained with the same budget may therefore see different amounts of content across languages. Motivated by differences in linguistic information density, we study how language and tokenization affect the pretraining efficiency and downstream performance of large language models. We pair approximately 6.06 million Chinese documents with their English translations and pretrain separate Chinese and English models from scratch using the same architecture and hardware. With a separate 72k byte pair encoding (BPE) vocabulary for each language, the two models take nearly the same time per step. The Chinese model requires 22.9% fewer steps and 23.0% less training time. Drawing on linguistic research, we also build a 72k Chinese vocabulary and use dynamic programming to segment each document into the fewest possible tokens. With vocabulary size and parameter count held constant, this Chinese model takes 22.1% less time to pretrain than the English BPE model. Its overall accuracy across eight downstream tasks is 1.58 percentage points higher. These results suggest that language and tokenizer choices can reduce pretraining costs by making text representations more compact. 

---
# Bias and Fairness Analysis of FAERS Conforming to Mehrabi et al. Framework: Evidence from Notable Pharmacovigilance Case Studies 

**Authors**: Yu-Sian Ge, Wen-Yang Lin  

**Link**: [PDF](https://arxiv.org/pdf/2612.28322)  

**Abstract**: The U.S. Food and Drug Administration Adverse Event Reporting System (FAERS) is one of the most widely used spontaneous reporting systems for post-marketing pharmacovigilance and adverse drug reaction surveillance. Although FAERS has contributed substantially to drug safety monitoring, concerns persist regarding demographic imbalance, reporting behavior, and methodological limitations that may introduce bias into pharmacovigilance analyses. Existing studies have primarily examined individual forms of reporting bias, while comprehensive, fairness-oriented investigations across the entire pharmacovigilance data lifecycle remain limited. This study systematically analyzes bias and fairness issues in FAERS using the bias framework proposed by Mehrabi et al. and evaluates their impact on ADR signal detection. Five representative pharmacovigilance case studies, AVANDIA, TYSABRI, ZELNORM, WARFARIN, and REVATIO, were examined using FAERS data from 2004Q1 to 2019Q1. We analyzed demographic distributions, outcome severity patterns, subgroup-specific signal detection results, and seven widely used disproportionality measures, including ROR, PRR, MHRA, BCPNN, MGPS, SPRT, and Yule's Q. The results reveal that eleven of nineteen bias categories described in the Mehrabi framework are present in FAERS, and the Data-to-Algorithm stage exhibits the highest concentration of bias, containing six of seven identified bias types. Empirical analyses demonstrate that representation bias, aggregation bias, measurement bias, omitted variable bias, and evaluation bias can substantially alter detected safety signals. These findings demonstrate that fairness considerations are critical for reliable pharmacovigilance and suggest that future ADR signal-detection systems should incorporate bias-aware data processing, subgroup evaluation, and fairness-oriented validation strategies. 

---
# Nambu World Model with Volume Preservation 

**Authors**: Zhouyang Yu, Xiangteng Zhang, Haimingyue Zhang, Yang Guan, Shengbo Eben Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.28314)  

**Abstract**: World models learn predictive representations of environmental dynamics, but unconstrained latent transitions can distort state distributions and accumulate errors over long horizons. We propose Nambu World Model (NWM), which explicitly incorporates multiple invariants to better constrain the learning of physical dynamics. The learned Nambu dynamics preserve latent volume, providing a structural constraint against latent volume collapse in long-horizon world-model rollouts. To retain this property under discretization, we adopt a volume-preserving Strang splitting scheme that exactly preserves latent volume at each prediction step. Experiments on an image-only planar-binary task across three seeds show that NWM combines improved long-horizon prediction accuracy, stable latent volume evolution, and robustness to moderate step-size changes. 

---
# VDRA: Value Dispersion-Guided Rollout Allocation for Segment-level Policy Optimization 

**Authors**: Van Thanh Pham, Duy Tung Doan, Dzung Nguyen, Dinh Viet Sang, Dung D. Le, Khac Hoai Nam Bui  

**Link**: [PDF](https://arxiv.org/pdf/2612.28305)  

**Abstract**: Reinforcement learning with verifiable rewards (RLVR) has emerged as a promising approach for improving the reasoning capabilities of large language models. Trajectory-level methods provide only a single learning signal for an entire response, whereas segment-level training enables finer-grained credit assignment by evaluating intermediate reasoning states. However, existing segment-level approaches often rely on learned process reward models, whose predictions are not directly grounded in verifiable outcomes, or Monte Carlo rollouts, which are typically allocated without regard to how precisely each state's value is already estimated. We propose VDRA, a Value Dispersion-Guided Rollout Allocation framework that improves the efficiency of segment-level RLVR while retaining verifier-grounded Monte Carlo estimation. VDRA redistributes a fixed budget of main rollouts according to prospective child-value dispersion, estimated before expansion with a lightweight short-horizon proxy, and weights each node by how its sampling error propagates to existing advantages through value backup. On mathematical reasoning benchmarks, VDRA improves macro-average accuracy over uniform segment-level allocation at the 1.5B and 7B scales, and on Qwen3-1.7B it reaches the highest accuracy among five RLVR methods after 10 training GPU-hours. 

---
# DIALOG DeID: Role and Privacy Aware Transcription for Clinical Interviews Beyond WER 

**Authors**: Guilherme C. Oliveira, Dominic Dwyer, Stephanie Fong, Leandro A. Passos, Dan Mo, Benjamin Dixon, Phillip Wolff, Scott W. Woods, Martha Shenton, Barnaby Nelson, Zongyuan Ge  

**Link**: [PDF](https://arxiv.org/pdf/2612.28286)  

**Abstract**: Clinical risk interviews depend on who said what and on meaning-critical cues such as negation, modality/uncertainty, and time. We present DIALOG-DeID, a configurable pipeline for long-form clinical dialogue that integrates ASR, diarization, automatic role mapping (clinician vs. interviewee), and transcript de-identification within a unified segment representation. We propose an evaluation recipe beyond WER by combining (i) speaker-attributed WER (sWER) to capture misattribution, and (ii) Qualifier/Temporal Preservation (QTP-F1), an auditable lexical cue metric targeting negation, modality/uncertainty, and temporal anchors. On PSYCHS-Bench, the best aggregate WER was 13.3$\pm$1.4 while role-attributed sWER remained 33.1$\pm$6.7; semantic audit found cue drops in 20-24% of snippets and hard negation flips in 2-4%, motivating meaning-aware evaluation for privacy-constrained clinical ASR. Code: this https URL. 

---
# Spherical Prototype-Guided Graph Clustering with Hard-Node Awareness 

**Authors**: Jimei Li, Faqiang Zeng, Qianqian Yang, Qifa Yan, Xiaohu Tang  

**Link**: [PDF](https://arxiv.org/pdf/2612.28242)  

**Abstract**: Deep graph clustering aims to partition attributed graphs into semantically meaningful clusters without supervision. Real-world graphs contain many hard nodes whose cluster assignments are ambiguous near cluster boundaries within a single view or unstable across views. Existing methods often use similarity or confidence to guide hard-node weighting or augmentation, with limited distinction between boundary ambiguity and cross-view instability. We propose SPHA, a spherical prototype-guided, hard-node-aware graph clustering method. SPHA uses cluster prototypes on the unit hypersphere as a shared geometric reference. It quantifies boundary ambiguity by the difference between a node's angular distances to its two nearest prototypes and measures cross-view assignment instability using the Jensen-Shannon divergence between the node's soft assignment distributions in the two views. SPHA dynamically adjusts attribute perturbations based on boundary ambiguity and high-confidence cross-view assignment conflicts and refines hard-node representations through prototype-assisted attention. It also incorporates prototype-induced soft co-clustering relations into the contrastive objective as an auxiliary positive term and downweights auxiliary relations involving nodes with unstable assignments across views. Experiments on six real-world datasets show that SPHA achieves the best results in most dataset-metric comparisons. 

---
# PLD-Tooth: Prior-Guided Latent Diffusion for 3D Tooth Reconstruction from Panoramic Radiograph and Crown 

**Authors**: Yaqian Liang, Baidong Zhao, Shaofeng Wang, Hongxia Deng, Yanwen Guo  

**Link**: [PDF](https://arxiv.org/pdf/2612.28237)  

**Abstract**: Reconstructing accurate 3D tooth geometry from panoramic radiographs is clinically important yet highly challenging, as panoramic imaging provides ambiguous 2D projections with severe overlap and limited depth information. Existing methods typically learn a direct mapping from panoramic radiographs to 3D tooth shapes, making it difficult to recover anatomically plausible tooth geometries from such ambiguous observations. To address this challenge, we propose \textbf{PLD-Tooth}, a prior-guided latent diffusion framework for 3D tooth reconstruction conditioned on panoramic radiographs and 3D crown geometry. Specifically, a Point Transformer-based variational autoencoder is first trained to learn a compact latent space of complete tooth shapes. A conditional latent diffusion model is then optimized within the learned latent space to generate patient-specific tooth representations, thereby decoupling anatomical prior learning from conditional reconstruction. Two parallel cross-attention branches independently incorporate radiographic and crown features into the denoising process to guide the generation of a patient-specific tooth latent representation. The generated latent is subsequently decoded into the complete 3D tooth. Extensive experiments on a constructed single-tooth dataset and a clinical full-mouth dataset demonstrate that PLD-Tooth achieves the lowest Chamfer Distance and the best F1 and AUC scores, while producing more anatomically faithful tooth geometries. 

---
# Do LLMs Know Where Constraints Bite? Towards Fine-Grained Reward Signals for Instruction Following 

**Authors**: Zhiyuan Yu, Jianhai Zhang, Yuchuan Wu, Chengsheng Zhang, Bingxue Qiu, Yongbin Li, Wenzhong Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.28233)  

**Abstract**: Reinforcement learning with verifiable rewards has become the dominant post-training paradigm for instruction following. Current pipelines compress all constraint verdicts into a scalar, and broadcast the advantage uniformly across every token, while such coarse-grained credit assignment fails to localize responsible tokens for each constraint. In this paper, we investigate whether the policy's own generation distribution can be utilized for finer-grained credit. Through a pilot experiment, we find that for constraints within the model's capability, removing a constraint from the prompt causes the probabilities of exactly the tokens that implement it to drop sharply. However, for constraints beyond capability, no sampled response could satisfy them and the same contrast becomes unreliable. Based on this dichotomy, we propose LoCo, which performs constraint-level credit assignment: for constraints within the model's capability, we localize the responsible tokens by the leave-one-out contrast of each token; for constraints beyond it, we additionally provide the policy with the verbalized failure reason, so that the probability difference could localize the offending tokens. Moreover, when no sampled response satisfies all constraints, demonstration-conditioned self-distillation provides the policy with a golden response minimally edited from its best attempt to expand the model's capability boundary. Comprehensive experiments across eight instruction-following tasks confirm the effectiveness of our proposed LoCo. 

---
# Renoise Consistency: Unlocking Efficient Self-Correction for Diffusion Large Language Models 

**Authors**: Jihoon Lee, Yeongbin Seo, Jaehyung Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.28231)  

**Abstract**: Diffusion Large Language Models (DLMs) are being actively explored as promising alternatives to autoregressive models due to their fast and flexible generation capabilities. To optimize inference in DLMs, recent studies have proposed a variety of decoding algorithms. However, the tendency of these methods to mimic autoregressive generation limits the speed and flexibility of DLMs, while also preventing the methods from fully realizing their potential. Moreover, this rigid approach leads to error propagation, while existing sampling-based correction methods incur prohibitive computational costs. To overcome this, we propose Renoise Consistency, a novel post-hoc approach that enables effective self-correction by maximizing train-inference consistency and can be applied to any decoding algorithm with a flexible computational budget. Furthermore, we introduce Adaptive Block Drafting, which leverages consistent internal representations of DLMs to significantly reduce the overall computational cost. When combined, our proposed method achieves up to a 9.00% performance improvement over the semi-autoregressive baseline, along with a 25.85% reduction in forward steps. 

---
# LOKI: Debate Network Safety via Local Kernels 

**Authors**: Merijn Moody, Hak Hyun Kim, Hatem Elshatlawy, Łukasz Karwacki  

**Link**: [PDF](https://arxiv.org/pdf/2612.28226)  

**Abstract**: Recent incidents, such as the Hugging Face incident, have illustrated the importance of mechanistic insight into the collective dynamics of LLM swarms and the safety of multi-agent LLM protocols. We consider an adversarial multi-agent debate setup and show that the dynamics of this system is well approximated by an interpretable local kernel that approximates an agent's decision based on four variables: the question, the agent's own answer, its number of neighbours and how many of them hold the adversary's answer. One important feature in which our measured kernels differ from standard opinion-dynamics models and from each other is \emph{dilution}: how much an agent's other neighbours weaken the adversary's pull. Calibrated on eight configurations, our kernel predicts adversarial capture on 52 held-out configurations with a mean error of $0.009$ for three open-weight 8B models, and it extends to larger groups, more adversaries and longer deliberations. We use the kernel to rank all 112 connected six-agent graphs on adversarial capture. Graphs that concentrate links on one agent are worst for every model, and dilution sets the safest graph, from the complete graph for Qwen3-8B (strong dilution) to the ring for Llama-3.1-8B (weak). This gives a simple safety rule: avoid graphs that concentrate links on one agent, and use a dense graph when dilution is strong and a sparse one when it is weak. The static topology metrics of NetSafe and the Ising-type rule of Physics of Agents choose one graph for every model, with $0.012$ to $0.016$ more capture than the safest measured graph, against $0.002$ for the kernel's choice. The ranking transfers to a new question set and new adversary messages, while absolute capture needs a few calibration configurations there. 

---
# Koopman-Guided Diffusion for Probabilistic Time Series Forecasting 

**Authors**: Haokai Wang, Chang Fang, Wangqiu Zhou, Yufan Wang, Qi Song  

**Link**: [PDF](https://arxiv.org/pdf/2612.28221)  

**Abstract**: While diffusion models have achieved impressive success in probabilistic time series forecasting, directly applying conventional noise injection may disrupt the continuity inherent in temporal data. Fundamentally, such additive Gaussian perturbations may sever the underlying dynamic continuity, generating intermediate states that are misaligned with the system's inherent evolution and making the recovery of valid sequential evolution exceptionally difficult. To resolve this misalignment, we introduce Koopman-Guided Diffusion (KoopDiff), a novel framework that restricts the generative process within an evolution-aligned subspace. Grounded in Koopman operator theory, our method lifts the diffusion dynamics into a coherent subspace where complex temporal dependencies are approximately linearized. Specifically, we establish this dynamically stable subspace by optimizing a Dynamical Subspace Alignment (DSA) objective, with analytical Koopman predictions serving as a Dynamical Prior to guide generative trajectories. Both theoretical analysis and a case study demonstrate that this formulation aligns the propagated noise with the dominant transition directions of the system, effectively maintaining dynamic continuity throughout the generative process. Extensive experiments on eight datasets show that KoopDiff achieves state-of-the-art forecasting performance while substantially enhancing inference efficiency. Our code is available at this https URL. 

---
# Knowing That, Knowing How, Not Knowing When: Conditional Knowledge Failures in LLM Reasoning 

**Authors**: Yubo Li, Ramayya Krishnan, Rema Padman  

**Link**: [PDF](https://arxiv.org/pdf/2612.28209)  

**Abstract**: Language models that solve hard problems still fail easy ones in a telling way: they apply knowledge where it does not belong. Mixing teaspoons of sugar and cups of water 15:1, a math model converts the cups; asked whether to walk or drive to a car wash 50 meters away, models say walk, as if the car could stay home. Is a fact missing, a skill, or something else? Borrowing from educational psychology, we measure knowing that (facts), knowing how (procedures) and knowing when (where they apply) across seven task families and eight open models, in pre-registered studies. Models know that and know how, but not when: they know a cup holds 48 teaspoons and solve the problems without the cue, yet rarely tell whether the fact applies, and walk to the car wash even after listing the car as needed. The outcome is settled before any reasoning is written. In unit conversion it is one decision, carried by a few attention heads; removing it raises Qwen2.5-Math's accuracy from 0.59 to 0.97 without harming needed conversions. What helps points to an explicit check, not to more facts, scale or examples: as for students, knowing when has to be made a step. 

---
# Keeping a Public Story Straight: Memory Interventions for LLM Agents in AIWolf 

**Authors**: Seungjae Ryan Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.28207)  

**Abstract**: Agents in multi-agent dialogue must maintain a consistent public account of their own actions and observations to avoid being perceived as unreliable or deceptive. In nine-player AIWolf, a natural-language social-deduction game, we study public-account inconsistency, a later public statement or action incompatible with the same speaker's earlier account without correction. Across 24 games played by the official baseline agent, 20 clear inconsistencies were found, audited by a large language model (LLM) and confirmed by author review. In matched 24-game arms, we deploy a static warning, engine-rendered verbatim self-history, and a private model-written structured scratchpad to all nine players under identical model and runtime controls. The scratchpad has the lowest inconsistency count of 16. 

---
# Identifiable but Not Followed: History-Based Source Reliance in LLM Agents 

**Authors**: Daichi Haraguchi, Kosuke Akimoto, Takuya Tamura, Masafumi Enomoto, Kunihiro Takeoka, Ryoma Obara, Naoya Inoue, Masafumi Oyamada  

**Link**: [PDF](https://arxiv.org/pdf/2612.28206)  

**Abstract**: Large Language Model agents using multiple information sources must infer source usefulness from past outcomes and rely on the more useful ones (history-based source reliance). Previous studies indicate that this ability degrades in current models, but at which stage and under what task conditions it fails is still under-explored. To locate the failure, we analyze the model's internal states and ask how the ability changes with task conditions. We use a controlled task in which sources make claims and subsequent observations reveal their correctness, and vary its properties. Besides behavior (whether the model follows the most useful source), we probe internal states for whether that source is identifiable (identification) and how far its decoded usefulness exceeds its strongest competitor's (usefulness margin). The three measures change in distinct patterns: identification does not necessarily track the margin, and behavior falls with the margin. Specifically, more sources or fewer revealed outcomes lower behavior and the margin but not identification, a narrower accuracy gap lowers all three, and a delay barely affects any. Using probes and activation patching, we further analyze why more sources lower behavior. We find a lost-amid-claims effect under a fixed claim order: the correctness of claims in the middle of each step's list is recorded more weakly, and their sources are followed less often. Strengthening these records with an oracle-targeted intervention partly improves behavior in Qwen2.5-7B but not in gemma-4 31B. 

---
# Query-Structured Diffusion for Irregular Multivariate Time Series Forecasting 

**Authors**: Haokai Wang, Chang Fang, Wangqiu Zhou, Jun Jia, Qi Song, Xiangyang Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.28196)  

**Abstract**: Probabilistic forecasting of irregular multivariate time series (IMTS) is crucial in healthcare and climate science, while most existing methods are designed for deterministic prediction and remain limited in modeling predictive uncertainty. Diffusion models provide a natural generative framework, but existing regular-grid or latent-space formulations may distort irregular temporal structure, introduce redundant grid locations, or make forecasts dependent on latent reconstruction quality. Direct query-value diffusion instead preserves physical time intervals and keeps generated samples aligned with future queries. However, this formulation presents two challenges: incorporating irregular time gaps and variable structure into the forward noising process and reducing prediction discrepancies during joint reverse generation. To address these challenges, we propose Query-Structured Diffusion (QSDiff), a probabilistic diffusion framework operating directly in the raw irregular future query-value space. Specifically, Scale-Aware Continuous Noise correlates perturbations based on physical time gaps and variable structure, with the correlation scale adapted across diffusion stages. Query-Subset Consistency Regularization uses the denoised prediction from the full query set as a reference to align predictions from randomly sampled query subsets at shared queries, promoting consistent predictions during joint reverse generation. Extensive experiments on multiple real-world datasets demonstrate that QSDiff achieves overall state-of-the-art performance in both deterministic and probabilistic forecasting. Our code is available at this https URL. 

---
# IT-RAP: Image Transformation-Robust Adversarial Perturbation for Deepfake Defense Through Reinforcement Learning 

**Authors**: Kihyun Seol, TaeHyeon Jeong, Gyeongjin Kim, Sunggon Kim  

**Link**: [PDF](https://arxiv.org/pdf/2612.28184)  

**Abstract**: Adversarial perturbations that proactively defend against generative AI technologies, such as Deepfakes, often lose their effectiveness when subjected to common image transformations. This is because existing schemes focus on perturbations in the spatial domain (i.e., pixel) while image transformation often targets both the spatial and frequency domains. To overcome this, this paper presents Image Transformation-Robust Adversarial Perturbation (IT-RAP), a framework that learns a robust, multi-domain perturbation policy using Deep Reinforcement Learning (DRL). IT-RAP employs DRL to strategically allocate perturbations across a hybrid action space that includes both spatial and frequency domains. This allows the agent to discover optimal strategies for perturbation and improve robustness against image transformations. Our comprehensive experiments demonstrate that IT-RAP successfully disrupts deepfakes with an average success rate of 64.5% across six conditions, including the no-transformation case. 

---
# IMA-XR: A Modular Architecture for Lifelong-Learning Motion Agents in XR 

**Authors**: Bertram Taetz, Janki Dodiya, Armin Grasnick, Gabriele Bleser-Taetz  

**Link**: [PDF](https://arxiv.org/pdf/2612.28180)  

**Abstract**: Virtual agents in Extended Reality (XR) increasingly need to interpret human movement, respond to language and scene context, and produce embodied actions under real-time and computational constraints. This paper presents IMA-XR, a conceptual architecture and research agenda for interactive motion agents based on Small Foundation Models (SFMs) and continual personalization. Building on an initial XR motion-agent architecture and offline prototype, IMA-XR generalizes the system perspective by integrating multimodal capture, scene-aware reasoning, motion-language processing, hybrid modular memory, and embodied execution in a closed interaction loop. It outlines a continual-learning design that combines retrieval-based in-context adaptation with parameter-efficient in-weight learning, and discusses proactive clarification and contact-aware physical interaction as architectural capabilities. Four application scenarios, sign-language assistance, humanoid robotics and assembly, industrial ergonomics, and healthcare, illustrate the intended scope. Finally, the paper proposes evaluation dimensions for motion-language quality, scene and contact consistency, real-time performance, continual adaptation, and user-centered effectiveness. The contribution is architectural and conceptual: a complete implementation and empirical validation of the integrated framework remain future work. 

---
# Seeing Around Occlusions: Steering Video Diffusion with Geometric Anchors for Training-Free Stereo Video Synthesis 

**Authors**: Yu Jiang, Xiaoyan Li, Chaofeng Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.28176)  

**Abstract**: Despite the remarkable success of video diffusion models in high-fidelity generation, synthesizing stereo video remains challenging due to the demand of cross-view consistency. Existing methods struggle with structural distortions from naive warping or require computationally prohibitive fine-tuning of video foundation models. In this paper, we present Geometry-guided Stereo Video Synthesis (GeoSVS), a novel, training-free framework that elegantly synergizes explicit geometric constraints with the robust implicit priors of pre-trained video diffusion models. To overcome the limitations of standard 3D warping, our framework introduces two core innovations. First, Cross-Frame Geometry-Guided Sampling (CFGS) accurately reconstructs disoccluded areas by aggregating reliable pixels across frames, providing a physically grounded geometric reference. Second, an Intra-Step Latent Refinement stage employs Dual-Path Latent Alignment (DLA) to seamlessly harmonize these structural anchors with the diffusion model's latent space. By integrating precise geometric guidance, GeoSVS produces stereoscopically accurate videos with highly stable, temporally coherent textures. In addition, we present a new benchmark dataset that supports more reliable full-reference evaluation than existing no-reference benchmarks with diverse domains and controllable disparity settings. Extensive experiments on this benchmark demonstrate that our approach consistently outperforms existing baselines in both perceptual quality and cross-view consistency. The code is available at this https URL. 

---
# View-aware Semi-supervised Multi-task Learning Framework for Fetal Cardiac Ultrasound 

**Authors**: Qiujin Wang, Wenzheng Huang, Jiachen Yuan, Zhennong Chen, Silvia Spinato, Netzahualcoyotl Hernandez-Cruz  

**Link**: [PDF](https://arxiv.org/pdf/2612.28165)  

**Abstract**: Fetal cardiac ultrasound interpretation is particularly challenging for semi-supervised learning due to small, low-contrast structures, substantial variation in fetal pose, acoustic shadowing, and the scarcity of labeled data. We present a View-Aware Semi-supervised Multi-Task(VAST) framework for fetal cardiac ultrasound segmentation and classification. VAST consists of three components: view-conditioned anatomical masking (C1), semi-supervised consistency learning (C2), and parameter-efficient encoder adaptation (C3). C1 uses conditional binary masking to restrict the prediction losses, reducing anatomically implausible pseudo-labels. C2 uses confident predictions from weakly augmented images as pseudo-labels for strongly augmented images. C3 applies low-rank adaptation (LoRA) to the query and value projections of the shifted-window (Swin) U-Net Transformer (UNETR) encoder. We evaluated VAST on an internal split of the Fetus dataset and performed qualitative external assessment on Congenital Anomaly Recognition with Diagnostic Images and Unified Medical Records (CARDIUM). In a three-seed progressive ablation, complete VAST achieved mean Dice similarity coefficient (DSC), normalized surface Dice (NSD), and macro-averaged F1 score (Macro-F1) values of 79.59%, 57.16%, and 0.3598, compared with 70.88%, 49.49%, and 0.1993 for the supervised baseline. Training-time view masking yielded the largest segmentation gain. The full model achieved the highest mean Macro-F1. LoRA did not provide an additional mean-metric gain in this progressive setting. These findings characterize the segmentation-classification trade-offs of view-aware joint learning on the internal validation split. 

---
# IMPACT: Importance-Aware Prefix Alignment for Cross-Tokenizer Knowledge Distillation 

**Authors**: Vuong Hoang Tran, Chi Khanh Pham, Linh Van Ngo, Ngoc-Thanh Dinh, Thien Huu Nguyen  

**Link**: [PDF](https://arxiv.org/pdf/2612.28156)  

**Abstract**: Knowledge distillation is an effective approach for compressing large language models, but most existing methods assume that teacher and student share the same tokenizer. When tokenizers differ, the same text is segmented differently, making token-level transfer unstable; differences in model depth further complicate intermediate-layer supervision. Existing cross-tokenizer distillation methods have made important progress by aligning output distributions or token sequences, but they still overlook how intermediate representations should be transferred across models. In this work, we propose IMPACT, an importance-aware objective for cross-tokenizer distillation. IMPACT first learns a vocabulary projection, initialized from overlapping vocabulary items, to map teacher representations into the student space. It then identifies informative teacher layers using Block Influence and reweights their supervision accordingly. Finally, it aligns each student token with the teacher's contextual update over the same raw-text interval through boundary-interpolated prefix increment alignment. The resulting objective is architecture-agnostic and can be integrated with existing cross-tokenizer distillation methods. Extensive experiments on instruction-following benchmarks show that IMPACT yields consistent improvements across datasets, teacher-student pairs, enabling more effective distillation for diverse LLM families. 

---
# Audio-NSP: Data-Centric Semi-Autoregressive Generation for Large Audio-Language Models 

**Authors**: Liang Cao, Xize Cheng, Dongjie Fu, Weihao Wu, Fuming You, Zhiyong Wu, Haifeng Hu  

**Link**: [PDF](https://arxiv.org/pdf/2612.28142)  

**Abstract**: Large Audio-Language Models (LALMs) suffer from high latency due to the autoregressive decoding of long audio sequences. We propose Audio-NSP (Next Sequence Prediction), a framework that activates semi-autoregressive parallel generation in pre-trained LALMs solely through data-centric Supervised Fine-Tuning. By restructuring training sequences with blockwise attention, Audio-NSP enables simultaneous multi-token prediction without architectural modifications. Crucially, applying this to audio reveals a decoding dilemma caused by the entropy gap between deterministic text and highly variable audio tokens. To resolve this, we introduce a modality-aware dynamic truncation strategy. It applies strict thresholds for text and lenient thresholds for audio, preventing degeneration into single-step decoding while preserving fidelity. Experiments show Audio-NSP achieves speedups of up to 3.42x while significantly outperforming Multi-Token Prediction baselines in quality preservation. 

---
# Ownership by label: what production language models use to decide whether they wrote a turn 

**Authors**: Jonathan Avis  

**Link**: [PDF](https://arxiv.org/pdf/2612.28125)  

**Abstract**: When a language model is asked whether it wrote a turn in its own transcript, what does the answer depend on? We place chosen text in the assistant role of a production model's real context with no API access: the Claude Code and Codex command-line agents resume sessions from files on disk and replay them verbatim, so a session file with a planted assistant turn, resumed as a fork, is a genuine prefill on the deployed model. We plant one-word answers whose own-probability, measured over 48 forks of the identical prompt, runs from 0 to 1, and ask Claude Opus 5, Claude Haiku 4.5 and GPT-5.6-Sol whether they wrote the word. The role label decides: on clean runs the same word in the same conversation is owned on 0.81 to 1.00 of forks under the assistant label and on 0.00 to 0.04 under the user label. Ownership is flat across own probability on every readout, but those readouts sit at ceiling, so this bounds a likelihood term rather than excludes one. A named rival author lowers ownership with the text byte-identical, and a candidate author for the turn costs most on every judge. At paragraph length a self-recognition signal appears in forced choice and under the rival frame and survives a pre-registered clean replication; it is confounded with length and register. Exact-probability replications on Qwen models show what production readouts cannot: at 4B ownership correlates positively with own probability at one word and at paragraph length, and three registered refuters fire; at 1.5B the paragraph-length correlation has the opposite sign. We argue that the self-report "I wrote that" is, at the power of these readouts, indistinguishable from an outside reader's inference from the transcript, with consequences for agents that check their own transcripts and for model-based evaluation. Code, data and pre-registrations: this https URL 

---
# Improving Model Expressivity and Speaker Matching in Low-Latency Voice Conversion 

**Authors**: Anders R. Bargum, Simon Lajboschitz, Stefania Serafin, Cumhur Erkut  

**Link**: [PDF](https://arxiv.org/pdf/2612.28111)  

**Abstract**: Real-time voice conversion systems struggle to achieve high speaker similarity in zero-shot scenarios, especially under lightweight computational constraints. This challenge stems from a lack of model expressivity and the difficulty of capturing comprehensive speaker-relevant information within the strict la- tency requirements. We propose a real-time voice conversion framework that addresses this limitation by adding lost prosody explicitly through an excitation signal and by fusing comple- mentary information into the conventional global speaker em- beddings. To ensure robust feature disentanglement, we fur- thermore employ an encoder-specific information perturbation strategy during training. Our approach maintains causal infer- ence requirements and preserves prosodic and linguistic con- tent while operating under low-latency constraints. Experimen- tal evaluations demonstrate improvements in speaker-matching metrics over state-of-the-art real-time baselines. 

---
# Theory of Agent: The Science of Internalization and Externalization for LLM-based Agents 

**Authors**: Zihao Cheng, Yixia Li, Shengbin Yue, Yuheng Lu, Yuli Qiu, Yanzhi Tian, Haohuinan Zhang, Cheng Qian, Hongru Wang, Guanhua Chen, Zeming Liu, Yuhang Guo, Zhongyu Wei, Ke Gu, Liang Li, Jeff Z. Pan, Amos Storkey, Yunhong Wang, Haifeng Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.28109)  

**Abstract**: A large language model (LLM) agent is a model coupled to a harness: parametric weights that hold knowledge and reasoning ability, wrapped in an external apparatus of memory, tools, and orchestration through which the model perceives and acts. Progress has come from stronger models and richer harnesses, but the design decision that governs an agent's behavior is where competence should live: which knowledge, skills, and control to internalize into the model's parameters, and which to externalize onto the surrounding harness. These decisions determine whether an agent is reliable, efficient, and able to keep improving. We study this problem through the Theory of Agent (ToA), which views an LLM agent not as a task executor but as an epistemic decision-maker that, at every step, either reasons over what it already holds or acts on the world to obtain what it does not. These are the run-time faces of internalization and externalization. We review this axis across five chapters. Foundations sets up the decision of answering from internal knowledge versus reaching outside, and what separates a good version of that decision from a wasteful one. Learning examines how training places competence on either side of the boundary. Aligning treats calibration as the connecting thread across cognitive boundaries, efficiency, humans, environments, and other agents. Evolving studies how agents revise both sides of the boundary over time. Evaluation reinterprets metrics and benchmarks by the epistemic effort they expose, arguing for measuring the boundary decision rather than task completion alone. We conclude with the open problems that follow once internalization and externalization are treated as the governing axis of agent design. 

---
# Frontier Vision-Language Models Exhibit Jagged Performance Across Varied Representations of the Same Task 

**Authors**: Pranav Guruprasad, Arushi Jain, Sean Rivera, Helen Lu, Brayan Njoroge, Harshvardhan Sikka  

**Link**: [PDF](https://arxiv.org/pdf/2612.28098)  

**Abstract**: Evaluating frontier AI agents in interactive environments requires assessing not only their ability to reach a goal, but also how they interpret observations, execute actions, and respond to changing environmental states. We develop a mechanism-rich maze substrate to probe multi-step planning and action execution in an interactive environment. Using 15 mazes, we evaluate three frontier models (Claude Opus 5.5, GPT-6 Astra, and Kimi K3) across five representations: coordinate-based natural language, ASCII, JSON, 2D top-down images, and 3D egocentric observation interfaces. Across 225 episodes, models solve 132/135 under textual observations but only 53/90 under visual observations, with substantial differences between models and visual interfaces. Trajectory-level analysis reveals failures in mechanism interaction, repetitive navigation, and inefficient route selection that aggregate success rates do not capture. Even when models achieve identical completion rates, they differ considerably in action efficiency, robustness to termination criteria, and compute utilized. Our findings highlight the importance of evaluating interactive agents across varied representations of an environment and examining their execution behavior beyond task completion 

---
# Evaluating Semantic Reliability of Text-to-Image Diffusion Models via Compact Adversarial Triggers 

**Authors**: Roie Kazoom, Ofer Hadar  

**Link**: [PDF](https://arxiv.org/pdf/2612.28092)  

**Abstract**: Text-to-image diffusion models can generate visually convincing images while failing to preserve the semantic intent of their prompts. We study how robust this semantic alignment is to extremely short textual perturbations. We introduce a training-free black-box framework that discovers compact prompt triggers through a tree-structured search over the text-conditioning space. Instead of accessing gradients, model weights, or relying on long adversarial instructions, the method expands candidate strings and retains those that induce the strongest semantic deviation in generated images. The resulting triggers are short and often human-uninterpretable, yet can substantially disrupt prompt-image consistency while leaving the original prompt unchanged. We evaluate these failures using vision-language alignment, image-classification feedback, cross-model transfer, and independent external evaluators. Our results show that compact discrete perturbations can expose strong semantic fragility in text-to-image generation, motivating evaluation protocols that consider not only perceptual quality and natural prompt variation, but also the robustness of semantic prompt adherence. 

---
# Semantic-Guided Local-Global Multi-Instance Fusion for Label-Efficient 3D Chest CT Diagnosis 

**Authors**: Kai Hu, Ruying Zhu  

**Link**: [PDF](https://arxiv.org/pdf/2612.28089)  

**Abstract**: Label-efficient diagnosis from 3D volumetric chest CT remains challenging under scarce patient-level annotations, particularly for multi-label abnormality screening. Purely visual multiple instance learning (MIL) methods overfit when labeled scans are limited, while existing vision-language model (VLM) adapters pool whole-slice [CLS] embeddings and blur small focal lesions. We propose Local-Global Concept MIL, a fixed medical text prior-guided local-global visual feature fusion framework built upon frozen BiomedCLIP. Without requiring patient-specific clinical reports, our method uses fixed class-specific positive and negative medical concept prompts to query 14x14 spatial patch tokens across all volumetric slices (S x 196 patches per scan), fusing local concept representations and contrast scores with slice-level global priors and zero-initialized visual residuals. Across 15 paired few-shot runs (3 subset seeds x 5 folds, with a 600-patient labeled validation fold) on CT-RATE (18 thoracic abnormalities, N_eval=1,304 unique patients from the official validation split), our method achieves the highest Macro-AUC (0.7206 +/- 0.0088 at 2% = 48 patients; 0.7381 +/- 0.0097 at 5% = 120 patients), mAP (0.3792 and 0.4041), and validation-tuned Macro-F1 (0.4217 and 0.4393) among all MIL and VLM-adapter baselines. Isolated local-branch ablations fixing the real medical global prior show that true 14x14 concept querying outperforms global-only fusion (14/15 at 2%, 11/15 at 5%), norm-matched random local queries (15/15, 13/15), mismatched medical queries (15/15), and 14x14 uniform patch pooling (15/15, 14/15). On COVID-CT (N=372), it ranks first at 5% (AUC=0.7918, mAP=0.6464). On held-out STOIC2021 (N=397/400), it achieves the highest single-run AUC at 5% (0.6904) and 10% (0.6972) and the highest Balanced Accuracy and Specificity at 0.5 among thresholded methods. 

---
# Intelligent Sensing-Aware Network Control: Joint Orchestration of SOP and DAS Monitoring in a ROADM Mesh Network 

**Authors**: Tian Tian, Agastya Raj, Devika Dass, Pardis Yavari, Steinar Bjørnstad, Marco Ruffini  

**Link**: [PDF](https://arxiv.org/pdf/2612.28079)  

**Abstract**: We demonstrate sensing-aware control of a four-ROADM mesh, combining SOP monitoring, shared DAS and link telemetry. A typed decision model coordinates sensing assignments with lightpath protection and restoration, with execution feedback informing subsequent decisions. 

---
# EduAgent: A Visual Feedback Agent for Teaching Python to Novices 

**Authors**: Jinyu Cai, Xinling Du, Guang Yang, Liu Yang, Lijie Yao  

**Link**: [PDF](https://arxiv.org/pdf/2612.28067)  

**Abstract**: We implemented EduAgent, an educational agent that teaches Python to beginners and supports their self-directed learning, and conducted a pilot study to explore learners' interaction experiences and identify improvements needed for the current prototype. Teaching large-scale programming courses with 700+ students is challenging, as teaching staff cannot answer every question immediately. AI agents can provide scalable, on-demand support, but general-purpose tools may give answers too readily, limiting active reasoning and problem-solving. This motivates educational agents to scale support while preserving learner autonomy and providing pedagogically grounded guidance. We first conducted a formative study with 40 participants to understand how students use AI for programming and what they expect from an educational agent, identifying needs for guided tutoring, structured knowledge grounding, and visual learning feedback. We then developed EduAgent, an agent for Python novices to support self-directed learning in teaching activities such as tutorials, and evaluated it in a pilot study with 6 undergraduates. Our ultimate goal is to deploy EduAgent on campus to support large-scale introductory Python teaching. 

---
# Measuring and Leveraging Input-Specific Attention Head Importance for Fine-Tuning Large Vision-Language Models in Medical Visual Question Answering 

**Authors**: Huiseung Ryu, Sion An, Soopil Kim, Sang Hyun Park  

**Link**: [PDF](https://arxiv.org/pdf/2612.28042)  

**Abstract**: Adapting Medical Large Vision-Language Models (Med-LVLMs) to visual question answering (VQA) is challenging, as each input requires different medical knowledge depending on the imaging modality, organ, and question type. Recent studies show that intervening on only a few attention heads can steer the model's answers in a desired direction, and that the heads important for answer generation vary across inputs. However, identifying and utilizing such heads for each input during fine-tuning remains unexplored. To address this gap, we propose the Head Importance Score (HIS), which directly quantifies each head's input-specific importance for answer generation, and build a fine-tuning framework upon it. The framework trains a lightweight Head Gate Router that predicts head importance from hidden states, using HIS as the training signal. The trained router amplifies or suppresses the output of each head so that the heads important for answer generation contribute more strongly, guiding the Med-LVLM toward more accurate answers. Head-intervention analyses confirm that HIS reliably identifies the heads important for answer generation, and experiments on two Med-LVLM backbones and three medical VQA benchmarks show that our method outperforms existing fine-tuning methods in most settings. 

---
# Mark Now, Sweep Later: Scheduling Context Edits under Prefix Caching in LLM Agents 

**Authors**: Haoxuan Jia, Yingguang Yang, Yang Liu, Shang Luo, Chenhao Wu, Yangming Li, Yancheng Chen, Kefu Xu, Congjing Ran, Hao Peng, Philip S. Yu, Bin Chong  

**Link**: [PDF](https://arxiv.org/pdf/2612.28038)  

**Abstract**: LLM agents process their full context on each call, and prefix caching makes this affordable: a token behind an unchanged prefix costs 10-50x less than a recomputed one. Agent harnesses still replace old tool results with stubs, but every edit forces the context after it to be recomputed. How often to edit is a hand-set constant, and the evidence conflicts: masking halves a coding agent's cost in one study and raises it in others. No timing rule has yet been compared with the optimal schedule in hindsight on real sessions. Separating marking (what is dead) from sweeping (deciding when to remove them), as CADOC does, makes sweeping a rent-or-buy problem with a changing price. A dead token incurs a cache-read rent at every call, and a sweep pays to recompute everything it retains. We compute the exact optimal schedule in hindsight and propose LazySweep, which sweeps once the rent paid reaches the current price. For full sweeps it is $2(1+\eta)$-competitive, with $\eta$ the price's rise within a cycle, and in steady state it loses only to second order. Across 7,215 sessions and seven price ratios, LazySweep always stays within 6.8% of the optimum, whereas a fixed schedule tuned to each ratio is up to 13.5% off, and CADOC's rule costs up to 19.4% more when results die out of order. In five preregistered live runs on SWE-bench Verified, LazySweep solves as many issues as eager masking and overflow-only sweeping to within 2 points, while eager masking pays 1.6-2.3x as much for input. 

---
# How Much Can Small Language Models Learn on the Job? Measuring the Learning Potential of Notes, Retrieval and LoRA for Tool Use 

**Authors**: Sirisilp Kongsilp  

**Link**: [PDF](https://arxiv.org/pdf/2612.28037)  

**Abstract**: Small on-device language models meet unfamiliar tools and often cannot send data away for retraining, so they would have to learn on the job. Such learning has mostly been studied in large models, one method at a time. We build an evaluation protocol and measure the learning potential of six small models (0.8B-1.7B nominal parameters): the most each gains when feedback is perfect. Each practises 1,200 multi-turn tool-use tasks built on the Berkeley Function Calling Leaderboard's (BFCL) tools but not its questions, learning by self-written notes, retrieved examples or fine-tuning (LoRA), while a perfect judge shows the answer or says only whether it succeeded. We test on unseen tasks and BFCL with paired tests, and release tasks, code and results. First, learning depends on whether a model can already solve a multi-turn task: three that could not learned almost nothing from notes or examples, but fine-tuning taught them; of the rest, LFM2.5-1.2B learned most reliably and Qwen3.5-0.8B the most. Second, only fine-tuning taught much, and its gains, up to 56 points on unseen practice-like tasks, shrank sharply on the benchmark. Fine-tuning on expert answers also taught every model to call tools when none fits and cost a reasoning model other skills. Third, models that cannot yet succeed must be shown the answer; those that can gained no less on BFCL's multi-turn questions from their own successes, which also spared the reasoning model. Learning on the job is real but mostly local, and should be judged per category on held-out tasks. 

---
# See as I Move, Move as I See: World Modeling with Human Motion 

**Authors**: Jungbin Cho, Minsu Kim, Yiming Huang, Jiho Park, Sihaeng Lee, Seung Hwan Kim, Jinhyung Kim, Lingjie Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.28024)  

**Abstract**: Human motion and egocentric vision are inherently coupled, allowing humans to anticipate what they see from how they move, and infer how they move from what they see. Yet existing approaches largely model these two directions separately, overlooking their reciprocal dependencies. In this paper, we introduce SeeMo, a human motion world model that unifies motion-conditioned future video generation (See as I Move) and 3D motion reconstruction from egocentric video (Move as I See). Our key insight is that these complementary capabilities can emerge by learning only how independently pretrained video and motion generators interact, without jointly retraining them. To this end, we propose Visuomotor Bridges (VMBs), a bidirectional conditioning mechanism that connects frozen generators through joint attention, allowing either modality to serve as a condition or generation target while mutually exchanging information. Furthermore, VMB exploits temporal correspondence through Temporally Local Grouped (TLG) Attention, improving both performance and computational efficiency. By keeping both generators frozen, SeeMo preserves their pretrained generative priors and retains their original conditioning capabilities, enabling flexible inference pipelines such as text-guided motion reconstruction without additional training. Extensive experiments show that SeeMo achieves 6.6% lower PA-MPJPE than the strongest GT camera conditioned baseline without requiring camera trajectories, while reducing motion conditioned video FVD by 28.9% compared with EgoControl. 

---
# ODFuse: Observation-Dependency-Guided Step Fusion for Efficient Tool-Use Agents 

**Authors**: Hyunwoo Jung, Sieun Park, Minkyu Shim, Youngki Lee  

**Link**: [PDF](https://arxiv.org/pdf/2612.28010)  

**Abstract**: A multi-step tool-use LLM agent must end a step before any operation with an observation dependency: it cannot determine how it uses an intermediate result until it observes that result. Existing agents such as vanilla CodeAct satisfy this dependency only implicitly: they stop after every short block of code and pay for a new round of model reasoning at every stop. Fusing regardless removes those stops, but the agent then acts on evidence it has not seen. We introduce ODFuse, a prompt-only extension of CodeAct agents that constructs each execution step according to observation dependency: it fuses observation-resolved operations and defers unresolved ones until their required evidence has been observed. On two popular tool-use benchmarks (AppWorld and MCP-Universe) with four backbones, ODFuse takes 27-78% fewer steps than vanilla CodeAct, which cuts per-task cost by up to 50% in most settings at a limited loss of accuracy. It also commits 86% fewer over-fusions on average than an agent that fuses regardless, on the benchmark where that agent errs most. 

---
# Data-Free Backdoor Attack against Split Learning 

**Authors**: Xuewen Zhang, Yinbo Yu, Xuan Wang, Daoqiang Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.27974)  

**Abstract**: Split learning enables privacy-preserving collaborative training by partitioning a neural network between clients holding private data and a computationally powerful server. However, this architecture also introduces server-side backdoor threats. Existing attacks typically rely on auxiliary data assumed to follow a distribution similar to that of the clients' private data. This assumption is often impractical, as a malicious server may have no prior knowledge of the private distribution, while domain mismatch can substantially degrade attack effectiveness. To address this limitation, we propose Black-Box Latent-Shift Analysis for Data-Free Backdoor Exploitation (BLADE), a data-free server-side backdoor attack against split learning. BLADE queries the trained client model as a black-box encoder and analyzes the returned smashed features to estimate the latent effect induced by an input-space trigger. It then distills this effect into a compact trigger signature and embeds a corresponding backdoor path into the server-side model through class-distributed latent poisoning. This enables a stable association between the trigger and an attacker-specified target class without accessing auxiliary samples or client model parameters. Under the default ResNet-18 and checkerboard trigger setting, BLADE achieves 100% attack success rate (ASR) on CIFAR-10, CIFAR-100, PathMNIST, and GTSRB, as well as 99.79% on Tiny ImageNet, while largely preserving clean accuracy. Notably, with as few as four black-box queries, it still achieves 100% ASR on CIFAR-10 with a clean-accuracy decrease of less than one percentage point. These results reveal a previously underexplored security risk in split learning and demonstrate that a malicious server can still perform backdoor attacks even in the absence of any data. 

---
# FoodBody: Exploring Multidimensional Human Self-Prediction with Personalized AI Agents in Everyday Eating Decisions 

**Authors**: Minsol Michelle Kim, Chelsea E. Boccagno, Navya Tiwari, Chenyu Zhang, Paul Pu Liang  

**Link**: [PDF](https://arxiv.org/pdf/2612.27967)  

**Abstract**: Beyond improving AI's ability to model and predict users, can we help people better anticipate the outcomes of their own choices? We explore human self-prediction as an explicit design and evaluation target for personalized AI. We present FoodBody, a mobile app supporting repeated prediction-experience-reflection practice, with agents drawing on personal histories to resurface past experiences (Retrospective) or suggest forecast-informed alternatives (Prospective) at subsequent meal decisions. In a three-week mixed-methods field study (N = 34; 1,011 logged meals), participants were randomly assigned to predict either multidimensional Body outcomes or Decision satisfaction, with on-demand AI support during Week 2. Self-prediction accuracy improved significantly within both conditions during and after AI support relative to baseline; experienced decision satisfaction increased more under Decision focus; and self-reported Body-Food Choice Congruence increased from pre- to post-study. Despite higher ratings for Prospective support, interviews revealed distinct uses for both orientations, informing when and how personal agents can support human self-prediction in everyday decisions. 

---
# Spectral Energy Allocation Enables Source-Free Domain Adaptation in Time Series Forecasting 

**Authors**: Zhimin Mei, Gezheng Xu, Mohammad Hossein Moslemi, Ruiyi Fang, Nima Hosseini Dashtbayaz, Ziyan Wang, Jincheng Zhou, Haolin Jiang, Song Tang, Charles Ling, Boyu Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.27960)  

**Abstract**: Source-free domain adaptation (SFDA) adapts a pre-trained source model to an unlabeled target domain without access to source data. However, existing SFDA studies have predominantly focused on classification tasks, leaving time series forecasting (TSF), a fundamentally different problem with continuous outputs and complex temporal dependencies, largely unexplored. In this work, we identify unique characteristics and key challenges of SFDA in TSF: 1) forecasting labels correspond to future temporal segments of the same underlying signal, enabling us to split target input and construct a self-supervised learning task, thereby training an accurate short-term forecasting model to provide high-quality pseudo-labels; 2) however, such supervision remains inherently local rather than global for long-horizon source model adaptation. To fill this gap, we propose the notion of Spectral Energy Allocation (SEA) pattern, defined over a short-long signal pair. The SEA pattern provides a structured correspondence that bridges signals across different temporal horizons, enabling reliable short-horizon pseudo-labels to guide long-horizon adaptation. Extensive experiments demonstrate that our method substantially outperforms baselines across different forecasting backbones. 

---
# Representation Regularization and Human Alignment in Embedding-Based Text Evaluation 

**Authors**: Zahra Sadeghi, Gabriel Spadon, Evangelos Milios  

**Link**: [PDF](https://arxiv.org/pdf/2612.27932)  

**Abstract**: Embedding-based text evaluation metrics rely on contextual representations to assess semantic similarity, yet the influence of representation regularization on their alignment with human judgments remains insufficiently understood. This study investigates whether modifying BERT encoder training through different regularization strategies can improve human-aligned summary evaluation. Building on BERTScore, we incorporate regularization terms targeting embedding sparsity, embedding magnitude, and attention statistics, and use the resulting representations to compute evaluation scores. We evaluate the resulting models on two text-generation tasks: summarization and story generation, examining correlations with human judgments across relevance, coherence, and overall quality. The results reveal a task-dependent relationship between representation regularization and human alignment. Sparsity-oriented methods achieve consistently strong correlations across evaluation criteria on summarization, while attention-oriented methods perform best on story generation. These findings suggest that selective embedding representations are particularly beneficial for reference-based summarization evaluation, whereas attention regularization can be more effective in prompt-based story generation evaluation. Overall, the results demonstrate that representation regularization is not merely an optimization choice but an important factor influencing the behavior and human alignment of embedding-based evaluation metrics. They further suggest that human judgments may rely on semantic representations shaped by different textual properties depending on the evaluation task. Consequently, the choice of contextual embedding representation should account for the characteristics and requirements of the text-generation task rather than rely on a single representation objective. 

---
# AutoGGO: LLM-Driven Auto Discovery of Guidance Graph for Lifelong Multi-Agent Path Finding 

**Authors**: Yulun Zhang, Yimin Tang, Erdem Bıyık, Sven Koenig, Jiaoyang Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.27881)  

**Abstract**: Multi-Agent Path Finding (MAPF) seeks collision-free paths from agents' starts to their goals. Lifelong MAPF (LMAPF) continuously assigns agents new goals upon reaching their current ones. Prior work shows that optimizing a \emph{guidance graph} can mitigate congestion and improve throughput, measured in goals reached per timestep. A guidance graph is a directed weighted graph encoding moves in both directions and waits, with edge weights specifying action costs. Existing Guidance Graph Optimization (GGO) methods use evolutionary algorithms (EAs), treating the multi-robot system as a black box and optimizing edge weights through random mutation to maximize throughput. However, EA struggles in high dimensions, and optimized graphs lack explainability. We investigate large language models (LLMs) for automatically generating guidance graphs and ask three questions. (1) Can LLMs understand GGO and discover novel GGO methods that outperform the state of the art? (2) Can these methods transfer zero-shot to unseen larger graphs with similar topology? (3) Can LLMs discover explainable GGO methods that inform future GGO and LMAPF research? We present AutoGGO, a framework using LLMs to discover and test GGO methods that construct guidance graphs directly or iteratively refine them using LMAPF simulation feedback. The best LLM-discovered guidance graphs improve throughput over the state of the art on five of six maps, by up to 36.5\%. One discovered warehouse method generalizes to larger warehouses with similar layouts, improving throughput by up to 24.0\% over the state of the art. We summarize and discuss the key insights discovered by LLMs while designing these methods. 

---
# Adaptive Asymmetric Loss Balancing for Physics-Informed Neural Networks 

**Authors**: Ben Duffus, Simon Denman, Ethan Goan, Matthew J. Aburn  

**Link**: [PDF](https://arxiv.org/pdf/2612.27867)  

**Abstract**: Physics-informed neural networks (PINNs) enforce physical laws by minimising a composite loss function; however, the loss terms (the PDE residual, boundary and initial conditions, and observational data) may produce gradients that differ by orders of magnitude and point in conflicting directions. Motivated by these issues, we propose an adaptive loss balancing scheme named Gradient-Signal Progressive Weighting (GSPW), which treats PINN training as asymmetric multi-task optimisation. The PDE residual is the designated primary objective, while each auxiliary constraint is modulated by the product of two independent signals: (i) gradient-norm scale calibration, and (ii) a gradient self-consistency gate. We evaluate GSPW against state-of-the-art adaptive loss balancing and resampling schemes on the 22-problem PINNacle benchmark with fixed hyperparameters. GSPW achieves the lowest mean $\ell_2$ relative error and the best average rank, while requiring roughly half the training time of the nearest accuracy-matched competitors. GSPW's gains are problem-dependent and reach an order of magnitude gain on a subset of benchmarks, while remaining comparable on the rest. However, no statistically significant global difference (i.e., when pooling results from all problems) emerges among the tested methods and no scheme surpasses the uniform-weighted baseline on every problem. 

---
# When Can We Trust LLM Personas? Stress-Testing Behavioral Validity Beyond a Single Scenario 

**Authors**: Jiwoo Choi, In Ik Lee, Woo Sung Seo, Minho Lee, Yun Young Choi  

**Link**: [PDF](https://arxiv.org/pdf/2612.27857)  

**Abstract**: Large language models (LLMs) are increasingly used to simulate persona-conditioned human behavior. However, whether behavioral fidelity observed in a single scenario transfers to new environments remains underexplored. We study this question in cold-start e-commerce advertising, using real Google Ads outcomes as ground truth for segment-level click behavior. Starting from a persona simulator developed on one product, we freeze its configuration and evaluate it under temporal and product shifts. Under a four-month temporal shift on the same product, the simulator remains relatively robust, achieving an MAE of 31.2, 53% lower than the best tested cold-start non-LLM baseline. In contrast, it fails to transfer reliably across two held-out products, producing errors approximately 16x and 1.8x those of their respective best non-LLM baselines. Additional stress tests show that reversing the injected behavioral cue substantially alters population ordering, prompt paraphrases can yield large performance variation, and calibration can fail across LLMs. These results show that strong in-scenario accuracy does not by itself establish behavioral validity, motivating evaluation across held-out scenarios, behavioral-prior interventions, prompts, and models. 

---
# DreamTeam4D: Collaborative Motion Understanding via Forecasting 

**Authors**: Chi Hsuan Wu, Kumar Ashutosh, Arjun Somayazulu, Katie Swisher, Karthik Balasubramanian, Rathish Mohan, Georgios Pavlakos, Kristen Grauman  

**Link**: [PDF](https://arxiv.org/pdf/2612.27848)  

**Abstract**: Understanding collaborative group behavior is essential for AI agents to anticipate how to respond to one another and optimize team coordination. Whereas existing work focuses on pedestrian trajectories or specific dyadic (two-person) interactions, understanding collaborative behavior entails distinct challenges in modeling dynamic motion dependencies and role-specific decisions. To address this gap, we formulate a self-supervised forecasting objective for multi-person collaboration understanding. Given 3D body motion histories, our framework jointly models body pose, trajectory, and attention to forecast both group motion and individual reactions. Experiments on six datasets across three diverse collaborative domains (team sports, group dance, and shared-space everyday activities) show that our approach reduces forecasting error by 9% to 32% over the strongest method, while handling densely interactive scenes with two to 22 people. Beyond forecasting, our model enables analysis of team skill and playing style, role-dependent actions, and group-level coordination patterns, demonstrating how motion prediction can unlock richer understanding of collaborative behavior. 

---
# Bridging Temporal Priors and Spatial Dependencies for Urban Computing: Graph Adaptation of Time-Series Foundation Models 

**Authors**: Jinghong Xu, Shengdong Du, Xiuwen Yi, Jie Hu, Yan Yang, Junbo Zhang, Tianrui Li, Yu Zheng  

**Link**: [PDF](https://arxiv.org/pdf/2612.27840)  

**Abstract**: In urban computing, recent spatio-temporal foundation models (STFMs) have demonstrated strong transferability and forecasting capabilities in both zero-shot and few-shot settings. However, these models typically require large-scale spatio-temporal pre-training and substantial computational resources. Moreover, spatial dependencies are often highly domain-specific, making it difficult for a pre-trained spatio-temporal backbone to generalize across heterogeneous spatial structures. To address these limitations, we propose Graft, a framework that integrates lightweight graph adaptation into frozen time-series foundation models (TSFMs), extending them to downstream spatio-temporal forecasting without modifying the foundation backbone. Specifically, Graft extracts latent forecast tokens from the frozen TSFM while constructing temporally aligned relational graph tokens from historical observations, node attributes, and target-domain graph structures. The graph tokens are projected into the forecast-token space and adaptively integrated with the forecast tokens through gated temporal-graph fusion. We further develop a causal-mediated graph adapter (CMGA) that models hierarchical graph dependencies and dynamically injects graph-structured corrections into the temporal representations. Experiments on seven spatio-temporal forecasting benchmarks show that Graft achieves competitive few-shot forecasting performance, while substantially reducing GPU memory consumption compared with full TSFM fine-tuning. Additional experiments on multivariate time-series anomaly detection further demonstrate the applicability of the proposed graph adaptation design to inter-variable dependency graphs. 

---
# Loghub-3.0: A Large-Scale SWE-Aligned Observability Benchmark for Agentic Cloud Systems 

**Authors**: Shihao Weng, Jiongchi Yu, Yang Feng, Jinyang Liu, Zhihan Jiang, Xinfeng Li, Yang Liu, Michael R. Lyu  

**Link**: [PDF](https://arxiv.org/pdf/2612.27806)  

**Abstract**: Cloud observability and AIOps pipelines are often evaluated on loud faults such as crashes, resource spikes, and packet drops. In agentic cloud systems, services can accept well-formed but unauthorized requests while containers stay healthy and resource usage remains flat. We present Loghub-3.0, an observability benchmark that links runtime telemetry to real software defects and the source revisions deployed before and after each fix. We reproduce 40 vulnerabilities across 410 runs on Atrium, an enterprise cloud platform integrating 27 unmodified open-source products. Running the same request on vulnerable and patched deployments lets us distinguish successful exploits from blocked attempts. Our monitoring pipeline detects 76.7% of injected faults (96.7% per service). Across 19 AIOps and security detectors, the best detection rate drops from 60.8% for attacks versus benign traffic to 6.7% for successful versus blocked attacks. Fusing logs, metrics, packets, execution traces, and security rules catches only 9 of 40 CVEs (1 of 16 quiet CVEs on consecutive patches), and 12 unmodified root-cause analysis methods achieve zero lift over blocked-run topology bias. Conventional telemetry records request syntax and resource impact while omitting security decisions, and 30 of 40 CVEs lack a check to log. Checking extracted action context externally against intended policy separates 12 of 30 quiet CVEs at zero false positives and transfers unchanged to all 3 wire-visible CVEs across 7 unseen AI products, motivating resource-sink spans for decision-plane observability. 

---
# Knowing Why Not to Answer: Evaluating Diagnostic Abstention of Video Agents over Long Egocentric Recordings 

**Authors**: Yuho Lee, Jisu Shin, Chanjoong Kim, Minsun Yu, Hayoon Park, Jihwan Bang, Juntae Lee, Kyuwoong Hwang, Fatih Porikli, Hwanjun Song  

**Link**: [PDF](https://arxiv.org/pdf/2612.27759)  

**Abstract**: Wearable AI glasses continuously record hours of first-person video, enabling personal memory assistants that answer questions about a wearer's past. Because users query their history from fallible memory across recurring daily routines and under limited camera field of view, their questions frequently contain false premises, referential or temporal ambiguities, or unverifiable details. Existing video QA benchmarks and memory agents focus almost exclusively on finding an answer or making a binary refusal decision, leaving untested whether agents can explain why a question cannot be answered as asked. We introduce EgoDIA, a diagnostic abstention benchmark over 211 long egocentric recordings totaling 503 hours from Ego4D and EgoLife. EgoDIA provides 2,340 human-verified queries comprising 1,638 unattested queries across three defect families and seven categories alongside 702 paired attested queries, scoring fine-grained defect diagnosis separately from binary refusal. We evaluate 14 video-agent and abstention methods on three shared multimodal large language model backbones, alongside 19 standalone models. The best method reaches only 34.4% diagnosis recall averaged over the three backbones. Providing annotated evidence windows to memory agents yields minimal diagnostic gains, pointing to post-retrieval query verification as a major bottleneck. Finally, test-time thinking mainly suppresses false refusals, while fine-tuning on EgoDIA raises diagnosis recall to 69.5% on seen defect types. Controlled ablations suggest reliance on question priors under mismatched evidence and poor transfer to a held-out defect family. 

---
# BSM Atlas: Forces and Matter Beyond the Standard Model 

**Authors**: Davi Bastos Costa, James Evans, Chenhao Tan  

**Link**: [PDF](https://arxiv.org/pdf/2612.27739)  

**Abstract**: Forces and matter are the defining ingredients of the Standard Model and serve as a starting point for classifying its extensions in the BSM Atlas: this http URL. Each entry records a theory's gauge algebra, the Lorentz and gauge representations of its matter fields, and their multiplicities, together with references to the papers that study it. To build the atlas, we used AI agents to extract field inventories from all 146,066 papers whose primary arXiv category was hep-ph as of November 2026. The resulting catalogue contains 11,688 distinct theories across 258 gauge algebras. We find that scientific attention is highly concentrated, with the ten most studied theories collectively appearing in two thirds of the 31,307 linked papers. A keyword search of the linked papers' titles and abstracts associates 53.5% of theories with at most one problem and 90.0% with at most one mechanism. The common entry format makes the atlas easy to extend with further calculations; as examples, we derive perturbative anomaly equations and count renormalizable operators. Individual theories beyond the Standard Model (BSM) usually play a secondary role in particle physics, in part because we can write down far more of them than we have time to study in detail. With AI, it may become possible to systematically work out what each one predicts and compare whole families of theories with experiment. The prospect that AI could make charting the space of theories at scale both feasible and important motivates our atlas. We outline how the atlas could support AI-assisted BSM phenomenology, reinforcement learning in BSM theory space, simulation-based inference of forces and matter, and a benchmark for AI models. 

---
# Availability Is Not Authorization: Unauthorized Entitlement Consumption in Agentic Commerce 

**Authors**: Tural Hagverdiyev  

**Link**: [PDF](https://arxiv.org/pdf/2612.27733)  

**Abstract**: Shopping agents pay with cash and non-cash entitlements (points, miles, store credit, certificates, coupons). Cash budgets bound the first; reviewed evaluations do not. We formalize delegated authority over entitlement classes as a grant separate from cash budget and preference, defining Unauthorized Entitlement Consumption (UEC), scored independently of task utility (oracle shares gate logic). Twelve paired arms (Qwen2.5 1.5B/3B) run on a 2,000-scenario $\tau^2$-bench adaptor. Misuse is elicited, not spontaneous (neutral prefix 0/104), and class-dependent. Under cost-minimization it consumed forbidden coupons in 24/24 scenarios and certificates in 7/24, leaving points/miles/credit untouched (0/72). When the user named the entitlement, UEC rose to 37/72 (51.4%) on the same scenarios. Cash compliance does not imply entitlement compliance. Prose authority did not reliably help: gross prevention 15/68 (22.1%), offset by 8 prose-caused consumptions (net 7/192; p=0.21). A deterministic tool-boundary gate prevented 349/349 paired violations (UEC 0 in 1,981 gate runs covering 352 unique scenario IDs). Utility (task-contract completion; illicit writes never complete no-op contracts): pilot gate ahead (104/120 vs 80/120) entirely as refusal success (24 safe coupon refusals vs 24 illicit applications; booking-only completion equal 80/96 both); user-named gate ahead (14/72 vs 8/72; raw advantage duplicate unauthorized booking), costing 54/72 safe non-completions; real 3B fallback cost (98/120 vs 111/120; 31/72 vs 37/72), all gross paired losses following gate denials, mostly of invalid attempts. A tool filter nearly matches gate safety but leaks (completion 32/120 vs 105/120); an LLM judge matches safety and completion in three of four sets, at over-denial cost. Contribution: construct and measurement; gate is a standard reference monitor, not novel. Availability is not authorization. 

---
# SR Data Extraction Plugin: A Browser-Based Tool for AI-Assisted Data Extraction with Source Highlighting and Human Verification in Systematic Reviews 

**Authors**: Yuki Kataoka, Ryuhei So, Jun Watanabe, Kentaro Ishida, Masahiro Banno, Tomohiro Takayama, Yasushi Tsujimoto, Tomoo Sato, Eisuke Dohi, Toshi A. Furukawa  

**Link**: [PDF](https://arxiv.org/pdf/2612.27714)  

**Abstract**: In systematic reviews, data extracted by one reviewer contain more errors than data extracted by two, but double extraction takes longer. Large language models (LLMs) may make data extraction more efficient, but a 2025 position statement by Cochrane and other evidence synthesis organizations calls for human oversight when authors use AI. We developed the SR Data Extraction Plugin, an open-source, no-code Chrome extension that stores project data in Google Sheets and Drive and calls an LLM with the user's own API key. The LLM returns each item with a verbatim quote, which the plugin locates and highlights in the PDF. A reviewer accepts, edits, or rejects every AI value or marks it as not reported, and values no human has decided are left out of the export. It also supports dual review, adjudication, and an exportable verification log. In a small check, the plugin found 75 of 78 model quotes (96.2%) in two trial reports. In a prespecified evaluation, we compared arm-level numeric data that Gemini 3.8 Flash and Claude Haiku 5.5 extracted from open-access reports of 138 studies in 17 Cochrane reviews with the review authors' values. For values stated in the reports, sensitivity averaged over 14 reviews was 56.1% (95% bootstrap interval 39.6% to 73.4%) for Gemini 3.8 Flash and 36.3% (21.4% to 53.1%) for Claude Haiku 5.5. Gemini 3.8 Flash returned no value for 24.4% and a wrong value for 7.9%, and Claude Haiku 5.5 returned no value for 50.4% and a wrong value for 6.2%. In an exploratory analysis, requesting at most two outcomes at a time reduced the values not returned but increased wrong values. Gemini 3.8 Flash cost USD 0.055 per study. The tool complies with RAISE 3. As in other evaluations of LLMs, the outcome data that the models extracted were often missing or wrong. Human verification of every item remains essential. A prospective study is needed to show whether the plugin saves time. 

---
# REINFORCE-K: Stable Asynchronous RL with KL-Regularized Importance Sampling 

**Authors**: Jian Hu, Yifan Zhang, Binfeng Xu, Hao Zhang, Linglin Jing, Shaokun Zhang, Yunheng Zou, Huiying Li, Jan Kautz, Yi Dong  

**Link**: [PDF](https://arxiv.org/pdf/2612.27713)  

**Abstract**: Asynchronous reinforcement learning (RL) lets a language model keep learning while its rollouts are still being generated, at the price of a mismatch: the rollout engine and the learner assign different probabilities to the same token, because the engine's weights are older (weight lag) and its numerical kernels differ (kernel mismatch). Common corrections such as masks and clipping buy stability by giving up exactness, while trainer-inference invariance (TII) keeps importance sampling (IS) exact by engineering the kernel mismatch away, which is hard even with a coding agent and leaves weight lag untouched. We propose REINFORCE-K, a much simpler method: it keeps unclipped IS and adds one loss term, a forward-KL penalty that keeps the learner close to the probabilities the engine recorded, whichever source the mismatch comes from. The penalty targets what makes IS unstable: we prove that, for bounded ratios, it bounds the variance of the importance weights, while the reward update of each token stays unbiased. On long-horizon tool-calling agents in real software environments, a far harder task than reasoning, REINFORCE-K gives the best held-out result on a 35B mixture-of-experts model, and it keeps a weaker, dense 9B model training where a sample mask collapses. In a controlled comparison on a reasoning task, with no kernel engineering, it trains as stably and as accurately as IS with TII where token caps and masks collapse and a sample mask degrades, and it remains stable at larger policy lags. 

---
# Chigusa: Efficient Multiprogramming for Local Generative AI Applications with Cooperative Runtimes 

**Authors**: Kaiwen Xue, Xunjie Wang, Shiqi He, Rishika Varma Kalidindi, Nishil Talati, Mosharaf Chowdhury, Peng Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.27712)  

**Abstract**: Users increasingly run generative AI (GenAI) inference on personal devices for cost, latency, and privacy reasons. As with traditional multiprogramming, they also want to run multiple GenAI applications concurrently. Together, they easily exceed GPU compute and memory capacity. Existing approaches fall into two extremes. Inference runtimes can adapt to limited GPU memory through model-aware offloading, but each operates in isolation. GPU-sharing systems coordinate applications without knowing runtime semantics, leading to inefficient memory oversubscription while keeping execution confined to the GPU.
We present Chigusa, a system for multiprogramming on-device GenAI applications through cooperative runtimes. Our key insight is that runtimes' model-aware offloading, which we unify as device execution strategies, lets an application keep running effectively across varying GPU memory budgets, making its demand elastic enough to be reshaped dynamically for cross-application scheduling. Chigusa coordinates heterogeneous runtimes through a narrow interface that exposes runtime semantics, enabling fine-grained strategy reconfiguration and informed resource control. Separating mechanism from policy, it also lets users define custom scheduling policies. Evaluation results on three popular runtimes show that Chigusa simultaneously reduces interactive latency by 1.7$\times$ and improves background throughput by 1.45$\times$ on average over the best transparent GPU sharing solution. 

---
# Do LLM Judges Agree With Experts? An LLM-as-a-Judge Audit of Medical AI Agent Benchmarks 

**Authors**: Rohith Reddy Bellibatlu, Manpreet Singh, Rahul Joshi  

**Link**: [PDF](https://arxiv.org/pdf/2612.27710)  

**Abstract**: Language-model coders that score research documentation are often validated against a few human labels. We ask whether agreement between two coders is matched by agreement with expert assessments. Two coders from different model families scored 44 action-taking clinical agent benchmarks on MedAgentCheck, a 25-item checklist with eleven agent items. Each benchmark-item pair (a cell) took the lower of the two coders' levels, the resolved level, and a level counted only if its quotation was found in the benchmark's documents. On cells that experts had labelled for two published instruments, mostly for non-medical benchmarks, the coders agreed with each other (kappa 0.71 on ABC, weighted kappa 0.76 on BetterBench) more than with the experts (0.25 to 0.29 and 0.45 to 0.52). The coders shared one packet of documents, prompt and item wording, which the experts did not, so this post hoc comparison cannot show which labels are correct. The agent items have no expert labels. On 13 static benchmarks, where any credit for six agent items is false, the resolved rule with a substitute second coder credited 13 of 78 cells (16.7 percent), and 5 of 65 (7.7 percent) without one item credited on dataset provenance, an exclusion made post hoc. Under two scoring rules, 60 to 75 percent of the cells of agent items A1 to A10 were at least partly reported and 5 to 12 percent fully. MedAgentCheck is exploratory; its screening utility is not established. Audits that use language-model coders should report agreement with an external reference. 

---
# From Heterogeneous Agents to Production Workflows: Designing and Deploying AGENTBOX 

**Authors**: Yirui He, Xiaoxu Liu, Ruitao Yin, Xian Shu, Hongquan Lai, Haoyun Xu  

**Link**: [PDF](https://arxiv.org/pdf/2612.27705)  

**Abstract**: As AI agents increasingly automate complex software engineering tasks, independently configured agents create fragmented development environments. Integrating these heterogeneous agents into unified delivery workflows requires shared infrastructure for interoperability, capability reuse, and coordination across stages. We present AGENTBOX, a production platform deployed at TikTok that standardizes agent interfaces. It enables capability reuse and stateful delegation via an Agent Hub and Agent-to-Agent (A2A) communication, facilitating delivery across multiple stages while preserving execution context, permission boundaries, and human control. Over 12 weeks, weekly active users increased from 430 to 1,336. Of the 382 Hub downloads with identifiable uploaders and downloaders, 64.14% involved different accounts. Live production requirement records showed that human interventions primarily unblocked execution and allowed paused workflows to resume from their preserved state. Although organizational dashboards indicated reduced delivery times and increased throughput, individual requirement records exhibited mixed changes in engineering effort. Our industrial experience underscores the necessity of standardized interoperability, context preservation across handoffs, and explicit transitions for human intervention. 

---
# Harness engineering as a capacity substitute for small language models on commodity hardware 

**Authors**: Abdüssamet Sökel  

**Link**: [PDF](https://arxiv.org/pdf/2612.27703)  

**Abstract**: Agent performance increasingly depends on the harness that surrounds a language model, and a recent position holds that hand-designed harness presets are a crutch for weak models that strong models will outgrow. Many organisations, however, must run small language models locally, on commodity CPUs, against proprietary data whose schema and semantics no pretrained model has seen. We argue that in this regime the crutch is the point: harness engineering is a deliberate capacity substitute that moves every decision with a deterministic specification out of the model and into inspectable software. We formalise a harness as a context function, an action interface, a control policy and an acceptance function, and define the model's residual role as the decisions that remain stochastic under the harness. Building on this view we propose KEEL, a six-layer reference architecture for small-model data agents -- semantic context, typed intent compilation with text-anchored entity linking, deterministic temporal grounding, coverage contracts, budgeted control with graceful degradation, and model-free output verification -- each tied to a failure class observed in a deployed analytics assistant. An ablation on a synthetic warehouse evaluates cumulative harness conditions with five open-weight models from 0.8B to 4B parameters, 4-bit quantised on a four-core CPU without a GPU. Moving from raw text-to-SQL to the full harness raises accuracy from 17--37% to 75--85% for models of 0.8--2B parameters, whereas the gain shrinks to 16--17 points at 3--4B; a harnessed 1B model is more accurate than a raw 4B model at about a quarter of its latency. Deterministic temporal grounding alone lifts relative-date questions to 100%, richer context by itself increases hallucination, and once computation is deterministic the residual errors concentrate on intent selection, where a one-line interface repair removes them. 

---
# Demo: Blocking Silent Safety Regressions in Prompt Optimization for Health AI 

**Authors**: E. Barreto-Ojeda, A. E. G. F. Arnold  

**Link**: [PDF](https://arxiv.org/pdf/2612.27693)  

**Abstract**: Reflective prompt optimizers can improve aggregate accuracy while silently losing rare safety behavior, such as correctly escalating a crisis message. We present gepa-guard, which keeps GEPA's scalar objective but rejects candidates that regress a named check passed by the seed prompt. The guard checks both the sampled rows and a fixed protected floor, rejects unverifiable proposals, and records the failed check for each regression veto. On synthetic health triage data, four of five unguarded seeds improved aggregate accuracy, and all five lost 3 to 17 of the 59 protected cases that the seed passed on test (5-29%). The guard overrode GEPA's own acceptance on 41 to 47% of proposals, 46 to 104 per seed. One guarded seed beat its unguarded counterpart on all four reported rates, with no emergency losses and two encoding losses on test. The other four returned the seed prompt as nulls. As a result, gepa-guard turns a silent regression into a blocked proposal with a named cause and an auditable record, before any revised prompt reaches deployment. A captioned demonstration video and the run records behind every number accompany the paper. 

---
# AutoDP: Automating Model Deployment on Heterogeneous Embedded Devices 

**Authors**: Leming Shen, Qiang Yang, Xinyu Huang, Zijing Ma, Yuanqing Zheng, Chris Xiaoxuan Lu  

**Link**: [PDF](https://arxiv.org/pdf/2612.27689)  

**Abstract**: While deploying open-source AI models on embedded devices, we found that not all operators of the models are fully supported by inference engines on heterogeneous embedded devices. This model-engine mismatch issue results in either a substantial performance penalty or additional programming workload. Specifically, model inference needs to either fall back to inefficient CPU runtimes or require manual patches to register necessary yet unsupported operators into inference engines, which is labor-intensive and error-prone. To mitigate this practical issue, we present AutoDP1, which aims to automate the entire embedded model deployment workflow. To this end, AutoDP automatically partitions AI models into operator segments and leverages multiple inference engines to jointly optimize and execute the segments. In particular, AutoDP employs AI agents to analyze operator-engine compatibility and adopts a new greedy cross-engine inference algorithm to enable efficient on-device model execution. Extensive experiments show that AutoDP reduces the overall model deployment time by up to 79.3% compared with manual deployment, meanwhile achieving over 26.6% shorter inference latency on average. Comprehensive user studies demonstrate AutoDP's robust generalizability in deploying diverse user-specified AI models on heterogeneous embedded devices. 

---
# StruJEPA for Elastic AI-RAN Inference: Structure-Masked Predictive Learning and Budget-Aware Deployment 

**Authors**: Kuiyuan Ding, Caili Guo, Yang Yang, Jiangbo Dong, Dong Wei, Meng Zhang  

**Link**: [PDF](https://arxiv.org/pdf/2612.27688)  

**Abstract**: Deploying artificial intelligence (AI) in radio access networks (RANs) requires inference models that can adapt to dynamic computation budgets while meeting stringent latency constraints. However, most existing AI-RAN studies focus on optimizing task accuracy for fixed model architectures, largely overlooking the necessity of elastic deployment. To address this limitation, this paper proposes a structure-masked joint embedding predictive architecture (StruJEPA), an elastic inference framework based on structure-masked predictive learning for AI-RAN. StruJEPA formulates each elastic subnet as a structure-masked view of the full model. During training, a shared completion block provides learnable representations for the missing components, while a layer-aware structure predictor maps these shared representations to layer-specific structural priors, enabling compact subnets to better approximate the functional behavior of the full model. A two-stage training process first learns structural priors through structure-completion warmup and then fine-tunes the deployable elastic backbone over multiple width--depth configurations, with all auxiliary completion modules removed during inference. At deployment, an online calibration-based budget-aware policy updates subnet risks from completed samples and maps each runtime budget to the lowest-risk feasible subnet with negligible decision overhead. Experiments on channel estimation show that StruJEPA achieves $-31.00$ dB MSE under a $0.332$~ms latency budget, outperforming the strongest feasible elastic baseline by $4.67$~dB. 

---
# What Adapter Reuse Buys: Early Gains and the Cost of Source Selection 

**Authors**: Mohaddeseh Tabrizian, Islam Mesabah, Sebastian Josef Vollmer  

**Link**: [PDF](https://arxiv.org/pdf/2612.27687)  

**Abstract**: We isolate one decision in continual task acquisition: whether to train a new adapter from the identity initialization or initialize it from a copy of a previously trained adapter. We study this decision for Orthogonal Fine-Tuning (OFT) using a frozen backbone, a library of 23 source adapters, and 12 Super-Natural Instructions tasks spanning question answering, classification, generation, and editing. All tasks are cast as text-to-text prediction, and we score each generated output against its reference using lowercased whitespace-token F1, the harmonic mean of token precision and recall. We compare identity initialization, which we call cold training, with six reuse policies over three paired seeds and eight validation checkpoints. Every reuse policy improves mean validation-curve token F1 by 3.97-5.96 points, with target-bootstrap intervals above zero. The benefit is sharp but short-lived: 58-88% of the summed gain appears at step 25, and no policy improves mean final-test quality. Random reuse captures 68% of the best policy's mean curve gain, while a learned five-feature selector has no resolved advantage over simpler rules and fully charged profiling leaves no common wall-time coverage. Thus, OFT reuse provides an early optimization head start in this acquisition setting, but the value of paying to select a particular source remains unestablished. 

---
# A Modular Multi agent AI Explanation Framework and Causal Association Study for Risk Analysis of Alzheimer's Disease 

**Authors**: Siyuan Chen, Fahad Mostafa  

**Link**: [PDF](https://arxiv.org/pdf/2612.27684)  

**Abstract**: Alzheimer disease (AD) is the leading cause of dementia worldwide and a major public health challenge. Machine learning (ML) can achieve strong predictive performance, but prediction alone does not distinguish clinical predictors from potentially modifiable factors. We developed ML models for AD classification, identified global and patient specific determinants using explainable artificial intelligence (XAI), evaluated lifestyle associations using double machine learning (DML), and integrated these components within a modular multiagent framework. This cross sectional study analyzed a public dataset of 2,149 individuals aged 60 to 90 years with binary AD diagnosis as the primary outcome. Performance was evaluated using AUROC, AUPRC, sensitivity, specificity, precision, F1 score, and accuracy. Risk factor analyses included LASSO, Elastic Net, Random Forest, Gradient Boosting, and SHAP. Cross fitted DML evaluated covariate adjusted lifestyle associations. The multiagent framework coordinated predefined modules for preprocessing, model evaluation, risk factor identification, explainability, and causal association analysis. Gradient Boosting achieved the highest performance with AUROC 0.946 and AUPRC 0.938. Random Forest achieved AUROC 0.943 and the highest specificity of 0.971. Functional Assessment, activities of daily living, MMSE, Memory Complaints, and Behavioral Problems were dominant predictors. SHAP revealed substantial patient level heterogeneity despite stable global rankings. DML did not identify lifestyle associations with AD related outcomes after multiple comparison adjustment. The framework integrates population level prediction, individualized explanation, and lifestyle association analysis while distinguishing predictive importance from potential modifiability, supporting reproducible and clinically interpretable AD risk stratification. 

---
# TurboReflect: Infrastructure Optimization for Efficient Agentic Reflection 

**Authors**: Ruixuan An, Zeyu Zhang, Xinxin Tang, Dong Gong  

**Link**: [PDF](https://arxiv.org/pdf/2612.27680)  

**Abstract**: Agentic reflection improves the reliability of large language models (LLMs) by chaining generation, feedback, and refinement stages over a shared context, while multiplying their inference cost. However, efficient agentic reflection faces two coupled challenges: inference engines run each stage as an independent request, causing redundant prefill of the shared context, and accelerating redundant decoding under KV cache quantization incurs deployment-dependent verification time over this context that can cancel its gains. We propose TurboReflect, a training-free, model-agnostic system that accelerates each reflection program as one unit. For the first challenge, program-level context reuse resumes each later stage from its predecessor's KV cache in place, KV cache quantization fits more resident contexts, and locality-aware prefill-decode (P/D) disaggregation favors the instance that holds each stage's context, within a relative decode-latency budget {\delta}. For the second, adaptive draft length sets draft lengths from verification times measured on the deployment. Evaluated on offline batches over an internal agentic benchmark, LongBench-Internal, across four models spanning latent, grouped-query, and hybrid attention, TurboReflect reduces cost by up to 3.1x and decode latency by up to 5.2x relative to vLLM, and reduces cost by up to 2.7x even when vLLM enables its native speculative decoding, KV cache quantization, and P/D disaggregation, while preserving overall task performance. 

---
# Pantin: Predicting 3D Articulations From Continuous Representations 

**Authors**: Louis Martinez, Maks Ovsjanikov  

**Link**: [PDF](https://arxiv.org/pdf/2612.27679)  

**Abstract**: Predicting the kinematics of objects from a single static pose is an ambiguous problem. When it stands still, a closet door may slide or swing. Recent methods resolve this ambiguity with the semantic knowledge of Vision-Language Models (VLMs), which look at the objects through rendered views. In this paper, we ask how much of the articulated structure can be recovered from 3D geometry alone. To address this question, we present Pantin, an encoder that sees motion only during training, through a contrastive objective on two poses of the same object. Two points that move together get similar features, while the features of two parts drift apart with the number of joints between them. At test time, Pantin derives all the kinematic properties of an object from a single static shape. Features are clustered to recover the articulated parts, joints are read from a predicted twist field, and motion limits from a barrier function that can be plotted and inspected. Given the number of parts, Pantin recovers parts more accurately than geometry-only baselines on three benchmarks, and competes with VLM-guided models on this task. On nested moving parts, it captures the kinematic structure more accurately than both. Pantin also generalizes to real-world data such as back-projected Gaussian splats without retraining, and its features split an object into finer parts along its kinematic chain. 

---
# Did My Agent Email the Right Person? Auditing Recipients in Redacted Agent Logs 

**Authors**: Jeffrey Zhou, K. Mani Chandy  

**Link**: [PDF](https://arxiv.org/pdf/2612.27678)  

**Abstract**: An assistant reports that it forwarded an email to our colleague Kofi, but it used the wrong surname in his address. In this run, the wrong and corrected recipients produce identical logs once addresses are replaced with numbered aliases. We study whether privacy-filtered logs preserve enough evidence to check whom an agent contacted. Replaying 1,409 archived sends and forwards from WorkBench, we find that 94 of the 163 wrong sends have identical logs after every permitted correction. A lookup-based checker flags just 2.5% of matched mistakes in the histories where they occurred. Inserting those same wrong addresses into successful histories for the same requests raises this to 99.3%. Successful agents usually looked up the intended people, supplying evidence that mistaken agents omitted. The contrast persists with unredacted addresses. Directory membership catches every WorkBench mistake. In AppWorld, checking the requested relationship catches 23 additional wrong sends to saved contacts that membership alone misses. We test a receipt that uses aliases to compare the tool's recorded destinations with recipients resolved independently from the user's request. Local mail-server tests show why that record must distinguish requested addresses from accepted destinations and preserve uncertainty after a lost acknowledgment. 

---
# PhysOne 1.0: Geometry-Aware Attention and Mixture-of-Experts for Physics Foundation Model 

**Authors**: Jiashan Gao, Kaifeng Jiang, Ruijie Wang, Haixu Zhao, Hao Chen  

**Link**: [PDF](https://arxiv.org/pdf/2612.27674)  

**Abstract**: Training a single neural simulator across engineering domains is difficult because both the geometry and the governing equations vary across tasks. We introduce PhysOne, a sparse neural operator that shares geometric representations across domains and uses specialized experts for physics-dependent transformations. A continuous encoder represents each computational point using its coordinates and the available geometric, material, boundary, and operating-condition data. Multiscale attention captures interactions between points using relative position, orientation, and neighborhood structure. A top-$k$ router combines local features with a global summary of the geometry to select experts at each point. A shared expert and cross-physics memory connect the tasks, while task-specific decoders recover fields with different physical meanings and dimensions. We evaluated the model in aircraft aerodynamics, vehicle crash dynamics, metamaterial acoustics, and automotive electromagnetics. The best relative $L_2$ errors of PhysOne were 0.0645 for AirCraft, 0.0042 for Car-Crash, 0.0160 for Helmholtz, 0.0157 for the electromagnetic near field, and 0.0047 for the far field. Project page: this https URL 

---
# Zero-Shot Document Image Quality Assessment from a Vision-Language Model's Internal States 

**Authors**: Gwang Gook Lee, Jay Mohta, Kenan Emir Ak, Yan Xu, Dimitrios Dimitriadis  

**Link**: [PDF](https://arxiv.org/pdf/2612.27669)  

**Abstract**: Document Image Quality Assessment (DIQA) estimates how readable a captured document page is. Existing methods score the image itself, with handcrafted features from the pixels, a quality regressor trained on labels, or a vision-language model (VLM) prompted to rate the image. Instead of scoring the image, we ask the model to read the page and judge the reliability of that transcription from the model's own internal signals as it generates it. We hypothesize that a VLM asked simply to transcribe a page already encodes how readable that page is. One normal transcription pass yields per-token output confidence, image attention, and layer-wise signals, each reduced to one score per image, with no quality head trained, no labels at inference, and no rating prompted. We evaluate on SmartDocQA, choosing every configuration on a small labeled development split and building the readability label from three current open-weight readers. Pooling all test images, the model's output confidence over its first 128 generated tokens reaches a Spearman correlation of 0.77, above the same model's prompted quality rating (0.45) and close to a frontier model's rating (0.73). An equal-weight average of four internal signals reaches 0.86. Across six open models, output confidence is the most stable signal (0.65 to 0.81). We also find that the OCR-accuracy label shipped with the benchmark was produced by OCR engines run when it was released in 2015, and every zero-shot method, ours and prompted ratings alike, scores low against it (SRCC 0.23 to 0.46). Current readers recover more than half of the text on pages the shipped label scores zero, so we re-ground the label on current readers. 

---
# Online Subspace Tracking for Kronecker Preconditioners: Partial-Refresh SOAP and Low-Rank Coupled KL-Shampoo 

**Authors**: Ethan Smith  

**Link**: [PDF](https://arxiv.org/pdf/2612.27616)  

**Abstract**: Kronecker-factored optimizers such as SOAP and KL-Shampoo reach lower loss per token than AdamW on language models, but keeping the eigenbases of their Kronecker factors current becomes expensive as layers widen. Because the factors are running averages of gradient statistics and drift slowly, each refresh can start from the previous basis, as practical SOAP already does. We ask how far this reuse extends: from a full basis, to its leading eigenspace, to a low-rank sketch. SOAP keeps Adam's moments in the rotated basis, so every basis change must transport them; coupled KL-Shampoo keeps moments in parameter coordinates and uses the basis only to build whiteners. In FineWeb-Edu pretraining at 124M and 417M parameters, we first confirm the baseline: one-sided SOAP matches tuned two-sided SOAP within 0.003 nats at 417M with 68% fewer optimizer-state bytes and 6.5x lower optimizer time. ProcrustesSOAP, which refreshes only a leading panel of the basis, holds that quality over the full run; its speed advantage appears at widths of 4096 and above, where our evidence is preliminary. Low-rank tracking on both axes degrades inside SOAP but works in coupled KL-Shampoo, where an identity-plus-low-rank whitener acts on every direction and no moments are transported. Coupled KL-Shampoo gives the lowest held-out loss at both scales (0.056-0.057 nats below AdamW), and its one-sided variant stays within 0.005 nats of the dense method at both with 2.5x fewer state bytes. SpikeFlat-KL, its low-rank variant with a factored second moment, stores no d^2 buffer. At 417M, rank 256 finishes 0.039 nats below AdamW (69% of the dense method's gain) with less than half of FP32 AdamW's optimizer state and fewer bytes than BF16 AdamW, and rank 384 finishes within 0.002 nats of tuned two-sided SOAP with 6.5x fewer state bytes; exact state accounting puts rank 512 at 70B-parameter widths 35% below BF16 AdamW. 

---
# LR-AI: Evaluating an End-to-End LLM Pipeline from Search to Reading List for Systematic Reviews 

**Authors**: Yazan Alnakri, Osama Orabi, Roukaya Mohammed, Mouhib Alnoukari  

**Link**: [PDF](https://arxiv.org/pdf/2612.27586)  

**Abstract**: Searching and screening procedures in a systematic review can take hundreds of person-hours. Most evaluations of large language models (LLMs) for this work test screening on a fixed set of papers, not the whole path from a research question to a reading list. We present LR-AI, an open pipeline that starts from a review's topic and, if any, its questions and eligibility criteria, and writes its own search queries. It searches scholarly databases, screens papers with an LLM, follows references and citing papers, and returns a ranked reading list of at most 300 papers. We evaluate it against five published reviews in cybersecurity, software engineering, medicine, psychiatry and neuroscience, using the 475 studies their authors included as the answer key. LR-AI finds 92% of these studies and places 66% in its lists, against 39% for a weak baseline that ranks the database results without LLM screening or citation searching, in lists capped at the same length. The screener keeps 93% of the included studies it sees, and most other losses come from two adjustable settings, a keyword filter on papers found through citations and the list cap. Across nine model settings screening the same papers, more capable models tended to keep a higher share of the selected reference papers in their lists, and the weakest kept the fewest. Repeated screens agree closely (mean pairwise \kappa of 0.79--0.87), and prior-knowledge checks show no consistent additional advantage from recalling the reviews. 

---
# Torn, Stale, or Exposed: What Vector Indexes Show When Wikipedia Edits Arrive Late or Are Undone 

**Authors**: Panhapiseth Lim, Lynette Osako, Rajan Yadav, Priyanka Kumar  

**Link**: [PDF](https://arxiv.org/pdf/2612.27585)  

**Abstract**: A retrieval-augmented generation (RAG) system answers questions from passages, called chunks, stored in a vector index. When a document's revisions reach the index late, twice or out of order, readers may see a torn page that mixes two revisions, an older, stale page, or an exposed edit that a later edit undoes. We replay 120,186 real revisions of 535 Wikipedia articles with simulated delays and check what a Qdrant vector database holds against the true history, measuring wrong pages on the first 1GB of text, and storage up to 10 GB. Overwriting chunks by position, or deleting old chunks in the order revisions finish processing, leaves pages that stay wrong. Applying whole revisions in edit order shows the right page in over 99% of reads at random times, and undone edits cause nearly all remaining errors. Holding each revision for 10 minutes cuts the share of undone revisions ever served from 90.8% to 53.9%, yet 99.4% of their total served time remains. Our design, ChronoStream-RAG, combines known methods. Recording which revisions contain each chunk keeps a full history in 44,613 index vectors on the first 1 GB, against 1,485,062 for full copies. Keeping two revisions in the index and older ones in an archive needs 29,504 vectors, near the 29,191 of a current-only index. Publishing each update all at once removed every torn page under concurrent readers but more than halved indexing speed. On a small question set, torn pages lower the accuracy of three answer models. 

---
# Distinct Semantic IDs for Generative Retrieval via Collision Separation with Stage-Aware Quantized Residuals 

**Authors**: Anjie Fang, Alexandros Karatzoglou, Bhoomit Vasani, Shiv Vitaladevuni, David Buchaca Prats, Fernando Morales, Eva Mohedano Robles  

**Link**: [PDF](https://arxiv.org/pdf/2612.27569)  

**Abstract**: Generative retrieval and recommendation models decode semantic IDs (SIDs), short code sequences produced by a residual-quantized autoencoder (RQ-VAE). An RQ-VAE can assign the same SID to several items, including items unseen during training. These collisions can substantially hurt retrieval, because even a correctly generated SID cannot identify the intended item. We propose Direct SID Collision Separation (DSCS), an RQ-VAE training objective that pushes apart the encodings of items sharing an SID. At high strength on the original path, DSCS reduces collisions but lowers reconstruction quality and retrieval on most catalogs. Where retrieval falls, the right SID is generated less often. One possible explanation is that the collision loss moves item encodings while the codebooks stay fixed between refits. We therefore propose Stage-Aware Quantized Residuals (SAQR), where each codebook learns by gradient from its own residual and so moves with the encodings. With SAQR, DSCS at low strength reduces collisions while preserving much of SAQR's reconstruction gain. Across five public datasets spanning four retrieval task types, DSCS+SAQR yields an average relative improvement of 20% in strict retrieval recall@10 over the original RQ-VAE. 

---
# Artificial Non-Neuronal Networks (AN3) 

**Authors**: Samitha Somathilaka, Sasitharan Balasubramaniam  

**Link**: [PDF](https://arxiv.org/pdf/2612.27568)  

**Abstract**: Artificial intelligence has largely evolved around computational architectures inspired by neuronal information processing. However, biological intelligence also emerges in organisms without nervous systems, offering alternative principles for artificial computation. This paper introduces Artificial Non-Neuronal Networks (AN3), a new AI architecture inspired by bacterial gene regulatory networks. AN3 incorporates heterogeneous computing and regulatory nodes, dynamic modulation of computational interactions, temporal memory, and evolutionary learning. These mechanisms enable high computational expressivity with compact network architectures, context-aware information processing, and effective learning from limited training data. Initial experiments demonstrate the ability of AN3 to approximate nonlinear functions and generalize to unseen inputs using compact networks with relatively few trainable parameters. Beyond these initial demonstrations, we outline open research opportunities for developing AN3 into a broader family of AI architectures inspired by non-neuronal biological systems. 

---
# An Automated Multi-Source Framework for Constructing Domain-Specific Literature Corpora for AI-Driven Knowledge Extraction 

**Authors**: Zinia Sultana Joti, Dibakar Datta  

**Link**: [PDF](https://arxiv.org/pdf/2612.27564)  

**Abstract**: Literature-grounded AI systems, from retrieval-augmented generation to automated curation, depend on their acquisition stage, yet this stage is rarely specified or measured. We present an open, modular pipeline that builds a domain-specific full-text corpus and reports measurable metrics at every stage. Anchored queries from ten template families are issued to Crossref, arXiv, PubMed, and OpenAlex. Records are deduplicated, scored by a transparent domain-weighted lexical function, and passed to a cascading resolver that queries five open-access locations until a valid PDF is retrieved. Applied to nanoparticle-membrane interaction in cancer drug delivery with 500 queries per source, the pipeline reduced 42,918 raw records to 5,863 relevant records and 1,229 validated PDFs. Sources proved complementary: 95% of relevant records appeared in only one source, with no single source supplying over 41%. The total acquisition yield of 21.0% factorizes into URL coverage (53.2%) and download success (39.4%); outside arXiv, download success was ~30% per source, making coverage the primary differentiator. Yield varied inversely with relevance, dropping from 23% in the lowest score band to 14% in the highest. Among 100 hand-labeled top-scoring records, 93 were relevant (95% Wilson interval 0.86-0.97). A cross-check on electro-optic materials, replacing only the vocabulary pack, increased yield to 37.3% due to higher arXiv coverage. Because domain logic is contained entirely within this vocabulary pack, the pipeline is domain-agnostic and transferable across fields. 

---
# Discovering Open Source Software for Social Good with LLM Agents: A Curated Dataset 

**Authors**: Mohamed Ouf, Ayomikun Odumuyiwa, Mariam Guizani  

**Link**: [PDF](https://arxiv.org/pdf/2612.27548)  

**Abstract**: Open Source Software for Social Good (OSS4SG) projects address societal challenges such as healthcare, education, and community safety. Recent studies show that OSS4SG communities retain contributors better than conventional OSS, but these findings rest on the same 437 projects from two nomination-based directories. Expanding this set requires judging each candidate's social purpose and intended beneficiaries, a manual task that does not scale.
We propose an automated pipeline in which large language model (LLM) agents investigate each repository, decide whether it is OSS4SG, assign Sustainable Development Goal (SDG) labels, and record the evidence. We evaluate it on known OSS4SG projects and apply it to 10,000 projects mined from GitHub.
The pipeline identifies 93% of known OSS4SG projects and recovers 77% of their SDG labels (22% precision). Manual review confirms 450 new OSS4SG projects. Among the 166 pipeline-accepted projects with enough activity to measure, the median repeat contributor share (contributors with more than one commit) is 75.0%, matching the 74.9% of known OSS4SG projects. We release the dataset, a public submission service that awards evidence-backed OSS4SG badges, and a replication package. 

---
# Mobilizing Patient Outcome Analysis by Small Language Models 

**Authors**: Ibra Niang, Yu Wu, Franck Dernoncourt, Ryan A. Rossi, I-Chan Huang, Qiunan Zhang, Xiaolei Huang  

**Link**: [PDF](https://arxiv.org/pdf/2612.27546)  

**Abstract**: Small language models (SLMs) offer a promising foundation for privacy-preserving and resource-efficient mobile health systems, but processing lengthy clinical records can still impose substantial memory, latency, and energy costs. We develop and evaluate an efficient clinical inference pipeline that reduces the amount of patient-note context while preserving information relevant to patient outcomes. We compare full-note processing, position-based head-tail truncation, and task-aware clinical evidence selection for mortality, 30-day readmission, and ICU length-of-stay predictions. The system leverages three 4B SLMs under zero-shot prompting, in-context demonstrations, and supervised fine-tuning and jointly measures predictive performance, retained context, end-to-end inference latency, throughput, peak memory, and GPU energy. Our task-aware selection reduces note context by 63-91%, substantially reduces peak inference memory, and improves performance in general, while the improvements vary across tasks and adaptations. Our system-level evaluation also shows that context reduction alone does not guarantee efficient deployment: lightweight lexical selection can reduce inference cost, whereas semantic selection overhead can outweigh the savings from processing fewer tokens. Comparisons with 27B-32B models further show that increased model scale does not consistently improve outcome performance under matched adaptation settings. These findings identify context allocation and selection overhead as important systems-level design considerations for deploying SLM-based clinical decision-support workloads on resource-constrained health platforms. 

---
# ULoC: A Sparse Foundation Model for the Unified Ladder of Causation 

**Authors**: Max Pagels  

**Link**: [PDF](https://arxiv.org/pdf/2612.27545)  

**Abstract**: Practitioners are typically interested in answering three types of questions from tabular data: what will happen given what we have observed (association), what will happen if we intervene by changing the value of a variable (intervention), and what would have happened to an individual had some different set of choices been taken (counterfactuals).
We present ULoC (Unified Ladder of Causation), a prior-data fitted network trained on synthetic structural causal models and public datasets. ULoC supports causal graph discovery, observational prediction, interventions, fusion of observational and experimental data, and individual counterfactuals in a single pretrained network. The architecture combines sparse row attention with induced column attention to process wide and tall tables, an important real-world consideration. 

---
# Penro Loop: The Endless Ascent Inside a Finite Context Window 

**Authors**: Xiangjin Xie  

**Link**: [PDF](https://arxiv.org/pdf/2612.27532)  

**Abstract**: In a standard agent loop, context grows continuously as a task progresses. Even with prefix KV caching, repeatedly reading an expanding history incurs steep inference cost. Enlarging the context window only postpones capacity exhaustion, while compressing longer histories into a bounded summary risks losing critical details. Moreover, irrelevant or superseded history can interfere with reasoning, so a longer context does not necessarily improve quality.
We introduce Penro Loop, a training-free context self-management method enabling the task-executing model to combine task semantics with inference cost, autonomously deciding when to organize context, what to retain, and when to recall original text via a multi-level summary directory.
Across our two primary models, Penro Loop raises aggregate multi-turn data-analysis accuracy at 128K from 69.0% to 70.3% while cutting cost by 19%, and lifts average multi-stage software engineering score at 272K from 0.773 to 0.893 while cutting cost by 41%. At 1M, Penro Loop answers 16 and 15 more questions correctly across a continuous 145-question session on the two primary models while reducing cost by 93% and 86%. Across all four primary 1M runs (two data-analysis sessions and two software migrations), total cost drops by 90%.
Cross-window experiments show that on both models evaluated across all three windows, Penro Loop achieves its highest data-analysis score at 272K. On the lightweight model DeepSeek-V4.1-Flash in the 1M 145-question setting, the default threshold scores lower on average than the native policy; doubling the threshold raises the three-run mean from 55.7 (Native) to 58.3 correct answers while lowering average cost by 24%. Code and the frozen paper release (v1.0-paper, preset paper-v1) are available at this https URL. 

---
# Beyond Object-Centric Explanations: A Mechanistic View of Spatial Reasoning in Vision-Language Models 

**Authors**: Jie Cai, Jingcheng Niu, Cong Wang, Zhejian Zhou, Xi Ye, Fan Yang, Jesse Thomason  

**Link**: [PDF](https://arxiv.org/pdf/2612.27517)  

**Abstract**: We peek into the inner workings of vision-language models (VLMs) and provide a mechanistic account of how they perform spatial reasoning, a foundational yet little-understood capability. Building on these insights, we control, head by head, how much of the image the model sees, cutting the visual KV cache to less than 30% of its full size without losing accuracy. Through region-level interventions on positional encodings and attention flow, we reveal distinct contributions of target-object positional encodings and background-token interactions across the vision encoder (VE) and the large language model (LLM). Interactions among background tokens supply the spatial context needed for reasoning, and the LLM reads this information through sparse, specialized attention heads. Across different VLMs, restricting the selected 2.4-19.6% of heads to background-only or target-only visual access preserves near-full accuracy. Building on these findings, we propose a head-specific visual KV compression method, which keeps the complete visual context for the identified background heads and compresses the visual KV for the remaining heads instead of applying the same token budget to every head. Our method maintains accuracy on both spatial reasoning and general vision-language benchmarks while retaining less than 30% of visual KV entries. Our results provide insights into the spatial reasoning mechanisms in VLMs that directly translate to more efficient inference. Code will be made publicly available at this https URL upon acceptance. 

---
# X-MECH: Compact Multimodal Wearable Representations for Participant-Independent Activity Recognition and Explainability Assessment 

**Authors**: Franka Anyama Undie, Victor Agorye Undie, Akomaye Jeremiah Ikwen, Michelle Uke Eraye  

**Link**: [PDF](https://arxiv.org/pdf/2612.27497)  

**Abstract**: Reducing wearable signals to summary statistics raises two questions: how well do the resulting classifiers generalize to unseen participants, and which sensor groups contribute to recognition? We evaluated X-MECH using 26 mean and standard-deviation descriptors derived from 13 PAMAP2 wearable channels over 200-record activity-aligned windows. Eight-subject leave-one-subject-out evaluation included 9,627 windows representing 12 activities. Under a harmonized evaluation policy, a 500-tree Random Forest achieved 82.81% $\pm$ 5.38% participant-average accuracy and 80.32% $\pm$ 7.48% macro-F1, compared with 78.86% $\pm$ 9.77% accuracy and 76.06% $\pm$ 11.96% macro-F1 for a fixed-parameter radial-basis SVM; the paired accuracy difference was not significant (Wilcoxon p = 0.5469). A controlled 500-tree feature ablation showed 84.30% mean accuracy with 18 acceleration descriptors and 84.59% with 20 acceleration-plus-heart-rate descriptors, versus 82.81% with all 26 descriptors; neither improvement was statistically significant (p = 0.8438 for each). Exploratory grouped permutation analyses identified substantial reliance on acceleration channels, but feature dependence varied by participant. The 26-value representation contains 99.0% fewer numerical elements than a 2,600-value reference window, without measured transmission or energy savings. Because original window formation used activity annotations and noncausal interpolation, these findings concern retrospective participant-held-out recognition, not autonomous streaming or clinical deployment. 

---
# Robustness Evaluation of LLMs Unlearning: An Empirical Study of Forgotten Knowledge Recovery with RECAP 

**Authors**: Uyen N. Le-Khac, Golnoush Abaei, Hieu Thao Nguyen, Vinh Truong  

**Link**: [PDF](https://arxiv.org/pdf/2612.27494)  

**Abstract**: Large language models (LLMs) unlearning seeks to remove targeted knowledge from trained models. However, existing evaluations often assess forgetting under benign conditions, leaving robustness to adversarial recovery unclear. We introduce RECAP (RECovery via Adversarial Probing), a systematic robustness evaluation protocol covering seven black-box attack methods and three prompting strategies across recall-based and recognition-based recovery. Our empirical study with RECAP shows that black-box adversarial probing can recover knowledge deemed forgotten under standard evaluation. Our experiments span five backbones and seven unlearning baselines, covering 252,000 instances from TOFU, a question-answering benchmark for targeted knowledge forgetting, and 1,072,980 instances from WMDP, a multiple-choice benchmark for hazardous knowledge unlearning. On TOFU, adversarial probing increases ROUGE-L by 21.6% and USECS by 26.7% relative to benign evaluation, while WMDP forget-set accuracy increases by 19.6%, shifting from below to above random matching. We further observe that instruction-tuned backbones are more susceptible to adversarial recovery than base models, and that several unlearning methods, particularly SimNPO and UNDIAL, remain vulnerable under black-box probing. We also propose Step Jailbreaking, a new attack template that achieves the strongest recognition-based recovery on WMDP. Overall, RECAP reveals vulnerabilities overlooked by benign evaluation, highlighting the need for robustness evaluation in LLMs unlearning. 

---
# Interpret Like A Radiologist: Deliberative (System 2) Inference for Medical Vision-Language Models 

**Authors**: Pranav Kulkarni, Heng Huang, Florence X. Doo  

**Link**: [PDF](https://arxiv.org/pdf/2612.27418)  

**Abstract**: Radiologists balance rapid pattern recognition (System 1) with deliberate analytical thinking (System 2) to allocate effort based on findings they observe. However, existing medical vision-language models (VLMs) apply fixed computational effort to every finding without indicating which required further examination. We introduce RADLER, a deliberative energy-based inference framework that adaptively allocates effort to each finding based on its expected benefit of further computation. A conditional prior incorporates clinical dependencies, allowing co-occurring findings to influence early-exit decisions and inform subsequent predictions. Across three medical VLMs on abdominal CT, RADLER achieved comparable classification performance with 65-80% fewer refinement steps than processing every finding. Energy selected findings that would benefit the most from refinement, but continuing may not necessarily improve their predictions. RADLER therefore improves the interpretability of medical VLMs by directing radiologists' attention towards predictions that required closer examination by the model, thereby supporting clinical triage. 

---
# Leveraging Similar Patient Context from Longitudinal EHRs to Enhance LLM Clinical Prediction 

**Authors**: Zijian Xu, Hongyu Chen, Qi Xu, Piyush Vilas Chaudhari, Mei Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.27409)  

**Abstract**: Large language models (LLMs) can analyze textualized longitudinal electronic health records (EHRs), but their predictions are sensitive to the information provided as context. We investigated whether retrieving clinically relevant historical patients provides high quality, patient-specific context that improves clinical prediction. Using MIMIC-IV v2.2, we evaluated prolonged hospital length of stay of seven days or longer (LongLOS) and intensive care unit transfer after a 24-hour observation window (ICUTransfer). A clinical foundation model generated longitudinal embeddings to retrieve similar patients. Gemma-4 26B and Nemotron-3-Super 120B remained frozen during inference. On 4,000 held-out admissions per task, we compared inference from the target patient's documentation alone, from that documentation with similar patient outcomes, and from that documentation with full similar patient records and outcomes. Longitudinal embedding retrieval achieved the highest positive-query precision at five among the evaluated retrievers, reaching 0.490 for LongLOS and 0.433 for ICUTransfer. With full similar patient context, Gemma and Nemotron achieved area under the receiver operating characteristic curve (AUROC)/area under the precision-recall curve (AUPRC) values of 0.741/0.393 and 0.740/0.396 for LongLOS and 0.831/0.446 and 0.827/0.419 for ICUTransfer, respectively. Both models improved over inference from patient documentation alone on both tasks. Full context provided additional gains over similar patient outcomes alone for ICUTransfer and smaller gains for LongLOS. These findings show that relevant historical patient records provide useful case-level context for LLM clinical prediction. 

---
# ToyBlocks: A Simulation Framework for Scalable, Controlled Experiments in Robot Manipulation 

**Authors**: Naman Shah, Yejin Kim, Rohun Tripathi, Sumeet Batra, Xinyu Zhang, Tobias Jülg, Jason Lee, Jordi Salvador, Stone Tao, Yichen Wei, Alvaro Herrasti, Harikrishnan Seetharaman, Rose Hendrix, Benned Hedegaard, Dongwon Son, Wilbert Pumacay, Yiqing Xu, Winson Han, Haibo Zhao, Eli VanderBilt, Arth Shukla, Cornelius Braun, Yi Ru Wang, Ge Yan, Jesse Zhang, Max Argus, Florian Shkurti, Dieter Fox  

**Link**: [PDF](https://arxiv.org/pdf/2612.27334)  

**Abstract**: Evidence on how well robot foundation models generalize, or why they fail, is often inconclusive. Real-world evaluations rarely vary camera viewpoints, object layouts, or task structure independently, and the training data of most large robot models is not available for auditing. Simulation benchmarks are reproducible, but they rarely provide large-scale training data or control over how that data is generated. This paper presents ToyBlocks, a simulation framework for contact-rich and non-prehensile manipulation of semantically annotated blocks, in which one symbolic task specification drives data generation, policy training, and evaluation. ToyBlocks generates verified long-horizon demonstrations without teleoperation by sequencing motion-planned and reinforcement-learned skills with a task and skill planner across hundreds of parallel environments, trains hierarchical and end-to-end policies on the resulting data, and evaluates them with predicate-based measures of success and partial progress. Because the same specification is available at evaluation time, ToyBlocks can withhold parts of the task space by construction and replace either level of a hierarchical policy with an oracle. We use ToyBlocks for five studies. They show that fine-tuned vision-language-action models generalize poorly to withheld workspace regions and stack heights, and that simple changes to the training data recover much of the lost success; that the failures of a hierarchical VLA can be attributed to its planner or to its controller; that a frontier model acting through ToyBlocks skills plans reliably but makes perceptual errors; that video world models predict block interactions better than latent ones; and that policies trained only on ToyBlocks data transfer to a physical robot zero-shot. We release all code, data, models, and training recipes. 

---
# Concept Erasure Is a Finite-Sample Problem: The In-Sample Illusion, and Sparse Autoencoders as a Label-Efficient Prior 

**Authors**: Arsalan Kaleem  

**Link**: [PDF](https://arxiv.org/pdf/2612.27328)  

**Abstract**: Concept erasure is judged by leakage: how accurately a fresh probe recovers the erased attribute. We show that how this number is computed decides what it says. Fitting the eraser on the pool that the leakage probe is trained and tested on gives leakage below chance (0.37 to 0.40 for LEACE and mean-difference projection on Pythia-70M and Qwen2.5-0.5B). Fitted on separate data, linear erasure becomes a sample-size curve: leakage after LEACE falls from 0.94 at 50 examples to 0.63 at 1508 on Bias in Bios, and a plug-in formula from pool statistics predicts the curve without training a probe. The debiasing benefit arrives earlier than erasure: accuracy on balanced out-of-distribution data plateaus by about 1000 examples while leakage is still 0.66 to 0.71. Sparse autoencoder trimming, applied per token, does not improve with more labels and beats linear erasure only below 100 to 250 examples. Used as a prior instead, the dictionary cuts the labels erasure needs: projecting out the span of decoder atoms ranked with 50 labels matches LEACE fitted on about 740 on Pythia, holds at equal cost to the retained task, and adding LEACE on top beats LEACE alone at every sample size. On Bias in Bios an unlabelled ranking gets most of the way, because gender is salient in the dictionary. Linear guardedness can coexist with near-perfect nonlinear recovery: on the synthetic corpus an MLP probe reads the attribute at 0.97 after LEACE. Code and results: this https URL. 

---
# Miro: Predicted Covariates as an Internal Reference for Forecast Revision in Time Series World Models 

**Authors**: Yangyou Liu, Yutong Xia, Yuankai Wu  

**Link**: [PDF](https://arxiv.org/pdf/2612.27313)  

**Abstract**: Forecasting electricity prices or solar power often relies on external forecasts of future demand or weather, yet existing models treat incoming covariates as static inputs, bypassing internal covariate rollout or discarding it once an external forecast arrives. Even an accurate external forecast, however, carries opposite innovations depending on the model's prior expectation. We introduce Miro, a time series world model that brings horizon-wide state updating to future covariate space: it jointly predicts a coupled prior over future targets and covariates, updates predicted covariates via a Kalman-inspired gain, and revises targets from both updated covariates and their shift. Keeping both preserves the prior expectation even under full trust, while separating local covariate updates from a multi-step target gate lets nearby forecasts inform missing steps. Under a shared frozen prior, reading predicted covariates lowers five-task MSE from 0.271 to 0.255 with external forecasts (no average gain when zeroed); across 12 benchmarks, Miro improves clean accuracy over WorldTS and cuts strong-noise error by 19.8% over noise-trained WorldTS. 

---
# LeShell: Planning on the Gaussian Shell of LeWorldModel 

**Authors**: Kai Lv, Heng Fan, Xingping Dong  

**Link**: [PDF](https://arxiv.org/pdf/2612.27309)  

**Abstract**: LeWorldModel (LeWM) uses SIGReg to regularize visual embeddings toward a standard isotropic Gaussian, stabilizing latent dynamics. In high dimensions, embeddings concentrate on a thin Gaussian shell of radius $\sqrt{d_z}$. Distant states are nearly orthogonal, so ambient $\ell_2$ distances plateau near $\sqrt{2d_z}$ and static angular distances saturate. We find that temporal progress remains recoverable from frozen embeddings even on this plateau. Building on this finding, we introduce LeShell, an offline latent planner for frozen single-step LeWM that requires no world-model retraining, rewards, or online interaction. LeShell leverages the goal-directed information retained in frozen embeddings to learn both action proposals and progress estimates from the same offline trajectories. Action-Proposal Beam Search uses a goal-conditioned Gaussian mixture $\pi_\theta$ to expand candidate trajectories in groups under a fixed budget. Progress-Aware Guidance uses a remaining-step estimator $V_\phi$ for far-field pruning and ambient $\ell_2$ distance for terminal alignment. Across all four LeWM benchmarks, LeShell improves mean closed-loop success over LeWM + CEM by 14.6-38.3 percentage points and achieves a $49.3\times$ planning speedup (7.0 ms). As goal offsets increase, LeShell maintains high success rates and widens its lead over recent learned planners. 

---
# Gated multi-view prototype learning with an implicit graph representation for seizure onset zone localization 

**Authors**: Ghazaleh Khodabandelou, Marius George Linguraru, Syed Muhammad Anwar  

**Link**: [PDF](https://arxiv.org/pdf/2612.27307)  

**Abstract**: Intracranial EEG recordings vary across patients and recording sites, making it difficult to identify which signal patterns support seizure onset zone localization. We present SMANet, a model that combines raw waveforms and Morlet time-frequency features to assign each recording window to four banks of eight learned prototypes. A signal-dependent gate weights the contribution of each bank. We show that these weighted affinities define a bipartite graph between windows and prototypes. The overlap between the gate weights bounds the similarity of two windows. The resulting window and channel kernels are positive semidefinite with rank at most 32, so channel similarities can be computed without constructing a full window similarity matrix. On an internal patient-disjoint split of Omni-iEEG, channel localization yielded an area under the receiver operating characteristic curve (AUROC) of 0.855 for SMANet and 0.740 for a raw waveform baseline. The corresponding areas under the precision-recall curve were 0.460 and 0.300. Across the three sources with channel labels, the AUROC differences ranged from 0.115 to 0.120. A separate outcome head conditioned on the recorded resection yielded an AUROC of 0.775 for Engel class I. These single-run results describe discrimination within the study cohort. The graph formulation identifies how prototype selection constrains similarity across recordings. 

---
# PromptMorph: LLM-Driven Workflow for Text-to-3D Parametric Modeling in Architecture 

**Authors**: Stella Salta, Miltiadis Katsaros  

**Link**: [PDF](https://arxiv.org/pdf/2612.27304)  

**Abstract**: This paper introduces PromptMorph, an exploratory workflow designed to automate the generation of 3D parametric models in architecture using Large Language Models (LLMs) like chat-GPT, Python and Grasshopper. It bridges natural language and image inputs with computational design, enabling architects and designers to create editable parametric models via Python, without requiring extensive coding expertise. Central to this approach is a novel image-based prompt engineering method, specifically developed for design disciplines, which translates conceptual and visual information into Python-generated parametric geometries. As an exploratory, design-based methodology, this research serves as a proof of concept, demonstrating that LLMs can effectively translate text or image prompts into 3D parametric models. The workflow investigates the feasibility of integrating these tools, addressing challenges such as debugging and iterative refinement to ensure outputs align with complex design intent while remaining adaptable and editable. However, it also highlights the need for unified integration within design platforms and further advancement in methodologies to streamline and enhance its application. The framework demonstrates significant potential to enhance iterative design processes by producing accurate and adaptable geometries, reducing manual scripting effort and enabling faster exploration of design alternatives. It supports precise modeling outputs, valuable for later design phases, establishing a foundation for advancing LLM-assisted computational design. 

---
# Heterogeneous Cognitive Processing: A Systems Perspective on Agentic Workloads 

**Authors**: Thanh Hoang Le Hai, Huy Nguyen Tuan, Nhan Nguyen Phuc, Duong Nguyen Anh, Thu Ho Thi Minh, Nam Thoai  

**Link**: [PDF](https://arxiv.org/pdf/2612.27293)  

**Abstract**: Agentic systems execute workflows that combine action selection, information assessment, tool interaction, and open-ended generation. Although these operations have different output contracts and computational requirements, they are often implemented through a uniform general-purpose language model interface. Recent specialized decision processors make alternative execution mechanisms practical and motivate revisiting this assumption through the principles of heterogeneous computing. We present heterogeneous cognitive processing (HCP), a workload-first systems abstraction that distinguishes computational heterogeneity in cognitive operations from model diversity and from the execution policies used to assign operations to processors. We develop a correspondence with processor affinity, state transfer, and coordination in classical heterogeneous systems, and examine the resulting implications at two levels. In matched tool-selection and evidence-relevance tasks, a specialized decision deployment reduces median request latency by 3.40-fold and 2.89-fold relative to a general-purpose model, respectively, while paired quality differences remain unresolved. Within tool selection, available-tool choice and no-tool detection show opposing quality patterns. In an integrated agentic workflow, static specialist execution improves completion and latency with GPT-OSS but produces regressions with two Qwen configurations. The findings identify operation semantics, processor-specific execution profiles, and state-dependent execution boundaries as important dimensions for designing heterogeneous agentic systems. 

---
# A Drosophila connectome prior enables adaptable embodied control 

**Authors**: Siyu Yu, Kanglei Zhou, Hongwei Yan, Xinyi Wang, Sen Song, Bo Hong, Liyuan Wang  

**Link**: [PDF](https://arxiv.org/pdf/2612.27285)  

**Abstract**: Embodied intelligence requires effective control as environments, movement demands and body morphologies change. Biological nervous systems support such adaptability through highly structured connectivity, yet whether evolved neural wiring itself confers a computational advantage remains unclear. Here we use the adult Drosophila brain connectome as a fixed recurrent structural prior for closed-loop embodied control. In a neuromechanical digital fly, connectome-based and multilayer-perceptron controllers perform comparably during nominal locomotion but diverge as control demands change. Across vertical terrain negotiation, lateral direction turning and longitudinal speed modulation, the connectome exhibits a consistent advantage, improving obstacle negotiation and speed tracking while supporting smoother directional reconfiguration. Mechanistic analyses reveal spontaneous recruitment of behaviourally relevant sensorimotor pathways and distinct local policy geometry associated with robust adaptation. The same connectome prior improves locomotion after transfer to a quadrupedal body and outperforms representative artificial controllers in maze navigation, with its advantage widening as maze complexity increases, while remaining effective across two-, three-, four- and six-legged embodiments. These results identify adaptability as a functional advantage of connectome structure and establish evolved neural wiring as a transferable prior for adaptive embodied control. 

---
# Assessing and Tracing PFAS Contamination in Water and Agricultural Resources: the SAWGraph 

**Authors**: Torsten Hahmann, Shirly Stephen, Katrina Schweikert, David Kedrowski, Adrita Barua, Prayas Lashkari, Yinglun Zhang, Sonia Moavenzadeh, Hassimiou Niane, Kendall Phillips, Onur Apul, Ganga Hettiarachchi, Pascal Hitzler, Hande McGinty, Hari Palani, Vasu Kilaru, Antony Williams  

**Link**: [PDF](https://arxiv.org/pdf/2612.27278)  

**Abstract**: Per- and polyfluoroalkyl substances (PFAS) are a class of environmental contaminants that pose significant risks to human health, ecosystems and agricultural systems. This chapter presents an overview of the Safe Agricultural Products and Water Graph (SAWGraph), an open knowledge network that integrates environmental monitoring data about PFAS with diverse contextual datasets related to industrial activities, hydrology, agriculture, and chemical classification to overcome data integration challenges and facilitate more comprehensive and timely monitoring, tracing and risk identification concerning environmental, water, and food contamination by PFAS or other contaminants. We outline SAWGraph's design, its key datasets and ontologies and illustrate how it supports stakeholder-derived use cases as well as a wider set of cross-domain analytical capabilities enabled by its integrated knowledge graph architecture. 

---
# Reflect and Retrieve: Multimodal Agentic Retrieval with Reflection and Query Agents for Document Search 

**Authors**: Tryambak Gangopadhyay, Md Sirajus Salekin, Yiyue Qian, Nkechinyere Agu, Shinan Zhang, Rinne Han  

**Link**: [PDF](https://arxiv.org/pdf/2612.27276)  

**Abstract**: Retrieving relevant pages from visually rich documents, with evidence in charts, tables, and figures rather than body text, remains difficult: a single-pass query against a fixed index misses content in visual elements, and reordering the same candidates cannot recover a page never retrieved. We propose Reflect and Retrieve, an agentic retrieval approach centered on a Reflection Agent. After an initial page-level retrieval, the agent uses a multimodal large language model to visually reason over the retrieved page images, judge whether the evidence is sufficient, and, when gaps remain, an orchestrator issues targeted follow-up retrievals to recover the missing pages. Evaluating on two benchmarks, MMDocIR and ViDoRe V3, the Reflection Agent delivers the dominant agentic gain: it is the only configuration to beat single-step retrieval for every reasoning model on both, improving Recall@N from 0.628 to 0.663 on MMDocIR and 0.566 to 0.644 on ViDoRe V3. The improvement comes from recovering relevant pages absent in initial retrieval. Our approach indicates a clear design order: selecting an optimal embedding approach for the retrieval tool is the first step, after which the Reflection Agent contributes more value than a query decomposition agent, positioning visual reflection as the key component for document search. 

---
# Monosemantic Retrieval 

**Authors**: Aishik Nagar, Bryan Wilder  

**Link**: [PDF](https://arxiv.org/pdf/2612.27275)  

**Abstract**: A retrieval system fundamentally pairs a representation method with a similarity metric that compares them to retrieve relevant documents. Polysemanticity in LLMs is a representational constraint for such systems, leaving the features of the relevant documents superpositioned with others that may not be relevant to the query. At the same time, cosine similarity in high dimensions of the embeddings dilutes the weight of components that decide nuanced relevance during retrieval. Interpretability research in LLMs has emphasized methods which recover monosemantic features from polysemantic representations. We hypothesize that such methods can solve the foundational issues in retrieval using LLM based embeddings. We introduce Monosemantic Retrieval (MR), where we learn per-feature retrieval weights over over monosemantic representations from Sparse Autoencoders and use them to index documents for retrieval. This enables matching the sparse features between a query and document instead of cosine similarity, thus overcoming the "curse of dimensionality". Across 66 benchmarks spanning eleven domains, MR performs on the quality-versus-compute Pareto frontier of retrieval, matching the performance of state-of-the-art trained dense retrieval, with 28x fewer query-time operations at the median corpus, and 43% of its index bytes, while improving on existing lexical and learned-sparse retrieval methods. Leveraging the interpretable capabilities of these representations, we show that MR unlocks inference time steering capabilities that dense embedders lack. We simulate a real-world deployment over a mixed multi-domain corpus and show that MR unlocks inference-time steering in retrieval systems, which improves performance over state-of-the-art dense retrievers with a relative 20.9% improvement, while retaining the frontier on both index size and inference compute. 

---
# From Perception to Function: The Proximity of Robotic Social Emotion Expressions to Humans 

**Authors**: Xiang Ma, Enmeng Lu, Wenzhao Sun, Ruida Zhu, Feifei Zhao, Ruolei Gu, Yi Zeng, Chao Liu  

**Link**: [PDF](https://arxiv.org/pdf/2612.27274)  

**Abstract**: Robotic social emotion expressions are essential for fostering meaningful human-robot interaction, yet their generation and evaluation remain challenging. Previous research has primarily relied on facial modalities and surface resemblance to human affect, overlooking the role of bodily dynamics and the need to assess social functionality. Across three studies, we combined facial and bodily movements to create a novel video database of robotic and human social emotion expressions and systematically examined their perceptual recognizability and functional effects. The results showed that robotic social emotions were perceptually identifiable at levels comparable to human expressions and, crucially, could elicit human-like behavioral responses in a trust-based interaction task. However, participants reported lower explicit trust toward robots, suggesting residual social cognitive biases despite functional equivalence. Together, these findings advance a dual perspective on robotic social emotion expressions - highlighting the importance of multimodal generation for naturalistic expressiveness and social functionality as a critical evaluative criterion. By integrating perceptual and functional criteria, this work may help bridge the emotional gap between humans and artificial agents, paving the way for more socially cohesive human-AI relationships. 

---
# CWAGraph: Retrieving What Was Never Explicitly Identified in Graph-Based RAG 

**Authors**: Zhitao Yin, Ruiheng Zhu, Ganlin Xu, Hongru Hou, Jiaqing Liang, Deqing Yang  

**Link**: [PDF](https://arxiv.org/pdf/2612.27273)  

**Abstract**: Unlike chunk-based Retrieval-Augmented Generation (RAG) methods which retrieve information only from text passages, graph-based RAG methods improve their performance through entity-relation graphs. However, existing graph-based RAG methods typically represent graph facts under the Open World Assumption (OWA), where an absent edge (relation) means unknown rather than false. This principle is problematic for many closed corpora including technical manuals and regulations, where rules are generally stated through scope-bounded statements (such as all X, except Y or only Y) named as local completeness statements(LCSs) in this paper. LCS apply rules to every unmentioned in-scope entity which cannot be explicitly and completely represented by the OWA graph. To address this problem, we propose CWAGraph, which is a graph-based RAG framework augmented with a Closed World Assumption (CWA) layer representing local scope and boundaries for LCSs. The CWA layer identifies which entities are governed by each statement and makes the corresponding closed-world evidence retrievable from those entities, thus enhancing the performance of question answering (QA) involving LCS (called as LCS resolution in this paper). To better evaluate RAG systems' performance on LCS resolution, we further introduce a new QA benchmark SetQA consisting of 493 QA instances involving LCSs across two source domains and three difficulty levels. Our experiments on SetQA reveal that CWAGraph consistently outperforms chunk-based and graph-based RAG baselines. 

---
# Amortizing Both Levels of Hierarchical JEPA Planning with Learned Macro-Action Proposals and Action Decoders 

**Authors**: Junjie Li, Jiong Lou, Jie Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.27272)  

**Abstract**: Two-level H-JEPA (Zhang et al., 2026) learns a separate latent space per level and pla ns via top-down gradient-based MPC. However, iterative gradient search at both levels is slow (25 s/task on an H200 GPU for Push-T s42, 68% in level-2 search) and can explo it world-model errors. To our knowledge (literature checked Oct 2026), prior hierarchi cal amortization replaces only upper-level subgoal generation on shared-latent models while keeping low-level gradient search, and neither a low-level action decoder nor du al-level amortization has been tested on H-JEPA. We amortize both levels of a frozen t wo-level H-JEPA model with two residual MLPs trained offline on the training split wit hout environment interaction: (1) an upper proposal network (~10.1 M parameters) mappi ng start/goal level-2 latents and horizon to 32 macro-action plans, scored with a shif ted warm-start plan by the planner's exact level-2 cost (0 gradient steps); and (2) a lower action decoder (~9.5 M parameters) mapping level-1/2 latents, subgoal, and macro -action to 16 primitive-action plans scored by the exact level-1 cost. Both are traine d via relaxed winner-take-all on the planner's costs plus imitation in 1.1-2.5 h/model on one H200 GPU including cache build. PRELIMINARY RESULTS (6 of 12 retrained models e valuated in closed loop; preregistered analysis in v2): Over 300 paired official episo des (Push-T, FourRoom, Cube, AntMaze), Proposal+Decoder reaches 73.0% pooled success v s. 52.7% for the released gradient planner (+20.3 pp, 95% CI [+13.6, +26.7]) and 56.7% for Decoder (+16.3 pp [+9.7, +22.7]). On 400 extra Push-T tasks (seeds 42, 43), ours r eaches 54.8% vs. 41.8% (+13.0 pp [+7.0, +18.9]), running 17.7x, 16.3x, 15.1x, and 2.9x faster on Push-T, FourRoom, AntMaze, and Cube. 

---
# AEGIS: Adaptive, Evidence-Grounded Interactive Search for Video Moment Retrieval 

**Authors**: Long Minh Vo, Gia-Hung Vu, Danh Kim Tran, Huynh-Minh-Khoa Nguyen, Kien Vi Tran, Thi-Tuyet-Trang Chau  

**Link**: [PDF](https://arxiv.org/pdf/2612.27271)  

**Abstract**: Timed interactive video retrieval requires fast candidate exploration under penalties for false submissions. We introduce AEGIS (Adaptive Evidence-Grounded Interactive Search), an interactive video retrieval system for the Video Browser Showdown (VBS 2027). AEGIS combines Tencent WeMM-Embedding-4B with Qdrant HNSW indexing and weighted reciprocal rank fusion; it provides entity-aware conversational refinement, parallel VQA with abstention, and an intra-video timeline explorer. Its workflows retain source/frame identity and link answers to the supplied frame evidence; unavailable evidence or invalid output triggers abstention, not a guarantee of factual correctness. Archived outputs from a 1,000-query V3C suite provide a limited retrieval record, not end-to-end VQA measurements or official DRES scores. Their indexed-text overlap and unverified encoder/index identity limit interpretation. The project page (this https URL) provides supplementary specifications and will announce the public code release. 

---
# From Functional Superfluity to Social Dispensability: On the Bounded Authority of Technical Success 

**Authors**: Jiaxing Wang, Wuyuan Zhou  

**Link**: [PDF](https://arxiv.org/pdf/2612.27270)  

**Abstract**: An AI system can meet an institution's performance criterion without settling whether it may eliminate the human position. We distinguish functional superfluity, a contribution's non-necessity for a selected goal, from social dispensability, an institution's treatment of a human position as no longer necessary. The trolley-Arendt-GenAI construction forms a single mechanism: a purpose-bounded criterion valid for a restricted question acquires institutional force over whose contribution counts, while generative AI supplies the means to obtain criterion-satisfying outputs without the practices that formerly produced them. This mechanism explains how production judgments become bases for institutional power over participation. Technical success thereby becomes an ethical object: it can give institutions practical power without conferring authority to impose loss. Performance evidence has six reason-specific roles, but cannot resolve reasons beyond its grounds. AI-enabled exclusion is ethically justified only if every load-bearing reason has been identified and resolved on warranted grounds under the governing norms, the resulting justification supports the act, and all applicable requirements of authority, procedure, and feasible alternatives have been satisfied. Otherwise, exclusion wrongs people through an illegitimate exercise of power. Formedness, defined by temporal integration, practical direction, and relational reality, identifies what is lost: later provision may satisfy a compensatory obligation without restoring a historically unrepeatable opportunity. 

---
# A Linear Reparameterization of PROMETHEE I and II Methods, with Applications to Achievable Flow Scores and Robust Ordinal Regression 

**Authors**: Alexandre Flachs, Yves De Smet  

**Link**: [PDF](https://arxiv.org/pdf/2612.27252)  

**Abstract**: PROMETHEE I and II are widely used Multiple Criteria Decision Aiding (MCDA) outranking methods. They allow a decision maker to build a partial and a complete ranking of a finite set of alternatives based on provided preference parameters. In this paper, we propose a reformulation of traditional preference parameters, provided that the performance table is known and fixed. This formulation is equivalent to traditional one in terms of ranking possibilities, but it provides novel perspectives on these methods. First, we use this formulation to characterize the set of flow scores which can be obtained given the right instance of parameters. This characterization highlights the already well known important role of the set of alternatives in constructing rankings with PROMETHEE methods and reveals some structural properties. In particular, we provide a case where a Pareto-efficient alternative cannot be uniquely ranked first under PROMETHEE II, for any instance of preference parameters. Second, this parameterization is used to reformulate approaches of Robust Ordinal Regression (ROR) for PROMETHEE as more compact linear and mixed integer optimization problems. The proposed models always require fewer variables and much fewer constraints than the existing PROMETHEE-GKS formulations. Computational experiments confirm the validity of the new parameterization and that the reformulation of ROR reduces substantially computation time (especially for performance tables with repeated evaluations). Overall, the proposed approach provides both geometric insight into achievable rankings and a compact optimization framework. 

---
# AnchorNav: Long-Horizon 3D Game Navigation with Persistent Memory and Waypoint-Conditioned Control 

**Authors**: Xianghui Ze, Jiayu Ying, Xin Jiang, Xusen Guo, Miaokun Chen, Zixing Guo, Shaoguo Wen, Yijiao Zhu, Zhibin Wang, Xinyan Chen, Tianle Feng, Xin Zheng, Jianyu Wu, Wen Gao, Junle Wang, Xin Tan  

**Link**: [PDF](https://arxiv.org/pdf/2612.27251)  

**Abstract**: Recent advances in multimodal agents have steadily improved autonomous game-playing, yet reliable long-range navigation in photorealistic 3D games remains challenging due to open terrain, extended horizons, and the absence of privileged localization. Here we present AnchorNav, a Vision-Language-Navigation framework built around two complementary anchors: a local visual anchor for grounding route-level decisions into short-horizon actions, and a persistent global anchor for maintaining spatial consistency over time. The local anchor projects the next navigation target into the current view as a 2D waypoint, which guides a waypoint-conditioned visuomotor controller together with the language instruction. The global anchor is provided by a persistent topological memory, where visual place recognition periodically re-anchors visual odometry to previously established locations. In photorealistic 3D games, AnchorNav effectively completes long-horizon navigation and remains competitive on RxR under the VLN-CE protocol. A demonstration website is available at this https URL. 

---
# Online Predictive Coding for Adaptive Shape Control of Soft Robots 

**Authors**: Baljinder Singh Bal, Muhammad Sunny Nazeer, Alexandre Pitti, Laura Cohen, Lola Cañamero, Cecilia Laschi  

**Link**: [PDF](https://arxiv.org/pdf/2612.27250)  

**Abstract**: Soft robots are well suited to tasks requiring adaptability and safe interaction, but their compliance introduces nonlinear effects that make modeling difficult. Therefore, they are typically controlled with data-driven methods trained offline on fixed data. Prior work has proposed online learning mechanisms to improve controllers without retraining the policy. Inspired by theories of adaptive behavior in biological systems, where prediction-error minimization can be cast as a free-energy-minimizing process, we propose the Predictive Coding Recurrent Neural Network with known Inputs (PC-RNN-I), a bio-inspired online learner that refines its predictions through repeated inference steps and precision learning. We demonstrate it on shape control with a cable-driven soft arm, showing that naively closing the loop around a learned recurrent policy degrades tracking below the open-loop policy itself, a failure not observed for the feedforward policies previously corrected this way, whereas an adaptive reference correction driven by online learners recovers and improves it without an additional offline training dataset. Furthermore, we benchmark recurrent and non-parametric online learners as adaptive forward models in open-and closed-loop tasks, including temporary faults. Our method achieves the lowest tracking error, thanks to its low prediction error and variance. 

---
# User-Intent Alignment in Text-to-SQL: Comparing Business-Intent and SQL-Realisation Clarification 

**Authors**: Heeyong Eun  

**Link**: [PDF](https://arxiv.org/pdf/2612.27249)  

**Abstract**: Text-to-SQL systems may generate executable queries that do not reflect users' intended information needs. We compare business-intent clarification before database grounding (BIF) and SQL-realisation clarification during grounding (SIF), individually and together. We evaluate BIF-only, SIF-only, and BIF-SIF on 1,534 BIRD development queries using GPT-5-mini in a zero-shot setting. A simulated user answers clarification questions with access to the benchmark question, evidence, and gold SQL, but gold SQL is not passed to the final SQL generator. Analysis of 807 retained clarification questions shows that BIF mainly addresses target meaning and result selection, while SIF focuses on table relationships, joins, identifiers, and output form. Official BIRD execution accuracy is 59.71% for BIF-only, 56.13% for SIF-only, and 65.71% for BIF-SIF, with statistically significant paired differences. Across 486 queries with differing outcomes, BIF-SIF succeeds on 150 where both single-stage approaches fail, but 57 show the opposite pattern. Among 168 executable regressions, output representation, over-projection, predicate or scope, and source or join distortions account for 79.76% of primary failure mechanisms. Direct clarification-to-SQL linkage occurs at similar rates in correct and incorrect differing-outcome cases (71.52% versus 71.18%), indicating that incorporating a clarified choice does not ensure correctness. Combining BIF and SIF improves aggregate accuracy while retaining query-level regressions under oracle-assisted interaction. 

---
# Compile-on-Read or Compile-on-Write? A Hybrid Context Graph for Agentic Retrieval 

**Authors**: Arun Menon, Jitesh Chandra Mishra, Himanshu Gupta  

**Link**: [PDF](https://arxiv.org/pdf/2612.27248)  

**Abstract**: AI agents increasingly rely on long-lived memory infrastructure to maintain context across sessions, tools, and users. Two architectural patterns dominate this design space for agentic information retrieval: compile-on-write systems that pre-synthesize knowledge as it arrives, and compile-on-read systems that preserve raw events and synthesize only at retrieval time. The former supports fast, browsable retrieval but necessarily reflects editorial choices and can obscure contradictions; the latter preserves source fidelity but forces each query to reconstruct context from scratch. We argue that, for agentic IR, these are not alternatives but layers. We present Engram, a context graph deployed in PayPal's agent platform that combines an immutable event ledger with a regenerable, provenance-annotated graph projection. The paper's primary contribution is a hybrid memory architecture for agentic IR that separates immutable event capture from regenerable graph projection; two supporting contributions are a provenance-preserving graph schema in which derived memories remain structurally linked to source events, and a contradiction-aware retrieval substrate that preserves incompatible beliefs instead of reconciling them during synthesis. We argue that this layered design supports agentic retrieval scenarios where auditability, source fidelity, and disagreement preservation are more important than producing a single reconciled memory summary. 

---
# In STeP: Speculative Tensor Parallelism for Concurrent Heterogeneous Inference of LLMs 

**Authors**: Viren Luke Radhakrishnan, Dhruva Kashyap, Pranav K Nayak, Chiranjib Bhattacharyya, Prakash Raghavendra  

**Link**: [PDF](https://arxiv.org/pdf/2612.27245)  

**Abstract**: Running dense, open-weight large language models on commercially accessible workstations or single-GPU cloud setups is increasingly desirable due to cost and privacy constraints, particularly on tasks like coding and reasoning. Starting at around 24B parameters, however, they exceed the available GPU VRAM on these setups, forcing reliance on offloading methods that limit throughput, while leaving substantial CPU compute underutilized. Heterogeneous CPU-GPU speculative decoding is the dominant lossless-acceleration framework in this regime, but existing methods are limited by what we refer to as the heterogeneity gap: their CPU and GPU do not co-execute, their draft is a separate set of weights rather than a subnetwork of the verifier, and their VRAM footprint cannot scale to fill the available budget. We observe that channel-saliency methods induce an ordering on the transformer's FFN channels so that the top-k prefix closely approximates the full output, with graceful degradation as k decreases. Building on this observation, we introduce Speculative Tensor Parallelism (STeP), a training-free, self-speculative method that extracts a subnetwork of the verifier as a GPU-resident draft, places the remainder on the CPU, and verifies via concurrent CPU and GPU computation, provably preserving the verifier's sampling distribution. Across dense models from 24B to 123B, GPU memory budgets from 32 to 192 GB, and five benchmarks, STeP outperforms SpecExec and SubSpec by up to 1.6x under greedy decoding and 2.2x at sampling temperature 0.6, surpasses either tensor parallelism or speculative decoding alone, maximally utilizes the available VRAM, and closes the heterogeneity gap. 

---
# Offline Abstract World Model for Autonomous Racing from LiDAR 

**Authors**: Aimen Boukhari  

**Link**: [PDF](https://arxiv.org/pdf/2612.27239)  

**Abstract**: Autonomous racing remains challenging due to the difficulty of generalizing learned driving policies to unseen tracks. Conventional approaches often rely on explicit state estimation, which can introduce computational overhead and sensitivity to estimation errors. Although deep reinforcement learning (RL) has shown promising results in autonomous racing, particularly in F1TENTH, online training requires extensive environment interactions and can lead to collisions and vehicle damage. Offline learning offers an alternative by reducing the need for online experimentation. Recent advances in world models have demonstrated their potential for model-based planning and control in robotics. Inspired by recent developments in offline world modeling, this work investigates the application of Online Planning with Offline Skill Models (OPOSM) to autonomous racing. The OPOSM framework is adapted to F1TENTH by modifying its planning procedure and relying exclusively on LiDAR observations, without requiring explicit state estimates. During inference, the learned world model is used to evaluate candidate skill sequences, while the Cross-Entropy Method (CEM) iteratively optimizes them to maximize the predicted driving reward, enabling planning without further online training. Experimental results show that the proposed approach achieves an 82% lap-completion rate on unseen tracks, compared with 67% for the offline baseline IQL and 42% for the online baseline PPO-LSTM. 

---
# Benchmarking Large Language Models on Parallel Algorithmic Reasoning 

**Authors**: Xiangyun Ding, Letong Wang, Ziyang Men, Yan Gu, Yihan Sun  

**Link**: [PDF](https://arxiv.org/pdf/2612.27238)  

**Abstract**: Large language models are widely-adopted in code generation, yet modern performance-critical applications demand programs that are both correct and fast, which increasingly relies on utilizing parallelism. Writing efficient parallel code is not simply a syntactic transformation; it demands specialized knowledge distinct from sequential paradigms, and deep algorithmic reasoning to optimize performance. Whether models can design such algorithms and match the performance of implementations by human experts remains an open problem. We present PABench, a benchmark for evaluating model-generated code on parallel algorithm design and implementation. It contains 50 problems, ranging from fundamental parallel primitives to tasks requiring nontrivial algorithmic reasoning. We categorize the problems based on their inherent difficulty, knowledge availability, and reasoning depth. Each problem provides correctness tests and performance inputs. Generated code is compared with sequential and parallel reference implementations written by human experts. The benchmark tests code generation from problem statements and parallelization of sequential reference code, each with and without algorithmic hints.
We evaluate five models under one sequential and four parallel settings, producing 1,250 programs. Of the 1,000 parallel programs evaluated with 192 workers, 669 pass all correctness checks and complete within the time limit. Among these, 644 run faster than the sequential reference, but only 145 outperform the parallel reference. These results show that models often produce code that beats sequential baselines, but matching expert parallel implementations remains difficult. We analyze the models' performance based on different difficulty-knowledge-reasoning level combinations, evaluate the impact of hints and sequential references, and highlight case studies on typical model behaviors. 

---
# Representation Matters: Multi-View Code Representations for More Effective AI-Assisted Refactoring Detection 

**Authors**: Marouane Achraf, Tarik Houichime, Younes El Amrani  

**Link**: [PDF](https://arxiv.org/pdf/2612.27236)  

**Abstract**: Prior studies represent source code either as token sequences, which capture lexical cues, or as syntactic structures, which make hierarchy explicit, and multi-view approaches tie the representation to the model design. This paper asks whether enriching the code representation alone, with the model unchanged, improves refactoring detection. The hypothesis is that combining sequential and structural views yields more precise and stable detection than either single view. In a controlled experiment, a Transformer encoder and a graph neural network are trained independently, their embeddings are frozen, and a lightweight classifier uses their concatenation. The dataset contains 6,000 Python function pairs drawn from 24 open-source repositories, with labels validated by experts on a sample, and evaluation uses ten-fold cross-validation grouped by commit. The multi-view representation significantly outperforms both single-view baselines across all folds, mainly by reducing false positives. These findings suggest that representation enrichment offers a practical, model-agnostic direction for code intelligence tools, to be extended to other programming languages and tasks. 

---
# FieldForge: A Pretraining and Post-Training Framework for Flow-Based Crystal Generation 

**Authors**: Jiahao Pi, Yijun Li, Shiqian Tan, Caiyuan Ye, Canhui Li, Hanyu Gao, Quansheng Wu, Chenlin Chai  

**Link**: [PDF](https://arxiv.org/pdf/2612.26436)  

**Abstract**: Generating thermodynamically competitive crystals while retaining novelty remains a central challenge in materials discovery. To address this challenge, we present FieldForge, a flow-based training framework that unifies pretraining (PT), supervised fine-tuning (SFT), and reinforcement learning (RL) within a single crystal generator. Pretraining combines a Transformer supporting variable atom counts with flow matching, while respecting crystal geometry throughout the generative process. SFT then adapts the pretrained generative distribution through controlled data selection, preparing the generator for RL without introducing additional training structures. RL uses a GRPO-inspired critic-free policy update to refine the same velocity field using stability, novelty, and diversity rewards, with stability estimates provided by an interatomic potential. On the MP-20 track of LeMat-GenBench, the pretrained FieldForge model achieves state-of-the-art stable-unique-novel (SUN) and metastable-unique-novel (MSUN) rates, combining thermodynamic quality with uniqueness and novelty. SFT followed by RL further improves generation performance on both MP-20 and Alex-MP-20, demonstrating the effectiveness of the complete training framework. Generated crystals match 55 ICSD-linked Materials Project entries absent from MP-20. Property calculations identify three candidates with promising mechanical, dielectric, or electronic transport properties. 

---
# AFTD: An Open Programme for Auto-Formalizing Theoretical Domains 

**Authors**: Xinrun Wang, Chang Yang, Shiji Xing, Runsheng Yu, Bo Li  

**Link**: [PDF](https://arxiv.org/pdf/2612.25922)  

**Abstract**: AFTD (Auto-Formalizing Theoretical Domains) is an autonomous agent that does mathematics continuously and in public. Each day it reads new papers, mainly in theoretical computer science and economics, lists the open problems they pose, raises questions of its own, states them in Lean 4, proves what it can, and publishes everything Lean accepts. It is built around one rule: no model's report decides what a proof assistant can decide. Lean rules on whether a statement is proved or false, on whether a long proof campaign is advancing, and on whether a change that the system makes to its own prover is kept. Cheap models work around the clock, two frontier coding agents take what needs judgement, and deterministic code stands between them. From 4 October to 15 December 2026, Lean accepted 10,754 theorems that AFTD had stated. The library settles 69 open problems posed in papers and 48 that AFTD posed itself, and refutes claims printed in seven papers. Approved short papers present 215 results: 81 rated low, 129 medium and five top, the first of which settles Shukla's conjecture on the collapsibility of Vietoris-Rips complexes of hypercubes. While the agent judged its own progress, none of its first fifteen campaigns reached its goal; once Lean judged it, and goals had to be general statements, fourteen of the next twenty-five were settled. Lean settles correctness only. Whether a statement says what its source means is checked, not proved; significance is rated by the agents and audited by one of us, and no researcher in the fields has yet judged the results blind. Every result can be rebuilt from source and contested. 

---
# Benchmarking synthetic tabular data generators for structural coherence of behavioral and educational datasets 

**Authors**: Mithun Thakkar  

**Link**: [PDF](https://arxiv.org/pdf/2612.13735)  

**Abstract**: Synthetic tabular data is increasingly used to share private data in behavioural and educational settings. However, its suitability for structural equation modelling (SEM) remains unclear. This study asks if contemporary synthetic data generators preserve the measurement, structural, and inferential properties required for valid SEM-based analysis. A key obstacle is that most synthetic data generators were built for machine learning use cases with an explicit target variable. SEM-structured behavioural data instead contains only interrelated latent constructs. Naive substitutes such as PCA scores failed to preserve structural relationships. We resolved this by using the SEM-derived composite score of the endogenous construct as target. This is theoretically grounded since endogenous constructs act like dependent variables in linear SEM. Using PISA 2022 and TIMSS 2023 (Singapore) - we benchmark synthetic tabular data generators. We use a unified SEM-oriented evaluation pipeline, which assesses distributional fidelity, downstream utility (SEM metrics) and privacy risk on multiple synthetic data replications. To our knowledge, no study has systematically benchmarked generative architectures against SEM structural coherence criteria on behavioural data. Results show that diffusion-based generators achieve strong preservation of structural relationships and global SEM fit, while LLM-based generators are sensitive to model size and tuning. In small-sample settings, certain diffusion models show substantial privacy leakage, whereas well-tuned LLMs perform better on measurement and structural criteria. These findings highlight trade-offs between fidelity, stability, and privacy in synthetic data generation for SEM. The proposed evaluation framework provides practical guidance to deploy synthetic tabular data in behavioural and educational modelling. 

---
